"""Burn severity (dNBR) from Sentinel-2 L2A for held-out test fires.

Open STAC API (Element84 Earth Search, AWS open data, no key). Only the windows covering each
fire are read from the cloud-optimised GeoTIFFs (HTTP range reads), so downloads are small.

  NBR  = (B08 - B12) / (B08 + B12)        (nir, swir22; surface reflectance)
  dNBR = NBR_pre - NBR_post               pre: least-cloudy scene in the 60 days before the first fire day
                                          post: least-cloudy scene in the 60 days after the last fire day
  Severity classes (USGS / Key & Benson 2006): <0.10 unburned, 0.10-0.27 low, 0.27-0.44 moderate-low,
  0.44-0.66 moderate-high, >=0.66 high.
Clouds, shadows, snow and nodata are masked with the scene classification layer (SCL).

  python data/s2_severity.py [n_fires]   -> data/s2/<fire>.npz (dnbr on a 62.5 m grid and on the 375 m fire grid)
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "wsts"
OUT = ROOT / "data" / "s2"
STAC = "https://earth-search.aws.element84.com/v1/search"
FINE = 6           # 375 m / 6 = 62.5 m output grid
BAD_SCL = {0, 1, 3, 8, 9, 10, 11}  # nodata, saturated, cloud shadow, cloud med/high, cirrus, snow

ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
           CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2")


def fire_grid(fire):
    year, fid = fire.split("_", 1)
    tifs = sorted((RAW / year / fid).glob("*.tif"))
    with rasterio.open(tifs[0]) as src:
        grid = dict(crs=src.crs, transform=src.transform, width=src.width, height=src.height, bounds=src.bounds)
    return grid, date.fromisoformat(tifs[0].stem), date.fromisoformat(tifs[-1].stem)


def search(bbox, start, end):
    body = {"collections": ["sentinel-2-l2a"], "bbox": bbox, "limit": 50,
            "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": 30}}}
    r = requests.post(STAC, json=body, timeout=60); r.raise_for_status()
    return sorted(r.json()["features"], key=lambda f: f["properties"]["eo:cloud_cover"])


def read_band(href, grid, res_div, resampling, ovr=None):
    """Read the fire window reprojected to the fire grid at 375/res_div m. `ovr` selects a COG overview
    level (0 = 2x, 1 = 4x coarser) so only ~40 m data is transferred instead of 10 m."""
    t = grid["transform"]
    dst_t = rasterio.Affine(t.a / res_div, t.b, t.c, t.d, t.e / res_div, t.f)
    kw = {} if ovr is None else {"overview_level": ovr}
    with rasterio.open(href, **kw) as src, WarpedVRT(src, crs=grid["crs"], transform=dst_t, width=grid["width"] * res_div,
                                               height=grid["height"] * res_div, resampling=resampling) as vrt:
        return vrt.read(1).astype(np.float32)


def nbr(item, grid):
    p = item["properties"]
    off = -1000.0 if float(p.get("s2:processing_baseline", "0") or 0) >= 4.0 else 0.0
    a = item["assets"]
    nir = (read_band(a["nir"]["href"], grid, FINE, Resampling.average, ovr=1) + off) / 1e4
    swir = (read_band(a["swir22"]["href"], grid, FINE, Resampling.average, ovr=0) + off) / 1e4
    scl = read_band(a["scl"]["href"], grid, FINE, Resampling.nearest, ovr=0)
    out = (nir - swir) / np.clip(nir + swir, 1e-6, None)
    out[np.isin(scl, list(BAD_SCL)) | (nir <= 0) | (swir <= 0)] = np.nan  # non-positive reflectance -> invalid
    return out


def best_nbr(items, grid, max_try=12):
    """Least-cloudy scene first; fill remaining gaps from the next scenes (same window)."""
    acc, used = None, []
    for it in items[:max_try]:
        try:
            v = nbr(it, grid)
        except Exception as e:  # noqa: BLE001 - tile may not cover the window
            print("  skip", it["id"], type(e).__name__, flush=True); continue
        acc = v if acc is None else np.where(np.isnan(acc), v, acc); used.append(it["id"])
        if np.isnan(acc).mean() < 0.02:
            break
    return acc, used


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    OUT.mkdir(parents=True, exist_ok=True)
    folds = json.load(open(ROOT / "graphs" / "folds.json"))
    import torch
    scored = []
    for g in folds:
        for fire in g:
            ss = torch.load(ROOT / "graphs" / "samples" / f"{fire}.pt", weights_only=False)
            scored.append((sum(float(s["y"][s["score"]].sum()) for s in ss), fire))
    picks = [f for _, f in sorted(scored, reverse=True)[:n]]
    extents = {}
    for fire in picks:  # burned extent (rows/cols) over the whole event, from the graph samples
        ss = torch.load(ROOT / "graphs" / "samples" / f"{fire}.pt", weights_only=False)
        r = np.concatenate([s["rows"].numpy()[(s["x"][-1, :, -2].float() > 0).numpy() | (s["y"].numpy() > 0)] for s in ss])
        c = np.concatenate([s["cols"].numpy()[(s["x"][-1, :, -2].float() > 0).numpy() | (s["y"].numpy() > 0)] for s in ss])
        extents[fire] = (int(r.min()), int(r.max()) + 1, int(c.min()), int(c.max()) + 1)
    meta = {}
    with rasterio.Env(**ENV):
        for fire in picks:
            if (OUT / f"{fire}.npz").exists():
                print(fire, "cached"); continue
            full, d0, d1 = fire_grid(fire)
            H, W = full["height"], full["width"]
            r0, r1, c0, c1 = extents[fire]; PAD = 8  # read only the burned extent + 3 km margin
            r0, r1, c0, c1 = max(r0 - PAD, 0), min(r1 + PAD, H), max(c0 - PAD, 0), min(c1 + PAD, W)
            t = full["transform"] * rasterio.Affine.translation(c0, r0)
            grid = dict(crs=full["crs"], transform=t, width=c1 - c0, height=r1 - r0)
            west, south, east, north = rasterio.transform.array_bounds(grid["height"], grid["width"], t)
            bbox = list(transform_bounds(grid["crs"], "EPSG:4326", west, south, east, north))
            pre, upre = best_nbr(search(bbox, d0 - timedelta(days=60), d0 - timedelta(days=1)), grid)
            post, upost = best_nbr(search(bbox, d1 + timedelta(days=1), d1 + timedelta(days=60)), grid)
            if pre is None or post is None:
                print(fire, "no usable scenes"); continue
            sub = pre - post
            sub[np.abs(sub) > 2] = np.nan  # |dNBR| <= 2 by construction; larger values are artefacts
            dnbr = np.full((H * FINE, W * FINE), np.nan, np.float32)
            dnbr[r0 * FINE:r1 * FINE, c0 * FINE:c1 * FINE] = sub
            with np.errstate(all="ignore"):
                coarse = np.nanmean(dnbr.reshape(H, FINE, W, FINE), axis=(1, 3))
            np.savez_compressed(OUT / f"{fire}.npz", dnbr_fine=dnbr.astype(np.float16), dnbr=coarse.astype(np.float32))
            meta[fire] = {"pre_scenes": upre, "post_scenes": upost, "first_day": str(d0), "last_day": str(d1),
                          "window_rows_cols": [r0, r1, c0, c1], "valid_frac": float(np.isfinite(sub).mean())}
            print(fire, meta[fire], flush=True)
    mp = OUT / "scenes.json"
    old = json.load(open(mp)) if mp.exists() else {}
    json.dump({**old, **meta}, open(mp, "w"), indent=1)


if __name__ == "__main__":
    main()
