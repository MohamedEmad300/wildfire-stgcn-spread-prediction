"""6-hour horizon data (Objective 2): GOES ABI fire detections every 6 h + hourly ERA5 wind.

Sources (open, no key):
  - GOES-16/17 ABI L2 Fire/Hot Spot Characterization, CONUS (ABI-L2-FDCC, every 5 min, ~2 km),
    NOAA Open Data on AWS: https://noaa-goes16.s3.amazonaws.com, https://noaa-goes17.s3.amazonaws.com
    GOES-17 (West) is used for fires west of 105 W from 2019 on; GOES-16 (East) otherwise.
  - ERA5 hourly 10 m wind via the Open-Meteo archive API (one series per fire, at the fire centre).

For each fire in the WildfireSpreadTS subset and each 6-hour UTC window (00, 06, 12, 18 Z) of its days:
  fire[s]   = any GOES fire detection (mask codes 10-15, 30-35) in the window, sampled every `every` minutes,
              read at every 375 m cell centre (nearest GOES pixel; GOES pixels are ~2 km, so labels are blocky)
  burned[s] = cumulative max of fire, OR the VIIRS cumulative burned area of the previous day (known at s)
  feats[s]  = the daily WildfireSpreadTS features of that day, with wind speed / direction (and sin/cos)
              replaced by the ERA5 window mean (vector mean)
Writes data/cubes_6h/<fire>.npz in the same format as data/build_cubes.py, so the rest of the pipeline
runs unchanged with WILDFIRE_HORIZON=6h:

  python data/goes_6h.py [n_fires] [every_minutes]        (defaults 15 fires, every 60 min)
  set WILDFIRE_HORIZON=6h ; python graphs/build_graphs.py ; python train/run.py --exp E2 --fold 0
"""
import io
import json
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
import rasterio
import requests
from rasterio.warp import transform

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "wsts"
CUBES = ROOT / "data" / "cubes"
OUT = ROOT / "data" / "cubes_6h"
FIRE_CODES = np.array([10, 11, 12, 13, 14, 15, 30, 31, 32, 33, 34, 35])
S3NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
SESSION = requests.Session()


def get(url, **kw):
    for k in range(6):
        try:
            r = SESSION.get(url, timeout=60, **kw)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        import time; time.sleep(2 ** k)  # noqa: E702
    raise RuntimeError(f"failed: {url}")


def list_scans(sat, t0, every):
    """Keys of FDCC scans in the hour starting at t0, one every `every` minutes."""
    bucket = f"https://noaa-goes{sat}.s3.amazonaws.com"
    prefix = f"ABI-L2-FDCC/{t0:%Y}/{t0.timetuple().tm_yday:03d}/{t0:%H}/"
    root = ET.fromstring(get(f"{bucket}/?list-type=2&prefix={prefix}").content)
    keys = sorted(c.find(f"{S3NS}Key").text for c in root.iter(f"{S3NS}Contents"))
    picked, last = [], -10_000
    for k in keys:  # ..._sYYYYJJJHHMMSSS_...
        mm = int(k.split("_s")[1][9:11])
        if mm - last >= every:
            picked.append(f"{bucket}/{k}"); last = mm
    return picked


def goes_geometry(h):
    p = h["goes_imager_projection"].attrs
    g = {k: float(np.ravel(p[k])[0]) for k in ("perspective_point_height", "semi_major_axis", "semi_minor_axis",
                                                "longitude_of_projection_origin")}
    ax = {}
    for v in ("x", "y"):
        d = h[v]; ax[v] = d[:] * float(np.ravel(d.attrs["scale_factor"])[0]) + float(np.ravel(d.attrs["add_offset"])[0])
    return g, ax["x"], ax["y"]


def latlon_to_scan(lat, lon, g):
    """GOES-R fixed-grid forward projection (GOES-R PUG vol. 4, sect. 4.2.8)."""
    req, rpol = g["semi_major_axis"], g["semi_minor_axis"]
    H = g["perspective_point_height"] + req
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    lon0 = np.deg2rad(g["longitude_of_projection_origin"])
    e2 = (req ** 2 - rpol ** 2) / req ** 2
    latc = np.arctan((rpol ** 2 / req ** 2) * np.tan(lat))
    rc = rpol / np.sqrt(1 - e2 * np.cos(latc) ** 2)
    sx = H - rc * np.cos(latc) * np.cos(lon - lon0)
    sy = -rc * np.cos(latc) * np.sin(lon - lon0)
    sz = rc * np.sin(latc)
    return np.arcsin(-sy / np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)), np.arctan(sz / sx)


def fire_grid(fire):
    year, fid = fire.split("_", 1)
    tifs = sorted((RAW / year / fid).glob("*.tif"))
    with rasterio.open(tifs[0]) as src:
        H, W, t, crs = src.height, src.width, src.transform, src.crs
    rr, cc = np.mgrid[0:H, 0:W]
    xs, ys = rasterio.transform.xy(t, rr.ravel(), cc.ravel())
    lon, lat = transform(crs, "EPSG:4326", xs, ys)
    return (H, W), np.array(lat).reshape(H, W), np.array(lon).reshape(H, W)


class GoesSampler:
    """Caches the cell -> GOES pixel index (fixed grid, constant per satellite)."""

    def __init__(self, lat, lon):
        self.lat, self.lon, self.idx = lat, lon, None

    def fire_mask(self, url):
        with h5py.File(io.BytesIO(get(url).content), "r") as h:
            if self.idx is None:
                g, xg, yg = goes_geometry(h)
                x, y = latlon_to_scan(self.lat, self.lon, g)
                xi = np.clip(np.rint((x - xg[0]) / (xg[1] - xg[0])).astype(int), 0, len(xg) - 1)
                yi = np.clip(np.rint((y - yg[0]) / (yg[1] - yg[0])).astype(int), 0, len(yg) - 1)
                self.idx = (yi, xi)
            m = h["Mask"][...]
        return np.isin(m[self.idx], FIRE_CODES)


def era5_wind(lat, lon, d0, d1):
    r = get("https://archive-api.open-meteo.com/v1/archive", params={
        "latitude": round(float(lat), 4), "longitude": round(float(lon), 4), "start_date": d0.isoformat(),
        "end_date": d1.isoformat(), "hourly": "wind_speed_10m,wind_direction_10m", "wind_speed_unit": "ms",
        "timezone": "UTC"}).json()["hourly"]
    t = [datetime.fromisoformat(s).replace(tzinfo=timezone.utc) for s in r["time"]]
    return t, np.array(r["wind_speed_10m"], float), np.array(r["wind_direction_10m"], float)


def window_wind(times, spd, dirn, t0):
    sel = [(t0 <= t < t0 + timedelta(hours=6)) for t in times]
    s, d = spd[sel], np.deg2rad(dirn[sel])
    u, v = np.nanmean(s * np.sin(d)), np.nanmean(s * np.cos(d))  # vector mean of the "from" direction
    return float(np.hypot(u, v)), float(np.rad2deg(np.arctan2(u, v)) % 360)


def build(fire, every):
    z = np.load(CUBES / f"{fire}.npz")
    feats_d, burned_d, names = z["feats"], z["burned"], list(z["feat_names"])
    days = [datetime.fromisoformat(s).replace(tzinfo=timezone.utc) for s in z["dates"]]
    (H, W), lat, lon = fire_grid(fire)
    clat, clon = float(lat.mean()), float(lon.mean())
    sat = 17 if (days[0].year >= 2019 and clon < -105) else 16
    sampler = GoesSampler(lat, lon)
    wt, ws, wd = era5_wind(clat, clon, days[0].date(), days[-1].date())
    steps = [d + timedelta(hours=h) for d in days for h in (0, 6, 12, 18)]
    with ThreadPoolExecutor(8) as ex:  # list scans per hour
        hours = {s + timedelta(hours=k): None for s in steps for k in range(6)}
        for hr, keys in zip(hours, ex.map(lambda t: list_scans(sat, t, every), hours)):
            hours[hr] = keys
        urls = sorted({u for v in hours.values() for u in v})
        masks = dict(zip(urls, ex.map(sampler.fire_mask, urls[:1]))) if urls else {}
        masks.update(dict(zip(urls[1:], ex.map(sampler.fire_mask, urls[1:]))))
    fmask = np.zeros((len(steps), H, W), np.uint8)
    feats = np.repeat(feats_d, 4, axis=0).astype(np.float32)
    js, jd = names.index("wind speed"), names.index("wind direction")
    jsin, jcos = names.index("wind direction_sin"), names.index("wind direction_cos")
    wspd, wdir = np.zeros(len(steps), np.float32), np.zeros(len(steps), np.float32)
    for i, s in enumerate(steps):
        for k in range(6):
            for u in hours[s + timedelta(hours=k)]:
                fmask[i] |= masks[u]
        sp, dr = window_wind(wt, ws, wd, s)
        wspd[i], wdir[i] = sp, dr
        feats[i, js], feats[i, jd] = sp, dr
        feats[i, jsin], feats[i, jcos] = np.sin(np.deg2rad(dr)), np.cos(np.deg2rad(dr))
    prev_viirs = np.concatenate([np.zeros((1, H, W), np.uint8), burned_d[:-1]])  # VIIRS burned up to day d-1
    burned = np.maximum.accumulate(fmask, axis=0) | np.repeat(prev_viirs, 4, axis=0)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{fire}.npz", feats=feats.astype(np.float16),
                        fire=fmask, burned=burned.astype(np.uint8),
                        wind_from_deg=np.broadcast_to(wdir[:, None, None], (len(steps), H, W)).astype(np.float16),
                        wind_speed=np.broadcast_to(wspd[:, None, None], (len(steps), H, W)).astype(np.float16),
                        dates=np.array([f"{s:%Y-%m-%dT%HZ}" for s in steps]), feat_names=np.array(names))
    return {"satellite": f"GOES-{sat}", "steps": len(steps), "scans": len(urls),
            "fire_cells_per_step": float(fmask.reshape(len(steps), -1).sum(1).mean())}


def pick_fires(n):
    fires = []
    for p in sorted(CUBES.glob("*.npz")):
        year = int(p.stem[:4])
        if year < 2019:
            continue
        (H, W), lat, lon = fire_grid(p.stem)
        if float(lon.mean()) < -105:  # GOES-West coverage
            fires.append(p.stem)
    rng = np.random.default_rng(42); rng.shuffle(fires)
    return sorted(fires[:n])


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    every = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    fires = pick_fires(n) if n > 0 else []
    meta_p = OUT / "goes_meta.json"
    meta = json.load(open(meta_p)) if meta_p.exists() else {}
    for f in fires:
        if (OUT / f"{f}.npz").exists():
            print(f, "cached"); continue
        meta[f] = build(f, every); print(f, meta[f], flush=True)
        OUT.mkdir(parents=True, exist_ok=True); json.dump(meta, open(meta_p, "w"), indent=1)


if __name__ == "__main__":
    main()
