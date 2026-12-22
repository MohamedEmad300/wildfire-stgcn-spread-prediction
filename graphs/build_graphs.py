"""Build graph samples from fire cubes.

Sample at prediction day t (inputs t-3..t, label = newly burned on day t+1):
  nodes      = cells within FRONT_RADIUS cells of the burned area at t (front zone, incl. burned cells)
  score mask = nodes still unburned at t   (loss + metrics only here)
  y          = node burns on day t+1
  edges      = 8-neighbour, directed both ways; prox weight = 1/distance
  wind[k]    = max(0, cos(theta)) * wind_speed(source) for snapshot k
               theta = angle between wind *to*-direction and displacement source->dest
Raw (unnormalised) features are stored; normalisation uses train-fold stats at load time.
Also writes graphs/folds.json (5 fire-grouped folds, seed 42).
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
import os  # noqa: E402
SFX = f"_{os.environ['WILDFIRE_HORIZON']}" if os.environ.get("WILDFIRE_HORIZON") else ""  # 6h pipeline: D-007
CUBES = ROOT / "data" / f"cubes{SFX}"
OUT = ROOT / "graphs" / f"samples{SFX}"
FRONT_RADIUS = 5  # cells (~1.9 km at 375 m); captures ~61% of next-day new burn (vs 53% at 3)
T_IN = 4
OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def edges_for(rows, cols, shape):
    H, W = shape
    lut = -np.ones(shape, dtype=np.int64)
    lut[rows, cols] = np.arange(len(rows))
    src, dst, dr, dc = [], [], [], []
    for r, c in OFFS:
        rr, cc = rows + r, cols + c
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        j = np.full(len(rows), -1)
        j[ok] = lut[rr[ok], cc[ok]]
        m = j >= 0
        src.append(np.nonzero(m)[0]); dst.append(j[m])
        dr.append(np.full(m.sum(), r)); dc.append(np.full(m.sum(), c))
    return np.concatenate(src), np.concatenate(dst), np.concatenate(dr), np.concatenate(dc)


def wind_weights(src, dr, dc, wind_from_deg, speed):
    """wind_from_deg, speed: per-node arrays. Returns per-edge weight."""
    to = np.deg2rad(wind_from_deg[src] + 180.0)
    wx, wy = np.sin(to), np.cos(to)          # east, north components of travel direction
    dx, dy = dc.astype(float), -dr.astype(float)  # raster rows increase southwards
    n = np.hypot(dx, dy)
    cos = (wx * dx + wy * dy) / n
    return np.maximum(0.0, cos) * np.nan_to_num(speed[src])


def build_fire(path: Path):
    z = np.load(path)
    feats, fire, burned = z["feats"].astype(np.float32), z["fire"], z["burned"]
    wdir, wspd = z["wind_from_deg"].astype(np.float32), z["wind_speed"].astype(np.float32)
    D, C, H, W = feats.shape
    samples = []
    for t in range(T_IN - 1, D - 1):
        b = burned[t].astype(bool)
        if not b.any():
            continue
        zone = binary_dilation(b, iterations=FRONT_RADIUS)
        rows, cols = np.nonzero(zone)
        unburned = ~b[rows, cols]
        if unburned.sum() == 0:
            continue
        y = (burned[t + 1].astype(bool) & ~b)[rows, cols]
        src, dst, dr, dc = edges_for(rows, cols, (H, W))
        days = list(range(t - T_IN + 1, t + 1))
        x = np.stack([
            np.concatenate([feats[d][:, rows, cols].T,
                            burned[d][rows, cols, None], fire[d][rows, cols, None]], 1)
            for d in days])  # [T, N, C+2]
        wind = np.stack([wind_weights(src, dr, dc, wdir[d][rows, cols], wspd[d][rows, cols]) for d in days])
        samples.append({
            "fire": path.stem, "t": t, "date": str(z["dates"][t]), "shape": (H, W),
            "rows": torch.from_numpy(rows.astype(np.int32)), "cols": torch.from_numpy(cols.astype(np.int32)),
            "x": torch.from_numpy(x).half(),
            "edge_index": torch.from_numpy(np.stack([src, dst])),
            "prox": torch.from_numpy(1.0 / np.hypot(dr, dc)).float(),
            "wind": torch.from_numpy(wind).float(),
            "y": torch.from_numpy(y.astype(np.float32)),
            "score": torch.from_numpy(unburned),
        })
    return samples


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fires = []
    for p in sorted(CUBES.glob("*.npz")):
        s = build_fire(p)
        if s:
            torch.save(s, OUT / f"{p.stem}.pt")
            fires.append(p.stem)
            print(p.stem, len(s), "samples, nodes",
                  int(np.mean([len(q["y"]) for q in s])), "pos", int(sum(q["y"].sum() for q in s)))
    random.Random(42).shuffle(fires)
    folds = [sorted(fires[i::5]) for i in range(5)]
    assert len(set(sum(folds, []))) == len(fires)
    json.dump(folds, open(ROOT / "graphs" / f"folds{SFX}.json", "w"), indent=1)
    print(len(fires), "fires ->", [len(f) for f in folds])


if __name__ == "__main__":
    main()
