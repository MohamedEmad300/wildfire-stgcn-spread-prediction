"""Stack each fire's daily WildfireSpreadTS GeoTIFFs into one compressed cube.

Output data/cubes/<fire>.npz:
  feats  float16 [D, C, H, W]  selected input features (raw units)
  fire   uint8   [D, H, W]     active-fire detection on day d
  burned uint8   [D, H, W]     cumulative burned/burning state up to and including day d
  wind_from_deg float16 [D, H, W] ; wind_speed float16 [D, H, W]
  dates, feat_names
"""
import json
from pathlib import Path

import numpy as np
import rasterio

RAW = Path(__file__).parent / "raw" / "wsts"
OUT = Path(__file__).parent / "cubes"

# Inputs used by both models (names as in the GeoTIFF band descriptions).
FEATURES = [
    "NDVI_last", "total precipitation", "wind speed", "wind direction", "minimum temperature",
    "maximum temperature", "specific humidity", "slope", "aspect", "elevation",
    "energy release component", "pdsi",
    # v2 additions (already in the files): VIIRS bands and next-day weather forecast
    "M11", "I1", "I2", "total_precipitation_surface_sum", "forecast wind speed",
    "forecast wind direction", "forecast temperature", "forecast specific humidity",
]
FIRE_BAND = "active fire"
LANDCOVER_BAND = "LC_Type1"
N_LC = 17


def band_index(descs, name):
    lower = [(d or "").lower() for d in descs]
    if name.startswith("total_precipitation_surface"):  # named _sum or _last depending on file
        hits = [i for i, d in enumerate(lower) if d.startswith("total_precipitation_surface")]
        if hits:
            return hits[0]
    if name.lower() not in lower:
        raise KeyError(f"band {name!r} not in {descs}")
    return lower.index(name.lower())


def build(fire_dir: Path):
    files = sorted(fire_dir.glob("*.tif"))
    days = []
    for f in files:
        with rasterio.open(f) as src:
            a = src.read().astype(np.float32)
            descs = src.descriptions
        days.append(a)
    arr = np.stack(days)  # [D, B, H, W]
    idx = [band_index(descs, n) for n in FEATURES]
    feats = arr[:, idx]
    # aspect / wind direction -> sin, cos ; landcover -> one-hot (static, from day 0)
    names = list(FEATURES)
    for circ in ["wind direction", "aspect", "forecast wind direction"]:
        j = names.index(circ)
        rad = np.deg2rad(feats[:, j])
        feats = np.concatenate([feats, np.sin(rad)[:, None], np.cos(rad)[:, None]], 1)
        names += [f"{circ}_sin", f"{circ}_cos"]
    lc = np.nan_to_num(arr[:, band_index(descs, LANDCOVER_BAND)]).astype(int).clip(0, N_LC)
    onehot = (lc[:, None] == np.arange(1, N_LC + 1)[None, :, None, None]).astype(np.float32)
    feats = np.concatenate([feats, onehot], 1)
    names += [f"lc_{k}" for k in range(1, N_LC + 1)]

    af = arr[:, band_index(descs, FIRE_BAND)]
    fire = (np.nan_to_num(af) > 0).astype(np.uint8)
    burned = np.maximum.accumulate(fire, axis=0)
    np.savez_compressed(
        OUT / f"{fire_dir.parent.name}_{fire_dir.name}.npz",
        feats=feats.astype(np.float16), fire=fire, burned=burned,
        wind_from_deg=feats[:, names.index("wind direction")].astype(np.float16),
        wind_speed=feats[:, names.index("wind speed")].astype(np.float16),
        dates=np.array([f.stem for f in files]), feat_names=np.array(names),
    )
    return arr.shape


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import sys
    lst = sys.argv[1] if len(sys.argv) > 1 else RAW.parent / "wsts_subset_fires.json"
    fires = json.load(open(lst))
    for f in fires:
        if len(list((RAW / f).glob("*.tif"))) < 6:
            print(f, "incomplete, skipped")
            continue
        shape = build(RAW / f)
        print(f, shape)


if __name__ == "__main__":
    main()
