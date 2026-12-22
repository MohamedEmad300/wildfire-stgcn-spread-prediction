"""Adjacency figure, pipeline diagram, held-out spread maps, demo sequence.

  python figures/make_figures.py
Spread maps use the E2 model of the fold in which the fire is a TEST fire (genuinely held out).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.nets import STGCN  # noqa: E402
from train.common import folds  # noqa: E402
from train.run import graph_batch  # noqa: E402

OUT = ROOT / "figures"
SAMPLES = ROOT / "graphs" / "samples"


def adjacency():
    fire = sorted(SAMPLES.glob("*.pt"))[0]
    s = max(torch.load(fire, weights_only=False), key=lambda q: len(q["y"]) if len(q["y"]) < 600 else 0)
    r, c = s["rows"].numpy(), s["cols"].numpy()
    ei, w = s["edge_index"].numpy(), s["wind"][-1].numpy()
    burned = s["x"][-1, :, -2].float().numpy()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(c, r, s=6, c=np.where(burned > 0, "#d33", "#999"), zorder=2)
    top = w > np.quantile(w[w > 0], 0.5) if (w > 0).any() else np.zeros_like(w, bool)
    for k in np.nonzero(top)[0][::3]:
        a, b = ei[:, k]
        ax.annotate("", (c[b], r[b]), (c[a], r[a]), arrowprops=dict(arrowstyle="->", color="#2b6cb0", lw=0.6))
    ax.invert_yaxis(); ax.set_aspect("equal")
    wd = float(s["x"][-1, :, 3].float().nanmean())
    ax.set_title(f"{s['fire']}  {s['date']}: front-zone nodes (red = burned)\n"
                 f"blue = strongest wind edges; mean wind FROM {wd:.0f}° (arrows should point downwind)", fontsize=9)
    ax.set_xlabel("column (375 m cells, east →)"); ax.set_ylabel("row (south ↓)")
    fig.tight_layout(); fig.savefig(OUT / "adjacency.png", dpi=150); plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(11, 2.2)); ax.axis("off")
    boxes = ["WildfireSpreadTS\n375 m daily GeoTIFFs\n(VIIRS fire, weather,\nNDVI, terrain, land cover)",
             "Per-fire cubes\n+ cumulative burn state\n+ next-day label",
             "Front-zone graph\n8-neighbour edges\n+ directed wind edges\n(4 daily snapshots)",
             "STGCN\n2×GCNConv(64) per snapshot\n→ GRU → linear",
             "Next-day spread map\n(nodes → grid)"]
    for i, t in enumerate(boxes):
        ax.text(0.1 + i * 0.2, 0.5, t, ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round", fc="#eef3fb", ec="#2b6cb0"))
        if i:
            ax.annotate("", (0.1 + i * 0.2 - 0.085, 0.5), (0.1 + (i - 1) * 0.2 + 0.085, 0.5), arrowprops=dict(arrowstyle="->"))
    fig.savefig(OUT / "pipeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def predict_fire(fire):
    k = next(i for i, f in enumerate(folds()) if fire in f)
    st = torch.load(ROOT / "models" / "checkpoints" / "E2" / f"fold{k}" / "best.pt", weights_only=False)
    thr = json.load(open(ROOT / "eval" / "results" / f"E2_fold{k}.json"))["test"]["threshold"]
    cfg = st["cfg"]
    import train.run as run
    run.N_CONT = st["mean"].shape[-1]  # normally set in run.main(); = number of continuous features
    samples = torch.load(SAMPLES / f"{fire}.pt", weights_only=False)
    m = STGCN(samples[0]["x"].shape[-1], cfg["hidden"]).cuda(); m.load_state_dict(st["model"]); m.eval()
    out = []
    for s in samples:
        with torch.no_grad():
            p = torch.sigmoid(m(*graph_batch(s, cfg, st["mean"], st["std"]))).cpu().numpy()
        H, W = s["shape"]; r, c = s["rows"].long().numpy(), s["cols"].long().numpy()
        burned = np.zeros((H, W)); true = np.zeros((H, W)); pred = np.zeros((H, W))
        burned[r, c] = s["x"][-1, :, -2].float().numpy()
        sc = s["score"].numpy()
        true[r[sc], c[sc]] = s["y"].numpy()[sc]; pred[r[sc], c[sc]] = p[sc] >= thr
        out.append((s, burned, true, pred, k))
    return out


def panel(ax, s, burned, true, pred, k):
    img = np.ones(burned.shape + (3,))
    img[burned > 0] = (0.35, 0.35, 0.35)
    img[(true > 0) & (pred > 0)] = (0.1, 0.6, 0.1)   # hit
    img[(true > 0) & (pred == 0)] = (0.9, 0.6, 0.0)  # missed
    img[(true == 0) & (pred > 0)] = (0.2, 0.4, 0.9)  # false alarm
    rr, cc = np.nonzero(burned + true + pred)
    if len(rr):
        pad = 8
        ax.set_xlim(max(cc.min() - pad, 0), cc.max() + pad); ax.set_ylim(rr.max() + pad, max(rr.min() - pad, 0))
    ax.imshow(img, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{s['fire']}\ninput to {s['date']} → next day | test fold {k}", fontsize=7)


def spread_maps():
    import matplotlib.patches as mp
    res = {f: json.load(open(ROOT / "eval" / "results" / f"E2_fold{f}.json")) for f in range(5)}
    fires = []
    for f in range(5):
        fires += res[f]["test_fires"]
    # pick 3 held-out fires with most new-burn cells
    scored = []
    for fire in fires:
        ss = torch.load(SAMPLES / f"{fire}.pt", weights_only=False)
        scored.append((sum(float(s["y"][s["score"]].sum()) for s in ss), fire))
    pick = [f for _, f in sorted(scored, reverse=True)[:3]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, fire in zip(axes, pick):
        seq = predict_fire(fire)
        best = max(seq, key=lambda q: q[2].sum())
        panel(ax, *best)
    fig.legend(handles=[mp.Patch(color=c, label=l) for c, l in [((0.35,) * 3, "burned at input day"), ((0.1, 0.6, 0.1), "correct spread"),
               ((0.9, 0.6, 0.0), "missed spread"), ((0.2, 0.4, 0.9), "false alarm")]], loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("E2 STGCN: predicted vs true next-day spread on HELD-OUT fires (1-day horizon)", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95)); fig.savefig(OUT / "spread_maps.png", dpi=150); plt.close(fig)

    seq = predict_fire(pick[0])
    n = len(seq); cols = min(n, 4); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, q in zip(axes.flat, seq):
        ax.axis("on"); panel(ax, *q)
    fig.suptitle(f"Demo sequence, held-out fire {pick[0]} (green hit, orange miss, blue false alarm)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "demo_sequence.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    adjacency(); pipeline(); spread_maps()
    print("figures written to", OUT)
