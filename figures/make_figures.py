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
from train.common import SFX, folds  # noqa: E402
from train.run import graph_batch  # noqa: E402

OUT = ROOT / "figures"
SAMPLES = ROOT / "graphs" / f"samples{SFX}"
RES = ROOT / "eval" / f"results{SFX}"
HORIZON_TXT = "6 h" if SFX == "_6h" else "next day"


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
    import networkx as nx
    G = nx.DiGraph(); G.add_nodes_from(range(len(r))); G.add_edges_from(ei.T.tolist())
    wcc = nx.number_weakly_connected_components(G)
    ax.set_title(f"{s['fire']}  {s['date']}: front-zone nodes (red = burned); "
                 f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges, {wcc} component(s)\n"
                 f"blue = strongest wind edges; mean wind FROM {wd:.0f}° (arrows should point downwind)", fontsize=9)
    ax.set_xlabel("column (375 m cells, east →)"); ax.set_ylabel("row (south ↓)")
    fig.tight_layout(); fig.savefig(OUT / "adjacency.png", dpi=150); plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(11, 2.2)); ax.axis("off")
    boxes = ["WildfireSpreadTS\n375 m daily GeoTIFFs\n(VIIRS fire, weather,\nNDVI, terrain, land cover)",
             "Per-fire cubes\n+ cumulative burn state\n+ next-day label",
             "Front-zone graph\nk-NN (8-neighbour) edges\n+ directed wind edges\n(+ wind corridors, E7)\n(4 daily snapshots)",
             "STGCN\nGCNConv layers per snapshot\n(2 in E2, 4 in E6/E7)\n→ GRU → linear",
             "Next-day spread map\n(nodes → grid)"]
    for i, t in enumerate(boxes):
        ax.text(0.1 + i * 0.2, 0.5, t, ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round", fc="#eef3fb", ec="#2b6cb0"))
        if i:
            ax.annotate("", (0.1 + i * 0.2 - 0.085, 0.5), (0.1 + (i - 1) * 0.2 + 0.085, 0.5), arrowprops=dict(arrowstyle="->"))
    fig.savefig(OUT / "pipeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def predict_fire(fire, exp="E2", with_prob=False):
    """Predictions of `exp` (an STGCN experiment) for `fire`, using the model of the fold in which
    the fire is a TEST fire."""
    k = next(i for i, f in enumerate(folds()) if fire in f)
    res = json.load(open(RES / f"{exp}_fold{k}.json"))
    st = torch.load(ROOT / "models" / f"checkpoints{SFX}" / res.get("source_run", exp) / f"fold{k}" / "best.pt", weights_only=False)
    thr, cfg = res["test"]["threshold"], st["cfg"]
    import train.run as run
    run.N_CONT = st["mean"].shape[-1]  # normally set in run.main(); = number of continuous features
    samples = torch.load(SAMPLES / f"{fire}.pt", weights_only=False)
    m = STGCN(samples[0]["x"].shape[-1], cfg["hidden"], layers=cfg.get("layers", 2)).cuda()
    m.load_state_dict(st["model"]); m.eval()
    out = []
    for s in samples:
        with torch.no_grad():
            p = torch.sigmoid(m(*graph_batch(s, cfg, st["mean"], st["std"])).float()).cpu().numpy()
        H, W = s["shape"]; r, c = s["rows"].long().numpy(), s["cols"].long().numpy()
        burned = np.zeros((H, W)); true = np.zeros((H, W)); pred = np.zeros((H, W)); prob = np.zeros((H, W))
        burned[r, c] = s["x"][-1, :, -2].float().numpy()
        sc = s["score"].numpy()
        true[r[sc], c[sc]] = s["y"].numpy()[sc]; pred[r[sc], c[sc]] = p[sc] >= thr; prob[r[sc], c[sc]] = p[sc]
        out.append((s, burned, true, pred, k, prob) if with_prob else (s, burned, true, pred, k))
    return out


SEV_EDGES = [-np.inf, 0.10, 0.27, 0.44, 0.66, np.inf]
SEV_NAMES = ["unburned", "low", "mod-low", "mod-high", "high"]
SEV_COLORS = ["#1a9850", "#fee08b", "#fdae61", "#f46d43", "#a50026"]


def severity_maps(exp=None):
    """Sentinel-2 dNBR burn severity (data/s2_severity.py) for held-out fires, with the STGCN's
    predicted next-day spread (union over all days) and the VIIRS burned extent."""
    from matplotlib.colors import ListedColormap
    import matplotlib.patches as mp
    exp = exp or ("E7" if (RES / "E7_fold0.json").exists() else "E6")
    files = sorted((ROOT / "data" / "s2").glob("*.npz"))
    if not files:
        print("no Sentinel-2 severity data; skipping severity maps"); return
    rows, table = [], ["# Burn severity (Sentinel-2 dNBR) of predicted vs observed spread, held-out fires", "",
                       f"Model: {exp} (test-fold model for each fire). dNBR classes after Key & Benson (2006).", "",
                       "| Fire | VIIRS-burned cells: mean dNBR | correctly predicted spread: mean dNBR | missed spread: mean dNBR "
                       "| false alarms: mean dNBR | false alarms with dNBR ≥ 0.10 |", "|---|---|---|---|---|---|"]
    for fz in files:
        fire = fz.stem
        z = np.load(fz); dn, fine = z["dnbr"].astype(float), z["dnbr_fine"].astype(float)
        seq = predict_fire(fire, exp)
        burned_end = np.zeros_like(dn, bool); hit = np.zeros_like(dn, bool); miss = hit.copy(); fa = hit.copy()
        for s, b, t, p, k in seq:
            burned_end |= (b > 0) | (t > 0)
            hit |= (t > 0) & (p > 0); miss |= (t > 0) & (p == 0); fa |= (t == 0) & (p > 0)
        fa &= ~burned_end  # a false alarm on a day can be burned later; count only never-burned cells
        if not np.nanmean(dn[burned_end]) > 0.10:  # burned area shows no burn signal -> scene pair unusable
            table.append(f"| {fire} | {np.nanmean(dn[burned_end]):.2f} | excluded: no burn signal inside the VIIRS-burned area (smoke/haze or cloud in the scene pair) | | | |")
            continue
        mean = lambda m: f"{np.nanmean(dn[m]):.2f}" if m.any() else "–"  # noqa: E731
        fa_burn = f"{np.nanmean(dn[fa] >= 0.10) * 100:.0f}%" if fa.any() else "–"
        table.append(f"| {fire} | {mean(burned_end)} | {mean(hit)} | {mean(miss)} | {mean(fa)} | {fa_burn} |")
        rows.append((fire, fine, burned_end, hit, miss, fa, k))
    (ROOT / "eval" / "severity_table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))

    rows = rows[:3]
    fig, axes = plt.subplots(2, len(rows), figsize=(4.2 * len(rows), 8.4), squeeze=False)
    cmap = ListedColormap(SEV_COLORS)
    for j, (fire, fine, burned_end, hit, miss, fa, k) in enumerate(rows):
        cls = np.digitize(fine, SEV_EDGES[1:-1]).astype(float); cls[np.isnan(fine)] = np.nan
        rr, cc = np.nonzero(burned_end | fa); pad = 6; F = fine.shape[0] // burned_end.shape[0]
        ext = (0, burned_end.shape[1], burned_end.shape[0], 0)
        for i in range(2):
            ax = axes[i, j]
            ax.imshow(cls, cmap=cmap, vmin=-0.5, vmax=4.5, extent=ext, interpolation="nearest")
            if i == 0:
                Hc, Wc = burned_end.shape
                ax.contour(np.arange(Wc) + 0.5, np.arange(Hc) + 0.5, burned_end.astype(float), levels=[0.5], colors="k", linewidths=0.8)
                ax.set_title(f"{fire} (test fold {k})\nS2 dNBR severity; black = VIIRS burned extent", fontsize=7)
            else:
                ov = np.zeros(burned_end.shape + (4,))
                ov[hit] = (0.0, 0.0, 0.0, 0.9); ov[miss] = (0.0, 0.9, 1.0, 0.9); ov[fa] = (0.35, 0.1, 0.75, 0.95)
                ax.imshow(ov, extent=ext, interpolation="nearest")
                ax.set_title(f"{exp} predicted next-day spread over severity\nblack = hit, cyan = missed, purple = false alarm", fontsize=7)
            if len(rr):
                ax.set_xlim(max(cc.min() - pad, 0), cc.max() + pad); ax.set_ylim(rr.max() + pad, max(rr.min() - pad, 0))
            ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=[mp.Patch(color=c, label=l) for c, l in zip(SEV_COLORS, SEV_NAMES)], loc="lower center", ncol=5, fontsize=8,
               title="dNBR severity class", title_fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT / "severity_maps.png", dpi=150); plt.close(fig)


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
    ax.set_title(f"{s['fire']}\ninput to {s['date']} → {HORIZON_TXT} ahead | test fold {k}", fontsize=7)


def spread_maps():
    import matplotlib.patches as mp
    res = {f: json.load(open(RES / f"E2_fold{f}.json")) for f in range(5)}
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
    fig.suptitle(f"E2 STGCN: predicted vs true spread on HELD-OUT fires ({HORIZON_TXT} horizon"
                 + (", GOES-17 labels)" if SFX else ", VIIRS labels)"), fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95)); fig.savefig(OUT / f"spread_maps{SFX}.png", dpi=150); plt.close(fig)
    if SFX:
        return  # the day-by-day demo is for the next-day study only

    seq = predict_fire(pick[0])
    n = len(seq); cols = min(n, 4); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, q in zip(axes.flat, seq):
        ax.axis("on"); panel(ax, *q)
    fig.suptitle(f"Demo sequence, held-out fire {pick[0]} (green hit, orange miss, blue false alarm)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "demo_sequence.png", dpi=130); plt.close(fig)


def horizon_comparison():
    """Test IoU (mean ± sd over 5 folds) of E1-E4 at the next-day and 6-hour horizons."""
    exps = ["E1", "E2", "E3", "E4"]
    labels = ["E1 U-Net", "E2 STGCN", "E3 STGCN, BCE", "E4 STGCN, k-NN only"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, (sfx, name, col) in enumerate([("", "next day (VIIRS, 91 fires)", "#2b6cb0"), ("_6h", "6 h (GOES-17, 15 fires)", "#dd6b20")]):
        d = ROOT / "eval" / f"results{sfx}"
        vals = [[json.load(open(d / f"{e}_fold{f}.json"))["test"]["iou"] for f in range(5)] if (d / f"{e}_fold0.json").exists() else [np.nan] * 5 for e in exps]
        x = np.arange(len(exps)) + (j - 0.5) * 0.38
        ax.bar(x, [np.mean(v) for v in vals], 0.36, yerr=[np.std(v, ddof=1) for v in vals], capsize=3, color=col, label=name)
    ax.set_xticks(range(len(exps)), labels, fontsize=8); ax.set_ylabel("Test IoU (mean ± sd, 5 folds)")
    ax.set_title("Forecast horizon comparison (held-out fires)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "horizon_comparison.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if SFX:  # WILDFIRE_HORIZON=6h: only the figures that depend on the horizon
        spread_maps(); horizon_comparison()
    else:
        adjacency(); pipeline(); spread_maps(); severity_maps(); horizon_comparison()
    print("figures written to", OUT)
