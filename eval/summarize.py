"""Results table, paired t-tests, target check, ablation chart.

  python eval/summarize.py   -> eval/results_table.md, figures/ablation.png
  WILDFIRE_HORIZON=6h python eval/summarize.py   -> eval/results_table_6h.md, figures/ablation_6h.png (D-007)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import ttest_rel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
import os  # noqa: E402
SFX = f"_{os.environ['WILDFIRE_HORIZON']}" if os.environ.get("WILDFIRE_HORIZON") else ""
RES = ROOT / "eval" / f"results{SFX}"
NAMES = {"E1": "U-Net baseline", "E2": "STGCN (focal, wind, 4 snapshots)", "E3": "STGCN, BCE loss",
         "E4": "STGCN, k-NN/proximity only (lambda=0)", "E5": "STGCN, 1 snapshot",
         "E6": "Deeper STGCN (follow-up, D-005)", "E7": "Deeper STGCN + wind corridors (follow-up, D-006)"}


def per_fold(exp, metric):
    out = {}
    for f in range(5):
        p = RES / f"{exp}_fold{f}.json"
        if p.exists():
            out[f] = json.load(open(p))["test"][metric]
    return out


def paired(a, b, metric="iou"):
    A, B = per_fold(a, metric), per_fold(b, metric)
    folds = sorted(set(A) & set(B))
    x, y = np.array([A[f] for f in folds]), np.array([B[f] for f in folds])
    if len(folds) < 2:
        return float("nan"), float("nan"), len(folds)
    return float(np.mean(x - y)), float(ttest_rel(x, y).pvalue), len(folds)


def trivial_baseline():
    import torch
    from scipy.ndimage import binary_dilation
    folds = json.load(open(ROOT / "graphs" / f"folds{SFX}.json"))
    out = []
    for g in folds:
        tp = fp = fn = 0
        for fire in g:
            for s in torch.load(ROOT / "graphs" / f"samples{SFX}" / f"{fire}.pt", weights_only=False):
                H, W = s["shape"]; r, c = s["rows"].long().numpy(), s["cols"].long().numpy()
                b = np.zeros((H, W), bool); b[r, c] = s["x"][-1, :, -2].float().numpy() > 0
                pred = binary_dilation(b)[r, c]; m = s["score"].numpy(); y = s["y"].numpy()[m] > 0; p = pred[m]
                tp += (p & y).sum(); fp += (p & ~y).sum(); fn += (~p & y).sum()
        out.append(tp / max(tp + fp + fn, 1))
    return out


def main():
    lines = [f"# Results ({'6-hour horizon, GOES labels, 15 fires' if SFX else 'next-day horizon, 91 fires'}; held-out test folds, front-zone cells)", "",
             "| ID | Model | IoU | F1 | AUC | per-fold IoU |", "|---|---|---|---|---|---|"]
    summary = {}
    for e in NAMES:
        r = {m: per_fold(e, m) for m in ("iou", "f1", "auc")}
        if not r["iou"]:
            continue
        s = {m: (np.mean(list(v.values())), np.std(list(v.values()), ddof=1) if len(v) > 1 else 0.0) for m, v in r.items()}
        summary[e] = s
        pf = ", ".join(f"{v:.3f}" for _, v in sorted(r["iou"].items()))
        lines.append(f"| {e} | {NAMES[e]} | {s['iou'][0]:.3f} ± {s['iou'][1]:.3f} | {s['f1'][0]:.3f} ± {s['f1'][1]:.3f} "
                     f"| {s['auc'][0]:.3f} ± {s['auc'][1]:.3f} | {pf} |")

    tb = trivial_baseline()
    lines.append(f"| — | Trivial: unburned cell within 1 cell of burned area (no learning) | {np.mean(tb):.3f} ± {np.std(tb, ddof=1):.3f} "
                 f"| – | – | {', '.join(f'{v:.3f}' for v in tb)} |")
    lines += ["", "## Paired t-tests across folds (IoU)", "", "| Comparison | mean ΔIoU | p | folds |", "|---|---|---|---|"]
    tests = {"E2 vs E1 (STGCN vs U-Net)": ("E2", "E1"), "E2 vs E3 (focal vs BCE)": ("E2", "E3"),
             "E2 vs E4 (wind vs proximity-only)": ("E2", "E4"), "E2 vs E5 (4 vs 1 snapshot)": ("E2", "E5"),
             "E6 vs E1 (deeper STGCN vs U-Net, follow-up)": ("E6", "E1"), "E6 vs E2 (deeper vs 2-layer STGCN)": ("E6", "E2"),
             "E7 vs E1 (corridor STGCN vs U-Net, follow-up)": ("E7", "E1"), "E7 vs E6 (wind corridors vs none)": ("E7", "E6")}
    deltas = {}
    for name, (a, b) in tests.items():
        d, p, n = paired(a, b)
        deltas[name] = d
        if n == 0:
            continue  # experiment not run at this horizon
        lines.append(f"| {name} | {d:+.3f} | {p:.3f} | {n} |")

    if "E2" in summary:
        e2 = summary["E2"]["iou"][0]
        d1 = deltas["E2 vs E1 (STGCN vs U-Net)"]; d3 = deltas["E2 vs E3 (focal vs BCE)"]
        ok = lambda c: "MET" if c else "NOT MET"  # noqa: E731
        lines += ["", "## Targets", "", "| Target | Measured | Status |", "|---|---|---|",
                  f"| STGCN IoU ≥ 0.45 | {e2:.3f} | {ok(e2 >= 0.45)} |",
                  f"| STGCN − U-Net ≥ 0.03 | {d1:+.3f} | {ok(d1 >= 0.03)} |",
                  f"| Focal − BCE ≥ 0.02 | {d3:+.3f} | {ok(d3 >= 0.02)} |"]
        if "E6" in summary:
            d6 = deltas["E6 vs E1 (deeper STGCN vs U-Net, follow-up)"]; e6 = summary["E6"]["iou"][0]
            lines += [f"| Follow-up E6: deeper STGCN IoU ≥ 0.45 | {e6:.3f} | {ok(e6 >= 0.45)} |",
                      f"| Follow-up E6: deeper STGCN − U-Net ≥ 0.03 | {d6:+.3f} | {ok(d6 >= 0.03)} |"]
        if "E7" in summary:
            d7 = deltas["E7 vs E1 (corridor STGCN vs U-Net, follow-up)"]; e7 = summary["E7"]["iou"][0]
            lines += [f"| Follow-up E7: corridor STGCN IoU ≥ 0.45 | {e7:.3f} | {ok(e7 >= 0.45)} |",
                      f"| Follow-up E7: corridor STGCN − U-Net ≥ 0.03 | {d7:+.3f} | {ok(d7 >= 0.03)} |"]
    (ROOT / "eval" / f"results_table{SFX}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    exps = [e for e in NAMES if e in summary]
    fig, ax = plt.subplots(figsize=(8, 4))
    m = [summary[e]["iou"][0] for e in exps]; s = [summary[e]["iou"][1] for e in exps]
    ax.bar(exps, m, yerr=s, capsize=4, color=["#888"] + ["#2b6cb0"] * (len(exps) - 1))
    ax.set_ylabel("Test IoU (mean ± sd, 5 folds)")
    ax.set_title("Main result and ablations")
    ax.set_xticks(range(len(exps)), [f"{e}\n{NAMES[e].split('(')[0].replace('STGCN, ', '')}" for e in exps], fontsize=8)
    fig.tight_layout(); (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / f"ablation{SFX}.png", dpi=150)


if __name__ == "__main__":
    main()
