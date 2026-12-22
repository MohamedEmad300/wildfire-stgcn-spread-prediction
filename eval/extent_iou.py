"""Secondary metric: burned-area EXTENT IoU at t+1 (the convention used in Next Day Wildfire
Spread / WildfireSpreadTS-style evaluations), reported NEXT TO the primary new-burn IoU.

  true extent(t+1) = burned(t) U newly burned(t+1)
  pred extent(t+1) = burned(t) U {unburned front-zone cells with p >= validation threshold}
  persistence baseline: pred extent(t+1) = burned(t)  (predicts no spread at all)

Computed over the front-zone node set (which contains every burned cell). New burn outside the
5-cell zone is not represented in either term. This metric is dominated by the already-burned area, so it
is only meaningful relative to the persistence baseline.

  python eval/extent_iou.py   -> eval/extent_iou.md, eval/extent_iou.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train.run as run  # noqa: E402
from models.nets import STGCN, UNet  # noqa: E402
from train.common import split_for  # noqa: E402

RES = ROOT / "eval" / "results"
CK = ROOT / "models" / "checkpoints"
EXPS = {"E1": "E1", "E2": "E2", "E6": None, "E7": None}  # E6/E7 checkpoints live under their source run name


def ckpt_dir(exp):
    r = json.load(open(RES / f"{exp}_fold0.json"))
    return CK / r.get("source_run", exp)


def fold_counts(exp, fold):
    st = torch.load(ckpt_dir(exp) / f"fold{fold}" / "best.pt", weights_only=False)
    cfg, mean, std = st["cfg"], st["mean"], st["std"]
    run.N_CONT = mean.shape[-1]
    thr = json.load(open(RES / f"{exp}_fold{fold}.json"))["test"]["threshold"]
    te = run.load(split_for(fold)[2])
    in_dim = te[0]["x"].shape[-1]
    if cfg["model"] == "stgcn":
        m = STGCN(in_dim, cfg["hidden"], layers=cfg.get("layers", 2)); pred = run.stgcn_predict
    else:
        m = UNet(in_dim * cfg["snapshots"], cfg["unet_base"]); pred = run.unet_predict
    m.load_state_dict(st["model"]); m.to(run.DEV).eval()
    p, y = pred(m, te, cfg, mean, std)
    p, y = np.asarray(p), np.asarray(y) > 0
    yhat = p >= thr
    B = int(sum(int((s["x"][-1, :, -2].float() > 0).sum()) for s in te))
    return {"B": B, "tp": int((yhat & y).sum()), "fp": int((yhat & ~y).sum()), "fn": int((~yhat & y).sum())}


def main():
    out = {e: {} for e in EXPS if (RES / f"{e}_fold0.json").exists()}
    for e in out:
        for f in range(5):
            out[e][f] = fold_counts(e, f); print(e, f, out[e][f], flush=True)
    iou = lambda c: (c["B"] + c["tp"]) / (c["B"] + c["tp"] + c["fp"] + c["fn"])  # noqa: E731
    pers = lambda c: c["B"] / (c["B"] + c["tp"] + c["fn"])  # noqa: E731  (no spread predicted)
    first = next(iter(out))
    lines = ["# Secondary metric: burned-area extent IoU at t+1 (held-out test folds)", "",
             "Primary metric remains new-burn IoU (eval/results_table.md). See eval/extent_iou.py for the definition.", "",
             "| Model | extent IoU (mean ± sd) | per fold |", "|---|---|---|"]
    rows = {"Persistence (no spread predicted)": [pers(out[first][f]) for f in range(5)]}
    for e in out:
        rows[e] = [iou(out[e][f]) for f in range(5)]
    for k, v in rows.items():
        lines.append(f"| {k} | {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f} | {', '.join(f'{x:.3f}' for x in v)} |")
    (ROOT / "eval" / "extent_iou.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump({"counts": out, "iou": rows}, open(ROOT / "eval" / "extent_iou.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
