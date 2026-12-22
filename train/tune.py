"""Three tuning cycles (coordinate search) selected on mean VALIDATION IoU over 5 folds.
Test metrics of tuning runs are never read here.

  python train/tune.py          -> eval/tuning_log.md, configs/tuned.yaml
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RES = ROOT / "eval" / "results"


def name(exp, sets):
    return exp + ("_" + "_".join(s.replace("=", "") for s in sets) if sets else "")


def val_iou(exp, sets):
    n = name(exp, sets)
    vals = []
    for f in range(5):
        p = RES / f"{n}_fold{f}.json"
        if not p.exists():
            subprocess.run([PY, str(ROOT / "train" / "run.py"), "--exp", exp, "--fold", str(f), "--set", *sets],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        vals.append(json.load(open(p))["val"]["iou"])
    return float(np.mean(vals)), vals


def search(exp, cycles, log):
    best = {}
    for ci, (title, grid) in enumerate(cycles, 1):
        log.append(f"\n### {exp} cycle {ci}: {title}\n\n| setting | mean val IoU | per-fold val IoU |\n|---|---|---|")
        scores = []
        for cand in grid:
            trial = {**best, **cand}
            sets = [f"{k}={v}" for k, v in sorted(trial.items())]
            m, v = val_iou(exp, sets)
            scores.append((m, cand))
            log.append(f"| {', '.join(sets) or 'defaults'} | {m:.4f} | {', '.join(f'{x:.3f}' for x in v)} |")
            print(exp, sets, round(m, 4), flush=True)
        m, cand = max(scores, key=lambda s: s[0])
        best.update(cand)
        log.append(f"\nSelected: {cand} (mean val IoU {m:.4f})")
    return best


def main():
    log = ["# Tuning log (selection on validation folds only)"]
    stgcn = search("E2", [
        ("learning rate", [{"lr": 0.001}, {"lr": 0.0003}]),
        ("focal alpha x gamma", [{"alpha": a, "gamma": g} for a in (0.25, 0.75) for g in (1.0, 2.0, 3.0)]),
        ("wind lambda", [{"wind_lambda": l} for l in (0.5, 1.0, 2.0)]),
    ], log)
    unet = search("E1", [
        ("training regime", [{"unet_train": "full", "augment": False, "weight_decay": 0.0, "unet_base": 32},
                             {"unet_train": "crop", "augment": True, "weight_decay": 0.0001, "unet_base": 16}]),
        ("learning rate", [{"lr": 0.001}, {"lr": 0.0003}]),
    ], log)
    (ROOT / "eval" / "tuning_log.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    yaml.safe_dump({"stgcn": stgcn, "unet": unet}, open(ROOT / "configs" / "tuned.yaml", "w"))
    print("STGCN", stgcn, "UNET", unet)


if __name__ == "__main__":
    main()
