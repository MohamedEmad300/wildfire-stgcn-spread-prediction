"""E7 follow-up: wind-corridor edges on top of the E6 (deeper STGCN) settings.
Corridor distances chosen on mean VALIDATION IoU over 5 folds (test metrics never read here).
See DECISION_LOG D-006.

  python train/tune_corridor.py   -> eval/tuning_log_corridor.md, configs/e7.yaml
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "eval" / "results"
E6 = yaml.safe_load(open(ROOT / "configs" / "e6.yaml"))
GRID = [{**E6, "corridor": "2-4"}, {**E6, "corridor": "2-4-8"}]


def run_name(g):
    return "E2_" + "_".join(f"{k}{v}" for k, v in sorted(g.items()))


def main():
    log = ["# E7 wind-corridor search (selection on validation folds only)", "",
           "| setting | mean val IoU | per-fold val IoU |", "|---|---|---|"]
    scores = []
    for g in GRID:
        sets = [f"{k}={v}" for k, v in sorted(g.items())]
        vals = []
        for f in range(5):
            p = RES / f"{run_name(g)}_fold{f}.json"
            if not p.exists():
                subprocess.run([sys.executable, str(ROOT / "train" / "run.py"), "--exp", "E2", "--fold", str(f),
                                "--keep-tuned", "--set", *sets], check=True, stdout=subprocess.DEVNULL)
            vals.append(json.load(open(p))["val"]["iou"])
        m = float(np.mean(vals)); scores.append((m, g))
        log.append(f"| {', '.join(sets)} | {m:.4f} | {', '.join(f'{v:.3f}' for v in vals)} |")
        print(g, round(m, 4), flush=True)
    log += ["", "Reference: E6 (no corridor edges) mean val IoU 0.1664 (eval/tuning_log_depth.md)."]
    m, g = max(scores, key=lambda s: s[0])
    log.append(f"Selected: {g} (mean val IoU {m:.4f})")
    (ROOT / "eval" / "tuning_log_corridor.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    yaml.safe_dump(g, open(ROOT / "configs" / "e7.yaml", "w"))
    print("SELECTED", g)


if __name__ == "__main__":
    main()
