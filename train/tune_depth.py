"""E6 follow-up: deeper STGCN. Depth/width chosen on mean VALIDATION IoU over 5 folds
(test metrics never read here), on top of the tuned E2 settings. Added after E1 beat E2
on test folds -- see DECISION_LOG D-005.

  python train/tune_depth.py   -> eval/tuning_log_depth.md, configs/e6.yaml
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "eval" / "results"
GRID = [{"layers": 4, "hidden": 64}, {"layers": 4, "hidden": 128}, {"layers": 6, "hidden": 128}]


def main():
    log = ["# E6 depth search (selection on validation folds only)", "",
           "| setting | mean val IoU | per-fold val IoU |", "|---|---|---|"]
    scores = []
    for g in GRID:
        sets = [f"{k}={v}" for k, v in sorted(g.items())]
        name = "E2_" + "_".join(s.replace("=", "") for s in sets)
        vals = []
        for f in range(5):
            p = RES / f"{name}_fold{f}.json"
            if not p.exists():
                subprocess.run([sys.executable, str(ROOT / "train" / "run.py"), "--exp", "E2", "--fold", str(f),
                                "--keep-tuned", "--set", *sets], check=True, stdout=subprocess.DEVNULL)
            vals.append(json.load(open(p))["val"]["iou"])
        m = float(np.mean(vals)); scores.append((m, g))
        log.append(f"| {', '.join(sets)} | {m:.4f} | {', '.join(f'{v:.3f}' for v in vals)} |")
        print(g, round(m, 4), flush=True)
    m, g = max(scores, key=lambda s: s[0])
    log += ["", f"Reference: E2 (2 layers, hidden 64) tuned mean val IoU is in eval/tuning_log.md.",
            f"Selected: {g} (mean val IoU {m:.4f})"]
    (ROOT / "eval" / "tuning_log_depth.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    yaml.safe_dump(g, open(ROOT / "configs" / "e6.yaml", "w"))
    print("SELECTED", g)


if __name__ == "__main__":
    main()
