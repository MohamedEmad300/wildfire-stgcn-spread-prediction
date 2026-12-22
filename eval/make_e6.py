"""E6/E7 = the follow-up configurations selected on validation by train/tune_depth.py (E6, configs/e6.yaml)
and train/tune_corridor.py (E7, configs/e7.yaml). The selected runs already have test results (same seed
and config), so they are copied to eval/results/E6_fold*.json / E7_fold*.json rather than retrained.

  python eval/make_e6.py [E6|E7]   (default E6)
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "eval" / "results"


def make(exp):
    g = yaml.safe_load(open(ROOT / "configs" / f"{exp.lower()}.yaml"))
    name = "E2_" + "_".join(f"{k}{v}" for k, v in sorted(g.items()))
    for f in range(5):
        r = json.load(open(RES / f"{name}_fold{f}.json"))
        r["exp"] = exp; r["source_run"] = name
        json.dump(r, open(RES / f"{exp}_fold{f}.json", "w"), indent=1)
    print(exp, "<-", name)


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "E6")
