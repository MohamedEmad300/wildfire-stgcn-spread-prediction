"""E6 = the deeper-STGCN configuration selected on validation by train/tune_depth.py.
The selected runs already have test results (same seed and config), so they are copied to
eval/results/E6_fold*.json rather than retrained.

  python eval/make_e6.py
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "eval" / "results"

g = yaml.safe_load(open(ROOT / "configs" / "e6.yaml"))
name = "E2_" + "_".join(f"{k}{v}" for k, v in sorted(g.items()))
for f in range(5):
    r = json.load(open(RES / f"{name}_fold{f}.json"))
    r["exp"] = "E6"; r["source_run"] = name
    json.dump(r, open(RES / f"E6_fold{f}.json", "w"), indent=1)
print("E6 <-", name)
