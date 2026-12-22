"""Seeds, metrics, folds."""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
# Forecast horizon. Default = next-day (WildfireSpreadTS daily). WILDFIRE_HORIZON=6h switches every data,
# fold, checkpoint and result path to the 6-hour GOES pipeline (data/goes_6h.py, D-007).
HORIZON = os.environ.get("WILDFIRE_HORIZON", "")
SFX = f"_{HORIZON}" if HORIZON else ""


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def folds():
    return json.load(open(ROOT / "graphs" / f"folds{SFX}.json"))


def split_for(fold: int):
    """test = fold k, val = fold (k+1)%5, train = rest."""
    f = folds()
    test, val = f[fold], f[(fold + 1) % 5]
    train = [x for i, g in enumerate(f) if i not in (fold, (fold + 1) % 5) for x in g]
    assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))
    return train, val, test


def metrics_at(prob, y, thr):
    pred = prob >= thr
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1))
    iou = tp / max(tp + fp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return float(iou), float(f1)


def best_threshold(prob, y):
    grid = np.linspace(0.02, 0.98, 49)
    f1s = [metrics_at(prob, y, t)[1] for t in grid]
    return float(grid[int(np.argmax(f1s))])


def evaluate(prob, y, thr):
    iou, f1 = metrics_at(prob, y, thr)
    auc = float(roc_auc_score(y, prob)) if 0 < y.sum() < len(y) else float("nan")
    return {"iou": iou, "f1": f1, "auc": auc, "threshold": thr, "n": int(len(y)), "pos": int(y.sum())}
