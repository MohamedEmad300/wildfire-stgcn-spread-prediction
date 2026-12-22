"""Train + evaluate one experiment on one fold.

  python train/run.py --exp E2 --fold 0
Experiments are defined in configs/experiments.yaml. Results -> eval/results/<exp>_fold<k>.json,
weights -> models/checkpoints/<exp>/fold<k>/{last,best}.pt, metrics -> MLflow (./mlruns).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.nets import STGCN, UNet, bce_loss, focal_loss  # noqa: E402
from train.common import ROOT, SFX, best_threshold, evaluate, set_seed, split_for  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_LC = 17
N_CONT = None  # set in main: all channels except 17 land-cover one-hots and the 2 burned/fire flags
SAMPLES = ROOT / "graphs" / f"samples{SFX}"
CUBES = ROOT / "data" / f"cubes{SFX}"


def load(fires):
    return [s for f in fires for s in torch.load(SAMPLES / f"{f}.pt", weights_only=False)]


def norm_stats(train_samples):
    x = torch.cat([s["x"][-1, :, :N_CONT].float() for s in train_samples])
    x = torch.nan_to_num(x, nan=float("nan"))
    mean = torch.nanmean(x, 0)
    std = torch.sqrt(torch.nanmean((x - mean) ** 2, 0)).clamp_min(1e-3)
    return mean, std


def normx(x, mean, std):
    x = x.float().clone()
    x[..., :N_CONT] = (x[..., :N_CONT] - mean) / std
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------- STGCN
CORR_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def corridor_edges(s, dists):
    """E7 wind-corridor edges: long-range directed edges d cells away along the 8 compass
    directions (d in dists). Weight per snapshot = max(0, cos theta) * wind speed(source) / distance,
    i.e. only edges pointing downwind carry weight. Cached on the sample dict."""
    key = "corr_" + "-".join(map(str, dists))
    if key not in s:
        from graphs.build_graphs import wind_weights
        rows, cols = s["rows"].long().numpy(), s["cols"].long().numpy(); H, W = s["shape"]
        lut = -np.ones((H, W), dtype=np.int64); lut[rows, cols] = np.arange(len(rows))
        src, dst, dr, dc = [], [], [], []
        for d in dists:
            for r, c in CORR_OFFS:
                rr, cc = rows + r * d, cols + c * d
                ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
                j = np.full(len(rows), -1); j[ok] = lut[rr[ok], cc[ok]]; m = j >= 0
                src.append(np.nonzero(m)[0]); dst.append(j[m])
                dr.append(np.full(m.sum(), r * d)); dc.append(np.full(m.sum(), c * d))
        src, dst, dr, dc = map(np.concatenate, (src, dst, dr, dc))
        x = s["x"].float().numpy()  # raw features: ch 2 wind speed, ch 3 wind-from direction (deg)
        w = np.stack([wind_weights(src, dr, dc, x[t, :, 3], x[t, :, 2]) / np.hypot(dr, dc) for t in range(x.shape[0])])
        s[key] = (torch.from_numpy(np.stack([src, dst])), torch.from_numpy(w).float())
    return s[key]


def graph_batch(s, cfg, mean, std):
    T = cfg["snapshots"]
    x = normx(s["x"][-T:], mean, std).to(DEV)
    w = s["prox"][None] + cfg["wind_lambda"] * s["wind"][-T:] / 10.0  # speed /10 m/s
    ei = s["edge_index"]
    if cfg.get("corridor"):
        cei, cw = corridor_edges(s, [int(v) for v in str(cfg["corridor"]).split("-")])
        ei = torch.cat([ei, cei], 1)
        w = torch.cat([w, cfg.get("corridor_lambda", 1.0) * cw[-T:] / 10.0], 1)
    return x, ei.to(DEV), w.to(DEV)


def stgcn_predict(model, samples, cfg, mean, std):
    model.eval(); P, Y = [], []
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
        for s in samples:
            logit = model(*graph_batch(s, cfg, mean, std)).float()
            m = s["score"]
            P.append(torch.sigmoid(logit).cpu()[m].numpy()); Y.append(s["y"][m].numpy())
    return np.concatenate(P), np.concatenate(Y)


# ---------------------------------------------------------------- U-Net
_cube_cache = {}


class _Days:
    """Lazy per-day access to a memory-mapped float16 array; returns float32 tensors."""

    def __init__(self, arr):
        self.arr = arr

    def __getitem__(self, d):
        return torch.from_numpy(np.asarray(self.arr[d], dtype=np.float32))


def cube(fire):
    """Memory-mapped cube (uncompressed .npy cache on disk), so RAM use stays small with many fires."""
    if fire not in _cube_cache:
        mm = CUBES / "mmap"
        mm.mkdir(exist_ok=True)
        paths = {k: mm / f"{fire}.{k}.npy" for k in ("feats", "burned", "fire")}
        if not all(p.exists() for p in paths.values()):
            z = np.load(CUBES / f"{fire}.npz")
            for k, p in paths.items():
                np.save(p, z[k].astype(np.float16))
        _cube_cache[fire] = tuple(_Days(np.load(paths[k], mmap_mode="r")) for k in ("feats", "burned", "fire"))
    return _cube_cache[fire]


# channel indices in the raw feature stack (see data/build_cubes.py FEATURES order)
DEG_CH = [3, 8, 17]          # wind direction, aspect, forecast wind direction (degrees)
SIN_CH, COS_CH = [20, 22, 24], [21, 23, 25]


def flip_raw(x, hflip, vflip):
    """Flip raw [C,H,W] features and keep direction channels geometrically consistent.
    hflip (east<->west): deg -> 360-deg, sin -> -sin ; vflip (north<->south): deg -> 180-deg, cos -> -cos."""
    x = x.clone()
    if hflip:
        x = x.flip(-1)
        x[DEG_CH] = (360.0 - x[DEG_CH]) % 360.0
        x[SIN_CH] = -x[SIN_CH]
    if vflip:
        x = x.flip(-2)
        x[DEG_CH] = (180.0 - x[DEG_CH]) % 360.0
        x[COS_CH] = -x[COS_CH]
    return x


def raster_sample(s, cfg, mean, std, aug=None):
    """Full-raster input [C*T, H, W], target [H, W], score mask [H, W] (same cells as the graph).
    aug=(hflip, vflip) applies a geometry-consistent flip (training only)."""
    feats, burned, fire = cube(s["fire"])
    T, t = cfg["snapshots"], s["t"]
    days = range(t - T + 1, t + 1)
    hf, vf = aug or (False, False)
    chans = []
    for d in days:
        x = torch.cat([flip_raw(feats[d], hf, vf),
                       burned[d][None].flip(*(([-1] if hf else []) + ([-2] if vf else []))) if (hf or vf) else burned[d][None],
                       fire[d][None].flip(*(([-1] if hf else []) + ([-2] if vf else []))) if (hf or vf) else fire[d][None]], 0)
        x = normx(x.permute(1, 2, 0), mean, std).permute(2, 0, 1)
        chans.append(x)
    X = torch.cat(chans, 0)
    H, W = s["shape"]
    Y = torch.zeros(H, W); M = torch.zeros(H, W, dtype=torch.bool)
    r, c = s["rows"].long(), s["cols"].long()
    Y[r, c] = s["y"]; M[r, c] = s["score"]
    if hf:
        Y, M = Y.flip(-1), M.flip(-1)
    if vf:
        Y, M = Y.flip(-2), M.flip(-2)
    return X, Y, M


def pad8(*ts):
    H, W = ts[0].shape[-2:]
    ph, pw = (-H) % 8, (-W) % 8
    return [F.pad(t, (0, pw, 0, ph)) for t in ts]


def crop(X, Y, M, size, rng):
    X, Y, M = [F.pad(t.float(), (0, max(0, size - t.shape[-1]), 0, max(0, size - t.shape[-2]))) for t in (X, Y, M)]
    H, W = Y.shape
    rr, cc = torch.nonzero(M, as_tuple=True)
    i = rng.integers(len(rr)) if len(rr) else 0
    cr = int(rr[i]) if len(rr) else H // 2; cc_ = int(cc[i]) if len(rr) else W // 2
    r0 = int(np.clip(cr - size // 2 + rng.integers(-16, 17), 0, H - size))
    c0 = int(np.clip(cc_ - size // 2 + rng.integers(-16, 17), 0, W - size))
    return X[:, r0:r0 + size, c0:c0 + size], Y[r0:r0 + size, c0:c0 + size], M[r0:r0 + size, c0:c0 + size].bool()


def unet_predict(model, samples, cfg, mean, std):
    model.eval(); P, Ys = [], []
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
        for s in samples:
            X, Y, M = raster_sample(s, cfg, mean, std)
            H, W = Y.shape
            (Xp,) = pad8(X)
            prob = torch.sigmoid(model(Xp[None].to(DEV)).float())[0, :H, :W].cpu()
            P.append(prob[M].numpy()); Ys.append(Y[M].numpy())
    return np.concatenate(P), np.concatenate(Ys)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides key=value (tuning runs)")
    ap.add_argument("--keep-tuned", action="store_true", help="apply configs/tuned.yaml even with --set (E6 depth search)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "experiments.yaml"))
    exp_cfg = cfg["experiments"][a.exp]
    tuned_p = ROOT / "configs" / "tuned.yaml"
    tuned = {}
    if tuned_p.exists() and (not a.set or a.keep_tuned):  # final runs: defaults < tuned (validation-selected) < experiment-specific
        t = yaml.safe_load(open(tuned_p))
        tuned = t["unet"] if exp_cfg["model"] == "unet" else t["stgcn"]
    cfg = {**cfg["defaults"], **tuned, **exp_cfg}
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    if a.set:
        a.exp = a.exp + "_" + "_".join(s.replace("=", "") for s in a.set)
    if a.epochs:
        cfg["epochs"] = a.epochs
    set_seed(cfg["seed"] + a.fold)

    tr_f, va_f, te_f = split_for(a.fold)
    tr, va, te = load(tr_f), load(va_f), load(te_f)
    in_dim = tr[0]["x"].shape[-1]
    global N_CONT
    N_CONT = in_dim - N_LC - 2
    mean, std = norm_stats(tr)  # training fires only
    lossf = focal_loss if cfg["loss"] == "focal" else bce_loss
    lkw = {"gamma": cfg["gamma"], "alpha": cfg["alpha"]} if cfg["loss"] == "focal" else {}

    if cfg["model"] == "stgcn":
        model = STGCN(in_dim, cfg["hidden"], layers=cfg.get("layers", 2)).to(DEV)
        predict = stgcn_predict
    else:
        model = UNet(in_dim * cfg["snapshots"], cfg["unet_base"]).to(DEV)
        predict = unet_predict
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    ck = ROOT / "models" / f"checkpoints{SFX}" / a.exp / f"fold{a.fold}"; ck.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"] + a.fold)

    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
    mlflow.set_experiment("wildfire-gnn")
    with mlflow.start_run(run_name=f"{a.exp}_fold{a.fold}"):
        mlflow.log_params({**cfg, "exp": a.exp, "fold": a.fold, "n_train_fires": len(tr_f)})
        best, bad, t0 = -1.0, 0, time.time()
        for ep in range(cfg["epochs"]):
            model.train(); order = rng.permutation(len(tr)); tot = 0.0
            if cfg["model"] == "stgcn":
                for i in order:
                    s = tr[i]
                    with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                        logit = model(*graph_batch(s, cfg, mean, std))
                    m = s["score"].to(DEV)
                    loss = lossf(logit.float()[m], s["y"].to(DEV)[m], **lkw)
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                    tot += loss.item()
            elif cfg.get("unet_train", "crop") == "full":
                # train on the full raster, exactly as evaluated (one sample per batch)
                for i in order:
                    X, Y, M = raster_sample(tr[i], cfg, mean, std)
                    X, Y, M = pad8(X, Y, M.float())
                    X, Y, M = X[None].to(DEV), Y[None].to(DEV), M[None].to(DEV).bool()
                    with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                        logit = model(X)
                    loss = lossf(logit.float()[M], Y[M], **lkw)
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                    tot += loss.item()
            else:
                bs = cfg["batch_size"]
                for b in range(0, len(order), bs):
                    aug = lambda: (bool(rng.integers(2)), bool(rng.integers(2))) if cfg.get("augment") else None  # noqa: E731
                    xs, ys, ms = zip(*[crop(*raster_sample(tr[i], cfg, mean, std, aug()), cfg["crop"], rng) for i in order[b:b + bs]])
                    X, Y, M = torch.stack(xs).to(DEV), torch.stack(ys).to(DEV), torch.stack(ms).to(DEV)
                    with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                        logit = model(X)
                    loss = lossf(logit.float()[M], Y[M], **lkw)
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                    tot += loss.item()
            p, y = predict(model, va, cfg, mean, std)
            thr = best_threshold(p, y); vm = evaluate(p, y, thr)
            mlflow.log_metrics({"train_loss": tot / len(order), "val_iou": vm["iou"], "val_f1": vm["f1"]}, step=ep)
            state = {"model": model.state_dict(), "epoch": ep, "val": vm, "mean": mean, "std": std, "cfg": cfg}
            torch.save(state, ck / "last.pt")
            if vm["iou"] > best:
                best, bad = vm["iou"], 0; torch.save(state, ck / "best.pt")
            else:
                bad += 1
            print(f"[{a.exp} f{a.fold}] ep{ep} loss {tot/len(order):.4f} val iou {vm['iou']:.3f} f1 {vm['f1']:.3f} ({time.time()-t0:.0f}s)", flush=True)
            if bad >= cfg["patience"]:
                break

        state = torch.load(ck / "best.pt", weights_only=False)
        model.load_state_dict(state["model"])
        pv, yv = predict(model, va, cfg, mean, std)
        thr = best_threshold(pv, yv)  # chosen on validation only
        pt, yt = predict(model, te, cfg, mean, std)
        res = {"exp": a.exp, "fold": a.fold, "best_epoch": state["epoch"], "val": evaluate(pv, yv, thr),
               "test": evaluate(pt, yt, thr), "test_fires": te_f, "val_fires": va_f, "cfg": cfg}
        mlflow.log_metrics({f"test_{k}": v for k, v in res["test"].items() if isinstance(v, (int, float))})
        out = ROOT / "eval" / f"results{SFX}"; out.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out / f"{a.exp}_fold{a.fold}.json", "w"), indent=1)
        print("TEST", json.dumps(res["test"]))


if __name__ == "__main__":
    main()
