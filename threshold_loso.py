import argparse, gc, sys
import numpy as np, pandas as pd, torch
import unet_loso as U

NB = 4000

def pick_threshold(S, Y):
    lo, hi = float(S.min()), float(S.max())
    edges = np.linspace(lo, hi, NB + 1)
    hp, hn = np.zeros(NB, np.int64), np.zeros(NB, np.int64)
    for i in range(len(S)):
        s = S[i].astype(np.float32); y = Y[i] > 0
        hp += np.histogram(s[y], bins=edges)[0]
        hn += np.histogram(s[~y], bins=edges)[0]
    tp = np.cumsum(hp[::-1])[::-1]; fp = np.cumsum(hn[::-1])[::-1]
    fn = hp.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return float(edges[int(np.argmax(f1))]), float(f1.max())

def apply(S, Y, thr):
    tp = fp = fn = 0
    for i in range(len(S)):
        p = S[i].astype(np.float32) >= thr; y = Y[i] > 0
        tp += int((p & y).sum()); fp += int((p & ~y).sum()); fn += int((~p & y).sum())
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return {"precision": P, "recall": R, "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "iou": tp / max(tp + fp + fn, 1), "tp": tp, "fp": fp, "fn": fn}

def one(cfg, seed, fold):
    sel = U.CONFIGS[cfg]
    idx = U.load_index()
    tr = idx[idx.scene != fold].reset_index(drop=True)
    te = idx[idx.scene == fold].reset_index(drop=True)
    bank = U.build_bank(tr, n_fire=1500, seed=seed)
    stats = U.norm_stats(bank); del bank; gc.collect()
    tag = f"unet_b16_s3000_heldout{fold}" + ("" if cfg == "c1" else f"_{cfg}") + ("" if seed == 0 else f"_seed{seed}")
    model = U.UNetSlim(n_classes=2, n_channels=len(sel), base=16, k=3).to(U.DEVICE)
    model.load_state_dict(torch.load(U.PROJECT_DIR / "results" / f"{tag}.pt", map_location=U.DEVICE))
    St, Yt = U.score_scene(model, stats, tr, sel)
    thr, f1_train = pick_threshold(St, Yt)
    del St, Yt; gc.collect()
    S, Y = U.score_scene(model, stats, te, sel)
    thr_o, f1_oracle = pick_threshold(S, Y)
    r = apply(S, Y, thr)
    row = {"config": cfg, "seed": seed, "fold": fold, "thr_train": thr, "f1_train_scenes": f1_train,
           **{k + "_at_train_thr": v for k, v in r.items()}, "thr_oracle": thr_o, "f1_oracle": f1_oracle}
    del model, S, Y; gc.collect(); torch.cuda.empty_cache()
    return row

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="c1"); p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--folds", type=int, nargs="+", default=[1])
    a = p.parse_args()
    out = U.PROJECT_DIR / "results" / "threshold_loso.csv"
    for s in a.seeds:
        for f in a.folds:
            row = one(a.config, s, f); print(row, flush=True)
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
