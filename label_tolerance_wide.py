import gc, numpy as np, pandas as pd, torch
from scipy.ndimage import binary_dilation
import unet_loso as U, evalkit
RS = [0, 8, 16, 32, 64, 100]
def tol_metrics(S, YV, rs=RS, NB=4000):
    edges = np.linspace(float(S.min()), float(S.max()), NB + 1)
    hp = np.zeros(NB, np.int64); hn = {r: np.zeros(NB, np.int64) for r in rs}
    st = np.ones((3, 3), bool)
    for i in range(len(S)):
        s = S[i].astype(np.float32); y = YV[i] > 0
        hp += np.histogram(s[y], bins=edges)[0]
        dil, d = {0: y}, y
        if y.any():
            for k in range(1, max(rs) + 1):
                d = binary_dilation(d, st)
                if k in rs: dil[k] = d
        for r in rs:
            keep = ~dil.get(r, y)
            hn[r] += np.histogram(s[keep], bins=edges)[0]
    c = 0.5 * (edges[:-1] + edges[1:]); out = []
    for r in rs:
        y_h, s_h = np.r_[np.ones(NB), np.zeros(NB)], np.r_[c, c]
        w = np.r_[hp, hn[r]].astype(np.float64)
        ap = evalkit.average_precision(y_h, s_h, weight=w)
        out.append({"r": r, "ap": ap, "lift": ap / (hp.sum() / w.sum()),
                    "r_fpr_1": evalkit.recall_at_fpr(y_h, s_h, 0.01, weight=w)})
    return out
rows = []
for fold in (1, 2, 3):
    sel = U.CONFIGS["c1"]; idx = U.load_index()
    tr = idx[idx.scene != fold].reset_index(drop=True); te = idx[idx.scene == fold].reset_index(drop=True)
    bank = U.build_bank(tr, n_fire=1500, seed=0); stats = U.norm_stats(bank); del bank; gc.collect()
    model = U.UNetSlim(n_classes=2, n_channels=len(sel), base=16, k=3).to(U.DEVICE)
    model.load_state_dict(torch.load(U.PROJECT_DIR / "results" / f"unet_b16_s3000_heldout{fold}.pt", map_location=U.DEVICE))
    S, YV = U.score_scene(model, stats, te, sel)
    for m in tol_metrics(S, YV):
        rows.append({"fold": fold, **m}); print(rows[-1], flush=True)
    del model, S, YV; gc.collect(); torch.cuda.empty_cache()
pd.DataFrame(rows).to_csv(U.PROJECT_DIR / "results" / "label_tolerance_wide.csv", index=False)

