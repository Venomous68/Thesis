import gc, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation
import unet_loso as U
THR, R, fold, sel = 0.475078, 100, 3, U.CONFIGS["c1"]
idx = U.load_index()
tr = idx[idx.scene != fold].reset_index(drop=True); te = idx[idx.scene == fold].reset_index(drop=True)
bank = U.build_bank(tr, n_fire=1500, seed=0); stats = U.norm_stats(bank); del bank; gc.collect()
model = U.UNetSlim(n_classes=2, n_channels=len(sel), base=16, k=3).to(U.DEVICE)
model.load_state_dict(torch.load(U.PROJECT_DIR / "results" / f"unet_b16_s3000_heldout{fold}.pt", map_location=U.DEVICE))
S, YV = U.score_scene(model, stats, te, sel)
vmin, vmax = float(np.percentile(S[::10].astype(np.float32), 1)), float(S[::10].max())
def norm(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
cand = pd.read_csv(U.PROJECT_DIR / "results" / "fp_candidates_scene3.csv").head(6)
cmap = ListedColormap(["black", "red", "blue", "limegreen", "gray", "orange"])
fig, ax = plt.subplots(len(cand), 4, figsize=(14, 3.4 * len(cand)))
for k, (_, row) in enumerate(cand.iterrows()):
    i = int(row.i); img = U.load_patch(row.rel)[0].astype(np.float32)
    y = YV[i] > 0; s = S[i].astype(np.float32); p = s >= THR
    near = binary_dilation(y, np.ones((3, 3), bool), iterations=R) & ~y if y.any() else np.zeros_like(y)
    m = np.zeros(y.shape, np.uint8)
    m[~y & p & ~near] = 1; m[y & ~p] = 2; m[y & p] = 3; m[~y & ~p & near] = 4; m[~y & p & near] = 5
    ax[k, 0].imshow(np.stack([norm(img[b]) for b in (3, 2, 1)], -1))
    ax[k, 1].imshow(np.stack([norm(img[b]) for b in (11, 7, 3)], -1))
    ax[k, 2].imshow(s, cmap="magma", vmin=vmin, vmax=vmax); ax[k, 2].contour(s, levels=[THR], colors="white", linewidths=0.8)
    ax[k, 3].imshow(m, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
    for a in ax[k]: a.axis("off")
    ax[k, 0].set_title(row.rel.split("/")[-1][:-4], fontsize=9, loc="left")
for a, t in zip(ax[0], ["RGB", "SWIR B12/B8/B4", f"score (white = threshold {THR:.2f})", "error map"]): a.text(0.5, 1.12, t, transform=a.transAxes, ha="center", fontsize=10)
fig.legend(handles=[Patch(color=c, label=l) for c, l in [("limegreen", "TP"), ("blue", "FN"), ("red", "FP far (>100 px)"), ("orange", "FP near (<=100 px)"), ("gray", "TN near fire"), ("black", "TN far")]], loc="lower center", ncol=6, fontsize=9)
plt.tight_layout(rect=[0, 0.02, 1, 1]); plt.savefig(U.PROJECT_DIR / "results" / "scene3_error_panels.png", dpi=110)
