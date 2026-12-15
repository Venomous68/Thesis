import gc, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation
import unet_loso as U
fold, sel, W = 3, U.CONFIGS["c1"], 64
idx = U.load_index()
tr = idx[idx.scene != fold].reset_index(drop=True); te = idx[idx.scene == fold].reset_index(drop=True)
bank = U.build_bank(tr, n_fire=1500, seed=0); stats = U.norm_stats(bank); del bank; gc.collect()
model = U.UNetSlim(n_classes=2, n_channels=len(sel), base=16, k=3).to(U.DEVICE)
model.load_state_dict(torch.load(U.PROJECT_DIR / "results" / f"unet_b16_s3000_heldout{fold}.pt", map_location=U.DEVICE))
S, YV = U.score_scene(model, stats, te, sel)
st = np.ones((3, 3), bool); rows = []
for i in range(len(S)):
    y = YV[i] > 0
    ex = binary_dilation(y, st, iterations=4) if y.any() else y
    s = S[i].astype(np.float32).copy(); s[ex] = -np.inf
    j = int(np.argmax(s)); r, c = divmod(j, 512)
    rows.append({"i": i, "rel": te.rel[i], "max_fp_score": float(s[r, c]), "r": r, "c": c, "patch_fire_px": int(y.sum())})
df = pd.DataFrame(rows).sort_values("max_fp_score", ascending=False).reset_index(drop=True)
df.head(30).to_csv(U.PROJECT_DIR / "results" / "fp_candidates_scene3.csv", index=False)
print(df.head(12).to_string(), flush=True)
print("max fire-pixel score in scene:", float(max(S[i].astype(np.float32)[YV[i] > 0].max() for i in range(len(S)) if (YV[i] > 0).any())))
def norm(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
top = df.head(8)
fig, ax = plt.subplots(len(top), 4, figsize=(10, 2.6 * len(top)))
for k, row in top.iterrows():
    img, aer, lab = U.load_patch(row.rel); img = img.astype(np.float32)
    r0 = int(np.clip(row.r - W, 0, 512 - 2 * W)); c0 = int(np.clip(row.c - W, 0, 512 - 2 * W))
    sl = (slice(r0, r0 + 2 * W), slice(c0, c0 + 2 * W))
    rgb = np.stack([norm(img[b]) for b in (3, 2, 1)], -1)[sl]
    swir = np.stack([norm(img[b]) for b in (11, 7, 3)], -1)[sl]
    ax[k, 0].imshow(rgb); ax[k, 1].imshow(swir)
    ax[k, 2].imshow(S[int(row.i)][sl].astype(np.float32), cmap="magma"); ax[k, 3].imshow(lab[sl] > 0, cmap="gray")
    for a in ax[k]: a.axis("off")
    ax[k, 0].set_title(f"{row.rel.split('/')[-1][:18]} s={row.max_fp_score:.2f}", fontsize=7)
for a, t in zip(ax[0], ["RGB", "SWIR B12/B8/B4", "score", "label"]): a.text(0.5, 1.25, t, transform=a.transAxes, ha="center", fontsize=9)
plt.tight_layout(); plt.savefig(U.PROJECT_DIR / "results" / "fp_inspection_scene3.png", dpi=130)
