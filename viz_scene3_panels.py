import numpy as np, pandas as pd, torch, gc
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import unet_loso as U

FOLD, SEED, CFG, THR = 3, 0, "c1", 0.4750781249999996
out = U.PROJECT_DIR / "results" / "diagnostics"
pt = pd.read_csv(out / "scene3_patch_confusion.csv")
sel = U.CONFIGS[CFG]
idx = U.load_index()
tr = idx[idx.scene != FOLD].reset_index(drop=True)
te = idx[idx.scene == FOLD].reset_index(drop=True)

fire = te[te.fire_px > 0].sort_values("fire_px")
fire_pick = [int(fire.index[int(q * (len(fire) - 1))]) for q in (1.0, 0.75, 0.5, 0.25)]
zero = te[te.fire_px == 0].index
zero_pick = [int(i) for i in pt.loc[zero].sort_values("fp", ascending=False).index[:2]]
picks = fire_pick + zero_pick
print("picked rows:", picks, te.loc[picks, "rel"].tolist())

bank = U.build_bank(tr, n_fire=1500, seed=SEED)
stats = U.norm_stats(bank); del bank; gc.collect()
model = U.UNetSlim(n_classes=2, n_channels=len(sel), base=16, k=3).to(U.DEVICE)
model.load_state_dict(torch.load(U.PROJECT_DIR / "results" / f"unet_b16_s3000_heldout{FOLD}.pt", map_location=U.DEVICE))
sub = te.loc[picks].reset_index(drop=True)
S, Y = U.score_scene(model, stats, sub, sel)

def stretch(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)

fig, axs = plt.subplots(2, len(picks), figsize=(3.5 * len(picks), 7.4))
for j in range(len(picks)):
    img, aer, lab = U.load_patch(sub.rel[j])
    x = img.astype(np.float32) / 10000.0
    swir = np.dstack([stretch(x[11]), stretch(x[7]), stretch(x[3])])
    prob = 1 / (1 + np.exp(-S[j].astype(np.float32)))
    y = (Y[j] > 0).astype(float)
    for r in range(2):
        a = axs[r, j]
        a.imshow(swir if r == 0 else prob, cmap=None if r == 0 else "inferno", vmin=0, vmax=1)
        if y.any():
            a.contour(y, levels=[0.5], colors="cyan", linewidths=0.9)
        a.set_xticks([]); a.set_yticks([])
    axs[0, j].set_title(f"{Path(sub.rel[j]).stem}\n{int(sub.fire_px[j])} fire px", fontsize=9)
    axs[1, j].set_title(f"U-Net, max prob {prob.max():.2f}", fontsize=9)
axs[0, 0].set_ylabel("SWIR B12/B8/B4 + label outline", fontsize=8)
axs[1, 0].set_ylabel("Fire probability (c1, seed 0)", fontsize=8)
fig.tight_layout()
fig.savefig(out / "scene3_panels_c1_seed0.png", dpi=150)
