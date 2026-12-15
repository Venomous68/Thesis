import numpy as np, pandas as pd, torch, gc
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import unet_loso as U

FOLD, SEED, CFG, THR = 3, 0, "c2", 0.5229375000000003
out = U.PROJECT_DIR / "results" / "diagnostics"
sel = U.CONFIGS[CFG]
idx = U.load_index()
tr = idx[idx.scene != FOLD].reset_index(drop=True)
te = idx[idx.scene == FOLD].reset_index(drop=True)
bank = U.build_bank(tr, n_fire=1500, seed=SEED)
stats = U.norm_stats(bank); del bank; gc.collect()
model = U.UNetSlim(n_classes=2, n_channels=len(sel), base=16, k=3).to(U.DEVICE)
model.load_state_dict(torch.load(U.PROJECT_DIR / "results" / f"unet_b16_s3000_heldout{FOLD}_{CFG}.pt", map_location=U.DEVICE))
S, Y = U.score_scene(model, stats, te, sel)

tp = fp = fn = tn = 0
for i in range(len(S)):
    p = S[i].astype(np.float32) >= THR; y = Y[i] > 0
    tp += int((p & y).sum()); fp += int((p & ~y).sum()); fn += int((~p & y).sum()); tn += int((~p & ~y).sum())
print({"tp": tp, "fp": fp, "fn": fn, "tn": tn})

mats = {"c1 (13 ch), thr 0.475": np.array([[107847260, 19579304], [1666851, 3027161]]),
        f"{CFG} (12 ch, no aerosol), thr {THR:.3f}": np.array([[tn, fp], [fn, tp]])}
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
for a, (t, cm) in zip(axs, mats.items()):
    a.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for r in range(2):
        for c in range(2):
            v = cm[r, c] / cm[r].sum()
            a.text(c, r, f"{cm[r,c]:,}\n{100*v:.1f}% of row", ha="center", va="center", color="white" if v > 0.5 else "black")
    a.set_xticks([0, 1], ["No fire", "Fire"]); a.set_yticks([0, 1], ["No fire", "Fire"])
    a.set_xlabel("Predicted"); a.set_ylabel("True"); a.set_title(t, fontsize=10)
fig.suptitle("Scene 3 pixels, seed 0")
fig.savefig(out / "scene3_confusion_c1_vs_c2.png", dpi=200); plt.close(fig)

names = ["scene_3_patch_2_24", "scene_3_patch_7_21", "scene_3_patch_14_26", "scene_3_patch_6_22", "scene_3_patch_9_36", "scene_3_patch_3_35"]
stems = te.rel.map(lambda r: Path(r).stem)
rows = [int(stems[stems == n].index[0]) for n in names]

def stretch(a):
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)

fig, axs = plt.subplots(2, len(rows), figsize=(3.5 * len(rows) + 1, 7.4), constrained_layout=True)
for j, i in enumerate(rows):
    img, aer, lab = U.load_patch(te.rel[i])
    x = img.astype(np.float32) / 10000.0
    swir = np.dstack([stretch(x[11]), stretch(x[7]), stretch(x[3])])
    prob = 1 / (1 + np.exp(-S[i].astype(np.float32)))
    y = (Y[i] > 0).astype(float)
    axs[0, j].imshow(swir)
    im = axs[1, j].imshow(prob, cmap="inferno", vmin=0, vmax=1)
    for a in axs[:, j]:
        if y.any():
            a.contour(y, levels=[0.5], colors="cyan", linewidths=0.9)
        a.set_xticks([]); a.set_yticks([])
    axs[0, j].set_title(f"{names[j]}\n{int(te.fire_px[i])} fire px", fontsize=9)
    axs[1, j].set_title(f"{CFG}, max score {prob.max():.2f}", fontsize=9)
axs[0, 0].set_ylabel("SWIR B12/B8/B4 + label outline", fontsize=8)
axs[1, 0].set_ylabel(f"Model score ({CFG}, seed 0)", fontsize=8)
fig.colorbar(im, ax=axs[1, :], fraction=0.012, label="sigmoid of logit difference (not calibrated)")
fig.savefig(out / "scene3_panels_c2_seed0.png", dpi=150)
