import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import unet_loso as U

idx = U.load_index()
rng = np.random.default_rng(0)
picks = []
for sc in (1, 2, 3):
    pool = idx[(idx.scene == sc) & (idx.fire_px > 0)]
    picks.append(pool.iloc[np.sort(rng.choice(len(pool), 2, replace=False))])
sel = pd.concat(picks).reset_index(drop=True)

def stretch(rgb):
    lo, hi = np.percentile(rgb, [2, 98], axis=(0, 1))
    return np.clip((rgb - lo) / np.maximum(hi - lo, 1e-6), 0, 1)

fig, axes = plt.subplots(2, 6, figsize=(21, 7.5))
for j, row in sel.iterrows():
    img, aer, lab = U.load_patch(row["rel"])
    img = img.astype(np.float32) / 10000.0
    swir = stretch(np.stack([img[11], img[7], img[3]], -1))
    nat = stretch(np.stack([img[3], img[2], img[1]], -1))
    for r, im in enumerate((swir, nat)):
        a = axes[r, j]
        a.imshow(im)
        a.contour(lab > 0, levels=[0.5], colors="cyan", linewidths=0.9)
        a.set_xticks([]); a.set_yticks([])
    axes[0, j].set_title(f"scene {int(row['scene'])}: {row['rel'].split('/')[-1][:-4]}\nfire px {int((lab > 0).sum())}", fontsize=8)
axes[0, 0].set_ylabel("SWIR false colour", fontsize=10)
axes[1, 0].set_ylabel("Natural colour", fontsize=10)
fig.suptitle("Sen2Fire fire patches, scenes 1-3 (2 random per scene, seed 0); SWIR composite R=B12 G=B8 B=B4; label outline in cyan", fontsize=12)
plt.tight_layout()
out = U.PROJECT_DIR / "results" / "fire_examples_scenes123.png"
plt.savefig(out, dpi=150)
sel[["scene", "rel", "fire_px"]].to_csv(U.PROJECT_DIR / "results" / "fire_examples_scenes123.csv", index=False)
print(sel[["scene", "rel", "fire_px"]].to_string(index=False))
