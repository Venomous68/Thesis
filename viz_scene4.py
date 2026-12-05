import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import unet_loso as U
from unet_slim import UNetSlim

FINAL = U.PROJECT_DIR / "results" / "final"
sel = U.CONFIGS["c1"]
st = np.load(FINAL / "final_c1_seed0_stats.npz")
model = UNetSlim(n_classes=2, n_channels=len(sel), base=16).to(U.DEVICE)
model.load_state_dict(torch.load(FINAL / "final_c1_seed0.pt", map_location=U.DEVICE))
test = pd.DataFrame({"rel": sorted(f"scene4/{p.name}" for p in (U.EXTRACT_DIR / "scene4").glob("*.npz"))})
S, YV = U.score_scene(model, (st["mean"], st["std"]), test, sel)

ps = np.array([np.sort(S[i].ravel().astype(np.float32))[-200:].mean() for i in range(len(S))])
fire = YV.reshape(len(YV), -1).max(axis=1) > 0
fidx, nidx = np.flatnonzero(fire), np.flatnonzero(~fire)
rows = {
    "Best hits (highest score, fire)": fidx[np.argsort(-ps[fidx])[:3]],
    "Worst misses (lowest score, fire)": fidx[np.argsort(ps[fidx])[:3]],
    "Worst false alarms (highest score, no fire)": nidx[np.argsort(-ps[nidx])[:3]],
    "Random fire patches (seed 0)": np.random.default_rng(0).choice(fidx, 3, replace=False),
}
vmin, vmax = np.percentile(S[::10].astype(np.float32), [1, 99.9])

fig, axes = plt.subplots(4, 6, figsize=(21, 14))
table = []
for r, (title, ids) in enumerate(rows.items()):
    for j, i in enumerate(ids):
        img, aer, lab = U.load_patch(test.rel[i])
        rgb = np.stack([img[11], img[7], img[3]], -1).astype(np.float32) / 10000.0
        lo, hi = np.percentile(rgb, [2, 98], axis=(0, 1))
        rgb = np.clip((rgb - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
        a1, a2 = axes[r, 2 * j], axes[r, 2 * j + 1]
        a1.imshow(rgb)
        a2.imshow(S[i].astype(np.float32), cmap="magma", vmin=vmin, vmax=vmax)
        for a in (a1, a2):
            if (lab > 0).any():
                a.contour(lab > 0, levels=[0.5], colors="cyan", linewidths=0.9)
            a.set_xticks([]); a.set_yticks([])
        a1.set_title(f"{test.rel[i].split('/')[-1][:-4]}\nfire px {int((lab > 0).sum())}", fontsize=8)
        a2.set_title(f"patch score {ps[i]:.2f}", fontsize=8)
        table.append({"group": title, "rel": test.rel[i], "fire_px": int((lab > 0).sum()), "patch_score": float(ps[i])})
    axes[r, 0].set_ylabel(title, fontsize=9)
fig.suptitle("Scene 4, U-Net c1 seed 0: SWIR (B12/B8/B4) with label outline (cyan) and score map", fontsize=12)
plt.tight_layout()
plt.savefig(FINAL / "scene4_qualitative_c1_seed0.png", dpi=150)
pd.DataFrame(table).to_csv(FINAL / "scene4_qualitative_c1_seed0_patches.csv", index=False)
print(pd.DataFrame(table).round(3).to_string(index=False))