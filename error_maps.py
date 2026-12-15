import gc, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import binary_dilation
import unet_loso as U
THR, R, fold, sel = 0.475078, 100, 3, U.CONFIGS["c1"]
idx = U.load_index()
tr = idx[idx.scene != fold].reset_index(drop=True); te = idx[idx.scene == fold].reset_index(drop=True)
bank = U.build_bank(tr, n_fire=1500, seed=0); stats = U.norm_stats(bank); del bank; gc.collect()
model = U.UNetSlim(n_classes=2, n_channels=len(sel), base=16, k=3).to(U.DEVICE)
model.load_state_dict(torch.load(U.PROJECT_DIR / "results" / f"unet_b16_s3000_heldout{fold}.pt", map_location=U.DEVICE))
S, YV = U.score_scene(model, stats, te, sel)
st = np.ones((3, 3), bool); c = dict(TP=0, FN=0, FP_near=0, FP_far=0, TN_near=0, TN_far=0)
near_masks = {}
for i in range(len(S)):
    y = YV[i] > 0; p = S[i].astype(np.float32) >= THR
    near = binary_dilation(y, st, iterations=R) & ~y if y.any() else np.zeros_like(y)
    near_masks[i] = near
    c["TP"] += int((y & p).sum()); c["FN"] += int((y & ~p).sum())
    c["FP_near"] += int((~y & p & near).sum()); c["FP_far"] += int((~y & p & ~near).sum())
    c["TN_near"] += int((~y & ~p & near).sum()); c["TN_far"] += int((~y & ~p & ~near).sum())
pd.DataFrame([c]).to_csv(U.PROJECT_DIR / "results" / "scene3_tolerance_confusion.csv", index=False); print(c, flush=True)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, (title, fp, tn) in zip(ax, [("Standard (r=0)", c["FP_near"] + c["FP_far"], c["TN_near"] + c["TN_far"]), (f"Near-fire (<= {R} px) excluded", c["FP_far"], c["TN_far"])]):
    m = np.array([[tn, fp], [c["FN"], c["TP"]]], float); rn = m / m.sum(1, keepdims=True)
    a.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(m): a.text(j, i, f"{int(v):,}\n{rn[i, j]*100:.1f}%", ha="center", va="center", fontsize=9, color="white" if rn[i, j] > .5 else "black")
    a.set_xticks([0, 1], ["pred no fire", "pred fire"]); a.set_yticks([0, 1], ["true no fire", "true fire"]); a.set_title(title, fontsize=10)
plt.tight_layout(); plt.savefig(U.PROJECT_DIR / "results" / "scene3_tolerance_confusion.png", dpi=130); plt.close()
cand = pd.read_csv(U.PROJECT_DIR / "results" / "fp_candidates_scene3.csv").head(6)
cmap = ListedColormap(["black", "red", "blue", "limegreen", "gray", "orange"])
fig, ax = plt.subplots(2, 3, figsize=(12, 8))
for a, (_, row) in zip(ax.ravel(), cand.iterrows()):
    i = int(row.i); y = YV[i] > 0; p = S[i].astype(np.float32) >= THR; near = near_masks[i]
    m = np.zeros(y.shape, np.uint8)
    m[~y & p & ~near] = 1; m[y & ~p] = 2; m[y & p] = 3; m[~y & ~p & near] = 4; m[~y & p & near] = 5
    a.imshow(m, cmap=cmap, vmin=0, vmax=5, interpolation="nearest"); a.axis("off"); a.set_title(row.rel.split("/")[-1][:-4], fontsize=9)
plt.tight_layout(); plt.savefig(U.PROJECT_DIR / "results" / "scene3_error_maps.png", dpi=130)
