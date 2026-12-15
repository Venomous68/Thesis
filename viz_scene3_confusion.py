import numpy as np, pandas as pd, torch, gc
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import unet_loso as U

THR, SEED, FOLD, CFG = 0.4750781249999996, 0, 3, "c1"
BANDS = ["B1","B2","B3","B4","B5","B6","B7","B8","B8A","B9","B11","B12"]
out = U.PROJECT_DIR / "results" / "diagnostics"; out.mkdir(parents=True, exist_ok=True)

sel = U.CONFIGS[CFG]
idx = U.load_index()
tr = idx[idx.scene != FOLD].reset_index(drop=True)
te = idx[idx.scene == FOLD].reset_index(drop=True)
bank = U.build_bank(tr, n_fire=1500, seed=SEED)
stats = U.norm_stats(bank); del bank; gc.collect()
model = U.UNetSlim(n_classes=2, n_channels=len(sel), base=16, k=3).to(U.DEVICE)
model.load_state_dict(torch.load(U.PROJECT_DIR / "results" / f"unet_b16_s3000_heldout{FOLD}.pt", map_location=U.DEVICE))
S, Y = U.score_scene(model, stats, te, sel)

rows = []
sums = {k: np.zeros(13) for k in ('tp','fp','fn','tn')}
cnt = {k: 0 for k in sums}
for i in range(len(S)):
    p = S[i].astype(np.float32) >= THR; y = Y[i] > 0
    m = {"tp": p & y, "fp": p & ~y, "fn": ~p & y, "tn": ~p & ~y}
    rows.append({"patch": te.rel[i], **{k: int(v.sum()) for k, v in m.items()}})
    img, aer, _ = U.load_patch(te.rel[i])
    x = np.concatenate([img.astype(np.float32) / 10000.0, aer.astype(np.float32)[None]], 0)
    for k, v in m.items():
        if v.any():
            sums[k] += x[:, v].sum(1); cnt[k] += int(v.sum())
pt = pd.DataFrame(rows); pt.to_csv(out / "scene3_patch_confusion.csv", index=False)
bm = pd.DataFrame({k: sums[k] / max(cnt[k], 1) for k in sums}, index=BANDS + ["aerosol"]).round(4)
bm.to_csv(out / "scene3_fp_band_means.csv"); print(bm)

tot = {k: int(pt[k].sum()) for k in ("tp","fp","fn","tn")}
fps = pt.fp.sort_values(ascending=False)
print(tot, "patches with FP>0:", int((pt.fp > 0).sum()), "of", len(pt))
print("top 10 patches share of FP:", round(fps.head(10).sum() / fps.sum(), 3), "top 50:", round(fps.head(50).sum() / fps.sum(), 3))

cm = np.array([[tot["tn"], tot["fp"]], [tot["fn"], tot["tp"]]])
fig, ax = plt.subplots(figsize=(5.2, 4.6))
ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for r in range(2):
    for c in range(2):
        ax.text(c, r, f"{cm[r,c]:,}\n{100*cm[r,c]/cm[r].sum():.1f}% of row", ha="center", va="center",
                color="white" if cm[r,c]/cm[r].sum() > 0.5 else "black")
ax.set_xticks([0,1], ["No fire", "Fire"]); ax.set_yticks([0,1], ["No fire", "Fire"])
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Scene 3 pixels, {CFG} seed {SEED}, thr {THR:.3f}")
fig.tight_layout(); fig.savefig(out / "scene3_confusion_matrix.png", dpi=200); plt.close(fig)

pick = list(fps.index[:3]) + [int(pt.tp.idxmax())]
fig, axs = plt.subplots(len(pick), 4, figsize=(13, 3.3 * len(pick)))
for r, i in enumerate(pick):
    img, aer, lab = U.load_patch(te.rel[i]); x = img.astype(np.float32) / 10000.0
    p = S[i].astype(np.float32) >= THR; y = Y[i] > 0
    rgb = np.clip(x[[3,2,1]].transpose(1,2,0) / 0.3, 0, 1)
    sw = np.clip(x[[11,7,3]].transpose(1,2,0) / 0.5, 0, 1)
    ov = np.zeros((512,512,3)); ov[p & y] = (0,.8,0); ov[p & ~y] = (.9,0,0); ov[~p & y] = (0,.3,1)
    for a, im, t in zip(axs[r], [rgb, sw, y.astype(float), ov],
                        ["True colour B4/B3/B2", "SWIR B12/B8/B4", "Fire label", "Green TP, red FP, blue FN"]):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None); a.set_xticks([]); a.set_yticks([])
        if r == 0: a.set_title(t, fontsize=9)
    axs[r,0].set_ylabel(f"patch {i}\nFP {pt.fp[i]:,} TP {pt.tp[i]:,}", fontsize=8)
fig.tight_layout(); fig.savefig(out / "scene3_fp_examples.png", dpi=150); plt.close(fig)

