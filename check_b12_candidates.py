import numpy as np, pandas as pd
import unet_loso as U

idx = U.load_index()
te = idx[idx.scene == 3].reset_index(drop=True)
pt = pd.read_csv(U.PROJECT_DIR / "results" / "diagnostics" / "scene3_patch_confusion.csv")
rows = []
for i, rel in enumerate(te.rel):
    img, aer, lab = U.load_patch(rel)
    b11 = img[10].astype(np.float32) / 10000.0
    b12 = img[11].astype(np.float32) / 10000.0
    a = b12 >= 0.24
    b = a & (b12 / np.maximum(b11, 1e-6) >= 1.45)
    y = lab > 0
    rows.append({"patch": rel, "fire_px": int(y.sum()), "b12_ge_024": int(a.sum()),
                 "b12_ratio": int(b.sum()), "b12_ge_024_in_label": int((a & y).sum()),
                 "fp": int(pt.fp[i]), "tp": int(pt.tp[i])})
d = pd.DataFrame(rows)
d.to_csv(U.PROJECT_DIR / "results" / "diagnostics" / "scene3_b12_candidates.csv", index=False)
z, f = d[d.fire_px == 0], d[d.fire_px > 0]
print("patches: no-fire", len(z), "fire", len(f))
for col in ("b12_ge_024", "b12_ratio"):
    print(col, "| no-fire patches with >=1/>=10/>=100 px:",
          [int((z[col] >= t).sum()) for t in (1, 10, 100)],
          "| fire patches:", [int((f[col] >= t).sum()) for t in (1, 10, 100)])
print("total FP", int(d.fp.sum()), "| FP in no-fire patches", int(z.fp.sum()),
      "| FP in no-fire patches with >=10 ratio px", int(z[z.b12_ratio >= 10].fp.sum()))
print("share of B12>=0.24 px inside label:", round(d.b12_ge_024_in_label.sum() / max(d.b12_ge_024.sum(), 1), 3))
print(z.sort_values("b12_ratio", ascending=False).head(8)[["patch", "b12_ge_024", "b12_ratio", "fp"]].to_string(index=False))
