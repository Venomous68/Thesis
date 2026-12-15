import numpy as np, pandas as pd
import unet_loso as U

idx = U.load_index()
NB = 4000
scores = {
    "B12": (lambda b11, b12: b12, 1.5),
    "B12/B11": (lambda b11, b12: b12 / np.maximum(b11, 1e-6), 5.0),
    "ratio gated by B12>=0.24": (lambda b11, b12: np.where(b12 >= 0.24, b12 / np.maximum(b11, 1e-6), 0.0), 5.0),
}

def metrics(hf, hn):
    hf, hn = hf[::-1].astype(np.float64), hn[::-1].astype(np.float64)
    tp, fp = np.cumsum(hf), np.cumsum(hn)
    P, N = tp[-1], fp[-1]
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / P
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * prec))
    fpr = fp / N
    r = lambda t: float(rec[fpr <= t].max()) if (fpr <= t).any() else 0.0
    prev = P / (P + N)
    return ap, ap / prev, r(0.00125), r(0.01), prev

rows = []
for s in (1, 2, 3):
    te = idx[idx.scene == s].reset_index(drop=True)
    H = {k: [np.zeros(NB, np.int64), np.zeros(NB, np.int64)] for k in scores}
    for i, rel in enumerate(te.rel):
        img, aer, lab = U.load_patch(rel)
        b11 = img[10].astype(np.float32) / 10000.0
        b12 = img[11].astype(np.float32) / 10000.0
        y = lab > 0
        for k, (fn, hi) in scores.items():
            sc = np.clip(fn(b11, b12), 0, hi - 1e-6)
            b = (sc / hi * NB).astype(np.int64)
            H[k][0] += np.bincount(b[y], minlength=NB)
            H[k][1] += np.bincount(b[~y], minlength=NB)
        if i % 100 == 0: print("scene", s, i, "/", len(te), flush=True)
    for k in scores:
        ap, lift, r1, r2, prev = metrics(*H[k])
        rows.append({"scene": s, "score": k, "ap": ap, "lift": lift, "r_fpr_0125": r1, "r_fpr_1": r2, "prevalence": prev})
d = pd.DataFrame(rows)
d.to_csv(U.PROJECT_DIR / "results" / "pixel_index_baseline.csv", index=False)
print(d.round(4).to_string(index=False))
