import argparse, json, zipfile
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from evalkit import PATCH_PX, average_precision, recall_at_fpr, confusion, scores

ROOT = Path(__file__).resolve().parent
EXTRACT = ROOT / "data" / "sen2fire"
REF_ZIP = ROOT / "data" / "reference" / "Baseline_code.zip"
OUT = ROOT / "results" / "final"
W_B12, N_B12, W_R, N_R = 0.02, 50, 0.05, 60


def scene_of(rel):
    return int(rel.replace("\\", "/").split("/")[0][-1])


def build_hist(items):
    H = np.zeros((len(items), 2, N_B12 * N_R), dtype=np.int32)
    pos = np.zeros(len(items), dtype=np.int64)
    for i, rel in enumerate(items):
        with np.load(EXTRACT / rel) as d:
            img, lb = d["image"], d["label"] > 0
        b11 = img[10].astype(np.float32) / 10000.0
        b12 = img[11].astype(np.float32) / 10000.0
        valid = b11 > 0.05
        ratio = b12 / np.maximum(b11, 1e-6)
        flat = (np.clip((b12 / W_B12).astype(np.int32), 0, N_B12 - 1) * N_R
                + np.clip((ratio / W_R).astype(np.int32), 0, N_R - 1))
        H[i, 1] = np.bincount(flat[valid & lb], minlength=N_B12 * N_R)
        H[i, 0] = np.bincount(flat[valid & ~lb], minlength=N_B12 * N_R)
        pos[i] = lb.sum()
    return H, pos


def sample_split(items, n_pos, n_neg, rng):
    Xs, ys, ps = [], [], []
    for i, rel in enumerate(items):
        with np.load(EXTRACT / rel) as d_:
            img = d_["image"]
            aer = d_["aerosol"].ravel().astype(np.float32)
            lb = (d_["label"] > 0).ravel()
        X = img.reshape(img.shape[0], -1).astype(np.float32)
        N = X.shape[1]
        pos_all = np.flatnonzero(lb)
        pos = rng.choice(pos_all, size=min(n_pos, len(pos_all)), replace=False) if len(pos_all) else pos_all
        cand = rng.integers(0, N, size=n_neg * 2)
        neg = cand[~lb[cand]][:n_neg]
        idx = np.concatenate([pos, neg])
        ratio = (X[11, idx] / np.maximum(X[10, idx], 1.0))[:, None]
        Xs.append(np.hstack([X[:, idx].T, ratio, aer[idx][:, None]]).astype(np.float32))
        ys.append(lb[idx].astype(np.uint8))
        ps.append(np.full(len(idx), i, dtype=np.int32))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ps)


def nat_w(y, g, P):
    n_pos = np.bincount(g[y == 1], minlength=len(P))
    n_neg = np.bincount(g[y == 0], minlength=len(P))
    return np.where(y == 1, P[g] / np.maximum(n_pos[g], 1), (PATCH_PX - P[g]) / np.maximum(n_neg[g], 1))


def scene_median(items):
    m = []
    for rel in items:
        with np.load(EXTRACT / rel) as d:
            m.append(float(np.median(d["aerosol"])))
    return float(np.median(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, required=True)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if (a.scene == 4) != a.final:
        raise SystemExit("scene 4 needs --final, and --final is only for scene 4")
    out = OUT / ("scene4_baselines.json" if a.final else "dryrun_baselines_scene3.json")
    if a.final and out.exists():
        raise SystemExit("final evaluation already done")
    splits = {}
    with zipfile.ZipFile(REF_ZIP) as zf:
        for n in ["train", "val"]:
            splits[n] = [l.strip() for l in zf.read(f"dataset/{n}.txt").decode("utf-8").splitlines() if l.strip()]
    h = np.load(ROOT / "data" / "baseline_hist.npz")
    Pv = h["pva"].astype(float)
    rs = np.load(ROOT / "data" / "rf_samples.npz")
    Xtr, ytr, gtr = rs["Xtr"], rs["ytr"], rs["ptr_id"]
    r3 = np.load(ROOT / "data" / "rf_samples_scene3_balanced.npz")
    X3, y3, g3 = r3["X3"], r3["y3"], r3["g3"]
    sc_tr = np.array([scene_of(r) for r in splits["train"]])
    med = {s: scene_median([r for r in splits["train"] if scene_of(r) == s]) for s in sorted(set(sc_tr))}
    if a.final:
        items = sorted(f"scene4/{p.name}" for p in (EXTRACT / "scene4").glob("*.npz"))
        H, pos = build_hist(items)
        Xf, yf = np.vstack([Xtr, X3]), np.concatenate([ytr, y3])
        scf = np.concatenate([sc_tr[gtr], np.full(len(y3), 3)])
        med[3] = scene_median(splits["val"])
        med[4] = scene_median(items)
        Xte, yte, gte = sample_split(items, 1000, 1000, np.random.default_rng(0))
        P_te, te_scene = pos.astype(float), 4
    else:
        items = splits["val"]
        H, pos = build_hist(items)
        Xf, yf, scf = Xtr, ytr, sc_tr[gtr]
        med[3] = scene_median(items)
        Xte, yte, gte, P_te, te_scene = X3, y3, g3, Pv, 3
    print("test patches:", len(items), "| fit samples:", len(yf), "| aerosol medians:", med, flush=True)

    rule = json.loads((ROOT / "results" / "frozen_rule_v1.json").read_text())
    ai, ri = round(rule["b12_min"] / W_B12), round(rule["ratio_min"] / W_R)
    cnt = (H[:, 0] + H[:, 1]).reshape(len(items), N_B12, N_R)[:, ai:, ri:].sum(axis=(1, 2))
    pred, yv = cnt >= rule["k"], pos > 0
    TP, FP = int((pred & yv).sum()), int((pred & ~yv).sum())
    FN, TN = int((~pred & yv).sum()), int((~pred & ~yv).sum())
    pr, rc = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
    pf = float(yv.mean())
    res = {"scene": te_scene, "final": a.final, "patches": len(items), "fire_patches": int(yv.sum()),
           "rule": {**rule, "TP": TP, "FP": FP, "FN": FN, "TN": TN, "precision": pr, "recall": rc,
                    "f1": 2 * pr * rc / max(pr + rc, 1e-9), "flag_all_f1": 2 * pf / (1 + pf)}}
    print(res["rule"], flush=True)

    Xn = Xf.copy()
    Xn[:, 13] -= np.array([med[s] for s in scf])
    Xt = Xte.copy()
    Xt[:, 13] -= med[te_scene]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(Xn, yf)
    s_te = model.predict_proba(Xt)[:, 1]
    wt = nat_w(yte, gte, P_te)
    sc = scores(confusion(yte, s_te >= 0.5, wt))
    apv = average_precision(yte, s_te, wt)
    res["lr_aerosol_scene_norm"] = {"ap": apv, "lift": apv / sc["prevalence"],
                                    "r_fpr_0125": recall_at_fpr(yte, s_te, 0.00125, wt),
                                    "r_fpr_1": recall_at_fpr(yte, s_te, 0.01, wt),
                                    "prevalence": sc["prevalence"]}
    print(res["lr_aerosol_scene_norm"], flush=True)
    out.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()