import numpy as np, pandas as pd
from pathlib import Path

R = Path("results")
rows = []
for cfg in ["c1", "c4", "c1_k1"]:
    for seed in [0, 1, 2]:
        for f in [1, 2, 3]:
            name = (f"unet_b16_s3000_heldout{f}" + ("" if cfg == "c1" else "_k1" if cfg == "c1_k1" else f"_{cfg}")
                    + ("" if seed == 0 else f"_seed{seed}") + "_results.csv")
            p = R / name
            if p.exists():
                r = pd.read_csv(p).iloc[0]
                rows.append(dict(config=cfg, seed=seed, fold=f, ap=r["ap"], patch_ap=r["patch_ap"]))
            else:
                print("MISSING", name)
df = pd.DataFrame(rows)
df.to_csv(R / "seed_runs_long.csv", index=False)

for m in ["ap", "patch_ap"]:
    print(f"\n=== {m} ===")
    pf = df.groupby(["config", "fold"])[m].agg(["mean", "std", "count"]).round(3)
    print(pf)
    ov = df.groupby(["config", "seed"])[m].mean().groupby("config").agg(["mean", "std", "count"]).round(3)
    print("overall (mean over folds per seed, then over seeds)\n", ov)
    d = df.pivot_table(index=["fold", "seed"], columns="config", values=m)
    d["c4_minus_c1"] = d["c4"] - d["c1"]
    print("paired c4-c1 per fold and seed\n", d["c4_minus_c1"].unstack("seed").round(3))
    for f, g in d["c4_minus_c1"].groupby("fold"):
        v = g.values
        same = (v > 0).all() or (v < 0).all()
        out = same and abs(v.mean()) > v.std(ddof=1)
        print(f"fold {f}: mean diff {v.mean():+.3f}, sd {v.std(ddof=1):.3f}, "
              f"{'outside' if out else 'within'} seed noise (n={len(v)} seeds, small sample)")
    od = d["c4_minus_c1"].groupby("seed").mean()
    print(f"overall diff per seed: {od.round(3).tolist()}; mean {od.mean():+.3f}, sd {od.std(ddof=1):.3f}")
print("\n=== paired c1_k1 - c1 (same fold, same seed) ===")
for m in ["ap", "patch_ap"]:
    d = df.pivot_table(index=["fold", "seed"], columns="config", values=m)
    diff = d["c1_k1"] - d["c1"]
    print(m)
    print(diff.unstack("seed").round(3))
    od = diff.groupby("seed").mean()
    print(f"{m}: overall diff per seed {od.round(3).tolist()}; mean {od.mean():+.3f}, sd {od.std(ddof=1):.3f}")
