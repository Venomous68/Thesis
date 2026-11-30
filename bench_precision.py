import sys, time, os, statistics
import numpy as np, pandas as pd, torch
import unet_loso as U
from unet_slim import UNetSlim

torch.set_num_threads(4)
P = U.PROJECT_DIR
STATS = P / "results" / "bench_stats_fold3.npz"
CKPT = P / "results" / "unet_b16_s3000_heldout3.pt"
OUT = P / "results" / "precision_bench.csv"


def make_stats():
    idx = U.load_index()
    tr = idx[idx.scene != 3].reset_index(drop=True)
    bank = U.build_bank(tr, n_fire=1500, seed=0)
    m, s = U.norm_stats(bank)
    np.savez(STATS, mean=m, std=s)
    print("saved", STATS, m.ravel()[:3], s.ravel()[:3])


def evaluate(dtype):
    st = np.load(STATS)
    mean, std = st["mean"], st["std"]
    idx = U.load_index()
    test = idx[idx.scene == 3].reset_index(drop=True)
    model = UNetSlim(n_classes=2, n_channels=13, base=16)
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()
    if dtype == "fp16":
        model = model.half()
    tmp = P / "results" / f"_size_{dtype}.tmp"
    torch.save(model.state_dict(), tmp)
    size_mb = os.path.getsize(tmp) / 1e6
    tmp.unlink()
    n = len(test)
    S = np.empty((n, 512, 512), np.float16)
    YV = np.empty((n, 512, 512), np.uint8)
    ts = []
    with torch.inference_mode():
        for i, rel in enumerate(test.rel):
            img, aer, lab = U.load_patch(rel)
            x = np.concatenate([img.astype(np.float32) / 10000.0, aer.astype(np.float32)[None]], 0)[None]
            x = torch.from_numpy(np.ascontiguousarray((x - mean) / std))
            if dtype == "fp16":
                x = x.half()
            t0 = time.perf_counter()
            z = model(x)
            ts.append(time.perf_counter() - t0)
            S[i] = (z[0, 1].float() - z[0, 0].float()).numpy().astype(np.float16)
            YV[i] = lab
            if i % 100 == 0:
                print(f"  {i}/{n}", flush=True)
    nonfinite = int((~np.isfinite(S)).sum())
    m = U.metrics(S, YV)
    row = {"dtype": dtype, "ap": m["ap"], "lift": m["lift"], "r_fpr_0125": m["r_fpr_0125"],
           "r_fpr_1": m["r_fpr_1"], "patch_ap": m["patch_ap"], "state_dict_MB": size_mb,
           "median_ms": 1000 * statistics.median(ts), "min_ms": 1000 * min(ts),
           "max_ms": 1000 * max(ts), "nonfinite_scores": nonfinite,
           "threads": torch.get_num_threads(), "torch": torch.__version__, "patches": n}
    df = pd.DataFrame([row])
    if OUT.exists():
        df = pd.concat([pd.read_csv(OUT), df], ignore_index=True)
    df.to_csv(OUT, index=False)
    print(row)


if __name__ == "__main__":
    make_stats() if sys.argv[1] == "stats" else evaluate(sys.argv[1])