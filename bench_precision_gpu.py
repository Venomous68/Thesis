import sys, time, statistics
import numpy as np, pandas as pd, torch
import unet_loso as U
from unet_slim import UNetSlim
from bench_precision import STATS, CKPT, P

OUT = P / "results" / "precision_bench_gpu.csv"


def evaluate(dtype):
    dev = torch.device("cuda")
    dt = torch.float16 if dtype == "fp16" else torch.float32
    st = np.load(STATS)
    mean, std = st["mean"], st["std"]
    idx = U.load_index()
    test = idx[idx.scene == 3].reset_index(drop=True)
    model = UNetSlim(n_classes=2, n_channels=13, base=16)
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval().to(dev, dt)
    with torch.inference_mode():
        for _ in range(10):
            model(torch.zeros(1, 13, 512, 512, device=dev, dtype=dt))
        torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    n = len(test)
    S = np.empty((n, 512, 512), np.float16)
    YV = np.empty((n, 512, 512), np.uint8)
    ts = []
    with torch.inference_mode():
        for i, rel in enumerate(test.rel):
            img, aer, lab = U.load_patch(rel)
            x = np.concatenate([img.astype(np.float32) / 10000.0, aer.astype(np.float32)[None]], 0)[None]
            x = torch.from_numpy(np.ascontiguousarray((x - mean) / std)).to(dev, dt)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            z = model(x)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
            S[i] = (z[0, 1].float() - z[0, 0].float()).cpu().numpy().astype(np.float16)
            YV[i] = lab
            if i % 100 == 0:
                print(f"  {i}/{n}", flush=True)
    nonfinite = int((~np.isfinite(S)).sum())
    m = U.metrics(S, YV)
    row = {"dtype": dtype, "device": torch.cuda.get_device_name(0), "ap": m["ap"], "lift": m["lift"],
           "r_fpr_0125": m["r_fpr_0125"], "r_fpr_1": m["r_fpr_1"], "patch_ap": m["patch_ap"],
           "median_ms": 1000 * statistics.median(ts), "min_ms": 1000 * min(ts), "max_ms": 1000 * max(ts),
           "peak_gpu_MB": torch.cuda.max_memory_allocated() / 1e6, "nonfinite_scores": nonfinite,
           "torch": torch.__version__, "patches": n}
    df = pd.DataFrame([row])
    if OUT.exists():
        df = pd.concat([pd.read_csv(OUT), df], ignore_index=True)
    df.to_csv(OUT, index=False)
    print(row)


if __name__ == "__main__":
    evaluate(sys.argv[1])
