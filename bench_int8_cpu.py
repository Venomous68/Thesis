import io, sys, time, statistics
import numpy as np, pandas as pd, torch
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.backend_config import get_onednn_backend_config
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
import unet_loso as U
from unet_slim import UNetSlim
from bench_precision import STATS, CKPT, P

OUT = P / "results" / "precision_bench_int8_cpu.csv"
torch.set_num_threads(4)
torch.backends.quantized.engine = "onednn"
st = np.load(STATS)
mean, std = st["mean"], st["std"]
idx = U.load_index()

def prep(rel):
    img, aer, lab = U.load_patch(rel)
    x = np.concatenate([img.astype(np.float32) / 10000.0, aer.astype(np.float32)[None]], 0)[None]
    return torch.from_numpy(np.ascontiguousarray((x - mean) / std)), lab

def sd_mb(m):
    b = io.BytesIO(); torch.save(m.state_dict(), b); return b.getbuffer().nbytes / 1e6

def run(model, test, tag):
    n = len(test)
    S = np.empty((n, 512, 512), np.float16); YV = np.empty((n, 512, 512), np.uint8); ts = []
    with torch.inference_mode():
        for i, rel in enumerate(test.rel):
            x, lab = prep(rel)
            t0 = time.perf_counter(); z = model(x); ts.append(time.perf_counter() - t0)
            S[i] = (z[0, 1] - z[0, 0]).numpy().astype(np.float16); YV[i] = lab
            if i % 100 == 0: print(tag, i, n, flush=True)
    m = U.metrics(S, YV)
    return m, ts, int((~np.isfinite(S)).sum())

fp32 = UNetSlim(n_classes=2, n_channels=13, base=16)
fp32.load_state_dict(torch.load(CKPT, map_location="cpu")); fp32.eval()
calib = idx[idx.scene.isin([1, 2])].sample(n=32, random_state=0)
ex = (torch.zeros(1, 13, 512, 512),)
prepared = prepare_fx(fp32, get_default_qconfig_mapping("onednn"), ex, backend_config=get_onednn_backend_config())
with torch.inference_mode():
    for rel in calib.rel: prepared(prep(rel)[0])
q = convert_fx(prepared, backend_config=get_onednn_backend_config()); q.eval()
test = idx[idx.scene == 3].reset_index(drop=True)
m, ts, nf = run(q, test, "int8")
sub = test.iloc[:20]
_, ts32, _ = run(fp32, sub, "fp32-latency")
row = {"dtype": "int8_static_onednn", "device": "cpu 4 threads", "ap": m["ap"], "lift": m["lift"], "r_fpr_0125": m["r_fpr_0125"], "r_fpr_1": m["r_fpr_1"], "patch_ap": m["patch_ap"], "median_ms": 1000 * statistics.median(ts), "fp32_median_ms_first20": 1000 * statistics.median(ts32), "state_dict_MB": sd_mb(q), "fp32_state_dict_MB": sd_mb(fp32), "nonfinite_scores": nf, "calib_patches": len(calib), "calib_scenes": "1,2", "torch": torch.__version__, "patches": len(test)}
pd.DataFrame([row]).to_csv(OUT, index=False)
print(row)
