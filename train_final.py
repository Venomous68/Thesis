import json, time
import numpy as np, torch
import unet_loso as U

STEPS = 3000
OUT = U.PROJECT_DIR / "results" / "final"
OUT.mkdir(exist_ok=True)


def main():
    idx = U.load_index()
    assert set(idx.scene) == {1, 2, 3}
    env = {"torch": torch.__version__, "cuda": torch.version.cuda, "device": U.DEVICE,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "steps": STEPS, "patches": len(idx)}
    (OUT / "env.json").write_text(json.dumps(env, indent=1))
    print(env, flush=True)
    for cfg in ("c1", "c4"):
        for seed in (0, 1, 2):
            tag = f"final_{cfg}_seed{seed}"
            ckpt = OUT / f"{tag}.pt"
            if ckpt.exists():
                print("skip", tag, flush=True)
                continue
            t0 = time.perf_counter()
            bank = U.build_bank(idx, n_fire=1500, seed=seed)
            stats = U.norm_stats(bank)
            np.savez(OUT / f"{tag}_stats.npz", mean=stats[0], std=stats[1])
            U.train(bank, stats, STEPS, seed, ckpt, U.CONFIGS[cfg])
            with open(OUT / "train_times.csv", "a") as f:
                f.write(f"{tag},{time.perf_counter() - t0:.0f}\n")
            del bank
            print("done", tag, flush=True)


if __name__ == "__main__":
    main()