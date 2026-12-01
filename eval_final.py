import argparse, json, time
import numpy as np, pandas as pd, torch
import unet_loso as U
from unet_slim import UNetSlim

FINAL = U.PROJECT_DIR / "results" / "final"
KEYS = ["ap", "lift", "r_fpr_0125", "r_fpr_1", "patch_ap", "fire_patches", "patches"]


def index_for(scene):
    d = U.EXTRACT_DIR / f"scene{scene}"
    return pd.DataFrame({"rel": sorted(f"scene{scene}/{p.name}" for p in d.glob("*.npz"))})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, required=True)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.scene == 4 and not a.final:
        raise SystemExit("scene 4 requires --final")
    if a.final and a.scene != 4:
        raise SystemExit("--final is only for scene 4")
    name = f"scene{a.scene}_unet_results.csv" if a.final else f"dryrun_scene{a.scene}_unet_results.csv"
    out = FINAL / name
    if a.final and out.exists():
        raise SystemExit(f"{out} exists: final evaluation already done")
    test = index_for(a.scene)
    print(("FINAL" if a.final else "DRY RUN (meaningless numbers)"), "scene", a.scene, len(test), "patches", flush=True)
    rows = []
    for cfg in ("c1", "c4"):
        sel = U.CONFIGS[cfg]
        for seed in (0, 1, 2):
            tag = f"final_{cfg}_seed{seed}"
            st = np.load(FINAL / f"{tag}_stats.npz")
            model = UNetSlim(n_classes=2, n_channels=len(sel), base=16).to(U.DEVICE)
            model.load_state_dict(torch.load(FINAL / f"{tag}.pt", map_location=U.DEVICE))
            S, YV = U.score_scene(model, (st["mean"], st["std"]), test, sel)
            m = U.metrics(S, YV)
            rows.append({"config": cfg, "seed": seed, **{k: m[k] for k in KEYS}})
            print(rows[-1], flush=True)
            del model, S, YV
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    g = df.groupby("config")[["ap", "lift", "r_fpr_0125", "r_fpr_1", "patch_ap"]].agg(["mean", "std"])
    print(g.round(3).to_string())
    (FINAL / ("env_" + name.replace(".csv", ".json"))).write_text(json.dumps(
        {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
         "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))


if __name__ == "__main__":
    main()