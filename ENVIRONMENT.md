# Environment

Two machines were used. Results are tagged by machine in `NOTES.md`; timings are not comparable across them.

## Current machine (final models, scene-4 evaluation, benchmarks from 2026-12-05, width sweep from 2026-12-15)

| Item | Value |
|---|---|
| OS | Windows 11 (10.0.26300) |
| CPU | AMD Ryzen 7 260 w/ Radeon 780M Graphics |
| RAM | 15 GB reported (16 GB nominal) |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB, compute capability 12.0 |
| GPU driver | 621.47 |
| Python | 3.12.10 |
| PyTorch | 2.14.1+cu130 (CUDA 13.0, cuDNN 9.24) |

- `requirements.txt` pins only the direct dependencies: numpy 2.5.4, matplotlib 3.11.2, pandas 3.1.0, scikit-learn 1.9.1, ipykernel 7.4.0. PyTorch (CUDA 13.0 build) and CatBoost are installed separately and are not listed there.
- Full package list of this machine, saved 2026-12-05: `results/final/requirements_new_laptop.txt`. It was saved after the 2026-12-01 scene-4 run, so it describes the current environment, not a snapshot taken at run time.
- Environment recorded by the scene-4 run itself: `results/final/env_scene4_unet_results.json` (torch 2.14.1+cu130, RTX 5060 Laptop GPU).
- Final models (`train_final.py`) took about 2-3 min each on this GPU.
- Width sweep (base 8 and 32, c1, seed 0, folds 1-3) ran on this machine. The base-16 reference runs came from the older machine, so the width comparison mixes machines, GPU/torch builds and non-deterministic cuDNN. Treat small AP differences as descriptive.

## Older machine (scenes 1-3 development runs, LOSO, seed sweeps)

| Item | Value |
|---|---|
| CPU | Intel Core i5-8250U |
| GPU | NVIDIA GeForce 940MX, driver 556.12 |
| Python | 3.12.10 |
| PyTorch | 2.14.1+cu126 (cu128 builds dropped Maxwell GPUs) |

- Full package list: `requirements_old_laptop.txt` (includes CatBoost 1.2.10, scipy 1.18.1, torch 2.14.1+cu126).
- A LOSO run took about 27 min per model on this machine.
- CPU benchmark results from this machine: `results/precision_bench_oldlaptop.csv`.

## Reproducibility notes

- cuDNN determinism is not enabled, so the same seed can give slightly different results on the GPU.
- The seeds control crop-bank sampling, normalisation statistics, initialisation and batch selection. Evaluation has no randomness.
- The scene-3 fold results (seed 0) were produced on the older machine. The scene-4 results were produced on the current machine, with new GPU and torch builds that may change numbers slightly.