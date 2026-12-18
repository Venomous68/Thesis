# Sen2Fire active-fire thesis

Machine learning for active-fire detection on Sen2Fire (Sentinel-2 + aerosol). Working notes with all results, caveats and canonical numbers are in `NOTES.md`.

## Setup

- Python 3.12.10, PyTorch 2.14.1, Windows 11 / PowerShell. `python -m venv .venv`, activate, then `pip install -r requirements.txt`.
- Scenes 1-3 development runs were made on an older laptop (`requirements_old_laptop.txt`, torch 2.14.1+cu126). Final models and scene-4 evaluation used an RTX 5060 Laptop GPU (torch 2.14.1+cu130, see `results/final/env_scene4_unet_results.json`).
- Data: Zenodo record 10881058 (`Sen2Fire.zip`), extracted under `data/` (not tracked).

## Protocol

Tune on scenes 1-2, validate on scene 3, leave-one-scene-out (LOSO) over scenes 1-3 for development. Scene 4 is the final test scene and was evaluated once (2026-12-01, commit 1552f29). Do not re-run the `--final` commands to tune anything.

## Development results (scenes 1-3)

Notebooks: `01_data_inspection`, `02_baseline_threshold` (frozen rule, `results/frozen_rule_v1.json`), `03_random_forest`, `04_tabular_models` (tabular LOSO table, `results/loso_scenes123_tabular_v2.csv`), `05_unet`.

U-Net LOSO, configs c1 (13 channels) and c4 (4 channels), base 16, 3000 steps:

    python unet_loso.py --folds 1 2 3 --config c1 c4 --seed 0
    .\run_seeds.ps1
    python aggregate_seeds.py

`run_seeds.ps1` runs seeds 1-2 for c1 and c4 over folds 1-3. `aggregate_seeds.py` writes `results/seed_runs_long.csv`.

Ablations (seed 0 unless noted):

    python unet_loso.py --folds 1 2 3 --config c1 --base 8
    python unet_loso.py --folds 1 2 3 --config c1 --base 32
    python unet_loso.py --folds 1 2 3 --config c1 --kernel 1 --seed 0
    python unet_loso.py --folds 1 2 3 --config c2 --seed 0
    python threshold_loso.py --config c1 --seeds 0 1 2 --folds 1 2 3
    python pixel_index_baseline.py
    python count_macs.py

## Final models and scene 4

    python train_final.py
    python eval_final.py --scene 4 --final
    python eval_baselines.py --scene 4 --final

`train_final.py` trains c1 and c4 with seeds 0-2 on scenes 1-3 only. Outputs are in `results/final/`.

## Figures and benchmarks

    python error_maps.py
    python error_panels.py
    python viz_scene4.py
    python bench_precision.py
    python bench_precision_gpu.py
    python bench_int8_cpu.py

Other plotting and diagnostic scripts: `viz_scene3_confusion.py`, `viz_scene3_panels.py`, `viz_scene3_c2.py`, `fp_inspect.py`, `check_b12_candidates.py`, `label_tolerance.py`, `label_tolerance_wide.py`.

## Notes

- Checkpoints (`*.pt`) from the seed and width sweeps are not tracked.
- Name the model and config next to every number; see "CANONICAL NUMBERS" in `NOTES.md`.