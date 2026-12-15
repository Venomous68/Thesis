# Sen2Fire thesis - working notes



## 1. Project layout

- 01_data_inspection.ipynb - zip, extraction, keys/shapes, label scan, visual checks, splits check, ratio exploration
- 02_baseline_threshold.ipynb - histogram cache, threshold tuning, frozen rule, validation, size analysis
- 03_random_forest.ipynb - pixel sampling, Random Forest, feature-set comparison
- data/ - raw zip, extracted patches, reference code, caches (baseline_hist.npz, rf_samples.npz). Not for git.
- results/ - frozen_rule_v1.json, baseline_threshold_results.csv, rf_pixel_results.csv, rf_pixel_results_scene_tuned.csv
- requirements.txt - pinned direct dependencies

## 2. Dataset facts (verified)

- Source: Zenodo record 10881058, Sen2Fire.zip, MD5 matches the published value.
- 2,466 .npz patches: scene1 864, scene2 594, scene3 504, scene4 504.
- Keys per file: image (12, 512, 512) int16; aerosol (512, 512) float32; label (512, 512) uint8 with values {0, 1}.
- Image / 10,000 = reflectance. Channel 3 = red, 7 = NIR, 10 = SWIR (B11-like), 11 = SWIR (B12-like). RGB = channels 3, 2, 1.
- Aerosol is a separate key; it is the 13th channel only in the authors' "aerosol" modes. Values were negative in the sample patch; units unknown.
- Fire patches: 349 of 2,466 (14.2%). Scene 1: 115, scene 2: 38, scene 3: 94, scene 4: 102.
- Fire pixels: scene 1 7,779,854 (3.43%); scene 2 1,784,143 (1.15%); scene 3 4,694,012 (3.55%); scene 4 7,632,679 (5.78%).
- Splits follow the authors' lists: train = scenes 1-2 (1,458 patches), val = scene 3 (504), test = scene 4 (504). No overlaps, no missing files.

## 3. Label characteristics

- Labels are blocky, often rectangles (about 45% of 60 sampled fire patches have bounding-box fill >= 0.99; median fill 0.948).
- Labels cover the fire plus much surrounding area; hot pixels are a small fraction of label pixels (<= ~7% in the sampled patches).
- Some labelled patches show no visible fire (2 of 6 inspected). One strip label (scene3 patch 3_24) shows no spectral contrast against the pixels below it.
- About 1/3 of hot pixels fall outside labels in the sample (e.g. scene 3 patches 10_2, 10_34); cause unknown.

## 4. Evaluation protocol

- Tune only on the training scenes. Validation (scene 3) is looked at once per frozen method. The test scene (scene 4) is untouched until the final evaluation.
- Pixel level: precision, recall, F1, IoU of the fire class. Reference: "flag everything" F1 = 2p/(1+p) (train 0.049, val 0.069).
- Patch level: patch is fire if it has any fire label pixel; prediction needs >= k hot pixels.
- Average precision (AP) is the main metric for comparing feature sets; F1 depends on the chosen cutoff and on scene fire rate.

## 5. Baseline: spectral threshold rule (frozen, results/frozen_rule_v1.json)

- B12/B11 > 1 separates flaming pixels from bright bare ground (ground median ratio about 0.6-0.7).
- Pixel level (B12 >= 0.10, ratio >= 1.15), validation: precision 0.508, recall 0.035, F1 0.066, IoU 0.034. Flag-all F1 0.069. Precision is about 14x the base rate, but hot pixels cover only about 3.5% of label area.
- Patch level, tuned on train only: fire if >= 200 pixels have B12 >= 0.24 and B12/B11 >= 1.45. Train F1 0.603; validation precision 0.757, recall 0.596, F1 0.667 (flag-all F1 0.314; TP 56, FP 18, FN 38, TN 392).
- F1 optimum at k = 200 is interior (k = 300 ... 5000 decrease monotonically); F1 is flat across B12 / ratio settings.
- Recall by label size on train fire patches: < 5,000 px 0/20 detected (median hot px 0); 5,000-20,000 px 12/33 (0.36, median 6 hot px); > 20,000 px 58/100 (0.58, median 596).
- Train false alarms: 9 of 1,305 non-fire patches (0.7%), median 320 hot px (possibly unlabelled fire; unchecked).

## 6. Random Forest (per pixel)

- Setup: 100 trees, max_depth 20, min_samples_leaf 10, max_samples 0.3. Train sample: up to 1,000 fire + 1,000 non-fire pixels per patch. Validation: 2,000 uniformly random pixels per patch (unbiased at natural fire rate).
- Features: 12 bands, B12/B11 ratio, aerosol. Threshold chosen with natural-prevalence weights on held-out data.
- Random 20% patch holdout, validation: 12 bands F1 0.132 / AP 0.073; + ratio F1 0.142 / AP 0.092; + ratio + aerosol F1 0.099 / AP 0.072.
- Scene-tuned protocol (train scene 1, tune on scene 2): AP_val 0.074 / 0.088 / 0.074 and AP_scene2 0.020 / 0.031 / 0.036 for the same three feature sets; F1 0.122 / 0.109 / 0.110.
- The ratio improves AP in both scenes (+0.014 val, +0.011 scene 2): keep it.
- Aerosol has the highest RF importance (0.34) but its effect on AP is scene-dependent: no reliable benefit.
- The F1-optimal cutoff varies from 0.37 to 0.58 across runs; use AP to compare feature sets.
- RF flags about 5x as many pixels as are fire (recall / precision), i.e. diffuse areas around the labels.
- Single seed and single validation scene: differences of about 0.01 are suggestive only.
- RF example maps (12 bands + ratio, thr 0.37, val scene 3; results/rf_examples_val.png):
  patch 2_24: P 0.89 R 0.34 (label covers unburnt forest; FN on left half)
  patch 7_21: P 0.52 R 0.40 (fire spot found; possible label omission at a label notch)
  patch 14_26: P 0.15 R 0.48 (large FP over hillsides)
  patch 6_22: P 0.23 R 0.77, threshold rule finds no hot pixels here
  patch 4_29 (no fire): large smooth FP region; patch 8_27 (no fire): nearly clean
- Failure mode: broad, smooth false alarms (not fire fronts). Hypothesis: confusion with some land-cover/terrain type. Untested.
- Pixel diagnostics (val, RF 12 bands + ratio, thr 0.37; medians; 6 hand-picked patches):
  TP: SWIR2 0.085, B12/B11 0.665, NBR 0.374, aerosol 2.91 (not flame-like; ratio < 1)
  FP patch 4_29: SWIR2 0.086, ratio 0.672, NBR 0.366, aerosol 1.40 (spectrally same as TP)
  FP patch 14_26: SWIR2 0.106, ratio 0.569, NBR 0.316, aerosol 1.30 (between TN and TP)
  FN inside labels: NDVI 0.397, NBR 0.464 (healthy vegetation in label blocks)
  TN: SWIR2 0.114, ratio 0.623, NBR 0.248, aerosol 1.40
- Per-pixel spectra cannot separate the 4_29 false alarms from detected fire -> spatial context needed.
- Aerosol in val: ~2.8-2.9 in fire patches vs ~1.4 elsewhere (smoke-like), but scene-1 non-fire patch had mean -1.08:
  hypothesis = scene-dependent baseline explains aerosol failing to transfer. TO CHECK (per-scene aerosol medians).
  If confirmed: test aerosol minus scene median as a feature.
  - Aerosol per-patch medians (train + val only; test not used):
  scene1: non-fire -0.77 (n=749), fire 1.14 (n=115)
  scene2: non-fire -0.33 (n=556), fire -0.18 (n=38)  -> almost no separation
  scene3: non-fire  0.67 (n=410), fire 2.33 (n=94)
- Non-fire baseline shifts by scene (-0.77, -0.33, +0.67): absolute aerosol thresholds do not transfer across scenes. Likely explanation for aerosol failing in RF.
- Many non-fire patches have high aerosol (p90 3.6 in scene 1, 3.1 in scene 3): regional smoke, not a per-patch fire indicator.
- TODO next session: RF with aerosol minus scene median (label-free statistic); check that this is allowed at test time (needs whole test scene's aerosol).

## 7. Open questions / TODO

- Patch-level bootstrap over validation patches for the ratio gain and the aerosol effect.
- Patch-level evaluation of the Random Forest (aggregate pixel predictions) to compare with the threshold rule (patch F1 0.667).
- Meaning and units of the aerosol channel; check authors' mode definitions.
- Inspect the 9 train false-alarm patches and the missed fire patches (possible label problems).
- U-Net with the authors' normalisation (Max_values) and the same train/val/test protocol.
- Final one-time evaluation on the test scene (scene 4) for: threshold rule, Random Forest, U-Net.








- Tabular models, val scene 3 (authors' split; 12 bands + ratio; results/tabular_models_val.csv):
  RF: AP 0.092, recall@FPR0.125% 0.018, @1% 0.053, F1 0.142
  CatBoost: AP 0.103, 0.018, 0.072, F1 0.151
  Logistic regression: AP 0.125, 0.040, 0.093, F1 0.153
  Threshold rule at its own FPR (0.125%): recall 0.035.
- At equal false-alarm rate, ML models do not clearly beat the threshold rule at pixel level; they gain F1 by accepting ~100x more false alarms.
- Hypothesis: flexible models overfit scene-specific patterns. TO TEST: leave-one-scene-out over scenes 1-3 (scene 4 stays locked).


- LOSO over scenes 1-3, 12 bands + ratio (scene 4 locked; results/loso_scenes123_tabular.csv), mean AP / lift:
  Logistic regression 0.114 / 4.13; Random Forest 0.078 / 2.70; CatBoost 0.075 / 2.52
  Logistic regression best in every fold (AP gap vs RF: +0.047, +0.020, +0.039).
- Recall at 0.125% FPR: LR 0.032+-0.006 ~ threshold rule (0.035) -> LR ~ rediscovers the SWIR ratio rule.
- Scene 2 is hardest (AP 0.019-0.043, lift 1.6-3.8); scene 1 easiest.
- F1 is unstable across folds (LR 0.256 / 0.049 / 0.161): use AP, lift and recall at fixed FPR as main metrics.
- Caveat: RF (depth 20) and CatBoost (depth 6) not tuned; testing shallow versions.



- Scene aerosol medians (patch-median of medians): scene1 -0.68, scene2 -0.32, scene3 +0.92.
- LOSO (scenes 1-3), mean AP / lift / recall@FPR0.125% / recall@FPR1%:
  LR + aerosol (scene-norm): 0.141 / 5.05 / 0.046 / 0.134  (gain over LR in all folds: +0.054, +0.008, +0.020)
  LR: 0.114 / 4.13 / 0.032 / 0.100
  RF shallow (depth 8, leaf 200): 0.094 / 3.62 / 0.021 / 0.075   (RF deep 0.078)
  CatBoost shallow (depth 3, l2 10): 0.092 / 3.07 / 0.016 / 0.073 (CatBoost deep 0.075)
- Regularising trees helps (+0.016) but LR still leads on average. Scene-normalised aerosol needs the whole scene -> not available onboard; flag in deployment discussion. Check dataset paper for aerosol source.
- Frozen for final test (scene 4, once): threshold rule, LR (13 feats), LR + scene-norm aerosol, RF shallow, CatBoost shallow.



U-Net run 1 (05_unet.ipynb, unet_slim.py)
- Model: authors' U-Net (Networks.py structure, bilinear upsampling), width parameter base=16 -> 1.08 M parameters (authors' base=64: 17.3 M).
- Input: 13 channels (12 bands / 10000 + aerosol), z-scored with statistics from the training crop bank only (results/unet_norm_stats.npz).
- Training data: scenes 1+2, crop bank of 2,805 crops of 128x128 (1,500 around fire pixels, 1,305 background, one per non-fire patch). Fire share 31.3% vs 2.5% real.
- Training: batches of 4 fire + 4 background crops, random flips/rot90, Adam, lr 1e-3 cosine to 1e-5, 3,000 steps, plain cross-entropy, seed 0. 22.6 min on GeForce 940MX. PyTorch 2.14.1+cu126 (cu128 builds dropped Maxwell GPUs).
- Evaluation: scene 3 (504 full patches), scores binned (4,000 bins), scored with evalkit. AP 0.311 (lift 8.75), recall 0.065 at FPR 0.125%, 0.273 at FPR 1%.
- Best-F1 threshold chosen on val (optimistic): precision 0.428, recall 0.381, F1 0.403, IoU 0.252.
- Table: results/tabular_models_val_with_unet.csv. Figure: results/unet_examples_val.png. Scene 4 untouched. Single seed, no tuning.
- Observations: scene3 patch 1_12 has no label but shows fire fronts (U-Net max prob 0.99); misses where labels have no visible fire front (patches 6_22, 3_11). Pixel metrics mix model and label quality.

U-Net patch-level check (scene 3, patch score = mean of top 200 pixel scores, k from the frozen rule):
- Fire patches 94, non-fire 410. Patch AP 0.723 (no-skill 0.187).
- At the rule's false-alarm count (18/410): U-Net recall 0.617 vs rule 0.596 (58 vs 56 of 94 patches).
- Precision at recall 0.596: 0.784 vs 0.757. Best F1 0.690 (threshold chosen on val, optimistic) vs rule 0.667.
- Differences of ~2 patches are within noise (SE of recall ~0.05). Conclusion: at patch level the U-Net is on par with the spectral rule; its advantage is pixel-level localisation.

U-Net patch recall by label size (scene 3, best-F1 patch threshold, diagnostic only):
- 100-1000 px: 2/4; 1000-5000: 2/8; 5000-20000: 7/23 (0.30); >=20000: 47/59 (0.80). Total 58/94.
- 36 misses: 24 have labels < 20,000 px (<8% of a patch), 12 have larger labels.
- Frozen rule on train scenes for reference: 0/19 at 1000-5000, 12/33 at 5000-20000, 58/100 at >=20000 (different scenes, only indicative).
- Patch score = mean of top-200 pixel scores (k inherited from the rule); small fires may be diluted by it.


Rule vs U-Net on scene 3 by label size (patches detected): 100-1000: 2 vs 2 (of 4); 1000-5000: 2 vs 2 (of 8); 5000-20000: 6 vs 7 (of 23); >=20000: 46 vs 47 (of 59). Total 56 vs 58 of 94.
Patch score k sensitivity (k = 20, 50, 200, 1000, all reported, none selected): patch AP 0.713 / 0.720 / 0.723 / 0.735; recall at 18/410 false alarms 0.628 / 0.628 / 0.617 / 0.617.
Conclusion: patch-level detection is on par with the spectral rule; the U-Net's gain is pixel-level localisation.


U-Net leave-one-scene-out (base 16, 3000 steps, seed 0, unet_loso.py; scene 4 untouched):
- Held-out scene 1: AP 0.382, lift 11.1, recall 0.105 at FPR 0.125%, 0.259 at 1%.
- Held-out scene 2: AP 0.354, lift 30.9, recall 0.245 at 0.125%, 0.461 at 1% (only 38 fire patches).
- Held-out scene 3: AP 0.274, lift 7.7, recall 0.054 at 0.125%, 0.243 at 1%. Notebook run of the same recipe gave AP 0.311 / 0.273 at 1% -> run-to-run spread ~0.04 AP.
- Logistic regression (best tabular): AP 0.179 / 0.043 / 0.120 on scenes 1 / 2 / 3.
- Patch-level AP (top-200 mean score): 0.697 / 0.595 / 0.715.
- Precision/recall/F1 use best-F1 threshold chosen on the held-out scene (optimistic). Table: results/loso_all_models_with_unet.csv.


## U-Net error analysis, scene 3 (qualitative, 5 patches)

Figure: results/unet_misses_fp_with_imagery_scene3.png
Patches: 254, 58, 356 (misses), 97, 11 (false alarms). Row index follows val.txt
order, checked against the labels. Detections use the score threshold at 1% FPR
on scene 3 pixels. Patches were chosen as the largest misses and the
highest-scoring false alarms, NOT at random, so this is not a measured share
of errors. Scene 3 is a held-out scene: do not tune the model on these patches.

Observed error types:
1. Labels covering unburnt land. Patch 254: the fire front and smoke plume are
   in one corner, and the U-Net finds exactly that area; the rest of the label
   (about 147k px) covers vegetation with no visible fire signal. Patch 58: the
   label sits over dense forest with no visible fire front or burn scar.
2. Possibly unlabelled fires. Patches 97 and 11 have no fire label, but the
   SWIR composite shows orange-red hot spots and dark burn scar under the
   U-Net detection. Pixel false alarms are therefore partly real fire.
3. Smoke / cloud confusion. Patch 356: thick smoke or cloud dominates; the high
   scores follow smoke edges, and the labelled band shows no visible flame front.

Consequences:
- Pixel AP and recall at fixed FPR probably understate the model, because the
  labels are coarse and incomplete.
- Causes are read off one composite per patch, not confirmed independently.
- Hot spots in the false alarms could be checked against B11/B12 values.

TODO: repeat on a random sample (about 20 misses, 20 false alarms) to estimate
how common each type is.
![alt text](image.png)


## Error analysis, scene 3 (U-Net base 16, seed 0, threshold at 1% FPR)

Sample (seed 123): 20 of 43 "miss" patches (label >= 1000 px, < 5% of label detected)
and all 16 "false alarm" patches (no label, >= 500 detected px). Tags assigned by
visual reading of RGB, SWIR (11,7,3) and the score map. File: results/error_sample_scene3.csv.

Result:
- Misses (20): 16 label covers land with no visible fire (L), 3 not verifiable under
  cloud/smoke (?), 1 smoke confusion (S). 0 clear model misses (M).
- False alarms (16): 16 look like real, unlabelled fires (U), with a compact SWIR hot spot.
- Many miss labels are small boxes at the patch border (hypothesis: clipped labels of
  fires that continue in a neighbouring patch; not yet measured).

Caveats:
- Tags are one rater's judgement (partly discussed with the AI assistant); not independent.
  TODO: blind re-tag of ~10 patches by the supervisor, report agreement.
- Sample is not uniform (23 of 43 misses and tiny-label misses not examined).
- One scene, one seed. Orange in SWIR can also be bare ground; B11/B12 values not checked.
- Consequence: pixel AP and recall at fixed FPR probably understate the model here,
  because many "false positives" look like real fires.




  # 30/11/2026
  ## Extra seeds for the U-Net ablation (c1 vs c4), LOSO folds 1-3

Date: 2026-11-23/24 (runs), 2026-11-30 (aggregation). Scene 4 not touched.


### Why
Earlier results used one seed per fold, so run-to-run variation was unknown. Two scene-3 numbers
(AP 0.311 and 0.274) were later traced to different setups (original notebook model vs LOSO fold 3),
not to seed noise (see Task 3). With seeds 0-2, the per-fold sample SD of pixel AP is 0.007-0.013
for both c1 and c4.

### What was changed
- `unet_loso.py`: added `--seed` (default 0). Seed 0 filenames are unchanged. Seeds 1 and 2 add
  `_seed1` / `_seed2` to the file tag, so nothing is overwritten. Commit: <hash of --seed patch>.
- `run_seeds.ps1`: loops over seeds 1, 2 x configs c1, c4 x folds 1-3 (12 runs). It skips a run if its
  `_results.csv` exists and stops on the first failure (commit 5a31df1).
- `aggregate_seeds.py`: mean and sd per fold and overall, plus paired c4 - c1 differences
  (commit dc81e55). Output: `results/seed_runs_long.csv`.

### What the seed controls
Crop bank (fire crop offsets and the background crop position), normalisation statistics (computed
from the bank), network initialisation (`torch.manual_seed`), batch selection, rotations and flips.
The test set has no randomness. cudnn determinism is not enabled, so the same seed can still give
slightly different results on the GPU.

### Setup
U-Net base 16, 3000 steps, seeds 0/1/2, held-out scenes 1/2/3. c1 = 13 ch (12 bands + aerosol),
c4 = channels 3, 7, 10, 11. About 27 min per run on the i5-8250U / GeForce 940MX laptop.

### Results (pixel AP, mean +- sample sd over 3 seeds, ddof = 1)
| Config | Fold 1 | Fold 2 | Fold 3 | Overall |
|---|---|---|---|---|
| c1 | 0.379 +- 0.011 | 0.355 +- 0.007 | 0.287 +- 0.012 | 0.340 +- 0.008 |
| c4 | 0.325 +- 0.013 | 0.353 +- 0.007 | 0.305 +- 0.010 | 0.328 +- 0.009 |

Overall = mean over folds for each seed, then mean and sd over the 3 seeds.

Paired c4 - c1 (seeds 0/1/2):
- Fold 1: -0.042 / -0.071 / -0.049, mean -0.054, sd 0.015. Outside seed noise (c1 better).
- Fold 2: +0.005 / -0.007 / -0.002, mean -0.001. Within seed noise.
- Fold 3: +0.036 / +0.013 / +0.002, mean +0.017, sd 0.017. Within seed noise (borderline).
- Overall: 0.000 / -0.021 / -0.016, mean -0.012, sd 0.011. Within seed noise.

Rule (fixed before looking at the data): "outside seed noise" = same sign in all 3 seeds AND
|mean difference| > sd of the differences.

Patch AP (top-200 pixel mean per patch): c1 0.681 +- 0.013, c4 0.653 +- 0.013. Only fold 1 is outside
seed noise (-0.042, sd 0.009). Fold 2 is very noisy (sd 0.051).

### Caveats (state these in the thesis)
- Three seeds is a small sample, so the sd itself is uncertain. The result is descriptive, not a
  significance test. Folds are not independent.
- - The scene-3 pair 0.311 vs 0.274 is explained: 0.311 is the original notebook model, 0.274 is LOSO
  fold 3, seed 0, c1 (see Task 3). It is not evidence of seed noise.
- Run `heldout2_c4_seed1` was suspended by laptop sleep for about 5 h. Its logged wall-clock times are
  invalid; its AP (0.355) is in line with the other c4 fold-2 runs. Do not use any timings from that log.
- Conclusion supported: c1 and c4 are indistinguishable overall; c1 is better on fold 1 only.
  Do not claim c1 > c4 in general.

### Still open
- Task 2: tabular model table (AP, lift, recall at 0.125% / 1% FPR, scenes 1-3).
- Task 3: patch AP scene 3, 0.723 (text) vs 0.715 (table). The 3-seed mean for c1 fold 3 suggests
  seed 0 is about 0.715; verify against the CSV.
- Update Sections 4.6 and 5.3 with the table above.


## Task 2: tabular models, per-fold LOSO results (scenes 1-3)

Date: 2026-11-30. No rerun was needed. Scene 4 not touched.

### Source
- `results/loso_scenes123_tabular_v2.csv` (written by `04_tabular_models.ipynb`): 6 models x 3 held-out
  scenes, with AP, lift, recall at 0.125% FPR, recall at 1% FPR, precision, recall, F1.
- `results/loso_scenes123_tabular.csv` is an older subset (LR, RF, CatBoost). Its rows are identical to v2.
- `results/loso_all_models_with_unet.csv` combines v2 with the seed-0 U-Net (c1), rounded to 3 decimals.
- `results/tabular_models_val*.csv` is a validation split, not LOSO, and is not used here.

### Table (one fit per fold; recall values are fractions)
| Scene | Model | AP | Lift | R@0.125% FPR | R@1% FPR |
|---|---|---|---|---|---|
| 1 | Logistic regression | 0.179 | 5.2 | 0.027 | 0.149 |
| 1 | Random forest | 0.132 | 3.9 | 0.026 | 0.109 |
| 1 | CatBoost | 0.119 | 3.5 | 0.030 | 0.102 |
| 1 | RF shallow | 0.158 | 4.6 | 0.019 | 0.123 |
| 1 | CatBoost shallow | 0.150 | 4.4 | 0.027 | 0.113 |
| 1 | LR + aerosol (scene-norm) | 0.233 | 6.8 | 0.066 | 0.220 |
| 2 | Logistic regression | 0.043 | 3.8 | 0.032 | 0.064 |
| 2 | Random forest | 0.023 | 2.0 | 0.008 | 0.054 |
| 2 | CatBoost | 0.019 | 1.6 | 0.001 | 0.017 |
| 2 | RF shallow | 0.046 | 4.1 | 0.034 | 0.066 |
| 2 | CatBoost shallow | 0.021 | 1.9 | 0.0001 | 0.029 |
| 2 | LR + aerosol (scene-norm) | 0.051 | 4.4 | 0.030 | 0.083 |
| 3 | Logistic regression | 0.120 | 3.4 | 0.038 | 0.087 |
| 3 | Random forest | 0.081 | 2.3 | 0.012 | 0.038 |
| 3 | CatBoost | 0.088 | 2.5 | 0.014 | 0.054 |
| 3 | RF shallow | 0.078 | 2.2 | 0.010 | 0.037 |
| 3 | CatBoost shallow | 0.107 | 3.0 | 0.020 | 0.076 |
| 3 | LR + aerosol (scene-norm) | 0.140 | 3.9 | 0.042 | 0.101 |

Reference, seed-0 U-Net c1 (scenes 1/2/3): AP 0.382/0.354/0.274, lift 11.1/30.9/7.7,
R@0.125% FPR 0.105/0.245/0.054, R@1% FPR 0.259/0.461/0.243.

### Definitions
- AP: pixel-level average precision on the held-out scene.
- Lift: AP / prevalence of fire pixels in the scene (as in the U-Net code; assumed identical for the
  tabular code, not yet verified).
- R@x% FPR: recall at the score threshold that gives a pixel false-positive rate of x%.

### Caveats (state in the thesis)
- Single fit per fold, no repeats. RF and CatBoost use randomness, so small differences between them
  are not meaningful.
- Precision, recall and F1 in the CSVs probably use a best-F1 threshold chosen on the held-out scene
  itself (that is what the U-Net code does). If so, they are optimistic and should not be reported as
  deployable performance. To be confirmed in `04_tabular_models.ipynb`.
- To check whether the "scene-norm" aerosol uses statistics from the test scene itself (transductive).
  If it does, describe it that way. It is the best tabular model.
- Scene 2 has few fire pixels, so AP is very low for all tabular models; lift is still above 1.

### Still open
- Verify the threshold choice and the scene-norm method in `04_tabular_models.ipynb`.
- Task 3 next (patch AP, scene 3: 0.723 vs 0.715).


## Task 3: scene-3 patch AP, 0.723 vs 0.715 (resolved)

- 0.723 (`05_unet.ipynb`, K=200, val = scene 3, 94 fire / 504 patches, no-skill 0.187): original notebook
  model `unet_b16_s3000` (val pixel AP 0.3114 in `results/unet_b16_s3000_results.csv`). Patch AP is not
  stored in any CSV, only printed in the notebook. Link to this model is inferred.
- 0.715 (`results/unet_b16_s3000_heldout3_results.csv`, patch_ap 0.71494): LOSO fold 3, seed 0, c1,
  pixel AP 0.2740. Same k=200 in `unet_loso.py` `metrics()`.
- k sweep in the notebook (reported, none selected): k=20 0.713, 50 0.720, 200 0.723, 1000 0.735.
- Fold 3 c1 patch AP over seeds 0-2: 0.710 (see seed_runs_long.csv).
- Notebook pixel AP 0.311 is above all LOSO c1 fold-3 seeds (mean 0.287, SD 0.012), so the difference is
  not just seed noise; setup differences not checked.
- Thesis: text comparing U-Net with the frozen rule (recall 0.617 vs 0.596, precision 0.784 vs 0.757)
  belongs to the notebook model -> 0.723; LOSO table -> 0.715 / 3-seed mean. Name the model next to each
  number. Best-F1 threshold in the notebook was chosen on val (optimistic); do not present as deployable.

  ## Task 4: FP16/INT8 on CPU (Section 3.6)

Setup (old laptop): i5-8250U, GeForce 940MX (driver 556.12), Python 3.12.10, torch 2.14.1+cu126,
4 CPU threads, one 512x512 patch at a time, forward pass only. Script: `bench_precision.py`.
Model: seed-0 fold-3 c1 checkpoint (`results/unet_b16_s3000_heldout3.pt`), scene 3 (504 patches).
- FP32: reproduces saved result exactly. Pixel AP 0.27400, lift 7.71, recall 0.054 @0.125% FPR,
  0.243 @1% FPR, patch AP 0.71494 (k=200). State dict 4.39 MB. Forward time median 345 ms
  (min 298, max 880). Result in `results/precision_bench.csv`.
- FP16: runs on CPU (output dtype float16) but one cold forward pass took 159.7 s (about 460x slower
  than FP32). Full scene-3 evaluation would take about 22 h, so it was not run. No AP change reported.
  Single cold call, no warm-up. State dict size about 2.2 MB (calculated, not measured).
- INT8: not attempted. Dynamic quantisation does not cover Conv2d; static quantisation needs calibration,
  and accuracy without VNNI is unknown.
- Thesis wording: FP16 supported but impractical on this CPU; INT8 not evaluated (future work).


  ## Task 5 frozen plan: scene-4 final evaluation (decided 2026-11-30, before touching scene 4)

- Machine: new laptop (RTX 5060, 16 GB RAM). Environment recorded there before the run.
  Scenes 1-3 results come from the old laptop (940MX, driver 556.12, Python 3.12.10, torch 2.14.1+cu126;
  `requirements_old_laptop.txt`).
- Sanity check on new laptop before the final run: evaluate the existing fold-3 seed-0 c1 checkpoint with
  `bench_precision.py fp32`; expect AP about 0.2740 / patch AP about 0.7149.
- Models: U-Net c1 (primary) and U-Net c4 (secondary), both fixed now, 3 seeds each (0, 1, 2),
  trained on scenes 1-3 together, 3000 steps. No selection after seeing scene 4.
- Baselines: frozen rule (`frozen_rule_v1.json`) and LR + aerosol (scene-norm), the latter transductive
  (uses scene-4 statistics).
- Metrics (ranking only, no tuned threshold): pixel AP, lift, recall at 0.125% and 1% FPR, patch AP (k=200).
  Report each seed, mean and sample SD (ddof=1). No precision/recall/F1 at a threshold tuned on scene 4.
- Run once, record results and environment in a file, commit. If it crashes before results, fix the bug
  without changing settings.
- Caveats: seed variation only (one data split); new GPU/torch version may change numbers slightly.






## 2026-12-01: final U-Net models and tabular LOSO table

### Final U-Net models (frozen before scene 4)
- Script: `train_final.py`. Trains c1 and c4 with seeds 0-2 (6 models) on scenes 1-3 together. `load_index()` asserts scenes are a subset of {1,2,3}, so scene 4 was not read.
- Settings are the same as in the LOSO runs: 3000 steps, 1500 fire crops, all background patches. The seed controls crop-bank sampling, initialisation and training RNG.
- Outputs are in `results/final/`: `final_{cfg}_seed{N}.pt`, `*_stats.npz` (normalisation), `env.json` and `train_times.csv`.
- Trained on an RTX 5060 Laptop GPU, torch 2.14.1+cu130 (about 2-3 min per model). These timings are not comparable with the earlier i5/940MX runs.
- Scene 4 stays untouched until the single final-evaluation script is run.

### Tabular LOSO table (scenes 1-3)
- Source: `results/loso_scenes123_tabular_v2.csv`, written by `04_tabular_models.ipynb`, cell 11. Cell 7 produces the LR, RF and CatBoost rows.
- Metrics: AP, lift (AP / prevalence), recall at 0.125% and 1% FPR. All are pixel-level and sample-weighted, on the held-out scene. Mean ± SD is over three folds, with a single seed per fold.
- Means (AP / lift / R@0.125% / R@1%):
  - LR + aerosol (scene-norm): 0.141 / 5.05 / 0.046 / 0.134
  - Logistic regression: 0.114 / 4.13 / 0.032 / 0.100
  - RF shallow: 0.094 / 3.62 / 0.021 / 0.075
  - CatBoost shallow: 0.092 / 3.07 / 0.016 / 0.073
  - Random Forest: 0.078 / 2.70 / 0.016 / 0.067
  - CatBoost: 0.075 / 2.52 / 0.015 / 0.058
- Caveat: the scene-norm aerosol median is computed from the held-out scene's own images (no labels).
- Caveat: with n=3 scenes the SDs are large, so the ordering is descriptive only.

### Frozen rule
- `results/frozen_rule_v1.json`: patch-level, k=200 pixels with B12 >= 0.24 and ratio >= 1.45. Tuned on train scenes only (F1 0.6034).

### Housekeeping
- The smoke files `unet_b16_s20_heldout3_smoke*` were deleted, not committed.
- `results/precision_bench.csv` now has a row from the new machine, so its rows are not comparable across machines.








## 2026-12-01: scene-4 final evaluation (run once, settings frozen beforehand)

- Commands: `python eval_final.py --scene 4 --final`, `python eval_baselines.py --scene 4 --final`. Models trained on scenes 1-3 (commit 079d60e). No settings changed after seeing scene 4.
- Outputs: `results/final/scene4_unet_results.csv`, `results/final/scene4_baselines.json`, plus env files.
- U-Net, 504 patches, 102 fire patches, mean ± sample SD over seeds 0-2 (AP / lift / R@0.125% / R@1% / patch AP k=200):
  - c1 (primary): 0.177±0.003 / 3.06±0.05 / 0.026 / 0.135 / 0.550±0.004
  - c4 (secondary): 0.199±0.005 / 3.44±0.09 / 0.030 / 0.145 / 0.561±0.004
- Frozen rule (patch, k=200, B12>=0.24, ratio>=1.45): TP 51, FP 22, FN 51, TN 380; precision 0.699, recall 0.500, F1 0.583 (flag-all F1 0.337).
- LR + aerosol (scene-norm), single balanced pixel sample, seed 0: AP 0.077, lift 1.33, R@0.125% 0.014, R@1% 0.035, prevalence 0.0578.
- Caveats: one scene, one data split; SD is training-seed variation only. Scene-4 aerosol median 1.205 lies outside the training range (-0.68 to 0.92), so the scene-norm LR extrapolates (hypothesis, untested). c4 > c1 here but c1 >= c4 in LOSO, so I make no claim that either is better overall. Thresholded metrics were not used for U-Net.





## Tabular LOSO metrics (scenes 1–3)

**Source:** `results/loso_scenes123_tabular_v2.csv` (18 rows: 6 models × 3 folds; commit `371b5f7`). It supersedes v1, which has only LR, RF and CatBoost.

**Protocol:** Each model is trained on two scenes and evaluated on the third (leave-one-scene-out). One seed per fold, so there is no variance estimate.

**Weighting:** The held-out scene's pixels are subsampled per patch. Each sampled pixel gets an inverse-sampling weight (`nat_w` in `eval_baselines.py`), so every patch counts as its full pixel population:
- Sampled fire pixel in patch g: weight = P_g / n_pos,g
- Sampled non-fire pixel in patch g: weight = (PATCH_PX − P_g) / n_neg,g

Here P_g is the patch's fire-pixel count, and n_pos,g and n_neg,g are the sampled fire and non-fire pixel counts. All metrics below are weighted, so they estimate full-scene performance.

**Metric definitions** (`evalkit.py`):
- **AP:** weighted `average_precision_score`.
- **Lift:** weighted AP ÷ weighted prevalence of the held-out scene.
- **Recall at 0.125% FPR** (`r_fpr_0125`): the maximum weighted ROC TPR among points with FPR ≤ 0.00125.
- **Recall at 1% FPR** (`r_fpr_1`): the same, with FPR ≤ 0.01. No interpolation.
- **Aggregation:** unweighted mean of the three folds.
- **Not reported:** the `precision` and `recall` columns. They use a fixed score ≥ 0.5 threshold and aren't comparable across models.

**Fold means:**

| Model | AP | Lift | Recall @0.125% FPR | Recall @1% FPR |
|---|---|---|---|---|
| LR | 0.114 | 4.13 | 0.032 | 0.100 |
| LR + aerosol (scene-norm) | 0.141 | 5.05 | 0.046 | 0.134 |
| RF | 0.078 | 2.70 | 0.016 | 0.067 |
| RF shallow | 0.094 | 3.62 | 0.021 | 0.075 |
| CatBoost | 0.075 | 2.52 | 0.015 | 0.058 |
| CatBoost shallow | 0.092 | 3.07 | 0.016 | 0.073 |

**Per-fold AP (folds 1 / 2 / 3):**
- LR: 0.179 / 0.043 / 0.120
- LR + aerosol: 0.233 / 0.051 / 0.140
- RF: 0.132 / 0.023 / 0.081
- RF shallow: 0.158 / 0.046 / 0.078
- CatBoost: 0.119 / 0.019 / 0.088
- CatBoost shallow: 0.150 / 0.021 / 0.107

**Observations (descriptive only):**
- LR + aerosol has the highest AP in all three folds. The fold-2 gap over LR is small (0.051 vs 0.043).
- Shallow tree variants have higher mean AP than the full versions. The cause was not tested.
- Fold 2 has low prevalence (about 1.15%), so its weighted metrics are noisy.
- Single seed per fold: no significance claims.

**TODO before merging with the U-Net table:**
- Confirm `unet_loso.py` builds `w_h` the same way (it uses the same `evalkit` functions).
- Confirm the value of `PATCH_PX`.

**Commit message:** `Freeze tabular LOSO table v2 (6 models, folds 1-3)`



### Task 3 resolution (scene-3 patch AP)
- Table value 0.715 = `results/unet_b16_s3000_heldout3_results.csv`, `patch_ap` 0.7149 (LOSO fold 3, c1, seed 0, top-200 mean patch score).
- Text value 0.723 = original `05_unet.ipynb` run (K=200); a different training run, not reproducible from the LOSO CSVs.
- Earlier scene-3 pixel-AP pair 0.311 vs 0.274 = c4 seed 0 (0.3104) vs c1 seed 0 (0.2740): different configs, not a seed discrepancy.
- c1 fold-3 patch AP across seeds 0/1/2: 0.715 / 0.694 / 0.721 (mean 0.710, SD 0.014). Use this in the thesis.
- Thesis action: replace 0.723 with the LOSO number (0.715 seed 0, or mean 0.710 ± 0.014), or name the notebook model next to 0.723.




### 2026-12-05: scene-4 qualitative figure (after final evaluation)
- Final quantitative scene-4 evaluation was run once on 2026-12-01 (commit `1552f29`): U-Net c1/c4 x seeds 0-2, frozen rule, LR + aerosol.
- `viz_scene4.py` was run afterwards (2026-12-05) with the frozen c1 seed-0 model to make the qualitative figure. It changed no model, setting or result. Patches shown: 3 highest-scoring fire, 3 lowest-scoring fire (misses), 3 highest-scoring non-fire (false alarms), 3 random fire patches (seed 0). Patch list: `results/final/scene4_qualitative_c1_seed0_patches.csv`.
- Extreme rows are chosen by score, so they illustrate behaviour and are not typical.




### Scene-4 final results (run once, 2026-12-01, commit 1552f29)
- Models trained on scenes 1-3, tested on scene 4: 504 patches, 102 fire patches, weighted pixel prevalence 0.0578 (pixel AP no-skill 0.058, patch AP no-skill 0.202).
- Env: torch 2.14.1+cu130, RTX 5060 Laptop GPU (`results/final/env_scene4_unet_results.json`).
- U-Net (mean ± SD, ddof=1, seeds 0-2): c1 AP 0.177±0.003, lift 3.06±0.05, R@0.125% 0.026±0.003, R@1% 0.135±0.007, patch AP 0.550±0.004. c4 AP 0.199±0.005, lift 3.44±0.09, R@0.125% 0.031±0.005, R@1% 0.145±0.003, patch AP 0.562±0.004.
- Paired c4-c1 (same seed): AP +0.022±0.007 (positive in all seeds), lift +0.38±0.11, patch AP +0.012±0.002; recall differences within seed spread.
- LR + aerosol (scene-norm, transductive, single fit): AP 0.077, lift 1.33, R@0.125% 0.014, R@1% 0.035.
- Frozen rule (patch level, k=200, B12>=0.24, ratio>=1.45): TP 51, FP 22, FN 51, TN 380; precision 0.699, recall 0.500, F1 0.583 (train 0.603; flag-all 0.337). Not comparable with pixel metrics.
- Caveats: one data split (SDs = seeds only); c1 remains primary as pre-registered even though c4 is higher on scene 4; scene 4 is much harder than LOSO folds (AP 0.18-0.20 vs 0.33-0.34), cause not investigated.
- Env note: commit af459bc (new-laptop package list) was saved on 2026-12-05, after the 2026-12-01 scene-4 run, despite its message. It records the current environment, not a snapshot taken at run time. The run's own environment is in results/final/env_scene4_unet_results.json (torch 2.14.1+cu130, RTX 5060 Laptop GPU).




### FP32 vs FP16 benchmark (new laptop, CPU, 4 threads, run 2026-12-05 to 12-07)
- Model: c1 seed 0 fold-3 checkpoint (`unet_b16_s3000_heldout3.pt`), scene 3, 504 patches. Scene 4 not used. torch 2.14.1+cu130. Old-laptop results: `results/precision_bench_oldlaptop.csv`; new-laptop: `results/precision_bench.csv`.
- FP32: AP 0.274002, lift 7.712, R@0.125% 0.0541, R@1% 0.2430, patch AP 0.7149, 4.39 MB, median 190 ms/patch.
- FP16: AP 0.274011, lift 7.712, R@0.125% 0.0541, R@1% 0.2434, patch AP 0.7149, 2.22 MB, median 233 s/patch (about 1,230x slower; no efficient FP16 CPU kernels). Max latency (25,360 s) is a stall or sleep artifact; do not quote.
- Conclusion: FP16 preserves accuracy and halves model size; CPU FP16 latency is not meaningful. INT8 not tested. GPU FP16 latency not measured.



### FP32 vs FP16 on GPU (RTX 5060 Laptop, batch 1, 2026-12-07)
- Script `bench_precision_gpu.py`, output `results/precision_bench_gpu.csv`. Same model, scene 3 (504 patches), stats and metrics as the CPU benchmark; scene 4 not used. 10-patch warm-up, `cuda.synchronize()` around the forward pass; timing excludes data loading.
- FP32: AP 0.273994, lift 7.712, R@0.125% 0.0541, R@1% 0.2427, patch AP 0.7149, median 7.30 ms/patch, peak 175 MB.
- FP16: AP 0.273980, lift 7.712, R@0.125% 0.0542, R@1% 0.2432, patch AP 0.7149, median 5.63 ms/patch, peak 87 MB.
- FP16 keeps accuracy (differences at 5th decimal), halves memory, ~1.3x faster at batch 1. Single timing run on a laptop GPU; speedup approximate. INT8 not tested.





## Kernel-size ablation (k=1 vs k=3), 2026-12-07
- U-Net c1, kernel 1x1 in all DoubleConv blocks (pooling/upsampling kept, so ~16 px receptive field, not zero context), LOSO folds 1-3, seeds 0-2. Scene 4 not used.
- Pixel AP: k=1 0.164 +/- 0.019 vs k=3 0.340 +/- 0.008; paired diff -0.176 +/- 0.016 (all 9 fold-seed pairs negative).
- Patch AP: k=1 0.677 +/- 0.031 vs 0.681 +/- 0.013; paired diff -0.004 +/- 0.045 (mixed signs, no clear effect).
- Interpretation: spatial context accounts for most of the pixel-level AP; patch-level detection does not clearly depend on it. 3 seeds x 3 scenes, descriptive only.
- Theoretical RF of the 3x3 U-Net is ~200 px (hand estimate), so a 5x5 kernel was not run.
- Code: unet_slim.py k parameter (default 3), unet_loso.py --kernel; aggregate_seeds.py adds c1_k1.







## Scene 4 final evaluation (run once, 2026-12-01; commit 1552f29)
- 504 patches, 102 with fire; pixel prevalence 0.0578. Environment: torch 2.14.1+cu130, RTX 5060 Laptop GPU (env_scene4_unet_results.json, 2026-12-01 18:20).
- U-Net c1 (seeds 0-2): AP 0.177 +/- 0.003, lift 3.06, R@0.125% 0.026, R@1% 0.135, patch AP 0.550 +/- 0.004.
- U-Net c4 (seeds 0-2): AP 0.199 +/- 0.005, lift 3.44, R@0.125% 0.030, R@1% 0.145, patch AP 0.561 +/- 0.004.
- Paired c4 - c1 AP: +0.022 +/- 0.006 (all 3 seeds positive: +0.020, +0.029, +0.017). In LOSO folds 1-3 the paired diff was -0.012 +/- 0.011, so no overall winner is claimed.
- LR+aerosol (scene-normalised): AP 0.077, lift 1.33, R@0.125% 0.014, R@1% 0.035.
- Frozen patch rule (B12 >= 0.24, ratio >= 1.45, k=200, tuned on train scenes only): TP 51 FP 22 FN 51 TN 380; precision 0.699, recall 0.500, F1 0.583; flag-all F1 0.337.
- Single evaluation of scene 4, one scene, 3 seeds: descriptive.
- Chronology: quantitative evaluation 2026-12-01 18:20-18:24; qualitative figure (c1 seed 0) 2026-12-05 09:56, after the evaluation, so no pre-final exposure of scene 4. Scene-3 dry run 2026-12-05 10:24. Nothing was rerun.




### Static INT8 on CPU (new laptop, 4 threads, run 2026-12-15)
- Script `bench_int8_cpu.py`, output `results/precision_bench_int8_cpu.csv`. FX graph-mode static PTQ, onednn backend, torch 2.14.1 (torch.ao.quantization is deprecated; warnings printed).
- Model: seed-0 fold-3 c1 checkpoint, scene 3 (504 patches). Calibration: 32 random patches from scenes 1-2 (seed 0); scene 3 and scene 4 not used for calibration. No tuning of calibration or observers.
- INT8: AP 0.1253, lift 3.53, R@0.125% 0.0289, R@1% 0.0685, patch AP 0.5530, state dict 1.14 MB (FP32 4.39 MB), median 78.7 ms/patch vs FP32 164.8 ms (first 20 patches, same machine).
- INT8 is not accuracy-preserving in this configuration (AP 0.274 -> 0.125); FP16 is. Single calibration draw, single checkpoint. Latency approximate.
- Thesis wording: naive static INT8 gave ~3.8x smaller model and ~2x faster CPU inference but large accuracy loss; better calibration not explored.




## 2026-12-15 - Train-fixed threshold metrics and scene-3 diagnostics (dev scenes 1-3 only; scene 4 not touched)

### Method
- `threshold_loso.py`: for each LOSO fold, rebuild the training bank (same seed) to recover normalisation stats, score the two training scenes with the saved checkpoint, pick the F1-best pixel threshold there (4000-bin histogram), then apply that fixed threshold to the held-out scene. Oracle F1 (threshold chosen on the held-out scene itself) is stored alongside as an upper bound. Output: `results/threshold_loso.csv`.
- Training scenes are in-sample for the model, so the training-chosen threshold can be miscalibrated for a new scene.
- The F1/precision/recall inside `unet_loso.py::metrics` use the oracle threshold; do not report them as deployable.

### Results (mean over folds 1-3; 3 seeds, scene 4 excluded)
- c1 (13 ch): F1 at train-fixed threshold 0.350 +/- 0.018; oracle F1 0.423 +/- 0.009; IoU 0.216 +/- 0.013.
- c4 (4 ch): F1 0.366 +/- 0.015; oracle F1 0.413 +/- 0.010; IoU 0.227 +/- 0.010.
- Paired c4 - c1 at fixed threshold: +0.015 +/- 0.026 (c4 higher in 5 of 9 seed x fold pairs). Oracle F1: -0.011 (c4 higher in 3 of 9). No clear difference.
- Seed 0 only (c2 has no other seeds): fixed-threshold F1 / oracle F1 = c1 0.336 / 0.416, c2 0.321 / 0.407, c4 0.381 / 0.423. The seed-0 c4 advantage did not persist over 3 seeds; do not quote it.
- Cost of fixing the threshold on training scenes: about 0.07 F1 (c1), 0.05 (c4) relative to the oracle, mostly from fold 3 (scene 3).
- The c4 "0.337" in Tables 3.2/4.3 is the seed-0 mean AP over folds 1-3 (0.3366). 3-seed AP: c1 0.340 +/- 0.008, c4 0.328 +/- 0.009, paired c4 - c1 -0.012 +/- 0.011.

### Scene 3 (c1, seed 0, threshold 0.475)
- Pixel confusion: TN 107,847,260; FP 19,579,304; FN 1,666,851; TP 3,027,161. Recall 0.645, precision 0.134, FPR 15.4%, F1 0.222, IoU 0.125. The model flags about 4.8x more fire pixels than are labelled (pixel prevalence 3.55%).
- The optimal threshold on scene 3 (1.06) is more than twice the training-chosen one. Transfer error goes both ways: fold 1 too conservative, fold 3 too permissive, fold 2 transfers well.
- FPs are widespread: 277 of 504 patches contain FPs; the top 10 patches hold 12% and the top 50 hold 49%.
- Mean aerosol channel: FP pixels 2.48, TP 2.62, TN 0.83. B12 and B11 means for FP pixels are not higher than for TN. This is co-occurrence with smoke, not evidence that the model uses aerosol.
- Label completeness check (`check_b12_candidates.py`, B12 >= 0.24 and B12/B11 >= 1.45; the B12/B11 ratio is my assumed definition of the frozen-rule ratio): 45 of 410 no-fire patches have >= 10 such pixels (25 have >= 100); 64 of 94 fire patches do. FPs in no-fire patches: 12.84M of 19.58M; FPs in no-fire patches with >= 10 candidate pixels: 5.60M (28.6% of all FPs, an upper bound for the unlabelled-fire explanation). In patch 9_36, 253,026 FP pixels vs 3,229 candidate pixels.
- Labels are coarse blocks; the model responds along thin fire fronts (e.g. patch 2_24), so pixel-level scores are harsh on this dataset. The score maps (sigmoid of logit difference) are not calibrated probabilities; the training bank is fire-enriched.

### Aerosol test (c2 = 12 spectral bands, no aerosol; seed 0, scene 3, train-fixed threshold 0.523)
- FP 23,887,764 (FPR 18.7%), recall 0.636, precision 0.111, F1 0.189. Not better than c1, so the hypothesis that c1 uses aerosol as a smoke cue is not supported.
- c1 fold-3 FPs by seed: 19.6M / 14.6M / 14.7M; c4: 6.1M / 7.7M / 13.4M. The c1 vs c2 gap (4.3M) is smaller than the seed spread of c1 (about 5M). c4 has fewer FPs in all 3 seeds, but the ranges overlap; treat as a tendency.
- Remaining candidate explanations (untested): fire-enriched training prior, scene-to-scene domain shift, label coarseness/incompleteness.

### Files
- `threshold_loso.py`, `viz_scene3_confusion.py`, `viz_scene3_panels.py`, `check_b12_candidates.py`, `viz_scene3_c2.py`
- `results/threshold_loso.csv`, `results/diagnostics/` (confusion matrices, panels, patch tables, B12 candidate CSV)
- Band order (12 bands, no B10): idx 0..11 = B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B11,B12; idx 12 = aerosol.





## 2026-12-15 - Scene 4 final results (single evaluation, run 2026-12-01; summary added 2026-12-15)

### Provenance
- Source files: `results/final/scene4_unet_results.csv` and `results/final/scene4_baselines.json` (both written 2026-12-01 ~18:20-18:25). Checkpoints: `results/final/final_{c1,c4}_seed{0,1,2}.pt`, trained on scenes 1-3 only.
- Scene 4 was evaluated once; `env_scene4_unet_results.json` records the environment. The qualitative figure (`scene4_qualitative_c1_seed0.png`, c1 seed 0) was made on 2026-12-05, after the evaluation. It was not used for any decision.
- 504 patches, 102 with fire (20.2%). Pixel prevalence 0.0578.

### U-Net results (mean +/- SD over 3 seeds)
| Metric | c1 (13 ch) | c4 (4 ch) | Paired c4 - c1 |
|---|---|---|---|
| Pixel AP | 0.177 +/- 0.003 | 0.199 +/- 0.005 | +0.022 +/- 0.006 (3/3 seeds) |
| Lift | 3.06 +/- 0.05 | 3.44 +/- 0.09 | +0.38 +/- 0.11 (3/3) |
| Recall at 0.125% FPR | 0.026 +/- 0.003 | 0.031 +/- 0.005 | +0.005 +/- 0.006 (2/3) |
| Recall at 1% FPR | 0.135 +/- 0.007 | 0.145 +/- 0.003 | +0.010 +/- 0.010 (2/3) |
| Patch AP | 0.550 +/- 0.004 | 0.562 +/- 0.004 | +0.012 +/- 0.002 (3/3) |

Per-seed pixel AP: c1 0.1797 / 0.1742 / 0.1757; c4 0.1992 / 0.2036 / 0.1928.

### Baselines (scene 4)
- Pixel-level logistic regression on aerosol, scene-normalised: AP 0.077, lift 1.33, recall at 0.125% FPR 0.014, recall at 1% FPR 0.035. U-Net AP is about 2.3x (c1) and 2.6x (c4) this baseline.
- Patch-level frozen rule (k = 200 pixels, B12 >= 0.24, ratio >= 1.45; tuned on training scenes only, train F1 0.603): TP 51, FP 22, FN 51, TN 380; precision 0.699, recall 0.500, F1 0.583. Flag-all patch F1 is 0.337.
- Not comparable: the rule's F1 is a single operating point; the U-Net has only patch AP so far. A U-Net patch F1 at a training-fixed threshold would be a second look at scene 4 and must be disclosed as post-hoc, and agreed with the supervisor first.

### Interpretation (descriptive)
- Scene 4 is harder than the LOSO scenes: pixel AP is 0.18-0.20 vs 0.33-0.34 in LOSO; patch AP is 0.55-0.56.
- c4 is ahead of c1 on pixel AP, lift and patch AP in all 3 seeds; the recall-at-FPR gaps are within noise. In LOSO, c1 was slightly ahead (AP 0.340 vs 0.328, paired c4 - c1 -0.012 +/- 0.011, within noise). The band-set ranking depends on the scene; do not claim either band set is better overall.
- Seed SD covers seed variation on one test scene only, not scene-to-scene variation.





## 2026-12-15 - Correction to the 0.311 vs 0.274 attribution (line ~506)
- Fold-3 pixel AP from seed_runs_long.csv: c1 0.2740 / 0.2973 / 0.2907 (mean 0.287, SD 0.012); c4 0.3104 / 0.3106 / 0.2931 (mean 0.305, SD 0.010).
- 0.311 matches the notebook model (val AP 0.3114, link inferred) and also rounds from c4 seeds 0 and 1 (0.3104, 0.3106). It cannot be attributed to a single model. Do not state "0.311 = c4 seed 0" in the thesis.
- Thesis: quote LOSO values (c1 fold 3 pixel AP 0.287 +/- 0.012; patch AP 0.710 +/- 0.014) and name the model next to any notebook-derived number.

## 2026-12-15 - Model complexity (count_macs.py; conv + transposed-conv layers only, 512x512 input, base 16, k 3)
- c1 (13 ch): 1,083,490 params, 10.465 GMACs (20.93 GFLOPs as 2 x MACs). c2 (12 ch): 1,083,346 params, 10.427 GMACs. c4 (4 ch): 1,082,194 params, 10.125 GMACs (20.25 GFLOPs).
- c4 vs c1: -3.2% MACs, -0.12% params. Only the first conv depends on input channels. Do not claim a compute or model-size benefit for c4; the saving is in input data (4 vs 13 channels).
- BatchNorm, ReLU, pooling and bilinear upsampling are not counted.

## 2026-12-15 - CANONICAL NUMBERS FOR THE THESIS (supersedes earlier conflicting lines)
Rule: name the model/config next to every number. Scene 4 numbers are the single final evaluation (2026-12-01).

LOSO, scenes 1-3, 3 seeds (mean +/- SD)
- Pixel AP: c1 0.340 +/- 0.008; c4 0.328 +/- 0.009; paired c4 - c1 -0.012 +/- 0.011 (within noise). Seed-0-only c4 value 0.337 (0.3366) is not the 3-seed mean.
- Scene 3 (fold 3) pixel AP: c1 0.287 +/- 0.012 (seeds 0.274 / 0.297 / 0.291); c4 0.305 +/- 0.010.
- Scene 3 patch AP: c1 0.710 +/- 0.014 (0.715 / 0.694 / 0.721). The notebook value 0.723 and pixel AP 0.311 are from the original notebook model (attribution of 0.311 unverified); do not mix them with LOSO values.
- Fixed-threshold F1 (threshold chosen on training scenes): c1 0.350 +/- 0.018; c4 0.366 +/- 0.015; paired c4 - c1 +0.015 +/- 0.026 (5/9 pairs). Oracle F1: c1 0.423 +/- 0.009; c4 0.413 +/- 0.010.

Scene 4, final test, 3 seeds
- Pixel AP: c1 0.177 +/- 0.003; c4 0.199 +/- 0.005; paired +0.022 +/- 0.006 (3/3). Patch AP: c1 0.550; c4 0.562. Pixel prevalence 0.0578.
- Baselines: aerosol logistic regression AP 0.077; frozen patch rule F1 0.583 (precision 0.699, recall 0.500); flag-all F1 0.337.

Scene-3 diagnostics (seed 0)
- c1 FP 19.58M (FPR 15.4%), c2 (no aerosol) FP 23.89M (18.7%); c1 seed spread 14.6M-19.6M, so aerosol removal shows no effect. c4 FP across seeds 6.1M / 7.7M / 13.4M.

Complexity (512x512, base 16): c1 10.47 GMACs, c4 10.13 GMACs (-3.2%); about 1.08M params for all.

Superseded: the "same recipe" / "~0.04 AP run-to-run spread" wording near line 161 is outdated. Do not use it.

## 2026-12-15 - Pixel-level index baselines, scenes 1-3 (pixel_index_baseline.py -> results/pixel_index_baseline.csv; scene 4 not used)
- Scores: B12, B12/B11 (ratio denominator assumed B11), ratio gated by B12 >= 0.24. 4000-bin histogram AP, step interpolation.
- B12/B11 (best): AP 0.064 / 0.026 / 0.059, lift 1.87 / 2.27 / 1.67, recall at 1% FPR 0.062 / 0.027 / 0.060 for scenes 1 / 2 / 3. Raw B12 lift 0.92 / 1.49 / 0.91. Gated ratio AP 0.048 / 0.024 / 0.048.
- U-Net c1 seed 0 (scenes 1/2/3): AP 0.382 / 0.354 / 0.274, lift 11.1 / 30.9 / 7.7. U-Net AP is about 6x / 14x / 4.6x the best index.
- Check: scene-2 B12/B11 lift 2.2660 equals the Random Forest scene-3 lift in loso_all_models_with_unet.csv; probably coincidence, verify the CSV rows.

## 2026-12-15 - Pixel-level index baselines, scenes 1-3 (pixel_index_baseline.py -> results/pixel_index_baseline.csv; scene 4 not used)
- Scores: B12, B12/B11 (ratio denominator assumed B11), ratio gated by B12 >= 0.24. 4000-bin histogram AP, step interpolation.
- B12/B11 (best): AP 0.064 / 0.026 / 0.059, lift 1.87 / 2.27 / 1.67, recall at 1% FPR 0.062 / 0.027 / 0.060 for scenes 1 / 2 / 3. Raw B12 lift 0.92 / 1.49 / 0.91. Gated ratio AP 0.048 / 0.024 / 0.048.
- U-Net c1 seed 0 (scenes 1/2/3): AP 0.382 / 0.354 / 0.274, lift 11.1 / 30.9 / 7.7. U-Net AP is about 6x / 14x / 4.6x the best index.
- Check: scene-2 B12/B11 lift 2.2660 equals the Random Forest scene-3 lift in loso_all_models_with_unet.csv; probably coincidence, verify the CSV rows.

## 2026-12-15 - Width sweep (c1, seed 0, LOSO folds 1-3; scene 4 not used). unet_loso.py now has --base (default 16, tags unchanged)
- Pixel AP (folds 1/2/3, mean): base 8 0.358/0.311/0.293 (0.321); base 16 0.382/0.354/0.274 (0.337); base 32 0.389/0.326/0.322 (0.345).
- Lift (1/2/3): base 8 10.4/27.1/8.3; base 32 11.3/28.5/9.1 (base 16: 11.1/30.9/7.7). Recall at 1% FPR: base 8 0.285/0.436/0.268; base 32 0.282/0.430/0.283. Scene-3 patch AP: base 8 0.714; base 32 0.730 (base 16 0.715).
- Mean AP gain per width step is about 0.016 (8->16) and 0.009 (16->32); c1 base-16 3-seed SD is 0.008, so the 16->32 step is within noise. One seed per width, descriptive only. Params scale roughly with width squared; exact MACs not yet counted for base 8/32.






some pointers 
Two points for the thesis:

Name the model next to each number. Write "original notebook model" for 0.311 and 0.723, and "LOSO c1, fold 3" for the others. Don't present them as the same result.

Line 161 is outdated. It says "same recipe" and a "~0.04 AP" run-to-run spread, but you later traced the pair to different setups (lines 230 and 275). Don't use that wording in the thesis.
### Width cost (count_macs.py, 512x512, c1, conv/transposed-conv MACs only)
- Base 8: 272,178 params, 2.741 GMAC. Base 16: 1,083,490 params, 10.465 GMAC. Base 32: 4,323,522 params, 40.861 GMAC. About 4x per doubling.
- With the width sweep: base 8 is about 3.8x cheaper than base 16 for about 0.016 lower mean pixel AP (single seed). Base 32 is about 3.9x costlier for about 0.009 higher, within seed noise.

## 2026-12-15 - Label-tolerance check (label_tolerance.py; c1, base 16, seed 0, folds 1-3)
- Pixels within r px of a labelled fire (Chebyshev, 3x3 dilation) are excluded from negatives; r=0 reproduces stored AP.
- AP (r=0/1/2/4): fold 1 .382/.383/.385/.387; fold 2 .354/.357/.359/.364; fold 3 .274/.275/.276/.278. Recall at 1% FPR changes by <=0.004.
- Conclusion: label-edge misalignment explains little of the false-positive load (AP gain at r=4 is 0.004-0.009). Does not rule out unlabelled fire or label noise away from fire pixels. Single seed.

## 2026-12-15 - Reduced precision (INT8 result; FP16 from bench_precision.py, preserves AP)
- INT8: static PTQ (FX graph mode, oneDNN), CPU 4 threads, calibration 32 patches from scenes 1-2, tested on all 504 scene-3 patches; no non-finite scores.
- INT8 AP 0.125 (FP32 0.274), lift 3.53, recall at 1% FPR 0.068, patch AP 0.553. State dict 1.14 MB vs 4.39 MB FP32. Median latency 78.7 ms vs 164.8 ms FP32 (FP32 timed on first 20 patches only, so speed-up of ~2.1x is approximate).
- Reading: size and speed improve, but INT8 PTQ loses more than half of AP, so it is reported as a negative result; FP16 is the usable reduced-precision option. Single checkpoint, single scene, one calibration set; no quantization-aware training or per-layer sensitivity tried.

## 2026-12-15 - FP16 benchmark (results/precision_bench.csv, precision_bench_gpu.csv; scene 3, 504 patches, base 16, FP32 AP 0.274)
- FP16 preserves accuracy: AP 0.27398 vs 0.27399 FP32; recall at 1% FPR 0.2432 vs 0.2427; patch AP identical (0.7149); no non-finite scores.
- Size: state dict 2.22 MB vs 4.39 MB. GPU (RTX 5060 Laptop): median 5.63 ms vs 7.30 ms (~1.3x), peak memory 86.9 MB vs 174.8 MB.
- The CPU FP16 latency in precision_bench.csv (median 233,342 ms, max ~25e6 ms) is a measurement artifact and is not reported; CPU latency is reported for FP32 and INT8 only.
- Reading: FP16 is the usable reduced-precision option (no accuracy cost, ~2x smaller, ~1.3x faster on GPU); INT8 PTQ is a negative result (AP 0.125).

## 2026-12-15 - Wide label-tolerance check (label_tolerance_wide.py; c1, base 16, seed 0, folds 1-3)
- Pixels within r px (Chebyshev) of a labelled fire excluded from negatives. AP r=0/8/16/32/64/100: fold 1 .382/.393/.402/.420/.447/.468; fold 2 .354/.373/.391/.424/.457/.467; fold 3 .274/.282/.289/.304/.323/.335. Mean .337 -> .423 at r=100 (about +25% relative). Recall at 1% FPR rises by 0.02-0.06.
- Reading: coarse (1 km MOD14A1) labels explain part of the false-positive load, but AP stays far below 1 even with a 100 px (about one MODIS cell) exclusion; most false positives are >1 km from labelled fire. Sensitivity analysis, not corrected AP (no null model). Image inspection (fp_inspection_scene3.png) shows top false positives on SWIR-hot features, not on smoke. MODIS/Sentinel-2 timing mismatch is an untested hypothesis. Single seed.
- Cloud mask and image refinement not pursued: SWIR already penetrates smoke; scores are low on cyan/white smoke; preprocessing changes would invalidate the frozen protocol.

## 2026-12-15 - Scene-3 error structure (error_maps.py, error_panels.py; c1, base 16, seed 0, train-scene threshold 0.475078)
- Confusion (scene 3, 504 patches): TP 3,027,161; FN 1,666,851; FP 19,579,304; TN 107,847,260 (precision 0.134, recall 0.645, FPR 15.4%).
- Splitting FP by distance to labelled fire (100 px is about one 1 km MODIS cell at 10 m): 2,677,102 (13.7%) are within 100 px and 16,902,202 (86.3%) are farther. Excluding the near zone moves FPR only from 15.4% to 13.9%. Label coarseness is a minority of the FP load.
- Visual inspection of the 6 highest-scoring FP patches (10_9, 2_14, 9_9, 1_27, 2_13, 10_8; fp_inspection_scene3.png, scene3_error_panels.png): score peaks fall on SWIR-hot features (B12/B8/B4 red/orange), not on cyan/white smoke. In hazy or smoky patches (1_27, 2_13, 10_9) the score also has a broad, moderately elevated plateau, and the threshold contour at 0.475 encloses most of the patch (1_27 is almost entirely flagged). Clear terrain (upper-left of 9_9, bottom of 10_8) stays low. Qualitative, 6 patches, no measured correlation.
- c2 (no aerosol band) did not reduce FP, so the plateau does not come from the aerosol input (single seed).
- Not established: whether the plateau is smoke or haze, a hot surface, or unlabelled fire; whether MODIS/Sentinel-2 timing mismatch contributes. No independent fire data was used.
- Not pursued: cloud mask and image refinement (SWIR penetrates smoke; peaks are not on smoke; preprocessing changes would invalidate the frozen protocol).
- Possible exploratory follow-up for supervisor discussion: contextual (local-background-subtracted) score, window and threshold chosen on training scenes only, evaluated on scenes 1-3 only; scene 4 untouched. Falls under the optional contextual-analysis extension, only after core results are frozen.

## 2026-12-15 - U-Net width sweep (c1, k3, seed 0, folds 1-3; base 16 = existing seed-0 runs)
- Pixel AP (fold 1/2/3, mean): base 8 .358/.311/.293 (.321); base 16 .382/.354/.274 (.337); base 32 .389/.326/.322 (.345).
- Patch AP means: base 8 .677; base 16 .669; base 32 .685.
- Checkpoint size ~15x from base 8 to base 32; mean AP changes ~0.02. Ordering is not monotonic across folds (fold 2: b32 < b16; fold 3: b8 > b16).
- Base-16 seed SD per fold is .011/.007/.012 (3 seeds), same size as the width gaps. b8 and b32 have one seed only; no claim of a width effect. Consistent with base 16 not being capacity-limited.
- Files: results/unet_b8_s3000_heldout{1,2,3}_results.csv, results/unet_b32_s3000_heldout{1,2,3}_results.csv.

## 2026-12-15 - U-Net width sweep (c1, k3, seed 0, folds 1-3; base 16 = existing seed-0 runs)
- Pixel AP (fold 1/2/3, mean): base 8 .358/.311/.293 (.321); base 16 .382/.354/.274 (.337); base 32 .389/.326/.322 (.345).
- Patch AP means: base 8 .677; base 16 .669; base 32 .685.
- Checkpoint size ~15x from base 8 to base 32; mean AP changes ~0.02. Ordering is not monotonic across folds (fold 2: b32 < b16; fold 3: b8 > b16).
- Base-16 seed SD per fold is .011/.007/.012 (3 seeds), same size as the width gaps. b8 and b32 have one seed only; no claim of a width effect. Consistent with base 16 not being capacity-limited.
- Files: results/unet_b8_s3000_heldout{1,2,3}_results.csv, results/unet_b32_s3000_heldout{1,2,3}_results.csv.
