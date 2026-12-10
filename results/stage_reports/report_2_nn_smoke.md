# Report 2: option A smoke test, noise-normalised UNet25D at 3x, fold 0 (test part 2)
Generated 2026-11-29 14:05 on the PC by make_stage_report.py (read-only on results). Only fold 0 is finished here: compare part 2 (section 4) with the sweep; pooled tables need all 5 folds.

**Metrics.** Recall = share of real pores (enclosed, ≥5 voxels) touched by a prediction. Precision = share of predicted pores that touch a real pore (the rest are false calls). Dice = voxel overlap of predicted and true pore volume. a90/95 = pore size (√area, µm) found 90% of the time with 95% confidence (smaller is better); LOPO = range of a90 with each test part left out. Rule #56: a90/95 ≤ 50 µm and precision ≥ 0.70. ens_avg = 3-5 seeds averaged, threshold on 300 middle validation slices; ens = + flips, 5-voxel cut, whole-volume threshold (pre-registered verdict variant, #60). Threshold = the tuned grey-threshold baseline (same parts and folds).

## 1. Units finished
- UNet25D noise-normalised 3 seeds: 1 of 5 units (3x k0) — `outputs_v4/sweep_nn/real_nnorm`

## 2. Recall / precision / Dice, pooled over the finished folds

| Model | Variant | 3x |
|---|---|---|
| UNet25D noise-normalised 3 seeds | ens_avg | 0.80 / 0.87 / 0.80 (1) |
| UNet25D noise-normalised 3 seeds | ens | 0.84 / 0.84 / 0.77 (1) |
| UNet25D sweep (5 seeds) | ens_avg | 0.65 / 0.56 / 0.83 (5) |
| UNet25D sweep (5 seeds) | ens | 0.70 / 0.18 / 0.78 (5) |
| Threshold baseline | – | 0.33 / 0.72 / 0.71 (5) |

Cells: recall / precision / Dice (number of folds). Compare a model with the sweep only where both have all 5 folds.

## 3. Detection reliability (POD), rule #56

### all 5 parts

| Model | Variant | 3x a90/95 · prec · LOPO |
|---|---|---|
| UNet25D noise-normalised 3 seeds | ens_avg | – (1 folds) |
| UNet25D noise-normalised 3 seeds | ens | – (1 folds) |
| UNet25D sweep (5 seeds) | ens_avg | 26.4 · 0.56 · 19.2–38.4 ✗ |
| UNet25D sweep (5 seeds) | ens | 25.9 · 0.18 · 18.7–39.3 ✗ |
| Threshold baseline | – | 181.0 · 0.72 · 116.9–460.1 ✗ |

### without part 2 (sensitivity, #108)

| Model | Variant | 3x a90/95 · prec · LOPO |
|---|---|---|
| UNet25D noise-normalised 3 seeds | ens_avg | – (0 folds) |
| UNet25D noise-normalised 3 seeds | ens | – (0 folds) |
| UNet25D sweep (5 seeds) | ens_avg | 39.7 · 0.84 · 27.8–52.1 ✓ |
| UNet25D sweep (5 seeds) | ens | 40.8 · 0.68 · 30.5–51.2 ✗ |
| Threshold baseline | – | 529.2 · 0.74 · 269.5–832.8 ✗ |

## 4. Precision per test part (variant ens), the false-call view (#136)

| Model | Factor | part 2 | part 3 | part 4 | part 5 | part 6 |
|---|---|---|---|---|---|---|
| UNet25D noise-normalised 3 seeds | 3x | 0.84 | – | – | – | – |
| UNet25D sweep (5 seeds) | 3x | 0.10 | 0.85 | 0.44 | 0.86 | 0.98 |

Single seeds on part 2 (precision of each seed alone):
- UNet25D noise-normalised 3 seeds, 3x: 0.89, 0.66, 0.85
- UNet25D sweep (5 seeds), 3x: 0.00, 0.03, 0.97, 0.71, 0.03
