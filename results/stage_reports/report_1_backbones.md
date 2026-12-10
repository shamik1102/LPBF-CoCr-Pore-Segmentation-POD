# Report 1: pretrained-backbone U-Nets vs UNet25D (realistic, 2x and 4x) and their NIST test
Generated 2026-11-29 13:23 on the PC by make_stage_report.py (read-only on results). 

**Metrics.** Recall = share of real pores (enclosed, ≥5 voxels) touched by a prediction. Precision = share of predicted pores that touch a real pore (the rest are false calls). Dice = voxel overlap of predicted and true pore volume. a90/95 = pore size (√area, µm) found 90% of the time with 95% confidence (smaller is better); LOPO = range of a90 with each test part left out. Rule #56: a90/95 ≤ 50 µm and precision ≥ 0.70. ens_avg = 3-5 seeds averaged, threshold on 300 middle validation slices; ens = + flips, 5-voxel cut, whole-volume threshold (pre-registered verdict variant, #60). Threshold = the tuned grey-threshold baseline (same parts and folds).

## 1. Units finished
- UNet25D 3 seeds: 10 of 10 units (2x k0, 2x k1, 2x k2, 2x k3, 2x k4, 4x k0, 4x k1, 4x k2, 4x k3, 4x k4) — `outputs_v4/sweep_bb/real_unet3`
- ImageNet ResNet50: 10 of 10 units (2x k0, 2x k1, 2x k2, 2x k3, 2x k4, 4x k0, 4x k1, 4x k2, 4x k3, 4x k4) — `outputs_v4/sweep_bb/real_imagenet`
- RadImageNet ResNet50: 10 of 10 units (2x k0, 2x k1, 2x k2, 2x k3, 2x k4, 4x k0, 4x k1, 4x k2, 4x k3, 4x k4) — `outputs_v4/sweep_bb/real_radimagenet`

## 2. Recall / precision / Dice, pooled over the finished folds

| Model | Variant | 2x | 4x |
|---|---|---|---|
| UNet25D 3 seeds | ens_avg | 0.72 / 0.82 / 0.89 (5) | 0.51 / 0.36 / 0.80 (5) |
| UNet25D 3 seeds | ens | 0.72 / 0.81 / 0.89 (5) | 0.58 / 0.12 / 0.76 (5) |
| ImageNet ResNet50 | ens_avg | 0.69 / 0.88 / 0.91 (5) | 0.50 / 0.72 / 0.82 (5) |
| ImageNet ResNet50 | ens | 0.69 / 0.89 / 0.90 (5) | 0.60 / 0.11 / 0.74 (5) |
| RadImageNet ResNet50 | ens_avg | 0.65 / 0.90 / 0.90 (5) | 0.50 / 0.50 / 0.79 (5) |
| RadImageNet ResNet50 | ens | 0.68 / 0.89 / 0.89 (5) | 0.58 / 0.13 / 0.70 (5) |
| UNet25D sweep (5 seeds) | ens_avg | 0.73 / 0.86 / 0.90 (5) | 0.44 / 0.81 / 0.81 (5) |
| UNet25D sweep (5 seeds) | ens | 0.73 / 0.83 / 0.89 (5) | 0.59 / 0.21 / 0.78 (5) |
| Threshold baseline | – | 0.43 / 0.63 / 0.74 (5) | 0.27 / 0.72 / 0.66 (5) |

Cells: recall / precision / Dice (number of folds). Compare a model with the sweep only where both have all 5 folds.

## 3. Detection reliability (POD), rule #56

### all 5 parts

| Model | Variant | 2x a90/95 · prec · LOPO | 4x a90/95 · prec · LOPO |
|---|---|---|---|
| UNet25D 3 seeds | ens_avg | 20.2 · 0.82 · 14.4–25.6 ✓ | 41.2 · 0.36 · 32.9–79.7 ✗ |
| UNet25D 3 seeds | ens | 22.0 · 0.81 · 14.2–29.4 ✓ | 36.0 · 0.12 · 25.0–70.2 ✗ |
| ImageNet ResNet50 | ens_avg | 20.8 · 0.88 · 16.3–24.3 ✓ | 41.3 · 0.72 · 32.3–78.2 ✓ |
| ImageNet ResNet50 | ens | 21.6 · 0.89 · 15.6–27.9 ✓ | 41.1 · 0.11 · 29.8–83.2 ✗ |
| RadImageNet ResNet50 | ens_avg | 24.7 · 0.90 · 19.9–29.5 ✓ | 41.1 · 0.50 · 30.8–83.1 ✗ |
| RadImageNet ResNet50 | ens | 23.7 · 0.89 · 15.5–33.5 ✓ | 44.2 · 0.13 · 28.6–82.1 ✗ |
| UNet25D sweep (5 seeds) | ens_avg | 19.0 · 0.86 · 15.0–23.0 ✓ | 47.4 · 0.81 · 38.8–75.6 ✓ |
| UNet25D sweep (5 seeds) | ens | 20.6 · 0.83 · 14.4–26.2 ✓ | 35.6 · 0.21 · 25.0–62.8 ✗ |
| Threshold baseline | – | 77.1 · 0.63 · 59.4–128.4 ✗ | 619.0 · 0.72 · 281.3–not reached ✗ |

### without part 2 (sensitivity, #108)

| Model | Variant | 2x a90/95 · prec · LOPO | 4x a90/95 · prec · LOPO |
|---|---|---|---|
| UNet25D 3 seeds | ens_avg | 26.3 · 0.83 · 16.5–28.8 ✓ | 84.1 · 0.26 · 69.0–98.2 ✗ |
| UNet25D 3 seeds | ens | 30.3 · 0.85 · 17.8–32.5 ✓ | 73.8 · 0.40 · 50.1–107.6 ✗ |
| ImageNet ResNet50 | ens_avg | 24.9 · 0.85 · 14.9–27.7 ✓ | 82.3 · 0.78 · 64.7–106.8 ✗ |
| ImageNet ResNet50 | ens | 28.7 · 0.86 · 17.0–31.0 ✓ | 88.1 · 0.79 · 57.2–120.8 ✗ |
| RadImageNet ResNet50 | ens_avg | 30.4 · 0.85 · 17.9–33.3 ✓ | 87.4 · 0.72 · 57.7–129.5 ✗ |
| RadImageNet ResNet50 | ens | 34.6 · 0.85 · 17.2–37.8 ✓ | 86.6 · 0.85 · 60.8–140.4 ✗ |
| UNet25D sweep (5 seeds) | ens_avg | 23.6 · 0.83 · 16.8–25.0 ✓ | 79.4 · 0.75 · 58.4–108.1 ✗ |
| UNet25D sweep (5 seeds) | ens | 27.0 · 0.84 · 18.0–28.1 ✓ | 65.8 · 0.63 · 42.2–95.5 ✗ |
| Threshold baseline | – | 138.3 · 0.63 · 95.2–292.7 ✗ | not reached · 0.77 · 1087.0–not reached ✗ |

## 4. Precision per test part (variant ens), the false-call view (#136)

| Model | Factor | part 2 | part 3 | part 4 | part 5 | part 6 |
|---|---|---|---|---|---|---|
| UNet25D 3 seeds | 2x | 0.78 | 0.99 | 0.60 | 0.90 | 0.98 |
| UNet25D 3 seeds | 4x | 0.07 | 0.84 | 0.79 | 0.09 | 0.97 |
| ImageNet ResNet50 | 2x | 0.92 | 0.99 | 0.65 | 0.92 | 0.94 |
| ImageNet ResNet50 | 4x | 0.07 | 0.63 | 0.94 | 0.93 | 0.97 |
| RadImageNet ResNet50 | 2x | 0.94 | 0.99 | 0.60 | 0.92 | 0.95 |
| RadImageNet ResNet50 | 4x | 0.06 | 0.88 | 0.89 | 0.61 | 0.99 |
| UNet25D sweep (5 seeds) | 2x | 0.82 | 0.98 | 0.59 | 0.91 | 0.98 |
| UNet25D sweep (5 seeds) | 4x | 0.13 | 0.73 | 0.56 | 0.46 | 0.92 |

Single seeds on part 2 (precision of each seed alone):
- UNet25D 3 seeds, 2x: 0.87, 0.53, 0.55
- UNet25D 3 seeds, 4x: 0.99, 0.03, 0.02
- ImageNet ResNet50, 2x: 0.98, 0.09, 0.70
- ImageNet ResNet50, 4x: 0.99, 0.06, 0.03
- RadImageNet ResNet50, 2x: 0.99, 0.99, 0.45
- RadImageNet ResNet50, 4x: 0.92, 0.06, 0.03
- UNet25D sweep (5 seeds), 2x: 0.87, 0.53, 0.55, 0.78, 0.92
- UNet25D sweep (5 seeds), 4x: 0.99, 0.03, 0.02, 0.88, 0.92

## NIST known-pore test: UNet25D 3 seeds (grey-matched)

| Method | Noise level | Factor | Folds | Recall | a90/95 (µm) | CoCr LOPO a90 range | Precision | False calls/mm³ | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| ens | 1 | 2x | 5 | 0.874 | 20.4 | 14.2–29.4 | 0.994 | 0.1 | transfers |
| ens | 1 | 4x | 5 | 0.851 | 26.6 | 25.0–70.2 | 0.174 | 85.1 | does not transfer |
| otsu | 1 | 2x | 0 | 0.888 | 21.2 | 14.2–29.4 | 0.006 | 2975.7 |  |
| otsu | 1 | 4x | 0 | 0.859 | 23.9 | 25.0–70.2 | 0.021 | 805.3 |  |

Rule S2/S8: transfers if a90/95 at the nominal level lies inside the CoCr LOPO range and precision ≥ 0.70 (better than the range counts as 'does not transfer'). Full report: `outputs_v4/simpod_bb/real_unet3_grey_median/report.txt`.

## NIST known-pore test: ImageNet ResNet50 (grey-matched)

| Method | Noise level | Factor | Folds | Recall | a90/95 (µm) | CoCr LOPO a90 range | Precision | False calls/mm³ | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| ens | 1 | 2x | 5 | 0.880 | 19.9 | 15.6–27.9 | 0.918 | 1.7 | transfers |
| ens | 1 | 4x | 5 | 0.869 | 23.6 | 29.8–83.2 | 0.294 | 44.1 | does not transfer |
| otsu | 1 | 2x | 0 | 0.888 | 21.2 | 15.6–27.9 | 0.006 | 2975.7 |  |
| otsu | 1 | 4x | 0 | 0.859 | 23.9 | 29.8–83.2 | 0.021 | 805.3 |  |

Rule S2/S8: transfers if a90/95 at the nominal level lies inside the CoCr LOPO range and precision ≥ 0.70 (better than the range counts as 'does not transfer'). Full report: `outputs_v4/simpod_bb/real_imagenet_grey_median/report.txt`.

## NIST known-pore test: RadImageNet ResNet50 (grey-matched)

| Method | Noise level | Factor | Folds | Recall | a90/95 (µm) | CoCr LOPO a90 range | Precision | False calls/mm³ | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| ens | 1 | 2x | 5 | 0.879 | 19.5 | 15.5–33.5 | 0.897 | 2.1 | transfers |
| ens | 1 | 4x | 5 | 0.853 | 24.8 | 28.6–82.1 | 0.624 | 10.9 | does not transfer |
| otsu | 1 | 2x | 0 | 0.888 | 21.2 | 15.5–33.5 | 0.006 | 2975.7 |  |
| otsu | 1 | 4x | 0 | 0.859 | 23.9 | 28.6–82.1 | 0.021 | 805.3 |  |

Rule S2/S8: transfers if a90/95 at the nominal level lies inside the CoCr LOPO range and precision ≥ 0.70 (better than the range counts as 'does not transfer'). Full report: `outputs_v4/simpod_bb/real_radimagenet_grey_median/report.txt`.
