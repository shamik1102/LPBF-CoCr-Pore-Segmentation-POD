# Report 4: NIST known-pore test of the noise-normalised UNet25D (label-free, not helped)
Generated 2026-11-30 00:12 on the PC by make_stage_report.py (read-only on results). 

**Metrics.** Recall = share of real pores (enclosed, ≥5 voxels) touched by a prediction. Precision = share of predicted pores that touch a real pore (the rest are false calls). Dice = voxel overlap of predicted and true pore volume. a90/95 = pore size (√area, µm) found 90% of the time with 95% confidence (smaller is better); LOPO = range of a90 with each test part left out. Rule #56: a90/95 ≤ 50 µm and precision ≥ 0.70. ens_avg = 3-5 seeds averaged, threshold on 300 middle validation slices; ens = + flips, 5-voxel cut, whole-volume threshold (pre-registered verdict variant, #60). Threshold = the tuned grey-threshold baseline (same parts and folds).

## 1. Units finished
- UNet25D noise-normalised 3 seeds: 15 of 15 units (2x k0, 2x k1, 2x k2, 2x k3, 2x k4, 3x k0, 3x k1, 3x k2, 3x k3, 3x k4, 4x k0, 4x k1, 4x k2, 4x k3, 4x k4) — `outputs_v4/sweep_nn/real_nnorm`

## 2. Recall / precision / Dice, pooled over the finished folds

| Model | Variant | 2x | 3x | 4x |
|---|---|---|---|---|
| UNet25D noise-normalised 3 seeds | ens_avg | 0.75 / 0.87 / 0.84 (5) | 0.63 / 0.85 / 0.83 (5) | 0.48 / 0.39 / 0.74 (5) |
| UNet25D noise-normalised 3 seeds | ens | 0.77 / 0.85 / 0.84 (5) | 0.65 / 0.85 / 0.83 (5) | 0.50 / 0.53 / 0.76 (5) |
| UNet25D sweep (5 seeds) | ens_avg | 0.73 / 0.86 / 0.90 (5) | 0.65 / 0.56 / 0.83 (5) | 0.44 / 0.81 / 0.81 (5) |
| UNet25D sweep (5 seeds) | ens | 0.73 / 0.83 / 0.89 (5) | 0.70 / 0.18 / 0.78 (5) | 0.59 / 0.21 / 0.78 (5) |
| Threshold baseline | – | 0.43 / 0.63 / 0.74 (5) | 0.33 / 0.72 / 0.71 (5) | 0.27 / 0.72 / 0.66 (5) |

Cells: recall / precision / Dice (number of folds). Compare a model with the sweep only where both have all 5 folds.

## 3. Detection reliability (POD), rule #56

### all 5 parts

| Model | Variant | 2x a90/95 · prec · LOPO | 3x a90/95 · prec · LOPO | 4x a90/95 · prec · LOPO |
|---|---|---|---|---|
| UNet25D noise-normalised 3 seeds | ens_avg | 19.5 · 0.87 · 16.6–23.4 ✓ | 29.1 · 0.85 · 22.8–41.8 ✓ | 68.2 · 0.39 · 57.0–75.2 ✗ |
| UNet25D noise-normalised 3 seeds | ens | 20.1 · 0.85 · 14.8–25.7 ✓ | 29.1 · 0.85 · 20.4–44.2 ✓ | 60.5 · 0.53 · 49.2–80.9 ✗ |
| UNet25D sweep (5 seeds) | ens_avg | 19.0 · 0.86 · 15.0–23.0 ✓ | 26.4 · 0.56 · 19.2–38.4 ✗ | 47.4 · 0.81 · 38.8–75.6 ✓ |
| UNet25D sweep (5 seeds) | ens | 20.6 · 0.83 · 14.4–26.2 ✓ | 25.9 · 0.18 · 18.7–39.3 ✗ | 35.6 · 0.21 · 25.0–62.8 ✗ |
| Threshold baseline | – | 77.1 · 0.63 · 59.4–128.4 ✗ | 181.0 · 0.72 · 116.9–460.1 ✗ | 619.0 · 0.72 · 281.3–not reached ✗ |

### without part 2 (sensitivity, #108)

| Model | Variant | 2x a90/95 · prec · LOPO | 3x a90/95 · prec · LOPO | 4x a90/95 · prec · LOPO |
|---|---|---|---|---|
| UNet25D noise-normalised 3 seeds | ens_avg | 24.1 · 0.83 · 19.8–28.0 ✓ | 43.5 · 0.83 · 31.3–57.3 ✓ | 78.1 · 0.29 · 55.2–109.5 ✗ |
| UNet25D noise-normalised 3 seeds | ens | 26.5 · 0.86 · 20.2–30.6 ✓ | 46.0 · 0.87 · 28.0–63.9 ✓ | 86.0 · 0.38 · 58.3–122.3 ✗ |
| UNet25D sweep (5 seeds) | ens_avg | 23.6 · 0.83 · 16.8–25.0 ✓ | 39.7 · 0.84 · 27.8–52.1 ✓ | 79.4 · 0.75 · 58.4–108.1 ✗ |
| UNet25D sweep (5 seeds) | ens | 27.0 · 0.84 · 18.0–28.1 ✓ | 40.8 · 0.68 · 30.5–51.2 ✗ | 65.8 · 0.63 · 42.2–95.5 ✗ |
| Threshold baseline | – | 138.3 · 0.63 · 95.2–292.7 ✗ | 529.2 · 0.74 · 269.5–832.8 ✗ | not reached · 0.77 · 1087.0–not reached ✗ |

## 4. Precision per test part (variant ens), the false-call view (#136)

| Model | Factor | part 2 | part 3 | part 4 | part 5 | part 6 |
|---|---|---|---|---|---|---|
| UNet25D noise-normalised 3 seeds | 2x | 0.84 | 0.96 | 0.75 | 0.76 | 1.00 |
| UNet25D noise-normalised 3 seeds | 3x | 0.84 | 0.93 | 0.82 | 0.72 | 0.98 |
| UNet25D noise-normalised 3 seeds | 4x | 0.97 | 0.26 | 0.89 | 0.31 | 0.97 |
| UNet25D sweep (5 seeds) | 2x | 0.82 | 0.98 | 0.59 | 0.91 | 0.98 |
| UNet25D sweep (5 seeds) | 3x | 0.10 | 0.85 | 0.44 | 0.86 | 0.98 |
| UNet25D sweep (5 seeds) | 4x | 0.13 | 0.73 | 0.56 | 0.46 | 0.92 |

Single seeds on part 2 (precision of each seed alone):
- UNet25D noise-normalised 3 seeds, 2x: 0.91, 0.88, 0.88
- UNet25D noise-normalised 3 seeds, 3x: 0.89, 0.66, 0.85
- UNet25D noise-normalised 3 seeds, 4x: 1.00, 0.95, 0.14
- UNet25D sweep (5 seeds), 2x: 0.87, 0.53, 0.55, 0.78, 0.92
- UNet25D sweep (5 seeds), 3x: 0.00, 0.03, 0.97, 0.71, 0.03
- UNet25D sweep (5 seeds), 4x: 0.99, 0.03, 0.02, 0.88, 0.92

## NIST known-pore test: UNet25D noise-normalised (own rule, not helped)

| Method | Noise level | Factor | Folds | Recall | a90/95 (µm) | CoCr LOPO a90 range | Precision | False calls/mm³ | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| ens | 1 | 2x | 5 | 0.942 | 14.9 | 14.8–25.7 | 0.003 | 5591.7 | does not transfer |
| ens | 1 | 3x | 5 | 0.939 | 14.2 | 20.4–44.2 | 0.004 | 6790.4 | does not transfer |
| ens | 1 | 4x | 5 | 0.919 | 14.9 | 49.2–80.9 | 0.006 | 3571.5 | does not transfer |
| otsu | 1 | 2x | 0 | 0.888 | 21.2 | 14.8–25.7 | 0.006 | 2975.7 |  |
| otsu | 1 | 3x | 0 | 0.869 | 22.9 | 20.4–44.2 | 0.013 | 1344.4 |  |
| otsu | 1 | 4x | 0 | 0.859 | 23.9 | 49.2–80.9 | 0.021 | 805.3 |  |

Rule S2/S8: transfers if a90/95 at the nominal level lies inside the CoCr LOPO range and precision ≥ 0.70 (better than the range counts as 'does not transfer'). Full report: `outputs_v4/simpod_bb/real_nnorm_noisenorm/report.txt`.

## NIST known-pore test: UNet25D 5 seeds, percentile + grey-matched (earlier, helped)

| Method | Noise level | Factor | Folds | Recall | a90/95 (µm) | CoCr LOPO a90 range | Precision | False calls/mm³ | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| ens | 1 | 2x | 5 | 0.876 | 19.8 | 14.4–26.2 | 0.995 | 0.1 | transfers |
| ens | 1 | 3x | 5 | 0.870 | 21.3 | 18.7–39.3 | 0.977 | 0.4 | transfers |
| ens | 1 | 4x | 5 | 0.863 | 22.1 | 25.0–62.8 | 0.705 | 7.6 | does not transfer |
| ens | 1 | 6x | 5 | 0.837 | 27.8 | 55.5–1093.7 | 0.203 | 68.6 | does not transfer |
| ens | 2 | 2x | 5 | 0.867 | 20.2 | 14.4–26.2 | 0.997 | 0.1 |  |
| ens | 2 | 3x | 5 | 0.863 | 21.2 | 18.7–39.3 | 0.997 | 0.1 |  |
| ens | 2 | 4x | 5 | 0.856 | 22.6 | 25.0–62.8 | 0.992 | 0.2 |  |
| ens | 2 | 6x | 5 | 0.836 | 28.5 | 55.5–1093.7 | 0.589 | 12.2 |  |
| ens | 3 | 2x | 5 | 0.863 | 20.5 | 14.4–26.2 | 0.996 | 0.1 |  |
| ens | 3 | 3x | 5 | 0.860 | 22.0 | 18.7–39.3 | 0.997 | 0.1 |  |
| ens | 3 | 4x | 5 | 0.854 | 22.4 | 25.0–62.8 | 0.996 | 0.1 |  |
| ens | 3 | 6x | 5 | 0.834 | 27.0 | 55.5–1093.7 | 0.690 | 7.8 |  |
| otsu | 1 | 2x | 0 | 0.888 | 21.2 | 14.4–26.2 | 0.006 | 2975.7 |  |
| otsu | 1 | 3x | 0 | 0.869 | 22.9 | 18.7–39.3 | 0.013 | 1344.4 |  |
| otsu | 1 | 4x | 0 | 0.859 | 23.9 | 25.0–62.8 | 0.021 | 805.3 |  |
| otsu | 1 | 6x | 0 | 0.795 | 35.4 | 55.5–1093.7 | 0.077 | 192.3 |  |
| otsu | 2 | 2x | 0 | 0.878 | 21.2 | 14.4–26.2 | 0.012 | 1505.8 |  |
| otsu | 2 | 3x | 0 | 0.859 | not reached | 18.7–39.3 | 0.023 | 756.6 |  |
| otsu | 2 | 4x | 0 | 0.857 | 22.6 | 25.0–62.8 | 0.039 | 423.6 |  |
| otsu | 2 | 6x | 0 | 0.792 | 35.9 | 55.5–1093.7 | 0.116 | 122.7 |  |
| otsu | 3 | 2x | 0 | 0.874 | 22.7 | 14.4–26.2 | 0.015 | 1187.8 |  |
| otsu | 3 | 3x | 0 | 0.859 | not reached | 18.7–39.3 | 0.025 | 665.3 |  |
| otsu | 3 | 4x | 0 | 0.852 | 23.3 | 25.0–62.8 | 0.047 | 348.7 |  |
| otsu | 3 | 6x | 0 | 0.788 | 36.5 | 55.5–1093.7 | 0.131 | 105.9 |  |

Rule S2/S8: transfers if a90/95 at the nominal level lies inside the CoCr LOPO range and precision ≥ 0.70 (better than the range counts as 'does not transfer'). Full report: `outputs_v4/simpod_grey_median/report.txt`.
