# How coarse can a CT scan be? Pore detection reliability of a 2.5D U-Net in LPBF cobalt-chrome

Code and results for a course project: a 2.5D U-Net finds pores in X-ray CT (XCT) scans of laser powder bed fused
(LPBF) cobalt-chrome after the scans are degraded to coarser voxel sizes, and is compared with a tuned grey-level
threshold using hit/miss probability of detection (POD, a90/95).

## Main results

| Voxel size | U-Net, noise-scaled inputs: a90/95 · precision | Threshold: a90/95 · precision | Reliable? (a90/95 ≤ 50 µm and precision ≥ 0.70) |
| --- | --- | --- | --- |
| 5 µm (2x) | 19.5 µm · 0.87 | 77 µm · 0.63 | yes |
| 7.5 µm (3x) | 29.1 µm · 0.85 | 181 µm · 0.72 | yes (only with noise-based input scaling) |
| 10 µm (4x) | 68.2 µm · 0.39 | 619 µm · 0.72 | no |

- At 5 µm the fatigue limit (Murakami √area + Gumbel) from the U-Net's largest pores is within ±10% of the
  native-resolution value; the threshold undersizes the largest pore and gives unsafe limits.
- With per-part percentile input scaling, the U-Net floods dense parts with false calls at 7.5 µm and coarser;
  scaling each scan by its own noise level fixes this (precision on part 2: 0.10 → 0.84).
- The POD fit includes pores under 5 µm, which overstates the threshold's a90/95; on pores ≥ 5 voxels the gap at
  5 µm is about 16 vs 44 µm. See `results/pod_fit_check/`.

Full numbers: `results/stage_reports/`, `results/pod/real/report.txt`, `results/gonogo_sweep/`,
`results/fatigue_sweep/`.

## Data

- **NIST CoCr-AM-XCT, mds2-2162** (public): five LPBF CoCr parts (samples 2–6), 2.5 µm XCT, with NIST's
  segmentation. `fetch_data.py` downloads the raw zips (about 6.2 GB) with SHA-256 checks.
- **Labels** (enclosed pores, built from NIST's segmentation): `cocr_labels.zip` (116 MB) under this repository's
  **Releases**. Unzip the five `labels_s<n>.npz` files into `outputs_cocr/data/`. The grey-level summaries
  `summary_s<n>.json` are already there. `run_cocr_data_v2.py` rebuilds the labels from the NIST zips.
- **NIST mds2-2846** (simulated IN625 scan with 420 known pores), for the transfer test in `run_sim_pod_v5.py`.

Data are not committed (see `.gitignore`). Large working files go to `COCR_WORK` (default `../cocr_work`);
the realistic model's inputs need up to about 100 GB per factor, so put it on a disk with 150 GB+ free.

## Setup (Windows, NVIDIA GPU)

```powershell
powershell -ExecutionPolicy Bypass -File setup_windows.ps1   # venv, PyTorch 2.5.1 (CUDA 12.4), packages
venv\Scripts\python check_pc.py                              # RAM, VRAM, disk, one timed training step
venv\Scripts\python fetch_data.py                            # downloads NIST data, checks required files
```

On Linux/macOS: `python -m venv venv`, `pip install torch==2.5.1` (CUDA build for your system), then
`pip install -r requirements.txt`. Tested with Python 3.11 on an RTX 3090 (24 GB).

## Replicate

`notebooks/replicate.ipynb` walks through setup checks, a 400-step smoke test, and the result tables from the
saved files. The scripts, in the order they were used:

| Step | Script | What it does |
| --- | --- | --- |
| Labels | `run_cocr_data_v2.py` | enclosed-pore labels and grey levels from NIST's segmentation |
| Resolution sweep | `run_cocr_sweep_v3.py` → `run_cocr_train_v8.py` | box and realistic degradation, factors 2–8, 5 folds × 5 seeds, 8,000 steps; ensembles, baseline, overlays |
| Noise-scaled model | `run_cocr_sweep_nn.py` → `run_cocr_train_v10.py` | same, with noise-based input scaling (`poreseg/cocr_norm.py`), factors 2–4, 3 seeds |
| Pretrained encoders | `run_cocr_sweep_bb.py` → `run_cocr_train_v9.py` | ResNet50 U-Net, ImageNet / RadImageNet |
| Scanner augmentation | `run_cocr_sweep_nnaug.py` → `run_cocr_train_v11.py` | random blur/noise augmentation (negative result) |
| POD | `run_cocr_pod.py` | hit/miss POD, a90/95, leave-one-part-out range, rule check |
| Go/no-go | `run_cocr_gonogo.py`, `check_gonogo_sweep.py` | recall/precision/Dice rule against the baseline |
| Fatigue | `run_cocr_fatigue_v2.py` | Murakami √area + Gumbel extrapolation |
| Stronger baseline | `run_cocr_baseline_v2.py` | prefiltered threshold tuned for POD (CPU) |
| Transfer to NIST | `run_sim_pod_v5.py` | scores the CoCr models on mds2-2846 |
| Tabular model | `run_aim3_tabular.py`, `run_aim3_cross.py` | XGBoost on LPBF process parameters; cross-alloy transfer |
| Checks | `check_pod_fit.py`, `check_largest_pores.py`, `check_truncated_sizes.py`, `check_nist_surface.py` | read-only checks behind the report's caveats |
| CT simulator (future work) | `poreseg/ctsim*.py`, `sim_phase0_test.py`, `run_sim_phase1_part2.py`, `run_sim_phase1_part3.py` | PyTorch cone-beam projector + FDK; match test against a real scan |

Smoke test and full sweep:

```powershell
venv\Scripts\python run_cocr_sweep_v3.py --models real --factors 2 --folds 2 --iters 400 --tag smoke
venv\Scripts\python run_cocr_sweep_v3.py --train_parallel 3 --prep_parallel 2
venv\Scripts\python run_cocr_sweep_nn.py --train_parallel 3 --prep_parallel 2
venv\Scripts\python run_cocr_pod.py --help
```

Run times on one RTX 3090: about 35 min per 8,000-step training; the 250-training sweep took about 2 days with
3 trainings at a time. Never run two copies of a sweep at once (they share working folders).

## Layout

```
poreseg/          library: model.py (UNet25D), cocr.py (data, labels), degrade.py, cocr_norm.py (noise scaling),
                  cocr_pod.py (POD), cocr_ens.py (ensembles), cocr_overlay.py, metrics.py, ctsim*.py (simulator)
run_*.py          training, sweep, POD, fatigue, baseline and transfer scripts (table above)
check_*.py        read-only analysis checks
notebooks/        replicate.ipynb
outputs_cocr/data grey-level summaries (labels go here, from the release)
results/          small reports and CSVs behind every table in the report
```

## Method in brief

- **Degradation:** realistic = 3D Gaussian blur (σ = 0.5f native voxels) → block average by f → native noise
  restored; box = block average + noise only.
- **Model:** UNet25D, 5 adjacent slices in, centre slice out; depth 4, 32 base channels, 7.8 M parameters;
  Dice + focal loss; AdamW, one-cycle; 128² patches, half centred on pores.
- **Validation:** leave-one-part-out (test k, validate k+1, train on the other 3).
- **Metrics:** recall/precision per pore (enclosed, ≥ 5 voxels), Dice; hit/miss POD in ln √area (MIL-HDBK-1823A
  style), a90/95 by the Wald bound.

## Citation of data

- NIST CoCr-AM-XCT, doi/landing page: https://data.nist.gov (mds2-2162).
- Kim, F.H. et al. (2017), *Additive Manufacturing* 17:23–38, doi 10.1016/j.addma.2017.06.011.
- Kim, Pintar, Scott, Garboczi (2023), *ASME J. Nondestr. Eval.* 6(4):041005, doi 10.1115/1.4063170 (mds2-2846).

## License

MIT (see `LICENSE`). The NIST data are distributed by NIST under their own terms.
