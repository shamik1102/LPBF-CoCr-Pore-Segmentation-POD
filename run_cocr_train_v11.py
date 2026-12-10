"""Resolution sweep trainer, v11 = v10 + --scanner_aug P (the author, 2026-11-30, "option 1"; decisions log #162): with
probability P each training patch gets a random blur, added correlated noise and a label-free-style re-normalisation
(poreseg.cocr_scanaug), to imitate other scanners. Validation and test inputs are never augmented. With
--scanner_aug 0 (default) it is v10 unchanged.

v10 = v9 + --norm noise (the author, 2026-11-28, option A; decisions log #137): the
realistic network input is normalised by the scan's own metal peak and metal noise (poreseg.cocr_norm.make_x_noise:
metal -> 0.5, one noise standard deviation -> 0.25, label-free) instead of the 2nd-98th percentiles, for the
evaluation inputs and the per-seed jittered training inputs alike. With --norm percentile (default) it is v9.

v9 = v8 + pretrained-backbone U-Nets (the author, 2026-11-28; backbone addendum #129-#131):
--arch resnet50 --pretrained imagenet|radimagenet|none builds poreseg.model_bb.ResNet50UNet25D (same input and output
as UNet25D) and trains it with two learning-rate groups: decoder --lr, encoder --lr x --enc_lr_mult (0.1 = 10x lower,
#129), both on the same one-cycle schedule. The architecture is saved in the checkpoint's args, so
model_bb.load_model_any reads it back. With --arch unet25d (default) it is v8 unchanged.

v8 = v7 made portable for the local RTX 3090 PC on native Windows (2026-11-23):
the file lock uses poreseg.localrun.file_lock (fcntl does not exist on Windows) and the scratch folders
default to poreseg.localrun.WORK (COCR_WORK) instead of /content. Training, scoring and results are unchanged.

v7 = v6 + --degrade real, decisions log v4 #57-#59: realistic degradation with blur,
and per-(part, factor, seed) noise jitter for training parts; cocr_real.py). With --degrade box it is v6 unchanged.
v6 = v5 + bookkeeping for the seed check, decisions log v3 #49: --prep_only builds the degraded
inputs and exits; --results_name gives each side-by-side process its own results file; the shared noise record is
updated under a file lock. Training, validation and scoring are unchanged from v5. v5 = v4 + --skip_unet for baseline-only runs, decisions log #25; v4, decisions log #24, Plan B: 4,000 steps; checkpoint and threshold chosen on the middle
--val_slices (300) slices of the validation sample; baseline sweep a = 0.05 ... 0.8. v3: as v2, with the scorer's sqrt(area) step made fast and numerically identical,
cocr_train3.py; v2, decisions log #21-#22: memory-safe patch sampler capped at --max_vox voxels
per pore, labels loaded per sample on demand; everything else as v1): the 2.5D U-Net one scale coarser, leave-one-sample-out, vs threshold and Otsu.

Usage (Colab, High-RAM + GPU; run one factor per call so each call stays under 2 hours on an A100):
  python run_cocr_train.py --factors 2
  python run_cocr_train.py --factors 4
  python run_cocr_train.py --factors 2 4 --report_only      # summary + go/no-go from saved rows

Fixed by the decisions log (#5-#10):
  labels      enclosed pores + truncated pores (cut by the field-of-view circle or a z-end), scored as
              two classes; only pores and predictions with their centroid in the core (60 um inside
              NIST's circle) count; Dice over the core.
  degradation block average by f (2 -> about 5 um, 4 -> about 10 um), then Gaussian noise so pore-free
              interior metal has the same std as in that sample's own 2.5 um scan (degrade.degrade).
  folds       leave one sample out: test = sample k, validation = the next sample in the list,
              train = the other three. Checkpoint and probability threshold chosen on validation.
  model       as TH1 week 2: 2.5D U-Net, 5-slice input, depth 4, base 32, Dice + focal, AdamW one-cycle.
  baselines   on the coarse scan, as an inspector would: non-metal = grey value < T inside the circle,
              mapped to the fine grid (nearest). 'tuned': T = pore median + a (metal median - pore median),
              a from --sweep, picked per fold on the four non-test samples (pooled objective, below).
              'otsu': Otsu on each sample's own coarse scan inside the circle. 'best_baseline': whichever of
              the two scores higher on the four non-test samples (never chosen on the test sample).
  objective   (U-Net threshold, tuned a, best baseline) cocr_train.objective: harmonic mean of mean class
              recall (>=5 voxels), pore precision and voxel Dice, as TH1 week 2.
  go/no-go    per factor, pooled over the 5 folds, U-Net vs best_baseline:
              GO if enclosed-pore recall (>=5 voxels) >= baseline + 0.10, precision >= baseline - 0.05,
              Dice >= baseline - 0.05, and per-sample enclosed recall not below the baseline on at least
              4 of 5 samples (a sample with no enclosed pore >=5 voxels in its core counts as not below);
              BORDERLINE if enclosed recall > baseline and Dice >= baseline - 0.15; else NO-GO.
              Precision is strict against the labels above.

Before anything else it checks the new scorer on TH1: week 1's tuned threshold at 2x must give exactly
the recall, precision and sqrt(area) errors in outputs/baseline_summary.csv (--skip_th1 to skip).

Needs outputs_cocr/data/labels_s{n}.npz (week4_cocr_data_colab.ipynb) and the raw volumes
(/content/cocr_data/raw_s{n}.npy, or the zips in /content/cocr_zips or Drive data_cocr/zips).
Writes to --out (outputs_cocr/train): results.csv, summary.csv, report.txt, degrade_info.json,
logs/*.json, checkpoints/*.pt, pred/{method}_f{f}_s{n}.npz (test masks, packed, for Aim 2).
Finished (method, factor, fold) rows are skipped on restart.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from skimage.filters import threshold_otsu

from poreseg import cnn, cocr, degrade
from poreseg import cocr_real
from poreseg import localrun as LR
from poreseg import cocr_train3 as ct
import gc
from collections import OrderedDict
from poreseg.model import DiceFocalLoss, UNet25D

ap = argparse.ArgumentParser()
ap.add_argument("--data_out", default="outputs_cocr/data")
ap.add_argument("--out", default="outputs_cocr/train")
ap.add_argument("--work", default=LR.path("cocr_work"))
ap.add_argument("--raw_dir", default=LR.path("cocr_data"))
ap.add_argument("--zips", nargs="+", default=[LR.path("cocr_zips"), "data_cocr/zips"])
ap.add_argument("--samples", type=int, nargs="+", default=list(cocr.SAMPLE_IDS))
ap.add_argument("--factors", type=int, nargs="+", default=[2, 4])
ap.add_argument("--folds", type=int, nargs="+", default=None, help="fold = index of the test sample in --samples")
ap.add_argument("--iters", type=int, default=4000)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--patch", type=int, default=128)
ap.add_argument("--k", type=int, default=2)
ap.add_argument("--base", type=int, default=32)
ap.add_argument("--depth", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--p_pore", type=float, default=0.5)
ap.add_argument("--eval_every", type=int, default=2000)
ap.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7])
ap.add_argument("--sweep", type=float, nargs="+", default=[0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
ap.add_argument("--val_slices", type=int, default=300, help="validate on this many middle slices of the validation sample (0 = all)")
ap.add_argument("--min_vox", type=int, default=1, help="size cut on predicted pores (1 = none, as week 2)")
ap.add_argument("--run", default="unet")
ap.add_argument("--max_vox", type=int, default=20000, help="voxels kept per pore for patch centres")
ap.add_argument("--report_only", action="store_true")
ap.add_argument("--skip_unet", action="store_true", help="score the baselines only (no U-Net training)")
ap.add_argument("--skip_th1", action="store_true")
ap.add_argument("--th1_out", default="outputs")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--degrade", choices=["box", "real"], default="box", help="decisions log v4 #57")
ap.add_argument("--no_baseline", action="store_true", help="do not score the threshold baselines in this process")
ap.add_argument("--sweep_baseline", action="store_true", help="use the union of both baseline sweeps (a=-0.3..0.8)")
ap.add_argument("--prep_only", action="store_true", help="build the degraded inputs for --factors, then exit")
ap.add_argument("--prep_samples", type=int, nargs="+", default=None, help="with --prep_only: only these samples")
ap.add_argument("--results_name", default="results.csv", help="results file inside --out (e.g. results_f4.csv)")
ap.add_argument("--arch", choices=["unet25d", "resnet50"], default="unet25d")
ap.add_argument("--pretrained", choices=["none", "imagenet", "radimagenet"], default="none")
ap.add_argument("--pretrained_dir", default=LR.path("pretrained"))
ap.add_argument("--enc_lr_mult", type=float, default=0.1, help="resnet50: encoder learning rate = --lr x this")
ap.add_argument("--norm", choices=["percentile", "noise"], default="percentile", help="realistic input normalisation (#137)")
ap.add_argument("--scanner_aug", type=float, default=0.0, help="probability of the random-scanner augmentation (#162)")
ap.add_argument("--aug_blur_max", type=float, default=0.5, help="blur sigma up to this x factor (native voxels)")
ap.add_argument("--aug_grain", type=float, nargs=2, default=[0.5, 2.0], help="noise grain sigma range x factor")
ap.add_argument("--aug_amp_max", type=float, default=1.0, help="added noise up to this x the metal noise")
args = ap.parse_args()
if args.scanner_aug > 0 and args.norm != "noise":
    raise SystemExit("--scanner_aug is defined for --norm noise only (it re-normalises in option A units)")
if args.norm == "noise":
    if args.degrade != "real":
        raise SystemExit("--norm noise is defined for --degrade real only")
    from poreseg import cocr_norm
    MAKE_X = lambda d, s, scale, circ, dst: cocr_norm.make_x_noise(d, s, scale, circ, dst)   # returns (M, S, add)
else:
    MAKE_X = lambda d, s, scale, circ, dst: cocr_real.make_x(d, s, scale, circ, dst)       # returns (lo, hi, add)
if args.sweep_baseline:
    args.sweep = sorted(set(args.sweep) | {-0.3, -0.2, -0.1, 0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3})
for d in ("logs", "checkpoints", "pred"):
    os.makedirs(f"{args.out}/{d}", exist_ok=True)
os.makedirs(args.work, exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
lines = []
P = lambda s="": (print(s, flush=True), lines.append(s))
CL = ("enclosed", "truncated")
SAMPLES = list(args.samples)
NS = len(SAMPLES)
res_path = f"{args.out}/{args.results_name}"
SUF = args.results_name[len("results"):-len(".csv")]   # "" for results.csv, "_f4" for results_f4.csv


def append_result(row):
    """Baseline and U-Net rows have different extra columns, so the (small) file is rewritten whole."""
    new = pd.DataFrame([row])
    if os.path.exists(res_path):
        new = pd.concat([pd.read_csv(res_path), new], ignore_index=True)
    new.to_csv(res_path, index=False)


# ---------------------------------------------------------------- 0. TH1 check of the new scorer
if not args.skip_th1 and not args.report_only:
    from poreseg import baselines, labels
    L = np.load(f"{args.th1_out}/labels.npz")
    pores_t, solid_t = L["pores"], L["solid"]
    gl, gr = labels.pore_table(pores_t, solid_t)
    for r in gr:
        r["cls"] = "internal" if r["internal"] else "near_surface"
    FJ = json.load(open(f"{args.th1_out}/folds.json"))
    br = pd.read_csv(f"{args.th1_out}/baseline_results.csv")
    bs = pd.read_csv(f"{args.th1_out}/baseline_summary.csv")
    vol = np.load(f"{args.th1_out}/degraded_f2.npy")
    sc = ct.Scorer(gl, gr, solid_t, 1.0001, classes=("internal", "near_surface"))
    cache, sc_rows = {}, []
    for fd in FJ["folds"]:
        T = float(br[(br.method == "tuned") & (br.factor == 2) & (br.fold == fd["fold"])]["T"].iloc[0])
        if T not in cache:
            cache[T] = sc.prepare(degrade.to_fine(baselines.threshold_pores(vol, T), 2, pores_t.shape, order=0))
        sc_rows.append(sc.score(cache[T], fd["test"]))
    want = bs[(bs.factor == 2) & (bs.method == "tuned")].iloc[0]
    got = pd.DataFrame(sc_rows)
    checks = {}
    for k in ("internal_ge5", "internal_ge27", "near_surface_ge5", "near_surface_ge27"):
        checks[k + "_recall_pooled"] = (got[k + "_detected"].sum() / max(got[k + "_n"].sum(), 1), want[k + "_recall_pooled"])
        checks[k + "_sqrtA_err_med_um"] = (got[k + "_sqrtA_err_med_um"].median(), want[k + "_sqrtA_err_med_um"])
    checks["precision_pooled"] = (got.pred_matched.sum() / max(got.pred_pores.sum(), 1), want.precision_pooled)
    checks["dice_mean"] = (got.dice.mean(), want.dice_mean)
    bad = {k: v for k, v in checks.items() if not (np.isclose(v[0], v[1], atol=1e-9) or (np.isnan(v[0]) and np.isnan(v[1])))}
    P("=" * 100)
    P("TH1 CHECK of the new scorer (week 1 tuned threshold, 2x, 5 folds): "
      f"near-surface recall {checks['near_surface_ge5_recall_pooled'][0]:.3f} (week 1 {want.near_surface_ge5_recall_pooled:.3f}), "
      f"internal {checks['internal_ge5_recall_pooled'][0]:.3f} ({want.internal_ge5_recall_pooled:.3f}), "
      f"precision {checks['precision_pooled'][0]:.3f} ({want.precision_pooled:.3f}), Dice {checks['dice_mean'][0]:.3f} "
      f"({want.dice_mean:.3f}) -> {'PASS' if not bad else 'FAIL ' + str(bad)}")
    if bad:
        raise SystemExit("TH1 reproduction failed: do not trust the new scorer")
    del L, pores_t, solid_t, gl, gr, vol, cache


# ---------------------------------------------------------------- per-sample data
def get_raw(s):
    p = f"{args.raw_dir}/raw_s{s}.npy"
    if os.path.exists(p):
        return np.load(p, mmap_mode="r")
    for z in args.zips:
        q = f"{z}/{cocr.zip_names(s)[0]}"
        if os.path.exists(q):
            log(f"sample {s}: reading raw from {q}")
            raw = cocr.load_stack(q, log)
            os.makedirs(args.raw_dir, exist_ok=True)
            np.save(p, raw)
            return raw
    raise FileNotFoundError(f"no raw volume for sample {s}: run week4_cocr_data_colab.ipynb first")


GREY = {s: json.load(open(f"{args.data_out}/summary_s{s}.json")) for s in SAMPLES}
for s in SAMPLES:
    g = GREY[s]
    log(f"sample {s}: {g['Z']} x {g['H']} x {g['W']}, voxel {g['voxel_um']} um; core pores >=5 vox: "
        f"{g['n_enclosed_core_ge5']} enclosed, {g['n_truncated_core_ge5']} truncated")


class LazyData:
    """Per-sample labels, scoring tables and masks, loaded on demand; at most `n` samples kept in memory
    (each holds a 10^9-voxel int32 label volume, about 6 GB in all)."""

    def __init__(self, n=2):
        self.cache, self.n = OrderedDict(), n

    def __getitem__(self, s):
        if s in self.cache:
            self.cache.move_to_end(s)
            return self.cache[s]
        while len(self.cache) >= self.n:
            self.cache.popitem(last=False)
            gc.collect()
        solid, pores, trunc, vox = ct.load_labels(f"{args.data_out}/labels_s{s}.npz")
        gl, gr = ct.gt_for_sample(solid, pores, trunc, s, vox)
        circ = cocr.circle_mask(s, solid.shape[1:])
        core = cocr.circle_mask(s, solid.shape[1:], cocr.guard_px(s))
        self.cache[s] = dict(solid=solid, pores=pores, trunc=trunc, vox=vox, gl=gl, gr=gr, circ=circ, core=core,
                             scorer=ct.Scorer(gl, gr, solid, vox, CL, circle=s, core2d=core))
        return self.cache[s]


DATA = LazyData()


def train_loader(s, f):
    """(x memmap, target, class volume) for a training sample, without its scoring tables."""
    def load():
        _, x = inputs(s, f)
        if args.degrade == "real":
            scale = cocr_real.jitter_scale(args.seed, f, s)
            pj = f"{args.work}/f{f}/x_s{s}_seed{args.seed}.npy"
            if not os.path.exists(pj):
                lo, hi, add = MAKE_X(f"{args.work}/f{f}", s, scale, cocr.circle_mask(s, x.shape[1:]), pj)
                log(f"training input s{s} f{f} seed {args.seed}: noise scale {scale:.3f} (added sigma {add:.1f})")
            x = np.load(pj, mmap_mode="r")
        _, pores, trunc, _ = ct.load_labels(f"{args.data_out}/labels_s{s}.npz")
        return x, pores | trunc, ct.class_volume(pores, trunc)
    return load

# noise record lives next to the cached inputs (shared by the smoke test and the main runs), copied to --out
dinfo_path = f"{args.work}/degrade_info.json"
DINFO = json.load(open(dinfo_path)) if os.path.exists(dinfo_path) else {}
if DINFO and not args.prep_only and not os.path.exists(f"{args.out}/degrade_info.json"):
    json.dump(DINFO, open(f"{args.out}/degrade_info.json", "w"), indent=1, default=float)


def inputs(s, f):
    """(coarse float32, network input float16 memmap) for sample s at factor f, cached on local disk."""
    d = f"{args.work}/f{f}"
    os.makedirs(d, exist_ok=True)
    pc, px = f"{d}/coarse_s{s}.npy", f"{d}/x_s{s}.npy"
    D = DATA[s] if not (os.path.exists(pc) and os.path.exists(px)) else None
    if args.degrade == "real" and not (os.path.exists(pc) and os.path.exists(px)):
        raw = np.asarray(get_raw(s))
        info = cocr_real.build_parts(raw, D["solid"], D["pores"] | D["trunc"], f, s, d, D["solid"].shape, log=log)
        del raw
        lo, hi, add = MAKE_X(d, s, 1.0, D["circ"], px)
        np.save(pc, cocr_real.make_coarse(d, s, 1.0))
        if args.norm == "noise":   # lo, hi are the metal peak M and noise S of the noise-based rule
            info.update(norm="noise", norm_metal=lo, norm_sigma=hi, noise_scale=1.0, sigma_added=add)
        else:
            info.update(norm_lo=lo, norm_hi=hi, noise_scale=1.0, sigma_added=add)
        with LR.file_lock(dinfo_path + ".lock"):
            if os.path.exists(dinfo_path):
                DINFO.update(json.load(open(dinfo_path)))
            DINFO[f"f{f}_s{s}"] = info
            json.dump(DINFO, open(dinfo_path, "w"), indent=1, default=float)
    if not (os.path.exists(pc) and os.path.exists(px)):
        raw = np.asarray(get_raw(s))
        coarse, info = degrade.degrade(raw, f, solid=D["solid"], pores=D["pores"] | D["trunc"],
                                       noise="restore", seed=1000 * f + s)
        del raw
        x, (lo, hi) = ct.make_input(coarse, f, D["solid"].shape, D["circ"])
        np.save(pc, coarse); np.save(px, x)
        info.update(norm_lo=lo, norm_hi=hi)
        with LR.file_lock(dinfo_path + ".lock"):   # several processes may build inputs side by side
            if os.path.exists(dinfo_path):
                DINFO.update(json.load(open(dinfo_path)))
            DINFO[f"f{f}_s{s}"] = info
            json.dump(DINFO, open(dinfo_path, "w"), indent=1, default=float)
        if not args.prep_only:
            json.dump(DINFO, open(f"{args.out}/degrade_info.json", "w"), indent=1, default=float)
        log(f"sample {s} f{f}: coarse {coarse.shape}, noise {json.dumps({k: round(v, 1) for k, v in info.items() if isinstance(v, float)})}")
        del coarse, x
    return np.load(pc, mmap_mode="r"), np.load(px, mmap_mode="r")


def fine_mask(coarse_bool, f, s):
    D = DATA[s]
    m = degrade.to_fine(coarse_bool, f, D["solid"].shape, order=0)
    m &= D["circ"][None]
    return ct.size_cut(m, args.min_vox)


def fold_samples(k):
    return SAMPLES[k], SAMPLES[(k + 1) % NS], [SAMPLES[j] for j in range(NS) if j not in (k, (k + 1) % NS)]


def save_mask(name, mask):
    np.savez_compressed(f"{args.out}/pred/{name}.npz", mask=cocr.pack(mask), width=mask.shape[-1])


if args.prep_only:
    for f in args.factors:
        for s in (args.prep_samples or SAMPLES):
            inputs(s, f)
            log(f"prep: sample {s} f{f} ready")
    raise SystemExit(0)

# ---------------------------------------------------------------- main loop
done = set()
if os.path.exists(res_path):
    prev = pd.read_csv(res_path)
    done = set(zip(prev.method, prev.factor, prev.fold))
folds = [k for k in range(NS) if args.folds is None or k in args.folds]

for f in ([] if args.report_only else args.factors):
    # ---------------- baselines: every sample x threshold scored once, then tuned per fold
    need_base = (not args.no_baseline) and any((m, f, k) not in done for k in folds for m in ("tuned", "otsu", "best_baseline"))
    if need_base:
        B = {}  # (s, name) -> (score dict, T)
        for s in SAMPLES:
            coarse, _ = inputs(s, f)
            g = GREY[s]
            cc = ct.coarse_circle(DATA[s]["circ"], f, coarse.shape[1:])
            vals = np.asarray(coarse[::2])[:, cc[:, :]][::7]
            T_otsu = float(threshold_otsu(vals))
            Ts = {f"a{a:.2f}": g["pore_median"] + a * (g["metal_median"] - g["pore_median"]) for a in args.sweep}
            Ts["otsu"] = T_otsu
            for name, T in Ts.items():
                m = fine_mask(np.asarray(coarse) < T, f, s)
                sc = DATA[s]["scorer"]
                B[s, name] = (sc.score(sc.prepare(m)), T)
            log(f"f{f} sample {s}: baselines scored (Otsu T {T_otsu:.0f}; sweep T {min(Ts.values()):.0f}-{max(Ts.values()):.0f})")
        for k in folds:
            test, val, train = fold_samples(k)
            rest = [s for s in SAMPLES if s != test]
            best_a = max(args.sweep, key=lambda a: (ct.objective(ct.pooled([B[s, f'a{a:.2f}'][0] for s in rest])), -a))
            o_t = ct.objective(ct.pooled([B[s, f"a{best_a:.2f}"][0] for s in rest]))
            o_o = ct.objective(ct.pooled([B[s, "otsu"][0] for s in rest]))
            choice = f"a{best_a:.2f}" if o_t >= o_o else "otsu"
            for method, key in (("tuned", f"a{best_a:.2f}"), ("otsu", "otsu"), ("best_baseline", choice)):
                if (method, f, k) in done:
                    continue
                r = dict(B[test, key][0])
                r.update(method=method, factor=f, fold=k, test_sample=test, val_sample=val, T=B[test, key][1],
                         choice=key, obj_nontest=o_t if key != "otsu" else o_o, block=str(r["block"]))
                append_result(r)
            if ("best_baseline", f, k) not in done:
                coarse, _ = inputs(test, f)
                save_mask(f"best_baseline_f{f}_s{test}", fine_mask(np.asarray(coarse) < B[test, choice][1], f, test))
            log(f"f{f} fold {k} (test sample {test}): tuned a={best_a:.2f} (obj {o_t:.3f}), otsu (obj {o_o:.3f}) -> best = {choice}")
        del B

    # ---------------- U-Net
    for k in ([] if args.skip_unet else folds):
        if (args.run, f, k) in done:
            continue
        test, val, train = fold_samples(k)
        tag = f"{args.run}_f{f}_fold{k}"
        torch.manual_seed(args.seed + 100 * f + k)
        sampler = ct.MultiSampler2([train_loader(s, f) for s in train], k=args.k, patch=args.patch,
                                   p_pore=args.p_pore, seed=args.seed + k, max_vox=args.max_vox)
        log(f"{tag}: test {test}, val {val}, train {train}; training pores {sampler.counts()}")
        _, x_val = inputs(val, f)
        dev = args.device
        from poreseg import model_bb
        model = model_bb.build(args).to(dev)
        if args.arch == "resnet50":
            lrs = [args.lr * args.enc_lr_mult, args.lr]
            opt = torch.optim.AdamW([dict(params=list(model.encoder_parameters()), lr=lrs[0]),
                                     dict(params=list(model.decoder_parameters()), lr=lrs[1])], weight_decay=1e-4)
            log(f"{tag}: resnet50 U-Net, pretrained {args.pretrained}; lr encoder {lrs[0]:g}, decoder {lrs[1]:g}")
        else:
            lrs = args.lr
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lrs, total_steps=args.iters, pct_start=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=dev.startswith("cuda"))
        crit = DiceFocalLoss()
        ckpt = f"{args.out}/checkpoints/{tag}.pt"
        best = dict(obj=-1.0)
        curve, run_loss = [], []
        t_run = time.time()

        def predict(x, s):
            # whole 1010 x 984 slices: batch 4 keeps a T4 under 16 GB
            return cnn.predict_block(model, x, 0, x.shape[0], k=args.k, device=dev, batch=4)

        def evaluate(it):
            Zv = x_val.shape[0]
            a = max(0, Zv // 2 - args.val_slices // 2) if args.val_slices else 0
            b = min(Zv, a + args.val_slices) if args.val_slices else Zv
            prob = cnn.predict_block(model, x_val, a, b, k=args.k, device=dev, batch=4)
            sc = DATA[val]["scorer"]
            scores = {}
            for t in args.thresholds:
                m = np.zeros(x_val.shape, bool)
                m[a:b] = (prob >= t) & DATA[val]["circ"][None]
                m = ct.size_cut(m, args.min_vox)
                s_ = sc.score(sc.prepare(m), (a, b))  # pores and predictions with centroid in the slab
                scores[t] = (ct.objective(s_), s_)
            t_best = max(scores, key=lambda t: scores[t][0])
            o, s_ = scores[t_best]
            curve.append(dict(it=it, loss=float(np.mean(run_loss[-200:])) if run_loss else None, val_obj=o, thr=t_best,
                              val_enc=s_["enclosed_ge5_recall"], val_trunc=s_["truncated_ge5_recall"],
                              val_prec=s_["precision"], val_dice=s_["dice"]))
            log(f"{tag} it {it:5d} loss {curve[-1]['loss'] or 0:.4f} | val {o:.3f} @thr {t_best} (enclosed "
                f"{s_['enclosed_ge5_recall']:.2f}, truncated {s_['truncated_ge5_recall']:.2f}, prec {s_['precision']:.2f}, "
                f"dice {s_['dice']:.2f})")
            if o > best["obj"]:
                best.update(obj=o, it=it, thr=t_best)
                torch.save(dict(model=model.state_dict(), args=vars(args), it=it, thr=t_best, factor=f, fold=k,
                                test=test, val=val, train=train, run=args.run), ckpt)
            model.train()

        model.train()
        if args.scanner_aug > 0:
            from poreseg import cocr_scanaug
            aug_gen = torch.Generator().manual_seed(args.seed * 7 + 100 * f + k + 162)
            log(f"{tag}: scanner augmentation p={args.scanner_aug}, blur <= {args.aug_blur_max} f, grain "
                f"{args.aug_grain[0]}-{args.aug_grain[1]} f, added noise <= {args.aug_amp_max} x metal noise")
        for it in range(1, args.iters + 1):
            X, Y = sampler.batch(args.batch)
            X, Y = X.to(dev, non_blocking=True), Y.to(dev, non_blocking=True)
            if args.scanner_aug > 0:
                X, _ = cocr_scanaug.scanner_aug(X, Y, f, aug_gen, p=args.scanner_aug, blur_max=args.aug_blur_max,
                                                grain_lo=args.aug_grain[0], grain_hi=args.aug_grain[1],
                                                amp_max=args.aug_amp_max)
            with torch.autocast("cuda", enabled=dev.startswith("cuda")):
                logits = model(X)
            loss, _ = crit(logits, Y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            run_loss.append(float(loss))
            if it % args.eval_every == 0 or it == args.iters:
                evaluate(it)
        del sampler
        gc.collect()
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        _, x_test = inputs(test, f)
        prob = predict(x_test, test)
        mask = ct.size_cut((prob >= best["thr"]) & DATA[test]["circ"][None], args.min_vox)
        del prob
        sc = DATA[test]["scorer"]
        r = sc.score(sc.prepare(mask))
        r.update(method=args.run, factor=f, fold=k, test_sample=test, val_sample=val, T=best["thr"],
                 best_iter=best["it"], val_obj=best["obj"], minutes=(time.time() - t_run) / 60, block=str(r["block"]))
        append_result(r)
        save_mask(f"{args.run}_f{f}_s{test}", mask)
        json.dump(dict(curve=curve, best=best), open(f"{args.out}/logs/{tag}.json", "w"), indent=1, default=float)
        log(f"{tag} TEST sample {test}: enclosed {r['enclosed_ge5_detected']}/{r['enclosed_ge5_n']}, truncated "
            f"{r['truncated_ge5_detected']}/{r['truncated_ge5_n']}, precision {r['precision']:.2f}, dice {r['dice']:.3f} "
            f"({r['minutes']:.1f} min)")
        del model, opt, mask
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- summary and go/no-go
def summarize(df):
    rows = []
    for (f, m), g in df.groupby(["factor", "method"]):
        r = dict(factor=f, method=m, folds=len(g))
        for c in CL:
            for mv in (5, 27):
                k = f"{c}_ge{mv}"
                r[k + "_recall_pooled"] = g[k + "_detected"].sum() / max(g[k + "_n"].sum(), 1)
                r[k + "_n"] = int(g[k + "_n"].sum())
                r[k + "_sqrtA_err_med_um"] = g[k + "_sqrtA_err_med_um"].median()
        r["precision_pooled"] = g.pred_matched.sum() / max(g.pred_pores.sum(), 1)
        r["pred_pores"], r["unmatched_total"] = int(g.pred_pores.sum()), int(g.unmatched.sum())
        r["dice_mean"] = g.dice.mean()
        r["porosity_pred_mean"], r["porosity_gt_mean"] = g.porosity_pred.mean(), g.porosity_gt.mean()
        rows.append(r)
    return pd.DataFrame(rows)


df = pd.read_csv(res_path)
S = summarize(df)
S.to_csv(f"{args.out}/summary{SUF}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
P("=" * 100)
P("AIM 1 on CoCr: leave-one-sample-out, pooled over folds (core only; enclosed = go/no-go class)")
show = ["factor", "method", "folds", "enclosed_ge5_recall_pooled", "enclosed_ge5_n", "enclosed_ge27_recall_pooled",
        "truncated_ge5_recall_pooled", "truncated_ge5_n", "precision_pooled", "unmatched_total", "dice_mean",
        "enclosed_ge5_sqrtA_err_med_um"]
P(S[show].round(3).to_string(index=False))
P("\nPer sample (test sample of each fold)")
P(df[["factor", "method", "fold", "test_sample", "T", "enclosed_ge5_detected", "enclosed_ge5_n", "truncated_ge5_detected",
      "truncated_ge5_n", "precision", "dice"]].sort_values(["factor", "fold", "method"]).round(3).to_string(index=False))
P("\nGo/no-go (decisions log #10, fixed before results): U-Net vs best_baseline; GO = enclosed recall +0.10, "
  "precision and Dice within 0.05, not worse on >= 4 of 5 samples")
for f in sorted(S.factor.unique()):
    c, b = S[(S.factor == f) & (S.method == args.run)], S[(S.factor == f) & (S.method == "best_baseline")]
    if c.empty or b.empty:
        P(f"  {f}x: not run"); continue
    c, b = c.iloc[0], b.iloc[0]
    if c.folds < NS or b.folds < NS:
        P(f"  {f}x: only {int(c.folds)}/{NS} U-Net folds and {int(b.folds)}/{NS} baseline folds done: no verdict yet")
        continue
    du = df[(df.factor == f) & (df.method == args.run)].set_index("fold")
    db = df[(df.factor == f) & (df.method == "best_baseline")].set_index("fold")
    not_worse = sum(1 for k in du.index if not (du.loc[k, "enclosed_ge5_n"] > 0 and
                                                du.loc[k, "enclosed_ge5_recall"] < db.loc[k, "enclosed_ge5_recall"]))
    nc, nb = c.enclosed_ge5_recall_pooled, b.enclosed_ge5_recall_pooled
    pc, pb, dc, db_ = c.precision_pooled, b.precision_pooled, c.dice_mean, b.dice_mean
    if nc >= nb + 0.10 and pc >= pb - 0.05 and dc >= db_ - 0.05 and not_worse >= 4:
        v = "GO"
    elif nc > nb and dc >= db_ - 0.15:
        v = "BORDERLINE"
    else:
        v = "NO-GO"
    P(f"  {f}x: enclosed recall {nc:.2f} vs {nb:.2f}; precision {pc:.2f} vs {pb:.2f}; Dice {dc:.2f} vs {db_:.2f}; "
      f"not worse on {not_worse}/{NS} samples -> {v}")
P("=" * 100)
open(f"{args.out}/report{SUF}.txt", "w").write("\n".join(lines) + "\n")
log("done")
