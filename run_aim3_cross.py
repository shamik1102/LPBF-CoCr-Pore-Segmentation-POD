"""Aim 3, Task 2: cross-alloy check, inference only (decisions log v3, #41-#47).

Does a U-Net trained on one alloy work on the other? The TH1 (Inconel 625) fold models are run on the CoCr scans and
the CoCr fold models on the TH1 scan. No retraining. Each model sees input at the physical voxel size it was trained
on and is scored against labels at the resolution it outputs, with the existing pore-level scorer.

Parts (run in this order by default; a failed check stops the run):
  check_th1    the new inference path must reproduce the saved TH1 in-domain row (cnn, 2x, fold 0); also records
               where air and metal sit in the TH1 models' normalised inputs (for the grey-matched variant).
  check_cocr   it must reproduce the saved CoCr Aim 1 row (U-Net, 4x, fold 2 = test sample 4).
  cocr_on_th1  CoCr models (2x: 5 um input, 4x: 10 um input, 2.5 um output) on the TH1 scan block-averaged by 5 / 10.
  th1_on_cocr  TH1 models (2x: 2 um input, 3x: 3 um input, 1 um output) on a centred 0.8 x 0.8 x 0.4 mm block of
               each CoCr scan, resampled to 2 / 3 um voxels. One process per sample, side by side.
  report       in-domain vs cross-alloy table and the verdict: "transfers" if enclosed-pore recall at matched
               precision is within 0.10 of the in-domain recall.
Variants: 'own' = the model's own normalisation rule on the new scan (main result); 'matched' = the new scan rescaled
so its air and metal levels sit where they did in the model's training inputs (helped case, not the verdict).

Run from the pipeline folder in Colab (GPU, High-RAM) after `python run_cocr_seeds.py --prep_only`:
  python run_aim3_cross.py
Writes outputs_aim3/cross/ (new folder). Changes no existing file.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

from poreseg import cnn, cocr, data, degrade, labels
from poreseg import cocr_train3 as ct
from poreseg.model import UNet25D

ap = argparse.ArgumentParser()
ap.add_argument("--parts", nargs="+", default=["check_th1", "check_cocr", "cocr_on_th1", "th1_on_cocr", "report"])
ap.add_argument("--th1_out", default="outputs")
ap.add_argument("--th1_data", default="data")
ap.add_argument("--cocr_data", default="outputs_cocr/data")
ap.add_argument("--cocr_train", default="outputs_cocr/train")
ap.add_argument("--raw_dir", default="/content/cocr_data")
ap.add_argument("--work", default="/content/cocr_work")
ap.add_argument("--out", default="outputs_aim3/cross")
ap.add_argument("--samples", type=int, nargs="+", default=list(cocr.SAMPLE_IDS))
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
ap.add_argument("--block_um", type=float, nargs=2, default=[400.0, 800.0], help="CoCr block: height, width (um)")
ap.add_argument("--parallel", type=int, default=5)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
DEV = args.device
CL = ("enclosed", "truncated")
KEEP = ["enclosed_ge5_n", "enclosed_ge5_detected", "enclosed_ge1_n", "enclosed_ge1_detected", "enclosed_ge27_n",
        "enclosed_ge27_detected", "pred_pores", "pred_matched", "precision", "dice", "porosity_gt", "porosity_pred",
        "enclosed_ge5_sqrtA_err_med_um"]


def load_model(path):
    st = torch.load(path, map_location=DEV, weights_only=False)
    a = st["args"]
    m = UNet25D(in_ch=2 * a["k"] + 1, base=a["base"], depth=a["depth"]).to(DEV)
    m.load_state_dict(st["model"])
    return m, st


def norm(x, lo, hi):
    out = np.empty(x.shape, np.float16)
    for z0 in range(0, x.shape[0], 64):
        out[z0:z0 + 64] = ((np.asarray(x[z0:z0 + 64], np.float32) - lo) / (hi - lo) * 2 - 1).clip(-3, 3)
    return out


def two_point(air, metal, n_air, n_metal):
    """lo, hi such that (air, metal) land on the normalised values (n_air, n_metal)."""
    span = 2.0 * (metal - air) / (n_metal - n_air)
    lo = air - (n_air + 1.0) / 2.0 * span
    return float(lo), float(lo + span)


def sweep(prob, mask_and, scorer, own_thr, base):
    """Score prob at every threshold (and the checkpoint's own). Returns a list of result rows."""
    rows = []
    for t in sorted(set(args.thresholds) | {float(own_thr)}):
        m = prob >= t
        if mask_and is not None:
            m &= mask_and
        s = scorer.score(scorer.prepare(m))
        r = dict(base, thr=float(t), own=bool(abs(t - own_thr) < 1e-9))
        r.update({k: s[k] for k in KEEP})
        rows.append(r)
    return rows


# ================================================================ check_th1
def part_check_th1():
    L = np.load(f"{args.th1_out}/labels.npz")
    pores, solid = L["pores"], L["solid"]
    shape = pores.shape
    gl, gr = labels.pore_table(pores, solid)
    fd = [f for f in json.load(open(f"{args.th1_out}/folds.json"))["folds"] if f["fold"] == 0][0]
    want = pd.read_csv(f"{args.th1_out}/cnn_results.csv")
    want = want[(want.method == "cnn") & (want.factor == 2) & (want.fold == 0)].iloc[0]
    ref = {}
    for f in (2, 3):
        coarse = np.load(f"{args.th1_out}/degraded_f{f}.npy")
        x = cnn.make_input(coarse, f, shape)
        spec = cnn.specimen_mask(coarse, f, shape)
        metal = ndi.binary_erosion(solid, iterations=3)
        air = ~ndi.binary_dilation(spec, iterations=3)
        ref[f] = dict(n_metal=float(np.median(x[metal].astype(np.float32))),
                      n_air=float(np.median(x[air].astype(np.float32))) if air.any() else None,
                      air_fraction=float(air.mean()), specimen_fraction=float(spec.mean()))
        log(f"TH1 {f}x input: metal sits at {ref[f]['n_metal']:.3f}, air at {ref[f]['n_air']}, air fraction {ref[f]['air_fraction']:.3f}")
        if f == 2:
            model, st = load_model(f"{args.th1_out}/checkpoints/cnn_f2_fold0.pt")
            bs = cnn.BlockScorer(gl, gr, solid, fd["test"])
            prob = cnn.predict_block(model, x, bs.c0, bs.c1, k=st["args"]["k"], device=DEV)
            got = bs.score((prob >= st["thr"]) & spec[bs.c0:bs.c1])
    json.dump(ref, open(f"{args.out}/th1_ref.json", "w"), indent=1)
    keys = ["internal_ge5_detected", "internal_ge5_n", "near_surface_ge5_detected", "near_surface_ge5_n", "pred_pores", "pred_matched"]
    ok = all(abs(got[k] - want[k]) <= 0.01 * max(want[k], 1e-9) for k in keys) and abs(got["dice"] - want["dice"]) <= 0.002
    msg = ("CHECK (a) TH1 in-domain row, cnn 2x fold 0: " + ", ".join(f"{k} {got[k]} (saved {int(want[k])})" for k in keys)
           + f", dice {got['dice']:.4f} (saved {want['dice']:.4f}), threshold {st['thr']} -> {'PASS' if ok else 'FAIL'}")
    log(msg)
    json.dump(dict(ok=bool(ok), msg=msg), open(f"{args.out}/check_th1.json", "w"), indent=1)
    if not ok:
        raise SystemExit("check (a) failed: the new inference path does not reproduce the saved TH1 row")


# ================================================================ check_cocr
def part_check_cocr(s=4, f=4, k=2):
    solid, pores, trunc, vox = ct.load_labels(f"{args.cocr_data}/labels_s{s}.npz")
    gl, gr = ct.gt_for_sample(solid, pores, trunc, s, vox)
    circ = cocr.circle_mask(s, solid.shape[1:])
    core = cocr.circle_mask(s, solid.shape[1:], cocr.guard_px(s))
    scorer = ct.Scorer(gl, gr, solid, vox, CL, circle=s, core2d=core)
    x = np.load(f"{args.work}/f{f}/x_s{s}.npy", mmap_mode="r")
    model, st = load_model(f"{args.cocr_train}/checkpoints/unet_f{f}_fold{k}.pt")
    assert st["test"] == s, st["test"]
    prob = cnn.predict_block(model, x, 0, x.shape[0], k=st["args"]["k"], device=DEV, batch=4)
    got = scorer.score(scorer.prepare((prob >= st["thr"]) & circ[None]))
    R = pd.read_csv(f"{args.cocr_train}/results.csv")
    want = R[(R.method == "unet") & (R.factor == f) & (R.fold == k)].iloc[0]
    keys = ["enclosed_ge5_detected", "enclosed_ge5_n", "truncated_ge5_detected", "pred_pores", "pred_matched"]
    ok = all(abs(got[q] - want[q]) <= 0.01 * max(want[q], 1e-9) for q in keys) and abs(got["dice"] - want["dice"]) <= 0.002
    msg = (f"CHECK (b) CoCr Aim 1 row, U-Net {f}x sample {s}: " + ", ".join(f"{q} {got[q]} (saved {int(want[q])})" for q in keys)
           + f", precision {got['precision']:.4f} (saved {want['precision']:.4f}), dice {got['dice']:.4f} "
             f"(saved {want['dice']:.4f}) -> {'PASS' if ok else 'FAIL'}")
    log(msg)
    json.dump(dict(ok=bool(ok), msg=msg), open(f"{args.out}/check_cocr.json", "w"), indent=1)
    if not ok:
        raise SystemExit("check (b) failed: the new inference path does not reproduce the saved CoCr row")


# ================================================================ CoCr models on the TH1 scan
def cocr_levels(f, train):
    """Mean normalised pore (air) and metal level of a CoCr fold model's training inputs."""
    di = {}
    for p in (f"{args.work}/degrade_info.json", f"{args.cocr_train}/degrade_info.json"):   # the saved record wins
        if os.path.exists(p):
            di.update(json.load(open(p)))
    a, m = [], []
    for s in train:
        g = json.load(open(f"{args.cocr_data}/summary_s{s}.json"))
        lo, hi = di[f"f{f}_s{s}"]["norm_lo"], di[f"f{f}_s{s}"]["norm_hi"]
        a.append((g["pore_median"] - lo) / (hi - lo) * 2 - 1)
        m.append((g["metal_median"] - lo) / (hi - lo) * 2 - 1)
    return float(np.mean(a)), float(np.mean(m))


def majority_25(mask):
    """1 um bool mask -> fraction of each 2.5 um voxel that is True (via a 0.5 um grid, block of 5)."""
    up = np.repeat(np.repeat(np.repeat(mask, 2, 0), 2, 1), 2, 2)
    pads = [(0, (-n) % 5) for n in up.shape]
    up = np.pad(up, pads)
    return up.reshape(up.shape[0] // 5, 5, up.shape[1] // 5, 5, up.shape[2] // 5, 5).mean((1, 3, 5), dtype=np.float32)


def fit_shape(a, shape, fill=0):
    out = np.full(shape, fill, a.dtype)
    sl = tuple(slice(0, min(n, m)) for n, m in zip(a.shape, shape))
    out[sl] = a[sl]
    return out


def part_cocr_on_th1():
    raw = np.asarray(data.load(args.th1_data)[0][data.LABEL_SLICE])
    L = np.load(f"{args.th1_out}/labels.npz")
    pores, solid = L["pores"], L["solid"]
    n1 = [r for r in labels.pore_table(pores, solid)[1] if r["voxels"] >= 5]
    rows, info = [], dict(th1_pores_ge5_at_1um=len(n1))
    fp, fs = majority_25(pores), majority_25(solid)
    for f, F in ((2, 5), (4, 10)):
        coarse, dinfo = degrade.degrade(raw, F, solid=solid, pores=pores, noise="restore", seed=F)
        fshape = tuple(f * n for n in coarse.shape)
        xf = degrade.to_fine(coarse, f, fshape, order=1)
        spec = cnn.specimen_mask(coarse, f, fshape, dilate=1)
        p25 = fit_shape(fp, fshape) >= 0.5
        s25 = fit_shape(fs, fshape) >= 0.5
        gl, gr = cocr.pore_table(p25, s25, 2.5)
        for r in gr:
            r["cls"] = "enclosed"
        scorer = ct.Scorer(gl, gr, s25, 2.5, CL)
        n5 = sum(r["voxels"] >= 5 for r in gr)
        info[f"f{f}"] = dict(block=F, coarse_shape=list(coarse.shape), grid_shape=list(fshape), noise=dinfo,
                             pores_at_2p5um=len(gr), pores_ge5_at_2p5um=n5, pore_voxels_2p5um=int(p25.sum()),
                             specimen_fraction=float(spec.mean()))
        log(f"TH1 at {F} um -> 2.5 um grid {fshape}: {len(gr)} pores survive the majority rule, {n5} of 5+ voxels "
            f"(TH1 has {len(n1)} pores of 5+ voxels at 1 um)")
        lo_own, hi_own = (float(v) for v in np.percentile(xf[::2, ::2, ::2][spec[::2, ::2, ::2]], [2, 98]))
        metal_med = float(np.median(xf[ndi.binary_erosion(s25, iterations=2)]))
        air = ~ndi.binary_dilation(spec, iterations=2)
        air_med = float(np.median(xf[air])) if air.any() else None
        info[f"f{f}"].update(lo_own=lo_own, hi_own=hi_own, th1_metal=metal_med, th1_air=air_med)
        for k in args.folds:
            model, st = load_model(f"{args.cocr_train}/checkpoints/unet_f{f}_fold{k}.pt")
            n_air, n_metal = cocr_levels(f, st["train"])
            variants = [("own", (lo_own, hi_own))]
            if air_med is not None:
                variants.append(("matched", two_point(air_med, metal_med, n_air, n_metal)))
            for variant, (lo, hi) in variants:
                x = norm(xf, lo, hi)
                prob = cnn.predict_block(model, x, 0, x.shape[0], k=st["args"]["k"], device=DEV, batch=8)
                rows += sweep(prob, spec, scorer, st["thr"],
                              dict(direction="cocr_on_th1", model_factor=f, fold=k, variant=variant, sample="TH1", lo=lo, hi=hi))
            log(f"CoCr {f}x fold {k} on TH1 done")
            del model
    pd.DataFrame(rows).to_csv(f"{args.out}/rows_cocr_on_th1.csv", index=False)
    json.dump(info, open(f"{args.out}/cocr_on_th1_info.json", "w"), indent=1, default=float)


# ================================================================ TH1 models on a CoCr block
def resample_block(raw, vox, origin_um, n, step_um):
    """Linear interpolation of the native scan at the centres of an n = (nz, ny, nx) grid of step_um voxels whose
    corner is at origin_um (z, y, x, in um; native voxel i covers [i * vox, (i + 1) * vox))."""
    zc, yc, xc = [(o + (np.arange(m) + 0.5) * step_um) / vox - 0.5 for o, m in zip(origin_um, n)]
    z0, z1 = int(np.floor(zc.min())) - 1, int(np.ceil(zc.max())) + 2
    y0, y1 = int(np.floor(yc.min())) - 1, int(np.ceil(yc.max())) + 2
    x0, x1 = int(np.floor(xc.min())) - 1, int(np.ceil(xc.max())) + 2
    assert z0 >= 0 and y0 >= 0 and x0 >= 0 and z1 <= raw.shape[0] and y1 <= raw.shape[1] and x1 <= raw.shape[2]
    sub = np.asarray(raw[z0:z1, y0:y1, x0:x1], np.float32)
    Y, X = np.meshgrid(yc - y0, xc - x0, indexing="ij")
    out = np.empty(n, np.float32)
    for i, z in enumerate(zc - z0):
        out[i] = ndi.map_coordinates(sub, [np.full_like(Y, z), Y, X], order=1, mode="nearest")
    return out


def part_th1_on_cocr_one(s):
    P = cocr.SAMPLES[s]
    vox = P["voxel_um"]
    raw = np.load(f"{args.raw_dir}/raw_s{s}.npy", mmap_mode="r")
    hz, hw = args.block_um
    nz, nw = int(round(hz)), int(round(hw))                       # 1 um output grid
    origin = (raw.shape[0] * vox / 2 - hz / 2, (P["cy"] + 0.5) * vox - hw / 2, (P["cx"] + 0.5) * vox - hw / 2)
    shape1 = (nz, nw, nw)
    # ---- labels on the 1 um grid (nearest native voxel)
    solid, pores, trunc, _ = ct.load_labels(f"{args.cocr_data}/labels_s{s}.npz")
    gl, gr = ct.gt_for_sample(solid, pores, trunc, s, vox)
    iz, iy, ix = [np.floor((o + np.arange(m) + 0.5) / vox).astype(int) for o, m in zip(origin, shape1)]
    lab1 = gl[np.ix_(iz, iy, ix)]
    solid1 = solid[np.ix_(iz, iy, ix)]
    inside = lambda r: (r["z0"] > iz[0] and r["z1"] - 1 < iz[-1] and r["y0"] > iy[0] and r["y1"] - 1 < iy[-1]
                        and r["x0"] > ix[0] and r["x1"] - 1 < ix[-1])
    rows1 = []
    for r in gr:
        if r["in_core"] and inside(r):
            q = dict(r)
            q["z0"], q["z1"] = 0, 1          # every kept pore belongs to the block (the scorer selects by z centroid)
            rows1.append(q)
    n_enc = sum(r["cls"] == "enclosed" and r["voxels"] >= 5 for r in rows1)
    del gl, solid, pores, trunc
    scorer = ct.Scorer(lab1, rows1, solid1, 1.0, CL)
    g = json.load(open(f"{args.cocr_data}/summary_s{s}.json"))
    ref = json.load(open(f"{args.out}/th1_ref.json"))
    log(f"sample {s}: block origin (um) {tuple(round(o, 1) for o in origin)}, native voxels z {iz[0]}-{iz[-1]}, y {iy[0]}-{iy[-1]}, "
        f"x {ix[0]}-{ix[-1]}; {n_enc} enclosed pores of 5+ native voxels wholly inside; non-metal fraction {float((lab1 > 0).mean()):.4f}")
    rows = []
    for f in (2, 3):
        n = tuple(int(np.ceil(m / f)) for m in shape1)
        coarse = resample_block(raw, vox, origin, n, float(f))
        xf = degrade.to_fine(coarse, f, shape1, order=1)
        lo_own, hi_own = cnn.normalise(xf)                         # the TH1 rule (cnn.make_input): whole-volume percentiles
        rf = ref[str(f)]
        variants = [("own", (lo_own, hi_own))]
        if rf["n_air"] is not None:
            variants.append(("matched", two_point(g["pore_median"], g["metal_median"], rf["n_air"], rf["n_metal"])))
        for k in args.folds:
            model, st = load_model(f"{args.th1_out}/checkpoints/cnn_f{f}_fold{k}.pt")
            for variant, (lo, hi) in variants:
                x = norm(xf, lo, hi)
                prob = cnn.predict_block(model, x, 0, nz, k=st["args"]["k"], device=DEV, batch=8)
                rows += sweep(prob, None, scorer, st["thr"],
                              dict(direction="th1_on_cocr", model_factor=f, fold=k, variant=variant, sample=s, lo=lo, hi=hi,
                                   n_enclosed_block=n_enc))
            log(f"sample {s}: TH1 {f}x fold {k} done")
            del model
            pd.DataFrame(rows).to_csv(f"{args.out}/rows_th1_on_cocr_s{s}.csv", index=False)


def part_th1_on_cocr():
    todo = [s for s in args.samples]
    procs = {}
    os.makedirs("/content/logs", exist_ok=True)
    while todo or procs:
        while todo and len(procs) < args.parallel:
            s = todo.pop(0)
            lp = f"/content/logs/cross_s{s}.log"
            procs[s] = (subprocess.Popen([sys.executable, sys.argv[0], "--parts", "th1_on_cocr_one", "--samples", str(s),
                                          "--out", args.out, "--folds", *map(str, args.folds)],
                                         stdout=open(lp, "w"), stderr=subprocess.STDOUT), lp)
        time.sleep(20)
        for s in list(procs):
            p, lp = procs[s]
            if p.poll() is not None:
                del procs[s]
                tail = subprocess.run(["tail", "-n", "3" if p.returncode == 0 else "25", lp], capture_output=True, text=True).stdout
                log(f"sample {s} finished (exit {p.returncode}):\n{tail}")
                if p.returncode != 0:
                    raise SystemExit(f"th1_on_cocr failed for sample {s}")
        if procs and int(time.time() - t0) % 300 < 20:
            for s, (p, lp) in procs.items():
                log(f"  sample {s}: " + subprocess.run(["tail", "-n", "1", lp], capture_output=True, text=True).stdout.strip()[-150:])


# ================================================================ report
def part_report():
    lines = []
    P = lambda s="": (print(s, flush=True), lines.append(str(s)))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    files = sorted(glob.glob(f"{args.out}/rows_*.csv"))
    R = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    R.to_csv(f"{args.out}/cross_rows.csv", index=False)
    # in-domain references (saved cross-validation results of the same checkpoints)
    T = pd.read_csv(f"{args.th1_out}/cnn_results.csv")
    C = pd.read_csv(f"{args.cocr_train}/results.csv")
    ind = {}
    for f in (2, 3):
        g = T[(T.method == "cnn") & (T.factor == f)]
        ind["th1", f] = dict(recall=(g.internal_ge5_detected.sum() + g.near_surface_ge5_detected.sum()) / (g.internal_ge5_n.sum() + g.near_surface_ge5_n.sum()),
                             n=int(g.internal_ge5_n.sum() + g.near_surface_ge5_n.sum()),
                             precision=g.pred_matched.sum() / g.pred_pores.sum(), dice=g.dice.mean())
    for f in (2, 4):
        g = C[(C.method == "unet") & (C.factor == f)]
        ind["cocr", f] = dict(recall=g.enclosed_ge5_detected.sum() / g.enclosed_ge5_n.sum(), n=int(g.enclosed_ge5_n.sum()),
                              precision=g.pred_matched.sum() / g.pred_pores.sum(), dice=g.dice.mean())

    def pooled(d):
        r = dict(n=int(d.enclosed_ge5_n.sum()), detected=int(d.enclosed_ge5_detected.sum()),
                 n_ge1=int(d.enclosed_ge1_n.sum()), detected_ge1=int(d.enclosed_ge1_detected.sum()),
                 pred_pores=int(d.pred_pores.sum()), pred_matched=int(d.pred_matched.sum()), dice=float(d.dice.mean()),
                 porosity_pred=float(d.porosity_pred.mean()), porosity_gt=float(d.porosity_gt.mean()))
        r["recall"] = r["detected"] / r["n"] if r["n"] else np.nan
        r["recall_ge1"] = r["detected_ge1"] / r["n_ge1"] if r["n_ge1"] else np.nan
        r["precision"] = r["pred_matched"] / r["pred_pores"] if r["pred_pores"] else np.nan
        return r

    out, curves = [], []
    P("=" * 100)
    P("AIM 3, TASK 2: cross-alloy check, inference only (decisions log v3, #41-#47)")
    for name in ("check_th1", "check_cocr"):
        p = f"{args.out}/{name}.json"
        P(json.load(open(p))["msg"] if os.path.exists(p) else f"{name}: not run")
    P("\nRule (fixed beforehand): 'transfers' if enclosed-pore recall (5+ voxels) at matched precision is within 0.10 of the "
      "in-domain recall. Matched precision = the threshold with the highest pooled recall among those whose pooled precision "
      "is at least the in-domain precision. Counts are pooled over the 5 fold models (and the 5 CoCr samples).")
    for (direction, f, variant), g in R.groupby(["direction", "model_factor", "variant"]):
        home = "cocr" if direction == "cocr_on_th1" else "th1"
        I = ind[home, f]
        own = pooled(g[g.own])
        cur = []
        for t in sorted(set(args.thresholds)):
            d = g[np.isclose(g.thr, t)]
            if len(d):
                c = pooled(d); c["thr"] = t
                cur.append(c)
                curves.append(dict(direction=direction, model_factor=f, variant=variant, **c))
        ok = [c for c in cur if c["precision"] == c["precision"] and c["precision"] >= I["precision"]]
        best_p = max(cur, key=lambda c: (c["precision"] if c["precision"] == c["precision"] else -1))
        row = dict(direction=direction, model_factor=f, variant=variant, indomain_recall=I["recall"], indomain_n=I["n"],
                   indomain_precision=I["precision"], indomain_dice=I["dice"], own_recall=own["recall"], own_precision=own["precision"],
                   own_dice=own["dice"], own_detected=own["detected"], n=own["n"], own_recall_ge1=own["recall_ge1"], n_ge1=own["n_ge1"],
                   own_pred_pores=own["pred_pores"], own_porosity_pred=own["porosity_pred"], porosity_gt=own["porosity_gt"])
        testable = own["n"] >= 10
        if ok:
            m = max(ok, key=lambda c: c["recall"] if c["recall"] == c["recall"] else -1)
            row.update(matched_thr=m["thr"], matched_recall=m["recall"], matched_precision=m["precision"], matched_dice=m["dice"])
            verdict = "TRANSFERS" if m["recall"] >= I["recall"] - 0.10 else "DOES NOT TRANSFER"
            if verdict == "TRANSFERS" and m["dice"] < I["dice"] - 0.15:
                verdict += " (flag: Dice more than 0.15 below in-domain)"
        else:
            row.update(matched_thr=np.nan, matched_recall=np.nan, matched_precision=best_p["precision"], matched_dice=np.nan,
                       best_precision_thr=best_p["thr"])
            verdict = f"DOES NOT TRANSFER (in-domain precision {I['precision']:.3f} never reached; best {best_p['precision']:.3f} at threshold {best_p['thr']})"
        if not testable:
            verdict = f"NOT TESTABLE at the fixed size cut (only {own['n']} pores of 5+ voxels); descriptive only: " + verdict
        row["verdict"] = verdict
        out.append(row)
    O = pd.DataFrame(out)
    O.to_csv(f"{args.out}/cross_summary.csv", index=False)
    pd.DataFrame(curves).to_csv(f"{args.out}/cross_curves.csv", index=False)
    for direction, title in (("th1_on_cocr", "TH1 (Inconel 625) models on CoCr scans: 0.8 x 0.8 x 0.4 mm block per sample, scored on the 1 um grid"),
                             ("cocr_on_th1", "CoCr models on the TH1 scan: scored on the 2.5 um grid against majority-rule labels")):
        g = O[O.direction == direction]
        if g.empty:
            P(f"\n{title}: not run"); continue
        P("\n" + title)
        P(g[["model_factor", "variant", "indomain_recall", "indomain_precision", "indomain_dice", "n", "own_recall", "own_precision", "own_dice",
             "matched_thr", "matched_recall", "matched_precision", "matched_dice", "own_recall_ge1", "n_ge1"]].round(3).to_string(index=False))
        for _, r in g.iterrows():
            P(f"  {int(r.model_factor)}x model, {r.variant}: {r.verdict}")
    cu = pd.DataFrame(curves)
    P("\nRecall / precision / Dice by probability threshold (pooled)")
    P(cu[["direction", "model_factor", "variant", "thr", "n", "detected", "recall", "pred_pores", "precision", "dice", "porosity_pred", "porosity_gt"]]
      .round(4).to_string(index=False))
    t = R[(R.direction == "th1_on_cocr") & R.own]
    if len(t):
        ps = t.groupby(["model_factor", "variant", "sample"]).apply(lambda d: pd.Series(pooled(d))).reset_index()
        ps.to_csv(f"{args.out}/th1_on_cocr_per_sample.csv", index=False)
        P("\nTH1 models on CoCr, per sample, at each checkpoint's own threshold (pooled over the 5 fold models)")
        P(ps[["model_factor", "variant", "sample", "n", "detected", "recall", "pred_pores", "precision", "dice", "porosity_pred", "porosity_gt"]]
          .round(4).to_string(index=False))
    for p in (f"{args.out}/cocr_on_th1_info.json", f"{args.out}/th1_ref.json"):
        if os.path.exists(p):
            P(f"\n{os.path.basename(p)}: " + json.dumps(json.load(open(p)), default=float)[:2500])
    P("=" * 100)
    open(f"{args.out}/report.txt", "w").write("\n".join(lines) + "\n")


for part in args.parts:
    log(f"---- {part}")
    if part == "th1_on_cocr_one":
        for s_ in args.samples:
            part_th1_on_cocr_one(s_)
    else:
        globals()[f"part_{part}"]()
log("done")
