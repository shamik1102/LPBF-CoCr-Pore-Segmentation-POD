"""Resolution sweep driver, v3 = v2 for the local RTX 3090 PC on native Windows (the author, 2026-11-23):
  * scratch, logs and results under poreseg.localrun.WORK (COCR_WORK) instead of /content; the "Drive mirror"
    (outputs_v4/sweep, with done_units.json) is a folder in the pipeline folder, so restarts skip finished units;
  * trains with run_cocr_train_v8.py (Windows-safe file lock); log tails read in Python (no Unix tail);
  * no .tar bundles by default (results are already on the local disk; --bundle turns them back on);
  * after each unit's averaging, slice overlays of ground truth vs the averaged U-Net (poreseg.cocr_overlay):
    8 evenly spaced slices + the 4 largest missed pores + the 4 largest false calls, 3 panels each, in
    <res>/<model>/ens/overlays/f<f>_k<k>_s<test>/. A failure there is logged and never stops the sweep.
Training, averaging, scoring and every number in the results are unchanged from v2.

v2 = v1 + options for a smaller runtime (L4, about 53 GB of memory; decisions log v4
addendum): --prep_parallel builds that many parts' inputs at a time; --train_parallel trains that many seeds at a time instead of all 5; --no_overlap waits for each fold's
averaging before the next fold trains; --base_first scores the threshold baseline before training instead of
alongside it. Results are identical to v1; only the scheduling changes.

v1: Resolution sweep driver (decisions log v4, #57-#59, #63, #66, #67).

For each degradation model (realistic first, then box) and factor (2, 3, 4, 6, 8):
  1. build the network inputs for the 5 parts (one process per part);
  2. score the threshold baseline for all folds in the background (union of both earlier sweeps), then write its
     per-pore hit/miss tables;
  3. for each fold: train the 5 seeds side by side (run_cocr_train_v7.py, 8,000 steps), then, in the background
     while the next fold trains, average them (cocr_ens.run_fold: flips, 5-voxel cut, whole-volume threshold),
     score, write per-pore tables, uncertainty and the TH1 out-of-domain score;
  4. after every finished unit: small results mirrored to Drive (the unit is then marked done), large files
     bundled on the Colab disk for download to the Mac.
A unit = (model, factor, fold). Finished units are skipped on restart (list in the Drive mirror).

Usage (Colab A100 High-RAM, from the pipeline folder):
  python run_cocr_sweep.py                          # everything, in order
  python run_cocr_sweep.py --models real --factors 2 --folds 2 --iters 400 --tag smoke   # quick end-to-end test
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from poreseg import cocr, sync
from poreseg import localrun as LR

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["real", "box"])
ap.add_argument("--factors", type=int, nargs="+", default=[2, 3, 4, 6, 8])
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--seeds", type=int, nargs="+", default=[31000, 32000, 33000, 34000, 35000])
ap.add_argument("--iters", type=int, default=8000)
ap.add_argument("--res", default=LR.path("results", "sweep"))
ap.add_argument("--mirror", default="outputs_v4/sweep")
ap.add_argument("--bundles", default=LR.path("bundles"))
ap.add_argument("--bundle", action="store_true", help="also pack new large files into .tar bundles (Colab habit; off locally)")
ap.add_argument("--raw_dir", default=LR.path("cocr_data"), help="where run_cocr_train_v8.py keeps raw_s<n>.npy (overlay panel 1)")
ap.add_argument("--no_overlays", action="store_true", help="skip the slice overlays")
ap.add_argument("--work_root", default=LR.WORK.replace("\\", "/"))
ap.add_argument("--data_out", default="outputs_cocr/data")
ap.add_argument("--tag", default="", help="suffix for a test run (keeps it apart from the real results)")
ap.add_argument("--one_ens", nargs=3, default=None, help="internal: model factor fold")
ap.add_argument("--one_base", nargs=2, default=None, help="internal: model factor (baseline pore tables)")
ap.add_argument("--tag_applied", action="store_true", help="internal: --res/--mirror already carry the tag")
ap.add_argument("--train_parallel", type=int, default=0, help="seeds trained at a time (0 = all)")
ap.add_argument("--no_overlap", action="store_true", help="finish each fold's averaging before the next fold trains")
ap.add_argument("--base_first", action="store_true", help="score the baseline before training, not alongside it")
ap.add_argument("--prep_parallel", type=int, default=5, help="parts whose inputs are built at a time")
args = ap.parse_args()
if args.tag and not args.tag_applied:
    args.res, args.mirror = f"{args.res}_{args.tag}", f"{args.mirror}_{args.tag}"
S = list(cocr.SAMPLE_IDS)
PY = sys.executable
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 3600:5.2f} h]", *a, flush=True)
LOGS = LR.path("logs")
os.makedirs(LOGS, exist_ok=True)
os.environ.setdefault("PYTHONUTF8", "1")   # child processes write logs as UTF-8 on Windows


def W(model):
    return f"{args.work_root}/work_{model}{'_' + args.tag if args.tag else ''}"


def fold_samples(k):
    return S[k], S[(k + 1) % len(S)]


# ---------------------------------------------------------------- internal: averaging one unit
def one_ens(model, f, k):
    import torch
    from poreseg import cocr_ens as ce
    test, val = fold_samples(k)
    ckpts = [f"{args.res}/{model}/seed{x}/checkpoints/unet_f{f}_fold{k}.pt" for x in args.seeds]
    ckpts = [p for p in ckpts if os.path.exists(p)]
    if len(ckpts) < len(args.seeds):
        raise SystemExit(f"only {len(ckpts)} of {len(args.seeds)} checkpoints for {model} f{f} k{k}")
    D = ce.Data(args.data_out, n=2)
    x_val = np.load(f"{W(model)}/f{f}/x_s{val}.npy", mmap_mode="r")
    x_test = np.load(f"{W(model)}/f{f}/x_s{test}.npy", mmap_mode="r")
    res = ce.run_fold(ckpts, x_val, x_test, D[val], D[test], log=lambda *a: log(f"{model} f{f} k{k}:", *a))
    od = f"{args.res}/{model}/ens/folds"
    os.makedirs(od, exist_ok=True); os.makedirs(f"{args.res}/{model}/ens/pred", exist_ok=True)
    rows = pd.DataFrame(res["rows"])
    for c, v in (("model", model), ("factor", f), ("fold", k), ("test_sample", test), ("val_sample", val)):
        rows.insert(0, c, v)
    pores = pd.concat(res["pores"], ignore_index=True)
    for c, v in (("model", model), ("factor", f), ("fold", k), ("test_sample", test)):
        pores.insert(0, c, v)
    unc = res["unc"]
    try:
        unc["th1"] = th1_ood(model, f, ckpts)
    except Exception as e:  # reported, not fatal: the TH1 check is an extra (#63)
        unc["th1"] = dict(error=f"{type(e).__name__}: {e}")
    rows.to_csv(f"{od}/rows_f{f}_k{k}.csv", index=False)
    pores.to_csv(f"{od}/pores_f{f}_k{k}.csv.gz", index=False)
    json.dump(unc, open(f"{od}/unc_f{f}_k{k}.json", "w"), default=float)
    m = res["masks"]["ens"]
    np.savez_compressed(f"{args.res}/{model}/ens/pred/ens_f{f}_s{test}.npz", mask=cocr.pack(m), width=m.shape[-1])
    if not args.no_overlays:
        try:
            from poreseg import cocr_overlay as co
            rp = f"{args.raw_dir}/raw_s{test}.npy"
            raw = np.load(rp, mmap_mode="r") if os.path.exists(rp) else None
            co.make_overlays(f"{args.res}/{model}/ens/overlays/f{f}_k{k}_s{test}", m, D[test], x_test, raw, test,
                             f"{model} {f}x, fold {k}, test part {test}: averaged U-Net ({len(ckpts)} seeds)",
                             log=lambda *a: log(f"{model} f{f} k{k}:", *a))
        except Exception as e:  # an extra for looking at the results; never fatal
            log(f"{model} f{f} k{k}: overlays failed (results unaffected): {type(e).__name__}: {e}")
    e = rows[rows.method == "ens"].iloc[0]
    log(f"{model} f{f} k{k} (test {test}): ens enclosed {int(e.enclosed_ge5_detected)}/{int(e.enclosed_ge5_n)}, "
        f"precision {e.precision:.3f}, dice {e.dice:.3f}; scan uncertainty {unc.get('scan_score', float('nan')):.4f}; "
        f"TH1 {unc['th1'].get('scan_score', unc['th1'].get('error', 'n/a')) if unc['th1'] else 'n/a'}")


def th1_ood(model, f, ckpts):
    """Out-of-domain check (#63): the averaged CoCr models on the TH1 scan, degraded to the same physical voxel size.
    Needs an integer TH1 block (2.5 f um at 1 um): f = 2, 4, 6, 8; f = 3 (7.5 um) is skipped."""
    import torch
    from scipy import ndimage as ndi
    from poreseg import cnn, data, degrade
    from poreseg import cocr_ens as ce
    if abs(2.5 * f - round(2.5 * f)) > 1e-9:
        return None
    F = int(round(2.5 * f))
    cache = f"{W(model)}/th1_f{f}.npz"
    if not os.path.exists(cache):
        raw = np.asarray(data.load("data")[0][data.LABEL_SLICE])
        L = np.load("outputs/labels.npz")
        pores, solid = L["pores"], L["solid"]
        im = degrade.interior_metal(solid); im &= ~ndi.binary_dilation(pores, iterations=2)
        target = float(raw[im].astype(np.float32).std())
        src = raw.astype(np.float32)
        if model == "real":
            ndi.gaussian_filter(src, sigma=0.5 * F, output=src, mode="nearest")
        coarse, _ = degrade.degrade(src, F, solid=solid, pores=pores, noise="restore", target_sigma=target, seed=F)
        fshape = tuple(f * n for n in coarse.shape)
        xf = degrade.to_fine(coarse, f, fshape, order=1)
        spec = cnn.specimen_mask(coarse, f, fshape, dilate=1)
        lo, hi = (float(v) for v in np.percentile(xf[::2, ::2, ::2][spec[::2, ::2, ::2]], [2, 98]))
        x = ((xf - lo) / (hi - lo) * 2 - 1).clip(-3, 3).astype(np.float16)
        np.savez(cache, x=x, spec=spec)
    z = np.load(cache)
    x, spec = z["x"], z["spec"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s1 = np.zeros(x.shape, np.float32); s2 = np.zeros(x.shape, np.float32)
    for p in ckpts:
        m, st = ce.load_model(p, dev)
        _, tt = ce.predict_plain_tta(m, x, k=st["args"]["k"], device=dev)
        t = tt.astype(np.float32); s1 += t; s2 += t * t
        del m
    n = len(ckpts)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0) * n / (n - 1))
    band = (mean > 0.1) & (mean < 0.9) & spec
    return dict(block_um=F, scan_score=float(std[band].mean()) if band.any() else 0.0, band_fraction=float(band.mean()),
                scan_score_all_specimen=float(std[spec].mean()))


def one_base(model, f):
    """Per-pore hit/miss tables for the threshold baseline's saved test masks (all 5 parts)."""
    from poreseg import cocr_ens as ce
    from poreseg import cocr_pod as cp
    bdir = f"{args.res}/{model}/baseline"
    od = f"{args.res}/{model}/ens/folds"
    os.makedirs(od, exist_ok=True)
    D = ce.Data(args.data_out, n=1)
    P_, R_ = [], []
    for k in args.folds:
        test, _ = fold_samples(k)
        z = np.load(f"{bdir}/pred/best_baseline_f{f}_s{test}.npz")
        m = cocr.unpack(z["mask"], int(z["width"]))
        Dt = D[test]
        Pp = Dt["scorer"].prepare(m)
        h = cp.pore_hits(Dt["scorer"], Pp)
        h.insert(0, "test_sample", test); h.insert(0, "fold", k); h.insert(0, "factor", f); h.insert(0, "model", model)
        h["method"] = "threshold"
        P_.append(h)
        R_.append(dict(model=model, factor=f, fold=k, test_sample=test, method="threshold", **cp.false_calls(Dt["scorer"], Pp, Dt["core_mm3"])))
        del m, Pp
    pd.concat(P_, ignore_index=True).to_csv(f"{od}/pores_baseline_f{f}.csv.gz", index=False)
    pd.DataFrame(R_).to_csv(f"{od}/rows_baseline_f{f}.csv", index=False)


if args.one_ens:
    one_ens(args.one_ens[0], int(args.one_ens[1]), int(args.one_ens[2]))
    raise SystemExit(0)
if args.one_base:
    one_base(args.one_base[0], int(args.one_base[1]))
    raise SystemExit(0)


# ---------------------------------------------------------------- driver helpers
def spawn(name, cmd):
    lp = f"{LOGS}/{name}.log"
    return subprocess.Popen(cmd, stdout=open(lp, "a"), stderr=subprocess.STDOUT), lp


def tail(lp, n=3):
    return LR.tail(lp, n)


def wait_all(procs, label, every=600):
    last = time.time()
    while any(p.poll() is None for p, _ in procs.values()):
        time.sleep(20)
        if time.time() - last > every:
            last = time.time()
            for n, (p, lp) in procs.items():
                if p.poll() is None:
                    log(f"  {n}: {tail(lp, 1)[-160:]}")
    bad = [n for n, (p, _) in procs.items() if p.returncode != 0]
    for n in bad:
        log(f"FAILED {n}:\n{tail(procs[n][1], 25)}")
    return bad


def save_progress(tag):
    n = sync.mirror_small(args.res, args.mirror)
    b = sync.bundle(args.res, args.bundles, "sweep", skip_ext=(".pt",)) if args.bundle else "off"
    log(f"progress saved ({tag}): {n} small files mirrored to {args.mirror}; bundle {b}")


def common():
    return ["--res", args.res, "--mirror", args.mirror, "--tag", args.tag, "--tag_applied", "--iters", str(args.iters),
            "--seeds", *map(str, args.seeds), "--folds", *map(str, args.folds), "--work_root", args.work_root,
            "--data_out", args.data_out, "--raw_dir", args.raw_dir] + (["--bundle"] if args.bundle else []) + (["--no_overlays"] if args.no_overlays else [])


def finish_pending():
    for u, (p, lp) in list(pending_ens.items()):
        p.wait()
        if p.returncode != 0:
            raise SystemExit(f"averaging failed for {u}:\n{tail(lp, 30)}")
        log(f"{u}: {tail(lp, 1)}")
        save_progress(u); sync.mark_done(args.mirror, u)
        del pending_ens[u]


def train_cmd(model, f, k, seed):
    return [PY, "run_cocr_train_v8.py", "--degrade", model, "--factors", str(f), "--folds", str(k), "--seed", str(seed),
            "--iters", str(args.iters), "--skip_th1", "--no_baseline", "--work", f"{W(model)}", "--raw_dir", args.raw_dir,
            "--out", f"{args.res}/{model}/seed{seed}", "--results_name", f"results_f{f}_k{k}.csv"]


# ---------------------------------------------------------------- driver
done = sync.done_units(args.mirror)
log(f"{len(done)} units already done: {sorted(done)[:8]}{' ...' if len(done) > 8 else ''}")
pending_ens = {}
for model in args.models:
    for f in args.factors:
        units = [k for k in args.folds if f"{model}_f{f}_k{k}" not in done]
        base_done = f"{model}_f{f}_baseline" in done
        if not units and base_done:
            log(f"{model} f{f}: all done"); continue
        # 1. inputs
        need = [s for s in S if not (os.path.exists(f"{W(model)}/f{f}/x_s{s}.npy") and os.path.exists(f"{W(model)}/f{f}/coarse_s{s}.npy"))]
        if need:
            log(f"{model} f{f}: building inputs for parts {need}")
            for i in range(0, len(need), args.prep_parallel):
                bad = wait_all({f"prep_{model}_f{f}_s{s}": spawn(f"prep_{model}_f{f}_s{s}", [
                    PY, "run_cocr_train_v8.py", "--degrade", model, "--prep_only", "--prep_samples", str(s), "--factors", str(f),
                    "--skip_th1", "--work", W(model), "--raw_dir", args.raw_dir, "--out", LR.path("prep_scratch", f"{model}_s{s}")]) for s in need[i:i + args.prep_parallel]}, "prep")
                if bad:
                    raise SystemExit(f"input building failed: {bad}")
        # 2. baseline, in the background
        base = None
        if not base_done:
            base = spawn(f"base_{model}_f{f}", [PY, "run_cocr_train_v8.py", "--raw_dir", args.raw_dir, "--degrade", model, "--factors", str(f), "--skip_unet",
                                                "--sweep_baseline", "--skip_th1", "--work", W(model), "--out", f"{args.res}/{model}/baseline",
                                                "--results_name", f"results_f{f}.csv"])
            log(f"{model} f{f}: baseline started")
            if args.base_first:
                p, lp = base
                p.wait()
                if p.returncode != 0:
                    raise SystemExit(f"baseline failed for {model} f{f}:\n{tail(lp, 30)}")
                log(f"{model} f{f}: baseline finished")
        # 3. folds
        for k in units:
            log(f"{model} f{f} k{k}: training {len(args.seeds)} seeds ({args.iters} steps)")
            step = args.train_parallel or len(args.seeds)
            for i in range(0, len(args.seeds), step):
                batch = args.seeds[i:i + step]
                bad = wait_all({f"tr_{model}_f{f}_k{k}_{x}": spawn(f"tr_{model}_f{f}_k{k}_{x}", train_cmd(model, f, k, x)) for x in batch}, "train")
                if bad:
                    raise SystemExit(f"training failed: {bad}")
            finish_pending()      # the previous unit's averaging (ran while this fold trained)
            u = f"{model}_f{f}_k{k}"
            pending_ens[u] = spawn(f"ens_{u}", [PY, sys.argv[0], "--one_ens", model, str(f), str(k), *common()])
            if args.no_overlap:
                finish_pending()
        # 4. baseline tables
        if base is not None:
            p, lp = base
            p.wait()
            if p.returncode != 0:
                raise SystemExit(f"baseline failed for {model} f{f}:\n{tail(lp, 30)}")
            bp, blp = spawn(f"basepod_{model}_f{f}", [PY, sys.argv[0], "--one_base", model, str(f), *common()])
            bp.wait()
            if bp.returncode != 0:
                raise SystemExit(f"baseline pore tables failed for {model} f{f}:\n{tail(blp, 30)}")
            save_progress(f"{model}_f{f}_baseline"); sync.mark_done(args.mirror, f"{model}_f{f}_baseline")
        # free the Colab disk: this factor's inputs (up to about 100 GB for the realistic model) are no longer needed
        finish_pending()
        shutil.rmtree(f"{W(model)}/f{f}", ignore_errors=True)
        if os.path.exists(f"{W(model)}/f{f}"):   # Windows keeps files that are still open; say so, the disk fills otherwise
            log(f"{model} f{f}: WARNING could not remove all inputs in {W(model)}/f{f}; delete them by hand when nothing runs")
        log(f"{model} f{f}: finished; inputs removed from the local disk")
finish_pending()
log("sweep finished")
