"""Random-scanner augmentation driver (the author, 2026-11-30, "option 1"; decisions log #162).
= run_cocr_sweep_nn.py (copied; left as it is) with:
  run real_nnaug: option A (noise-normalised UNet25D, realistic degradation) trained with run_cocr_train_v11.py
  --scanner_aug (poreseg.cocr_scanaug); factors 2, 3; 5 folds x seed 31000 (option A's first seed, so its noise
  jitter per training part is the same); inputs in <COCR_WORK>/work_real_nnaug (identical to option A's);
  results in <COCR_WORK>/results/sweep_nnaug, mirror outputs_v4/sweep_nnaug.
The text below is run_cocr_sweep_nn.py's, kept for reference.

Noise-normalised retraining driver (the author, 2026-11-28, option A; decisions log #137).
= run_cocr_sweep_bb.py (copied; that file is left as it is because the backbone run uses it) with:
  run real_nnorm: UNet25D (as the sweep), realistic degradation, input normalised by metal peak and metal noise
  (run_cocr_train_v10.py --norm noise; poreseg.cocr_norm), factors 2, 3, 4, 5 folds x seeds 31000-33000;
  inputs in <COCR_WORK>/work_real_nn; results in <COCR_WORK>/results/sweep_nn, mirror outputs_v4/sweep_nn;
  the TH1 out-of-domain extra is skipped (its input is built with the percentile rule).
Same folds, splits, steps, loss, validation threshold choice, averaging and scoring as the sweep.
The text below is the backbone driver's, kept for reference.

Pretrained-backbone sweep driver (the author, 2026-11-28; decisions log backbone addendum #129-#131).

= run_cocr_sweep_v3.py, cut down to what the brief asks, with the same safety (done-units list in --mirror, small
results mirrored after every unit, finished units skipped on restart, overlays after each unit, a lock against a
second copy, a STOP file in --mirror that stops the run cleanly between trainings):
  runs     real_imagenet, real_radimagenet: run_cocr_train_v9.py --arch resnet50 --pretrained <...>, realistic
           degradation, the sweep's folds, splits, loss, steps (8,000), validation threshold choice;
           real_unet3: no training; the sweep's own UNet25D checkpoints of its first 3 seeds, averaged exactly the
           same way (#130 g), for a like-for-like comparison with the 3-seed backbones.
  factors  2 and 4 (factor outer, run inner: each factor's inputs, up to about 100 GB, are built once).
  seeds    31000, 32000, 33000 (the sweep's first three: same noise jitter per training part).
  inputs   built by run_cocr_train_v8.py --prep_only exactly as the sweep, in a separate work folder
           (<COCR_WORK>/work_real_bb) so no file of the sweep is touched; removed after each factor.
  baseline not re-run: the threshold baseline is the sweep's (cocr_work/results/sweep/real/ens/folds).
  averaging cocr_ens.run_fold with cocr_ens.load_model replaced by model_bb.load_model_any (reads both archs):
           flips, 5-voxel cut, whole-volume threshold on the validation part, per-pore tables, uncertainty, TH1.
A unit = (run, factor, fold); results under --res/<run>/..., small files mirrored to --mirror/<run>/...

Usage (pipeline folder, venv):
  python run_cocr_sweep_bb.py --runs real_imagenet --factors 2 --folds 0 --seeds 31000 --iters 400 --tag smoke
  python run_cocr_sweep_bb.py --train_parallel 3          # the full run (after the author's go)
"""
import argparse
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
ap.add_argument("--runs", nargs="+", default=["real_nnaug"])
ap.add_argument("--factors", type=int, nargs="+", default=[2, 3])
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--seeds", type=int, nargs="+", default=[31000])
ap.add_argument("--iters", type=int, default=8000)
ap.add_argument("--res", default=LR.path("results", "sweep_nnaug"))
ap.add_argument("--mirror", default="outputs_v4/sweep_nnaug")
ap.add_argument("--fold_parallel", type=int, default=3, help="trainings (folds x seeds) run at a time per factor (the author #162)")
ap.add_argument("--scanner_aug", type=float, default=0.8)
ap.add_argument("--aug_blur_max", type=float, default=0.5)
ap.add_argument("--aug_grain", type=float, nargs=2, default=[0.5, 2.0])
ap.add_argument("--aug_amp_max", type=float, default=1.0)
ap.add_argument("--sweep_res", default=LR.path("results", "sweep"), help="the sweep's results (UNet25D checkpoints)")
ap.add_argument("--raw_dir", default=LR.path("cocr_data"))
ap.add_argument("--no_overlays", action="store_true")
ap.add_argument("--work_root", default=LR.WORK.replace("\\", "/"))
ap.add_argument("--data_out", default="outputs_cocr/data")
ap.add_argument("--tag", default="", help="suffix for a test run (keeps it apart from the real results)")
ap.add_argument("--one_ens", nargs=3, default=None, help="internal: run factor fold")
ap.add_argument("--tag_applied", action="store_true", help="internal: --res/--mirror already carry the tag")
ap.add_argument("--train_parallel", type=int, default=0, help="seeds trained at a time (0 = all)")
ap.add_argument("--prep_parallel", type=int, default=2, help="parts whose inputs are built at a time")
ap.add_argument("--keep_inputs", action="store_true", help="do not remove a factor's inputs at its end")
ap.add_argument("--work_tag", default=None, help="suffix of the inputs folder (default: --tag; '' shares the full run's inputs)")
args = ap.parse_args()
if args.work_tag is None:
    args.work_tag = args.tag
if args.tag and not args.tag_applied:
    args.res, args.mirror = f"{args.res}_{args.tag}", f"{args.mirror}_{args.tag}"
S = list(cocr.SAMPLE_IDS)
PY = sys.executable
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 3600:5.2f} h]", *a, flush=True)
LOGS = LR.path("logs_nnaug" +("_" + args.tag if args.tag else ""))
os.makedirs(LOGS, exist_ok=True)
os.makedirs(args.mirror, exist_ok=True)
os.environ.setdefault("PYTHONUTF8", "1")
BACKBONE = {"real_imagenet": "imagenet", "real_radimagenet": "radimagenet"}


def degr(run):
    return run.split("_")[0]


def W(model):
    return f"{args.work_root}/work_{model}_nnaug{'_' + args.work_tag if args.work_tag else ''}"


def fold_samples(k):
    return S[k], S[(k + 1) % len(S)]


def ckpt_paths(run, f, k):
    if run.endswith("_unet3"):
        return [f"{args.sweep_res}/{degr(run)}/seed{x}/checkpoints/unet_f{f}_fold{k}.pt" for x in args.seeds]
    return [f"{args.res}/{run}/seed{x}/checkpoints/unet_f{f}_fold{k}.pt" for x in args.seeds]


# ---------------------------------------------------------------- internal: averaging one unit
def one_ens(run, f, k):
    from poreseg import cocr_ens as ce
    from poreseg import model_bb
    ce.load_model = model_bb.load_model_any          # reads UNet25D and ResNet50 checkpoints alike
    model = degr(run)
    test, val = fold_samples(k)
    ckpts = [p for p in ckpt_paths(run, f, k) if os.path.exists(p)]
    if len(ckpts) < len(args.seeds):
        raise SystemExit(f"only {len(ckpts)} of {len(args.seeds)} checkpoints for {run} f{f} k{k}")
    D = ce.Data(args.data_out, n=2)
    x_val = np.load(f"{W(model)}/f{f}/x_s{val}.npy", mmap_mode="r")
    x_test = np.load(f"{W(model)}/f{f}/x_s{test}.npy", mmap_mode="r")
    res = ce.run_fold(ckpts, x_val, x_test, D[val], D[test], log=lambda *a: log(f"{run} f{f} k{k}:", *a))
    od = f"{args.res}/{run}/ens/folds"
    os.makedirs(od, exist_ok=True); os.makedirs(f"{args.res}/{run}/ens/pred", exist_ok=True)
    rows = pd.DataFrame(res["rows"])
    for c, v in (("model", run), ("factor", f), ("fold", k), ("test_sample", test), ("val_sample", val)):
        rows.insert(0, c, v)
    pores = pd.concat(res["pores"], ignore_index=True)
    for c, v in (("model", run), ("factor", f), ("fold", k), ("test_sample", test)):
        pores.insert(0, c, v)
    unc = res["unc"]
    unc["th1"] = None   # skipped: the TH1 input is percentile-normalised, these models expect the noise rule (#137)
    for p_, writer in ((f"{od}/rows_f{f}_k{k}.csv", lambda t: rows.to_csv(t, index=False)),
                       (f"{od}/pores_f{f}_k{k}.csv.gz", lambda t: pores.to_csv(t, index=False)),
                       (f"{od}/unc_f{f}_k{k}.json", lambda t: json.dump(unc, open(t, "w"), default=float))):
        tmp = p_ + ".tmp" + os.path.splitext(p_)[1]
        writer(tmp); os.replace(tmp, p_)
    m = res["masks"]["ens"]
    np.savez_compressed(f"{args.res}/{run}/ens/pred/ens_f{f}_s{test}.npz", mask=cocr.pack(m), width=m.shape[-1])
    if not args.no_overlays:
        try:
            from poreseg import cocr_overlay as co
            rp = f"{args.raw_dir}/raw_s{test}.npy"
            raw = np.load(rp, mmap_mode="r") if os.path.exists(rp) else None
            co.make_overlays(f"{args.res}/{run}/ens/overlays/f{f}_k{k}_s{test}", m, D[test], x_test, raw, test,
                             f"{run} {f}x, fold {k}, test part {test}: averaged U-Net ({len(ckpts)} seeds)",
                             log=lambda *a: log(f"{run} f{f} k{k}:", *a))
        except Exception as e:
            log(f"{run} f{f} k{k}: overlays failed (results unaffected): {type(e).__name__}: {e}")
    e = rows[rows.method == "ens"].iloc[0]
    log(f"{run} f{f} k{k} (test {test}): ens enclosed {int(e.enclosed_ge5_detected)}/{int(e.enclosed_ge5_n)}, "
        f"precision {e.precision:.3f}, dice {e.dice:.3f}; scan uncertainty {unc.get('scan_score', float('nan')):.4f}; "
        f"TH1 {unc['th1'].get('scan_score', unc['th1'].get('error', 'n/a')) if unc['th1'] else 'n/a'}")


def th1_ood(model, f, ckpts, ce):
    """As run_cocr_sweep_v3.th1_ood (#63), with this driver's work folder and model loader."""
    import torch
    from scipy import ndimage as ndi
    from poreseg import cnn, data, degrade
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
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0) * n / max(n - 1, 1))
    band = (mean > 0.1) & (mean < 0.9) & spec
    return dict(block_um=F, scan_score=float(std[band].mean()) if band.any() else 0.0, band_fraction=float(band.mean()),
                scan_score_all_specimen=float(std[spec].mean()))


if args.one_ens:
    one_ens(args.one_ens[0], int(args.one_ens[1]), int(args.one_ens[2]))
    raise SystemExit(0)


# ---------------------------------------------------------------- driver helpers
def spawn(name, cmd):
    lp = f"{LOGS}/{name}.log"
    return subprocess.Popen(cmd, stdout=open(lp, "a"), stderr=subprocess.STDOUT), lp


def wait_all(procs, every=600):
    last = time.time()
    while any(p.poll() is None for p, _ in procs.values()):
        time.sleep(20)
        if time.time() - last > every:
            last = time.time()
            for n, (p, lp) in procs.items():
                if p.poll() is None:
                    log(f"  {n}: {LR.tail(lp, 1)[-160:]}")
    bad = [n for n, (p, _) in procs.items() if p.returncode != 0]
    for n in bad:
        log(f"FAILED {n}:\n{LR.tail(procs[n][1], 25)}")
    return bad


def stop_requested():
    return os.path.exists(f"{args.mirror}/STOP")


def save_progress(tag):
    n = sync.mirror_small(args.res, args.mirror)
    log(f"progress saved ({tag}): {n} small files mirrored to {args.mirror}")


def common():
    return ["--res", args.res, "--mirror", args.mirror, "--tag", args.tag, "--tag_applied", "--work_tag", args.work_tag,
            "--iters", str(args.iters), "--scanner_aug", str(args.scanner_aug), "--aug_blur_max", str(args.aug_blur_max),
            "--aug_grain", *map(str, args.aug_grain), "--aug_amp_max", str(args.aug_amp_max),
            "--seeds", *map(str, args.seeds), "--folds", *map(str, args.folds), "--work_root", args.work_root,
            "--data_out", args.data_out, "--raw_dir", args.raw_dir, "--sweep_res", args.sweep_res] + \
           (["--no_overlays"] if args.no_overlays else [])


def run_ens(u, run, f, k):
    p, lp = spawn(f"ens_{u}", [PY, sys.argv[0], "--one_ens", run, str(f), str(k), *common()])
    p.wait()
    if p.returncode != 0:
        raise SystemExit(f"averaging failed for {u}:\n{LR.tail(lp, 30)}")
    log(f"{u}: {LR.tail(lp, 1)}")
    save_progress(u); sync.mark_done(args.mirror, u)


def train_cmd(run, f, k, seed):
    return [PY, "run_cocr_train_v11.py", "--degrade", degr(run), "--factors", str(f), "--folds", str(k), "--seed", str(seed),
            "--iters", str(args.iters), "--skip_th1", "--no_baseline", "--work", W(degr(run)), "--raw_dir", args.raw_dir,
            "--arch", "unet25d", "--norm", "noise", "--scanner_aug", str(args.scanner_aug),
            "--aug_blur_max", str(args.aug_blur_max), "--aug_grain", *map(str, args.aug_grain),
            "--aug_amp_max", str(args.aug_amp_max),
            "--out", f"{args.res}/{run}/seed{seed}", "--results_name", f"results_f{f}_k{k}.csv"]


# ---------------------------------------------------------------- driver
def main():
    done = sync.done_units(args.mirror)
    log(f"run_cocr_sweep_bb.py {' '.join(sys.argv[1:])}: {len(done)} units already done: {sorted(done)[:8]}")
    for f in args.factors:
        todo = [(run, k) for run in args.runs for k in args.folds if f"{run}_f{f}_k{k}" not in done]
        if not todo:
            log(f"f{f}: all done"); continue
        models = sorted({degr(r) for r, _ in todo})
        for model in models:
            need = [s for s in S if not (os.path.exists(f"{W(model)}/f{f}/x_s{s}.npy") and os.path.exists(f"{W(model)}/f{f}/coarse_s{s}.npy"))]
            if need:
                log(f"{model} f{f}: building inputs for parts {need} ({args.prep_parallel} at a time)")
                for i in range(0, len(need), args.prep_parallel):
                    bad = wait_all({f"prep_{model}_f{f}_s{s}": spawn(f"prep_{model}_f{f}_s{s}", [
                        PY, "run_cocr_train_v10.py", "--degrade", model, "--norm", "noise", "--prep_only", "--prep_samples", str(s), "--factors", str(f),
                        "--skip_th1", "--work", W(model), "--raw_dir", args.raw_dir, "--out", LR.path("prep_scratch_nn", f"{model}_s{s}")])
                        for s in need[i:i + args.prep_parallel]})
                    if bad:
                        raise SystemExit(f"input building failed: {bad}")
                log(f"{model} f{f}: inputs ready")
        if args.fold_parallel > 0:   # #162: train the factor's folds N at a time first, then average each unit
            jobs = [(run, k, x) for run, k in todo for x in args.seeds
                    if not os.path.exists(f"{args.res}/{run}/seed{x}/results_f{f}_k{k}.csv")]
            # each training process would otherwise build its training parts' jittered inputs itself, and parallel
            # folds share training parts (same file name): build them here, once, one at a time
            from poreseg import cocr_norm, cocr_real
            for x in sorted({x for _, _, x in jobs}):
                for s in S:
                    pj = f"{W(degr(todo[0][0]))}/f{f}/x_s{s}_seed{x}.npy"
                    if os.path.exists(pj):
                        continue
                    shp = np.load(f"{W(degr(todo[0][0]))}/f{f}/x_s{s}.npy", mmap_mode="r").shape
                    sc = cocr_real.jitter_scale(x, f, s)
                    M, Sg, add = cocr_norm.make_x_noise(f"{W(degr(todo[0][0]))}/f{f}", s, sc, cocr.circle_mask(s, shp[1:]), pj)
                    log(f"f{f}: training input s{s} seed {x}: noise scale {sc:.3f} (added sigma {add:.1f}), M {M:.0f}, S {Sg:.0f}")
            log(f"f{f}: training {len(jobs)} models, {args.fold_parallel} at a time ({args.iters} steps)")
            for i in range(0, len(jobs), args.fold_parallel):
                if stop_requested():
                    log("STOP file found: stopping before the next training batch; delete it to continue"); return
                bad = wait_all({f"tr_{run}_f{f}_k{k}_{x}": spawn(f"tr_{run}_f{f}_k{k}_{x}", train_cmd(run, f, k, x))
                                for run, k, x in jobs[i:i + args.fold_parallel]})
                if bad:
                    raise SystemExit(f"training failed: {bad}")
                log(f"f{f}: trained {min(i + args.fold_parallel, len(jobs))}/{len(jobs)}")
        for run, k in todo:
            if stop_requested():
                log("STOP file found: stopping before the next unit; delete it to continue"); return
            u = f"{run}_f{f}_k{k}"
            if not run.endswith("_unet3"):
                log(f"{u}: training {len(args.seeds)} seeds ({args.iters} steps)")
                step = args.train_parallel or len(args.seeds)
                for i in range(0, len(args.seeds), step):
                    batch = [x for x in args.seeds[i:i + step]
                             if not os.path.exists(f"{args.res}/{run}/seed{x}/results_f{f}_k{k}.csv")]
                    if not batch:
                        continue
                    bad = wait_all({f"tr_{u}_{x}": spawn(f"tr_{u}_{x}", train_cmd(run, f, k, x)) for x in batch})
                    if bad:
                        raise SystemExit(f"training failed: {bad}")
                    if stop_requested():
                        log("STOP file found: stopping after this seed batch; delete it to continue"); return
            run_ens(u, run, f, k)
        if not args.keep_inputs:
            for model in models:
                shutil.rmtree(f"{W(model)}/f{f}", ignore_errors=True)
                if os.path.exists(f"{W(model)}/f{f}"):
                    log(f"{model} f{f}: WARNING could not remove all inputs in {W(model)}/f{f}; delete them by hand when nothing runs")
            log(f"f{f}: finished; inputs removed")
    log("backbone sweep finished")


if __name__ == "__main__":
    lock = f"{args.mirror}/run.lock"
    if os.path.exists(lock):
        try:
            pid = int(open(lock).read().strip() or 0)
        except ValueError:
            pid = 0
        alive = False
        if pid:
            try:
                import psutil
                alive = psutil.pid_exists(pid)
            except ImportError:
                alive = True
        if alive:
            raise SystemExit(f"another copy is running (lock {lock}, pid {pid}); not starting a second one")
    open(lock, "w").write(str(os.getpid()))
    try:
        main()
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass
