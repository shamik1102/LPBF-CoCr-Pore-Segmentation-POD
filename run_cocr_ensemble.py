"""Quick wins (decisions log v4, #60, #61): average the existing CoCr checkpoints (original run + seeds 1 and 2,
4,000 steps, box degradation), add flip averaging, a 5-voxel size cut and a whole-volume validation threshold, and
rescore. Inference only.

Per (factor, fold): writes <out>/folds/rows_f{f}_k{k}.csv, pores_f{f}_k{k}.csv.gz, unc_f{f}_k{k}.json and
<out>/pred/ens_f{f}_s{test}.npz (the verdict variant's test mask, packed). Then, once all folds are in:
results.csv (+ the threshold baseline rows copied from outputs_cocr/train/results.csv) for run_cocr_gonogo.py, and
the POD fits (run_cocr_pod.py). A finished (factor, fold) is skipped on restart (list kept in the Drive mirror).

Checks: every single checkpoint, scored exactly as when it was trained, must reproduce its saved results row
(pore counts and Dice); a mismatch stops the run (decision #68).

Usage (Colab, GPU, from the work folder; inputs built by run_cocr_seeds.py --prep_only):
  python run_cocr_ensemble.py --factors 2 4 --parallel 4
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

from poreseg import cocr
from poreseg import cocr_ens as ce
from poreseg import sync

ap = argparse.ArgumentParser()
ap.add_argument("--data_out", default="outputs_cocr/data")
ap.add_argument("--runs", nargs="+", default=["outputs_cocr/train", "outputs_cocr/train_seed1", "outputs_cocr/train_seed2"])
ap.add_argument("--work", default="/content/cocr_work")
ap.add_argument("--out", default="/content/results/quickwins")
ap.add_argument("--mirror", default="outputs_v4/quickwins", help="small-results mirror (Drive)")
ap.add_argument("--bundles", default="/content/bundles")
ap.add_argument("--factors", type=int, nargs="+", default=[2, 4])
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--parallel", type=int, default=4)
ap.add_argument("--one", nargs=2, type=int, default=None, help="internal: run one (factor, fold)")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()
S = list(cocr.SAMPLE_IDS)
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)


def fold_samples(k):
    return S[k], S[(k + 1) % len(S)]


def one(f, k):
    test, val = fold_samples(k)
    ckpts = [f"{r}/checkpoints/unet_f{f}_fold{k}.pt" for r in args.runs]
    for p in ckpts:
        assert os.path.exists(p), p
    D = ce.Data(args.data_out, n=2)
    x_val = np.load(f"{args.work}/f{f}/x_s{val}.npy", mmap_mode="r")
    x_test = np.load(f"{args.work}/f{f}/x_s{test}.npy", mmap_mode="r")
    Dv, Dt = D[val], D[test]
    res = ce.run_fold(ckpts, x_val, x_test, Dv, Dt, device=args.device, log=lambda *a: log(f"f{f} k{k}:", *a))
    rows = pd.DataFrame(res["rows"])
    rows.insert(0, "factor", f); rows.insert(1, "fold", k); rows.insert(2, "test_sample", test); rows.insert(3, "val_sample", val)
    # reproduction check: each single checkpoint vs its saved row
    bad = []
    for i, r in enumerate(args.runs):
        saved = pd.read_csv(f"{r}/results.csv")
        w = saved[(saved.method == "unet") & (saved.factor == f) & (saved.fold == k)].iloc[0]
        g = rows[rows.method == f"single{i}"].iloc[0]
        for q in ("enclosed_ge5_detected", "enclosed_ge5_n", "pred_pores", "pred_matched"):
            if abs(g[q] - w[q]) > 0.01 * max(w[q], 1):
                bad.append((r, q, g[q], w[q]))
        if abs(g["dice"] - w["dice"]) > 0.002:
            bad.append((r, "dice", g["dice"], w["dice"]))
    rows["repro_ok"] = not bad
    od = f"{args.out}/folds"
    os.makedirs(od, exist_ok=True); os.makedirs(f"{args.out}/pred", exist_ok=True)
    rows.to_csv(f"{od}/rows_f{f}_k{k}.csv", index=False)
    pores = pd.concat(res["pores"], ignore_index=True)
    pores.insert(0, "factor", f); pores.insert(1, "fold", k); pores.insert(2, "test_sample", test)
    pores.to_csv(f"{od}/pores_f{f}_k{k}.csv.gz", index=False)
    json.dump(res["unc"], open(f"{od}/unc_f{f}_k{k}.json", "w"), default=float)
    m = res["masks"]["ens"]
    np.savez_compressed(f"{args.out}/pred/ens_f{f}_s{test}.npz", mask=cocr.pack(m), width=m.shape[-1])
    if bad:
        raise SystemExit(f"REPRODUCTION CHECK FAILED f{f} k{k}: {bad}")
    log(f"f{f} k{k} (test {test}): reproduction OK; " + "; ".join(
        f"{r.method} enc {int(r.enclosed_ge5_detected)}/{int(r.enclosed_ge5_n)} prec {r.precision:.3f} dice {r.dice:.3f}"
        for r in rows.itertuples() if r.method.startswith("ens")))


if args.one:
    one(*args.one)
    raise SystemExit(0)

# ---------------------------------------------------------------- driver: one process per (factor, fold)
os.makedirs(args.out, exist_ok=True)
done = sync.done_units(args.mirror)
todo = [(f, k) for f in args.factors for k in args.folds if f"f{f}_k{k}" not in done]
log(f"{len(todo)} (factor, fold) units to run; {len(done)} already done")
running = {}
os.makedirs("/content/logs", exist_ok=True)
failed = []
while todo or running:
    while todo and len(running) < args.parallel:
        f, k = todo.pop(0)
        lp = f"/content/logs/qw_f{f}_k{k}.log"
        running[(f, k)] = (subprocess.Popen([sys.executable, sys.argv[0], "--one", str(f), str(k), "--out", args.out,
                                             "--work", args.work, "--data_out", args.data_out, "--runs", *args.runs],
                                            stdout=open(lp, "w"), stderr=subprocess.STDOUT), lp)
        log(f"started f{f} k{k}")
    time.sleep(15)
    for key in list(running):
        p, lp = running[key]
        if p.poll() is None:
            continue
        del running[key]
        tail = subprocess.run(["tail", "-n", "2" if p.returncode == 0 else "30", lp], capture_output=True, text=True).stdout
        log(f"finished f{key[0]} k{key[1]} (exit {p.returncode}):\n{tail}")
        if p.returncode == 0:
            sync.mirror_small(args.out, args.mirror)
            sync.mark_done(args.mirror, f"f{key[0]}_k{key[1]}")
        else:
            failed.append(key)
if failed:
    raise SystemExit(f"failed units: {failed}")

# ---------------------------------------------------------------- merge: results.csv for the go/no-go script
rows = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{args.mirror}/folds/rows_f*_k*.csv"))], ignore_index=True)
base = pd.read_csv(f"{args.runs[0]}/results.csv")
base = base[base.method.isin(["tuned", "otsu", "best_baseline"]) & base.factor.isin(args.factors)]
for m in ("ens_avg", "ens_tta", "ens_cut", "ens"):
    r = rows[rows.method == m].copy()
    out = pd.concat([base, r], ignore_index=True)
    out.to_csv(f"{args.out}/results_{m}.csv", index=False)
rows.to_csv(f"{args.out}/rows_all.csv", index=False)
sync.mirror_small(args.out, args.mirror)
b = sync.bundle(args.out, args.bundles, "quickwins")
log(f"merged {len(rows)} rows; bundle {b}")
