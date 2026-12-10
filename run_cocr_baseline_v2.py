"""Stronger classical baseline, tuned for detection reliability (decisions log #165-#166; the author 2026-11-30:
"Mac now, package the files"). New file; the sweep's own baseline (run_cocr_train_v8.py --sweep_baseline) is unchanged.

The sweep's baseline is one global grey threshold per part, chosen per fold on the 4 non-test parts by the general
objective (harmonic mean of class recall, precision, Dice). This script adds what an inspector's software would use and
tunes it for the POD rule (#56) instead:
  1. smoothing of the coarse scan (--filters: none, gaussS = Gaussian with sigma S coarse voxels, medianN = N^3 median);
  2. a global threshold T = pore median + a (metal median - pore median), a from --a (as the sweep's baseline);
  3. a size cut: predicted pores smaller than n coarse voxels (n from --min_coarse; n f^3 voxels on the 2.5 um grid)
     are dropped.
Masks are made and scored exactly as the sweep's baseline: coarse < T, nearest-neighbour back to the 2.5 um grid,
inside NIST's circle, scored by cocr_train3.Scorer; per-pore hits by cocr_pod.pore_hits.

Selection, per fold, on the 4 non-test parts only (the test part is never used to choose):
  recall  highest pooled enclosed-pore recall (>= 5 voxels) with pooled precision >= --min_precision (0.70)
  a90     lowest a90/95 of the pooled non-test hits with pooled precision >= --min_precision
  If no setting reaches the precision, the most precise one is taken and the fold is flagged.
Both selections are always reported, for the full family and for the plain family (filter none, no size cut), so the
effect of the tuning target and of the smoothing can be told apart. The sweep's baseline POD is reported alongside from
the reference files (outputs_v4/sweep/<model>/ens/folds/pores_baseline_f<f>.csv.gz) when they are present.

The coarse scans are rebuilt exactly as the sweep built them (same blur, block average and seeded noise,
cocr_real.build_parts / degrade.degrade), without writing the large 2.5 um network inputs.

Usage (code folder; COCR_WORK holds raw volumes and the coarse cache):
  python run_cocr_baseline_v2.py --check            # reproduces one sweep baseline row (2x, part 2), then exits
  python run_cocr_baseline_v2.py --jobs 2           # all parts, factors 2 and 4, realistic model
  python run_cocr_baseline_v2.py --report_only      # re-run the selection and the report from saved scores
Results are resumable: each (factor, part, filter) score file is written once and skipped on a rerun.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
from poreseg import cocr, degrade  # noqa: E402
from poreseg import cocr_pod as cp  # noqa: E402
from poreseg import cocr_real  # noqa: E402
from poreseg import cocr_train3 as ct  # noqa: E402
from poreseg import localrun as LR  # noqa: E402

CL = ("enclosed", "truncated")
ap = argparse.ArgumentParser()
ap.add_argument("--data_out", default="outputs_cocr/data")
ap.add_argument("--raw_dir", default=LR.path("cocr_data"))
ap.add_argument("--zips", nargs="+", default=[LR.path("cocr_zips")])
ap.add_argument("--work", default=LR.path("baseline_v2_work"), help="cache of coarse scans")
ap.add_argument("--out", default="outputs_v4/baseline_v2")
ap.add_argument("--ref", default="outputs_v4/sweep", help="the sweep's results, for the comparison (optional)")
ap.add_argument("--model", choices=["real", "box"], default="real")
ap.add_argument("--factors", type=int, nargs="+", default=[2, 4])
ap.add_argument("--samples", type=int, nargs="+", default=list(cocr.SAMPLE_IDS))
ap.add_argument("--filters", nargs="+", default=["none", "gauss0.5", "gauss1", "median3"])
ap.add_argument("--a", type=float, nargs="+", default=[-0.2, -0.1, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6])
ap.add_argument("--min_coarse", type=int, nargs="+", default=[1, 2, 4, 8], help="size cut, in coarse voxels")
ap.add_argument("--min_precision", type=float, default=0.70)
ap.add_argument("--jobs", type=int, default=1, help="parts processed at a time (each needs about 15 GB of RAM)")
ap.add_argument("--keep_raw", action="store_true", help="keep raw_s<n>.npy after reading a zip (8 GB in all)")
ap.add_argument("--report_only", action="store_true")
ap.add_argument("--check", action="store_true", help="reproduce the sweep's 2x part 2 baseline row, then exit")
args = ap.parse_args()
SAMPLES = list(args.samples)
NS = len(SAMPLES)
T0 = time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[{(time.time() - T0) / 3600:5.2f} h]", *a, flush=True)


# ---------------------------------------------------------------- data
def get_raw(s):
    p = f"{args.raw_dir}/raw_s{s}.npy"
    if os.path.exists(p):
        return np.load(p, mmap_mode="r")
    for z in args.zips:
        q = f"{z}/{cocr.zip_names(s)[0]}"
        if os.path.exists(q):
            log(f"s{s}: reading raw from {q}")
            raw = cocr.load_stack(q, log)
            if args.keep_raw:
                os.makedirs(args.raw_dir, exist_ok=True)
                np.save(p, raw)
            return raw
    raise FileNotFoundError(f"no raw volume for sample {s}: run fetch_data.py first (zips in {args.zips})")


def load_part(s):
    solid, pores, trunc, vox = ct.load_labels(f"{args.data_out}/labels_s{s}.npz")
    gl, gr = ct.gt_for_sample(solid, pores, trunc, s, vox)
    circ = cocr.circle_mask(s, solid.shape[1:])
    core = cocr.circle_mask(s, solid.shape[1:], cocr.guard_px(s))
    summ = json.load(open(f"{args.data_out}/summary_s{s}.json"))
    return dict(solid=solid, pores_all=pores | trunc, vox=vox, circ=circ, summ=summ,
                scorer=ct.Scorer(gl, gr, solid, vox, CL, circle=s, core2d=core))


def coarse_scan(s, f, D, raw_holder):
    """The sweep's coarse scan for part s at factor f (cached in --work)."""
    p = f"{args.work}/{args.model}_f{f}_s{s}.npy"
    pj = p[:-4] + ".json"
    if os.path.exists(p) and os.path.exists(pj):
        return np.load(p), json.load(open(pj))
    if raw_holder.get("raw") is None:
        raw_holder["raw"] = np.asarray(get_raw(s))
    raw = raw_holder["raw"]
    if args.model == "real":   # = cocr_real.build_parts + make_coarse(scale 1), without the 2.5 um inputs
        x = np.asarray(raw, np.float32)
        ndi.gaussian_filter(x, sigma=cocr_real.blur_sigma(f), output=x, mode="nearest")
        clean = degrade.block_mean(x, f)
        del x
        im = degrade.interior_metal(D["solid"])
        im &= ~ndi.binary_dilation(D["pores_all"], iterations=2)
        target = float(np.asarray(raw, np.float32)[im].std())
        ci = degrade.coarse_mask(im, f, "all")[: clean.shape[0], : clean.shape[1], : clean.shape[2]]
        del im
        s_f = float(clean[ci].std())
        unit = np.random.default_rng(cocr_real.NOISE_SEED_BASE + 1000 * f + s).normal(0.0, 1.0, clean.shape).astype(np.float32)
        info = dict(factor=f, sample=s, target_sigma=target, sigma_blur_averaged=s_f)
        coarse = clean + cocr_real.add_for(info, 1.0) * unit
        info["sigma_added"] = cocr_real.add_for(info, 1.0)
        del clean, unit
    else:                      # = run_cocr_train_v8.inputs for --degrade box
        coarse, info = degrade.degrade(raw, f, solid=D["solid"], pores=D["pores_all"], noise="restore", seed=1000 * f + s)
    os.makedirs(args.work, exist_ok=True)
    np.save(p, coarse)
    json.dump(info, open(pj, "w"), indent=1, default=float)
    return coarse, info


def smooth(coarse, name):
    if name == "none":
        return coarse
    if name.startswith("gauss"):
        return ndi.gaussian_filter(coarse, sigma=float(name[5:]), mode="nearest")
    if name.startswith("median"):
        return ndi.median_filter(coarse, size=int(name[6:]), mode="nearest")
    raise ValueError(name)


def fine_mask(coarse_bool, f, D):
    m = degrade.to_fine(coarse_bool, f, D["solid"].shape, order=0)
    m &= D["circ"][None]
    return m


def cut(P, ms):
    """P (scorer.prepare of the uncut mask) with predicted pores under ms voxels removed (= cocr_train.size_cut)."""
    if ms <= 1:
        return P
    keep_rows = [r for r in P["rows"] if r["voxels"] >= ms]
    keep = np.zeros(len(P["rows"]) + 1 if not P["rows"] else max(r["id"] for r in P["rows"]) + 1, bool)
    for r in keep_rows:
        keep[r["id"]] = True
    return dict(pred=keep[P["lab"]], lab=P["lab"], rows=keep_rows)


# ---------------------------------------------------------------- phase 1: score every setting on every part
def part_job(s):
    """All factors and filters for one part; one score file per (factor, filter)."""
    todo = [(f, flt) for f in args.factors for flt in args.filters
            if not os.path.exists(f"{args.out}/f{f}/s{s}_{flt}_scores.csv")]
    if not todo:
        return s, "already done"
    D = load_part(s)
    g = D["summ"]
    sc = D["scorer"]
    raw_holder = {}
    for f in args.factors:
        flts = [flt for ff, flt in todo if ff == f]
        if not flts:
            continue
        coarse, info = coarse_scan(s, f, D, raw_holder)
        os.makedirs(f"{args.out}/f{f}", exist_ok=True)
        base = None
        for flt in flts:
            t1 = time.time()
            v = smooth(coarse, flt)
            rows, hits = [], []
            for a in args.a:
                T = g["pore_median"] + a * (g["metal_median"] - g["pore_median"])
                P = sc.prepare(fine_mask(v < T, f, D))
                for n in args.min_coarse:
                    Pc = cut(P, n * f ** 3)
                    r = sc.score(Pc)
                    r.update(cp.false_calls(sc, Pc, g["core_mm3"]))
                    h = cp.pore_hits(sc, Pc)
                    if base is None:
                        base = h[["gt_id", "sqrt_area_um", "voxels"]].copy()
                        base.to_csv(f"{args.out}/f{f}/s{s}_pores.csv", index=False)
                    assert (h["gt_id"].values == base["gt_id"].values).all()
                    rows.append(dict(factor=f, sample=s, model=args.model, filter=flt, a=a, T=T, min_coarse=n,
                                     **{k: v_ for k, v_ in r.items() if k != "block"}))
                    hits.append(h["hit"].values.astype(bool))
                del P
            np.savez_compressed(f"{args.out}/f{f}/s{s}_{flt}_hits.npz", hits=np.packbits(np.array(hits), axis=1),
                                n=len(base))
            pd.DataFrame(rows).to_csv(f"{args.out}/f{f}/s{s}_{flt}_scores.csv", index=False)
            log(f"s{s} f{f} {flt}: {len(rows)} settings scored in {(time.time() - t1) / 60:.1f} min")
        del coarse
    return s, "done"


# ---------------------------------------------------------------- phase 2: choose per fold, test, POD
def load_scores(f):
    S, H, Pz = {}, {}, {}
    for s in SAMPLES:
        parts = []
        for flt in args.filters:
            p = f"{args.out}/f{f}/s{s}_{flt}_scores.csv"
            if not os.path.exists(p):
                return None
            d = pd.read_csv(p)
            z = np.load(f"{args.out}/f{f}/s{s}_{flt}_hits.npz")
            hb = np.unpackbits(z["hits"], axis=1)[:, : int(z["n"])].astype(bool)
            d["key"] = [f"{flt}|{a:g}|{n}" for a, n in zip(d.a, d.min_coarse)]
            for k, row in zip(d.key, hb):
                H[s, k] = row
            parts.append(d)
        S[s] = pd.concat(parts, ignore_index=True).set_index("key")
        Pz[s] = pd.read_csv(f"{args.out}/f{f}/s{s}_pores.csv")
    return S, H, Pz


def choose(S, H, Pz, rest, keys, how):
    """Best key on the parts in `rest` (never the test part). Returns key, pooled stats, met (bool)."""
    rows = []
    for k in keys:
        pm = sum(S[s].loc[k, "pred_matched"] for s in rest)
        pp = sum(S[s].loc[k, "pred_pores"] for s in rest)
        det = sum(S[s].loc[k, "enclosed_ge5_detected"] for s in rest)
        n = sum(S[s].loc[k, "enclosed_ge5_n"] for s in rest)
        rows.append(dict(key=k, precision=pm / pp if pp else 0.0, recall=det / n if n else 0.0))
    R = pd.DataFrame(rows)
    ok = R[R.precision >= args.min_precision].copy()
    if ok.empty:
        b = R.sort_values(["precision", "recall"], ascending=False).iloc[0]
        return b.key, dict(nontest_precision=b.precision, nontest_recall=b.recall, nontest_a90_95=np.nan), False
    if how == "recall":
        b = ok.sort_values(["recall", "precision"], ascending=False).iloc[0]
        return b.key, dict(nontest_precision=b.precision, nontest_recall=b.recall, nontest_a90_95=np.nan), True
    a95 = []
    for k in ok.key:
        a = np.concatenate([Pz[s].sqrt_area_um.values for s in rest])
        h = np.concatenate([H[s, k] for s in rest])
        v = cp.fit_pod(a, h)["a90_95"]
        a95.append(v if np.isfinite(v) else np.inf)
    ok["a90_95"] = a95
    b = ok.sort_values(["a90_95", "precision"], ascending=[True, False]).iloc[0]
    return b.key, dict(nontest_precision=b.precision, nontest_recall=b.recall, nontest_a90_95=b.a90_95), True


def report():
    lines = []
    P = lambda t="": (print(t, flush=True), lines.append(t))
    P(f"Stronger baseline (run_cocr_baseline_v2.py), model {args.model}; rule #56: a90/95 <= 50 um and pooled "
      f"precision >= 0.70. Chosen per fold on the 4 non-test parts only.")
    P(f"filters {args.filters}; a {args.a}; size cut (coarse voxels) {args.min_coarse}; min precision {args.min_precision}")
    summ = []
    for f in args.factors:
        L = load_scores(f)
        if L is None:
            P(f"\n{f}x: scores incomplete, not reported"); continue
        S, H, Pz = L
        allkeys = list(S[SAMPLES[0]].index)
        fams = {"full": allkeys, "plain": [k for k in allkeys if k.startswith("none|") and k.endswith("|1")]}
        fold_rows, pore_rows = [], []
        for fam, keys in fams.items():
            if not keys:       # e.g. --filters without "none": no plain family
                continue
            for how in ("recall", "a90"):
                for k_, test in enumerate(SAMPLES):
                    rest = [s for s in SAMPLES if s != test]
                    key, st, met = choose(S, H, Pz, rest, keys, how)
                    r = S[test].loc[key]
                    fold_rows.append(dict(factor=f, family=fam, select=how, fold=k_, test_sample=test, choice=key,
                                          precision_met_on_nontest=met, **st, T=r["T"],
                                          test_detected=int(r["enclosed_ge5_detected"]), test_n=int(r["enclosed_ge5_n"]),
                                          test_pred_pores=int(r["pred_pores"]), test_pred_matched=int(r["pred_matched"]),
                                          test_dice=r["dice"]))
                    pz = Pz[test].copy()
                    pz["hit"] = H[test, key].astype(int)
                    pz.insert(0, "test_sample", test); pz.insert(0, "fold", k_)
                    pz.insert(0, "select", how); pz.insert(0, "family", fam); pz.insert(0, "factor", f)
                    pore_rows.append(pz)
        FR = pd.DataFrame(fold_rows)
        PR = pd.concat(pore_rows, ignore_index=True)
        FR.to_csv(f"{args.out}/folds_f{f}.csv", index=False)
        PR.to_csv(f"{args.out}/pores_f{f}.csv.gz", index=False)
        P(f"\n{f}x: choice per fold")
        P(FR[["family", "select", "test_sample", "choice", "precision_met_on_nontest", "nontest_precision", "nontest_recall",
              "test_detected", "test_n", "test_pred_matched", "test_pred_pores"]].round(3).to_string(index=False))
        for (fam, how), g in FR.groupby(["family", "select"], sort=False):
            pr = g.test_pred_matched.sum() / max(g.test_pred_pores.sum(), 1)
            pp = PR[(PR["family"] == fam) & (PR["select"] == how)]   # not PR.select: a DataFrame method in pandas 3
            fit = cp.fit_pod(pp.sqrt_area_um, pp.hit)
            summ.append(dict(factor=f, baseline=f"v2 {fam}, chosen by {how}", recall_ge5=g.test_detected.sum() / g.test_n.sum(),
                             precision=pr, a90=fit["a90"], a90_95=fit["a90_95"],
                             passes=bool(np.isfinite(fit["a90_95"]) and fit["a90_95"] <= 50 and pr >= 0.70)))
        ref = f"{args.ref}/{args.model}/ens/folds/pores_baseline_f{f}.csv.gz"
        refr = f"{args.ref}/{args.model}/ens/folds/rows_baseline_f{f}.csv"
        if os.path.exists(ref) and os.path.exists(refr):
            pp, rr = pd.read_csv(ref), pd.read_csv(refr)
            fit = cp.fit_pod(pp.sqrt_area_um, pp.hit)
            pr = (rr.pred_pores - rr.unmatched).sum() / rr.pred_pores.sum()
            summ.append(dict(factor=f, baseline="sweep baseline (objective, plain)", recall_ge5=np.nan, precision=pr,
                             a90=fit["a90"], a90_95=fit["a90_95"],
                             passes=bool(np.isfinite(fit["a90_95"]) and fit["a90_95"] <= 50 and pr >= 0.70)))
    if summ:
        SM = pd.DataFrame(summ)
        SM.to_csv(f"{args.out}/summary.csv", index=False)
        P("\nSummary (pooled over the 5 test parts)")
        P(SM.round(3).to_string(index=False))
    open(f"{args.out}/report.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- check: reproduce one sweep row
def check():
    """2x, part 2, a = 0, no filter, no size cut: the sweep's fold-0 baseline (T 39435, 4351/8244, precision 0.6629)."""
    s, f = 2, 2
    D = load_part(s)
    g = D["summ"]
    coarse, info = coarse_scan(s, f, D, {})
    T = g["pore_median"]
    sc = D["scorer"]
    P = sc.prepare(fine_mask(coarse < T, f, D))
    r = sc.score(P)
    want = dict(T=39435.0, det=4351, n=8244, precision=0.6629330554831987, target_sigma=2748.01318359375,
                sigma_blur_averaged=2342.213134765625)
    got = dict(T=T, det=r["enclosed_ge5_detected"], n=r["enclosed_ge5_n"], precision=r["precision"],
               target_sigma=info["target_sigma"], sigma_blur_averaged=info["sigma_blur_averaged"])
    log("check (sweep -> this run):", {k: (want[k], got[k]) for k in want})
    ok = (got["n"] == want["n"] and abs(got["T"] - want["T"]) < 1e-6 and abs(got["det"] - want["det"]) <= 0.002 * want["n"]
          and abs(got["precision"] - want["precision"]) <= 0.002)
    exact = got["det"] == want["det"] and abs(got["precision"] - want["precision"]) < 1e-9
    log("CHECK " + ("PASS (exact)" if exact else "PASS (within 0.2%)" if ok else "FAIL: do not run the full job"))
    return ok


if __name__ == "__main__":
    os.makedirs(args.out, exist_ok=True)
    if args.check:
        assert args.model == "real", "--check reproduces the realistic model's row"
        raise SystemExit(0 if check() else 1)
    if not args.report_only:
        json.dump(vars(args), open(f"{args.out}/run_args.json", "w"), indent=1)
        log(f"scoring {len(args.filters) * len(args.a) * len(args.min_coarse)} settings x {NS} parts x factors "
            f"{args.factors}, {args.jobs} part(s) at a time")
        if args.jobs <= 1:
            for s in SAMPLES:
                log("part", *part_job(s))
        else:
            with ProcessPoolExecutor(args.jobs) as ex:
                for fu in as_completed([ex.submit(part_job, s) for s in SAMPLES]):
                    log("part", *fu.result())
    report()
    log("finished")
