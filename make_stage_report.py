"""Results report for one stage of the 28-29 Nov runs (the author: "produce a report of results for each one", #139).
Read-only on results; writes one markdown file. Every metric next to the threshold baseline and the original sweep.

  python make_stage_report.py --title "..." --out outputs_v4/reports/x.md --factors 2 4 \
      --runs "UNet25D 3 seeds=outputs_v4/sweep_bb/real_unet3" "ImageNet ResNet50=outputs_v4/sweep_bb/real_imagenet" \
      [--nist "UNet25D 3 seeds=outputs_v4/simpod_bb/real_unet3_grey_median" ...]
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd

from poreseg import cocr_pod as cp

ap = argparse.ArgumentParser()
ap.add_argument("--title", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--factors", type=int, nargs="+", required=True)
ap.add_argument("--runs", nargs="*", default=[], help="label=<mirror>/<run> (folder holding ens/folds)")
ap.add_argument("--nist", nargs="*", default=[], help="label=<simpod out folder> (pod_summary.csv, report.txt)")
ap.add_argument("--sweep", default="outputs_v4/sweep/real", help="the original sweep (5 seeds) = reference")
ap.add_argument("--baseline_rows", default=None, help="folder with results_f<f>.csv of the threshold baseline")
ap.add_argument("--note", default="")
args = ap.parse_args()
from poreseg import localrun as LR
BROWS = args.baseline_rows or LR.path("results", "sweep", "real", "baseline")
F = args.factors
L = []
P = L.append


def tables(folder):
    d = f"{folder}/ens/folds"
    rows = [pd.read_csv(p) for f in F for p in sorted(glob.glob(f"{d}/rows_f{f}_k*.csv"))]
    pores = [pd.read_csv(p) for f in F for p in sorted(glob.glob(f"{d}/pores_f{f}_k*.csv.gz"))]
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(),
            pd.concat(pores, ignore_index=True) if pores else pd.DataFrame())


def baseline():
    d = f"{args.sweep}/ens/folds"
    rows = pd.concat([pd.read_csv(f"{d}/rows_baseline_f{f}.csv") for f in F], ignore_index=True)
    pores = pd.concat([pd.read_csv(f"{d}/pores_baseline_f{f}.csv.gz") for f in F], ignore_index=True)
    aim1 = pd.concat([pd.read_csv(f"{BROWS}/results_f{f}.csv").query("method == 'best_baseline'") for f in F], ignore_index=True)
    aim1["method"] = "threshold"
    return rows, pores, aim1


def fmt(v, d=2):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def a90s(v):
    return "not reached" if not np.isfinite(v) or v > 2000 else f"{v:.1f}"


SRC = [(lab.split("=", 1)[0], lab.split("=", 1)[1]) for lab in args.runs]
SRC_ALL = SRC + [("UNet25D sweep (5 seeds)", args.sweep)]
T = {lab: tables(fol) for lab, fol in SRC_ALL}
brows, bpores, baim1 = baseline()

P(f"# {args.title}")
P(f"Generated {time.strftime('%Y-%m-%d %H:%M')} on the PC by make_stage_report.py (read-only on results). {args.note}")
P("")
P("**Metrics.** Recall = share of real pores (enclosed, ≥5 voxels) touched by a prediction. Precision = share of predicted pores "
  "that touch a real pore (the rest are false calls). Dice = voxel overlap of predicted and true pore volume. a90/95 = pore "
  "size (√area, µm) found 90% of the time with 95% confidence (smaller is better); LOPO = range of a90 with each test part "
  "left out. Rule #56: a90/95 ≤ 50 µm and precision ≥ 0.70. ens_avg = 3-5 seeds averaged, threshold on 300 middle "
  "validation slices; ens = + flips, 5-voxel cut, whole-volume threshold (pre-registered verdict variant, #60). "
  "Threshold = the tuned grey-threshold baseline (same parts and folds).")
if SRC:
    P("")
    P("## 1. Units finished")
    for lab, fol in SRC:
        r = T[lab][0]
        done = sorted({(int(a), int(b)) for a, b in zip(r.factor, r.fold)}) if len(r) else []
        P(f"- {lab}: {len(done)} of {len(F) * 5} units ({', '.join(f'{f}x k{k}' for f, k in done) or 'none'}) — `{fol}`")

    P("")
    P("## 2. Recall / precision / Dice, pooled over the finished folds")
    P("")
    hdr = "| Model | Variant | " + " | ".join(f"{f}x" for f in F) + " |"
    P(hdr); P("|" + "---|" * (2 + len(F)))
    for lab, _ in SRC_ALL:
        r = T[lab][0]
        for meth in ("ens_avg", "ens"):
            cells = []
            for f in F:
                g = r[(r.factor == f) & (r.method == meth)] if len(r) else r
                if not len(g):
                    cells.append("–"); continue
                cells.append(f"{g.enclosed_ge5_detected.sum() / g.enclosed_ge5_n.sum():.2f} / {g.pred_matched.sum() / g.pred_pores.sum():.2f} / "
                             f"{g.dice.mean():.2f} ({len(g)})")
            P(f"| {lab} | {meth} | " + " | ".join(cells) + " |")
    cells = []
    for f in F:
        g = baim1[baim1.factor == f]
        cells.append(f"{g.enclosed_ge5_detected.sum() / g.enclosed_ge5_n.sum():.2f} / {g.pred_matched.sum() / g.pred_pores.sum():.2f} / {g.dice.mean():.2f} ({len(g)})")
    P("| Threshold baseline | – | " + " | ".join(cells) + " |")
    P("")
    P("Cells: recall / precision / Dice (number of folds). Compare a model with the sweep only where both have all 5 folds.")

    P("")
    P("## 3. Detection reliability (POD), rule #56")
    for excl, title in (([], "all 5 parts"), ([2], "without part 2 (sensitivity, #108)")):
        P("")
        P(f"### {title}")
        P("")
        P("| Model | Variant | " + " | ".join(f"{f}x a90/95 · prec · LOPO" for f in F) + " |")
        P("|" + "---|" * (2 + len(F)))
        srcs = [(lab, T[lab][1], T[lab][0], m) for lab, _ in SRC_ALL for m in ("ens_avg", "ens")] + [("Threshold baseline", bpores, brows, "threshold")]
        for lab, pores, rows, meth in srcs:
            cells = []
            for f in F:
                p = pores[(pores.factor == f) & (pores.method == meth) & (~pores.test_sample.isin(excl))] if len(pores) else pores
                r = rows[(rows.factor == f) & (rows.method == meth) & (~rows.test_sample.isin(excl))] if len(rows) else rows
                if not len(p) or p.fold.nunique() < 5 - len(excl):
                    cells.append(f"– ({p.fold.nunique() if len(p) else 0} folds)"); continue
                t = cp.pod_table(p, ["method"]).iloc[0]
                prec = 1 - r.unmatched.sum() / r.pred_pores.sum()
                ok = np.isfinite(t.a90_95) and t.a90_95 <= 50 and prec >= 0.70
                cells.append(f"{a90s(t.a90_95)} · {prec:.2f} · {a90s(t.a90_lopo_min)}–{a90s(t.a90_lopo_max)} {'✓' if ok else '✗'}")
            P(f"| {lab} | {meth if meth != 'threshold' else '–'} | " + " | ".join(cells) + " |")

    P("")
    P("## 4. Precision per test part (variant ens), the false-call view (#136)")
    P("")
    P("| Model | Factor | part 2 | part 3 | part 4 | part 5 | part 6 |")
    P("|---|---|---|---|---|---|---|")
    for lab, _ in SRC_ALL:
        r = T[lab][0]
        for f in F:
            g = r[(r.factor == f) & (r.method == "ens")] if len(r) else r
            if not len(g):
                continue
            by = {int(s): v for s, v in zip(g.test_sample, g.precision)}
            seeds = r[(r.factor == f) & r.method.str.startswith("single")]
            P(f"| {lab} | {f}x | " + " | ".join(fmt(by.get(s)) for s in (2, 3, 4, 5, 6)) + " |")
    P("")
    P("Single seeds on part 2 (precision of each seed alone):")
    for lab, _ in SRC_ALL:
        r = T[lab][0]
        for f in F:
            g = r[(r.factor == f) & (r.test_sample == 2) & r.method.str.startswith("single")] if len(r) else r
            if len(g):
                P(f"- {lab}, {f}x: " + ", ".join(f"{v:.2f}" for v in g.sort_values("method").precision))

for lab, fol in [(x.split("=", 1)[0], x.split("=", 1)[1]) for x in args.nist]:
    P("")
    P(f"## NIST known-pore test: {lab}")
    ps = f"{fol}/pod_summary.csv"
    if not os.path.exists(ps):
        P(f"(no results yet in `{fol}`)"); continue
    S = pd.read_csv(ps)
    P("")
    P("| Method | Noise level | Factor | Folds | Recall | a90/95 (µm) | CoCr LOPO a90 range | Precision | False calls/mm³ | Verdict |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in S.sort_values(["method", "snr", "factor"]).iterrows():
        P(f"| {r.method} | {int(r.snr)} | {int(r.factor)}x | {int(r.folds)} | {r.recall:.3f} | {a90s(r.a90_95)} | "
          f"{fmt(r.get('cocr_a90_lopo_min'), 1)}–{fmt(r.get('cocr_a90_lopo_max'), 1)} | {r.pooled_precision:.3f} | "
          f"{r.false_calls_per_mm3:.1f} | {r.verdict if isinstance(r.verdict, str) else ''} |")
    P("")
    P(f"Rule S2/S8: transfers if a90/95 at the nominal level lies inside the CoCr LOPO range and precision ≥ 0.70 "
      f"(better than the range counts as 'does not transfer'). Full report: `{fol}/report.txt`.")

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
tmp = args.out + ".tmp"
open(tmp, "w", encoding="utf-8").write("\n".join(L) + "\n")
os.replace(tmp, args.out)
print(f"report written: {args.out} ({len(L)} lines)")
