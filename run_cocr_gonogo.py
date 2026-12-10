"""Final Aim 1 verdict (decisions log #10, #25): U-Net rows from outputs_cocr/train/results.csv; the baseline is,
per fold, whichever tuned threshold (original sweep in train/, extended sweep in train_bext/) scores higher on the
four non-test samples (column obj_nontest, the same objective used to pick each sweep's threshold). Otsu stays as
an extra row. Writes outputs_cocr/train/final_report.txt and final_summary.csv.

Usage: python run_cocr_gonogo.py
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--main", default="outputs_cocr/train/results.csv")
ap.add_argument("--ext", default="outputs_cocr/train_bext/results.csv")
ap.add_argument("--out", default="outputs_cocr/train")
ap.add_argument("--run", default="unet")
args = ap.parse_args()
M = pd.read_csv(args.main)
try:
    E = pd.read_csv(args.ext)
except FileNotFoundError:
    E = M.iloc[0:0]
rows = [M[M.method == args.run], M[M.method == "otsu"]]
picked = []
for (f, k), g in M[M.method == "tuned"].groupby(["factor", "fold"]):
    cand = [g.iloc[0]]
    e = E[(E.method == "tuned") & (E.factor == f) & (E.fold == k)]
    if len(e):
        cand.append(e.iloc[0])
    best = max(cand, key=lambda r: r["obj_nontest"])
    r = best.copy(); r["method"] = "best_tuned"; r["source"] = "ext" if (len(cand) > 1 and best is cand[1]) else "main"
    picked.append(r)
rows.append(pd.DataFrame(picked))
D = pd.concat(rows, ignore_index=True)
NS = D.fold.nunique()
CL = ("enclosed", "truncated")


def summarize(df):
    out = []
    for (f, m), g in df.groupby(["factor", "method"]):
        r = dict(factor=f, method=m, folds=len(g))
        for c in CL:
            for mv in (5, 27):
                k = f"{c}_ge{mv}"
                r[k + "_recall_pooled"] = g[k + "_detected"].sum() / max(g[k + "_n"].sum(), 1)
        r["precision_pooled"] = g.pred_matched.sum() / max(g.pred_pores.sum(), 1)
        r["dice_mean"] = g.dice.mean()
        r["enclosed_ge5_sqrtA_err_med_um"] = g["enclosed_ge5_sqrtA_err_med_um"].median()
        out.append(r)
    return pd.DataFrame(out)


S = summarize(D)
S.to_csv(f"{args.out}/final_summary.csv", index=False)
L = []
P = L.append
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
P("=" * 100)
P("AIM 1 FINAL (decisions log #10, #25): U-Net vs the best tuned threshold over both sweeps, leave-one-sample-out")
P(S.round(3).to_string(index=False))
P("\nPer fold (test sample): which sweep the baseline came from and its threshold")
P(D[D.method == "best_tuned"][["factor", "fold", "test_sample", "source", "choice", "T", "obj_nontest"]].round(3).to_string(index=False))
P("\nPer sample")
P(D[["factor", "method", "fold", "test_sample", "enclosed_ge5_detected", "enclosed_ge5_n", "precision", "dice"]]
  .sort_values(["factor", "fold", "method"]).round(3).to_string(index=False))
P("\nGo/no-go: GO = enclosed recall >= baseline + 0.10, precision and Dice within 0.05, not worse on >= 4 of 5 samples;"
  " BORDERLINE = higher recall with Dice within 0.15; else NO-GO")
for f in sorted(S.factor.unique()):
    c, b = S[(S.factor == f) & (S.method == args.run)], S[(S.factor == f) & (S.method == "best_tuned")]
    if c.empty or b.empty or int(c.folds.iloc[0]) < NS or int(b.folds.iloc[0]) < NS:
        P(f"  {f}x: incomplete, no verdict"); continue
    c, b = c.iloc[0], b.iloc[0]
    du = D[(D.factor == f) & (D.method == args.run)].set_index("fold")
    db = D[(D.factor == f) & (D.method == "best_tuned")].set_index("fold")
    nw = sum(1 for k in du.index if not (du.loc[k, "enclosed_ge5_n"] > 0 and du.loc[k, "enclosed_ge5_recall"] < db.loc[k, "enclosed_ge5_recall"]))
    nc, nb, pc, pb, dc, dbb = (c.enclosed_ge5_recall_pooled, b.enclosed_ge5_recall_pooled, c.precision_pooled,
                               b.precision_pooled, c.dice_mean, b.dice_mean)
    v = ("GO" if nc >= nb + 0.10 and pc >= pb - 0.05 and dc >= dbb - 0.05 and nw >= 4 else
         "BORDERLINE" if nc > nb and dc >= dbb - 0.15 else "NO-GO")
    P(f"  {f}x: enclosed recall {nc:.3f} vs {nb:.3f}; precision {pc:.3f} vs {pb:.3f}; Dice {dc:.3f} vs {dbb:.3f}; "
      f"not worse on {nw}/{NS} samples -> {v}")
P("=" * 100)
txt = "\n".join(L)
print(txt)
open(f"{args.out}/final_report.txt", "w").write(txt + "\n")
