"""Detection reliability (POD) report (decisions log v4, #55, #56, #62).

Reads the per-pore hit/miss tables written by run_cocr_ensemble.py / run_cocr_sweep.py (pores_*.csv.gz), adds the
tuned-threshold baseline (per fold, the baseline used for the Aim 1 verdict, decisions #25/#26, from its saved test
masks), fits POD(a) = logistic in ln(sqrt(area)) per method and factor, and applies the 'too coarse' rule:
a90/95 <= 50 um and pooled precision >= 0.70 (decision #56).

Usage:
  python run_cocr_pod.py --pores_dir outputs_v4/quickwins/folds --rows outputs_v4/quickwins/folds --out /content/results/quickwins/pod
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from poreseg import cocr
from poreseg import cocr_ens as ce
from poreseg import cocr_pod as cp

ap = argparse.ArgumentParser()
ap.add_argument("--pores_dir", default="outputs_v4/quickwins/folds")
ap.add_argument("--rows_dir", default=None, help="folder with rows_*.csv (default: pores_dir)")
ap.add_argument("--out", default="/content/results/quickwins/pod")
ap.add_argument("--data_out", default="outputs_cocr/data")
ap.add_argument("--baseline", default="saved", choices=["saved", "none", "tables"],
                help="saved: score the Aim 1 baseline's saved test masks; tables: baseline pores already in pores_dir")
ap.add_argument("--target_um", type=float, default=50.0)
ap.add_argument("--min_precision", type=float, default=0.70)
ap.add_argument("--group", default="", help="label for this POD run, e.g. quickwins or sweep_real")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
L = []
P = lambda s="": (print(s, flush=True), L.append(str(s)))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

pores = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{args.pores_dir}/pores_*.csv.gz"))], ignore_index=True)
rows = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{args.rows_dir or args.pores_dir}/rows_*.csv"))], ignore_index=True)
if "model" not in pores.columns:
    pores["model"] = args.group or "box"
    rows["model"] = args.group or "box"

# ---------------------------------------------------------------- baseline from its saved test masks
if args.baseline == "saved":
    D = ce.Data(args.data_out, n=1)
    extra_p, extra_r = [], []
    picks = {(2, s): "outputs_cocr/train_bext/pred" for s in cocr.SAMPLE_IDS}       # decision #26
    picks.update({(4, s): "outputs_cocr/train/pred" for s in cocr.SAMPLE_IDS})
    picks[(4, 5)] = "outputs_cocr/train_bext/pred"
    for (f, s), d in picks.items():
        if f not in set(pores.factor):
            continue
        p = f"{d}/best_baseline_f{f}_s{s}.npz"
        if not os.path.exists(p):
            P(f"(baseline mask missing: {p})"); continue
        z = np.load(p)
        m = cocr.unpack(z["mask"], int(z["width"]))
        Dt = D[s]
        Pp = Dt["scorer"].prepare(m)
        h = cp.pore_hits(Dt["scorer"], Pp)
        h["method"] = "threshold"; h["factor"] = f; h["test_sample"] = s; h["model"] = pores.model.iloc[0]
        extra_p.append(h)
        fc = cp.false_calls(Dt["scorer"], Pp, Dt["core_mm3"])
        extra_r.append(dict(method="threshold", factor=f, test_sample=s, model=pores.model.iloc[0], **fc))
        del m, Pp
    if extra_p:
        pores = pd.concat([pores] + extra_p, ignore_index=True)
        rows = pd.concat([rows, pd.DataFrame(extra_r)], ignore_index=True)

# ---------------------------------------------------------------- fits
T = cp.pod_table(pores, ["model", "method", "factor"])
fc = rows.groupby(["model", "method", "factor"]).agg(pred_pores=("pred_pores", "sum"), unmatched=("unmatched", "sum")).reset_index()
fc["precision_pooled"] = 1 - fc.unmatched / fc.pred_pores
T = T.merge(fc, on=["model", "method", "factor"], how="left")
T["meets_rule"] = (T.a90_95 <= args.target_um) & (T.precision_pooled >= args.min_precision)
dense = cp.pod_table(pores[pores.test_sample.isin([2, 4])], ["model", "method", "factor"])
dense = dense.rename(columns={c: c + "_dense" for c in dense.columns if c not in ("model", "method", "factor")})
T = T.merge(dense[["model", "method", "factor", "a90_dense", "a90_95_dense"]], on=["model", "method", "factor"], how="left")
T.to_csv(f"{args.out}/pod_summary.csv", index=False)
pores.to_csv(f"{args.out}/pores_all.csv.gz", index=False)

P("=" * 100)
P(f"DETECTION RELIABILITY (POD, hit/miss, MIL-HDBK-1823A style; decisions log v4 #55/#56) {args.group}")
P("Unit = true enclosed pore in the scored core, all sizes; size = sqrt(area) along the build axis (um).")
P(f"Rule: a90/95 <= {args.target_um:.0f} um and pooled precision >= {args.min_precision:.2f}")
show = ["model", "method", "factor", "n", "hits", "a50", "a90", "a90_95", "a90_lopo_min", "a90_lopo_max", "precision_pooled",
        "pred_pores", "unmatched", "meets_rule", "a90_dense", "a90_95_dense", "converged", "note"]
P(T[show].sort_values(["model", "factor", "method"]).round(3).to_string(index=False))

# 'too coarse' per model and method
P("\nCoarsest factor meeting the rule (factors tested: " + ", ".join(map(str, sorted(T.factor.unique()))) + ")")
for (mo, me), g in T.groupby(["model", "method"]):
    ok = g[g.meets_rule].factor
    P(f"  {mo} / {me}: " + (f"{int(ok.max())}x" if len(ok) else "none") + "  (meets at: " + ", ".join(f"{int(x)}x" for x in sorted(ok)) + ")")

# ---------------------------------------------------------------- curves
a = np.exp(np.linspace(np.log(2), np.log(300), 200))
for mo, gm in T.groupby("model"):
    facs = sorted(gm.factor.unique())
    fig, axes = plt.subplots(1, len(facs), figsize=(4.2 * len(facs), 3.6), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], facs):
        for _, r in gm[gm.factor == f].iterrows():
            if r.method.startswith("single"):
                continue
            ax.plot(a, cp.pod_curve(r, a), label=f"{r.method} (a90 {r.a90:.0f})")
        ax.axhline(0.9, color="k", lw=0.6, ls=":"); ax.axvline(args.target_um, color="r", lw=0.6, ls="--")
        ax.set_xscale("log"); ax.set_title(f"{mo} {f}x"); ax.set_xlabel("sqrt(area) (um)"); ax.grid(alpha=.3)
        ax.legend(fontsize=6)
    axes[0][0].set_ylabel("probability of detection")
    fig.tight_layout(); fig.savefig(f"{args.out}/pod_curves_{mo}.png", dpi=140); plt.close(fig)
P("=" * 100)
open(f"{args.out}/report.txt", "w").write("\n".join(L) + "\n")
