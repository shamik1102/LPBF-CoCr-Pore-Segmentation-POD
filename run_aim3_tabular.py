"""Aim 3, Task 1: tabular baseline. Does a scan-based porosity beat predicting density from printer settings?

Decisions log v3, #29-#40 (all fixed before this script was first run).

Data     LPBF relative-density dataset, Harvard Dataverse doi:10.7910/DVN/VPBQK8, dataset.xlsx sheet "data"
         (1,579 rows, 6 alloys; MD5 checked). Cobalt-chrome is NOT one of the alloys.
Inputs   alloy (one-hot), laser power (W), scan speed (mm/s), hatch spacing (mm), layer thickness (mm),
         volumetric energy density = P / (v * h * t) in J/mm3.
Target   relative density RD (%); porosity = 100 - RD. Predictions are clipped to 0-100 %.
Models   linear regression (ordinary least squares) and gradient boosting (XGBoost with the dataset authors'
         published settings: learning rate 0.01, depth 5, 400 trees; no tuning). 'mean' = zero-skill floor.
         'gb_all' = gradient boosting with all 11 dataset inputs, cross-validation only, for reference.
Unseen   an alloy the model has not seen (the held-out alloy in leave-one-alloy-out, and CoCr) is encoded as an
alloy    equal share of every known alloy.
CV       leave one alloy out (6 folds); random 5-fold (seed 0); 5-fold grouped by source paper (DOI).
CoCr     P = 195 W, t = 0.02 mm, v and h per sample from Kim et al. 2017 Table 1. Truth = NIST non-metal fraction
         of the scored core at 2.5 um; CT = the U-Net's non-metal fraction at 2x (original run, test folds).
         Rule: CT wins if |CT - truth| < |tabular - truth| on at least 4 of the 5 samples (gradient boosting).
Ranking  does predicted porosity order the samples as their energy density does (8 untied pairs)?

Run from the pipeline folder in Colab (CPU is enough, about 2 minutes):  python run_aim3_tabular.py
Writes outputs_aim3/tabular/ (new folder) and data_lpbf/dataset.xlsx (new). Changes no existing file.
"""
import argparse
import hashlib
import itertools
import json
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data_lpbf/dataset.xlsx")
ap.add_argument("--out", default="outputs_aim3/tabular")
ap.add_argument("--cocr_data", default="outputs_cocr/data")
ap.add_argument("--cocr_train", default="outputs_cocr/train")
ap.add_argument("--cocr_ext", default="outputs_cocr/train_bext")
ap.add_argument("--seed_dirs", nargs="*", default=["outputs_cocr/train_seed1", "outputs_cocr/train_seed2"])
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
lines = []
P = lambda s="": (print(s, flush=True), lines.append(str(s)))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

URL = "https://dataverse.harvard.edu/api/access/datafile/10802459"
MD5 = "f262fb1a956874930e8e9fd005d93f05"
TARGET = "RD (%)"
NUM = ["Laser Power (W)", "Scan Speed (mm/s)", "Hatch space (mm)", "Layer thickness (mm)"]
EXTRA_NUM = ["Spot size (mm)", "Geometric Factor"]   # + the D50 column, added after loading (its name holds a mu sign)
EXTRA_CAT = ["Density Measurement Method", "Atmosphere", "Printed Geom."]
VED = "Energy density (J/mm3)"

# ---------------------------------------------------------------- 0. data
if not os.path.exists(args.data):
    os.makedirs(os.path.dirname(args.data), exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "research-client"})
    blob = urllib.request.urlopen(req, timeout=120).read()
    if hashlib.md5(blob).hexdigest() != MD5:
        raise SystemExit("dataset.xlsx: MD5 mismatch, not saved")
    open(args.data, "wb").write(blob)
got = hashlib.md5(open(args.data, "rb").read()).hexdigest()
if got != MD5:
    raise SystemExit(f"{args.data}: MD5 {got} != {MD5}")
D = pd.read_excel(args.data, sheet_name="data")
assert len(D) == 1579 and D[NUM + [TARGET, "Material"]].notna().all().all(), D.shape
EXTRA_NUM.append([c for c in D.columns if str(c).startswith("D50")][0])
D[VED] = D["Laser Power (W)"] / (D["Scan Speed (mm/s)"] * D["Hatch space (mm)"] * D["Layer thickness (mm)"])
ALLOYS = sorted(D["Material"].unique())
y = D[TARGET].to_numpy(float)
P("=" * 100)
P("AIM 3, TASK 1: tabular baseline (decisions log v3, #29-#40)")
P(f"Dataset: {len(D)} rows, MD5 OK. Alloys: " + ", ".join(f"{a} {int((D.Material == a).sum())}" for a in ALLOYS))
P(f"RD (%): mean {y.mean():.2f}, sd {y.std(ddof=1):.2f}, min {y.min():.2f}, max {y.max():.2f}. "
  f"Source papers (DOI): {D.DOI.nunique()}")
P("Input ranges over all rows:")
P(D[NUM + [VED]].describe().loc[["min", "25%", "50%", "75%", "max"]].round(3).to_string())


# ---------------------------------------------------------------- 1. features and models
def onehot(mat, known):
    """One column per alloy in ALLOYS. A known alloy -> 1 in its column. An alloy not in `known`
    (never seen in training) -> an equal share 1/len(known) on every known alloy (decisions log #33)."""
    X = np.zeros((len(mat), len(ALLOYS)))
    share = np.array([1.0 / len(known) if a in known else 0.0 for a in ALLOYS])
    for i, m in enumerate(mat):
        if m in known:
            X[i, ALLOYS.index(m)] = 1.0
        else:
            X[i] = share
    return X


def feats(df, known, full=False):
    cols = [f"alloy_{a}" for a in ALLOYS] + NUM + [VED]
    X = [onehot(list(df["Material"]), known), df[NUM + [VED]].to_numpy(float)]
    if full:
        X.append(df[EXTRA_NUM].to_numpy(float)); cols += EXTRA_NUM
        for c in EXTRA_CAT:
            for v in CATS[c]:
                X.append((df[c] == v).to_numpy(float)[:, None]); cols.append(f"{c}={v}")
    return np.hstack(X), cols


CATS = {c: sorted(D[c].unique()) for c in EXTRA_CAT}


def fit_predict(model, tr, te, known):
    ytr = y[tr]
    if model == "mean":
        return np.full(len(te), ytr.mean())
    full = model == "gb_all"
    Xtr, _ = feats(D.iloc[tr], known, full)
    Xte, _ = feats(D.iloc[te], known, full)
    if model == "linear":
        m = LinearRegression().fit(Xtr, ytr)
    else:
        m = xgb.XGBRegressor(learning_rate=0.01, max_depth=5, n_estimators=400, base_score=float(ytr.mean()),
                             random_state=0, n_jobs=4).fit(Xtr, ytr)
    return np.clip(m.predict(Xte), 0.0, 100.0)


MODELS = ["mean", "linear", "gb", "gb_all"]
idx = np.arange(len(D))
schemes = {
    "leave_one_alloy_out": [(idx[(D.Material != a).to_numpy()], idx[(D.Material == a).to_numpy()]) for a in ALLOYS],
    "random_5fold": list(KFold(5, shuffle=True, random_state=0).split(idx)),
    "grouped_by_paper_5fold": list(GroupKFold(5).split(idx, groups=D["DOI"].to_numpy())),
}

# ---------------------------------------------------------------- 2. cross-validation
rows, by_alloy, preds = [], [], {}
for sname, folds in schemes.items():
    for model in MODELS:
        p = np.full(len(D), np.nan)
        for tr, te in folds:
            known = sorted(set(D["Material"].iloc[tr]))
            p[te] = fit_predict(model, tr, te, known)
        assert not np.isnan(p).any()
        preds[sname, model] = p
        rows.append(dict(scheme=sname, model=model, n=len(D), folds=len(folds), MAE=mean_absolute_error(y, p),
                         R2=r2_score(y, p), median_abs_err=float(np.median(np.abs(y - p)))))
        if sname == "leave_one_alloy_out":
            for a in ALLOYS:
                s = (D.Material == a).to_numpy()
                by_alloy.append(dict(model=model, held_out_alloy=a, n=int(s.sum()), MAE=mean_absolute_error(y[s], p[s]),
                                     R2_within_alloy=r2_score(y[s], p[s]), mean_RD=float(y[s].mean()),
                                     mean_pred=float(p[s].mean())))
CV = pd.DataFrame(rows)
BA = pd.DataFrame(by_alloy)
CV.to_csv(f"{args.out}/cv_metrics.csv", index=False)
BA.to_csv(f"{args.out}/cv_by_alloy.csv", index=False)
cvp = D[["No.", "Material", "DOI"] + NUM + [VED, TARGET]].copy()
for (s, m), p in preds.items():
    cvp[f"pred_{s}_{m}"] = p
cvp.to_csv(f"{args.out}/cv_predictions.csv", index=False)
P("\nCROSS-VALIDATION (RD in %, pooled held-out predictions). mean = zero-skill floor; gb_all = all 11 dataset "
  "inputs, reference only")
P(CV.round(3).to_string(index=False))
P("\nLeave one alloy out, per held-out alloy (R2 within that alloy; negative = worse than that alloy's own mean)")
P(BA[BA.model.isin(["mean", "linear", "gb"])].round(3).to_string(index=False))

# ---------------------------------------------------------------- 3. final models on all rows, SHAP
Xall, cols = feats(D, ALLOYS)
lin = LinearRegression().fit(Xall, y)
gb = xgb.XGBRegressor(learning_rate=0.01, max_depth=5, n_estimators=400, base_score=float(y.mean()),
                      random_state=0, n_jobs=4).fit(Xall, y)
contrib = gb.get_booster().predict(xgb.DMatrix(Xall), pred_contribs=True)   # exact TreeSHAP; last column = bias
sv = contrib[:, :-1]
assert np.allclose(contrib.sum(1), gb.predict(Xall), atol=1e-2), "SHAP values do not sum to the prediction"
na = len(ALLOYS)
grouped = np.column_stack([sv[:, :na].sum(1)] + [sv[:, na + j] for j in range(len(NUM) + 1)])
gnames = ["alloy"] + NUM + [VED]
SH = pd.DataFrame(dict(input=gnames, mean_abs_shap_RD_pct=np.abs(grouped).mean(0))).sort_values(
    "mean_abs_shap_RD_pct", ascending=False)
SH["share"] = SH.mean_abs_shap_RD_pct / SH.mean_abs_shap_RD_pct.sum()
SH.to_csv(f"{args.out}/shap_importance.csv", index=False)
P("\nSHAP importance, gradient boosting fitted on all rows (mean |SHAP|, in RD percentage points; alloy columns summed)")
P(SH.round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.barh(SH.input[::-1], SH.mean_abs_shap_RD_pct[::-1], color="#3b6ea5")
ax.set_xlabel("mean |SHAP| (RD percentage points)"); ax.set_title("Gradient boosting: what drives predicted density")
fig.tight_layout(); fig.savefig(f"{args.out}/shap_bar.png", dpi=150); plt.close(fig)
try:
    import shap
    ex = shap.Explanation(values=sv, base_values=contrib[:, -1], data=Xall, feature_names=cols)
    shap.plots.beeswarm(ex, max_display=12, show=False)
    plt.tight_layout(); plt.savefig(f"{args.out}/shap_beeswarm.png", dpi=150); plt.close()
except Exception as e:  # the shap package only draws the extra plot; the values above do not need it
    P(f"(beeswarm plot skipped: {type(e).__name__}: {e})")
P("\nLinear regression coefficients (all rows): " + ", ".join(f"{c} {v:.4g}" for c, v in zip(cols, lin.coef_))
  + f"; intercept {lin.intercept_:.4g}")

# ---------------------------------------------------------------- 4. CoCr head-to-head
COCR = {2: (1600.0, 0.1), 3: (3200.0, 0.1), 4: (800.0, 0.2), 5: (800.0, 0.4), 6: (3200.0, 0.4)}   # Kim et al. 2017, Table 1
KIM_VED = {2: 60.9, 3: 30.5, 4: 60.9, 5: 30.5, 6: 7.6}
MASSVOL = {2: 1.4, 3: 18.1, 4: 2.1, 5: 10.2, 6: 72.0}   # manufacturer, mass and volume (same table)
S = sorted(COCR)
C = pd.DataFrame({"Material": "CoCr", "Laser Power (W)": 195.0, "Scan Speed (mm/s)": [COCR[s][0] for s in S],
                  "Hatch space (mm)": [COCR[s][1] for s in S], "Layer thickness (mm)": 0.02}, index=S)
C[VED] = C["Laser Power (W)"] / (C["Scan Speed (mm/s)"] * C["Hatch space (mm)"] * C["Layer thickness (mm)"])
for s in S:
    assert abs(C.loc[s, VED] - KIM_VED[s]) < 0.06, (s, C.loc[s, VED])   # reproduces the paper's own column
Xc, _ = feats(C, ALLOYS)                                               # CoCr is unseen: equal share of every alloy
H = pd.DataFrame(index=S)
H.index.name = "sample"
H["scan_speed_mm_s"], H["hatch_mm"], H["energy_density_J_mm3"] = C["Scan Speed (mm/s)"], C["Hatch space (mm)"], C[VED]
H["tab_gb_porosity"] = 100 - np.clip(gb.predict(Xc), 0, 100)
H["tab_linear_porosity"] = 100 - np.clip(lin.predict(Xc), 0, 100)
alt = []
for a in ALLOYS:                                                       # sensitivity: pretend CoCr is each known alloy
    Xa, _ = feats(C.assign(Material=a), ALLOYS)
    alt.append(100 - np.clip(gb.predict(Xa), 0, 100))
alt = np.array(alt)
H["tab_gb_min_over_alloys"], H["tab_gb_max_over_alloys"] = alt.min(0), alt.max(0)
for j, a in enumerate(ALLOYS):
    H[f"tab_gb_as_{a}"] = alt[j]

truth = {s: 100 * json.load(open(f"{args.cocr_data}/summary_s{s}.json"))["porosity_nist_core"] for s in S}
R = pd.read_csv(f"{args.cocr_train}/results.csv")


def ct(df, f, method="unet"):
    g = df[(df.method == method) & (df.factor == f)].set_index("test_sample")
    return {s: 100 * float(g.loc[s, "porosity_pred"]) for s in S}, {s: 100 * float(g.loc[s, "porosity_gt"]) for s in S}


ct2, gt2 = ct(R, 2)
ct4, _ = ct(R, 4)
for s in S:   # the scorer's own ground-truth porosity must be the data notebook's number
    assert abs(gt2[s] - truth[s]) < 1e-6, (s, gt2[s], truth[s])
H["truth_porosity"] = pd.Series(truth)
H["ct_unet_2x_porosity"] = pd.Series(ct2)
H["ct_unet_4x_porosity"] = pd.Series(ct4)
try:   # tuned threshold at 2x, chosen per fold as in run_cocr_gonogo.py (higher obj_nontest of the two sweeps)
    E = pd.read_csv(f"{args.cocr_ext}/results.csv")
    thr = {}
    for s in S:
        cand = [d[(d.method == "tuned") & (d.factor == 2) & (d.test_sample == s)] for d in (R, E)]
        best = max((c.iloc[0] for c in cand if len(c)), key=lambda r: r["obj_nontest"])
        thr[s] = 100 * float(best["porosity_pred"])
    H["ct_threshold_2x_porosity"] = pd.Series(thr)
except Exception as e:
    P(f"(threshold porosity skipped: {type(e).__name__}: {e})")
H["manufacturer_mass_volume_porosity"] = pd.Series(MASSVOL)
for k, d in enumerate(args.seed_dirs, 1):   # extra seeds, if Task 3 has been run
    p = f"{d}/results.csv"
    if os.path.exists(p):
        try:
            H[f"ct_unet_2x_seed{k}_porosity"] = pd.Series(ct(pd.read_csv(p), 2)[0])
        except Exception as e:
            P(f"(seed {k} porosity skipped: {type(e).__name__}: {e})")
H["abs_err_ct"] = (H.ct_unet_2x_porosity - H.truth_porosity).abs()
H["abs_err_tab_gb"] = (H.tab_gb_porosity - H.truth_porosity).abs()
H["abs_err_tab_linear"] = (H.tab_linear_porosity - H.truth_porosity).abs()
H["ct_wins_vs_gb"] = H.abs_err_ct < H.abs_err_tab_gb
H["ct_wins_vs_linear"] = H.abs_err_ct < H.abs_err_tab_linear
H.to_csv(f"{args.out}/cocr_head_to_head.csv")

P("\n" + "=" * 100)
P("CoCr HEAD-TO-HEAD (porosity in % of the scored core; settings from Kim et al. 2017 Table 1; 195 W, 0.02 mm layers)")
P("Check: the U-Net pooled 2x enclosed-pore recall recomputed from results.csv = "
  f"{R[(R.method == 'unet') & (R.factor == 2)].enclosed_ge5_detected.sum() / R[(R.method == 'unet') & (R.factor == 2)].enclosed_ge5_n.sum():.3f} "
  "(Aim 1 report: 0.739); the scorer's ground-truth porosity equals the data notebook's for all 5 samples.")
P("Where the CoCr settings sit in the training data (share of the 1,579 rows at or below the CoCr value):")
for c in NUM + [VED]:
    P(f"  {c}: training range {D[c].min():.4g} to {D[c].max():.4g}; CoCr " + ", ".join(
        f"s{s} {C.loc[s, c]:.4g} ({(D[c] <= C.loc[s, c]).mean():.0%})" for s in S))
P(f"  lowest RD in the training data: {y.min():.1f}% (porosity {100 - y.min():.1f}%); rows with RD < 80%: {int((y < 80).sum())}")
show = ["scan_speed_mm_s", "hatch_mm", "energy_density_J_mm3", "truth_porosity", "ct_unet_2x_porosity", "tab_gb_porosity",
        "tab_linear_porosity", "abs_err_ct", "abs_err_tab_gb", "abs_err_tab_linear", "ct_wins_vs_gb", "ct_wins_vs_linear"]
P(H[show].round(3).to_string())
P("\nOther columns (not used for the verdict)")
P(H[[c for c in H.columns if c not in show]].round(3).to_string())
n_gb, n_lin = int(H.ct_wins_vs_gb.sum()), int(H.ct_wins_vs_linear.sum())
P(f"\nRULE (fixed beforehand): CT wins if its absolute error is smaller on at least 4 of 5 samples.")
P(f"  vs gradient boosting: CT closer on {n_gb}/5 -> {'CT WINS' if n_gb >= 4 else 'CT DOES NOT WIN'}"
  f"  (mean abs error: CT {H.abs_err_ct.mean():.3f}, gradient boosting {H.abs_err_tab_gb.mean():.3f} points)")
P(f"  vs linear regression: CT closer on {n_lin}/5 -> {'CT WINS' if n_lin >= 4 else 'CT DOES NOT WIN'}"
  f"  (linear {H.abs_err_tab_linear.mean():.3f} points)")


def ranking(name, col):
    v, e = H[col], H.energy_density_J_mm3
    ok = bad = tie = 0
    detail = []
    for a, b in itertools.combinations(S, 2):
        if abs(e[a] - e[b]) < 1e-6:
            tie += 1
            detail.append(f"s{a}=s{b} in energy: {v[a]:.2f} vs {v[b]:.2f}")
            continue
        lo, hi = (a, b) if e[a] < e[b] else (b, a)       # lo has the lower energy density
        if v[lo] > v[hi]:
            ok += 1
        else:
            bad += 1
            detail.append(f"WRONG ORDER s{lo} (E {e[lo]:.1f}) {v[lo]:.2f} <= s{hi} (E {e[hi]:.1f}) {v[hi]:.2f}")
    rho = stats.spearmanr(-e.to_numpy(), v.to_numpy()).statistic
    P(f"  {name}: {ok}/{ok + bad} untied pairs in the right order -> {'PASS' if bad == 0 else 'FAIL'}; "
      f"Spearman rho (porosity vs lower energy) {rho:.3f}; " + "; ".join(detail))
    return dict(source=name, pairs_right=ok, pairs_untied=ok + bad, passed=bad == 0, spearman=rho)


P("\nRANKING TEST: lower energy density should mean higher porosity (2 and 4 tie at 60.9, 3 and 5 at 30.5 J/mm3)")
rk = [ranking(n, c) for n, c in (("tabular gradient boosting", "tab_gb_porosity"), ("tabular linear", "tab_linear_porosity"),
                                 ("truth (2.5 um)", "truth_porosity"), ("CT U-Net 2x", "ct_unet_2x_porosity"),
                                 ("manufacturer mass/volume", "manufacturer_mass_volume_porosity"))]
pd.DataFrame(rk).to_csv(f"{args.out}/ranking.csv", index=False)
P("=" * 100)
open(f"{args.out}/report.txt", "w").write("\n".join(lines) + "\n")
json.dump(dict(md5=got, rows=len(D), alloys={a: int((D.Material == a).sum()) for a in ALLOYS},
               xgboost=xgb.__version__), open(f"{args.out}/dataset_check.json", "w"), indent=1)
print("done")
