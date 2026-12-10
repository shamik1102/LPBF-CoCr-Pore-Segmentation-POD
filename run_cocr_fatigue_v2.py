"""Week 4, Aim 2 on CoCr (v2, decisions log #21: sample 6, about 75% non-metal, is left out; samples whose
NIST non-metal far exceeds their enclosed pores (an interconnected lack-of-fusion network, samples 3 and 5)
are reported with a warning that the enclosed-pore estimate is unconservative): per-pore sqrt(area), Murakami fatigue limits, Gumbel extrapolation (ASTM E2283 style).

Usage (Colab, CPU High-RAM is enough, about 10 minutes):
  python run_cocr_fatigue.py                     # default HV 382, sweep 300-450
  python run_cocr_fatigue.py --hv 353            # e.g. the value from UTS

Follows run_fatigue.py (TH1), changed as the decisions log fixes for CoCr (#6, #11):
  * every pore lies inside the metal (the field of view holds no part surface), so all pores use
    Murakami's internal constant C = 1.56 and there is no roughness family;
  * pores cut by the field-of-view circle or a z-end ('truncated', true size unknown) are left out,
    as are pores whose centroid is in the 60 um guard band; for a prediction the same is decided
    from its own geometry (touches the circle or a z-end = truncated);
  * one Gumbel fit per sample (process parameters differ): the core is split into --blocks z-blocks,
    the largest sqrt(area) per block is fitted by maximum likelihood and read off at the return period
    T = target volume / block metal volume; 90% interval by bootstrapping the blocks.
sigma_w = 1.56 (HV + 120) / sqrt(area)^(1/6) (MPa, um), capped at the defect-free limit 1.6 HV.
sqrt(area) = the pore's area projected on the plane perpendicular to the build axis (z), as for TH1.

Hardness default 382 HV: EOS CobaltChrome MP1 datasheet (EOS M 290, 40 um layers), 39 HRC as manufactured
(24 samples), converted with the ASTM E140 table. Cross-check: as-built vertical UTS 1220 MPa from the same
datasheet gives 353 HV via Pavlina & Van Tyne (2008). NIST's cylinders were built on an EOS M270 at 20 um
layers with unoptimised parameters, so neither value was measured on these parts: hence the sweep.
Murakami's fit is usually trusted up to about HV 400.

Sources: truth = the 2.5 um enclosed pores (outputs_cocr/data/labels_s{n}.npz); unet_f{f} and
best_baseline_f{f} = each sample's test-fold mask from outputs_cocr/train/pred/ (every sample is the test
sample of exactly one fold, so every sample has one prediction per method and factor).
Aim-2 check reported alongside the Aim-1 verdict (decisions log #10): is the extrapolated sqrt(area)
within +/-10% of the truth's, per sample?
Writes outputs_cocr/fatigue/: defects.csv, fatigue_summary.csv, gumbel.csv, hv_sweep.csv, report.txt,
fatigue_limits.png, gumbel_plot.png.
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import stats

from poreseg import cocr
from poreseg import cocr_train as ct
from poreseg.labels import ST6

ap = argparse.ArgumentParser()
ap.add_argument("--data_out", default="outputs_cocr/data")
ap.add_argument("--train_out", default="outputs_cocr/train")
ap.add_argument("--out", default="outputs_cocr/fatigue")
ap.add_argument("--samples", type=int, nargs="+", default=[2, 3, 4, 5])
ap.add_argument("--network_ratio", type=float, default=2.0,
                help="warn if NIST non-metal porosity exceeds this multiple of the enclosed-pore porosity")
ap.add_argument("--factors", type=int, nargs="+", default=[2, 4])
ap.add_argument("--methods", nargs="+", default=["unet", "best_baseline"])
ap.add_argument("--hv", type=float, default=382.0)
ap.add_argument("--hv_sweep", type=float, nargs="+", default=[300, 325, 350, 382, 400, 425, 450])
ap.add_argument("--min_vox", type=int, default=5)
ap.add_argument("--blocks", type=int, default=10)
ap.add_argument("--target_mm3", type=float, default=150.0)
ap.add_argument("--boot", type=int, default=500)
ap.add_argument("--match_tol", type=float, default=0.10)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
lines = []
P = lambda s="": (print(s, flush=True), lines.append(s))
rng = np.random.default_rng(0)
C_INT = 1.56


def sigma_w(sa, hv):
    s = C_INT * (hv + 120.0) / np.power(np.maximum(sa, 1e-6), 1.0 / 6.0)
    return np.minimum(s, 1.6 * hv)


def defect_table(mask, s, vox, source):
    """One row per 6-connected component >= min_vox: sqrt(area) (xy projection), centroid z,
    whether it is usable for fatigue (centroid in core, not touching the circle or a z-end)."""
    lab = np.empty(mask.shape, np.int32)
    ndi.label(mask, structure=ST6, output=lab)
    Z = mask.shape[0]
    rows = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        m = lab[sl] == i
        n = int(m.sum())
        if n < args.min_vox:
            continue
        proj = m.any(0)
        py, px = np.nonzero(proj)
        dmin = float(cocr.radial_dist_px(s, py + sl[1].start, px + sl[2].start).min())
        dc = float(cocr.radial_dist_px(s, sl[1].start + py.mean(), sl[2].start + px.mean())) * vox
        zz = np.nonzero(m.any((1, 2)))[0] + sl[0].start
        trunc = bool(sl[0].start == 0 or sl[0].stop == Z or dmin <= 0.5)
        rows.append(dict(source=source, sample=s, voxels=n, sqrt_area_um=float(np.sqrt(proj.sum())) * vox,
                         z=int(round(zz.mean())), dist_centroid_um=dc, in_core=dc >= cocr.GUARD_UM,
                         truncated=trunc, use=(dc >= cocr.GUARD_UM) and not trunc))
    return rows


def gumbel_at(x, T):
    if np.ptp(x) <= 0:
        return float(x[0]), float(x[0]), 0.0
    loc, scale = stats.gumbel_r.fit(x)
    return loc + scale * -np.log(-np.log(1.0 - 1.0 / T)), loc, scale


# ---------------------------------------------------------------- defect tables
defects, blocks = [], {}
for s in args.samples:
    solid, pores, trunc, vox = ct.load_labels(f"{args.data_out}/labels_s{s}.npz")
    Z = solid.shape[0]
    core = cocr.circle_mask(s, solid.shape[1:], cocr.guard_px(s))
    edges = np.linspace(0, Z, args.blocks + 1).round().astype(int)
    vol_mm3 = [float(solid[a:b][:, core].sum()) * vox ** 3 * 1e-9 for a, b in zip(edges[:-1], edges[1:])]
    blocks[s] = dict(edges=edges, vol_mm3=vol_mm3, vox=vox)
    defects += defect_table(pores, s, vox, "truth")
    for f in args.factors:
        for m in args.methods:
            p = f"{args.train_out}/pred/{m}_f{f}_s{s}.npz"
            if not os.path.exists(p):
                log(f"missing {p}: skipping {m} {f}x for sample {s}")
                continue
            Pm = np.load(p)
            defects += defect_table(cocr.unpack(Pm["mask"], int(Pm["width"])), s, vox, f"{m}_f{f}")
    log(f"sample {s}: {sum(d['sample'] == s for d in defects)} defects (>= {args.min_vox} voxels, all sources)")
    del solid, pores, trunc
D = pd.DataFrame(defects)
D.to_csv(f"{args.out}/defects.csv", index=False)
sources = ["truth"] + [f"{m}_f{f}" for f in args.factors for m in args.methods]
MIN_SA = {s: float(np.sqrt(2)) * blocks[s]["vox"] for s in args.samples}

# ---------------------------------------------------------------- per sample x source
summ, gum = [], []
for s in args.samples:
    B = blocks[s]
    V0 = float(np.mean(B["vol_mm3"]))
    T = args.target_mm3 / V0
    for src in sources:
        d = D[(D["sample"] == s) & (D.source == src) & D.use]
        if src != "truth" and not ((D["sample"] == s) & (D.source == src)).any():
            continue
        bm = []
        for a, b in zip(B["edges"][:-1], B["edges"][1:]):
            v = d[(d.z >= a) & (d.z < b)].sqrt_area_um
            bm.append(float(v.max()) if len(v) else MIN_SA[s])
        bm = np.array(bm)
        xT, loc, scale = gumbel_at(bm, T)
        boots = [gumbel_at(q, T)[0] for q in (rng.choice(bm, len(bm), replace=True) for _ in range(args.boot)) if np.ptp(q) > 0]
        lo, hi = np.percentile(boots, [5, 95]) if boots else (np.nan, np.nan)
        mx = float(d.sqrt_area_um.max()) if len(d) else MIN_SA[s]
        summ.append(dict(sample=s, source=src, hv=args.hv, n_pores=len(d), max_sqrtA_um=mx,
                         specimen_sigma_w=float(sigma_w(mx, args.hv)), extrap_sqrtA_um=xT,
                         extrap_sqrtA_lo_um=lo, extrap_sqrtA_hi_um=hi,
                         part_sigma_w=float(sigma_w(xT, args.hv)), part_sigma_w_lo=float(sigma_w(hi, args.hv)),
                         part_sigma_w_hi=float(sigma_w(lo, args.hv)), block_mm3=V0, T=T,
                         empty_blocks=int((bm <= MIN_SA[s]).sum())))
        gum.append(dict(sample=s, source=src, loc=loc, scale=scale, T=T, extrap_sqrtA_um=xT, block_max=list(np.round(bm, 3))))
S = pd.DataFrame(summ)
G = pd.DataFrame(gum)
tr = S[S.source == "truth"].set_index("sample")
S["extrap_rel_err"] = [r.extrap_sqrtA_um / tr.loc[r["sample"], "extrap_sqrtA_um"] - 1 for _, r in S.iterrows()]
S["specimen_err_MPa"] = [r.specimen_sigma_w - tr.loc[r["sample"], "specimen_sigma_w"] for _, r in S.iterrows()]
S["part_err_MPa"] = [r.part_sigma_w - tr.loc[r["sample"], "part_sigma_w"] for _, r in S.iterrows()]
S["within_tol"] = S.extrap_rel_err.abs() <= args.match_tol
import json
NET = {}
for s in args.samples:
    g = json.load(open(f"{args.data_out}/summary_s{s}.json"))
    NET[s] = (g["porosity_nist_core"], g["porosity_enclosed_core"],
              g["porosity_nist_core"] > args.network_ratio * max(g["porosity_enclosed_core"], 1e-12))
S["porosity_nist_core"] = S["sample"].map(lambda s: NET[s][0])
S["porosity_enclosed_core"] = S["sample"].map(lambda s: NET[s][1])
S["valid"] = S["sample"].map(lambda s: "WARNING: interconnected network, unconservative" if NET[s][2] else "valid")
S.to_csv(f"{args.out}/fatigue_summary.csv", index=False)
G.to_csv(f"{args.out}/gumbel.csv", index=False)

H = pd.DataFrame([dict(sample=r["sample"], source=r.source, hv=hv, specimen_sigma_w=float(sigma_w(r.max_sqrtA_um, hv)),
                       part_sigma_w=float(sigma_w(r.extrap_sqrtA_um, hv)))
                  for _, r in S.iterrows() for hv in sorted(set(args.hv_sweep) | {args.hv})])
H.to_csv(f"{args.out}/hv_sweep.csv", index=False)

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(11, 4.5))
w = 0.8 / len(sources)
xs = np.arange(len(args.samples))
for i, src in enumerate(sources):
    d = S[S.source == src].set_index("sample").reindex(args.samples)
    err = np.vstack([d.part_sigma_w - d.part_sigma_w_lo, d.part_sigma_w_hi - d.part_sigma_w])
    ax.bar(xs + (i - (len(sources) - 1) / 2) * w, d.part_sigma_w, w, yerr=err, capsize=2, label=src)
ax.axhline(1.6 * args.hv, color="k", ls=":", lw=1, label=f"defect-free 1.6 HV = {1.6 * args.hv:.0f}")
ax.set_xticks(xs); ax.set_xticklabels([f"sample {s}" for s in args.samples])
ax.set_ylabel("fatigue limit (MPa)")
ax.set_title(f"Extrapolated to {args.target_mm3:.0f} mm3 (internal pores, C = 1.56, HV {args.hv:.0f}; 90% bootstrap)")
ax.legend(fontsize=7, ncol=3)
fig.tight_layout(); fig.savefig(f"{args.out}/fatigue_limits.png", dpi=140); plt.close(fig)

fig, axes = plt.subplots(1, len(args.samples), figsize=(3.6 * len(args.samples), 3.6), sharey=True, squeeze=False)
for ax, s in zip(axes[0], args.samples):
    for src in sources:
        r = G[(G["sample"] == s) & (G.source == src)]
        if r.empty:
            continue
        r = r.iloc[0]
        bm = np.sort(np.array(r.block_max)); n = len(bm)
        yv = -np.log(-np.log(np.arange(1, n + 1) / (n + 1)))
        p = ax.plot(yv, bm, "o", ms=3)[0]
        yy = np.linspace(yv.min(), -np.log(-np.log(1 - 1 / r["T"])), 50)
        ax.plot(yy, r["loc"] + r["scale"] * yy, "-" if src == "truth" else "--", color=p.get_color(), label=src)
    ax.set_title(f"sample {s}", fontsize=9); ax.set_xlabel("-ln(-ln F)"); ax.grid(alpha=.3)
axes[0][0].set_ylabel("largest sqrt(area) per block (um)"); axes[0][0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(f"{args.out}/gumbel_plot.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- report
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
P("=" * 100)
P(f"AIM 2 on CoCr: internal pores only (C = 1.56), HV {args.hv:.0f}, defect-free limit {1.6 * args.hv:.0f} MPa; "
  f"pores < {args.min_vox} voxels, truncated pores and pores in the 60 um guard band left out")
P(f"Gumbel per sample: {args.blocks} z-blocks, extrapolated to {args.target_mm3:.0f} mm3")
P("\nVALIDITY (decisions log #21): Murakami assumes discrete defects in dense metal")
for s in args.samples:
    P(f"  sample {s}: NIST non-metal {NET[s][0]:.2%} of the core vs enclosed pores {NET[s][1]:.2%} -> "
      + ("WARNING: most porosity is one interconnected lack-of-fusion network, left out here; these fatigue "
         "limits are UNCONSERVATIVE (too high)" if NET[s][2] else "valid (discrete pores)"))
P("  sample 6 (about 75% non-metal) is not a dense part and is left out of Aim 2")
P("\nPER SAMPLE: largest pore in the scanned core, and the extrapolated largest pore (um); fatigue limits (MPa)")
P(S[["sample", "source", "n_pores", "max_sqrtA_um", "specimen_sigma_w", "extrap_sqrtA_um", "extrap_sqrtA_lo_um",
     "extrap_sqrtA_hi_um", "part_sigma_w", "part_sigma_w_lo", "part_sigma_w_hi", "empty_blocks"]].round(1).to_string(index=False))
P("\nERROR AGAINST THE 2.5 um TRUTH (MPa, estimate minus truth; negative = conservative) and the Aim-2 check "
  f"(extrapolated sqrt(area) within +/-{args.match_tol:.0%} of the truth)")
E = S[S.source != "truth"]
P("  (the +/-10% check counts only samples marked valid above: " + ", ".join(
    f"{src} {int(g[g.valid == 'valid'].within_tol.sum())}/{int((g.valid == 'valid').sum())}" for src, g in E.groupby("source")) + ")")
P(E[["sample", "source", "specimen_err_MPa", "part_err_MPa", "extrap_rel_err", "within_tol"]].round(3).to_string(index=False))
P("\n  samples within tolerance: " + ", ".join(f"{src} {int(g.within_tol.sum())}/{len(g)}" for src, g in E.groupby("source")))
P("\nHARDNESS SWEEP: part-size fatigue limit (MPa)")
P(H.pivot_table(index=["sample", "source"], columns="hv", values="part_sigma_w").round(0).to_string())
P("=" * 100)
open(f"{args.out}/report.txt", "w").write("\n".join(lines) + "\n")
log("done")
