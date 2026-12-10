"""Week 4, CoCr data (v2: raw and segmented slices matched by image number; v1 stopped on sample 5,
whose segmented zip has 749 images while README Table 1 says 750): TH1 reproduction check, then labels and pore statistics for each CoCr sample.

Usage (Colab, High-RAM; GPU not needed):
  python run_cocr_data.py --zips /content/cocr_zips --work /content/cocr_data --out outputs_cocr/data

Step 0 (TH1 check, needs /content/data and outputs/labels.npz from week 1): rebuilds the TH1 pore
table with the new voxel-size-aware code (poreseg.cocr.pore_table) and stops unless it matches
labels.pore_table exactly and gives 4,882 pore voxels, 418 pores and 30 internal pores.

Then for each sample (decisions log #5, #6):
  * voxel size: from NIST's README table (the TIFF tags are printed to show they carry none);
  * labels: the enclosed-pore rule on NIST's metal mask (pores), the rest of NIST's non-metal
    inside the circle (truncated: cut by the field-of-view circle or the z-ends), and NIST's own
    non-metal as given (pores + truncated), compared side by side;
  * core: pores count only if their centroid is at least 60 um inside NIST's circle;
  * pore counts and size distributions; a check for any real part surface inside the circle;
  * grey levels of the raw scan (metal median, noise, pore contrast) for Aim 1's noise target.
Writes to --out:
  labels_s{n}.npz      packed solid / pores / truncated masks + shape, voxel size, mask circle
  pores_s{n}.csv       one row per pore (class enclosed or truncated)
  data_summary.csv     one row per sample
  size_hist.png        sqrt(area) distributions; slices_s{n}.png  a mid slice with labels
  report.txt           everything printed at the end
and the raw volume to --work/raw_s{n}.npy (uint16, local disk only, for the Aim 1 notebook).
Samples whose outputs already exist are skipped (add --force to redo them).
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from poreseg import cocr, labels
from poreseg.labels import ST6


def load_numbered(zip_path, keep=None):
    """Like cocr.load_stack, but returns (volume, image numbers) and can keep only given numbers."""
    import io, re, zipfile
    import tifffile
    with zipfile.ZipFile(zip_path) as zf:
        ent = sorted((int(re.search(r"_(\d+)\.tiff?$", n, re.I).group(1)), n) for n in zf.namelist()
                     if re.search(r"_(\d+)\.tiff?$", n, re.I))
        if keep is not None:
            ent = [e for e in ent if e[0] in keep]
        first = tifffile.imread(io.BytesIO(zf.read(ent[0][1])))
        vol = np.empty((len(ent),) + first.shape, first.dtype)
        for k, (_, n) in enumerate(ent):
            vol[k] = first if k == 0 else tifffile.imread(io.BytesIO(zf.read(n)))
    return vol, [i for i, _ in ent]

ap = argparse.ArgumentParser()
ap.add_argument("--zips", default="/content/cocr_zips")
ap.add_argument("--work", default="/content/cocr_data")
ap.add_argument("--out", default="outputs_cocr/data")
ap.add_argument("--samples", type=int, nargs="+", default=list(cocr.SAMPLE_IDS))
ap.add_argument("--th1_data", default="/content/data")
ap.add_argument("--th1_out", default="outputs")
ap.add_argument("--skip_th1", action="store_true")
ap.add_argument("--force", action="store_true")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
os.makedirs(args.work, exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
lines = []
P = lambda s="": (print(s, flush=True), lines.append(s))
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- 0. TH1 reproduction
if not args.skip_th1:
    from poreseg import data
    L = np.load(f"{args.th1_out}/labels.npz")
    pores_t, solid_t = L["pores"], L["solid"]
    _, seg_full, _ = data.load(args.th1_data)
    pores_re, _ = labels.make_labels(seg_full)
    del seg_full
    _, old = labels.pore_table(pores_t, solid_t)
    _, new = cocr.pore_table(pores_t, solid_t, data.VOXEL_UM)
    same_rows = old == new
    n_int = sum(r["internal"] for r in new)
    ok = (bool((pores_re == pores_t).all()) and int(pores_t.sum()) == 4882 and len(new) == 418
          and n_int == 30 and same_rows)
    P("=" * 100)
    P(f"TH1 CHECK: labels rebuilt from NIST seg equal outputs/labels.npz: {bool((pores_re == pores_t).all())}; "
      f"{int(pores_t.sum())} pore voxels (expect 4882), {len(new)} pores (expect 418), {n_int} internal (expect 30); "
      f"new pore_table identical to labels.pore_table: {same_rows} -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("TH1 reproduction failed: do not trust the new code")
    del pores_t, solid_t, pores_re, old, new

# ---------------------------------------------------------------- per sample
summ_rows = []
for s in args.samples:
    p = cocr.SAMPLES[s]
    vox = p["voxel_um"]
    lab_path, csv_path = f"{args.out}/labels_s{s}.npz", f"{args.out}/pores_s{s}.csv"
    raw_path = f"{args.work}/raw_s{s}.npy"
    js_path = f"{args.out}/summary_s{s}.json"
    if not args.force and all(os.path.exists(q) for q in (lab_path, csv_path, js_path)):
        log(f"sample {s}: outputs exist, skipping (use --force to redo)")
        summ_rows.append(json.load(open(js_path)))
        continue
    raw_zip, seg_zip = (f"{args.zips}/{n}" for n in cocr.zip_names(s))
    tags = cocr.tiff_voxel_tags(raw_zip)
    import zipfile, re
    raw_nums = sorted(int(re.search(r"_(\d+)\.tiff?$", n, re.I).group(1)) for n in zipfile.ZipFile(raw_zip).namelist()
                      if re.search(r"_(\d+)\.tiff?$", n, re.I))
    seg_all, seg_nums = load_numbered(seg_zip)
    common = sorted(set(raw_nums) & set(seg_nums))
    slice_note = (f"raw images {raw_nums[0]}-{raw_nums[-1]} ({len(raw_nums)}), segmented {seg_nums[0]}-{seg_nums[-1]} "
                  f"({len(seg_nums)}); README says {p['n_images']}; using the {len(common)} images in both "
                  f"(missing from segmented: {sorted(set(raw_nums) - set(seg_nums))[:10]}, "
                  f"missing from raw: {sorted(set(seg_nums) - set(raw_nums))[:10]})")
    log(f"sample {s}: {slice_note}")
    seg = seg_all[[seg_nums.index(i) for i in common]] if len(common) != len(seg_nums) else seg_all
    del seg_all
    vals = np.unique(seg[:: max(1, seg.shape[0] // 20)])
    log(f"sample {s}: seg {seg.shape} {seg.dtype}, values {vals.tolist()}, voxel {vox} um (README), TIFF tags {tags}")
    assert set(vals.tolist()) <= {0, 255}, f"unexpected segmentation values {vals}"
    Z, H, W = seg.shape
    solid, pores, trunc, circ = cocr.make_labels(seg, s)
    del seg
    core = cocr.circle_mask(s, (H, W), cocr.guard_px(s))
    circ_vox, core_vox = int(circ.sum()) * Z, int(core.sum()) * Z

    _, rows_e = cocr.pore_table(pores, solid, vox, circle=s)
    lab_t, rows_t = cocr.pore_table(trunc, solid, vox, circle=s)
    for r in rows_e:
        r["cls"] = "enclosed"
    for r in rows_t:
        r["cls"] = "truncated"
    D = pd.DataFrame(rows_e + rows_t)
    D.insert(0, "sample", s)
    D.to_csv(csv_path, index=False)

    # is there a real part surface inside the circle? A free surface would show as a very large
    # truncated non-metal region inside the core, or slices with a large non-metal share.
    big = max((r["voxels"] for r in rows_t), default=0)
    big_core = max((r["voxels"] for r in rows_t if r["in_core"]), default=0)
    nm_core = np.array([(~solid[z][core]).mean() for z in range(Z)])
    del lab_t

    # NIST's own non-metal (pores + truncated) vs the enclosed rule, inside the core
    nist_core = int((trunc[:, core]).sum() + (pores[:, core]).sum())
    enc_core = int(pores[:, core].sum())

    raw, _ = load_numbered(raw_zip, keep=set(common))
    assert raw.shape == (Z, H, W), (raw.shape, (Z, H, W))
    np.save(raw_path, raw)
    g = cocr.grey_stats(raw, solid, pores, core, rng)
    log(f"sample {s}: grey levels {json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in g.items()})}")

    # mid-slice figure: the slice with the most enclosed-pore area in the core
    zs = int(np.argmax(pores[:, core].sum(1))) if pores.any() else Z // 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    img = raw[zs].astype(np.float32)
    lo, hi = np.percentile(img[circ], [1, 99.5])
    for ax, (zoom, ttl) in zip(axes, [(None, "whole slice"), (True, "zoom on the largest enclosed pore")]):
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.contour(circ, [0.5], colors="#eb6834", linewidths=0.8)
        ax.contour(core, [0.5], colors="#eb6834", linewidths=0.8, linestyles="--")
        if pores[zs].any():
            ax.contour(pores[zs], [0.5], colors="#1baf7a", linewidths=0.9)
        if trunc[zs].any():
            ax.contour(trunc[zs], [0.5], colors="#d6402a", linewidths=0.6)
        if zoom and rows_e:
            r = max((q for q in rows_e if q["z0"] <= zs < q["z1"]), key=lambda q: q["voxels"], default=None)
            if r:
                cy, cx, w = (r["y0"] + r["y1"]) // 2, (r["x0"] + r["x1"]) // 2, max(40, r["y1"] - r["y0"], r["x1"] - r["x0"])
                ax.set_xlim(cx - w, cx + w); ax.set_ylim(cy + w, cy - w)
        ax.set_title(f"sample {s}, slice {zs}: {ttl}", fontsize=9); ax.axis("off")
    fig.suptitle("green = enclosed pore, red = truncated (cut by circle or z-end), orange = NIST mask, "
                 "dashed = 60 um guard band", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{args.out}/slices_s{s}.png", dpi=110); plt.close(fig)

    np.savez_compressed(lab_path, solid=cocr.pack(solid), pores=cocr.pack(pores), trunc=cocr.pack(trunc),
                        shape=np.array([Z, H, W]), width=W, voxel_um=vox,
                        circle=np.array([p["mask_d"], p["cx"], p["cy"]]), guard_um=cocr.GUARD_UM)
    E = D[(D.cls == "enclosed") & D.in_core]
    E5 = E[E.voxels >= 5]
    T = D[(D.cls == "truncated") & D.in_core]
    q = lambda x, f: float(x.quantile(f)) if len(x) else np.nan
    row = dict(sample=s, slice_note=slice_note, voxel_um=vox, kv=p["kv"], Z=Z, H=H, W=W, tiff_has_resolution_tag=tags.get("XResolution", "(1, 1)") != "(1, 1)",
               core_mm3=core_vox * vox ** 3 * 1e-9, circle_mm3=circ_vox * vox ** 3 * 1e-9,
               porosity_nist_core=nist_core / core_vox, porosity_enclosed_core=enc_core / core_vox,
               share_nist_void_enclosed=enc_core / nist_core if nist_core else np.nan,
               n_enclosed=len(rows_e), n_enclosed_core=len(E), n_enclosed_core_ge5=len(E5),
               n_enclosed_core_ge27=int((E.voxels >= 27).sum()),
               n_truncated=len(rows_t), n_truncated_core=len(T), n_truncated_core_ge5=int((T.voxels >= 5).sum()),
               n_touch_z_end=int(D.touches_z_end.sum()),
               sqrtA_med_um=q(E5.sqrt_area_um, .5), sqrtA_p90_um=q(E5.sqrt_area_um, .9),
               sqrtA_p99_um=q(E5.sqrt_area_um, .99), sqrtA_max_um=float(E5.sqrt_area_um.max()) if len(E5) else np.nan,
               eqd_med_um=q(E5.eq_diam_um, .5),
               trunc_sqrtA_max_core_um=float(T.sqrt_area_um.max()) if len(T) else np.nan,
               largest_truncated_vox=big, largest_truncated_core_vox=big_core,
               nonmetal_core_slice_median=float(np.median(nm_core)), nonmetal_core_slice_max=float(nm_core.max()),
               **g)
    json.dump(row, open(js_path, "w"), indent=1, default=float)
    summ_rows.append(row)
    log(f"sample {s}: {len(E5)} enclosed pores >= 5 voxels in the core, {len(T)} truncated in the core; "
        f"porosity (core) NIST {row['porosity_nist_core']:.2e}, enclosed {row['porosity_enclosed_core']:.2e}")
    del raw, solid, pores, trunc, D

# ---------------------------------------------------------------- summary
S = pd.DataFrame(summ_rows).sort_values("sample")
S.to_csv(f"{args.out}/data_summary.csv", index=False)
A = pd.concat([pd.read_csv(f"{args.out}/pores_s{s}.csv") for s in S["sample"]], ignore_index=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
bins = np.logspace(np.log10(2), np.log10(max(A.sqrt_area_um.max(), 10) * 1.1), 40)
for s in S["sample"]:
    e = A[(A["sample"] == s) & (A.cls == "enclosed") & A.in_core & (A.voxels >= 5)]
    axes[0].hist(e.sqrt_area_um, bins=bins, histtype="step", lw=1.4, label=f"sample {s} (n={len(e)})")
    t = A[(A["sample"] == s) & (A.cls == "truncated") & A.in_core & (A.voxels >= 5)]
    axes[1].hist(t.sqrt_area_um, bins=bins, histtype="step", lw=1.4, label=f"sample {s} (n={len(t)})")
for ax, ttl in zip(axes, ["enclosed pores, >= 5 voxels, core", "truncated (cut by circle or z-end), >= 5 voxels, core"]):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sqrt(area) of xy projection (um)")
    ax.set_ylabel("count"); ax.set_title(ttl, fontsize=9); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{args.out}/size_hist.png", dpi=130); plt.close(fig)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
P("=" * 100)
P("CoCr DATA SUMMARY (decisions log #5, #6: enclosed-pore labels; scored region = core, 60 um inside NIST's circle)")
P(S[["sample", "voxel_um", "kv", "Z", "H", "W", "tiff_has_resolution_tag", "core_mm3"]].to_string(index=False))
P("\nPore counts (core = centroid at least 60 um inside the circle)")
P(S[["sample", "n_enclosed", "n_enclosed_core", "n_enclosed_core_ge5", "n_enclosed_core_ge27", "n_truncated",
     "n_truncated_core", "n_truncated_core_ge5", "n_touch_z_end"]].to_string(index=False))
P("\nNIST masks vs the enclosed-pore rule (core): porosity, and the share of NIST's non-metal voxels that are enclosed pores")
P(S[["sample", "porosity_nist_core", "porosity_enclosed_core", "share_nist_void_enclosed"]].to_string(index=False))
P("\nSize of enclosed pores >= 5 voxels in the core, sqrt(area) of the xy projection (um); largest truncated pore in the core")
P(S[["sample", "sqrtA_med_um", "sqrtA_p90_um", "sqrtA_p99_um", "sqrtA_max_um", "eqd_med_um", "trunc_sqrtA_max_core_um"]]
  .round(2).to_string(index=False))
P("\nPart-surface check: a free surface inside the field of view would show as a huge truncated region in the core,"
  "\nor slices whose core is largely non-metal")
P(S[["sample", "largest_truncated_vox", "largest_truncated_core_vox", "nonmetal_core_slice_median",
     "nonmetal_core_slice_max"]].to_string(index=False))
P("\nGrey levels of the raw scan in the core (metal eroded 3 voxels; noise = std, as degrade.degrade restores it)")
P(S[["sample", "metal_median", "metal_std", "metal_mad_sigma", "pore_median", "cnr", "outside_value_mode"]]
  .round(1).to_string(index=False))
P("=" * 100)
open(f"{args.out}/report.txt", "w").write("\n".join(lines) + "\n")
log("done")
