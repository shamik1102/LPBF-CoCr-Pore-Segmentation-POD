"""Option 1 (the author 2026-11-30, decisions log #154): are the pores cut by the field-of-view edge (truncated class,
left out of POD and the fatigue estimate, #6) bigger than the enclosed ones? Read-only on the CoCr labels.

Per part (labels_s<n>.npz: pores = enclosed, trunc = truncated, bit-packed): 6-connected pores >= 5 voxels,
sqrt_area = sqrt(xy projection) x voxel (as cocr.pore_table; for a truncated pore this is the VISIBLE size,
a lower bound). Reports size distributions, the share of pores that are truncated per size bin, and, for the
fatigue question, per z-block (10 equal blocks over Z, as #11) the largest enclosed core pore vs the largest
pore if truncated pores were counted at their visible size.
Writes outputs_v4/surface_checks/truncated_sizes.csv, truncated_blocks.csv, truncated_report.txt (new folder).
"""
import json
import os

import numpy as np
import pandas as pd

from poreseg import cocr

OUT = "outputs_v4/surface_checks"
os.makedirs(OUT, exist_ok=True)
if os.path.exists(f"{OUT}/truncated_report.txt"):
    raise SystemExit(f"{OUT}/truncated_report.txt exists; not overwriting")
BINS = [0, 10, 20, 30, 50, 75, 100, 150, 1e9]
rows, blocks = [], []
for s in (2, 3, 4, 5, 6):
    z = np.load(f"outputs_cocr/data/labels_s{s}.npz")
    W = int(z["width"])
    solid = cocr.unpack(z["solid"], W)
    for cls in ("pores", "trunc"):
        m = cocr.unpack(z[cls], W)
        _, R = cocr.pore_table(m, solid, float(z["voxel_um"]), circle=s)
        for r in R:
            if r["voxels"] >= 5:
                rows.append(dict(sample=s, cls="enclosed" if cls == "pores" else "truncated", voxels=r["voxels"],
                                 sqrt_area_um=r["sqrt_area_um"], in_core=r["in_core"], touches_z_end=r["touches_z_end"],
                                 dist_centroid_um=r["dist_centroid_um"], zc=(r["z0"] + r["z1"] - 1) / 2))
        del m
    del solid
    print("sample", s, "done", flush=True)
D = pd.DataFrame(rows)
D.to_csv(f"{OUT}/truncated_sizes.csv", index=False)

L = ["Truncated vs enclosed pores, CoCr labels (pores >= 5 voxels; truncated sizes are visible sizes = lower bounds)",
     "enclosed = all enclosed pores (core and guard band); core = centroid >= 60 um inside the circle (what POD/Aim 2 use)", ""]
for s, g in D.groupby("sample"):
    e, ec, t = g[g.cls == "enclosed"], g[(g.cls == "enclosed") & g.in_core], g[g.cls == "truncated"]
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else float("nan")
    L.append(f"part {s}: enclosed {len(e)} (core {len(ec)}), truncated {len(t)} "
             f"(touch circle {int((~t.touches_z_end).sum())}, touch z-end {int(t.touches_z_end.sum())})")
    L.append(f"  sqrt_area median / p90 / p99 / max (um): enclosed core {q(ec.sqrt_area_um, 50):.1f} / {q(ec.sqrt_area_um, 90):.1f} / "
             f"{q(ec.sqrt_area_um, 99):.1f} / {ec.sqrt_area_um.max():.1f}; truncated {q(t.sqrt_area_um, 50):.1f} / "
             f"{q(t.sqrt_area_um, 90):.1f} / {q(t.sqrt_area_um, 99):.1f} / {t.sqrt_area_um.max() if len(t) else float('nan'):.1f}")
    a = pd.cut(g.sqrt_area_um, BINS)
    sh = g.assign(b=a).groupby("b", observed=False).apply(lambda x: pd.Series(dict(n=len(x), trunc_share=(x.cls == "truncated").mean() if len(x) else np.nan)))
    L.append("  share truncated by size bin: " + "; ".join(f"{iv.left:.0f}-{iv.right:.0f}: {r.trunc_share:.2f} (n {int(r.n)})"
                                                     for iv, r in sh.iterrows() if r.n > 0))
    Z = 900 if s != 5 else 750
    edges = np.linspace(0, Z, 11)
    for b in range(10):
        inb = (g.zc >= edges[b]) & (g.zc < edges[b + 1])
        me = g[inb & (g.cls == "enclosed") & g.in_core].sqrt_area_um.max()
        mt = g[inb & (g.cls == "truncated")].sqrt_area_um.max()
        blocks.append(dict(sample=s, block=b, max_enclosed_core_um=me, max_truncated_visible_um=mt,
                           block_max_changes=bool(pd.notna(mt) and (pd.isna(me) or mt > me))))
    B = pd.DataFrame([x for x in blocks if x["sample"] == s])
    ch = B[B.block_max_changes]
    L.append(f"  z-blocks where a truncated pore (visible size) is larger than the largest enclosed core pore: {len(ch)}/10"
             + ("; " + ", ".join(f"block {int(r.block)}: {r.max_enclosed_core_um:.0f} -> {r.max_truncated_visible_um:.0f} um"
                                 for _, r in ch.iterrows()) if len(ch) else ""))
    L.append("")
pd.DataFrame(blocks).to_csv(f"{OUT}/truncated_blocks.csv", index=False)
open(f"{OUT}/truncated_report.txt", "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))
