"""Option 2 (the author 2026-11-30, decisions log #154): how do the CoCr U-Nets behave next to a REAL metal surface?
Read-only on the saved NIST masks (mds2-2846, simulated IN625 cylinder with real side and end faces).

The NIST scoring (run_sim_pod*) scores only the core (prediction centroid >= 60 um inside the cylinder and >= 60 um
from the end faces). Here every predicted component (6-connected, as the scorer) is placed by its centroid in:
  core       as the scorer (xy-projection centroid >= 60 um inside the circle; z centroid inside the z guard)
  side_shell inside the cylinder, < 60 um from the side surface, z inside the z guard
  end_shell  inside the circle, z centroid within 60 um of an end face
  outside    outside the cylinder (air) or beyond the end faces
and counted as a false call if it overlaps no true pore. Per region: predicted components, false calls, false calls
per mm3 of region, precision. The core numbers must reproduce the run's own (checked against run.log).
Near-surface true pores: the scan has only 1 of 420 outside the core, so no near-surface recall is reported.

usage: python check_nist_surface.py <name>=<results folder with pred/*.npz> ...  (names the output csv)
Writes outputs_v4/surface_checks/nist_surface_<name>.csv (refuses to overwrite).
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from poreseg import cocr
from poreseg.labels import ST6

W = os.environ.get("COCR_WORK", os.path.abspath("../cocr_work"))
G = json.load(open(f"{W}/simpod/geom.json"))
VOX = 2.5
CY, CX, R = G["circle_fine"]["cy"], G["circle_fine"]["cx"], G["circle_fine"]["r"]
ZLO, ZHI = G["z_material_fine"]
GD = cocr.GUARD_UM / VOX
OUT = "outputs_v4/surface_checks"
os.makedirs(OUT, exist_ok=True)

gt = np.asarray(np.load(f"{W}/simpod/fine_gt.npy", mmap_mode="r"))
pores = (gt >= 1) & (gt <= 21)
del gt
gl = np.empty(pores.shape, np.int32)
ndi.label(pores, structure=ST6, output=gl)
del pores
VOL = {"core": np.pi * (R - GD) ** 2 * (ZHI - ZLO - 2 * GD), "side_shell": np.pi * (R ** 2 - (R - GD) ** 2) * (ZHI - ZLO - 2 * GD),
       "end_shell": np.pi * R ** 2 * 2 * GD}
VOL = {k: v * VOX ** 3 * 1e-9 for k, v in VOL.items()}   # mm3


def region(zc, d_um):
    if d_um < 0 or zc < ZLO or zc >= ZHI:
        return "outside"
    if zc < ZLO + GD or zc >= ZHI - GD:
        return "end_shell"
    return "core" if d_um >= cocr.GUARD_UM else "side_shell"


def one(path):
    z = np.load(path)
    m = cocr.unpack(z["mask"], int(z["width"]))
    lab = np.empty(m.shape, np.int32)
    ndi.label(m, structure=ST6, output=lab)
    cnt = {k: [0, 0] for k in ("core", "side_shell", "end_shell", "outside")}
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        mm = lab[sl] == i
        ys, xs = np.nonzero(mm.any(0))
        cy, cx = sl[1].start + ys.mean(), sl[2].start + xs.mean()
        zz = np.nonzero(mm.any((1, 2)))[0]
        zc = (sl[0].start + sl[0].start + zz.max()) / 2   # as Sim.prepare: (z0 + z1 - 1) / 2
        d_um = (R - np.hypot(cy - CY, cx - CX)) * VOX
        k = region(zc, d_um)
        cnt[k][0] += 1
        cnt[k][1] += int(not (gl[sl][mm] > 0).any())
    return cnt


rows = []
for arg in sys.argv[1:]:
    name, folder = arg.split("=", 1)
    dst = f"{OUT}/nist_surface_{name}.csv"
    if os.path.exists(dst):
        print(f"{dst} exists; skipping {name}")
        continue
    logp = None
    for cand in (f"outputs_v4/{os.path.relpath(folder, os.path.join(W, 'results'))}/run.log",):
        logp = cand if os.path.exists(cand) else None
    logtxt = open(logp, encoding="utf-8", errors="replace").read() if logp else ""
    R_ = []
    for f in sorted(os.listdir(f"{folder}/pred")):
        if not f.startswith("snr1_"):
            continue
        u = f[:-4]
        c = one(f"{folder}/pred/{f}")
        mt = re.findall(rf"{u}: (?:Otsu T \d+: )?found [^\n]*?precision ([\d.]+)[^\n]*?false calls ([\d.]+)/mm3", logtxt)
        r = dict(model=name, unit=u, run_precision=float(mt[-1][0]) if mt else np.nan,
                 run_false_calls_mm3=float(mt[-1][1]) if mt else np.nan)
        for k, (n, fc) in c.items():
            r[f"{k}_pred"] = n
            r[f"{k}_false"] = fc
            if k in VOL:
                r[f"{k}_false_mm3"] = fc / VOL[k]
            r[f"{k}_precision"] = (n - fc) / n if n else np.nan
        R_.append(r)
        print(name, u, {k: v for k, v in r.items() if k.endswith(("precision", "_mm3"))}, flush=True)
    D = pd.DataFrame(R_)
    D.to_csv(dst, index=False)
    rows.append(D)
print("volumes mm3", VOL)
