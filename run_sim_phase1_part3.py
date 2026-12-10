"""Simulation pipeline, phase 1 refit (decision #191): two-component detector blur (sharp core + wide halo).

The first match check (#190, run_sim_phase1_part2.py, unchanged) failed: one Gaussian blur cannot give the real scan's
wide edges and its fine noise / visible 5-15 um pores at once. the author chose to refit with
PSF = (1 - f) * Gauss(core) + f * Gauss(halo), keeping all four tolerances (#189).

Same geometry, cached noise-free projections (<COCR_WORK>/sim/p2_mono/proj.npy, read only), metrics, slabs and
tolerances as part 2 (imported from it). Changes: the detector model, the grid, and the calibration score now also
includes the pore hit rates (bins with >= 20 real pores in the calibration slab), since those failed in #190.
Outputs: code/outputs_v4/sim_phase1_psf2/{report.txt, results.json, calib.csv, slices.png, nps_esf.png, run.log}.
"""
import itertools
import json
import time

import numpy as np
import torch

import run_sim_phase1_part2 as p1
from poreseg.ctsim_v3 import detect_psf2

OUT = p1.HERE / "outputs_v4" / ("sim_phase1_psf2_quick" if p1.QUICK else "sim_phase1_psf2")
OUT.mkdir(parents=True, exist_ok=True)
CORE_GRID, HALO_GRID, FRAC_GRID, SMOOTH_GRID = (0.5, 1.0, 1.5), (4.0, 8.0), (0.15, 0.3), (0.7, 1.05)
if p1.QUICK:
    CORE_GRID, HALO_GRID, FRAC_GRID, SMOOTH_GRID = (1.0,), (6.0,), (0.2,), (0.9,)
CAL, EVAL, TOL = p1.CAL, p1.EVAL, p1.TOL
dev = p1.dev


def log(s=""):
    s = f"[{time.strftime('%H:%M:%S')}] {s}"
    print(s, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as f:
        f.write(s + "\n")


def hit_err(real, sim, min_n=20):
    """Sum over size bins with >= min_n real pores of |hit_sim - hit_real| / tolerance, and the per-bin text."""
    e, txt = 0.0, []
    for a, b in zip(real["hits"], sim["hits"]):
        if a["n"] >= min_n:
            e += abs(b["hit"] - a["hit"]) / TOL["hit"]
            txt.append(f"{a['bin']}:{b['hit']:.2f}/{a['hit']:.2f}")
    return e, " ".join(txt)


def main():
    log(f"phase 1 refit (core + halo PSF) start; GPU {torch.cuda.get_device_name(0)}")
    pfile = p1.SIMDIR / "proj.npy"
    proj = torch.from_numpy(np.load(pfile)).to(dev)
    log(f"loaded cached projections {tuple(proj.shape)} from {pfile}")
    g = p1.geom(1001, p1.NZ, p1.VOX)

    real_cal = p1.metrics(np.asarray(p1.raw[CAL[0]:CAL[1]], np.float32), *CAL, with_hits=True)
    log(f"real (calibration slab {CAL}): CNR {real_cal['cnr']:.2f}, NPS {real_cal['nps_centroid']:.4f}, edge "
        f"{real_cal['edge_10_90']:.2f}; hits " + " ".join(f"{h['bin']}:{h['hit']:.2f}(n{h['n']})"
                                                         for h in real_cal["hits"]))

    gen = torch.Generator(device=dev)
    rows = []
    I0_REF = 2e4
    for core, halo, frac, smooth in itertools.product(CORE_GRID, HALO_GRID, FRAC_GRID, SMOOTH_GRID):
        t0 = time.time()
        gen.manual_seed(1)
        m1 = p1.metrics(p1.recon(detect_psf2(proj, I0_REF, core, halo, frac, gen), g, *CAL, smooth), *CAL)
        i0 = I0_REF * (real_cal["cnr"] / m1["cnr"]) ** 2
        gen.manual_seed(2)
        m2 = p1.metrics(p1.recon(detect_psf2(proj, i0, core, halo, frac, gen), g, *CAL, smooth), *CAL,
                        with_hits=True)
        he, htxt = hit_err(real_cal, m2)
        score = (abs(m2["cnr"] / real_cal["cnr"] - 1) / TOL["cnr"]
                 + abs(m2["nps_centroid"] / real_cal["nps_centroid"] - 1) / TOL["nps"]
                 + abs(m2["edge_10_90"] - real_cal["edge_10_90"]) / TOL["edge"] + he)
        rows.append(dict(core=core, halo=halo, frac=frac, smooth=smooth, i0=i0, cnr=m2["cnr"],
                         nps=m2["nps_centroid"], edge=m2["edge_10_90"], hit_err=he, score=score))
        log(f"  core {core} halo {halo} f {frac} smooth {smooth}: I0 {i0:.3g} -> CNR {m2['cnr']:.2f}, "
            f"NPS {m2['nps_centroid']:.4f}, edge {m2['edge_10_90']:.2f}, hits sim/real {htxt}; "
            f"score {score:.2f} ({time.time() - t0:.0f} s)")
    with open(OUT / "calib.csv", "w", encoding="utf-8") as f:
        f.write("core_px,halo_px,halo_frac,smooth_px,i0,cnr,nps_centroid,edge_10_90,hit_err,score\n")
        for r in rows:
            f.write(f"{r['core']},{r['halo']},{r['frac']},{r['smooth']},{r['i0']:.6g},{r['cnr']:.4f},"
                    f"{r['nps']:.5f},{r['edge']:.4f},{r['hit_err']:.4f},{r['score']:.4f}\n")
    best = min(rows, key=lambda r: r["score"])
    log(f"best: core {best['core']} halo {best['halo']} f {best['frac']} smooth {best['smooth']} I0 {best['i0']:.3g}")

    gen.manual_seed(3)
    sim = p1.recon(detect_psf2(proj, best["i0"], best["core"], best["halo"], best["frac"], gen), g, *EVAL,
                   best["smooth"])
    np.save(p1.SIMDIR / f"sim_eval_psf2_z{EVAL[0]}_{EVAL[1]}.npy", sim.astype(np.float32))
    real = np.asarray(p1.raw[EVAL[0]:EVAL[1]], np.float32)
    mr, ms = p1.metrics(real, *EVAL, with_hits=True), p1.metrics(sim, *EVAL, with_hits=True)
    checks = dict(
        cnr=(mr["cnr"], ms["cnr"], abs(ms["cnr"] / mr["cnr"] - 1) <= TOL["cnr"]),
        nps=(mr["nps_centroid"], ms["nps_centroid"], abs(ms["nps_centroid"] / mr["nps_centroid"] - 1) <= TOL["nps"]),
        edge=(mr["edge_10_90"], ms["edge_10_90"], abs(ms["edge_10_90"] - mr["edge_10_90"]) <= TOL["edge"]),
    )
    hit_rows = []
    for a, b in zip(mr["hits"], ms["hits"]):
        ok = (abs(a["hit"] - b["hit"]) <= TOL["hit"]) if a["n"] >= 20 else None
        hit_rows.append((a["bin"], a["n"], a["hit"], b["hit"], ok))
    hits_ok = all(r[4] for r in hit_rows if r[4] is not None)

    lines = ["Simulation phase 1 refit: real CoCr part 2 vs simulated part 2, core + halo detector blur (#191)", "",
             f"Geometry as #189 (DSO {p1.DSO} / DSD {p1.DSD} mm, {p1.NDET}^2 detector, {p1.NANG} projections, "
             f"metal mu {p1.MU} /mm, single energy).",
             f"Calibration slab z {CAL[0]}-{CAL[1]}; evaluation slab z {EVAL[0]}-{EVAL[1]} (disjoint, fresh noise).",
             f"Fitted: I0 {best['i0']:.3g} photons/pixel; PSF core sigma {best['core']} px, halo sigma {best['halo']} "
             f"px, halo fraction {best['frac']}; recon smoothing sigma {best['smooth']} px.",
             f"Grids: core {CORE_GRID}, halo {HALO_GRID}, fraction {FRAC_GRID}, smoothing {SMOOTH_GRID}.", "",
             "Match check (evaluation slab)          real      sim     pass"]
    names = dict(cnr="contrast-to-noise (+/-15%)", nps="NPS centroid, cycles/voxel (+/-15%)",
                 edge="edge 10-90% width, voxels (+/-1)")
    for k, (a, b, ok) in checks.items():
        lines.append(f"  {names[k]:36s} {a:8.3f} {b:8.3f}   {'PASS' if ok else 'FAIL'}")
    lines.append("  pore hit rate per size, mid-grey threshold (+/-0.05; bins with >= 20 pores):")
    for bn, n, a, b, ok in hit_rows:
        lines.append(f"    eqd {bn:>8s} um  n {n:5d}  real {a:.3f}  sim {b:.3f}  "
                     f"{'PASS' if ok else ('FAIL' if ok is not None else 'n/a')}")
    lines.append(f"  false-alarm voxels in metal: real {mr['false_voxels_in_metal']:.2e}, "
                 f"sim {ms['false_voxels_in_metal']:.2e}")
    overall = all(c[2] for c in checks.values()) and hits_ok
    lines += ["", f"OVERALL: {'PASS' if overall else 'FAIL'}"]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(dict(real=mr, sim=ms, best=best, calib=rows, overall=overall), open(OUT / "results.json", "w"),
              indent=1, default=float)
    for s in lines:
        log(s)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = (EVAL[1] - EVAL[0]) // 2
    fig, axs = plt.subplots(1, 2, figsize=(14, 7))
    for a, im, t in zip(axs, (real[k], sim[k]), ("real part 2", "simulated part 2 (core + halo)")):
        v = im[p1.core2d]
        lo, hi = np.percentile(v, [0.5, 99.5])
        a.imshow(im[300:700, 300:700], cmap="gray", vmin=lo, vmax=hi)
        a.set_title(f"{t}, slice {EVAL[0] + k} (400 x 400 crop)")
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "slices.png", dpi=90)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    fc = (np.arange(32) + 0.5) / 64
    axs[0].plot(fc[1:], mr["nps_curve"][1:], label="real")
    axs[0].plot(fc[1:], ms["nps_curve"][1:], label="sim")
    axs[0].set_xlabel("frequency (cycles/voxel)"); axs[0].set_title("noise power spectrum (normalised)")
    axs[0].legend()
    xe = (np.arange(-8, 8.01, 0.5)[:-1] + 0.25)
    axs[1].plot(xe, mr["esf"], label="real"); axs[1].plot(xe, ms["esf"], label="sim")
    axs[1].set_xlabel("signed distance from pore edge (voxels, + = metal)"); axs[1].set_title("edge profile")
    axs[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "nps_esf.png", dpi=90)
    log("done")


if __name__ == "__main__":
    main()
