"""Simulation pipeline, phase 1 (decisions #185-#189): single-energy simulation of real CoCr part 2 and the match check.

Settings decided by the author (#189):
  * geometry: source-object 15 mm, source-detector 41 mm (geometric magnification ~2.73, an assumption); detector
    1012 x 1012 (2048 CCD binned 2x2); voxel 2.45 um; rotation axis = centre of NIST's circular mask;
  * 1,600 projections over 360 degrees; single energy (filter / spectrum come in phase 2);
  * the 5 mm cylinder is filled by mirroring the labelled region radially (and in z) outward, then scanned as an
    interior (local) scan like the real one;
  * match tolerances: contrast-to-noise +/-15 %, noise-texture (NPS centroid) frequency +/-15 %, edge 10-90 % width
    +/-1 voxel, pore hit rate per size bin +/-0.05 (mid-grey threshold on both scans).
Free parameters fitted to the real scan (calibration slab, then checked on a separate evaluation slab): photon count
I0, detector blur, reconstruction smoothing. Metal mu = 0.6 /mm (single energy; only the CNR scale depends on it).

Stages are cached: the noise-free projections are written once to <COCR_WORK>/sim/p2_mono/proj.npy (6.6 GB).
Outputs: code/outputs_v4/sim_phase1/{report.txt, results.json, calib.csv, slices.png, nps_esf.png}.
"""
import json
import math
import os
import pathlib
import time

import numpy as np
import torch
from scipy import ndimage as ndi

from poreseg import cocr
from poreseg.ctsim_v2 import Geometry, detect, fdk_grid, forward_project

HERE = pathlib.Path(__file__).resolve().parent
WORK = pathlib.Path(os.environ.get("COCR_WORK", HERE.parent / "cocr_work"))
QUICK = bool(os.environ.get("SIM_QUICK"))        # code check only: 96 projections, 1 calibration point
SIMDIR = WORK / "sim" / ("p2_mono_quick" if QUICK else "p2_mono")
OUT = HERE / "outputs_v4" / ("sim_phase1_quick" if QUICK else "sim_phase1")
SIMDIR.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")

S = 2
P = cocr.SAMPLES[S]
VOX = P["voxel_um"] / 1000.0                     # mm
R_PX = P["mask_d"] / 2.0                         # 482
CY, CX = P["cy"], P["cx"]                        # 506, 491
MU = 0.6
DSO, DSD, NDET, NANG = 15.0, 41.0, 1012, 1600
ZPAD = 150                                       # mirrored slices added above and below the 900 scanned
CAL = (418, 482)                                 # calibration slab (64 central slices)
EVAL = (150, 400)                                # evaluation slab (250 slices, disjoint from CAL)
TOL = dict(cnr=0.15, nps=0.15, edge=1.0, hit=0.05)
BINS = [5, 10, 15, 20, 30, 50, 1e9]              # pore equivalent diameter bins (um)
BLUR_GRID, SMOOTH_GRID = (0.7, 1.4, 2.1, 2.8), (0.0, 0.7, 1.4)   # quick check: real edges ~5.9 voxels wide
if QUICK:
    NANG, EVAL, BLUR_GRID, SMOOTH_GRID = 96, (150, 182), (0.7,), (0.7,)

LOG = []


def log(s=""):
    s = f"[{time.strftime('%H:%M:%S')}] {s}"
    print(s, flush=True)
    LOG.append(s)
    with open(OUT / "run.log", "a", encoding="utf-8") as f:
        f.write(s + "\n")


def reflect(k, n):
    k = np.where(k < 0, -k - 1, k)
    return np.where(k > n - 1, 2 * n - 1 - k, k)


def fold(r, R):
    u = torch.remainder(r, 2 * R)
    return torch.where(u <= R, u, 2 * R - u)


def geom(nxy, nz, vox):
    return Geometry(dso=DSO, dsd=DSD, nu=NDET, nv=NDET, du=VOX * DSD / DSO, dv=VOX * DSD / DSO,
                    nx=nxy, ny=nxy, nz=nz, vox=vox, n_angles=NANG)


# ------------------------------------------------------------------------------------------------- data
lab = np.load(HERE / "outputs_cocr" / "data" / "labels_s2.npz")
W = int(lab["width"])
solid = cocr.unpack(lab["solid"], W)             # (900, 1010, 980) bool, metal inside NIST's circle
pores = cocr.unpack(lab["pores"], W)             # enclosed pores
NZ, NY, NX = solid.shape
circ = cocr.circle_mask(S, (NY, NX))
core2d = cocr.circle_mask(S, (NY, NX), shrink_px=cocr.guard_px(S))
raw = np.load(WORK / "cocr_data" / "raw_s2.npy", mmap_mode="r")


# ------------------------------------------------------------------------------------------------- projections
def build_projections():
    t0 = time.time()
    sol = torch.from_numpy(solid.view(np.uint8)).to(dev)             # (900, 1010, 980)
    # inner volume: 1001 x 1001 grid centred on the axis, voxel centres on the real pixel centres
    nin = 1001
    rel = torch.arange(nin, device=dev) - 500
    inside = (rel[:, None] ** 2 + rel[None, :] ** 2) <= R_PX ** 2
    inner = torch.zeros(NZ + 2 * ZPAD, nin, nin, device=dev)
    ks = reflect(np.arange(NZ + 2 * ZPAD) - ZPAD, NZ)
    r0, c0 = CY - 500, CX - 500                                    # real row/col of rel = 0 minus 500
    rr = torch.arange(nin, device=dev) + r0
    cc = torch.arange(nin, device=dev) + c0
    okr, okc = (rr >= 0) & (rr < NY), (cc >= 0) & (cc < NX)
    for j, k in enumerate(ks):
        sl = torch.zeros(nin, nin, device=dev)
        sl[okr[:, None] & okc[None, :]] = sol[k][rr[okr]][:, cc[okc]].float().reshape(-1)
        inner[j] = sl * inside * MU
    g_in = geom(nin, NZ + 2 * ZPAD, VOX)
    log(f"inner phantom {tuple(inner.shape)} built ({time.time() - t0:.0f} s); projecting")
    proj = forward_project(inner, g_in)
    del inner
    torch.cuda.empty_cache()
    log(f"inner projected ({time.time() - t0:.0f} s)")

    # outer volume: 2x coarser, 5 mm cylinder outside the circle, mirrored labels averaged over 2x2x2 fine samples
    nout, nzo = 1024, (NZ + 2 * ZPAD) // 2
    Rcyl = 2.5 / VOX                                                # cylinder radius in fine pixels
    i = torch.arange(nout, device=dev)
    subs = [2 * i - 1024, 2 * i - 1023]                             # fine rel coords of the 2 sub-samples
    idxs, oks = [], []
    for sy in subs:
        for sx in subs:
            ry, rx = sy[:, None].float().expand(nout, nout), sx[None, :].float().expand(nout, nout)
            r = torch.hypot(ry, rx)
            ok = (r > R_PX) & (r <= Rcyl)
            sc = fold(r, R_PX) / r.clamp_min(1e-6)
            row = torch.round(CY + ry * sc).long().clamp(0, NY - 1)
            col = torch.round(CX + rx * sc).long().clamp(0, NX - 1)
            idxs.append((row * NX + col).reshape(-1))
            oks.append(ok.reshape(-1).float())
    outer = torch.zeros(nzo, nout, nout, device=dev)
    for m in range(nzo):
        acc = torch.zeros(nout * nout, device=dev)
        for kf in reflect(np.array([2 * m - ZPAD, 2 * m - ZPAD + 1]), NZ):   # fine slices under coarse slice m
            flat = sol[int(kf)].reshape(-1)
            for idx, ok in zip(idxs, oks):
                acc += flat[idx].float() * ok
        outer[m] = (acc / 8.0).reshape(nout, nout) * MU
    del sol
    g_out = geom(nout, nzo, 2 * VOX)
    log(f"outer phantom {tuple(outer.shape)} built ({time.time() - t0:.0f} s); projecting")
    proj += forward_project(outer, g_out)
    del outer
    torch.cuda.empty_cache()
    log(f"projections done in {(time.time() - t0) / 60:.1f} min; max line integral {proj.max().item():.2f}")
    return proj


# ------------------------------------------------------------------------------------------------- metrics
def metrics(img, z0, z1, with_hits=False):
    """Match metrics on slices z0:z1 of img (array aligned with the real scan's z0:z1)."""
    sol, por = solid[z0:z1], pores[z0:z1]
    core = core2d[None]
    far = ndi.binary_erosion(sol, iterations=3) & core
    m = img[far]
    med = float(np.median(m))
    sig = float(1.4826 * np.median(np.abs(m - med)))
    pmed = float(np.median(img[por & core]))
    out = dict(metal=med, sigma=sig, pore=pmed, cnr=(med - pmed) / sig)
    # noise power spectrum of 64 x 64 metal-only patches
    nb, ps = 32, 64
    f = np.fft.fftfreq(ps)
    fr = np.hypot(f[:, None], f[None, :])
    bins = np.minimum((fr / 0.5 * nb).astype(int), nb)
    acc, n = np.zeros(nb + 1), 0
    for z in range(0, z1 - z0, 2):
        for y in range(0, NY - ps, ps):
            for x in range(0, NX - ps, ps):
                if far[z, y:y + ps, x:x + ps].all():
                    p = img[z, y:y + ps, x:x + ps].astype(np.float64)
                    acc += np.bincount(bins.ravel(), np.abs(np.fft.fft2(p - p.mean())).ravel() ** 2, nb + 1)
                    n += 1
    cnt = np.bincount(bins.ravel(), minlength=nb + 1)
    nps = (acc / np.maximum(cnt, 1))[:nb]
    fc = (np.arange(nb) + 0.5) / nb * 0.5
    out["nps_centroid"] = float((fc[1:] * nps[1:]).sum() / nps[1:].sum())
    out["nps_curve"] = (nps / nps[1:].sum()).tolist()
    out["nps_patches"] = n
    # edge spread function around large pores (signed distance, + = metal)
    lb, nl = ndi.label(por)
    sizes = ndi.sum_labels(np.ones_like(lb, np.float32), lb, np.arange(1, nl + 1))
    touch = set(np.unique(lb[0])) | set(np.unique(lb[-1]))
    big_ids = [i + 1 for i, s in enumerate(sizes) if s >= 1500 and (i + 1) not in touch]
    big = np.isin(lb, big_ids)
    other = (~sol) & circ[None] & ~big
    d = ndi.distance_transform_edt(~big) - ndi.distance_transform_edt(big)
    clean = (ndi.distance_transform_edt(~other) > 4) & core & (np.abs(d) <= 8)
    edges = np.arange(-8, 8.01, 0.5)
    di = np.digitize(d[clean], edges)
    vals = img[clean]
    esf = np.array([vals[di == k].mean() if np.any(di == k) else np.nan for k in range(1, len(edges))])
    xc = (edges[:-1] + edges[1:]) / 2
    lo, hi = np.nanmean(esf[xc <= -5]), np.nanmean(esf[xc >= 6])
    e = (esf - lo) / (hi - lo)
    def cross(level):
        k = np.where(e >= level)[0]
        k = k[xc[k] > -5][0]
        return xc[k - 1] + (level - e[k - 1]) / (e[k] - e[k - 1]) * (xc[k] - xc[k - 1])
    out["edge_10_90"] = float(cross(0.9) - cross(0.1))
    out["esf"] = e.tolist()
    out["n_big_pores"] = len(big_ids)
    if with_hits:
        T = pmed + 0.5 * (med - pmed)
        pred = img < T
        found = ndi.maximum(pred.astype(np.uint8), lb, np.arange(1, nl + 1)) > 0
        cz, cy, cx = np.array(ndi.center_of_mass(np.ones_like(lb), lb, np.arange(1, nl + 1))).T
        incore = core2d[np.round(cy).astype(int), np.round(cx).astype(int)]
        keep = incore & ~np.isin(np.arange(1, nl + 1), list(touch))
        eqd = (6 * sizes / math.pi) ** (1 / 3) * P["voxel_um"]
        rates = []
        for a, b in zip(BINS[:-1], BINS[1:]):
            sel = keep & (eqd >= a) & (eqd < b)
            rates.append(dict(bin=f"{a}-{b if b < 1e8 else 'inf'}", n=int(sel.sum()),
                              hit=float(found[sel].mean()) if sel.any() else float("nan")))
        out["hits"] = rates
        out["false_voxels_in_metal"] = float((pred & far).mean() / max(far.mean(), 1e-12))
    return out


def recon(noisy, g, z0, z1, smooth):
    xs = (torch.arange(NX, device=dev) - CX).float() * VOX
    ys = (torch.arange(NY, device=dev) - CY).float() * VOX
    zs = (torch.arange(z0, z1, device=dev) - (NZ - 1) / 2).float() * VOX
    return fdk_grid(noisy, g, xs, ys, zs, smooth_px=smooth).cpu().numpy()


# ------------------------------------------------------------------------------------------------- main
def main():
    log(f"phase 1 start; GPU {torch.cuda.get_device_name(0)}")
    pfile = SIMDIR / "proj.npy"
    if pfile.exists():
        proj = torch.from_numpy(np.load(pfile)).to(dev)
        log(f"loaded cached projections {tuple(proj.shape)}")
    else:
        proj = build_projections()
        np.save(pfile, proj.cpu().numpy())
        log(f"saved {pfile}")
    g = geom(1001, NZ, VOX)                                     # detector/angles only matter for FDK

    real_cal = metrics(np.asarray(raw[CAL[0]:CAL[1]], np.float32), *CAL)
    log(f"real (calibration slab {CAL}): CNR {real_cal['cnr']:.2f}, NPS centroid {real_cal['nps_centroid']:.4f} "
        f"cycles/voxel, edge 10-90 {real_cal['edge_10_90']:.2f} voxels ({real_cal['n_big_pores']} pores, "
        f"{real_cal['nps_patches']} patches)")

    gen = torch.Generator(device=dev)
    rows = []
    I0_REF = 2e4
    for blur in BLUR_GRID:
        for smooth in SMOOTH_GRID:
            gen.manual_seed(1)
            m1 = metrics(recon(detect(proj, I0_REF, blur, gen), g, *CAL, smooth), *CAL)
            i0 = I0_REF * (real_cal["cnr"] / m1["cnr"]) ** 2
            gen.manual_seed(2)
            m2 = metrics(recon(detect(proj, i0, blur, gen), g, *CAL, smooth), *CAL)
            score = (abs(m2["cnr"] / real_cal["cnr"] - 1) / TOL["cnr"]
                     + abs(m2["nps_centroid"] / real_cal["nps_centroid"] - 1) / TOL["nps"]
                     + abs(m2["edge_10_90"] - real_cal["edge_10_90"]) / TOL["edge"])
            rows.append(dict(blur=blur, smooth=smooth, i0=i0, cnr=m2["cnr"], nps=m2["nps_centroid"],
                             edge=m2["edge_10_90"], score=score))
            log(f"  blur {blur} smooth {smooth}: I0 {i0:.3g} -> CNR {m2['cnr']:.2f}, NPS {m2['nps_centroid']:.4f}, "
                f"edge {m2['edge_10_90']:.2f}, score {score:.2f}")
    with open(OUT / "calib.csv", "w", encoding="utf-8") as f:
        f.write("blur_px,smooth_px,i0,cnr,nps_centroid,edge_10_90,score\n")
        for r in rows:
            f.write(f"{r['blur']},{r['smooth']},{r['i0']:.6g},{r['cnr']:.4f},{r['nps']:.5f},{r['edge']:.4f},"
                    f"{r['score']:.4f}\n")
    best = min(rows, key=lambda r: r["score"])
    log(f"best: blur {best['blur']} smooth {best['smooth']} I0 {best['i0']:.3g}")

    # evaluation on a separate slab, fresh noise
    gen.manual_seed(3)
    sim = recon(detect(proj, best["i0"], best["blur"], gen), g, *EVAL, best["smooth"])
    np.save(SIMDIR / f"sim_eval_z{EVAL[0]}_{EVAL[1]}.npy", sim.astype(np.float32))
    real = np.asarray(raw[EVAL[0]:EVAL[1]], np.float32)
    mr, ms = metrics(real, *EVAL, with_hits=True), metrics(sim, *EVAL, with_hits=True)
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

    lines = ["Simulation phase 1: real CoCr part 2 vs simulated part 2 (single energy)", "",
             f"Geometry DSO {DSO} / DSD {DSD} mm, detector {NDET}^2, {NANG} projections, voxel {P['voxel_um']} um, "
             f"metal mu {MU} /mm; 5 mm cylinder by radial/z mirroring of the labels; interior scan.",
             f"Calibration slab z {CAL[0]}-{CAL[1]}; evaluation slab z {EVAL[0]}-{EVAL[1]} (disjoint, fresh noise).",
             f"Fitted: I0 {best['i0']:.3g} photons/pixel, detector blur sigma {best['blur']} px, "
             f"recon smoothing sigma {best['smooth']} px (grids {BLUR_GRID} / {SMOOTH_GRID}).", "",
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
    for a, im, t in zip(axs, (real[k], sim[k]), ("real part 2", "simulated part 2")):
        v = im[core2d]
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
