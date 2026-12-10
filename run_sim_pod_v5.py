"""Detection reliability of the CoCr U-Nets on an independent scan with known pores (the author, 2026-11-24).

v5 (2026-11-30, PC) = v4 + --grey matched_noise (the author 2026-11-30: "Do the 2.5 hr run"; decisions log #153): the
HELPED case for the noise-normalised models (real_nnorm). v4's --grey matched maps NIST onto where CoCr metal and
pores sit after the old PERCENTILE normalisation (work_real), which is not the input real_nnorm was trained on.
matched_noise maps this scan's labelled metal and pore medians onto where the CoCr parts' metal and pore medians sit
in option A's units (x = 0.5 + 0.25 (v - M) / S with each part's own M, S at the same factor, from
<COCR_WORK>/work_real_nn/degrade_info.json, and the native medians from outputs_cocr/data/summary_s*.json; median
over the 5 parts with --grey_ref median). The map is linear and clipped to [-3, 3] like cocr_norm.make_x_noise.
Results under <out>_grey_noise_<ref>. Everything else is v4.

v4 (2026-11-28, PC) = v3 + --grey noise (the author, option 3, decisions log #139): the NIST input is normalised with
the noise-normalised models' own label-free rule (poreseg.cocr_norm.make_x_noise: metal peak -> 0.5, one metal-noise
sd -> 0.25), so the test is NOT helped by NIST labels (unlike --grey matched). Use with the real_nnorm checkpoints.
Results under <out>_noisenorm. Everything else is v3.

v3 (2026-11-28, PC) = v2 for the pretrained-backbone runs (backbone addendum #129-#131): models are loaded with
poreseg.model_bb.load_model_any (UNet25D or ResNet50 U-Net); --ckpt_model names the checkpoint folder under
--sweep_res when it differs from --model (real_unet3 uses the sweep's own UNet25D seeds, real/seed...); the CoCr
grey reference is always read from work_<degradation>/degrade_info.json (e.g. work_real); default outputs
outputs_v4/simpod_bb/<model> and <COCR_WORK>/results/simpod_bb/<model>; degraded NIST inputs in <data>/prep_bb.
Everything else is v2: same degradation, grey matching, thresholds from the model's own CoCr validation, scoring.

v2 (2026-11-26, PC): = run_sim_pod.py plus the plan's "grey-matched" helped case (plan step 4), chosen by the author
after the v1 smoke test (decision #121): `--grey matched` replaces the CoCr percentile normalisation by a linear map
that puts this scan's metal median and pore median (measured with the ground-truth labels, so a HELPED case) on the
values the CoCr parts' metal and pores take after their own normalisation at the same factor (`--grey_ref median`:
the median over the 5 parts, from <COCR_WORK>/work_<model>/degrade_info.json and outputs_cocr/data/summary_s*.json;
or `--grey_ref s2`..`s6`: one part). The noise realisation, degradation, models, thresholds and scoring are
unchanged. Results go to <out>_grey_<ref> and <res>_grey_<ref>, never mixed with the pre-registered ones;
`--grey cocr` (default) is exactly v1.

Plan: aim3_build/simpod_plan_2026-11-24.md (the author accepted all four recommendations on 2026-11-24:
run on the PC after the sweep; factors 2, 3, 4, 6 x noise levels 1, 2, 3 x 5 folds; untuned Otsu baseline;
"transfers" rule fixed in advance). Inference only: no model is trained or tuned on this dataset.

Dataset: NIST mds2-2846 (Kim, Pintar, Scott, Garboczi 2023), simulated XCT of an IN625 cylinder, 1001^3 voxels,
420 spherical pores (20 at each diameter 1, 3, ..., 41 voxels), 3 noise levels (Reconstruction1/2/3 = 1, 4, 9
frames per projection). Voxel 3.63 um, from the README geometry (6.742 um pitch / magnification 1.858); checked on
the ground truth by the 'check' stage.

Steps (each skipped when its output exists, so the script can be stopped and restarted at any time):
  fetch    download the zips from NIST (resume + SHA-256), or copy them from --local_zips;
  native   unpack each zip once to a .npy volume (uint16 scans, uint8 ground truth);
  geom     specimen box and cylinder circle from the noise-level-2 scan alone (Otsu + hole filling), then crop;
  fine     resample the cropped scans (trilinear) and labels (nearest) from 3.63 um to the CoCr 2.5 um grid;
  check    pore count, measured diameters of each size class, the ground truth scored against itself;
  units    for each factor, noise level: realistic degradation exactly as the sweep (cocr_real.build_parts:
           blur 0.5 f, block average by f, noise restored to the scan's own native metal noise), the CoCr
           normalisation (2nd/98th percentiles inside the cylinder), then
             otsu unit      Otsu threshold on the coarse scan inside the cylinder (as the trainer's 'otsu');
             fold units     the realistic sweep's 5 seeds of that fold at the same factor, flip-averaged and
                            averaged (as cocr_ens 'ens'), at the probability threshold the fold chose on its own
                            CoCr validation part, predicted pores under 5 voxels dropped, inside the specimen;
           each unit writes its rows, per-pore hit table, uncertainty, packed mask (and overlays for fold 0);
  summary  POD (cocr_pod.fit_pod) per (noise level, factor, method), the CoCr leave-one-part-out a90 range from
           the sweep's own pore tables, the verdict rule fixed in advance, a POD figure and report.txt.

Safety (as the sweep): finished units are listed in <out>/done_units.json and skipped on restart; every result
file is written to a temporary name and renamed, so a stop never leaves a half file; a file named STOP in <out>
makes the run stop cleanly between units or after the model in progress (that unit is redone on restart); a lock file refuses a second copy of the run; the summary is
rebuilt after every unit, so partial results are always readable; memory and timing are logged per unit.

Usage (pipeline folder, venv active):
  python run_sim_pod.py --stage prepare          # download, unpack, resample, checks (no GPU, ~30-60 min)
  python run_sim_pod.py                          # everything (PC, after the sweep)
  python run_sim_pod.py --smoke                  # quick end-to-end test: noise level 2, factor 2, fold 0, cropped
  python run_sim_pod.py --stage summary          # rebuild the summary from finished units only
"""
import argparse
import glob
import hashlib
import io
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poreseg import cocr  # noqa: E402
from poreseg import localrun as LR  # noqa: E402

NIST = "https://data.nist.gov/od/ds/ark:/88434/mds2-2846"
ZIPS = {"gt": "Ground Truth.zip", "gtbin": "Ground Truth Binary.zip",
        1: "Reconstruction1.zip", 2: "Reconstruction2.zip", 3: "Reconstruction3.zip"}
SIZES = {"gt": 4067172, "gtbin": 2046118, 1: 1434191220, 2: 1369188780, 3: 1326045204}   # bytes, NIST record
PITCH_UM, SOD_MM, ODD_MM = 6.742, 13.9998, 12.0060                                       # README Table 2
NATIVE_UM = PITCH_UM / ((SOD_MM + ODD_MM) / SOD_MM)                                      # 3.6294 um
FINE_UM = 2.5                                                                            # CoCr network grid
SIM_ID = {1: 91, 2: 92, 3: 93}   # pseudo sample ids (registered in cocr.SAMPLES in memory only, never on disk)
UA = {"User-Agent": "cocr-pipeline-fetch/1.0"}

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="all", choices=["all", "prepare", "fetch", "native", "geom", "fine", "check", "units", "summary"])
ap.add_argument("--snr", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--factors", type=int, nargs="+", default=[2, 3, 4, 6])
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--seeds", type=int, nargs="+", default=[31000, 32000, 33000, 34000, 35000])
ap.add_argument("--model", default="real", help="sweep degradation model whose checkpoints are used")
ap.add_argument("--sweep_res", default=LR.path("results", "sweep"), help="the sweep's results folder (checkpoints)")
ap.add_argument("--sweep_mirror", default="outputs_v4/sweep", help="the sweep's small results (thresholds, pore tables)")
ap.add_argument("--data", default=LR.path("simpod"), help="large files: zips, volumes, degraded inputs")
ap.add_argument("--res", default=None, help="masks and overlays (default <COCR_WORK>/results/simpod_bb/<model>)")
ap.add_argument("--out", default=None, help="small results (default outputs_v4/simpod_bb/<model>), done-units list")
ap.add_argument("--ckpt_model", default=None, help="checkpoint folder under --sweep_res (default: --model)")
ap.add_argument("--local_zips", default=None, help="folder that already holds the NIST zips (no download)")
ap.add_argument("--base_url", default=NIST, help="test only: another server with the same file names")
ap.add_argument("--nominal", default="auto", help="noise level used for the verdict: auto (CNR closest to CoCr) or 1/2/3")
ap.add_argument("--overlay_folds", type=int, nargs="*", default=[0], help="folds that get slice overlays")
ap.add_argument("--keep_inputs", action="store_true", help="keep each (noise, factor)'s degraded inputs (~20 GB each)")
ap.add_argument("--crop", type=int, default=0, help="test only: keep a slab of this many native slices through the middle")
ap.add_argument("--smoke", action="store_true", help="quick test: --snr 2 --factors 2 --folds 0 --crop 160, tag smoke")
ap.add_argument("--tag", default="")
ap.add_argument("--device", default=None)
ap.add_argument("--grey", default="cocr", choices=["cocr", "matched", "noise", "matched_noise"],
                help="cocr: the CoCr percentile normalisation (pre-registered); matched: grey-matched helped case")
ap.add_argument("--grey_ref", default="median", choices=["median", "s2", "s3", "s4", "s5", "s6"],
                help="CoCr reference for --grey matched: median over the 5 parts, or one part")
args = ap.parse_args()
args.res = args.res or LR.path("results", "simpod_bb", args.model)
args.out = args.out or f"outputs_v4/simpod_bb/{args.model}"
args.ckpt_model = args.ckpt_model or args.model
DEGR = args.model.split("_")[0]
if args.smoke:
    args.snr, args.factors, args.folds, args.tag = [2], [2], [0], args.tag or "smoke"
    args.crop = args.crop or 160
if args.tag:
    args.res, args.out = f"{args.res}_{args.tag}", f"{args.out}_{args.tag}"
    args.data = f"{args.data}_crop{args.crop}" if args.crop else args.data
GREY_SUFFIX = {"matched": f"_grey_{args.grey_ref}", "matched_noise": f"_grey_noise_{args.grey_ref}",
               "noise": "_noisenorm"}.get(args.grey, "")
args.res, args.out = args.res + GREY_SUFFIX, args.out + GREY_SUFFIX
ZDIR = LR.path("simpod", "zips") if not args.local_zips else args.local_zips   # zips shared by all tags
for d in (args.data, args.res, args.out, ZDIR):
    os.makedirs(d, exist_ok=True)
T0 = time.time()
LOGF = open(f"{args.out}/run.log", "a", encoding="utf-8")


def log(*a):
    s = f"[{(time.time() - T0) / 3600:5.2f} h] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOGF.write(s + "\n"); LOGF.flush()


def mem():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return f"RAM used {(vm.total - vm.available) / 2**30:.1f} of {vm.total / 2**30:.0f} GB"
    except Exception:
        return ""


# ---------------------------------------------------------------- safety helpers
def save_atomic(path, writer):
    """writer(tmp_path) writes the file; it is renamed into place only when complete."""
    base, ext = os.path.splitext(path)
    if ext == ".gz":
        base, ext2 = os.path.splitext(base); ext = ext2 + ext
    tmp = f"{base}.tmp{ext}"
    writer(tmp)
    os.replace(tmp, path)


def save_npy_atomic(path, arr):
    save_atomic(path, lambda t: np.save(t, arr))


def done_units():
    p = f"{args.out}/done_units.json"
    return set(json.load(open(p))) if os.path.exists(p) else set()


def mark_done(u):
    d = done_units() | {u}
    save_atomic(f"{args.out}/done_units.json", lambda t: json.dump(sorted(d), open(t, "w"), indent=1))


def stop_requested():
    return os.path.exists(f"{args.out}/STOP")


class RunLock:
    """Refuses a second copy of this run (same --out). Held for the whole run, released on exit."""

    def __init__(self, p):
        self.p, self.fh = p, None

    def __enter__(self):
        self.fh = open(self.p, "a+")
        try:
            if sys.platform == "win32":
                import msvcrt
                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"another copy of run_sim_pod.py is running with {args.out} (lock {self.p}); not starting a second one")
        return self

    def __exit__(self, *a):
        try:
            if sys.platform == "win32":
                import msvcrt
                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self.fh.close()


# ---------------------------------------------------------------- fetch
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def url_of(name):
    return f"{args.base_url}/{urllib.parse.quote(name)}"


def download(url, dst, size):
    part = dst + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers=dict(UA, **({"Range": f"bytes={have}-"} if have else {})))
    last = 0
    with urllib.request.urlopen(req, timeout=120) as r:
        resumed = bool(have) and getattr(r, "status", None) == 206
        with open(part, "ab" if resumed else "wb") as fh:
            have = have if resumed else 0
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                fh.write(b)
                have += len(b)
                if time.time() - last > 30:
                    last = time.time()
                    log(f"  {os.path.basename(dst)}: {have / 1e9:.2f} / {size / 1e9:.2f} GB")
    os.replace(part, dst)


def fetch(keys):
    for key in keys:
        name = ZIPS[key]
        dst = f"{ZDIR}/{name}"
        ok_p = dst + ".sha256ok"
        if os.path.exists(ok_p) and os.path.exists(dst):
            continue
        if args.local_zips:
            if not os.path.exists(dst):
                raise SystemExit(f"missing {dst} (--local_zips)")
            log(f"{name}: local copy, {os.path.getsize(dst)} bytes (no checksum file to compare)")
            open(ok_p, "w").write("local\n")
            continue
        if not (os.path.exists(dst) and os.path.getsize(dst) == SIZES[key]):
            log(f"{name}: downloading {url_of(name)} ({SIZES[key] / 1e9:.2f} GB)")
            download(url_of(name), dst, SIZES[key])
        exp = urllib.request.urlopen(urllib.request.Request(url_of(name) + ".sha256", headers=UA), timeout=60).read().decode().split()[0].lower()
        got = sha256(dst)
        if got != exp:
            raise SystemExit(f"{name}: CHECKSUM MISMATCH (expected {exp}, got {got}); delete {dst} and run again")
        open(ok_p, "w").write(got + "\n")
        log(f"{name}: sha256 OK, {os.path.getsize(dst)} bytes")


# ---------------------------------------------------------------- volumes
def native_path(key):
    return f"{args.data}/native_{key}.npy"


def load_zip_stack(zp):
    """All TIFF slices of a NIST zip (names *_NNNN.tif), as cocr.load_stack, with a fallback for other names."""
    try:
        return cocr.load_stack(zp, log=lambda *a: log(*a))
    except (ValueError, IndexError):
        import tifffile
        with zipfile.ZipFile(zp) as zf:
            names = sorted(n for n in zf.namelist() if n.lower().endswith((".tif", ".tiff")))
            first = tifffile.imread(io.BytesIO(zf.read(names[0])))
            vol = np.empty((len(names),) + first.shape, first.dtype)
            for k, n in enumerate(names):
                vol[k] = tifffile.imread(io.BytesIO(zf.read(n)))
            return vol


def make_native(keys):
    for key in keys:
        p = native_path(key)
        if os.path.exists(p):
            continue
        v = load_zip_stack(f"{ZDIR}/{ZIPS[key]}")
        if args.crop:   # test only: a slab of `crop` slices through the middle (whole cross-section kept)
            z0 = max(0, (v.shape[0] - args.crop) // 2)
            v = np.ascontiguousarray(v[z0:z0 + args.crop])
        save_npy_atomic(p, v)
        log(f"native {key}: {v.shape} {v.dtype} -> {p}")


def geometry():
    """Specimen box and cylinder circle from the noise-level-2 scan only (no labels), on the native grid."""
    p = f"{args.data}/geom.json"
    if os.path.exists(p):
        return json.load(open(p))
    from skimage.filters import threshold_otsu
    ref = 2 if os.path.exists(native_path(2)) else args.snr[0]
    v = np.load(native_path(ref), mmap_mode="r")
    T = float(threshold_otsu(np.asarray(v[::4, ::4, ::4], np.float32)))
    metal = ndi.binary_opening(np.asarray(v) >= T, iterations=1)
    spec = np.stack([ndi.binary_fill_holes(s) for s in metal])
    zs = np.nonzero(spec.any((1, 2)))[0]
    proj = spec.any(0)
    ys, xs = np.nonzero(proj)
    Z, H, W = v.shape
    m = 6   # native voxels of margin around the specimen
    box = [int(max(0, zs.min() - m)), int(min(Z, zs.max() + 1 + m)), int(max(0, ys.min() - m)), int(min(H, ys.max() + 1 + m)),
           int(max(0, xs.min() - m)), int(min(W, xs.max() + 1 + m))]
    # circle: centre and radius of the largest specimen cross-section (the cylinder), checked for roundness
    areas = spec.sum((1, 2))
    zc = int(areas.argmax())
    yy, xx = np.nonzero(spec[zc])
    cy, cx = float(yy.mean()), float(xx.mean())
    r = float(np.sqrt(areas[zc] / np.pi))
    disk = np.hypot(*np.mgrid[:H, :W] - np.array([cy, cx])[:, None, None]) <= r
    roundness = float((disk & spec[zc]).sum() / (disk | spec[zc]).sum())   # IoU with the equal-area disk
    g = dict(ref_noise_level=ref, otsu_T=T, native_shape=[Z, H, W], box=box, native_um=NATIVE_UM,
             circle_native=dict(cy=cy - box[2], cx=cx - box[4], r=r), roundness=roundness,
             end_faces=bool(not (spec[0].any() and spec[-1].any())), z_material=[int(zs.min() - box[0]), int(zs.max() + 1 - box[0])])
    s = FINE_UM / NATIVE_UM
    g["fine_shape"] = [int(np.floor((box[2 * i + 1] - box[2 * i]) * NATIVE_UM / FINE_UM)) for i in range(3)]
    g["circle_fine"] = dict(cy=(g["circle_native"]["cy"] + 0.5) / s - 0.5, cx=(g["circle_native"]["cx"] + 0.5) / s - 0.5, r=r / s)
    g["z_material_fine"] = [int(np.floor(g["z_material"][0] / s)), int(np.ceil(g["z_material"][1] / s))]
    save_atomic(p, lambda t: json.dump(g, open(t, "w"), indent=1))
    log(f"geometry: box {box}, fine shape {g['fine_shape']}, circle r {r:.1f} native px (roundness {roundness:.3f}), "
        f"end faces {g['end_faces']}")
    if roundness < 0.95:
        raise SystemExit("the specimen cross-section is not a circle about the z axis; check the slice orientation before going on")
    return g


def register(g):
    """The cylinder as a pseudo sample in cocr.SAMPLES (memory only), so the scorer's core rule and the overlays work."""
    c = g["circle_fine"]
    for s in SIM_ID.values():
        cocr.SAMPLES[s] = dict(voxel_um=FINE_UM, n_images=g["fine_shape"][0], kv=0, mask_d=2 * c["r"], cx=c["cx"], cy=c["cy"])


def _coords(n_out):
    """Native coordinate of each fine voxel centre (fine i -> native (i + 0.5) * 2.5 / 3.63 - 0.5)."""
    return (np.arange(n_out) + 0.5) * FINE_UM / NATIVE_UM - 0.5


def resample(src, box, shape, order, dst, dtype):
    """src native volume -> fine grid, slice by slice into a .npy memmap (low memory). order 1 trilinear, 0 nearest."""
    if os.path.exists(dst):
        return np.load(dst, mmap_mode="r")
    z0, z1, y0, y1, x0, x1 = box
    zc, yc, xc = (_coords(n) for n in shape)
    out = np.lib.format.open_memmap(dst + ".tmp.npy", mode="w+", dtype=dtype, shape=tuple(shape))
    if order == 0:
        iy = np.clip(np.rint(yc), 0, y1 - y0 - 1).astype(int); ix = np.clip(np.rint(xc), 0, x1 - x0 - 1).astype(int)
        for k, z in enumerate(zc):
            iz = int(np.clip(np.rint(z), 0, z1 - z0 - 1))
            out[k] = np.asarray(src[z0 + iz, y0:y1, x0:x1])[np.ix_(iy, ix)]
    else:
        Y, X = np.meshgrid(yc, xc, indexing="ij")
        for k, z in enumerate(zc):
            za = int(np.clip(np.floor(z), 0, z1 - z0 - 1)); zb = min(za + 1, z1 - z0 - 1); w = float(np.clip(z - za, 0, 1))
            sl = (1 - w) * np.asarray(src[z0 + za, y0:y1, x0:x1], np.float32) + w * np.asarray(src[z0 + zb, y0:y1, x0:x1], np.float32)
            v = ndi.map_coordinates(sl, [Y, X], order=1, mode="nearest")
            out[k] = np.clip(np.rint(v), 0, np.iinfo(dtype).max).astype(dtype) if np.issubdtype(dtype, np.integer) else v
    out.flush(); del out
    os.replace(dst + ".tmp.npy", dst)
    return np.load(dst, mmap_mode="r")


def fine_volumes(g):
    box, shape = g["box"], g["fine_shape"]
    gt = resample(np.load(native_path("gt"), mmap_mode="r"), box, shape, 0, f"{args.data}/fine_gt.npy", np.uint8)
    for n in args.snr:
        resample(np.load(native_path(n), mmap_mode="r"), box, shape, 1, f"{args.data}/fine_s{n}.npy", np.uint16)
    return gt


def labels(g):
    """solid, pores (bool, fine grid) and the scorer's ground-truth table. gt grey: 0 air, 1-21 pore class, 31 metal."""
    gt = np.asarray(np.load(f"{args.data}/fine_gt.npy", mmap_mode="r"))
    solid = gt == 31
    pores = (gt >= 1) & (gt <= 21)
    return gt, solid, pores


class Sim:
    """Labels, scorer and masks for the cylinder, in the shape cocr_ens.Data gives a CoCr part (cocr_overlay uses it)."""

    def __init__(self, g, sid):
        from poreseg import cocr_train3 as ct
        gt, solid, pores = labels(g)
        lab, rows = cocr.pore_table(pores, solid, FINE_UM, circle=sid)
        zlo, zhi = g["z_material_fine"]
        guard = cocr.GUARD_UM / FINE_UM
        self.zguard = (zlo + guard, zhi - guard) if g["end_faces"] else (-1e9, 1e9)
        for r in rows:
            sl = (slice(r["z0"], r["z1"]), slice(r["y0"], r["y1"]), slice(r["x0"], r["x1"]))
            cl = gt[sl][lab[sl] == r["id"]]
            k = int(np.bincount(cl[(cl >= 1) & (cl <= 21)], minlength=22).argmax())
            r["cls"] = "enclosed"
            r["size_class"] = k
            r["nominal_diam_um"] = (2 * k - 1) * NATIVE_UM
            r["nominal_sqrt_area_um"] = float(np.sqrt(np.pi) / 2 * r["nominal_diam_um"])
            zc = (r["z0"] + r["z1"] - 1) / 2
            r["near_surface"] = not (r["in_core"] and self.zguard[0] <= zc < self.zguard[1])
            r["in_core"] = not r["near_surface"]
        circ = cocr.circle_mask(sid, solid.shape[1:])
        core = cocr.circle_mask(sid, solid.shape[1:], cocr.guard_px(sid))
        core_vox = int(core.sum()) * max(0, int(min(self.zguard[1], solid.shape[0]) - max(self.zguard[0], 0)))
        self.D = dict(solid=solid, vox=FINE_UM, gl=lab, gr=rows, circ=circ, core=core,
                      core_mm3=core_vox * FINE_UM ** 3 * 1e-9,
                      scorer=ct.Scorer(lab, rows, solid, FINE_UM, ("enclosed",), circle=sid, core2d=core))
        self.sid = sid
        del gt, pores

    def prepare(self, mask):
        """scorer.prepare + the z guard near the cylinder's end faces (predictions there count as near-surface)."""
        P = self.D["scorer"].prepare(mask)
        for r in P["rows"]:
            zc = (r["z0"] + r["z1"] - 1) / 2
            r["in_core"] = bool(r.get("in_core", True) and self.zguard[0] <= zc < self.zguard[1])
        return P

    def score(self, mask):
        from poreseg import cocr_pod as cp
        P = self.prepare(mask)
        s = self.D["scorer"].score(P)
        s.update(cp.false_calls(self.D["scorer"], P, self.D["core_mm3"]))
        hit_ids = {gid for r in P["rows"] for gid in r["gt_ids"]}
        hits = pd.DataFrame([dict(gt_id=r["id"], size_class=r["size_class"], nominal_diam_um=r["nominal_diam_um"],
                                  nominal_sqrt_area_um=r["nominal_sqrt_area_um"], sqrt_area_um=r["sqrt_area_um"],
                                  voxels=r["voxels"], near_surface=int(r["near_surface"]), z0=r["z0"], z1=r["z1"],
                                  hit=int(r["id"] in hit_ids)) for r in self.D["gr"]])
        return P, s, hits


# ---------------------------------------------------------------- checks
def noise_metal(solid, pores, trim):
    """Pore-free interior metal for the noise level (as the sweep: >= 10 voxels from the outer surface in each slice,
    2 voxels from any pore), and also `trim` slices away from the cylinder's end faces: the per-slice rule cannot see
    a flat end face, and the blurred metal next to it would inflate the measured noise."""
    from poreseg import degrade
    im = degrade.interior_metal(solid)
    im &= ~ndi.binary_dilation(pores, iterations=2)
    zs = np.nonzero(solid.any((1, 2)))[0]
    if len(zs):
        lo, hi = zs.min(), zs.max() + 1
        if lo > 0:
            im[:lo + trim] = False
        if hi < solid.shape[0]:
            im[hi - trim:] = False
    return im


def native_noise_and_cnr(n, g):
    """Native metal noise (std, as the sweep's target) and CNR (as cocr.grey_stats) of noise level n, cropped box."""
    z0, z1, y0, y1, x0, x1 = g["box"]
    raw = np.asarray(np.load(native_path(n), mmap_mode="r")[z0:z1, y0:y1, x0:x1])
    gt = np.asarray(np.load(native_path("gt"), mmap_mode="r")[z0:z1, y0:y1, x0:x1])
    solid, pores = gt == 31, (gt >= 1) & (gt <= 21)
    im = noise_metal(solid, pores, 10)
    target = float(raw[im].astype(np.float32).std()) if im.any() else float("nan")
    core = np.ones(solid.shape[1:], bool)
    gs = cocr.grey_stats(raw, solid, pores, core, np.random.default_rng(0))
    return dict(target_sigma_native=target, **{k: gs.get(k) for k in ("metal_median", "metal_std", "metal_mad_sigma", "pore_median", "cnr")})


def cocr_cnr():
    vals = []
    for p in sorted(glob.glob("outputs_cocr/data/summary_s*.json")):
        j = json.load(open(p))
        c = j.get("cnr", j.get("grey", {}).get("cnr") if isinstance(j.get("grey"), dict) else None)
        if c is not None and np.isfinite(c):
            vals.append(float(c))
    return vals


def checks(g):
    p = f"{args.out}/checks.json"
    if os.path.exists(p):
        return json.load(open(p))
    out = dict(native_um=NATIVE_UM, fine_um=FINE_UM, geometry=g)
    # 1. pores per size class and measured diameters on the native grid (voxel-size check)
    z0, z1, y0, y1, x0, x1 = g["box"]
    gtn = np.asarray(np.load(native_path("gt"), mmap_mode="r")[z0:z1, y0:y1, x0:x1])
    lab, n = ndi.label((gtn >= 1) & (gtn <= 21))
    cls_rows = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == i
        k = int(np.bincount(gtn[sl][m], minlength=22)[1:22].argmax() + 1)
        cls_rows.append(dict(size_class=k, nominal_vox=2 * k - 1, extent_vox=max(s.stop - s.start for s in sl),
                             eq_diam_vox=float((6 * m.sum() / np.pi) ** (1 / 3))))
    C = pd.DataFrame(cls_rows)
    per = C.groupby("nominal_vox").agg(n=("size_class", "size"), extent_med=("extent_vox", "median"),
                                       eq_diam_med=("eq_diam_vox", "median")).reset_index()
    out["pores_native"] = int(n)
    out["per_class"] = per.to_dict("records")
    big = per[per.nominal_vox == per.nominal_vox.max()]
    out["largest_class_extent_vox"] = float(big.extent_med.iloc[0]) if len(big) else None
    log(f"check: {n} pores on the native grid (expected 420 uncropped); largest class nominal "
        f"{int(per.nominal_vox.max()) if len(per) else 0} vox, measured extent {out['largest_class_extent_vox']}")
    # 2. noise and contrast per noise level; nominal noise level for the verdict
    out["noise"] = {str(nl): native_noise_and_cnr(nl, g) for nl in args.snr}
    cc = cocr_cnr()
    out["cocr_cnr"] = cc
    if args.nominal == "auto" and cc:
        med = float(np.median(cc))
        out["nominal"] = int(min(args.snr, key=lambda nl: abs((out["noise"][str(nl)]["cnr"] or 1e9) - med)))
        out["nominal_rule"] = f"noise level whose CNR is closest to the CoCr parts' median CNR ({med:.2f})"
    else:
        out["nominal"] = int(args.nominal) if args.nominal != "auto" else (2 if 2 in args.snr else args.snr[0])
        out["nominal_rule"] = "set by --nominal" if args.nominal != "auto" else "CoCr CNR not found: noise level 2"
    log("check: noise / CNR " + "; ".join(f"level {k}: sigma {v['target_sigma_native']:.1f}, CNR {v['cnr']:.2f}" for k, v in out["noise"].items())
        + f"; CoCr CNR {['%.2f' % c for c in cc]}; nominal level {out['nominal']} ({out['nominal_rule']})")
    # 3. the ground truth scored against itself: every pore found, precision 1
    g_ = json.load(open(f"{args.data}/geom.json")); register(g_)
    S = Sim(g_, SIM_ID[args.snr[0]])
    _, s, hits = S.score(labels(g_)[2])
    out["self_score"] = dict(recall=float(hits.hit.mean()) if len(hits) else None, precision=s.get("precision"),
                             dice=s.get("dice"), pores_fine=len(hits), near_surface=int(hits.near_surface.sum()) if len(hits) else 0)
    ok = len(hits) > 0 and hits.hit.all() and (s.get("precision") == 1.0)
    out["self_score_ok"] = bool(ok)
    log(f"check: ground truth vs itself: {out['self_score']} -> {'OK' if ok else 'FAILED'}")
    save_atomic(p, lambda t: json.dump(out, open(t, "w"), indent=1, default=float))
    if not ok:
        raise SystemExit("the ground truth does not score perfectly against itself; stopping before any model runs")
    return out


# ---------------------------------------------------------------- inputs per (noise level, factor)
def cocr_grey_ref(f):
    """Where CoCr metal and pores sit after the CoCr normalisation ((v - lo) / (hi - lo) * 2 - 1, cocr_real.make_x)
    at factor f: per part from its saved norm_lo/norm_hi and its native metal and pore medians (cocr.grey_stats)."""
    D = json.load(open(LR.path(f"work_{DEGR}", "degrade_info.json")))
    per = {}
    for s in (2, 3, 4, 5, 6):
        k, ps = f"f{f}_s{s}", f"outputs_cocr/data/summary_s{s}.json"
        if k not in D or not os.path.exists(ps):
            continue
        j = json.load(open(ps))
        lo, hi = D[k]["norm_lo"], D[k]["norm_hi"]
        per[f"s{s}"] = dict(metal=(j["metal_median"] - lo) / (hi - lo) * 2 - 1, pore=(j["pore_median"] - lo) / (hi - lo) * 2 - 1)
    if not per:
        raise SystemExit(f"no CoCr normalisation record for factor {f} in work_{args.model}/degrade_info.json")
    if args.grey_ref == "median":
        ref = dict(metal=float(np.median([v["metal"] for v in per.values()])), pore=float(np.median([v["pore"] for v in per.values()])))
    else:
        ref = dict(per[args.grey_ref])
    return dict(ref=ref, per_part=per, rule=args.grey_ref)


def cocr_grey_ref_noise(f):
    """v5: where CoCr metal and pores sit in option A's units (cocr_norm: x = 0.5 + 0.25 (v - M) / S) at factor f,
    per part from its saved norm_metal / norm_sigma (work_real_nn) and its native metal and pore medians."""
    from poreseg import cocr_norm
    D = json.load(open(LR.path("work_real_nn", "degrade_info.json")))
    per = {}
    for s in (2, 3, 4, 5, 6):
        k, ps = f"f{f}_s{s}", f"outputs_cocr/data/summary_s{s}.json"
        if k not in D or not os.path.exists(ps) or D[k].get("norm") != "noise":
            continue
        j = json.load(open(ps))
        M, S = D[k]["norm_metal"], D[k]["norm_sigma"]
        per[f"s{s}"] = dict(metal=cocr_norm.X_METAL + cocr_norm.X_SIGMA * (j["metal_median"] - M) / S,
                            pore=cocr_norm.X_METAL + cocr_norm.X_SIGMA * (j["pore_median"] - M) / S)
    if len(per) < 5:
        raise SystemExit(f"option A normalisation records for factor {f} incomplete in work_real_nn/degrade_info.json: {sorted(per)}")
    if args.grey_ref == "median":
        ref = dict(metal=float(np.median([v["metal"] for v in per.values()])), pore=float(np.median([v["pore"] for v in per.values()])))
    else:
        ref = dict(per[args.grey_ref])
    return dict(ref=ref, per_part=per, rule=args.grey_ref)


def noise_ms(stats, ref):
    """v5: (M, S) in option A's formula so that this scan's metal and pore medians land on ref['metal'], ref['pore']."""
    from poreseg import cocr_norm
    Mn, Pn = stats["metal_median"], stats["pore_median"]
    S = cocr_norm.X_SIGMA * (Mn - Pn) / (ref["metal"] - ref["pore"])
    M = Mn - (ref["metal"] - cocr_norm.X_METAL) * S / cocr_norm.X_SIGMA
    return float(M), float(S)


def make_x_noise_fixed(out_dir, s, scale, M, S, dst, chunk=64):
    """v5: cocr_norm.make_x_noise with given M, S (same inputs, noise realisation, formula, clip and dtype)."""
    from poreseg import cocr_norm, cocr_real
    info = json.load(open(f"{out_dir}/realinfo_s{s}.json"))
    add = cocr_real.add_for(info, scale)
    up_c = np.load(f"{out_dir}/upclean_s{s}.npy", mmap_mode="r")
    up_u = np.load(f"{out_dir}/upunit_s{s}.npy", mmap_mode="r")
    out = np.lib.format.open_memmap(dst + ".tmp.npy", mode="w+", dtype=np.float16, shape=up_c.shape)
    for z0 in range(0, up_c.shape[0], chunk):
        v = np.asarray(up_c[z0:z0 + chunk], np.float32) + add * np.asarray(up_u[z0:z0 + chunk], np.float32)
        out[z0:z0 + chunk] = (cocr_norm.X_METAL + cocr_norm.X_SIGMA * (v - M) / S).clip(-3, 3)
    out.flush(); del out
    os.replace(dst + ".tmp.npy", dst)
    return add


def grey_lohi(stats, ref):
    """lo, hi so that this scan's metal and pore medians map onto ref['metal'] and ref['pore']."""
    M, P = stats["metal_median"], stats["pore_median"]
    span = 2 * (M - P) / (ref["metal"] - ref["pore"])
    lo = M - (ref["metal"] + 1) / 2 * span
    return float(lo), float(lo + span)


def make_x_fixed(out_dir, s, scale, lo, hi, dst, chunk=64):
    """cocr_real.make_x with given lo, hi instead of the 2nd/98th percentiles (same formula, clip and dtype)."""
    from poreseg import cocr_real
    info = json.load(open(f"{out_dir}/realinfo_s{s}.json"))
    add = cocr_real.add_for(info, scale)
    up_c = np.load(f"{out_dir}/upclean_s{s}.npy", mmap_mode="r")
    up_u = np.load(f"{out_dir}/upunit_s{s}.npy", mmap_mode="r")
    out = np.lib.format.open_memmap(dst + ".tmp.npy", mode="w+", dtype=np.float16, shape=up_c.shape)
    for z0 in range(0, up_c.shape[0], chunk):
        v = np.asarray(up_c[z0:z0 + chunk], np.float32) + add * np.asarray(up_u[z0:z0 + chunk], np.float32)
        out[z0:z0 + chunk] = ((v - lo) / (hi - lo) * 2 - 1).clip(-3, 3)
    out.flush(); del out
    os.replace(dst + ".tmp.npy", dst)
    return add


def prep(n, f, g, target, chk=None):
    """Realistic degradation as the sweep (cocr_real), noise restored to the native scan's own metal noise."""
    from poreseg import cnn, cocr_real
    d = f"{args.data}/prep_bb/snr{n}_f{f}{GREY_SUFFIX}"
    os.makedirs(d, exist_ok=True)
    sid = SIM_ID[n]
    px, pc, ps = f"{d}/x.npy", f"{d}/coarse.npy", f"{d}/spec.npy"
    if all(os.path.exists(q) for q in (px, pc, ps, f"{d}/prep.json")):
        return d
    t = time.time()
    _, solid, pores = labels(g)
    raw = np.asarray(np.load(f"{args.data}/fine_s{n}.npy", mmap_mode="r"))   # uint16: build_parts copies it to float32
    info = cocr_real.build_parts(raw, solid, pores, f, sid, d, solid.shape, log=log)
    del raw
    # the sweep restores each part's own native (2.5 um) metal noise; here the native scan is at 3.63 um and the
    # trilinear map to 2.5 um smooths its noise, so the target is the native scan's noise (measured in 'check')
    if "target_sigma_fine_grid" not in info:   # patch once (build_parts returns the saved json on a restart)
        info["target_sigma_fine_grid"] = info["target_sigma"]
        info["sigma_blur_averaged_build_parts"] = info["sigma_blur_averaged"]
    info["target_sigma"] = float(target)
    # the noise left after blur + averaging, measured away from the end faces (see noise_metal)
    from poreseg import degrade
    clean = np.load(f"{d}/coarseclean_s{sid}.npy", mmap_mode="r")
    ci = degrade.coarse_mask(noise_metal(solid, pores, 10 + 3 * f), f, "all")[: clean.shape[0], : clean.shape[1], : clean.shape[2]]
    info["sigma_blur_averaged"] = float(np.asarray(clean)[ci].std()) if ci.any() else info["sigma_blur_averaged_build_parts"]
    del clean, ci
    info["add_nominal"] = cocr_real.add_for(info, 1.0)
    json.dump(info, open(f"{d}/realinfo_s{sid}.json", "w"), indent=1)
    circ = cocr.circle_mask(sid, solid.shape[1:])
    grey = {}
    if args.grey == "matched":
        gr = cocr_grey_ref(f)
        st = chk["noise"][str(n)]
        lo, hi = grey_lohi(st, gr["ref"])
        add = make_x_fixed(d, sid, 1.0, lo, hi, px)
        up_c = np.load(f"{d}/upclean_s{sid}.npy", mmap_mode="r"); up_u = np.load(f"{d}/upunit_s{sid}.npy", mmap_mode="r")
        sub = np.asarray(up_c[::4, ::4, ::4], np.float32) + add * np.asarray(up_u[::4, ::4, ::4], np.float32)
        plo, phi = (float(v) for v in np.percentile(sub[:, circ[::4, ::4]], [2, 98]))   # what v1 would have used
        del up_c, up_u, sub
        sig_x = 2 * target / (hi - lo)
        grey = dict(grey="matched", grey_ref=gr, nist_metal_median=st["metal_median"], nist_pore_median=st["pore_median"],
                    percentile_lo=plo, percentile_hi=phi, metal_noise_in_x=sig_x)
        log(f"snr{n} f{f}: grey-matched ({args.grey_ref}): CoCr metal {gr['ref']['metal']:+.3f}, pore {gr['ref']['pore']:+.3f}; "
            f"lo {lo:.0f}, hi {hi:.0f} (percentile rule: {plo:.0f}, {phi:.0f}); metal noise in x {sig_x:.3f}")
    elif args.grey == "matched_noise":   # v5: helped case in option A's units (#153)
        from poreseg import cocr_norm
        gr = cocr_grey_ref_noise(f)
        st = chk["noise"][str(n)]
        lo, hi = noise_ms(st, gr["ref"])   # lo, hi = M, S as in --grey noise
        add = make_x_noise_fixed(d, sid, 1.0, lo, hi, px)
        up_c = np.load(f"{d}/upclean_s{sid}.npy", mmap_mode="r"); up_u = np.load(f"{d}/upunit_s{sid}.npy", mmap_mode="r")
        sub = np.asarray(up_c[::4, ::4, ::4], np.float32) + add * np.asarray(up_u[::4, ::4, ::4], np.float32)
        Ml, Sl = cocr_norm.metal_stats(sub[:, circ[::4, ::4]])   # what --grey noise (label-free) would have used
        del up_c, up_u, sub
        sig_x = cocr_norm.X_SIGMA * target / hi
        grey = dict(grey="matched_noise", grey_ref=gr, nist_metal_median=st["metal_median"], nist_pore_median=st["pore_median"],
                    norm_metal=lo, norm_sigma=hi, labelfree_metal=Ml, labelfree_sigma=Sl, metal_noise_in_x=sig_x)
        log(f"snr{n} f{f}: grey-matched in option A units ({args.grey_ref}): CoCr metal {gr['ref']['metal']:+.3f}, "
            f"pore {gr['ref']['pore']:+.3f}; M {lo:.0f}, S {hi:.1f} (label-free rule: {Ml:.0f}, {Sl:.1f}); metal noise in x {sig_x:.3f}")
    elif args.grey == "noise":   # v4: the noise-normalised models' own label-free rule (poreseg.cocr_norm, #137)
        from poreseg import cocr_norm
        lo, hi, add = cocr_norm.make_x_noise(d, sid, 1.0, circ, px)   # lo, hi = metal peak M, metal noise S
        grey = dict(grey="noise", norm_metal=lo, norm_sigma=hi)
        log(f"snr{n} f{f}: noise normalisation: metal peak {lo:.0f}, metal noise {hi:.1f} (label-free, not helped)")
    else:
        lo, hi, add = cocr_real.make_x(d, sid, 1.0, circ, px)
    coarse = cocr_real.make_coarse(d, sid, 1.0)
    save_npy_atomic(pc, coarse)
    spec = cnn.specimen_mask(coarse, f, solid.shape, dilate=1)
    save_npy_atomic(ps, spec)
    for q in (f"upclean_s{sid}.npy", f"upunit_s{sid}.npy"):   # 2 x 4 bytes per voxel, no longer needed
        try:
            os.remove(f"{d}/{q}")
        except OSError:
            pass
    json.dump(dict(info, norm_lo=lo, norm_hi=hi, sigma_added=add, minutes=(time.time() - t) / 60, **grey), open(f"{d}/prep.json", "w"), indent=1, default=float)
    if grey:
        gp = f"{args.out}/grey_match.json"
        G = json.load(open(gp)) if os.path.exists(gp) else {}
        G[f"snr{n}_f{f}"] = dict(norm_lo=lo, norm_hi=hi, **grey)
        save_atomic(gp, lambda q: json.dump(G, open(q, "w"), indent=1, default=float))
    pt = f"{args.out}/prep_times.json"
    times = json.load(open(pt)) if os.path.exists(pt) else {}
    times[f"snr{n}_f{f}"] = (time.time() - t) / 60
    save_atomic(pt, lambda q: json.dump(times, open(q, "w"), indent=1))
    log(f"snr{n} f{f}: inputs built in {(time.time() - t) / 60:.1f} min (noise target {target:.1f}, added {add:.1f}); {mem()}")
    return d


# ---------------------------------------------------------------- units
def write_unit(u, rows, hits, extra, mask):
    od = f"{args.out}/units"
    os.makedirs(od, exist_ok=True); os.makedirs(f"{args.res}/pred", exist_ok=True)
    save_atomic(f"{args.res}/pred/{u}.npz", lambda t: np.savez_compressed(t, mask=cocr.pack(mask), width=mask.shape[-1]))
    save_atomic(f"{od}/rows_{u}.csv", lambda t: pd.DataFrame([rows]).to_csv(t, index=False))
    save_atomic(f"{od}/pores_{u}.csv.gz", lambda t: hits.to_csv(t, index=False))
    save_atomic(f"{od}/extra_{u}.json", lambda t: json.dump(extra, open(t, "w"), indent=1, default=float))
    mark_done(u)


def keep_keys(s):
    from poreseg.cocr_ens import KEEP
    return {k: s.get(k) for k in KEEP if k in s}


def otsu_unit(n, f, d, S):
    from poreseg import cocr_train3 as ct
    from poreseg import degrade
    from skimage.filters import threshold_otsu
    u = f"snr{n}_f{f}_otsu"
    t = time.time()
    coarse = np.load(f"{d}/coarse.npy", mmap_mode="r")
    cc = ct.coarse_circle(S.D["circ"], f, coarse.shape[1:])
    vals = np.asarray(coarse[::2])[:, cc][::7]
    T = float(threshold_otsu(vals))
    m = degrade.to_fine(np.asarray(coarse) < T, f, S.D["solid"].shape, order=0)
    m &= S.D["circ"][None]     # as the trainer's fine_mask (size cut 1, as the sweep's baseline) ...
    m &= np.load(f"{d}/spec.npy")   # ... and inside the specimen, as the U-Net (the cylinder has air above and below)
    P, s, hits = S.score(m)
    hits.insert(0, "method", "otsu")
    rows = dict(unit=u, snr=n, factor=f, fold=-1, method="otsu", T=T, **keep_keys(s), false_calls_per_mm3=s["false_calls_per_mm3"])
    write_unit(u, rows, hits, dict(minutes=(time.time() - t) / 60), m)
    log(f"{u}: Otsu T {T:.0f}: found {int(hits.hit[hits.near_surface == 0].sum())}/{int((hits.near_surface == 0).sum())} core pores, "
        f"precision {s['precision']:.3f}, false calls {s['false_calls_per_mm3']:.1f}/mm3")


def fold_threshold(f, k):
    """The probability threshold the averaged model ('ens') chose on its CoCr validation part in the sweep."""
    for base in (args.sweep_mirror, args.sweep_res):
        p = f"{base}/{args.model}/ens/folds/rows_f{f}_k{k}.csv"
        if os.path.exists(p):
            r = pd.read_csv(p)
            r = r[r.method == "ens"]
            if len(r):
                return float(r["T"].iloc[0]), p
    raise SystemExit(f"no sweep threshold for {args.model} f{f} k{k} (rows_f{f}_k{k}.csv in {args.sweep_mirror} or {args.sweep_res})")


def fold_unit(n, f, k, d, S, dev):
    import torch
    from poreseg import cocr_ens as ce
    from poreseg import cocr_train3 as ct
    from poreseg import model_bb
    ce.load_model = model_bb.load_model_any
    u = f"snr{n}_f{f}_k{k}"
    t = time.time()
    ckpts = [f"{args.sweep_res}/{args.ckpt_model}/seed{x}/checkpoints/unet_f{f}_fold{k}.pt" for x in args.seeds]
    miss = [p for p in ckpts if not os.path.exists(p)]
    if miss:
        raise SystemExit(f"{u}: missing sweep checkpoints: {miss}")
    T, tsrc = fold_threshold(f, k)
    x = np.load(f"{d}/x.npy", mmap_mode="r")
    spec = np.load(f"{d}/spec.npy")
    s1 = np.zeros(x.shape, np.float32); s2 = np.zeros(x.shape, np.float32)
    per = []
    for p in ckpts:
        tm = time.time()
        m, st = ce.load_model(p, dev)
        _, tt = ce.predict_plain_tta(m, x, k=st["args"]["k"], device=dev)
        tt = tt.astype(np.float32); s1 += tt; s2 += tt * tt
        per.append(dict(ckpt=p, best_iter=st.get("it"), own_thr=st.get("thr"), seconds=time.time() - tm))
        del m, tt
        if str(dev).startswith("cuda"):
            torch.cuda.empty_cache()
        if stop_requested():
            log(f"{u}: STOP file seen; leaving this unit unfinished (it is redone on restart)")
            raise SystemExit(0)
    nm = len(ckpts)
    mean = s1 / nm
    std = np.sqrt(np.maximum(s2 / nm - mean ** 2, 0) * nm / max(nm - 1, 1)).astype(np.float16)
    del s1, s2
    mk = ct.size_cut((mean >= T) & spec, 5)
    P, s, hits = S.score(mk)
    hits.insert(0, "method", "ens")
    core3 = S.D["core"][None] & spec
    band = (mean > 0.1) & (mean < 0.9) & core3
    unc = dict(scan_score=float(std[band].mean()) if band.any() else 0.0, band_fraction=float(band.mean()),
               scan_score_all_specimen=float(std[core3].mean()) if core3.any() else 0.0)
    del mean, std, band
    rows = dict(unit=u, snr=n, factor=f, fold=k, method="ens", T=T, T_source=tsrc, n_models=nm, **keep_keys(s),
                false_calls_per_mm3=s["false_calls_per_mm3"], scan_uncertainty=unc["scan_score"])
    write_unit(u, rows, hits, dict(minutes=(time.time() - t) / 60, models=per, uncertainty=unc), mk)
    core_h = hits[hits.near_surface == 0]
    log(f"{u}: found {int(core_h.hit.sum())}/{len(core_h)} core pores, precision {s['precision']:.3f}, dice {s['dice']:.3f}, "
        f"false calls {s['false_calls_per_mm3']:.1f}/mm3, scan uncertainty {unc['scan_score']:.4f}; "
        f"{(time.time() - t) / 60:.1f} min ({np.mean([q['seconds'] for q in per]):.0f} s per model); {mem()}")
    if k in args.overlay_folds:
        try:
            from poreseg import cocr_overlay as co
            raw = np.load(f"{args.data}/fine_s{n}.npy", mmap_mode="r")
            co.make_overlays(f"{args.res}/overlays/{u}", mk, S.D, x, raw, S.sid,
                             f"NIST simulated IN625, noise level {n}, {f}x, CoCr fold {k}: averaged U-Net ({nm} seeds)",
                             P=P, log=lambda *a: log(f"{u}:", *a))
        except Exception as e:   # for looking at the results only; never fatal
            log(f"{u}: overlays failed (results unaffected): {type(e).__name__}: {e}")


# ---------------------------------------------------------------- summary
def cocr_lopo():
    """CoCr reference from the sweep's own pore tables: pooled a90/95 and the leave-one-part-out a90 range per factor."""
    from poreseg import cocr_pod as cp
    out = {}
    for f in args.factors:
        fs = sorted(glob.glob(f"{args.sweep_mirror}/{args.model}/ens/folds/pores_f{f}_k*.csv.gz")) or \
             sorted(glob.glob(f"{args.sweep_res}/{args.model}/ens/folds/pores_f{f}_k*.csv.gz"))
        if not fs:
            continue
        df = pd.concat([pd.read_csv(p) for p in fs], ignore_index=True)
        df = df[(df.method == "ens") & (df.cls == "enclosed")]
        t = cp.pod_table(df, ["factor"])
        if len(t):
            out[f] = dict(n_folds=len(fs), **{k: t.iloc[0][k] for k in ("n", "a90", "a90_95", "a90_lopo_min", "a90_lopo_max")})
    return out


def summary():
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):   # tiny or perfectly separated fits overflow harmlessly
        _summary()


def _summary():
    from poreseg import cocr_pod as cp
    od = f"{args.out}/units"
    rows = [pd.read_csv(p) for p in sorted(glob.glob(f"{od}/rows_*.csv"))]
    if not rows:
        log("summary: no finished units yet"); return
    R = pd.concat(rows, ignore_index=True)
    H = []
    for p in sorted(glob.glob(f"{od}/pores_*.csv.gz")):
        u = os.path.basename(p)[len("pores_"):-len(".csv.gz")]
        h = pd.read_csv(p); h.insert(0, "unit", u); H.append(h)
    H = pd.concat(H, ignore_index=True).merge(R[["unit", "snr", "factor", "fold"]], on="unit")
    core = H[H.near_surface == 0]
    chk = json.load(open(f"{args.out}/checks.json")) if os.path.exists(f"{args.out}/checks.json") else {}
    nominal = chk.get("nominal", 2)
    ref = cocr_lopo()
    out = []
    for (n, f, meth), g in core.groupby(["snr", "factor", "method"]):
        fit = cp.fit_pod(g.sqrt_area_um, g.hit)            # pooled over the folds (same 420 pores each time)
        fit_nom = cp.fit_pod(g.nominal_sqrt_area_um, g.hit)
        per_fold = [cp.fit_pod(h.sqrt_area_um, h.hit)["a90"] for _, h in g.groupby("fold")] if meth == "ens" else []
        r = R[(R.snr == n) & (R.factor == f) & (R.method == meth)]
        pp, pm = r.pred_pores.sum(), r.pred_matched.sum()
        row = dict(snr=n, factor=f, method=meth, folds=int(g.fold.nunique()) if meth == "ens" else 0, pores=int(g.gt_id.nunique()),
                   recall=float(g.hit.mean()), a50=fit["a50"], a90=fit["a90"], a90_95=fit["a90_95"], note=fit["note"],
                   a90_nominal_size=fit_nom["a90"], a90_95_nominal_size=fit_nom["a90_95"],
                   a90_fold_min=float(np.nanmin(per_fold)) if per_fold and np.isfinite(per_fold).any() else np.nan,
                   a90_fold_max=float(np.nanmax(per_fold)) if per_fold and np.isfinite(per_fold).any() else np.nan,
                   pooled_precision=float(pm / pp) if pp else np.nan,
                   false_calls_per_mm3=float(r.false_calls_per_mm3.mean()), dice=float(r.dice.mean()),
                   near_surface_recall=float(H[(H.snr == n) & (H.factor == f) & (H.method == meth) & (H.near_surface == 1)].hit.mean())
                   if ((H.snr == n) & (H.factor == f) & (H.method == meth) & (H.near_surface == 1)).any() else np.nan)
        c = ref.get(f)
        if c:
            row.update(cocr_a90_95=c["a90_95"], cocr_a90_lopo_min=c["a90_lopo_min"], cocr_a90_lopo_max=c["a90_lopo_max"])
        if meth == "ens" and n == nominal:
            if not c:
                row["verdict"] = "no CoCr reference (sweep pore tables not found)"
            elif row["folds"] < len(args.folds):
                row["verdict"] = f"incomplete ({row['folds']} of {len(args.folds)} folds)"
            elif not np.isfinite(row["a90_95"]):
                row["verdict"] = ("not decided by the rule: " + (fit["note"] or "a90/95 not defined")
                                  + (" (every pore found)" if row["recall"] == 1.0 else ""))
            else:
                inside = c["a90_lopo_min"] <= row["a90_95"] <= c["a90_lopo_max"]
                prec_ok = row["pooled_precision"] >= 0.70
                row["verdict"] = "transfers" if (inside and prec_ok) else "does not transfer"
                row["verdict_detail"] = (f"a90/95 {row['a90_95']:.1f} um {'inside' if inside else 'outside'} CoCr range "
                                         f"{c['a90_lopo_min']:.1f}-{c['a90_lopo_max']:.1f} um; precision {row['pooled_precision']:.3f} "
                                         f"{'>=' if prec_ok else '<'} 0.70")
        out.append(row)
    Tb = pd.DataFrame(out).sort_values(["method", "snr", "factor"])
    save_atomic(f"{args.out}/pod_summary.csv", lambda t: Tb.to_csv(t, index=False))
    lines = ["Detection reliability on NIST mds2-2846 (simulated IN625, known spherical pores); CoCr U-Nets, no retraining",
             f"written {time.strftime('%Y-%m-%d %H:%M')}; units done: {len(done_units())}; nominal noise level {nominal} "
             f"({chk.get('nominal_rule', '')})",
             *([f"HELPED CASE: grey-matched normalisation (reference {args.grey_ref}; uses this scan's labelled metal and pore "
                "medians); not the pre-registered result"] if args.grey == "matched" else []),
             *([f"HELPED CASE: grey-matched in option A (noise) units (reference {args.grey_ref}; uses this scan's labelled "
                "metal and pore medians); not the pre-registered result (#153)"] if args.grey == "matched_noise" else []),
             "a90 / a90/95 in um of sqrt(area) (Murakami), core pores only (60 um from the cylinder surface); fits pool the",
             "folds (the same pores each time, so the bound is narrower than an independent sample would give; the fold range",
             "is the spread). Rule fixed before any result (2026-11-24): transfers if a90/95 at the nominal noise level lies",
             "inside the CoCr leave-one-part-out a90 range at the same factor and pooled precision >= 0.70.", ""]
    cols = ["method", "snr", "factor", "folds", "recall", "a90", "a90_95", "a90_fold_min", "a90_fold_max", "pooled_precision",
            "false_calls_per_mm3", "cocr_a90_lopo_min", "cocr_a90_lopo_max", "verdict"]
    lines.append(Tb[[c for c in cols if c in Tb.columns]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    for _, r in Tb.dropna(subset=["verdict"]).iterrows() if "verdict" in Tb.columns else []:
        lines.append(f"verdict {r['factor']}x: {r['verdict']}; {r.get('verdict_detail', '')}")
    save_atomic(f"{args.out}/report.txt", lambda t: open(t, "w", encoding="utf-8").write("\n".join(lines) + "\n"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        a = np.exp(np.linspace(np.log(2), np.log(200), 200))
        snrs = sorted(core.snr.unique())
        fig, axes = plt.subplots(1, len(snrs), figsize=(5.5 * len(snrs), 4.2), squeeze=False)
        for ax, n in zip(axes[0], snrs):
            for (f, meth), g in core[core.snr == n].groupby(["factor", "method"]):
                fit = cp.fit_pod(g.sqrt_area_um, g.hit)
                ax.plot(a, cp.pod_curve(fit, a), ls="-" if meth == "ens" else ":", label=f"{f}x {'U-Net' if meth == 'ens' else 'Otsu'}")
            ax.axhline(0.9, color="grey", lw=0.6); ax.axvline(50, color="grey", lw=0.6, ls="--")
            ax.set_xscale("log"); ax.set_xlabel("pore size sqrt(area) (um)"); ax.set_ylabel("POD"); ax.set_ylim(0, 1.02)
            ax.set_title(f"noise level {n}{' (nominal)' if n == nominal else ''}"); ax.legend(fontsize=7)
        fig.suptitle("CoCr U-Nets on NIST simulated IN625 (known pores), no retraining")
        fig.tight_layout()
        save_atomic(f"{args.out}/pod_curves.png", lambda t: fig.savefig(t, dpi=110, format="png"))
        plt.close(fig)
    except Exception as e:
        log(f"summary: figure failed: {type(e).__name__}: {e}")
    log(f"summary: {len(Tb)} rows -> {args.out}/pod_summary.csv, report.txt")


# ---------------------------------------------------------------- driver
def main():
    keys = ["gt", "gtbin"] + list(args.snr)
    st = args.stage
    P = ("all", "prepare")
    if st in P + ("fetch",):
        fetch(keys)
    if st in P + ("native",):
        make_native(["gt"] + list(args.snr))
    if st in P + ("geom", "fine", "check", "units"):
        g = geometry(); register(g)
    if st in P + ("fine",):
        fine_volumes(g)
    if st in P + ("check",):
        checks(g)
    if st in ("all", "units"):
        import torch
        chk = checks(g)
        dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        log(f"units: device {dev}; {mem()}")
        nominal = chk["nominal"]
        order = [nominal] + [n for n in args.snr if n != nominal]
        for f in args.factors:
            for n in order:
                done = done_units()
                todo = [k for k in args.folds if f"snr{n}_f{f}_k{k}" not in done]
                otsu_todo = f"snr{n}_f{f}_otsu" not in done
                if not todo and not otsu_todo:
                    continue
                if stop_requested():
                    log("STOP file found: stopping before the next (noise level, factor); delete it to continue"); return
                d = prep(n, f, g, chk["noise"][str(n)]["target_sigma_native"], chk)
                S = Sim(g, SIM_ID[n])
                if otsu_todo:
                    otsu_unit(n, f, d, S); summary()
                for k in todo:
                    if stop_requested():
                        log("STOP file found: stopping after the last finished unit; delete it to continue"); return
                    fold_unit(n, f, k, d, S, dev)
                    summary()
                del S
                if not args.keep_inputs:
                    shutil.rmtree(d, ignore_errors=True)
                    if os.path.exists(d):
                        log(f"WARNING could not remove {d}; delete it by hand when nothing runs")
        log("all units finished")
    if st in ("all", "summary", "units"):
        summary()


if __name__ == "__main__":
    with RunLock(f"{args.out}/run.lock"):
        log(f"run_sim_pod.py {' '.join(sys.argv[1:])} | out {args.out} | data {args.data} | {mem()}")
        main()
