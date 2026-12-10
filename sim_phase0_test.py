"""Phase-0 test of the PyTorch CT simulator (poreseg/ctsim.py, #187). Synthetic phantoms only; no project data used.

1. Projector accuracy: a uniform sphere, compared with exact chord lengths.
2. Reconstruction: a CoCr-like cylinder (mu 0.5/mm) with spherical pores of known size; FDK; metal level, error,
   and which pores are visible after a mid-grey threshold.
3. Photon noise (Poisson) and timing on the GPU, extrapolated to a 1000^3 volume x 1,500 angles.
Writes outputs_v4/sim_phase0/{report.txt, slices.png}. Geometry here is generic (the Versa's distances are unknown).
"""
import math
import pathlib
import time

import numpy as np
import torch
from scipy import ndimage

from poreseg.ctsim import Geometry, add_poisson, fdk, forward_project

OUT = pathlib.Path("outputs_v4/sim_phase0")
OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def sync_time(fn, *a, **k):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = fn(*a, **k)
    torch.cuda.synchronize()
    return r, time.perf_counter() - t0


N, VOX = 256, 0.01                      # 256^3 voxels of 10 um
g = Geometry(dso=50.0, dsd=100.0, nu=320, nv=320, du=0.02, dv=0.02, nx=N, ny=N, nz=N, vox=VOX, n_angles=400)
ax = (torch.arange(N, device=dev, dtype=torch.float32) - (N - 1) / 2) * VOX
Z, Y, X = torch.meshgrid(ax, ax, ax, indexing="ij")
log(f"GPU {torch.cuda.get_device_name(0)}; torch {torch.__version__}")
log(f"Geometry: {N}^3 voxels of {VOX * 1000:.0f} um; DSO {g.dso} mm, DSD {g.dsd} mm (generic); "
    f"detector {g.nu}x{g.nv} of {g.du * 1000:.0f} um; {g.n_angles} angles")

# 1. sphere vs exact chords -------------------------------------------------------------------------------------
R_S = 0.8
sphere = ((X ** 2 + Y ** 2 + Z ** 2) <= R_S ** 2).float()
g1 = Geometry(**{**g.__dict__, "n_angles": 4})
p_s, t_fp1 = sync_time(forward_project, sphere, g1)
vv, uu = torch.meshgrid(*[(torch.arange(n, device=dev) - (n - 1) / 2) * d for n, d in ((g.nv, g.dv), (g.nu, g.du))],
                        indexing="ij")
src = torch.tensor([g.dso, 0.0, 0.0], device=dev)                 # angle 0
pix = torch.stack([-(g.dsd - g.dso) * torch.ones_like(uu), uu, vv], -1)
d = pix - src
d = d / d.norm(dim=-1, keepdim=True)
dist = torch.linalg.cross(src.expand_as(d), d, dim=-1).norm(dim=-1)  # distance of each ray from the centre
chord = 2 * torch.sqrt((R_S ** 2 - dist ** 2).clamp_min(0))
inner = dist < 0.9 * R_S
err = (p_s[0] - chord)[inner]
log("\n1. Projector vs exact sphere chords (rays within 90% of the radius)")
log(f"   mean error {err.mean().item() * 1000:+.2f} um, mean |error| {err.abs().mean().item() * 1000:.2f} um, "
    f"max |error| {err.abs().max().item() * 1000:.2f} um; max chord {chord.max().item() * 1000:.0f} um "
    f"(voxelised sphere: errors of ~1 voxel = 10 um expected at most)")

# 2. cylinder with pores -----------------------------------------------------------------------------------------
MU = 0.5
phantom = ((X ** 2 + Y ** 2) <= 1.0 ** 2).float() * MU
pores = [(-0.5, 0.0, 0.0, 0.015), (-0.25, 0.3, 0.1, 0.025), (0.0, -0.4, -0.2, 0.040), (0.3, 0.3, 0.3, 0.060),
         (0.5, -0.2, -0.4, 0.080), (0.1, 0.6, 0.5, 0.020), (-0.6, -0.4, 0.6, 0.030)]   # x, y, z, radius (mm)
for x0, y0, z0, r in pores:
    phantom[((X - x0) ** 2 + (Y - y0) ** 2 + (Z - z0) ** 2) <= r ** 2] = 0.0
proj, t_fp = sync_time(forward_project, phantom, g)
rec, t_bp = sync_time(fdk, proj, g)
core = ((X ** 2 + Y ** 2) <= 0.85 ** 2) & (Z.abs() <= 0.6)
far = core.clone()
for x0, y0, z0, r in pores:
    far &= ((X - x0) ** 2 + (Y - y0) ** 2 + (Z - z0) ** 2) > (r + 0.05) ** 2
metal = rec[far]
log("\n2. FDK of a cylinder (radius 1 mm, mu 0.5/mm) with 7 spherical pores, noise-free, ram-lak")
log(f"   metal: mean {metal.mean().item():.4f} /mm (true 0.5000), sd {metal.std().item():.4f}; "
    f"RMSE over the core {torch.sqrt(((rec - phantom)[core] ** 2).mean()).item():.4f}")
lab, _ = ndimage.label((rec < MU / 2).cpu().numpy() & core.cpu().numpy())


def pore_table(vol, tag):
    lab, _ = ndimage.label(((vol < MU / 2) & core).cpu().numpy())
    for x0, y0, z0, r in pores:
        i = [int(round(c / VOX + (N - 1) / 2)) for c in (z0, y0, x0)]
        ctr = vol[i[0], i[1], i[2]].item()
        ids = np.unique(lab[i[0] - 1:i[0] + 2, i[1] - 1:i[1] + 2, i[2] - 1:i[2] + 2])
        ids = ids[ids > 0]
        nvox = int(np.isin(lab, ids).sum()) if ids.size else 0
        true_n = 4 / 3 * math.pi * (r / VOX) ** 3
        log(f"   {tag} pore r {r * 1000:3.0f} um: centre mu {ctr:+.3f}; "
            f"{'found' if ids.size else 'MISSED'}, {nvox} voxels vs {true_n:.0f} true")


pore_table(rec, "noise-free")

# 3. noise + timing -----------------------------------------------------------------------------------------------
I0 = 2e4
gen = torch.Generator(device=dev).manual_seed(0)
rec_n = fdk(add_poisson(proj, I0, gen), g)
log(f"\n3. Poisson noise, {I0:.0e} photons per pixel unattenuated (transmission through 2 mm here ~37%)")
log(f"   metal sd {rec_n[far].std().item():.4f} /mm -> contrast-to-noise (metal/sd) "
    f"{rec_n[far].mean().item() / rec_n[far].std().item():.1f}")
pore_table(rec_n, "noisy")
samples = g.n_angles * g.nu * g.nv * (2 * (math.sqrt(3) * (N - 1) / 2 * VOX + VOX) / (0.5 * VOX))
vox_ang = g.n_angles * N ** 3
log(f"\n   time: forward {t_fp:.1f} s ({samples / t_fp / 1e9:.1f} G samples/s), FDK {t_bp:.1f} s "
    f"({vox_ang / t_bp / 1e9:.1f} G voxel-angles/s); peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
big_fp = 1500 * 1100 * 1100 * 2 * math.sqrt(3) * 500 / 0.5 / (samples / t_fp)
big_bp = 1500 * 1000 ** 3 / (vox_ang / t_bp)
log(f"   extrapolated to 1000^3 voxels, 1100^2 detector, 1,500 angles: forward ~{big_fp / 60:.0f} min, "
    f"FDK ~{big_bp / 60:.0f} min per scan (volume 4 GB float32 on the GPU)")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axs = plt.subplots(1, 3, figsize=(15, 5))
k = int(round(0.3 / VOX + (N - 1) / 2))
for a, im, t in zip(axs, (phantom[k], rec[k], rec_n[k]), ("phantom z=0.3 mm", "FDK noise-free", f"FDK, I0={I0:.0e}")):
    a.imshow(im.cpu().numpy(), cmap="gray", vmin=-0.1, vmax=0.7)
    a.set_title(t)
    a.axis("off")
fig.tight_layout()
fig.savefig(OUT / "slices.png", dpi=90)
(OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
log(f"\nwrote {OUT / 'report.txt'} and slices.png")
