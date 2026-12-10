"""Check the PC before any run (2026-11-23): Python, PyTorch + CUDA, GPU, memory, disk, and one timed training step
of the same 2.5D U-Net the sweep trains (batch 16, 128 x 128 patches, 5 slices in, mixed precision).
Usage (from the code folder, with the venv's python):  python check_pc.py
"""
import os
import platform
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poreseg import localrun as LR  # noqa: E402

print(f"python {sys.version.split()[0]} on {platform.platform()}")
try:
    import psutil
    vm = psutil.virtual_memory()
    print(f"RAM: {vm.total / 2**30:.1f} GB total, {vm.available / 2**30:.1f} GB available, {psutil.cpu_count(logical=False)} cores")
except ImportError:
    print("RAM: psutil not installed")
os.makedirs(LR.WORK, exist_ok=True)
for name, p in (("work folder (COCR_WORK)", LR.WORK), ("code folder", os.getcwd())):
    u = shutil.disk_usage(p)
    print(f"disk, {name} {p}: {u.free / 1e9:.0f} GB free of {u.total / 1e9:.0f} GB")

import torch  # noqa: E402

print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}, cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU visible to PyTorch: check that nvidia-smi works and that the CUDA wheel of torch is installed.")
d = torch.cuda.get_device_properties(0)
print(f"GPU: {d.name}, {d.total_memory / 2**30:.1f} GB, compute capability {d.major}.{d.minor}")

from poreseg.model import UNet25D  # noqa: E402

dev = "cuda"
m = UNet25D(in_ch=5, base=32, depth=4).to(dev)
opt = torch.optim.Adam(m.parameters(), 1e-3)
scaler = torch.cuda.amp.GradScaler()
x = torch.randn(16, 5, 128, 128, device=dev)
y = (torch.rand(16, 1, 128, 128, device=dev) > 0.9).float()
torch.cuda.reset_peak_memory_stats()
for i in range(60):
    if i == 10:
        torch.cuda.synchronize(); t = time.time()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda"):
        out = m(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out.float(), y)
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
torch.cuda.synchronize()
ms = (time.time() - t) / 50 * 1000
print(f"training step (batch 16, 128 x 128, 5 slices, AMP): {ms:.1f} ms; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
print("(model compute only; the real step also samples patches on the CPU. Colab measured about 20 s per 100 real steps on an A100.)")
print("check OK")
