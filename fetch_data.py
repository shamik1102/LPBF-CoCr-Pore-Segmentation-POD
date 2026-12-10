"""Get the data the local run needs (2026-11-23, move to the RTX 3090 PC).

1. Downloads NIST's raw CoCr scans (set1 samples 2-6, about 6.2 GB, public) to <COCR_WORK>/cocr_zips, resuming a
   partial download, and checks each against NIST's published SHA-256.
2. Checks the files copied by hand from Google Drive (AMBench_TH1_pipeline) into this code folder:
   required  outputs_cocr/data/labels_s<n>.npz and summary_s<n>.json (labels and grey levels for all 5 parts);
   optional  data/ (TH1 crop) and outputs/labels.npz, for the TH1 out-of-domain check (#63; skipped if missing);
             outputs_cocr/train_bext/results.csv (baseline rows for the go/no-go script);
             outputs_v4/quickwins (the quick-wins results, for the write-up).
Usage:  python fetch_data.py            (download + check)
        python fetch_data.py --check    (check only)
"""
import argparse
import hashlib
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poreseg import cocr, localrun as LR  # noqa: E402

SIZES = {2: 1248685767, 3: 1309952292, 4: 1268166915, 5: 1059819981, 6: 1317735379}   # bytes, as on Drive / NIST
ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true")
args = ap.parse_args()
ZIPS = LR.path("cocr_zips")
os.makedirs(ZIPS, exist_ok=True)
UA = {"User-Agent": "cocr-pipeline-fetch/1.0"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dst, size):
    part = dst + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers=dict(UA, **({"Range": f"bytes={have}-"} if have else {})))
    t0, last = time.time(), 0
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have and r.status == 206 else "wb") as fh:
        if have and r.status != 206:
            have = 0
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            fh.write(b)
            have += len(b)
            if time.time() - last > 30:
                last = time.time()
                print(f"  {os.path.basename(dst)}: {have / 1e9:.2f} / {size / 1e9:.2f} GB", flush=True)
    os.replace(part, dst)


ok = True
for s in cocr.SAMPLE_IDS:
    name = cocr.zip_names(s)[0]
    dst = f"{ZIPS}/{name}"
    if os.path.exists(LR.path("cocr_data", f"raw_s{s}.npy")):
        print(f"sample {s}: raw volume already unpacked (cocr_data/raw_s{s}.npy)"); continue
    if os.path.exists(f"data_cocr/zips/{name}") and os.path.getsize(f"data_cocr/zips/{name}") == SIZES[s]:
        print(f"sample {s}: on Drive in data_cocr/zips (checked when it was copied there)"); continue
    if not os.path.exists(dst):
        if args.check:
            print(f"sample {s}: MISSING {dst}"); ok = False; continue
        url = cocr.zip_urls(s)[0]
        print(f"sample {s}: downloading {url}", flush=True)
        download(url, dst, SIZES[s])
    exp = urllib.request.urlopen(urllib.request.Request(cocr.zip_urls(s)[0] + ".sha256", headers=UA), timeout=60).read().decode().split()[0].lower()
    got = sha256(dst)
    if got != exp:
        print(f"sample {s}: CHECKSUM MISMATCH for {dst} (expected {exp}, got {got}); delete it and run again"); ok = False
    else:
        print(f"sample {s}: sha256 OK, {os.path.getsize(dst)} bytes")

print("\nfiles copied from Drive (relative to the code folder):")
req = [f"outputs_cocr/data/labels_s{s}.npz" for s in cocr.SAMPLE_IDS] + [f"outputs_cocr/data/summary_s{s}.json" for s in cocr.SAMPLE_IDS]
opt = ["data/meta.json", "data/raw_crop_a.npy", "data/raw_crop_b.npy", "data/seg_crop_packed.npy", "outputs/labels.npz",
       "outputs_cocr/train_bext/results.csv", "outputs_v4/quickwins"]
for p in req:
    e = os.path.exists(p)
    ok &= e
    print(f"  {'ok     ' if e else 'MISSING'} {p}  (required)")
for p in opt:
    print(f"  {'ok     ' if os.path.exists(p) else 'missing'} {p}  (optional)")
print("\nall required data present" if ok else "\nSOME REQUIRED DATA IS MISSING (see above)")
sys.exit(0 if ok else 1)
