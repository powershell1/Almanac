"""Fetch the parts of the Epochalypse catalog the kill test reads.

    python scripts/fetch_epochalypse.py ROOT tables 0_companion
    python scripts/fetch_epochalypse.py ROOT 1_companion --staging /kaggle/temp

Same layout as their catalog/download_catalog.sh (Zenodo record 23789041):
tables under ROOT/data and ROOT/periodograms, each simulated_astrometry tar
unpacked into ROOT/data/simulated_astrometry/<pop>/. Their index tables,
stars.csv and the 2-companion files are skipped; nothing here reads them.

From some networks Zenodo serves ~13 kB/s and hangs up every few MB. So each
file is pulled by a loop of fresh curl calls, each resuming from whatever is
on disk. Not curl's own --retry: on a retry curl cuts the file back to where
that call started, so ten failed retries in a row keep nothing. Every file is
then checked against the size and md5 the record lists.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

RECORD = 23789041
API = f"https://zenodo.org/api/records/{RECORD}"
FILES = f"https://zenodo.org/records/{RECORD}/files"

TABLES = {
    "manifest.json": "periodograms",
    "calibration.json": "periodograms",
    "period_grid.parquet": "periodograms",
    "injected_solutions_0_companion.parquet": "data",
    "injected_solutions_1_companion.parquet": "data",
    "injected_solutions_1_companion_high_snr.parquet": "data",
    "characterization_0_companion.parquet": "periodograms",
    "characterization_1_companion.parquet": "periodograms",
    "characterization_1_companion_high_snr.parquet": "periodograms",
}
POPULATIONS = ("0_companion", "1_companion", "2_companion")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def record_files(tries=30):
    """name -> (size, md5) from the record's metadata."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(API, timeout=60) as r:
                meta = json.load(r)
            return {f["key"]: (int(f["size"]), f["checksum"].removeprefix("md5:")) for f in meta["files"]}
        except OSError as e:
            log(f"record metadata: {e}; retry in 60 s ({k + 1}/{tries})")
            time.sleep(60)
    raise RuntimeError("Zenodo never answered")


def md5sum(path, block=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while chunk := fh.read(block):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, size, md5=None, max_stalls=30):
    """Resume until dest holds `size` bytes with the right md5.

    Gives up after max_stalls calls in a row that add nothing; a call that
    makes progress resets the count, however short it was cut.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    stalls = bad = 0
    t0 = time.time()
    while True:
        have = dest.stat().st_size if dest.exists() else 0
        if have > size:
            dest.unlink()
            have = 0
        if have == size:
            if md5 is None or md5sum(dest) == md5:
                mb = size / 1e6
                log(f"ok    {dest} ({mb:.1f} MB, {mb / max(time.time() - t0, 1e-3):.2f} MB/s)")
                return
            bad += 1
            dest.unlink()
            if bad >= 3:
                raise RuntimeError(f"{dest}: md5 wrong {bad} times")
            log(f"md5 mismatch on {dest}, starting it over")
            continue
        cmd = ["curl", "-sS", "-f", "-L", "-C", "-", "--connect-timeout", "60",
               "--speed-limit", "1000", "--speed-time", "120", "-o", str(dest), url]
        rc = subprocess.run(cmd).returncode
        now = dest.stat().st_size if dest.exists() else 0
        if now > have:
            stalls = 0
            if now < size:
                log(f"      {dest.name}: {now / 1e6:.1f}/{size / 1e6:.1f} MB (curl {rc}), resuming")
            time.sleep(1)
        else:
            stalls += 1
            if stalls >= max_stalls:
                raise RuntimeError(f"{dest}: no progress in {stalls} tries (curl {rc})")
            wait = min(300, 10 * stalls)
            log(f"      {dest.name}: no progress (curl {rc}), retry in {wait} s")
            time.sleep(wait)


def population(root, pop, files, staging):
    out = Path(root, "data", "simulated_astrometry", pop)
    done = out / ".complete"
    if done.exists():
        log(f"ok    {out}")
        return
    name = f"simulated_astrometry_{pop}.tar"
    tar = Path(staging or root, name)
    fetch(f"{FILES}/{name}?download=1", tar, *files[name])
    log(f"unpacking {tar}")
    Path(root, "data").mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "--no-same-owner", "--no-same-permissions", "-xf", str(tar), "-C", str(Path(root, "data"))],
                   check=True)
    shards = list(out.glob("*.parquet"))
    if not shards:
        raise RuntimeError(f"{tar} unpacked no shards into {out}")
    done.write_text(f"{len(shards)} shards from {name}\n")
    tar.unlink()
    log(f"done  {out} ({len(shards)} shards)")


def disk(*paths):
    for p in dict.fromkeys(paths):
        u = shutil.disk_usage(p)
        log(f"disk  {p}: {u.free / 1e9:.1f} GB free of {u.total / 1e9:.1f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("parts", nargs="+", choices=("tables",) + POPULATIONS)
    ap.add_argument("--staging", help="where tars wait to be unpacked (default: root)")
    a = ap.parse_args()
    Path(a.root).mkdir(parents=True, exist_ok=True)
    if a.staging:
        Path(a.staging).mkdir(parents=True, exist_ok=True)
    disk(a.root, a.staging or a.root)
    files = record_files()
    t0 = time.time()
    for part in a.parts:
        if part == "tables":
            for name, sub in TABLES.items():
                fetch(f"{FILES}/{name}?download=1", Path(a.root, sub, name), *files[name])
        else:
            population(a.root, part, files, a.staging)
    disk(a.root, a.staging or a.root)
    log(f"ALL DONE in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
