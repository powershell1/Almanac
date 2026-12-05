"""Build a scan bank file.

    python scripts/build_bank.py nsl --nside 16 --out data/nsl_nside16.npz
    python scripts/build_bank.py gaiamock --scan-dir ~/.gaiamock/healpix_scans --out data/gaiamock_dr4.npz
"""

import argparse
import time
from pathlib import Path

import numpy as np

from almanac.scanlaw import ScanBank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["nsl", "gaiamock"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--nside", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scan-dir")
    a = ap.parse_args()
    t0 = time.time()
    if a.source == "nsl":
        bank = ScanBank.from_nsl(nside=a.nside or 16, seed=a.seed)
    else:
        bank = ScanBank.from_gaiamock(Path(a.scan_dir).expanduser(), nside=a.nside or 64)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    bank.save(a.out)
    c = bank.counts
    print(f"{len(bank)} pixels, transits per star: min {c.min()} median {int(np.median(c))} max {c.max()} "
          f"({time.time() - t0:.1f} s) -> {a.out}")


if __name__ == "__main__":
    main()
