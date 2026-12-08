"""Epochalypse (Yahalomi et al. 2026) catalog -> padded batches + truths.

Layout after their catalog/download_catalog.sh:

    data/injected_solutions_<pop>.parquet          one row per system
    data/simulated_astrometry/<pop>/epochs_rank*.parquet   one row per FOV transit
    data/simulated_astrometry/<pop>/truths_rank*.parquet   per-shard truths (not read)

Conventions, checked against their src/epochalypse/astrometry.py:
* times are TCB JD; their reference epoch is JD 2457936.875, same as ours
* w = (ra terms) sin(psi) + (dec terms) cos(psi), same as ours
* period_k is in years, M_anom_k is the mean anomaly at the reference epoch
  in degrees, so our phi_p = -M_anom (mod 2 pi)
Orientation angles follow jaxoplanet's sky convention, which differs from
gaiamock's; nothing here compares orientations, only P, e and phi_p, which
are physical.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .orbit import DAYS_PER_YEAR, DR4_REF_JD

EPOCH_COLUMNS = ["system_id", "obs_time_tcb", "centroid_pos_al", "centroid_pos_error_al", "parallax_factor_al",
                 "scan_pos_angle"]


TRUTH_COLUMNS = ["system_id", "n_planets", "period_1", "ecc_1", "M_anom_1", "snr_total_1", "snr_total_2",
                 "mass_st_msun"]


def truths(path, columns=None):
    """One row per system. Asked-for columns the file doesn't have are skipped."""
    import pandas as pd
    import pyarrow.parquet as pq

    if columns is not None:
        have = set(pq.read_schema(path).names)
        columns = [c for c in columns if c in have]
    return pd.read_parquet(path, columns=columns)


def high_snr(truth, floor=5.0):
    """Their high-SNR rule: every injected companion has snr_total >= floor."""
    n = truth["n_planets"].to_numpy()
    ok = np.ones(len(truth), dtype=bool)
    for k in (1, 2):
        col = f"snr_total_{k}"
        if col in truth:
            v = truth[col].to_numpy(dtype=float)
            ok &= (n < k) | (v >= floor)
    return ok & (n > 0)


def orbit_truth(truth, k=1):
    """(log10 P [days], e, phi_p) of companion k, in our conventions."""
    P_days = truth[f"period_{k}"].to_numpy(dtype=float) * DAYS_PER_YEAR
    e = truth[f"ecc_{k}"].to_numpy(dtype=float).copy()
    phi = np.remainder(-np.radians(truth[f"M_anom_{k}"].to_numpy(dtype=float)), 2 * math.pi)
    return np.log10(P_days), e, phi


def healpix_region(source_id, level=3):
    """Nested HEALPix index at `level` straight from a Gaia source_id (level 12 lives in bits 35+)."""
    sid = np.asarray(source_id, dtype=np.int64)
    return (sid // 2**35) // 4 ** (12 - level)


def load_epochs(files, system_ids=None):
    """Concatenate epoch shards, optionally keeping only some systems."""
    import pyarrow.dataset as ds

    dataset = ds.dataset([str(f) for f in files], format="parquet")
    filt = None
    if system_ids is not None:
        filt = ds.field("system_id").isin(list(system_ids))
    return dataset.to_table(columns=EPOCH_COLUMNS, filter=filt).to_pandas()


class Epochs:
    """Loaded epochs, sorted and indexed once, so batches are cheap to cut.

    Sorting and grouping the whole frame for every batch took minutes per
    50k systems; this does it once.
    """

    def __init__(self, epochs):
        epochs = epochs.sort_values(["system_id", "obs_time_tcb"], kind="stable")
        self.rows = epochs.groupby("system_id", sort=False).indices
        self.cols = {
            "t": (epochs["obs_time_tcb"].to_numpy(dtype=float) - DR4_REF_JD) / DAYS_PER_YEAR,
            "psi": epochs["scan_pos_angle"].to_numpy(dtype=float),
            "f": epochs["parallax_factor_al"].to_numpy(dtype=float),
            "w": epochs["centroid_pos_al"].to_numpy(dtype=float),
            "sigma": epochs["centroid_pos_error_al"].to_numpy(dtype=float),
        }

    def ids(self):
        return set(self.rows)

    def batch(self, system_ids, device="cpu", dtype=torch.float32):
        """Padded tensors in `system_ids` order: (t, psi, f, w, sigma, mask)."""
        idx = [self.rows[s] for s in system_ids]
        L = max(len(r) for r in idx)
        B = len(idx)
        out = {k: np.zeros((B, L)) for k in self.cols}
        out["sigma"][:] = 1.0
        mask = np.zeros((B, L), dtype=bool)
        for i, r in enumerate(idx):
            n = len(r)
            for k, v in self.cols.items():
                out[k][i, :n] = v[r]
            mask[i, :n] = True
        tens = [torch.as_tensor(out[k], dtype=dtype, device=device) for k in ("t", "psi", "f", "w", "sigma")]
        return (*tens, torch.as_tensor(mask, device=device))


def to_batch(epochs, system_ids, device="cpu", dtype=torch.float32):
    """Padded tensors in `system_ids` order: (t, psi, f, w, sigma, mask)."""
    return Epochs(epochs).batch(system_ids, device=device, dtype=dtype)


def epoch_files(root, population):
    """The epoch shards only: each shard folder also holds a truths_rank*.parquet per rank."""
    return sorted(Path(root, "data", "simulated_astrometry", population).glob("epochs_*.parquet"))
