"""When Gaia looked at a star, which way it was scanning, and the parallax factor.

Everything downstream only needs (t, psi, f) per transit, so cadences are kept
in a ScanBank: one packed list of transits per HEALPix pixel. Two ways to fill
it:

* from_gaiamock: the GOST-based per-pixel files that ship with gaiamock
  (`gaiamock-download`). This is the real DR4 cadence.
* from_nsl: an emulator of the nominal scanning law, so the pipeline runs
  with no downloads at all. It is not GOST, but it gets the things the orbit
  problem cares about right: ~60-100 transits in clumps of 1-4, a 63 day
  precession beating against the year, and the alias family that comes with it.

Bank building is numpy on the CPU (done once); drawing batches is torch so it
can sit on the GPU next to the training loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .orbit import DR4_END_JD, DR4_REF_JD, DR4_START_JD, DAYS_PER_YEAR

OBLIQUITY_J2000 = math.radians(23.439291)

# nominal scanning law numbers (Gaia Collaboration 2016, A&A 595, A1)
SOLAR_ASPECT = math.radians(45.0)
PRECESSION_DAYS = 63.12
SPIN_DAYS = 0.25
BASIC_ANGLE = math.radians(106.5)
AC_HALF_WIDTH = math.radians(0.35)  # astrometric field, across scan
NSL_S = 4.223  # the "S" constant of the precession rate law


def sun_ecliptic(jd):
    """Geocentric ecliptic longitude (rad) and distance (au) of the Sun.

    Low-precision almanac formulae, good to ~0.01 deg; plenty for simulation.
    """
    n = np.asarray(jd, dtype=np.float64) - 2451545.0
    L = np.radians(280.460 + 0.9856474 * n)
    g = np.radians(357.528 + 0.9856003 * n)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    r = 1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g)
    return lam, r


def ecl_to_eq(v):
    """Rotate (..., 3) vectors from ecliptic to equatorial (J2000)."""
    ce, se = math.cos(OBLIQUITY_J2000), math.sin(OBLIQUITY_J2000)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    return np.stack([x, ce * y - se * z, se * y + ce * z], axis=-1)


def eq_to_ecl(v):
    ce, se = math.cos(OBLIQUITY_J2000), math.sin(OBLIQUITY_J2000)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    return np.stack([x, ce * y + se * z, -se * y + ce * z], axis=-1)


def observer_position(jd, l2_factor=1.01):
    """Barycentric position of Gaia in equatorial coordinates, au.

    Earth is put at minus the Sun's geocentric vector and Gaia 1% further out
    (L2). The Sun's own wobble about the barycentre (~0.01 au) is ignored.
    """
    lam, r = sun_ecliptic(jd)
    earth = -np.stack([r * np.cos(lam), r * np.sin(lam), np.zeros_like(lam)], axis=-1)
    return ecl_to_eq(earth * l2_factor)


def unit_vector(ra, dec):
    ra, dec = np.asarray(ra), np.asarray(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def local_triad(ra, dec):
    """East (p) and north (q) unit vectors at (ra, dec), radians."""
    ra, dec = np.asarray(ra), np.asarray(dec)
    p = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], axis=-1)
    q = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], axis=-1)
    return p, q


def parallax_factor(jd, ra, dec, psi):
    """Along-scan parallax factor: AL shift = parallax * f.

    The star appears displaced by -parallax * (R projected on the sky), with R
    the observer's barycentric position, so f = -(R.p) sin psi - (R.q) cos psi.
    """
    R = observer_position(jd)
    p, q = local_triad(ra, dec)
    return -(R * p).sum(-1) * np.sin(psi) - (R * q).sum(-1) * np.cos(psi)


def _spin_axis(jd):
    """Ecliptic unit vector of the spin axis under a nominal-style scanning law.

    nu is advanced with d nu / d lambda_sun proportional to
    sqrt(S^2 - cos^2 nu) + cos(xi) sin(nu), normalised so that one turn takes
    PRECESSION_DAYS on average. Integrated on the same grid we evaluate on.
    """
    lam, _ = sun_ecliptic(jd)
    lam = np.unwrap(lam)
    xi = SOLAR_ASPECT
    # one fine pass to get the normalisation, then integrate for real
    nus = np.linspace(0, 2 * np.pi, 4097)[:-1]
    shape = np.sqrt(NSL_S**2 - np.cos(nus) ** 2) + math.cos(xi) * np.sin(nus)
    # time per turn in units of lambda is mean(1/shape) * 2pi; we want 63.12 days
    lam_per_day = 2 * np.pi / 365.25
    k = (2 * np.pi * np.mean(1.0 / shape)) / (PRECESSION_DAYS * lam_per_day)
    nu = np.empty_like(lam)
    nu[0] = 0.0
    dlam = np.diff(lam)
    for i in range(len(dlam)):  # simple midpoint rule, steps are tiny
        a = nu[i]
        mid = a + 0.5 * dlam[i] * k * (np.sqrt(NSL_S**2 - np.cos(a) ** 2) + math.cos(xi) * np.sin(a))
        nu[i + 1] = a + dlam[i] * k * (np.sqrt(NSL_S**2 - np.cos(mid) ** 2) + math.cos(xi) * np.sin(mid))
    s = np.stack([np.cos(lam), np.sin(lam), np.zeros_like(lam)], axis=-1)  # towards the Sun
    kpole = np.array([0.0, 0.0, 1.0])
    m = np.cross(kpole, s)
    z = math.cos(xi) * s + math.sin(xi) * (np.cos(nu)[:, None] * kpole + np.sin(nu)[:, None] * m)
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def nsl_transits(ra, dec, start_jd=DR4_START_JD, end_jd=DR4_END_JD, step_days=0.02, seed=0):
    """Emulated transit list for each (ra, dec) in radians.

    Returns a list of (jd, psi, f) arrays, one per position. The spin phase at
    each passage is drawn at random (seeded), which is the one place this
    departs from a deterministic scanning law.
    """
    rng = np.random.default_rng(seed)
    jd_grid = np.arange(start_jd, end_jd, step_days)
    z_ecl = _spin_axis(jd_grid)
    u_eq = unit_vector(np.atleast_1d(ra), np.atleast_1d(dec))
    u_ecl = eq_to_ecl(u_eq)
    p, q = local_triad(np.atleast_1d(ra), np.atleast_1d(dec))
    out = []
    for j in range(len(u_ecl)):
        g = z_ecl @ u_ecl[j]
        k = np.nonzero(np.signbit(g[:-1]) != np.signbit(g[1:]))[0]
        frac = g[k] / (g[k] - g[k + 1])
        t_c = jd_grid[k] + frac * step_days
        rate = np.abs(g[k + 1] - g[k]) / step_days  # per day
        half = np.minimum(math.sin(AC_HALF_WIDTH) / np.maximum(rate, 1e-9), 2.0)
        jds, psis = [], []
        for tc, h, kk, fr in zip(t_c, half, k, frac):
            z = z_ecl[kk] + fr * (z_ecl[kk + 1] - z_ecl[kk])
            first = tc - h + rng.uniform(0, SPIN_DAYS)
            prec = np.arange(first, tc + h, SPIN_DAYS)
            foll = prec + BASIC_ANGLE / (2 * np.pi) * SPIN_DAYS
            foll = foll[foll <= tc + h]
            times = np.concatenate([prec, foll])
            if times.size == 0:
                continue
            scan = ecl_to_eq(np.cross(z, u_ecl[j]))
            psi = math.atan2(scan @ p[j], scan @ q[j])
            jds.append(times)
            psis.append(np.full(times.size, psi))
        if jds:
            jd_arr = np.concatenate(jds)
            psi_arr = np.concatenate(psis)
            order = np.argsort(jd_arr)
            jd_arr, psi_arr = jd_arr[order], psi_arr[order]
        else:
            jd_arr, psi_arr = np.zeros(0), np.zeros(0)
        f = parallax_factor(jd_arr, np.atleast_1d(ra)[j], np.atleast_1d(dec)[j], psi_arr)
        out.append((jd_arr, np.remainder(psi_arr, 2 * np.pi), f))
    return out


@dataclass
class ScanBank:
    """Packed transit lists, one per sky pixel. t in years from the DR4 epoch."""

    ra: np.ndarray  # (npix,) degrees
    dec: np.ndarray
    pixel: np.ndarray  # (npix,) HEALPix index (ring) or -1
    nside: int
    offsets: np.ndarray  # (npix + 1,)
    t: np.ndarray  # (ntot,)
    psi: np.ndarray
    f: np.ndarray
    source: str = ""

    @property
    def counts(self):
        return np.diff(self.offsets)

    def __len__(self):
        return len(self.ra)

    def save(self, path):
        np.savez_compressed(
            path, ra=self.ra, dec=self.dec, pixel=self.pixel, nside=self.nside,
            offsets=self.offsets, t=self.t, psi=self.psi, f=self.f, source=self.source,
        )

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        return cls(
            ra=d["ra"], dec=d["dec"], pixel=d["pixel"], nside=int(d["nside"]), offsets=d["offsets"],
            t=d["t"], psi=d["psi"], f=d["f"], source=str(d["source"]),
        )

    @classmethod
    def from_lists(cls, ra_deg, dec_deg, pixel, nside, lists, source):
        counts = np.array([len(x[0]) for x in lists])
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        cat = lambda i: np.concatenate([x[i] for x in lists]) if len(lists) else np.zeros(0)
        return cls(
            ra=np.asarray(ra_deg, np.float64), dec=np.asarray(dec_deg, np.float64),
            pixel=np.asarray(pixel, np.int64), nside=nside, offsets=offsets,
            t=((cat(0) - DR4_REF_JD) / DAYS_PER_YEAR).astype(np.float32),
            psi=cat(1).astype(np.float32), f=cat(2).astype(np.float32), source=source,
        )

    @classmethod
    def from_nsl(cls, nside=16, seed=0, pixels=None):
        import healpy as hp

        pix = np.arange(hp.nside2npix(nside)) if pixels is None else np.asarray(pixels)
        theta, phi = hp.pix2ang(nside, pix)
        ra, dec = phi, 0.5 * np.pi - theta
        lists = nsl_transits(ra, dec, seed=seed)
        return cls.from_lists(np.degrees(ra), np.degrees(dec), pix, nside, lists, "nsl")

    @classmethod
    def from_gaiamock(cls, scan_dir, nside=64, pixels=None):
        """Read gaiamock's healpix_64_<pix>.fits files, keeping the DR4 window."""
        import healpy as hp
        from astropy.table import Table

        pix = np.arange(hp.nside2npix(nside)) if pixels is None else np.asarray(pixels)
        theta, phi = hp.pix2ang(nside, pix)
        lists = []
        for p in pix:
            tab = Table.read(Path(scan_dir) / f"healpix_{nside}_{p}.fits")
            jd = np.asarray(tab["ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]"], np.float64)
            keep = (jd > DR4_START_JD) & (jd < DR4_END_JD)
            psi = np.asarray(tab["scanAngle[rad]"], np.float64)[keep]
            f = np.asarray(tab["parallaxFactorAlongScan"], np.float64)[keep]
            order = np.argsort(jd[keep])
            lists.append((jd[keep][order], psi[order], f[order]))
        return cls.from_lists(np.degrees(phi), 90 - np.degrees(theta), pix, nside, lists, "gaiamock")

    def subset(self, rows):
        rows = np.asarray(rows)
        lists = []
        for r in rows:
            a, b = self.offsets[r], self.offsets[r + 1]
            lists.append((self.t[a:b], self.psi[a:b], self.f[a:b]))
        counts = np.array([len(x[0]) for x in lists])
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return ScanBank(
            ra=self.ra[rows], dec=self.dec[rows], pixel=self.pixel[rows], nside=self.nside, offsets=offsets,
            t=np.concatenate([x[0] for x in lists]), psi=np.concatenate([x[1] for x in lists]),
            f=np.concatenate([x[2] for x in lists]), source=self.source,
        )

    def sky_split(self, test_frac=0.2, coarse_nside=4, seed=0):
        """Split rows by coarse HEALPix region, so test cadences are unseen."""
        import healpy as hp

        coarse = hp.ang2pix(coarse_nside, np.radians(90 - self.dec), np.radians(self.ra))
        regions = np.unique(coarse)
        rng = np.random.default_rng(seed)
        test_regions = rng.choice(regions, size=max(1, int(round(test_frac * len(regions)))), replace=False)
        is_test = np.isin(coarse, test_regions)
        return self.subset(np.nonzero(~is_test)[0]), self.subset(np.nonzero(is_test)[0])

    def to_torch(self, device="cpu"):
        return TorchScanBank(self, device)


class TorchScanBank:
    """Device-side copy of a ScanBank that can draw padded batches quickly."""

    def __init__(self, bank: ScanBank, device="cpu"):
        self.bank = bank
        self.device = torch.device(device)
        self.offsets = torch.as_tensor(bank.offsets, device=self.device)
        self.counts = self.offsets[1:] - self.offsets[:-1]
        self.t = torch.as_tensor(bank.t, device=self.device)
        self.psi = torch.as_tensor(bank.psi, device=self.device)
        self.f = torch.as_tensor(bank.f, device=self.device)
        self.max_len = int(self.counts.max())

    def draw(self, n, generator=None, rows=None, drop_frac=0.1, min_keep=12):
        """Random cadences: (t, psi, f, mask), each (n, L).

        A random `drop_frac` of transits is masked out per draw, as gaiamock
        does, so the same pixel gives a slightly different cadence each time.
        """
        if rows is None:
            rows = torch.randint(len(self.counts), (n,), device=self.device, generator=generator)
        L = self.max_len
        ar = torch.arange(L, device=self.device)
        idx = self.offsets[rows].unsqueeze(1) + ar
        valid = ar < self.counts[rows].unsqueeze(1)
        idx = torch.where(valid, idx, torch.zeros_like(idx))
        keep = torch.rand(n, L, device=self.device, generator=generator) >= drop_frac
        mask = valid & keep
        # never thin a star below min_keep transits
        short = mask.sum(1) < min_keep
        mask = torch.where(short.unsqueeze(1), valid, mask)
        return self.t[idx], self.psi[idx], self.f[idx], mask, rows
