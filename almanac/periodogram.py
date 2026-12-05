"""Least-squares periodogram on top of the single-star model.

For a circular orbit the 4 Thiele-Innes columns become
cos(wt) sin psi, sin(wt) sin psi, cos(wt) cos psi, sin(wt) cos psi, all linear,
so each trial period costs one 4x4 solve once the 5 single-star columns have
been projected out. That projection is the whole trick: whiten, QR the
5-column block once per star, then every trial set of columns just has its
component in that span removed.

dchi2(P) = chi2(5 params) - chi2(5 + 4 params at period P)

This is the statistic the classical pipelines search with (kepmodel and the
DPAC port of it). The same machinery gives the acceleration (7-par) and
jerk (9-par) dchi2 of the Gaia cascade.
"""

from __future__ import annotations

import math

import torch

from .orbit import DAYS_PER_YEAR, DR4_BASELINE_DAYS, astrometric_columns


class Projector:
    """Whitened single-star fit for a batch of stars, reused across trial models."""

    def __init__(self, t, psi, plx_factor, w, sigma, mask):
        m = mask.to(t.dtype)
        self.inv = m / torch.where(mask.bool(), sigma, torch.ones_like(sigma))
        self.t, self.psi = t, psi
        self.sin_psi, self.cos_psi = torch.sin(psi), torch.cos(psi)
        A5 = astrometric_columns(t, psi, plx_factor) * self.inv.unsqueeze(-1)
        self.Q, self.R = torch.linalg.qr(A5)  # (B, N, 5), (B, 5, 5)
        ww = torch.where(mask.bool(), w, torch.zeros_like(w)) * self.inv
        self.qty = (self.Q.transpose(-1, -2) @ ww.unsqueeze(-1)).squeeze(-1)
        self.resid = ww - (self.Q @ self.qty.unsqueeze(-1)).squeeze(-1)
        self.chi2_single = (self.resid**2).sum(-1)
        self.n = m.sum(-1)

    def single_star_solution(self):
        """Best-fit 5 parameters and their formal variances (unit-weight, not rescaled)."""
        beta = torch.linalg.solve_triangular(self.R, self.qty.unsqueeze(-1), upper=True).squeeze(-1)
        eye = torch.eye(5, dtype=self.R.dtype, device=self.R.device).expand_as(self.R)
        Rinv = torch.linalg.solve_triangular(self.R, eye, upper=True)
        return beta, (Rinv * Rinv).sum(-1)

    def project(self, D):
        """Component of whitened columns D (B, ..., N, k) in the single-star span."""
        Q = self.Q.view(self.Q.shape[0], *([1] * (D.dim() - 3)), *self.Q.shape[1:])
        return Q @ (Q.transpose(-1, -2) @ D)

    def dchi2(self, D):
        """chi2 drop from adding whitened columns D (B, ..., N, k)."""
        Dp = D - self.project(D)
        G = Dp.transpose(-1, -2) @ Dp
        r = self.resid.view(self.resid.shape[0], *([1] * (D.dim() - 3)), -1, 1)
        c = Dp.transpose(-1, -2) @ r
        k = G.shape[-1]
        ridge = 1e-6 * G.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
        G = G + ridge[..., None, None] * torch.eye(k, dtype=G.dtype, device=G.device)
        sol = torch.linalg.solve(G, c)
        return (c * sol).sum((-1, -2))

    def circular_columns(self, periods):
        """Whitened circular-orbit columns, (B, K, N, 4)."""
        ph = (2 * math.pi * DAYS_PER_YEAR) * self.t.unsqueeze(1) / periods.view(1, -1, 1)
        c, s = torch.cos(ph), torch.sin(ph)
        sp, cp = self.sin_psi.unsqueeze(1), self.cos_psi.unsqueeze(1)
        D = torch.stack([c * sp, s * sp, c * cp, s * cp], dim=-1)
        return D * self.inv.view(self.inv.shape[0], 1, -1, 1)

    def polynomial_dchi2(self):
        """dchi2 of the 7-par (acceleration) and 9-par (jerk) models vs 5-par."""
        t2 = 0.5 * self.t**2
        t3 = self.t**3 / 6.0
        sp, cp = self.sin_psi, self.cos_psi
        D7 = torch.stack([t2 * sp, t2 * cp], -1) * self.inv.unsqueeze(-1)
        D9 = torch.stack([t2 * sp, t2 * cp, t3 * sp, t3 * cp], -1) * self.inv.unsqueeze(-1)
        return self.dchi2(D7.unsqueeze(1)).squeeze(1), self.dchi2(D9.unsqueeze(1)).squeeze(1)


def circular_periodogram(t, psi, plx_factor, w, sigma, mask, periods, chunk=128, projector=None):
    """dchi2 for each star (rows) and trial period in days (columns)."""
    pj = projector or Projector(t, psi, plx_factor, w, sigma, mask)
    out = []
    for k in range(0, len(periods), chunk):
        out.append(pj.dchi2(pj.circular_columns(periods[k : k + chunk])))
    return torch.cat(out, dim=1)


def search_grid(p_min=1.5, baseline_days=DR4_BASELINE_DAYS, oversample=3.0, n_long=48, long_max_factor=30.0,
                dtype=torch.float64, device="cpu"):
    """Trial periods: uniform in frequency below baseline/2, log-uniform above.

    Peak widths in frequency are ~1/baseline, so a uniform frequency grid with
    `oversample` points per width resolves every peak. Past half the baseline
    the periodogram is smooth and a log grid is enough.
    """
    f_lo = 2.0 / baseline_days
    f_hi = 1.0 / p_min
    df = 1.0 / (oversample * baseline_days)
    freqs = torch.arange(f_lo, f_hi, df, dtype=dtype, device=device)
    short = torch.flip(1.0 / freqs, [0])
    long = torch.logspace(math.log10(baseline_days / 2), math.log10(long_max_factor * baseline_days), n_long,
                          dtype=dtype, device=device)
    return torch.cat([short, long[1:]])


def pooled_features(dchi2, periods, edges):
    """Max-pool a periodogram into log-period bins.

    Returns (B, nbins, 2): log1p of the bin maximum, and where in the bin the
    maximum sits (0..1), so the network keeps sub-bin period information.
    Bins with no trial period get the value of their nearest neighbour.
    """
    logp = torch.log10(periods)
    bins = torch.bucketize(logp, edges) - 1
    nb = len(edges) - 1
    valid = (bins >= 0) & (bins < nb)
    dchi2, logp, bins = dchi2[:, valid], logp[valid], bins[valid]
    B = dchi2.shape[0]
    big = torch.full((B, nb), -1.0, dtype=dchi2.dtype, device=dchi2.device)
    big = big.scatter_reduce(1, bins.expand(B, -1), dchi2, reduce="amax", include_self=True)
    # argmax position: compare against the pooled max
    is_max = dchi2 >= big.gather(1, bins.expand(B, -1))
    width = edges[1:] - edges[:-1]
    rel = ((logp - edges[bins]) / width[bins]).expand(B, -1)
    pos = torch.zeros((B, nb), dtype=dchi2.dtype, device=dchi2.device)
    pos = pos.scatter_reduce(1, bins.expand(B, -1), torch.where(is_max, rel, torch.zeros_like(rel)), reduce="amax",
                             include_self=True)
    filled = torch.zeros(nb, dtype=torch.bool, device=dchi2.device)
    filled[bins.unique()] = True
    if not bool(filled.all()):
        idx = torch.arange(nb, device=dchi2.device)
        have = idx[filled]
        nearest = have[(idx.unsqueeze(1) - have.unsqueeze(0)).abs().argmin(1)]
        big, pos = big[:, nearest], torch.where(filled, pos, torch.full_like(pos, 0.5))
    return torch.stack([torch.log1p(big.clamp_min(0)), pos], dim=-1)
