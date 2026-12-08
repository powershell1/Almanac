"""Turn epoch astrometry into network inputs.

Same function for simulations and real DR4 sources, which is the point: if a
feature can't be computed from a real star's epoch table, it doesn't go in.

Three inputs per star:

tokens   (B, L, 7)  one per transit: time, scan direction, parallax factor,
                    the 5-parameter residual in units of sigma (squashed with
                    asinh, and also rescaled to unit RMS so the shape of the
                    signal is visible whatever its amplitude), relative sigma
globals  (B, 10)    counts, baseline, unit-weight error, acceleration and jerk
                    dchi2, best circular dchi2, sigma level, fitted parallax
                    (+2 with clean: log10 of the robust sigma scale, fraction dropped)
pgram    (B, nbins, 3)  max-pooled circular periodogram: log1p(dchi2), dchi2
                    relative to the star's best peak, position inside the bin

Residuals from the single-star fit are what DR4 publishes, and they make the
inputs blind to position, proper motion and parallax offsets.

With clean=True everything above is computed after clean_inputs: points more
than clip_sigma robust sigma off the single-star fit are dropped and sigma is
rescaled by the robust scale, the same cleaning the localized-class rule
uses. Reported sigmas that are off by a factor, or a few wild transits, then
stop looking like an orbit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import periodogram
from .orbit import DR4_BASELINE_DAYS

N_TOKEN = 7
N_GLOBAL = 10
N_PGRAM_CH = 3


@dataclass
class FeatureConfig:
    n_bins: int = 256
    p_min_days: float = 1.5
    long_max_factor: float = 30.0
    oversample: float = 3.0
    chunk: int = 64
    clean: bool = False
    clip_sigma: float = 5.0
    # take the noise scale from residuals after the best circular orbit, not the single-star fit
    clean_after_orbit: bool = False


def n_global(cfg: FeatureConfig) -> int:
    return N_GLOBAL + (2 if cfg.clean else 0)


def clean_inputs(t, psi, f, w, sigma, mask, clip_sigma=5.0):
    """Drop outliers off the single-star fit and rescale sigma to the scatter that's actually there.

    z = whitened single-star residuals, s = 1.4826 median|z| (a robust sigma
    in units of the reported one). Points with |z| > clip_sigma * s go, and
    sigma becomes sigma * s. Returns (sigma * s, kept mask, s, fraction dropped).
    """
    m = mask.bool()
    z = periodogram.Projector(t, psi, f, w, sigma, mask).resid
    s = 1.4826 * torch.nanmedian(torch.where(m, z.abs(), torch.full_like(z, math.nan)), dim=-1).values
    s = s.clamp_min(1e-3)
    keep = m & (z.abs() <= clip_sigma * s.unsqueeze(-1))
    dropped = 1.0 - keep.sum(-1).to(t.dtype) / m.sum(-1).clamp_min(1).to(t.dtype)
    return sigma * s.unsqueeze(-1), keep, s, dropped


def _orbit_residuals(pj, best_period):
    """Whitened residuals after the single-star fit plus an orbit at one period per star.

    The orbit is the circular one plus its second harmonic, which is the
    first-order eccentric orbit; a strong e ~ 0.5 orbit left half its signal
    in the residuals with the circular term alone.
    """
    from .orbit import DAYS_PER_YEAR

    ph = (2 * math.pi * DAYS_PER_YEAR) * pj.t / best_period.unsqueeze(-1)
    cols = []
    for k in (1, 2):
        c, s = torch.cos(k * ph), torch.sin(k * ph)
        cols += [c * pj.sin_psi, s * pj.sin_psi, c * pj.cos_psi, s * pj.cos_psi]
    D = torch.stack(cols, -1) * pj.inv.unsqueeze(-1)
    D = D - pj.Q @ (pj.Q.transpose(-1, -2) @ D)
    G = D.transpose(-1, -2) @ D
    G = G + 1e-9 * G.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30)[:, None, None] * torch.eye(
        G.shape[-1], dtype=G.dtype, device=G.device)
    coef = torch.linalg.solve(G, (D.transpose(-1, -2) @ pj.resid.unsqueeze(-1)))
    return pj.resid - (D @ coef).squeeze(-1)


def _peak_period(d, periods):
    """Best period per star, refined by a parabola through the top grid point and its neighbours in frequency."""
    i = d.argmax(-1).clamp(1, len(periods) - 2)
    f = 1.0 / periods
    y0, y1, y2 = (d.gather(-1, (i + k).unsqueeze(-1)).squeeze(-1) for k in (-1, 0, 1))
    den = y0 - 2 * y1 + y2
    off = torch.where(den < 0, 0.5 * (y0 - y2) / den.clamp(max=-1e-12), torch.zeros_like(den)).clamp(-1, 1)
    df = torch.where(off > 0, f[i + 1] - f[i], f[i] - f[i - 1])
    return 1.0 / (f[i] + off * df)


def clean_after_orbit(t, psi, f, w, sigma, mask, periods, clip_sigma=5.0, f_min=8.0):
    """clean_inputs, with the noise scale measured after taking the best orbit out.

    The single-star residuals still hold the orbit, so their robust scale
    counts a strong orbit as noise: on exactly-Gaussian sims s came out ~1.5 at
    dchi2 ~80 and ~5.5 at dchi2 ~1900, and every strong orbit then looked
    marginal. Here a first clean_inputs pass drops wild points and the
    periodogram of what is left picks a period. If its peak is real (robust F
    >= f_min), an orbit (circular plus second harmonic) is fitted there and s
    and the clip come from that fit's residuals over all the original points,
    scaled up for the 13 fitted terms. Otherwise it's plain clean_inputs: on
    pure noise the best of thousands of trial orbits soaks up enough scatter
    to pull s down to ~0.8.
    Returns (sigma * s, kept mask, s, fraction dropped, periodogram of the
    returned data on `periods`).
    """
    m = mask.bool()
    sig0, keep0, s0, _ = clean_inputs(t, psi, f, w, sigma, mask, clip_sigma)
    pj0 = periodogram.Projector(t, psi, f, w, sig0, keep0)
    d0 = periodogram.periodogram(pj0, periods).clamp_min(0)
    best0 = d0.max(-1).values
    n0 = keep0.sum(-1).to(t.dtype)
    F0 = (best0 / 4) / ((pj0.chi2_single - best0).clamp_min(1e-9) / (n0 - 9).clamp_min(1))
    use = F0 >= f_min

    z = _orbit_residuals(periodogram.Projector(t, psi, f, w, sigma, mask), _peak_period(d0, periods))
    n = m.sum(-1).to(t.dtype)
    s1 = 1.4826 * torch.nanmedian(torch.where(m, z.abs(), torch.full_like(z, math.nan)), dim=-1).values
    s1 = (s1 * torch.sqrt(n / (n - 13).clamp_min(1))).clamp_min(1e-3)
    s = torch.where(use, s1, s0)
    keep = torch.where(use.unsqueeze(-1), m & (z.abs() <= clip_sigma * s1.unsqueeze(-1)), keep0)
    dropped = 1.0 - keep.sum(-1).to(t.dtype) / m.sum(-1).clamp_min(1).to(t.dtype)
    # same points as the first pass: the periodogram only rescales; otherwise rerun it for those stars
    d = d0 * (s0 / s).unsqueeze(-1) ** 2
    redo = torch.nonzero((keep != keep0).any(-1)).squeeze(1)
    if redo.numel():
        sub = [x[redo] for x in (t, psi, f, w)]
        d[redo] = periodogram.periodogram(
            periodogram.Projector(*sub, sigma[redo] * s[redo].unsqueeze(-1), keep[redo]), periods).clamp_min(0)
    return sigma * s.unsqueeze(-1), keep, s, dropped, d


class Featurizer:
    def __init__(self, cfg: FeatureConfig | None = None, device="cpu", dtype=torch.float32):
        self.cfg = cfg or FeatureConfig()
        c = self.cfg
        self.periods = periodogram.search_grid(
            p_min=c.p_min_days, oversample=c.oversample, long_max_factor=c.long_max_factor, dtype=dtype, device=device
        )
        lo = math.log10(c.p_min_days)
        hi = math.log10(c.long_max_factor * DR4_BASELINE_DAYS) + 1e-6
        self.edges = torch.linspace(lo, hi, c.n_bins + 1, dtype=dtype, device=device)

    @torch.no_grad()
    def __call__(self, t, psi, f, w, sigma, mask, max_batch=1024):
        if t.shape[0] > max_batch:
            # the periodogram temporaries scale like B x periods x epochs; keep them bounded
            parts = [self(*(x[i : i + max_batch] for x in (t, psi, f, w, sigma, mask)))
                     for i in range(0, t.shape[0], max_batch)]
            return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        mask = mask.bool()
        extra = d = None
        if self.cfg.clean and self.cfg.clean_after_orbit:
            sigma, mask, s, dropped, d = clean_after_orbit(t, psi, f, w, sigma, mask, self.periods,
                                                           self.cfg.clip_sigma)
            extra = torch.stack([torch.log10(s), 10.0 * dropped], -1)
        elif self.cfg.clean:
            sigma, mask, s, dropped = clean_inputs(t, psi, f, w, sigma, mask, self.cfg.clip_sigma)
            extra = torch.stack([torch.log10(s), 10.0 * dropped], -1)
        pj = periodogram.Projector(t, psi, f, w, sigma, mask)
        m = mask.to(t.dtype)
        n = m.sum(-1).clamp_min(1.0)

        r = pj.resid  # already divided by sigma, zero on padding
        rms = torch.sqrt((r * r).sum(-1) / n).clamp_min(1e-6)
        log_sig = torch.log(torch.where(mask, sigma, torch.ones_like(sigma)))
        log_sig_med = (log_sig * m).sum(-1) / n
        tokens = torch.stack(
            [
                t / 3.0,
                torch.sin(psi),
                torch.cos(psi),
                f / 0.7,
                torch.asinh(r),
                r / rms.unsqueeze(-1),
                (log_sig - log_sig_med.unsqueeze(-1)),
            ],
            dim=-1,
        ) * m.unsqueeze(-1)

        if d is None:
            d = periodogram.periodogram(pj, self.periods, chunk=self.cfg.chunk).clamp_min(0)
        pooled = periodogram.pooled_features(d, self.periods, self.edges)
        best = d.max(-1).values
        rel = torch.expm1(pooled[..., 0]) / best.clamp_min(1e-6).unsqueeze(-1)
        pgram = torch.stack([pooled[..., 0] / 5.0, rel, pooled[..., 1]], dim=-1)

        d7, d9 = pj.polynomial_dchi2()
        beta5, var5 = pj.single_star_solution()
        plx, plx_err = beta5[:, 4], var5[:, 4].clamp_min(1e-12).sqrt()
        tmin = torch.where(mask, t, torch.full_like(t, 1e9)).min(-1).values
        tmax = torch.where(mask, t, torch.full_like(t, -1e9)).max(-1).values
        uwe2 = pj.chi2_single / (n - 5).clamp_min(1.0)
        globals_ = torch.stack(
            [
                torch.log10(n) / 2.0,
                (tmax - tmin) / 5.4,
                torch.log10(uwe2.clamp_min(1e-3)),
                torch.log1p(d7.clamp_min(0)) / 5.0,
                torch.log1p(d9.clamp_min(0)) / 5.0,
                torch.log1p(best) / 5.0,
                log_sig_med / math.log(10.0),
                torch.asinh(plx / 10.0),
                torch.asinh(plx / plx_err / 10.0),
                torch.log10(plx_err),
            ],
            dim=-1,
        )
        out = dict(tokens=tokens, globals=globals_, pgram=pgram, mask=mask)
        if extra is not None:
            # the posterior's exact linear step should see the same cleaned points and sigmas
            out.update(globals=torch.cat([globals_, extra], -1), sigma=sigma)
        return out
