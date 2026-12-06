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
        extra = None
        if self.cfg.clean:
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
