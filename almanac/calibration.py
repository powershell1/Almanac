"""Is the posterior honest? Coverage, SBC ranks, TARP, and the kill-test metrics.

All functions take posterior draws shaped (B, S) or (B, S, D) and the true
values shaped (B,) or (B, D).
"""

from __future__ import annotations

import math

import torch

from .orbit import DR4_BASELINE_DAYS

LEVELS = (0.5, 0.68, 0.95)


def central_coverage(samples, truth, levels=LEVELS):
    """Fraction of truths inside the central credible interval at each level."""
    out = {}
    for lv in levels:
        q = torch.tensor([(1 - lv) / 2, (1 + lv) / 2], dtype=samples.dtype, device=samples.device)
        lo, hi = torch.quantile(samples, q, dim=-1)
        out[lv] = ((truth >= lo) & (truth <= hi)).float().mean().item()
    return out


def recentre_angles(samples, truth):
    """Unwrap angles around each star's circular mean so central intervals make sense."""
    mean = torch.atan2(torch.sin(samples).mean(-1), torch.cos(samples).mean(-1)).unsqueeze(-1)
    wrap = lambda x: torch.remainder(x - mean + math.pi, 2 * math.pi) - math.pi
    return wrap(samples), wrap(truth.unsqueeze(-1)).squeeze(-1)


def sbc_ranks(samples, truth):
    """Rank of the truth among the draws (0..S). Uniform if calibrated."""
    return (samples < truth.unsqueeze(-1)).sum(-1)


def rank_histogram_chi2(ranks, n_samples, n_bins=20):
    """Pearson chi^2 of the rank histogram against uniform, and its dof."""
    counts = torch.histc(ranks.float(), bins=n_bins, min=0, max=n_samples + 1)
    expect = ranks.numel() / n_bins
    return float(((counts - expect) ** 2 / expect).sum()), n_bins - 1


def tarp(samples, truth, n_alpha=51, generator=None):
    """TARP expected coverage (Lemos et al. 2023).

    samples (B, S, D), truth (B, D). Each star gets a random reference point;
    f_i is the fraction of draws closer to it than the truth. A calibrated
    posterior has ECP(alpha) = mean(f < alpha) = alpha.
    """
    lo = torch.minimum(samples.amin((0, 1)), truth.amin(0))
    hi = torch.maximum(samples.amax((0, 1)), truth.amax(0))
    scale = (hi - lo).clamp_min(1e-12)
    s = (samples - lo) / scale
    x = (truth - lo) / scale
    ref = torch.rand(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    d_s = ((s - ref.unsqueeze(1)) ** 2).sum(-1)
    d_x = ((x - ref) ** 2).sum(-1)
    f = (d_s < d_x.unsqueeze(-1)).float().mean(-1)
    alphas = torch.linspace(0, 1, n_alpha, device=x.device)
    ecp = (f.unsqueeze(0) < alphas.unsqueeze(1)).float().mean(-1)
    return alphas, ecp


def orbit_summary(samples_logp, samples_e, samples_phi, true_logp, true_e, true_phi, levels=LEVELS):
    phi_s, phi_t = recentre_angles(samples_phi, true_phi)
    return dict(
        log10_period=central_coverage(samples_logp, true_logp, levels),
        ecc=central_coverage(samples_e, true_e, levels),
        phi_p=central_coverage(phi_s, phi_t, levels),
    )


def killtest_metrics(samples_logp, true_logp, localized, levels=LEVELS):
    """The numbers the pre-registered thresholds are written against.

    localized: (B,) bool, which systems count as the "localized class"
    (Epochalypse's flag on their data, our own periodogram rule on ours).
    """
    med = samples_logp.median(-1).values
    within20 = ((10 ** (med - true_logp) - 1).abs() < 0.2)
    beyond = true_logp > math.log10(DR4_BASELINE_DAYS)
    cov = central_coverage(samples_logp, true_logp, levels)
    out = dict(
        n=int(true_logp.numel()),
        coverage=cov,
        n_localized=int(localized.sum()),
        period_within_20pct_localized=within20[localized].float().mean().item() if localized.any() else float("nan"),
        n_beyond_baseline=int(beyond.sum()),
    )
    if beyond.any():
        out["beyond_baseline_coverage_95"] = central_coverage(samples_logp[beyond], true_logp[beyond], (0.95,))[0.95]
    return out
