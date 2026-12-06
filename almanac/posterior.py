"""From network draws to full 12-parameter posterior samples.

The flow gives (log10 P, e, phi_p). For each of those draws the 9 linear
parameters have an exact Gaussian conditional, so we solve and sample it. The
result is approximate in 3 dimensions and exact in the other 9 (given the
Gaussian/flat prior used for beta, see linear.py).
"""

from __future__ import annotations

import math

import torch

from . import linear, orbit

N_FLAT = orbit.N_ASTROMETRIC


def linear_prior_var(ti_sd_mas=None, dtype=torch.float64, device="cpu"):
    v = torch.full((orbit.N_LINEAR,), math.inf, dtype=dtype, device=device)
    if ti_sd_mas is not None:
        v[N_FLAT:] = ti_sd_mas**2
    return v


@torch.no_grad()
def linear_draws(t, psi, f, w, sigma, mask, log10_period, ecc, phi_p, ti_sd_mas=None, inflate=True,
                 chunk=8, generator=None, dtype=torch.float64):
    """beta ~ p(beta | P, e, phi_p, data) for every star (B) and orbit draw (S).

    With inflate=True the conditional covariance is scaled up by the reduced
    chi^2 of the best draw when that exceeds 1, the same error-inflation idea
    Gaia applies to its own solutions. Returns beta (B, S, 9), chi2 (B, S),
    log_evidence (B, S).
    """
    B, S = log10_period.shape
    out_beta, out_chi2, out_ev = [], [], []
    pv = linear_prior_var(ti_sd_mas, dtype, t.device)
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        tt, pp, ff = (x[sl].to(dtype).unsqueeze(1) for x in (t, psi, f))
        P = (10.0 ** log10_period[sl].to(dtype)).unsqueeze(-1)
        A = orbit.design_matrix(tt, pp, ff, P, ecc[sl].to(dtype).unsqueeze(-1), phi_p[sl].to(dtype).unsqueeze(-1))
        res = linear.fit(A, w[sl].to(dtype).unsqueeze(1), sigma[sl].to(dtype).unsqueeze(1),
                         mask[sl].unsqueeze(1), prior_var=pv)
        z = torch.randn(res.mean.shape, dtype=dtype, device=t.device, generator=generator)
        L = res.chol
        x = torch.linalg.solve_triangular(L.transpose(-1, -2), z.unsqueeze(-1), upper=True).squeeze(-1)
        if inflate:
            n = mask[sl].sum(-1).to(dtype)
            red = res.chi2.min(-1).values / (n - 12).clamp_min(1.0)
            x = x * red.clamp_min(1.0).sqrt().view(-1, 1, 1)
        out_beta.append(res.mean + x)
        out_chi2.append(res.chi2)
        out_ev.append(res.log_evidence)
    return torch.cat(out_beta), torch.cat(out_chi2), torch.cat(out_ev)


def derived(log10_period, ecc, phi_p, beta):
    """Campbell elements and friends from full posterior draws."""
    P = 10.0**log10_period
    B_, G_, A_, F_ = beta[..., 5], beta[..., 6], beta[..., 7], beta[..., 8]
    a0, omega, Omega, inc = orbit.campbell(A_, B_, F_, G_)
    return dict(period_days=P, Tp_days=phi_p * P / (2 * math.pi), a0_mas=a0, omega=omega, Omega=Omega, inc=inc,
                parallax=beta[..., 4])


@torch.no_grad()
def posterior(model, feats, data, n_samples=1000, ti_sd_mas=None, generator=None, linear_chunk=8):
    """Everything for a batch of stars. `data` is (t, psi, f, w, sigma, mask)."""
    if "sigma" in feats:  # cleaned features: solve on the same kept points and rescaled sigmas
        data = (*data[:4], feats["sigma"], feats["mask"])
    s = model.sample(feats, n_samples)
    beta, chi2, log_ev = linear_draws(*data, s["log10_period"], s["ecc"], s["phi_p"], ti_sd_mas=ti_sd_mas,
                                      generator=generator, chunk=linear_chunk)
    out = dict(s)
    out.update(beta=beta, chi2=chi2, log_evidence=log_ev)
    out.update(derived(s["log10_period"].to(beta.dtype), s["ecc"].to(beta.dtype), s["phi_p"].to(beta.dtype), beta))
    baseline = orbit.DR4_BASELINE_DAYS
    out["p_beyond_baseline"] = (out["period_days"] > baseline).to(beta.dtype).mean(-1)
    return out
