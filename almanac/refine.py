"""Exact posteriors from network draws: importance sampling against the exact likelihood.

The network's posterior is the proposal; almanac.exact supplies the target
(the posterior over log10 P, e, phi_p under the real prior, all nine linear
terms integrated out). Weighting draws by target / proposal and resampling
gives posterior draws that become exact as the number of draws grows, whatever
the network got wrong, and the effective sample size says how close each star
is. The mean weight is the evidence for a companion, so a Bayes factor against
"no companion" comes with it.

So the network only has to put mass in the right places, not get the shape
right. That is also why it may be trained on an enriched prior
(PriorConfig.enrich_frac): the weights here always use the real one.

What the exact side needs that epochs alone don't give: the parallax (the
single-star fit's) and the host mass (from G and that parallax through the
simulator's main-sequence relation).

Noise: Gaussian on the cleaned points with the cleaned sigma
(features.clean_after_orbit), a plug-in for the noise scale. Exact when the
reported sigma is right, an approximation otherwise.
"""

from __future__ import annotations

import dataclasses
import math

import torch

from . import exact, periodogram, simulate


class NetProposal:
    """One star's network posterior, as a proposal on the exact side's device and dtype."""

    def __init__(self, model, feats, dtype=torch.float64, device="cpu"):
        self.model, self.feats, self.dtype, self.device = model, feats, dtype, device

    def sample(self, n, gen):
        s = self.model.sample(self.feats, n)
        return tuple(s[k][0].to(self.device, self.dtype) for k in ("log10_period", "ecc", "phi_p"))

    def log_prob(self, u, e, phi, chunk=65536):
        dev = self.feats["mask"].device
        out = [self.model.log_prob(self.feats, *(x[None, i : i + chunk].to(dev).float() for x in (u, e, phi)))[0]
               for i in range(0, len(u), chunk)]
        return torch.cat(out).to(self.device, self.dtype)


def host_mass(G, parallax_mas):
    """Main-sequence mass from apparent G and parallax, the simulator's relation run backwards."""
    MG = G - 10.0 + 5.0 * torch.log10(parallax_mas.clamp_min(1e-3))
    return simulate.interp(MG, simulate._MS_MG[::-1], simulate._MS_MASS[::-1])


def top_peaks(d, periods, k=3, window=0.05):
    """Periods of the k best periodogram peaks per star, at least `window` apart. (B, k)"""
    d = d.clone()
    out = []
    for _ in range(k):
        p = periods[d.argmax(-1)]
        out.append(p)
        near = (periods.unsqueeze(0) / p.unsqueeze(1) - 1).abs() < window
        d = torch.where(near, torch.full_like(d, -math.inf), d)
    return torch.stack(out, -1)


def _one(f, j):
    return {k: (v[j : j + 1] if torch.is_tensor(v) else v) for k, v in f.items()}


@torch.no_grad()
def refine(model, feats, data, G=None, prior=None, n_round=4000, rounds=1, k=16, n_out=1000, frac_net=0.75,
           n_peaks=3, ess_min=100.0, gen=None, device="cpu", dtype=torch.float64, mass=None,
           noise_range=(0.7, 2.0), n_noise=13, stop_ess=500.0):
    """Exact-posterior draws for a batch of stars.

    feats: the model's features for `data` = (t, psi, f, w, sigma, mask). Host mass: `mass` if given
    (e.g. a catalog value), else from G (apparent mag per star) and the fitted parallax.
    The fitted-blob round is skipped once the effective sample size reaches stop_ess (most stars),
    and there is one retry with 4x the draws if it ends below ess_min.
    The noise scale is marginalised: noise = cleaned sigma * k, k log-uniform on noise_range, n_noise
    grid points (None for the plug-in cleaned sigma). Under heavy tails this is a Gaussian
    quasi-likelihood with the variance fitted, rather than the median-based scale, which runs small.
    Returns a dict of (B, n_out) draws plus per-star ess, efficiency, log Bayes factor, host mass.
    """
    prior = dataclasses.replace(prior or simulate.PriorConfig(), enrich_frac=0.0)
    t, psi, f, w, sigma, mask = data
    sigma = feats.get("sigma", sigma)
    mask = feats["mask"]
    pj = periodogram.Projector(t, psi, f, w, sigma, mask)
    # shortcut: the orbit-size prior takes the fitted parallax as exact and floors it at 0.1 mas, so a
    # faint star's negative fit doesn't zero out every weight; marginalise the distance if that ever matters
    plx = pj.single_star_solution()[0][:, 4].clamp_min(0.1)
    mass = host_mass(G.to(plx.dtype), plx) if mass is None else torch.as_tensor(mass, dtype=plx.dtype, device=plx.device)
    periods = periodogram.search_grid(oversample=3.0, dtype=t.dtype, device=t.device)
    peaks = top_peaks(periodogram.periodogram(pj, periods).clamp_min(0), periods, n_peaks)
    gen = gen or torch.Generator(device=device).manual_seed(0)
    log_k = None if noise_range is None else torch.linspace(*map(math.log, noise_range), n_noise)

    keys = ("log10_period", "ecc", "phi_p")
    out = {k_: [] for k_ in keys}
    stats = {k_: [] for k_ in ("ess", "eff", "log_bf", "n_draws")}
    for j in range(t.shape[0]):
        star = exact.Star(*(x[j].to(device) for x in (t, psi, f, w, sigma, mask)), mass[j], plx[j], prior, dtype,
                          log_k=log_k)
        first = [(NetProposal(model, _one(feats, j), dtype, device), frac_net),
                 (exact.PriorProposal(star), 0.05)]
        first += [(exact.Blob(star, math.log10(float(p)), [1e-4, 1e-3, 1e-2]), (0.95 - frac_net) / n_peaks)
                  for p in peaks[j]]
        r = exact.importance_sample(star, first, n_round, rounds=rounds, gen=gen, k=k, stop_ess=stop_ess)
        wts = torch.softmax(r["log_w"], 0)
        ess = float(1.0 / (wts * wts).sum())
        if not ess >= ess_min:
            r = exact.importance_sample(star, first, 4 * n_round, rounds=rounds + 1, gen=gen, k=k)
            wts = torch.softmax(r["log_w"], 0)
            ess = float(1.0 / (wts * wts).sum())
        idx = torch.multinomial(wts, n_out, replacement=True, generator=gen)
        for k_, x in zip(keys, (r["u"], r["e"], r["phi"])):
            out[k_].append(x[idx])
        n = len(r["u"])
        log_z = torch.logsumexp(r["log_w"], 0) - math.log(n)
        stats["ess"].append(ess)
        stats["eff"].append(ess / n)
        stats["log_bf"].append(float(log_z) - star.log_evidence_none())
        stats["n_draws"].append(n)
    res = {k_: torch.stack(v) for k_, v in out.items()}
    res.update({k_: torch.tensor(v, dtype=torch.float64) for k_, v in stats.items()})
    res["host_mass"] = mass
    return res
