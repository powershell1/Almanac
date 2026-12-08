import math

import pytest
import torch

from almanac import exact, simulate
from almanac.scanlaw import ScanBank
from almanac.orbit import DR4_BASELINE_DAYS


@pytest.fixture(scope="module")
def strong():
    """The strongest short-period nominal-noise system in a small batch."""
    bank = ScanBank.from_nsl(nside=2, seed=0).to_torch()
    g = torch.Generator().manual_seed(3)
    b = simulate.simulate(3000, bank, noise=simulate.NoiseConfig(weights=(1.0, 0, 0, 0)), generator=g,
                          dtype=torch.float64)
    ok = b.has_companion & (b.log10_period < math.log10(300.0)) & (b.ecc < 0.6)
    i = int(torch.argmax(torch.where(ok, b.meta["a0_mas"] / b.sigma[:, 0], torch.zeros_like(b.ecc))))
    star = exact.Star(b.t[i], b.psi[i], b.f[i], b.w[i], b.sigma[i], b.mask[i], b.meta["host_mass"][i],
                      b.meta["parallax"][i])
    return star, float(b.log10_period[i]), float(b.ecc[i]), float(b.phi_p[i])


def test_period_prior_matches_its_sampler(strong):
    star = strong[0]
    g = torch.Generator().manual_seed(0)
    u, e, phi = star.sample_prior(400_000, g)
    edges = torch.linspace(float(u.min()), float(u.max()), 31, dtype=torch.float64)
    counts = torch.histogram(u, edges).hist
    fine = torch.linspace(float(edges[0]), float(edges[-1]), 30_001, dtype=torch.float64)
    lo, hi = star.ln_m_bounds(fine)
    dens = torch.exp(star.log_norm_u + torch.log((hi - lo).clamp_min(1e-300)))
    cdf = torch.cat([torch.zeros(1, dtype=torch.float64),
                     torch.cumsum(0.5 * (dens[1:] + dens[:-1]) * (fine[1:] - fine[:-1]), 0)])
    expect = torch.diff(torch.stack([cdf[torch.searchsorted(fine, x).clamp(max=len(fine) - 1)] for x in edges]))
    assert abs(float(cdf[-1]) - 1) < 1e-3
    big = counts > 2000
    assert (counts[big] / (400_000 * expect[big]) - 1).abs().max() < 0.05


def test_thiele_innes_prior_density_matches_its_sampler(strong):
    """Integral of a broad Gaussian against the TI prior, once with the density and once without it."""
    star = strong[0]
    g = torch.Generator().manual_seed(1)
    u = torch.tensor([2.3], dtype=torch.float64)
    n = 200_000
    m = star.ti_sample_prior(u, 1, g)[0, 0] * 1.3
    s = float(m.norm())
    prior = star.ti_sample_prior(u, n, g)[0]
    lN = lambda x: -0.5 * (((x - m) / s) ** 2).sum(-1) - 4 * math.log(s) - LOG_4PI2_HALF
    plain = torch.exp(lN(prior))
    gauss = m + s * torch.randn(n, 4, generator=g, dtype=torch.float64)
    x = torch.cat([gauss, prior])
    lr = star.ti_log_prior(u.expand(2 * n), x)
    mixed = torch.exp(lN(x) + lr - (math.log(0.5) + torch.logaddexp(lN(x), lr)))
    a, b = plain.mean(), mixed.mean()
    se = math.hypot(float(plain.std()) / math.sqrt(n), float(mixed.std()) / math.sqrt(2 * n))
    assert abs(float(a - b)) < 4 * se
    assert se < 0.05 * float(a)


LOG_4PI2_HALF = 2 * math.log(2 * math.pi)


def test_likelihood_is_finite_far_past_the_baseline(strong):
    star = strong[0]
    g = torch.Generator().manual_seed(2)
    u = torch.tensor([4.0, 5.0, 5.4], dtype=torch.float64)
    e, phi = torch.full_like(u, 0.3), torch.full_like(u, 1.0)
    assert torch.isfinite(star.log_prior(u, e, phi)).all()
    assert torch.isfinite(star.log_likelihood(u, e, phi, g)).all()
    # past the longest period the prior allows (a = 100 au), there's nothing to integrate
    assert star.log_target(torch.tensor([6.5], dtype=torch.float64), e[:1], phi[:1], g) == -math.inf


def test_exact_posterior_finds_an_obvious_orbit(strong):
    star, lp, e0, phi0 = strong
    g = torch.Generator().manual_seed(4)
    first = [(exact.PriorProposal(star), 0.4),
             (exact.Blob(star, lp, [1e-4, 1e-3, 1e-2], e0, [0.01, 0.05], phi0, [0.03, 0.3]), 0.6)]
    r = exact.importance_sample(star, first, 3000, rounds=1, gen=g)
    s = exact.summarize(r["u"], r["log_w"], lp)
    assert s["m_true"] > 0.95
    assert abs(10 ** (s["med"] - lp) - 1) < 0.02
    assert s["m_beyond"] < 0.01 and 10**lp < DR4_BASELINE_DAYS
    assert s["ess"] > 50


def test_noise_scale_marginal(strong):
    """With sigma reported at half its true value, the noise-scale grid finds k ~ 2 and the orbit survives."""
    star, lp, e0, phi0 = strong
    s1 = exact.Star(star.t, star.psi, star.f, star.r * 0 + 1, 1.0 / star.inv, torch.ones_like(star.t, dtype=torch.bool),
                    star.M, star.plx)
    assert abs(s1.log_evidence_none() + 0.5 * s1.chi2_0) < 1e-9  # no grid: sigma taken as exact
    g = torch.Generator().manual_seed(6)
    noise = torch.randn(star.t.shape, generator=g, dtype=torch.float64) / star.inv
    w = noise * 2.0  # true noise twice the reported sigma
    grid = torch.linspace(math.log(0.5), math.log(4.0), 25)
    s2 = exact.Star(star.t, star.psi, star.f, w, 1.0 / star.inv, torch.ones_like(star.t, dtype=torch.bool),
                    star.M, star.plx, log_k=grid)
    per_k = (5 - s2.n) * grid - 0.5 * s2.chi2_0 / torch.exp(2 * grid)
    assert abs(math.exp(float(grid[per_k.argmax()])) - 2.0) < 0.35
    # and a likelihood with the grid stays finite where the plain one is
    u = torch.tensor([lp], dtype=torch.float64)
    assert torch.isfinite(s2.log_likelihood(u, torch.tensor([e0], dtype=torch.float64),
                                            torch.tensor([phi0], dtype=torch.float64), g)).all()
