"""Draw stars, companions and noisy epoch astrometry, all on one device.

The default prior copies the Epochalypse generator (Yahalomi et al. 2026,
src/epochalypse/planets.py): companion mass log-uniform from one Mars mass to
80 Jupiter masses, separation log-uniform from 0.03 to 100 au, eccentricity
uniform on [0, 0.99), isotropic orientation, uniform mean anomaly. Matching it
matters: coverage measured on Epochalypse only means something if the network
was trained under the same prior. Host stars here are synthetic (an
IMF-weighted mass, a volume-uniform distance out to 500 pc, an approximate
main-sequence M_G); Epochalypse uses real main-sequence stars within 500 pc.

Noise comes from a mixture on purpose. The reported sigma is always the
nominal one, while the noise actually added is sometimes inflated, jittered,
heavy-tailed or contaminated with outliers. A model that only ever saw
"sigma is exactly right" learns to trust sigma, and that trust is what broke
the closest prior work when the noise model changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from . import orbit
from .scanlaw import TorchScanBank

MARS_MASS_MSUN = 3.2271e-7
JUPITER_MASS_MSUN = 9.5458e-4

# per-CCD AL uncertainty (mas) vs G, the "EDR3 adjusted" curve in Fig. 3 of
# Holl et al. 2023 (arXiv:2206.05439); one FOV transit averages ~8 CCDs
_G_GRID = [4, 5, 6, 7, 8.2, 8.4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
_SIGMA_CCD = [0.4, 0.35, 0.15, 0.17, 0.23, 0.13, 0.13, 0.135, 0.125, 0.13, 0.15, 0.23, 0.36, 0.63, 1.05, 2.05, 4.1]
CCDS_PER_TRANSIT = 8

# rough main sequence: mass (Msun) -> absolute G (mag)
_MS_MASS = [0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4]
_MS_MG = [15.5, 14.3, 12.8, 11.9, 10.6, 9.6, 8.7, 7.6, 6.8, 6.0, 5.4, 4.7, 3.8, 2.9]


def interp(x, xp, fp):
    xp = torch.as_tensor(xp, dtype=x.dtype, device=x.device)
    fp = torch.as_tensor(fp, dtype=x.dtype, device=x.device)
    x = x.clamp(xp[0], xp[-1])
    i = torch.searchsorted(xp, x.contiguous()).clamp(1, len(xp) - 1)
    x0, x1, y0, y1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def sigma_per_transit(G):
    return interp(G, _G_GRID, _SIGMA_CCD) / math.sqrt(CCDS_PER_TRANSIT)


@dataclass
class PriorConfig:
    p_companion: float = 0.75
    m_comp_range: tuple = (MARS_MASS_MSUN, 80 * JUPITER_MASS_MSUN)
    a_range_au: tuple = (0.03, 100.0)
    host_mass_range: tuple = (0.1, 1.4)
    imf_slopes: tuple = (0.3, 1.3)  # dN/dM ~ M^-alpha below / above 0.5 Msun
    dist_range_pc: tuple = (5.0, 500.0)
    g_max: float = 20.0
    ecc_law: str = "uniform"  # or "kipping": Beta(0.867, 3.03), Kipping 2013
    ecc_range: tuple = (0.0, 0.99)
    ecc_beta: tuple = (0.867, 3.03)
    # Training-only option: this fraction of companions comes from a heavier, closer
    # range instead, so a network trained as an importance-sampling proposal sees far
    # more orbits it can actually measure. Posteriors from such a network must be
    # reweighted to the real prior (almanac.exact / almanac.refine do that).
    enrich_frac: float = 0.0
    enrich_m_range: tuple = (JUPITER_MASS_MSUN, 80 * JUPITER_MASS_MSUN)
    enrich_a_range_au: tuple = (0.3, 30.0)


@dataclass
class NoiseConfig:
    # mixture weights: nominal, inflated + jitter, student-t, outliers
    weights: tuple = (0.4, 0.3, 0.2, 0.1)
    inflate_range: tuple = (0.8, 1.5)
    jitter_max_mas: float = 0.05
    student_nu_range: tuple = (3.0, 20.0)
    outlier_frac_range: tuple = (0.01, 0.05)
    outlier_scale_range: tuple = (5.0, 20.0)


@dataclass
class Batch:
    t: torch.Tensor  # (B, L) years
    psi: torch.Tensor
    f: torch.Tensor
    mask: torch.Tensor  # (B, L) bool
    w: torch.Tensor  # along-scan positions, mas
    sigma: torch.Tensor  # reported per-transit sigma, mas
    has_companion: torch.Tensor  # (B,) bool
    log10_period: torch.Tensor  # (B,) days; meaningless where has_companion is False
    ecc: torch.Tensor
    phi_p: torch.Tensor
    beta: torch.Tensor  # (B, 9)
    meta: dict = field(default_factory=dict)

    def to(self, device):
        moved = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.__dict__.items() if k != "meta"}
        meta = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.meta.items()}
        return Batch(**moved, meta=meta)


def _log_uniform(n, lo, hi, g, device, dtype):
    u = torch.rand(n, generator=g, device=device, dtype=dtype)
    return torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))


def _broken_power_law(n, lo, hi, a1, a2, brk, g, device, dtype):
    """Inverse-CDF draw from dN/dM ~ M^-a1 (M < brk) and M^-a2 (M > brk), continuous at brk."""
    grid = torch.logspace(math.log10(lo), math.log10(hi), 2049, device=device, dtype=dtype)
    dens = torch.where(grid < brk, (grid / brk) ** (-a1), (grid / brk) ** (-a2))
    cdf = torch.cumsum(0.5 * (dens[1:] + dens[:-1]) * (grid[1:] - grid[:-1]), 0)
    cdf = torch.cat([torch.zeros(1, device=device, dtype=dtype), cdf / cdf[-1]])
    u = torch.rand(n, generator=g, device=device, dtype=dtype)
    return interp(u, cdf, grid)


def _beta(n, a, b, g, device, dtype):
    # torch.distributions can't take a generator, so go through two gammas by hand
    x = _gamma(n, a, g, device, dtype)
    y = _gamma(n, b, g, device, dtype)
    return x / (x + y)


def _gamma(n, k, g, device, dtype):
    """Marsaglia-Tsang, with the k < 1 boost. Loops only until every draw is accepted."""
    boost = k < 1
    kk = k + 1 if boost else k
    d = kk - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    out = torch.empty(n, device=device, dtype=dtype)
    todo = torch.ones(n, dtype=torch.bool, device=device)
    while bool(todo.any()):
        m = int(todo.sum())
        x = torch.randn(m, generator=g, device=device, dtype=dtype)
        v = (1 + c * x) ** 3
        u = torch.rand(m, generator=g, device=device, dtype=dtype)
        ok = (v > 0) & (torch.log(u.clamp_min(1e-300)) < 0.5 * x * x + d - d * v + d * torch.log(v.clamp_min(1e-300)))
        idx = torch.nonzero(todo).squeeze(1)
        out[idx[ok]] = (d * v)[ok]
        todo[idx[ok]] = False
    if boost:
        u = torch.rand(n, generator=g, device=device, dtype=dtype)
        out = out * u ** (1.0 / k)
    return out


def draw_hosts(n, prior: PriorConfig, g, device, dtype):
    """Host mass, distance and G, redrawing anything fainter than g_max."""
    mass = torch.empty(n, device=device, dtype=dtype)
    dist = torch.empty(n, device=device, dtype=dtype)
    G = torch.empty(n, device=device, dtype=dtype)
    todo = torch.ones(n, dtype=torch.bool, device=device)
    d0, d1 = prior.dist_range_pc
    while bool(todo.any()):
        m = int(todo.sum())
        mm = _broken_power_law(m, *prior.host_mass_range, *prior.imf_slopes, 0.5, g, device, dtype)
        u = torch.rand(m, generator=g, device=device, dtype=dtype)
        dd = (d0**3 + u * (d1**3 - d0**3)) ** (1.0 / 3.0)
        gg = interp(mm, _MS_MASS, _MS_MG) + 5 * torch.log10(dd / 10.0)
        ok = gg < prior.g_max
        idx = torch.nonzero(todo).squeeze(1)[ok]
        mass[idx], dist[idx], G[idx] = mm[ok], dd[ok], gg[ok]
        todo[idx] = False
    return mass, dist, G


def add_noise(clean, sigma, mask, noise: NoiseConfig, g):
    """Draw noise from the mixture. Returns noisy values and the component used per star."""
    B, L = clean.shape
    dev, dt = clean.device, clean.dtype
    probs = torch.tensor(noise.weights, device=dev, dtype=dt)
    comp = torch.multinomial(probs / probs.sum(), B, replacement=True, generator=g)
    z = torch.randn(B, L, generator=g, device=dev, dtype=dt)

    k = torch.exp(torch.empty(B, device=dev, dtype=dt).uniform_(*map(math.log, noise.inflate_range), generator=g))
    jit = noise.jitter_max_mas * torch.rand(B, generator=g, device=dev, dtype=dt)
    inflated = z * torch.sqrt((k[:, None] * sigma) ** 2 + jit[:, None] ** 2)

    # Student-t as z / sqrt(chi2_nu / nu). nu takes one of 8 levels so the gamma
    # draws stay vectorised; scaled so the variance is still sigma^2.
    levels = torch.linspace(*noise.student_nu_range, 8, device=dev, dtype=dt)
    nu = levels[torch.randint(8, (B,), generator=g, device=dev)]
    gam = torch.empty(B, L, device=dev, dtype=dt)
    for lv in levels:
        rows = nu == lv
        if bool(rows.any()):
            gam[rows] = _gamma(int(rows.sum()) * L, float(lv) / 2.0, g, dev, dt).view(-1, L)
    t_draw = z / torch.sqrt(2.0 * gam / nu[:, None])
    student = t_draw * sigma * torch.sqrt((nu[:, None] - 2.0) / nu[:, None])

    frac = torch.empty(B, 1, device=dev, dtype=dt).uniform_(*noise.outlier_frac_range, generator=g)
    scale = torch.empty(B, 1, device=dev, dtype=dt).uniform_(*noise.outlier_scale_range, generator=g)
    hit = torch.rand(B, L, generator=g, device=dev, dtype=dt) < frac
    outl = z * sigma * torch.where(hit, scale, torch.ones_like(scale))

    nominal = z * sigma
    eps = torch.stack([nominal, inflated, student, outl], 0)
    eps = eps.gather(0, comp.view(1, B, 1).expand(1, B, L)).squeeze(0)
    return torch.where(mask, clean + eps, torch.zeros_like(clean)), comp


def simulate(n, bank: TorchScanBank, prior: PriorConfig | None = None, noise: NoiseConfig | None = None,
             generator=None, dtype=torch.float32) -> Batch:
    prior = prior or PriorConfig()
    noise = noise or NoiseConfig()
    g = generator
    dev = bank.device

    t, psi, f, mask, rows = bank.draw(n, generator=g)
    t, psi, f = t.to(dtype), psi.to(dtype), f.to(dtype)

    m_host, dist, G = draw_hosts(n, prior, g, dev, dtype)
    plx = 1000.0 / dist

    has = torch.rand(n, generator=g, device=dev, dtype=dtype) < prior.p_companion
    m_c = _log_uniform(n, *prior.m_comp_range, g, dev, dtype)
    a_au = _log_uniform(n, *prior.a_range_au, g, dev, dtype)
    if prior.enrich_frac > 0:
        pick = torch.rand(n, generator=g, device=dev, dtype=dtype) < prior.enrich_frac
        m_c = torch.where(pick, _log_uniform(n, *prior.enrich_m_range, g, dev, dtype), m_c)
        a_au = torch.where(pick, _log_uniform(n, *prior.enrich_a_range_au, g, dev, dtype), a_au)
    # Kepler's law in float64: periods span six decades
    P = orbit.period_from_sma(a_au.double(), (m_host + m_c).double()).to(dtype)
    if prior.ecc_law == "uniform":
        e0, e1 = prior.ecc_range
        ecc = e0 + (e1 - e0) * torch.rand(n, generator=g, device=dev, dtype=dtype)
    elif prior.ecc_law == "kipping":
        ecc = _beta(n, *prior.ecc_beta, g, dev, dtype).clamp(max=prior.ecc_range[1])
    else:
        raise ValueError(prior.ecc_law)
    ecc = ecc.clamp(1e-4, 0.99)
    phi_p = 2 * math.pi * torch.rand(n, generator=g, device=dev, dtype=dtype)
    a0 = a_au * m_c / (m_host + m_c) * plx
    omega = 2 * math.pi * torch.rand(n, generator=g, device=dev, dtype=dtype)
    Omega = math.pi * torch.rand(n, generator=g, device=dev, dtype=dtype)
    inc = torch.arccos(2 * torch.rand(n, generator=g, device=dev, dtype=dtype) - 1)
    A, B_, F, G_ = orbit.thiele_innes(a0, omega, Omega, inc)
    ti = torch.stack([B_, G_, A, F], -1) * has.unsqueeze(-1).to(dtype)

    ra_off = torch.randn(n, generator=g, device=dev, dtype=dtype)
    dec_off = torch.randn(n, generator=g, device=dev, dtype=dtype)
    pmra = 50 * torch.randn(n, generator=g, device=dev, dtype=dtype)
    pmdec = 50 * torch.randn(n, generator=g, device=dev, dtype=dtype)
    beta = torch.cat([torch.stack([ra_off, pmra, dec_off, pmdec, plx], -1), ti], -1)

    clean = orbit.predict(t, psi, f, beta, P.unsqueeze(-1), ecc.unsqueeze(-1), phi_p.unsqueeze(-1))
    sigma = sigma_per_transit(G).unsqueeze(-1).expand_as(t).contiguous()
    w, comp = add_noise(clean, sigma, mask, noise, g)

    meta = dict(
        G=G, parallax=plx, host_mass=m_host, comp_mass=m_c, a_au=a_au, a0_mas=a0 * has.to(dtype), inc=inc,
        omega=omega, Omega=Omega, noise_component=comp, bank_row=rows,
    )
    return Batch(t=t, psi=psi, f=f, mask=mask, w=w, sigma=sigma, has_companion=has,
                 log10_period=torch.log10(P), ecc=ecc, phi_p=phi_p, beta=beta, meta=meta)
