"""The posterior over (log10 P, e, phi_p) a perfect network would give, by importance sampling.

Target: p(log10 P, e, phi_p | w) under the simulation prior, with the nine
linear terms integrated out.
* The five single-star terms have a flat prior, so they integrate out exactly
  (project them out, same as the periodogram).
* The four Thiele-Innes constants carry the prior the simulator actually uses:
  log-uniform companion mass and separation, isotropic orientation. That has
  no closed form, so the 4-d integral is importance-sampled too, half the
  draws from the Gaussian likelihood in (B, G, A, F) and half from the prior.
  With both in the proposal every weight is at most 2.

Host mass and parallax are taken as known. The network only sees them through
its features (fitted parallax, sigma level), so this posterior is a touch
better informed than the one it can reach.

The outer proposal is a mixture of anything over (log10 P, e, phi_p) that can
be sampled and evaluated: the network's own posterior, the prior, blobs around
places worth a look, then blobs fitted to the weighted draws so far.
"""

from __future__ import annotations

import math

import torch

from . import orbit
from .linear import chol_solve
from .simulate import PriorConfig

TWO_PI = 2.0 * math.pi
LOG_4PI2 = math.log(4.0 * math.pi**2)
LN10 = math.log(10.0)


def _logmeanexp(x, dim):
    return torch.logsumexp(x, dim) - math.log(x.shape[dim])


class Star:
    """One star's epochs, whitened, with the single-star span projected out once."""

    def __init__(self, t, psi, f, w, sigma, mask, host_mass, parallax, prior: PriorConfig | None = None,
                 dtype=torch.float64, log_k=None):
        """log_k: grid of log noise-scale factors to marginalise over (noise = sigma * k, k log-uniform
        on the grid's range); None means sigma is taken as exact."""
        m = mask.bool()
        self.t, self.psi, self.f = (x[m].to(dtype) for x in (t, psi, f))
        self.inv = 1.0 / sigma[m].to(dtype)
        A5 = orbit.astrometric_columns(self.t, self.psi, self.f) * self.inv[:, None]
        self.Q = torch.linalg.qr(A5).Q
        ww = w[m].to(dtype) * self.inv
        self.r = ww - self.Q @ (self.Q.T @ ww)
        self.chi2_0 = float(self.r @ self.r)
        self.n = int(m.sum())
        self.log_k = torch.zeros(1, dtype=dtype) if log_k is None else torch.as_tensor(log_k, dtype=dtype)
        self.log_k = self.log_k.to(self.t.device)
        self.M, self.plx = float(host_mass), float(parallax)
        p = prior or PriorConfig()
        self.ln_m = tuple(math.log(x) for x in p.m_comp_range)
        self.a_range = p.a_range_au
        self.e_range = (1e-4, p.ecc_range[1])
        # (ln a, ln m) is uniform; at fixed m, d ln P = 1.5 d ln a
        self.log_norm_u = math.log(LN10) - math.log(1.5 * math.log(p.a_range_au[1] / p.a_range_au[0])
                                                    * (self.ln_m[1] - self.ln_m[0]))
        self.dtype, self.device = dtype, self.t.device

    def ln_m_bounds(self, u):
        """Allowed ln(companion mass) at log10 P = u: inside the mass range, with a inside its range."""
        a1 = orbit.semimajor_axis_au(10.0**u, 1.0)
        lo_tot = (self.a_range[0] / a1) ** 3 - self.M
        hi_tot = (self.a_range[1] / a1) ** 3 - self.M
        lo = torch.maximum(torch.log(lo_tot.clamp_min(1e-300)), torch.full_like(u, self.ln_m[0]))
        hi = torch.minimum(torch.where(hi_tot > 0, torch.log(hi_tot.clamp_min(1e-300)), torch.full_like(u, -math.inf)),
                           torch.full_like(u, self.ln_m[1]))
        return lo, hi

    def log_prior(self, u, e, phi):
        lo, hi = self.ln_m_bounds(u)
        width = hi - lo
        lp = self.log_norm_u + torch.log(width.clamp_min(1e-300)) - math.log(self.e_range[1] - self.e_range[0])
        lp = lp - math.log(TWO_PI)
        ok = (width > 0) & (e >= self.e_range[0]) & (e <= self.e_range[1]) & (phi >= 0) & (phi < TWO_PI)
        return torch.where(ok, lp, torch.full_like(lp, -math.inf))

    def sample_prior(self, n, gen):
        kw = dict(generator=gen, device=self.device, dtype=self.dtype)
        ln_a = math.log(self.a_range[0]) + torch.rand(n, **kw) * math.log(self.a_range[1] / self.a_range[0])
        ln_m = self.ln_m[0] + torch.rand(n, **kw) * (self.ln_m[1] - self.ln_m[0])
        u = torch.log10(orbit.period_from_sma(torch.exp(ln_a), self.M + torch.exp(ln_m)))
        e = self.e_range[0] + (self.e_range[1] - self.e_range[0]) * torch.rand(n, **kw)
        return u, e, TWO_PI * torch.rand(n, **kw)

    def _a0_scale(self, u):
        # a0 = a1 * plx * m (M + m)^(-2/3), with a1 the separation for a 1 Msun total at this period
        return orbit.semimajor_axis_au(10.0**u, 1.0) * self.plx

    def ti_log_prior(self, u, ti):
        """log density of the Thiele-Innes prior at log10 P = u, ti = (..., 4) in (B, G, A, F) order.

        B - F, A + G is a 2-vector of length a0 (1 + cos i) at angle w + W, and
        B + F, A - G one of length a0 (1 - cos i) at angle W - w. With isotropic
        orientation both angles are uniform and cos i is uniform, which gives
        p(A, B, F, G) = p(a0) / (4 pi^2 a0 r1 r2).
        """
        B, G, A, F = ti.unbind(-1)
        r1 = torch.hypot(B - F, A + G).clamp_min(1e-300)
        r2 = torch.hypot(B + F, A - G).clamp_min(1e-300)
        a0 = 0.5 * (r1 + r2)
        ln_y = torch.log(a0 / self._a0_scale(u))
        ln_m = ln_y + (2.0 / 3.0) * math.log(self.M)
        for _ in range(12):  # Newton on ln m - (2/3) ln(M + m) = ln y; the slope is in [1/3, 1]
            m = torch.exp(ln_m)
            slope = 1.0 - (2.0 / 3.0) * m / (self.M + m)
            ln_m = ln_m - (ln_m - (2.0 / 3.0) * torch.log(self.M + m) - ln_y) / slope
        m = torch.exp(ln_m)
        slope = 1.0 - (2.0 / 3.0) * m / (self.M + m)
        lo, hi = self.ln_m_bounds(u)
        # p(a0) = 1 / ((hi - lo) a0 slope): ln m is uniform on [lo, hi]
        lp = -torch.log((hi - lo).clamp_min(1e-300)) - 2 * torch.log(a0) - torch.log(slope) - LOG_4PI2
        lp = lp - torch.log(r1) - torch.log(r2)
        ok = (ln_m >= lo) & (ln_m <= hi) & (hi > lo)
        return torch.where(ok, lp, torch.full_like(lp, -math.inf))

    def ti_sample_prior(self, u, k, gen):
        """(S, k, 4) draws of (B, G, A, F) from the prior at each log10 P in u (S,)."""
        kw = dict(generator=gen, device=self.device, dtype=self.dtype)
        S = u.shape[0]
        lo, hi = self.ln_m_bounds(u)
        ln_m = lo[:, None] + (hi - lo).clamp_min(0)[:, None] * torch.rand(S, k, **kw)
        m = torch.exp(ln_m)
        a0 = self._a0_scale(u)[:, None] * m * (self.M + m) ** (-2.0 / 3.0)
        inc = torch.arccos(2 * torch.rand(S, k, **kw) - 1)
        A, B, F, G = orbit.thiele_innes(a0, TWO_PI * torch.rand(S, k, **kw), math.pi * torch.rand(S, k, **kw), inc)
        return torch.stack([B, G, A, F], -1)

    def log_likelihood(self, u, e, phi, gen, k=32, chunk=4096):
        """log p(w | log10 P, e, phi_p), up to a constant, with all nine linear terms integrated out."""
        out = []
        for i in range(0, u.shape[0], chunk):
            out.append(self._log_likelihood(u[i : i + chunk], e[i : i + chunk], phi[i : i + chunk], gen, k))
        return torch.cat(out) if out else u.new_empty(0)

    def _log_likelihood(self, u, e, phi, gen, k):
        P = 10.0**u
        D = orbit.orbit_columns(self.t, self.psi, P[:, None], e[:, None], phi[:, None]) * self.inv[:, None]
        Dp = D - self.Q @ (self.Q.T @ D)
        Gm = Dp.transpose(-1, -2) @ Dp
        c = Dp.transpose(-1, -2) @ self.r
        L, info = torch.linalg.cholesky_ex(Gm)
        if bool((info > 0).any()):
            # P far past the baseline: the orbit columns all but vanish into the single-star span
            ridge = 1e-12 * Gm.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-300)
            L = torch.linalg.cholesky(Gm + ridge[:, None, None] * torch.eye(4, dtype=Gm.dtype, device=Gm.device))
        ti_hat = chol_solve(c.unsqueeze(-1), L).squeeze(-1)
        dchi2 = (c * ti_hat).sum(-1)
        logdet = 2.0 * torch.log(L.diagonal(dim1=-2, dim2=-1)).sum(-1)

        # One set of draws for every noise scale k: the Gaussian half is ti_hat + k L^-T z, the prior half is shared.
        # With noise sigma * k: chi2 / k^2, the likelihood's normaliser k^-n, the flat single-star terms k^5,
        # and the Thiele-Innes Gaussian's covariance k^2 G^-1.
        half = k // 2
        z = torch.randn(u.shape[0], 4, half, generator=gen, device=self.device, dtype=self.dtype)
        step = torch.linalg.solve_triangular(L.transpose(-1, -2), z, upper=True).transpose(-1, -2)
        ti_p = self.ti_sample_prior(u, k - half, gen)
        lr_p = self.ti_log_prior(u[:, None], ti_p)
        q_p = (((ti_p - ti_hat[:, None]) @ L) ** 2).sum(-1)
        q_g = ((step @ L) ** 2).sum(-1)
        out = []
        for lk in self.log_k.tolist():
            k2 = math.exp(2 * lk)
            lr = torch.cat([self.ti_log_prior(u[:, None], ti_hat[:, None] + math.exp(lk) * step), lr_p], 1)
            q = torch.cat([q_g, q_p / k2], 1)  # q_g is already in units of this k's covariance
            lN = -0.5 * q + 0.5 * logdet[:, None] - 4 * lk - LOG_4PI2
            num = -0.5 * q + lr
            den = math.log(0.5) + torch.logaddexp(lN, lr)
            ratio = torch.where(torch.isfinite(num), num - den, torch.full_like(num, -math.inf))
            out.append((5 - self.n) * lk - 0.5 * (self.chi2_0 - dchi2) / k2 + _logmeanexp(ratio, 1))
        return _logmeanexp(torch.stack(out, -1), -1)

    def log_evidence_none(self):
        """log p(w | no companion), with the same constants as log_likelihood."""
        lk = self.log_k
        return float(_logmeanexp((5 - self.n) * lk - 0.5 * self.chi2_0 / torch.exp(2 * lk), 0))

    def log_target(self, u, e, phi, gen, k=32):
        lp = self.log_prior(u, e, phi)
        ok = torch.isfinite(lp)
        out = torch.full_like(lp, -math.inf)
        if bool(ok.any()):
            out[ok] = lp[ok] + self.log_likelihood(u[ok], e[ok], phi[ok], gen, k)
        return out


# ---- proposals over (log10 P, e, phi_p): sample(n, gen) and log_prob(u, e, phi) ----


class PriorProposal:
    def __init__(self, star: Star):
        self.star = star

    def sample(self, n, gen):
        return self.star.sample_prior(n, gen)

    def log_prob(self, u, e, phi):
        return self.star.log_prior(u, e, phi)


def _normal_mix_logpdf(x, sds):
    sds = torch.as_tensor(sds, dtype=x.dtype, device=x.device)
    lp = -0.5 * (x[..., None] / sds) ** 2 - torch.log(sds) - 0.5 * math.log(TWO_PI)
    return torch.logsumexp(lp, -1) - math.log(len(sds))


def _pick(sds, n, gen, like):
    sds = torch.as_tensor(sds, dtype=like.dtype, device=like.device)
    i = torch.randint(len(sds), (n,), generator=gen, device=like.device)
    return sds[i] * torch.randn(n, generator=gen, device=like.device, dtype=like.dtype)


class Blob:
    """Independent scale mixtures around a centre: normal in log10 P and e, wrapped normal in phi_p.

    e_sd / phi_sd = None means uniform over the prior range in that coordinate.
    """

    def __init__(self, star: Star, u0, u_sd, e0=None, e_sd=None, phi0=None, phi_sd=None):
        self.star, self.u0, self.u_sd = star, float(u0), list(u_sd)
        self.e0, self.e_sd, self.phi0, self.phi_sd = e0, e_sd, phi0, phi_sd

    def sample(self, n, gen):
        like = torch.empty(0, dtype=self.star.dtype, device=self.star.device)
        u = self.u0 + _pick(self.u_sd, n, gen, like)
        lo, hi = self.star.e_range
        if self.e_sd is None:
            e = lo + (hi - lo) * torch.rand(n, generator=gen, device=like.device, dtype=like.dtype)
        else:
            e = self.e0 + _pick(self.e_sd, n, gen, like)
        if self.phi_sd is None:
            phi = TWO_PI * torch.rand(n, generator=gen, device=like.device, dtype=like.dtype)
        else:
            phi = torch.remainder(self.phi0 + _pick(self.phi_sd, n, gen, like), TWO_PI)
        return u, e, phi

    def log_prob(self, u, e, phi):
        lp = _normal_mix_logpdf(u - self.u0, self.u_sd)
        lo, hi = self.star.e_range
        if self.e_sd is None:
            lp = lp + torch.where((e >= lo) & (e <= hi), -math.log(hi - lo), -math.inf)
        else:
            lp = lp + _normal_mix_logpdf(e - self.e0, self.e_sd)
        if self.phi_sd is None:
            lp = lp - math.log(TWO_PI)
        else:
            d = torch.remainder(phi - self.phi0 + math.pi, TWO_PI) - math.pi
            lp = lp + torch.logsumexp(torch.stack([_normal_mix_logpdf(d + s * TWO_PI, self.phi_sd)
                                                   for s in (-1, 0, 1)]), 0)
        return lp


class Fitted:
    """Normal fitted to weighted draws (phi_p unwrapped around its circular mean), at a few widths."""

    def __init__(self, mean, cov, scales=(1.0, 4.0, 16.0)):
        self.mean, self.scales = mean, scales
        self.L = torch.linalg.cholesky(cov)
        self.logdet = 2.0 * torch.log(self.L.diagonal()).sum()

    def sample(self, n, gen):
        s = torch.as_tensor(self.scales, dtype=self.mean.dtype, device=self.mean.device)
        k = s[torch.randint(len(s), (n,), generator=gen, device=self.mean.device)]
        z = torch.randn(n, 3, generator=gen, device=self.mean.device, dtype=self.mean.dtype)
        x = self.mean + k[:, None] * (z @ self.L.T)
        return x[:, 0], x[:, 1], torch.remainder(x[:, 2], TWO_PI)

    def log_prob(self, u, e, phi):
        x = torch.stack([u, e, phi], -1) - self.mean
        x[:, 2] = torch.remainder(x[:, 2] + math.pi, TWO_PI) - math.pi
        out = []
        for shift in (-1, 0, 1):
            y = x.clone()
            y[:, 2] += shift * TWO_PI
            sol = torch.linalg.solve_triangular(self.L, y.T, upper=False)  # (3, n)
            for s in self.scales:
                out.append(-0.5 * (sol**2).sum(0) / s**2 - 3 * math.log(s) - 0.5 * self.logdet
                           - 1.5 * math.log(TWO_PI))
        return torch.logsumexp(torch.stack(out), 0) - math.log(len(self.scales))


def fit_blobs(u, e, phi, logw, gen, n_resample=2000, gap_dex=0.02, min_frac=0.01):
    """Split the weighted draws into clumps in log10 P and fit a Normal to each. Returns [(Fitted, mass)]."""
    w = torch.softmax(logw, 0)
    if not torch.isfinite(w).all() or float(w.sum()) <= 0:
        return []
    idx = torch.multinomial(w, n_resample, replacement=True, generator=gen)
    uu, order = torch.sort(u[idx])
    idx = idx[order]
    cuts = torch.nonzero(uu[1:] - uu[:-1] > gap_dex).squeeze(1) + 1
    bounds = [0, *cuts.tolist(), n_resample]
    floor = torch.tensor([1e-5, 1e-4, 1e-3], dtype=u.dtype, device=u.device) ** 2
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < max(5, min_frac * n_resample):
            continue
        j = idx[a:b]
        c = torch.atan2(torch.sin(phi[j]).mean(), torch.cos(phi[j]).mean())
        ph = c + torch.remainder(phi[j] - c + math.pi, TWO_PI) - math.pi
        x = torch.stack([u[j], e[j], ph], -1)
        mean = x.mean(0)
        cov = torch.cov(x.T) if b - a > 1 else torch.zeros(3, 3, dtype=x.dtype, device=x.device)
        cov = cov + torch.diag(floor)
        out.append((Fitted(mean, cov), (b - a) / n_resample))
    return out


class Mixture:
    """Components drawn in fixed numbers, so all draws together come from sum_j (n_j / n) q_j."""

    def __init__(self):
        self.comps, self.counts = [], []

    def add(self, comp, n):
        if n > 0:
            self.comps.append(comp)
            self.counts.append(int(n))

    def log_prob(self, u, e, phi):
        tot = sum(self.counts)
        parts = [math.log(c / tot) + q.log_prob(u, e, phi) for q, c in zip(self.comps, self.counts)]
        return torch.logsumexp(torch.stack(parts), 0)


def importance_sample(star: Star, first, n_round, rounds=2, gen=None, k=32, stop_ess=None):
    """Draw from `first` [(proposal, fraction)], then up to `rounds` rounds of fitted blobs
    (none once the effective sample size reaches stop_ess).

    Returns a dict: u, e, phi, log_target, log_w (self-normalise it), src (which
    proposal each draw came from, indexing mix.comps) and the mixture itself.
    """
    mix = Mixture()
    draws = []

    def draw(comps):
        for q, frac in comps:
            n = int(round(frac * n_round))
            if n <= 0:
                continue
            u, e, phi = q.sample(n, gen)
            src = torch.full_like(u, len(mix.comps), dtype=torch.long)
            draws.append((u, e, phi, star.log_target(u, e, phi, gen, k), src))
            mix.add(q, n)

    def result():
        u, e, phi, lt, src = (torch.cat(x) for x in zip(*draws))
        return dict(u=u, e=e, phi=phi, log_target=lt, log_w=lt - mix.log_prob(u, e, phi), src=src, mix=mix)

    draw(first)
    for _ in range(rounds):
        r = result()
        if stop_ess is not None:
            w = torch.softmax(r["log_w"], 0)
            if float(1.0 / (w * w).sum()) >= stop_ess:
                break
        blobs = fit_blobs(r["u"], r["e"], r["phi"], r["log_w"], gen)
        if not blobs:
            break
        tot = sum(m for _, m in blobs)
        # every clump gets at least a tenth of a share, so small modes still get looked at
        share = [max(m / tot, 0.1) for _, m in blobs]
        s = sum(share)
        draw([(b, f / s) for (b, _), f in zip(blobs, share)])
    return result()


def summarize(u, logw, true_logp, baseline=orbit.DR4_BASELINE_DAYS):
    """Weighted median of log10 P, where the mass sits relative to the truth, and the effective sample size."""
    w = torch.softmax(logw, 0)
    order = torch.argsort(u)
    cw = torch.cumsum(w[order], 0)
    med = u[order][torch.searchsorted(cw, torch.tensor(0.5, dtype=cw.dtype, device=cw.device)).clamp(max=len(u) - 1)]
    near = lambda c: (w * ((10.0 ** (u - c) - 1).abs() < 0.2)).sum()
    l2 = math.log10(2.0)
    return dict(med=float(med), m_true=float(near(true_logp)), m_beyond=float((w * (10.0**u > baseline)).sum()),
                m_double=float(near(true_logp + l2)), m_half=float(near(true_logp - l2)),
                ess=float(1.0 / (w * w).sum()))
