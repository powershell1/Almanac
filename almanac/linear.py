"""Exact treatment of the 9 linear parameters for fixed (P, e, phi_p).

With w = A beta + n, n ~ N(0, diag(sigma^2)) and a Gaussian prior
beta ~ N(0, diag(prior_var)), everything about beta is closed form. A prior
variance of inf means a flat (improper) prior on that coordinate; that's what
we use for the five single-star terms.

All functions take a boolean/float `mask` so ragged epoch lists can be padded
to a common length. Padded rows must have mask 0; their t, psi, w values are
ignored. Leading dimensions broadcast, so one star's data can be fitted
against a whole batch of (P, e, phi_p) samples at once.
"""

import math
from dataclasses import dataclass

import torch


@dataclass
class LinearFit:
    mean: torch.Tensor  # (..., 9) posterior mean / best fit
    chol: torch.Tensor  # (..., 9, 9) Cholesky factor of the posterior precision
    chi2: torch.Tensor  # (...) data chi^2 at the mean
    log_evidence: torch.Tensor  # (...) log p(w | P, e, phi_p), see module doc

    def covariance(self) -> torch.Tensor:
        eye = torch.eye(self.chol.shape[-1], dtype=self.chol.dtype, device=self.chol.device)
        return chol_solve(eye.expand_as(self.chol), self.chol)

    def sample(self, n: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw beta from its conditional Gaussian. Shape (n, ..., 9) or (..., 9)."""
        shape = self.mean.shape if n is None else (n, *self.mean.shape)
        z = torch.randn(shape, dtype=self.mean.dtype, device=self.mean.device, generator=generator)
        # precision = L L^T  ->  cov = L^-T L^-1, so beta = mean + L^-T z
        k = self.chol.shape[-1]
        x = torch.linalg.solve_triangular(
            self.chol.transpose(-1, -2).expand(*shape[:-1], k, k), z.unsqueeze(-1), upper=True
        )
        return self.mean + x.squeeze(-1)


def chol_solve(B, L):
    """Solve (L L^T) X = B with two triangular solves.

    Same thing torch.cholesky_solve does, but the Kaggle torch build (2.11,
    CUDA 13) ships no T4 kernel for cholesky_solve, while trsm works fine.
    """
    Y = torch.linalg.solve_triangular(L, B, upper=False)
    return torch.linalg.solve_triangular(L.transpose(-1, -2), Y, upper=True)


def _whiten(A, w, sigma, mask):
    inv = torch.where(mask.bool(), 1.0 / sigma, torch.zeros_like(sigma))
    w = torch.where(mask.bool(), w, torch.zeros_like(w))
    A = torch.where(mask.bool().unsqueeze(-1), A, torch.zeros_like(A))
    return A * inv.unsqueeze(-1), w * inv, inv


def fit(A, w, sigma, mask=None, prior_var=None) -> LinearFit:
    """Weighted least squares / Gaussian conditional for beta.

    A: (..., N, K), w and sigma and mask: (..., N), prior_var: (K,) or (..., K)
    with inf for flat directions. If prior_var is None every direction is flat.
    """
    if mask is None:
        mask = torch.ones_like(w)
    Aw, ww, inv = _whiten(A, w, sigma, mask)
    K = A.shape[-1]
    if prior_var is None:
        prior_var = torch.full((K,), math.inf, dtype=A.dtype, device=A.device)
    prior_var = torch.as_tensor(prior_var, dtype=A.dtype, device=A.device)
    prior_prec = torch.where(torch.isinf(prior_var), torch.zeros_like(prior_var), 1.0 / prior_var)

    Mtx = Aw.transpose(-1, -2) @ Aw
    Mtx = Mtx + torch.diag_embed(prior_prec.expand(*Mtx.shape[:-1]))
    b = (Aw.transpose(-1, -2) @ ww.unsqueeze(-1)).squeeze(-1)
    L, info = torch.linalg.cholesky_ex(Mtx)
    if bool((info > 0).any()):
        # nearly singular design (e.g. P far beyond the baseline): add a tiny ridge
        ridge = 1e-9 * Mtx.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True).clamp_min(1e-30)
        L = torch.linalg.cholesky(Mtx + torch.diag_embed(ridge.expand(*Mtx.shape[:-1])))
    mean = chol_solve(b.unsqueeze(-1), L).squeeze(-1)

    ww2 = (ww * ww).sum(-1)
    resid = ww - (Aw @ mean.unsqueeze(-1)).squeeze(-1)
    chi2 = (resid * resid).sum(-1)

    # log of  integral N(w; A beta, Sigma) N(beta; 0, Lambda) d beta,
    # with flat directions contributing (2 pi)^(1/2) and no prior normaliser.
    quad = ww2 - (b * mean).sum(-1)
    logdet_post = 2.0 * torch.log(L.diagonal(dim1=-2, dim2=-1)).sum(-1)
    finite = prior_prec > 0
    logdet_prior = torch.log(torch.where(finite, prior_prec, torch.ones_like(prior_prec))).sum(-1)
    n_flat = (~finite).sum(-1).to(A.dtype)
    m = mask.to(A.dtype)
    log_noise = (m * torch.log(2.0 * math.pi * sigma.where(mask.bool(), torch.ones_like(sigma)) ** 2)).sum(-1)
    log_ev = -0.5 * quad - 0.5 * logdet_post + 0.5 * logdet_prior + 0.5 * n_flat * math.log(2.0 * math.pi) - 0.5 * log_noise
    return LinearFit(mean=mean, chol=L, chi2=chi2, log_evidence=log_ev)


def single_star_residuals(t, psi, plx_factor, w, sigma, mask):
    """Residuals from the 5-parameter fit, the form DR4 publishes epoch data in."""
    from .orbit import astrometric_columns

    A5 = astrometric_columns(t, psi, plx_factor)
    res = fit(A5, w, sigma, mask)
    r = w - (A5 @ res.mean.unsqueeze(-1)).squeeze(-1)
    return torch.where(mask.bool(), r, torch.zeros_like(r)), res.chi2
