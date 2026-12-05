"""Along-scan model for a star with one dark (or faint) companion.

Conventions match gaiamock (El-Badry et al. 2024) so numbers can be compared
directly:

    t      Julian years from the DR4 reference epoch (J2017.5)
    psi    scan angle, radians; the along-scan unit vector is (sin psi, cos psi)
           in (east, north)
    f      along-scan parallax factor
    beta   (dra*, pmra, ddec, pmdec, parallax, B, G, A, F), mas and mas/yr
    M      2 pi (365.25 t - Tp) / P  with P, Tp in days, phi_p = 2 pi Tp / P

so the model is  w = design(t, psi, f; P, e, phi_p) @ beta + noise.
"""

import math

import torch

from .kepler import TWO_PI, orbit_xy

DAYS_PER_YEAR = 365.25
DR4_REF_JD = 2457936.875
DR4_START_JD = 2456891.5
DR4_END_JD = 2458868.5
DR4_BASELINE_DAYS = DR4_END_JD - DR4_START_JD

N_LINEAR = 9
N_ASTROMETRIC = 5
PARAM_NAMES = ("ra_offset", "pmra", "dec_offset", "pmdec", "parallax", "B", "G", "A", "F")

# GM_sun and the au in SI, for Kepler's third law
_GM_SUN = 1.32712440018e20
_AU = 1.495978707e11


def jd_to_t(jd):
    return (jd - DR4_REF_JD) / DAYS_PER_YEAR


def mean_anomaly(t, period_days, phi_p):
    return TWO_PI * DAYS_PER_YEAR * t / period_days - phi_p


def astrometric_columns(t, psi, plx_factor):
    """The 5 single-star columns, shape (..., N, 5)."""
    s, c = torch.sin(psi), torch.cos(psi)
    return torch.stack([s, t * s, c, t * c, plx_factor], dim=-1)


def orbit_columns(t, psi, period_days, ecc, phi_p):
    """The 4 Thiele-Innes columns, shape (..., N, 4).

    period_days, ecc and phi_p broadcast against t with a trailing epoch axis,
    so pass them shaped (..., 1) when t is (..., N).
    """
    X, Y = orbit_xy(mean_anomaly(t, period_days, phi_p), ecc)
    s, c = torch.sin(psi), torch.cos(psi)
    return torch.stack([X * s, Y * s, X * c, Y * c], dim=-1)


def design_matrix(t, psi, plx_factor, period_days, ecc, phi_p):
    """Full (..., N, 9) design matrix for fixed (P, e, phi_p)."""
    a5 = astrometric_columns(t, psi, plx_factor)
    a4 = orbit_columns(t, psi, period_days, ecc, phi_p)
    a5 = a5.expand(*a4.shape[:-1], 5)
    return torch.cat([a5, a4], dim=-1)


def thiele_innes(a0, omega, Omega, inc):
    """Campbell elements -> (A, B, F, G). inc = 0 is face-on."""
    cw, sw = torch.cos(omega), torch.sin(omega)
    cW, sW = torch.cos(Omega), torch.sin(Omega)
    ci = torch.cos(inc)
    A = a0 * (cw * cW - sw * sW * ci)
    B = a0 * (cw * sW + sw * cW * ci)
    F = -a0 * (sw * cW + cw * sW * ci)
    G = -a0 * (sw * sW - cw * cW * ci)
    return A, B, F, G


def campbell(A, B, F, G):
    """(A, B, F, G) -> (a0, omega, Omega, inc), with Omega in [0, pi).

    Uses B - F = a(1 + cos i) sin(w + W), A + G = a(1 + cos i) cos(w + W),
    B + F = a(1 - cos i) sin(W - w), A - G = a(1 - cos i) cos(W - w).
    The (w, W) and (w + pi, W + pi) pair give the same orbit, so W is folded
    into [0, pi) and w follows it.
    """
    p = torch.hypot(B - F, A + G)
    q = torch.hypot(B + F, A - G)
    a0 = 0.5 * (p + q)
    cos_i = (p - q) / (p + q).clamp_min(torch.finfo(p.dtype).tiny)
    inc = torch.arccos(cos_i.clamp(-1.0, 1.0))
    w_plus_W = torch.atan2(B - F, A + G)
    W_minus_w = torch.atan2(B + F, A - G)
    Omega = 0.5 * (w_plus_W + W_minus_w)
    omega = 0.5 * (w_plus_W - W_minus_w)
    flip = (Omega < 0) | (Omega >= math.pi)
    shift = torch.where(Omega < 0, math.pi, -math.pi)
    Omega = torch.where(flip, Omega + shift, Omega)
    omega = torch.where(flip, omega + shift, omega)
    return a0, torch.remainder(omega, TWO_PI), Omega, inc


def semimajor_axis_au(period_days, total_mass_msun):
    p = period_days * 86400.0
    return (_GM_SUN * total_mass_msun * p * p / (4.0 * math.pi**2)) ** (1.0 / 3.0) / _AU


def period_from_sma(a_au, total_mass_msun):
    a = a_au * _AU
    return 2.0 * math.pi * (a**3 / (_GM_SUN * total_mass_msun)) ** 0.5 / 86400.0


def photocenter_a0_mas(period_days, m1, m2, parallax_mas, flux_ratio=0.0):
    """Photocentre semi-major axis. flux_ratio = F2/F1 (0 for a dark companion)."""
    a_mas = semimajor_axis_au(period_days, m1 + m2) * parallax_mas
    q = m2 / m1
    return a_mas * (q / (1.0 + q) - flux_ratio / (1.0 + flux_ratio))


def predict(t, psi, plx_factor, beta, period_days, ecc, phi_p):
    """Noise-free along-scan positions, shape (..., N)."""
    A = design_matrix(t, psi, plx_factor, period_days, ecc, phi_p)
    return (A @ beta.unsqueeze(-1)).squeeze(-1)
