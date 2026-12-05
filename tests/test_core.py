import math

import numpy as np
import pytest
import torch

from almanac import kepler, linear, orbit



@pytest.fixture(autouse=True)
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_kepler_converges_up_to_high_e():
    M = torch.linspace(-20, 20, 4001)
    for e in [0.0, 0.1, 0.5, 0.9, 0.99, 0.995]:
        E = kepler.solve_kepler(M, torch.tensor(e))
        resid = E - e * torch.sin(E) - kepler.wrap_angle(M)
        assert resid.abs().max() < 1e-12, e


def test_kepler_small_M_high_e():
    # the corner where naive starts blow up
    M = torch.tensor([1e-8, 1e-5, 1e-3, -1e-3])
    E = kepler.solve_kepler(M, torch.tensor(0.99))
    assert (E - 0.99 * torch.sin(E) - M).abs().max() < 1e-14


def gaiamock_style_prediction(t, psi, f, beta5, P, Tp, e, a0, w, Om, inc):
    # the equations as written in gaiamock.predict_astrometry_binary_in_terms_of_a0
    M = 2 * np.pi / P * (t * 365.25 - Tp)
    E = M.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    A = a0 * (np.cos(w) * np.cos(Om) - np.sin(w) * np.sin(Om) * np.cos(inc))
    B = a0 * (np.cos(w) * np.sin(Om) + np.sin(w) * np.cos(Om) * np.cos(inc))
    F = -a0 * (np.sin(w) * np.cos(Om) + np.cos(w) * np.sin(Om) * np.cos(inc))
    G = -a0 * (np.sin(w) * np.sin(Om) - np.cos(w) * np.cos(Om) * np.cos(inc))
    X = np.cos(E) - e
    Y = np.sqrt(1 - e**2) * np.sin(E)
    x, y = B * X + G * Y, A * X + F * Y
    ra, pmra, dec, pmdec, plx = beta5
    return (ra + pmra * t) * np.sin(psi) + (dec + pmdec * t) * np.cos(psi) + plx * f + y * np.cos(psi) + x * np.sin(psi)


def test_forward_model_matches_gaiamock_equations():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(-2.8, 2.6, 80))
    psi = rng.uniform(0, 2 * np.pi, 80)
    f = rng.uniform(-1, 1, 80)
    beta5 = rng.normal(size=5)
    P, Tp, e, a0, w, Om, inc = 412.0, 37.0, 0.42, 1.7, 1.1, 2.3, 0.7
    ref = gaiamock_style_prediction(t, psi, f, beta5, P, Tp, e, a0, w, Om, inc)

    A, B, F, G = orbit.thiele_innes(*(torch.tensor(v) for v in (a0, w, Om, inc)))
    beta = torch.tensor([*beta5, B, G, A, F])
    phi_p = 2 * math.pi * Tp / P
    got = orbit.predict(torch.tensor(t), torch.tensor(psi), torch.tensor(f), beta,
                        torch.tensor(P), torch.tensor(e), torch.tensor(phi_p))
    assert np.allclose(got.numpy(), ref, atol=1e-10)


def test_campbell_roundtrip():
    g = torch.Generator().manual_seed(0)
    n = 1000
    a0 = torch.rand(n, generator=g) * 5 + 0.1
    w = torch.rand(n, generator=g) * 2 * math.pi
    Om = torch.rand(n, generator=g) * math.pi
    inc = torch.arccos(torch.rand(n, generator=g) * 1.98 - 0.99)
    A, B, F, G = orbit.thiele_innes(a0, w, Om, inc)
    a0b, wb, Omb, incb = orbit.campbell(A, B, F, G)
    assert torch.allclose(a0b, a0, atol=1e-10)
    assert torch.allclose(incb, inc, atol=1e-7)
    assert torch.allclose(Omb, Om, atol=1e-8)
    assert torch.allclose(torch.cos(wb - w), torch.ones(n), atol=1e-10)


def test_kepler_third_law():
    # Earth around the Sun, and gaiamock's constants give the same answer to 1e-5
    assert abs(orbit.semimajor_axis_au(365.25636, 1.0) - 1.0) < 1e-4
    P = orbit.period_from_sma(5.2, 1.001)
    assert abs(orbit.semimajor_axis_au(P, 1.001) - 5.2) < 1e-10


def make_problem(n=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.sort(torch.rand(n, generator=g) * 5.4 - 2.8).values
    psi = torch.rand(n, generator=g) * 2 * math.pi
    f = torch.rand(n, generator=g) * 2 - 1
    sigma = 0.1 + 0.2 * torch.rand(n, generator=g)
    A = orbit.design_matrix(t, psi, f, torch.tensor(300.0), torch.tensor(0.3), torch.tensor(1.0))
    beta = torch.randn(9, generator=g)
    w = A @ beta + sigma * torch.randn(n, generator=g)
    return A, w, sigma, beta


def test_fit_matches_lstsq():
    A, w, sigma, _ = make_problem()
    res = linear.fit(A, w, sigma)
    ref = np.linalg.lstsq((A / sigma[:, None]).numpy(), (w / sigma).numpy(), rcond=None)[0]
    assert np.allclose(res.mean.numpy(), ref, atol=1e-9)
    chi2_ref = (((w - A @ torch.tensor(ref)) / sigma) ** 2).sum()
    assert torch.allclose(res.chi2, chi2_ref)


def test_mask_equals_dropping_rows():
    A, w, sigma, _ = make_problem()
    mask = torch.ones_like(w)
    mask[::3] = 0
    w_pad = w.clone()
    w_pad[mask == 0] = 1e6  # garbage in padded slots must not leak
    a = linear.fit(A, w_pad, sigma, mask)
    keep = mask.bool()
    b = linear.fit(A[keep], w[keep], sigma[keep])
    assert torch.allclose(a.mean, b.mean)
    assert torch.allclose(a.log_evidence, b.log_evidence)


def test_evidence_matches_gaussian_integral():
    from scipy.stats import multivariate_normal

    A, w, sigma, _ = make_problem(n=30)
    prior_var = torch.tensor([1.0, 2.0, 0.5, 3.0, 1.5, 4.0, 4.0, 4.0, 4.0])
    res = linear.fit(A, w, sigma, prior_var=prior_var)
    cov = torch.diag(sigma**2) + A @ torch.diag(prior_var) @ A.T
    ref = multivariate_normal(np.zeros(len(w)), cov.numpy()).logpdf(w.numpy())
    assert abs(res.log_evidence.item() - ref) < 1e-8


def test_flat_prior_is_the_broad_gaussian_limit():
    A, w, sigma, _ = make_problem(n=30)
    s2 = 1e8
    broad = linear.fit(A, w, sigma, prior_var=torch.full((9,), s2))
    flat = linear.fit(A, w, sigma)
    # flat-prior evidence drops the 9 * log(2 pi s2)/2 prior normaliser
    assert abs(flat.log_evidence - (broad.log_evidence + 4.5 * math.log(2 * math.pi * s2))) < 1e-4


def test_conditional_samples_have_right_moments():
    A, w, sigma, _ = make_problem(n=40)
    res = linear.fit(A, w, sigma)
    draws = res.sample(200_000, generator=torch.Generator().manual_seed(3))
    assert torch.allclose(draws.mean(0), res.mean, atol=0.02 * res.covariance().diagonal().sqrt().max())
    # whiten with the analytic covariance; what's left should be the identity
    z = (draws - res.mean) @ res.chol
    assert torch.allclose(torch.cov(z.T), torch.eye(9), atol=0.02)


def test_batched_over_orbit_samples():
    A, w, sigma, _ = make_problem(n=50)
    t = torch.linspace(-2.8, 2.6, 50)
    psi = torch.linspace(0, 6, 50)
    f = torch.sin(t)
    P = torch.tensor([[100.0], [200.0], [400.0]])
    A3 = orbit.design_matrix(t, psi, f, P, torch.full((3, 1), 0.2), torch.full((3, 1), 0.5))
    res = linear.fit(A3, w, sigma)
    assert res.mean.shape == (3, 9)
    for k in range(3):
        one = linear.fit(A3[k], w, sigma)
        assert torch.allclose(one.mean, res.mean[k])
