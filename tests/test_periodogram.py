import math

import numpy as np
import pytest
import torch

from almanac import linear, orbit, periodogram
from almanac.scanlaw import ScanBank



@pytest.fixture(autouse=True)
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


@pytest.fixture(scope="module")
def bank():
    return ScanBank.from_nsl(nside=2, seed=3).to_torch()


def circular_design(t, psi, f, P):
    ph = 2 * math.pi * 365.25 * t / P
    s, c = torch.sin(psi), torch.cos(psi)
    cols = [torch.cos(ph) * s, torch.sin(ph) * s, torch.cos(ph) * c, torch.sin(ph) * c]
    return torch.cat([orbit.astrometric_columns(t, psi, f), torch.stack(cols, -1)], -1)


def test_dchi2_equals_two_full_fits(bank):
    g = torch.Generator().manual_seed(0)
    t, psi, f, mask, _ = bank.draw(4, generator=g)
    t, psi, f = t.double(), psi.double(), f.double()
    sigma = 0.1 + torch.rand(t.shape, generator=g)
    w = torch.randn(t.shape, generator=g) * sigma
    periods = torch.tensor([37.0, 210.0, 900.0, 5000.0])
    got = periodogram.circular_periodogram(t, psi, f, w, sigma, mask, periods)
    for i in range(4):
        chi2_5 = linear.fit(orbit.astrometric_columns(t[i], psi[i], f[i]), w[i], sigma[i], mask[i]).chi2
        for k, P in enumerate(periods):
            chi2_9 = linear.fit(circular_design(t[i], psi[i], f[i], P), w[i], sigma[i], mask[i]).chi2
            assert abs(got[i, k] - (chi2_5 - chi2_9)) < 1e-6 * max(1.0, chi2_5.item())


def test_recovers_injected_period(bank):
    g = torch.Generator().manual_seed(1)
    t, psi, f, mask, _ = bank.draw(8, generator=g)
    t, psi, f = t.double(), psi.double(), f.double()
    P_true = torch.tensor([13.3, 47.0, 120.0, 333.0, 700.0, 1100.0, 25.0, 410.0]).unsqueeze(1)
    a0 = 0.5
    A, B, F, G = orbit.thiele_innes(torch.tensor(a0), torch.tensor(0.4), torch.tensor(1.2), torch.tensor(0.6))
    beta = torch.stack([torch.tensor(v) for v in (0.0, 1.0, 0.0, -2.0, 5.0)] + [B, G, A, F])
    w = orbit.predict(t, psi, f, beta, P_true, torch.tensor(0.0), torch.tensor(0.3))
    sigma = torch.full_like(w, 0.05)
    w = w + sigma * torch.randn(w.shape, generator=g)
    periods = periodogram.search_grid()
    d = periodogram.circular_periodogram(t, psi, f, w, sigma, mask, periods)
    best = periods[d.argmax(1)]
    # the grid is for finding peaks, so ask for the right peak to within one grid step in frequency
    df = 1.0 / (3.0 * orbit.DR4_BASELINE_DAYS)
    assert ((1.0 / best - 1.0 / P_true.squeeze(1)).abs() <= df).all()


def test_polynomial_terms_pick_up_acceleration(bank):
    g = torch.Generator().manual_seed(2)
    t, psi, f, mask, _ = bank.draw(3, generator=g)
    t, psi, f = t.double(), psi.double(), f.double()
    sigma = torch.full(t.shape, 0.1)
    accel = 0.5 * 0.4 * t**2 * torch.sin(psi)  # 0.4 mas/yr^2 in RA
    w = accel + sigma * torch.randn(t.shape, generator=g)
    pj = periodogram.Projector(t, psi, f, w, sigma, mask)
    d7, d9 = pj.polynomial_dchi2()
    assert (d7 > 100).all() and (d9 >= d7 - 1e-9).all()


def test_pooled_features_keep_the_peak():
    periods = torch.logspace(0.2, 4.5, 3000)
    d = torch.zeros(2, 3000)
    d[0, 1234] = 400.0
    d[1, 10] = 50.0
    edges = torch.linspace(0.0, 5.0, 101)
    feat = periodogram.pooled_features(d, periods, edges)
    b = torch.bucketize(torch.log10(periods[1234]), edges) - 1
    assert torch.isclose(feat[0, b, 0], torch.log1p(torch.tensor(400.0)))
    assert feat.shape == (2, 100, 2)
    assert torch.isfinite(feat).all()


def test_fast_periodogram_matches_projection(bank):
    g = torch.Generator().manual_seed(4)
    t, psi, f, mask, _ = bank.draw(6, generator=g)
    t, psi, f = t.double(), psi.double(), f.double()
    sigma = 0.05 + 0.1 * torch.rand(t.shape, generator=g)
    w = 0.3 * torch.sin(2 * math.pi * 365.25 * t / 77.0) * torch.sin(psi) + sigma * torch.randn(t.shape, generator=g)
    pj = periodogram.Projector(t, psi, f, w, sigma, mask)
    periods = periodogram.search_grid(oversample=1.0)
    periods = periods[periods < orbit.DR4_BASELINE_DAYS / 2]
    ref = periodogram.circular_periodogram(t, psi, f, w, sigma, mask, periods, projector=pj)
    fast = periodogram.fast_circular_periodogram(pj, periods, chunk=100)
    assert torch.allclose(fast, ref, rtol=1e-8, atol=1e-8)
