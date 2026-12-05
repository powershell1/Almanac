import math

import torch

from almanac import calibration


def gaussian_problem(B=4000, S=400, seed=0):
    # truth drawn from the same posterior we hand back: perfectly calibrated
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(B, generator=g) * 3
    sd = torch.rand(B, generator=g) + 0.2
    truth = mu + sd * torch.randn(B, generator=g)
    samples = mu.unsqueeze(1) + sd.unsqueeze(1) * torch.randn(B, S, generator=g)
    return samples, truth


def test_calibrated_posterior_hits_nominal_coverage():
    s, x = gaussian_problem()
    cov = calibration.central_coverage(s, x)
    for lv, c in cov.items():
        assert abs(c - lv) < 0.025, (lv, c)


def test_overconfident_posterior_is_caught():
    s, x = gaussian_problem()
    narrow = x.unsqueeze(1) * 0 + (s - s.mean(1, keepdim=True)) * 0.5 + s.mean(1, keepdim=True)
    assert calibration.central_coverage(narrow, x)[0.95] < 0.8


def test_tarp_diagonal_when_calibrated():
    g = torch.Generator().manual_seed(1)
    B, S, D = 3000, 300, 2
    mu = torch.randn(B, D, generator=g)
    truth = mu + 0.3 * torch.randn(B, D, generator=g)
    samples = mu.unsqueeze(1) + 0.3 * torch.randn(B, S, D, generator=g)
    a, ecp = calibration.tarp(samples, truth, generator=g)
    assert (ecp - a).abs().max() < 0.05


def test_circular_recentering():
    truth = torch.full((1000,), math.pi - 0.05)
    samples = torch.remainder(truth.unsqueeze(1) + 0.2 * torch.randn(1000, 500), 2 * math.pi)
    s, t = calibration.recentre_angles(samples, truth)
    assert calibration.central_coverage(s, t)[0.95] > 0.9


def test_killtest_metrics_shapes():
    s, x = gaussian_problem(B=500)
    s, x = s * 0.1 + 2.5, x * 0.1 + 2.5
    m = calibration.killtest_metrics(s, x, localized=torch.ones(500, dtype=torch.bool))
    assert set(m) >= {"coverage", "period_within_20pct_localized", "n_beyond_baseline"}
