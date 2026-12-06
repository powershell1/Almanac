import math

import numpy as np
import pytest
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


def test_quantile_threshold_counts_exceedances():
    from almanac.evaluate import quantile_threshold

    thr, (lo, hi), realized = quantile_threshold(np.arange(1000.0), 0.01)
    assert thr == 990.0 and realized == 0.01
    assert lo < thr < hi


@pytest.mark.parametrize("statistic", ["dchi2", "robust_f"])
def test_null_threshold_holds_its_false_alarm_rate(tmp_path, statistic):
    """The calibrated threshold, applied to fresh null systems, fires at about the rate it was set for."""
    import dataclasses

    from almanac import evaluate, train
    from almanac.scanlaw import ScanBank

    ScanBank.from_nsl(nside=2, seed=0).save(tmp_path / "bank.npz")
    cfg = train.TrainConfig(banks=[str(tmp_path / "bank.npz")])
    dev = torch.device("cpu")
    sim = train.Simulator(cfg, dev)
    loc = dict(statistic=statistic, peak_fap=0.05, fap_null_systems=600, max_period_over_baseline=1.0,
               rival_window=0.05, rival_margin=10.0)
    sc = evaluate.Scorer(None, sim.featurize, loc, 1, dev, 0)
    info = evaluate.own_sims_rule(dict(localized_class=loc), sc, sim, chunk=200)
    assert info["n_null"] == 600 and info["source"] == "own null sims" and info["statistic"] == statistic
    assert abs(info["realized_peak_fap"] - 0.05) < 0.01
    assert info["threshold_ci95"][0] <= info["threshold"] <= info["threshold_ci95"][1]
    assert info["rule_fap"] <= info["realized_peak_fap"]
    assert sc.threshold == info["threshold"]

    gen = torch.Generator().manual_seed(7)
    b = sim.batch(600, gen, split="val", prior=dataclasses.replace(cfg.prior, p_companion=0.0))
    assert not b.has_companion.any()
    _, score = sc.rule_inputs((b.t, b.psi, b.f, b.w, b.sigma, b.mask))
    assert abs((score >= info["threshold"]).float().mean().item() - 0.05) < 0.04


def test_robust_score_ignores_sigma_scale_and_outliers():
    from almanac import evaluate, periodogram, simulate
    from almanac.scanlaw import ScanBank

    bank = ScanBank.from_nsl(nside=2, seed=0).to_torch()
    nominal = simulate.NoiseConfig(weights=(1.0, 0.0, 0.0, 0.0))
    b = simulate.simulate(64, bank, prior=simulate.PriorConfig(p_companion=0.0), noise=nominal,
                          generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    P = periodogram.search_grid(oversample=2.0, dtype=torch.float64)
    data = (b.t, b.psi, b.f, b.w, b.sigma, b.mask)
    _, F = evaluate.robust_periodogram(data, P)

    # reported sigma 3x too small: the raw dchi2 would go up 9x, F stays put
    _, F3 = evaluate.robust_periodogram((b.t, b.psi, b.f, b.w, b.sigma / 3, b.mask), P)
    assert torch.allclose(F, F3, rtol=1e-6)

    # three 20-sigma outliers per star
    first3 = torch.zeros_like(b.mask)
    for i in range(len(b.mask)):
        first3[i, torch.nonzero(b.mask[i]).squeeze(1)[:3]] = True
    w = b.w + 20 * b.sigma * first3
    raw0 = periodogram.periodogram(periodogram.Projector(*data), P).max(-1).values
    raw = periodogram.periodogram(periodogram.Projector(b.t, b.psi, b.f, w, b.sigma, b.mask), P).max(-1).values
    _, Fo = evaluate.robust_periodogram((b.t, b.psi, b.f, w, b.sigma, b.mask), P)
    assert raw.median() > 10 * raw0.median()
    assert Fo.median() < 1.5 * F.median()
