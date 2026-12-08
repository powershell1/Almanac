import math

import pytest
import torch

from almanac import features, network, posterior, simulate
from almanac.scanlaw import ScanBank


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    bank = ScanBank.from_nsl(nside=2, seed=0).to_torch()
    g = torch.Generator().manual_seed(0)
    b = simulate.simulate(24, bank, generator=g)
    fz = features.Featurizer(features.FeatureConfig(n_bins=64, oversample=1.0))
    feats = fz(b.t, b.psi, b.f, b.w, b.sigma, b.mask)
    cfg = network.ModelConfig(d_model=32, n_layers=1, n_heads=2, pgram_bins=64, ctx_dim=32, flow_transforms=2,
                              flow_hidden=32, flow_bins=4, vm_components=2)
    return b, feats, network.OrbitNet(cfg).eval()


def test_simulated_batch_is_sane(setup):
    b, feats, _ = setup
    assert torch.isfinite(b.w).all() and (b.w[~b.mask] == 0).all()
    assert (b.beta[~b.has_companion, 5:] == 0).all()
    for v in feats.values():
        if v.dtype != torch.bool:
            assert torch.isfinite(v).all()


def test_padding_does_not_change_the_answer(setup):
    b, feats, model = setup
    padded = {k: v for k, v in feats.items()}
    extra = 17
    padded["tokens"] = torch.nn.functional.pad(feats["tokens"], (0, 0, 0, extra))
    padded["mask"] = torch.nn.functional.pad(feats["mask"], (0, extra))
    with torch.no_grad():
        a = model.context(feats)
        c = model.context(padded)
    assert torch.allclose(a, c, atol=1e-5)


def test_loss_and_sampling(setup):
    b, feats, model = setup
    loss, parts = model.loss(feats, b.has_companion, b.log10_period, b.ecc, b.phi_p)
    assert torch.isfinite(loss)
    s = model.sample(feats, 50)
    assert s["log10_period"].shape == (24, 50)
    assert ((s["ecc"] > 0) & (s["ecc"] < 1)).all()
    assert ((s["phi_p"] >= 0) & (s["phi_p"] < 2 * math.pi)).all()
    lp = model.log_prob(feats, s["log10_period"], s["ecc"], s["phi_p"])
    assert torch.isfinite(lp).all()


def test_full_posterior_has_twelve_parameters(setup):
    b, feats, model = setup
    data = (b.t, b.psi, b.f, b.w, b.sigma, b.mask)
    out = posterior.posterior(model, {k: v[:3] for k, v in feats.items()}, tuple(x[:3] for x in data), n_samples=20)
    assert out["beta"].shape == (3, 20, 9)
    assert torch.isfinite(out["a0_mas"]).all()


def test_cleaned_features_drop_outliers_and_ignore_sigma_scale():
    bank = ScanBank.from_nsl(nside=2, seed=0).to_torch()
    nominal = simulate.NoiseConfig(weights=(1.0, 0.0, 0.0, 0.0))
    # float64: in float32 the single-star fit of ~100 mas positions leaves ~1e-3 sigma of rounding in the residuals
    b = simulate.simulate(16, bank, noise=nominal, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    fz = features.Featurizer(features.FeatureConfig(n_bins=64, oversample=1.0, clean=True), dtype=torch.float64)
    first = torch.zeros_like(b.mask)
    first[torch.arange(16), b.mask.float().argmax(-1)] = True  # each star's first real transit
    w = b.w + 30 * b.sigma * first
    out = fz(b.t, b.psi, b.f, w, b.sigma, b.mask)
    assert out["globals"].shape[-1] == features.n_global(fz.cfg) == 12
    assert not (out["mask"] & first).any()  # the 30-sigma point is gone
    assert (out["globals"][:, 11] > 0).all()

    # reported sigma 3x too small: after cleaning only the robust-scale global notices
    out3 = fz(b.t, b.psi, b.f, w, b.sigma / 3, b.mask)
    assert torch.equal(out["mask"], out3["mask"])
    for k in ("tokens", "pgram", "sigma"):
        assert torch.allclose(out[k], out3[k], rtol=1e-6, atol=1e-8), k
    same = [i for i in range(12) if i != 10]
    assert torch.allclose(out["globals"][:, same], out3["globals"][:, same], rtol=1e-6, atol=1e-8)
    assert torch.allclose(out3["globals"][:, 10] - out["globals"][:, 10], torch.full((16,), math.log10(3.0),
                                                                                      dtype=torch.float64))


def test_clean_model_round_trip_and_posterior(tmp_path):
    from almanac import train

    cfg = train.TrainConfig()
    cfg.features = features.FeatureConfig(n_bins=64, oversample=1.0, clean=True)
    cfg.model = network.ModelConfig(d_model=32, n_layers=1, n_heads=2, pgram_bins=64, ctx_dim=32, flow_transforms=2,
                                    flow_hidden=32, flow_bins=4, vm_components=2)
    model = train.build_model(cfg, "cpu").eval()
    assert cfg.model.n_global == 12
    train.save(tmp_path / "m.pt", model, torch.optim.AdamW(model.parameters()), 0, cfg)
    loaded, cfg2, _ = train.load_model(tmp_path / "m.pt")
    assert cfg2.features.clean and cfg2.model.n_global == 12

    bank = ScanBank.from_nsl(nside=2, seed=0).to_torch()
    b = simulate.simulate(6, bank, generator=torch.Generator().manual_seed(4))
    data = (b.t, b.psi, b.f, b.w, b.sigma, b.mask)
    feats = features.Featurizer(cfg2.features)(*data)
    with torch.no_grad():
        assert torch.allclose(model.context(feats), loaded.context(feats))
    post = posterior.posterior(loaded, feats, data, n_samples=8)
    assert post["beta"].shape == (6, 8, 9) and torch.isfinite(post["beta"]).all()


def test_noise_scale_ignores_a_strong_orbit():
    """On exactly-Gaussian noise the right scale is 1. The single-star residuals call a strong orbit noise."""
    import math

    from almanac import periodogram
    from almanac.orbit import DR4_BASELINE_DAYS

    bank = ScanBank.from_nsl(nside=2, seed=0).to_torch()
    g = torch.Generator().manual_seed(5)
    b = simulate.simulate(12000, bank, noise=simulate.NoiseConfig(weights=(1.0, 0, 0, 0)), generator=g)
    snr = b.meta["a0_mas"] / b.sigma[:, 0]
    sel = torch.nonzero(b.has_companion & (b.log10_period < math.log10(0.7 * DR4_BASELINE_DAYS))
                        & (snr > 3) & (b.ecc < 0.5)).squeeze(1)[:30]
    data = [x[sel] for x in (b.t, b.psi, b.f, b.w, b.sigma, b.mask)]
    _, _, s_old, _ = features.clean_inputs(*data)
    periods = periodogram.search_grid(oversample=3.0, dtype=torch.float32)
    _, keep, s_new, _, d = features.clean_after_orbit(*data, periods)
    assert len(sel) >= 20
    assert float(s_old.median()) > 1.5
    assert abs(float(s_new.median()) - 1) < 0.15
    assert bool(keep.sum(-1).eq(data[5].sum(-1)).float().mean() > 0.9)
    # with no companion it's the old cleaning, except where noise alone makes a peak with F >= 8 (~8%)
    b0 = simulate.simulate(200, bank, prior=simulate.PriorConfig(p_companion=0.0), generator=g)
    data0 = [x for x in (b0.t, b0.psi, b0.f, b0.w, b0.sigma, b0.mask)]
    _, _, s0, _ = features.clean_inputs(*data0)
    _, _, s1, _, _ = features.clean_after_orbit(*data0, periods)
    assert (s0 == s1).float().mean() > 0.85
