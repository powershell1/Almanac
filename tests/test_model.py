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
