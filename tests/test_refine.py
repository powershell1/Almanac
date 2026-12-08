import math

import pytest
import torch

from almanac import features, network, refine, simulate
from almanac.scanlaw import ScanBank


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    bank = ScanBank.from_nsl(nside=2, seed=0).to_torch()
    fz = features.Featurizer(features.FeatureConfig(n_bins=64, oversample=1.0, clean=True, clean_after_orbit=True))
    cfg = network.ModelConfig(d_model=32, n_layers=1, n_heads=2, pgram_bins=64, ctx_dim=32, flow_transforms=2,
                              flow_hidden=32, flow_bins=4, vm_components=2, n_global=features.N_GLOBAL + 2)
    return bank, fz, network.OrbitNet(cfg).eval()


def test_host_mass_inverts_the_simulator(setup):
    bank = setup[0]
    b = simulate.simulate(500, bank, generator=torch.Generator().manual_seed(1))
    m = refine.host_mass(b.meta["G"], b.meta["parallax"])
    inside = (b.meta["host_mass"] > 0.11) & (b.meta["host_mass"] < 1.39)
    assert ((m / b.meta["host_mass"] - 1).abs()[inside] < 0.02).all()


def test_refine_fixes_an_untrained_network(setup):
    """An untrained network is a bad proposal; the periodogram peaks and the weights still find the orbit."""
    bank, fz, model = setup
    g = torch.Generator().manual_seed(3)
    b = simulate.simulate(3000, bank, noise=simulate.NoiseConfig(weights=(1.0, 0, 0, 0)), generator=g)
    ok = b.has_companion & (b.log10_period < math.log10(300.0)) & (b.ecc < 0.6)
    i = int(torch.argmax(torch.where(ok, b.meta["a0_mas"] / b.sigma[:, 0], torch.zeros_like(b.ecc))))
    nulls = torch.nonzero(~b.has_companion).squeeze(1)[:8]
    sel = torch.cat([torch.tensor([i]), nulls])
    data = tuple(x[sel] for x in (b.t, b.psi, b.f, b.w, b.sigma, b.mask))
    r = refine.refine(model, fz(*data), data, b.meta["G"][sel], n_round=1500, n_out=500,
                      gen=torch.Generator().manual_seed(4))
    med = r["log10_period"][0].median()
    assert abs(10 ** (med - b.log10_period[i]) - 1) < 0.02
    assert r["ess"][0] > 50
    assert r["log_bf"][0] > 5  # with the noise scale free, "no companion, more noise" soaks up some of it
    # no companion: the evidence should mostly say so
    assert (r["log_bf"][1:] < 0).float().mean() >= 0.75
