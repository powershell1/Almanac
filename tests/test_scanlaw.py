import numpy as np
import pytest
import torch

from almanac import scanlaw
from almanac.orbit import DR4_END_JD, DR4_START_JD


def test_observer_is_about_one_au_out():
    jd = np.linspace(DR4_START_JD, DR4_END_JD, 500)
    r = np.linalg.norm(scanlaw.observer_position(jd), axis=-1)
    assert r.min() > 0.98 * 1.01 and r.max() < 1.02 * 1.01


def test_parallax_factor_sign():
    # star at RA 0, Dec 0 seen in June: the observer sits at -y (ecliptic), so the star shifts east
    jd_june = 2458290.5
    R = scanlaw.observer_position(jd_june)
    assert R[1] < -0.8
    f_east = scanlaw.parallax_factor(jd_june, 0.0, 0.0, np.pi / 2)  # scanning due east
    assert f_east > 0.8


@pytest.fixture(scope="module")
def bank():
    return scanlaw.ScanBank.from_nsl(nside=4, seed=0)


def test_nsl_cadence_looks_like_gaia(bank):
    c = bank.counts
    assert 30 <= np.median(c) <= 140
    assert c.min() >= 20
    # AL parallax factors can't exceed sin(45 deg) * ~1.03 au
    assert np.abs(bank.f).max() < 0.75
    gaps = np.concatenate([np.diff(bank.t[a:b]) * 365.25 for a, b in zip(bank.offsets[:-1], bank.offsets[1:])])
    # the 106.5 deg basic angle shows up as a 1.775 h gap between the two fields of view
    assert np.isclose(np.median(gaps[gaps < 0.1]), 106.5 / 360 * 0.25, atol=1e-3)


def test_save_load_and_draw(tmp_path, bank):
    path = tmp_path / "bank.npz"
    bank.save(path)
    again = scanlaw.ScanBank.load(path)
    assert np.array_equal(again.t, bank.t) and again.source == "nsl"
    tb = again.to_torch()
    t, psi, f, mask, rows = tb.draw(16, generator=torch.Generator().manual_seed(0))
    assert t.shape == mask.shape == (16, tb.max_len)
    n_valid = torch.as_tensor(bank.counts)[rows]
    assert (mask.sum(1) <= n_valid).all() and (mask.sum(1) >= 0.7 * n_valid).all()


def test_sky_split_is_disjoint(bank):
    train, test = bank.sky_split(test_frac=0.25, coarse_nside=2, seed=1)
    assert len(train) + len(test) == len(bank)
    assert not set(train.pixel) & set(test.pixel)
