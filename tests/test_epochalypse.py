import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from almanac import epochalypse, simulate
from almanac.orbit import DAYS_PER_YEAR, DR4_REF_JD
from almanac.scanlaw import ScanBank


@pytest.fixture(scope="module")
def fake_catalog(tmp_path_factory):
    """Our own sims written out in the Epochalypse schema."""
    root = tmp_path_factory.mktemp("epochalypse")
    bank = ScanBank.from_nsl(nside=2, seed=0).to_torch()
    b = simulate.simulate(12, bank, prior=simulate.PriorConfig(p_companion=1.0), generator=torch.Generator().manual_seed(0),
                          dtype=torch.float64)
    rows, truth = [], []
    for i in range(12):
        sid = f"1_companion_{1000 + i}"
        m = b.mask[i]
        rows.append(pd.DataFrame(dict(
            system_id=sid, obs_time_tcb=b.t[i][m].numpy() * DAYS_PER_YEAR + DR4_REF_JD,
            centroid_pos_al=b.w[i][m].numpy(), centroid_pos_error_al=b.sigma[i][m].numpy(),
            parallax_factor_al=b.f[i][m].numpy(), scan_pos_angle=b.psi[i][m].numpy())).iloc[::-1])
        truth.append(dict(system_id=sid, n_planets=1, period_1=10 ** b.log10_period[i].item() / DAYS_PER_YEAR,
                          ecc_1=b.ecc[i].item(), M_anom_1=math.degrees(-b.phi_p[i].item()) % 360.0,
                          snr_total_1=float(i), mass_st_msun=b.meta["host_mass"][i].item()))
    d = root / "data" / "simulated_astrometry" / "1_companion"
    d.mkdir(parents=True)
    pd.concat(rows[:6]).to_parquet(d / "epochs_rank00000_of_00002.parquet")
    pd.concat(rows[6:]).to_parquet(d / "epochs_rank00001_of_00002.parquet")
    # their shard folders also hold per-rank truths, which share system_id and must not be read as epochs
    pd.DataFrame(truth[:6]).to_parquet(d / "truths_rank00000_of_00002.parquet")
    pd.DataFrame(truth).to_parquet(root / "data" / "injected_solutions_1_companion.parquet")
    # a companion-free population built from the same cadences
    d0 = root / "data" / "simulated_astrometry" / "0_companion"
    d0.mkdir(parents=True)
    zero = pd.concat(rows).assign(system_id=lambda x: x["system_id"].str.replace("1_companion", "0_companion"))
    zero.to_parquet(d0 / "epochs_rank00000_of_00001.parquet")
    pd.DataFrame(dict(system_id=zero["system_id"].unique(), n_planets=0)).to_parquet(d0 / "truths_rank00000_of_00001.parquet")
    pd.DataFrame(dict(system_id=zero["system_id"].unique(), n_planets=0)).to_parquet(
        root / "data" / "injected_solutions_0_companion.parquet")
    (root / "periodograms").mkdir()
    (root / "periodograms" / "calibration.json").write_text(json.dumps(
        dict(target_fp=0.01, n_null_systems=1000, thr_orbit=88.4, realized_fp_peak=0.005)))
    return root, b


def test_round_trip(fake_catalog):
    root, b = fake_catalog
    tr = epochalypse.truths(root / "data" / "injected_solutions_1_companion.parquet")
    files = epochalypse.epoch_files(root, "1_companion")
    assert [f.name for f in files] == ["epochs_rank00000_of_00002.parquet", "epochs_rank00001_of_00002.parquet"]
    ids = list(tr["system_id"][::-1])  # any order we like
    ep = epochalypse.load_epochs(files, system_ids=ids)
    t, psi, f, w, sigma, mask = epochalypse.to_batch(ep, ids, dtype=torch.float64)
    for j, sid in enumerate(ids):
        i = int(sid.split("_")[-1]) - 1000
        assert torch.allclose(w[j][mask[j]], b.w[i][b.mask[i]])
        assert torch.allclose(t[j][mask[j]], b.t[i][b.mask[i]], atol=1e-9)
    # cutting batches from one indexed table gives the same tensors, in any order and subset
    table = epochalypse.Epochs(ep)
    for a, c in zip(table.batch(ids[3:7], dtype=torch.float64), epochalypse.to_batch(ep, ids[3:7], dtype=torch.float64)):
        assert torch.equal(a, c)
    logp, e, phi = epochalypse.orbit_truth(tr)
    assert np.allclose(logp, b.log10_period.numpy())
    assert np.allclose(np.cos(phi - b.phi_p.numpy()), 1.0)


def test_high_snr_rule(fake_catalog):
    root, _ = fake_catalog
    tr = epochalypse.truths(root / "data" / "injected_solutions_1_companion.parquet")
    assert epochalypse.high_snr(tr).sum() == 7  # snr_total 5..11


def test_healpix_from_source_id():
    # level-12 nested index sits in the top bits of the source_id
    sid = np.array([5484066448309985152, 4472832130942575872])
    assert (epochalypse.healpix_region(sid, 12) == sid // 2**35).all()
    assert (epochalypse.healpix_region(sid, 0) < 12).all()


def test_evaluate_runs_on_epochalypse_layout(fake_catalog, tmp_path):
    from almanac import evaluate, network, train

    root, _ = fake_catalog
    cfg = train.TrainConfig()
    cfg.model = network.ModelConfig(d_model=16, n_layers=1, n_heads=2, pgram_bins=32, ctx_dim=16, flow_transforms=1,
                                    flow_hidden=16, flow_bins=4, vm_components=2)
    cfg.features.n_bins = 32
    cfg.features.oversample = 1.0
    model = network.OrbitNet(cfg.model)
    opt = torch.optim.AdamW(model.parameters())
    train.save(tmp_path / "m.pt", model, opt, 0, cfg)
    out = evaluate.run_epochalypse(tmp_path / "m.pt", root, "configs/killtest.toml", n_companion=12, n_none=4,
                                   n_draws=20, device="cpu", chunk=5)
    assert out["n_companion"] == 12 and out["n_none"] == 4
    assert 0.0 <= out["killtest"]["coverage"][0.95] <= 1.0
    # robust score: threshold calibrated on the companion-free systems not in the test draw
    assert out["localized_rule"]["source"] == "epochalypse 0_companion"
    assert out["localized_rule"]["n_null"] == 12 - 4

    # raw dchi2: their published threshold
    raw = tmp_path / "raw.toml"
    raw.write_text(open("configs/killtest.toml").read().replace('statistic = "robust_f"', 'statistic = "dchi2"'))
    out = evaluate.run_epochalypse(tmp_path / "m.pt", root, raw, n_companion=4, n_none=4, n_draws=20, device="cpu",
                                   chunk=5)
    assert out["localized_rule"]["source"] == "epochalypse calibration.json"
    assert out["localized_rule"]["threshold"] == 88.4

    # refined: companions importance-sampled, host mass from their table
    out = evaluate.run_epochalypse(tmp_path / "m.pt", root, "configs/v4_registration.toml", n_companion=3, n_none=2,
                                   n_draws=50, device="cpu", chunk=5, refine_opts=dict(n_round=300, k=8))
    assert out["refine"]["ess_median"] > 1 and "coverage_0.5" in out["checks"]


def test_localized_topup_keeps_main_draw_separate(fake_catalog, tmp_path, monkeypatch):
    """Top-up systems count for the localized class only, never for overall coverage or timing."""
    from almanac import evaluate, network, train

    def everything_localized(dchi2, periods, **kw):
        return torch.ones(dchi2.shape[0], dtype=torch.bool, device=dchi2.device), periods[dchi2.argmax(-1)]

    monkeypatch.setattr(evaluate, "localized_mask", everything_localized)
    root, _ = fake_catalog
    cfg = train.TrainConfig()
    cfg.model = network.ModelConfig(d_model=16, n_layers=1, n_heads=2, pgram_bins=32, ctx_dim=16, flow_transforms=1,
                                    flow_hidden=16, flow_bins=4, vm_components=2)
    cfg.features.n_bins = 32
    cfg.features.oversample = 1.0
    model = network.OrbitNet(cfg.model)
    train.save(tmp_path / "m.pt", model, torch.optim.AdamW(model.parameters()), 0, cfg)
    out = evaluate.run_epochalypse(tmp_path / "m.pt", root, "configs/killtest.toml", n_companion=4, n_none=2,
                                   n_draws=20, device="cpu", chunk=3, n_localized=7)
    assert out["n_companion"] == 4 and out["killtest"]["n"] == 4
    assert out["localized"]["n"] == 7 and out["localized"]["n_topup"] == 3
    assert "coverage_localized_0.68" in out["checks"]

    hi = evaluate.run_epochalypse(tmp_path / "m.pt", root, "configs/killtest.toml", subset="high_snr", n_companion=4,
                                  n_none=2, n_draws=20, device="cpu", chunk=3, n_localized=7)
    assert hi["localized"]["n_topup"] == 0 and hi["coverage_judged"] is False
    assert not any(k.startswith("coverage") for k in hi["checks"])


def test_extract_gives_the_same_run(fake_catalog, tmp_path, monkeypatch):
    """A run on the cut-down catalog draws and scores exactly what it would on the full one."""
    import importlib.util
    import sys

    from almanac import evaluate, network, train

    root, _ = fake_catalog
    spec = importlib.util.spec_from_file_location("extract_epochalypse", "scripts/extract_epochalypse.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    th = tmp_path / "th.toml"   # small null sample and pool, so the cut catalog really leaves systems out
    th.write_text(open("configs/killtest.toml").read()
                  .replace("fap_null_systems = 200000", "fap_null_systems = 3")
                  .replace("epochalypse_localized_pool_max = 400000", "epochalypse_localized_pool_max = 3"))
    out = tmp_path / "cut"
    monkeypatch.setattr(sys, "argv", ["x", str(root), str(out), "--thresholds", str(th), "--seeds", "0", "1",
                                      "--n-companion", "4", "--n-none", "2", "--threads", "2"])
    ex.main()
    info = json.loads((out / "extract.json").read_text())
    assert info["0_companion"]["found"] < 12 and info["1_companion"]["found"] < 12

    cfg = train.TrainConfig()
    cfg.model = network.ModelConfig(d_model=16, n_layers=1, n_heads=2, pgram_bins=32, ctx_dim=16, flow_transforms=1,
                                    flow_hidden=16, flow_bins=4, vm_components=2)
    cfg.features.n_bins = 32
    cfg.features.oversample = 1.0
    train.save(tmp_path / "m.pt", network.OrbitNet(cfg.model), torch.optim.AdamW(network.OrbitNet(cfg.model).parameters()), 0, cfg)

    def everything_localized(dchi2, periods, **kw):
        return torch.ones(dchi2.shape[0], dtype=torch.bool, device=dchi2.device), periods[dchi2.argmax(-1)]

    monkeypatch.setattr(evaluate, "localized_mask", everything_localized)
    kw = dict(n_companion=4, n_none=2, n_draws=20, device="cpu", chunk=3, n_localized=7, seed=1)
    seen = []
    add = evaluate.Scorer.add

    def spy(self, data, has, true_logp, *rest, **k):
        seen[-1].append((tuple(data[0].shape), data[3][data[5]].sum().item(), true_logp.tolist()))
        return add(self, data, has, true_logp, *rest, **k)

    monkeypatch.setattr(evaluate.Scorer, "add", spy)
    runs = []
    for r in (root, out):
        seen.append([])
        runs.append(evaluate.run_epochalypse(tmp_path / "m.pt", r, th, **kw))
    full, cut = runs
    # same systems, same epochs, same order (posterior draws aren't seeded, so they aren't compared)
    assert seen[0] == seen[1] and len(seen[0]) > 0
    assert full["localized_rule"] == cut["localized_rule"] and full["localized_rule"]["n_null"] == 3
    for k in ("n", "n_topup", "periodogram_within_20pct"):
        assert full["localized"][k] == cut["localized"][k]
    assert (full["n_companion"], full["n_none"]) == (cut["n_companion"], cut["n_none"]) == (4, 2)
