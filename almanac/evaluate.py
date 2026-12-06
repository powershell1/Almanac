"""Kill-test evaluation on held-out simulations.

    python -m almanac.evaluate --ckpt runs/kt1/best.pt --thresholds configs/killtest.toml --out runs/kt1/eval.json

Test systems come from sky regions the model never trained on. Speed is wall
time for features + flow draws + exact linear draws, batched, on whatever
device this runs on.
"""

from __future__ import annotations

import argparse
import json
import math
import time

from pathlib import Path

import numpy as np
import torch

from . import calibration, periodogram, posterior
from .features import Featurizer
from .orbit import DR4_BASELINE_DAYS
from .train import Simulator, load_model

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def localized_mask(dchi2, periods, dchi2_min=50.0, max_period_over_baseline=1.0, rival_window=0.05,
                   rival_margin=10.0):
    """Our stand-in for "the periodogram localized the period"."""
    best, idx = dchi2.max(-1)
    p_best = periods[idx]
    far = (periods.unsqueeze(0) / p_best.unsqueeze(1) - 1).abs() > rival_window
    rival = torch.where(far, dchi2, torch.full_like(dchi2, -math.inf)).max(-1).values
    ok = (best >= dchi2_min) & (p_best <= max_period_over_baseline * DR4_BASELINE_DAYS) & (best - rival >= rival_margin)
    return ok, p_best


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


class Scorer:
    """Posterior draws + periodogram baseline for batches of stars, collected for a report."""

    def __init__(self, model, featurize, loc_cfg, n_draws, device, seed):
        self.model, self.featurize, self.loc_cfg, self.n_draws = model, featurize, loc_cfg, n_draws
        self.device = device
        self.periods = periodogram.search_grid(oversample=5.0, dtype=torch.float32, device=device)
        self.gen = torch.Generator(device=device).manual_seed(20_000 + seed)
        self.keep = {k: [] for k in ("logp", "e", "phi", "true_logp", "true_e", "true_phi", "has", "p_comp",
                                     "localized", "p_best", "snr", "topup")}
        self.seconds, self.n = 0.0, 0

    @torch.no_grad()
    def localized(self, data):
        d = periodogram.periodogram(periodogram.Projector(*data), self.periods).clamp_min(0)
        return localized_mask(d, self.periods, **self.loc_cfg)

    def n_localized(self):
        if not self.keep["has"]:
            return 0
        return int((torch.cat(self.keep["has"]) & torch.cat(self.keep["localized"])).sum())

    @torch.no_grad()
    def add(self, data, has, true_logp, true_e, true_phi, snr, topup=False, loc=None):
        """topup=True: extra localized systems, used only for the localized-class numbers."""
        _sync(self.device)
        t0 = time.time()
        feats = self.featurize(*data)
        post = posterior.posterior(self.model, feats, data, n_samples=self.n_draws, generator=self.gen, linear_chunk=16)
        _sync(self.device)
        n = data[0].shape[0]
        if not topup:
            self.seconds += time.time() - t0
            self.n += n
        loc, p_best = self.localized(data) if loc is None else loc
        for key, v in (("logp", post["log10_period"]), ("e", post["ecc"]), ("phi", post["phi_p"]),
                       ("true_logp", true_logp), ("true_e", true_e), ("true_phi", true_phi), ("has", has),
                       ("p_comp", post["p_companion"]), ("localized", loc), ("p_best", p_best), ("snr", snr),
                       ("topup", torch.full((n,), topup))):
            v = torch.as_tensor(v)
            self.keep[key].append(v.cpu() if v.dtype == torch.bool else v.float().cpu())

    def report(self, th, extra=None, judge_coverage=True):
        """judge_coverage=False for truth-selected test sets: coverage is reported, not judged."""
        allk = {name: torch.cat(v) for name, v in self.keep.items()}
        loc_all = allk["has"] & allk["localized"]
        L = {name: v[loc_all] for name, v in allk.items()}
        k = {name: v[~allk["topup"]] for name, v in allk.items()}
        has = k["has"]
        comp = {name: v[has] for name, v in k.items()}
        out = dict(n_companion=int(has.sum()), n_none=int((~has).sum()), n_draws=self.n_draws,
                   device=str(self.device), seconds_per_source=self.seconds / max(self.n, 1), **(extra or {}))
        out["killtest"] = calibration.killtest_metrics(comp["logp"], comp["true_logp"], comp["localized"])
        out["coverage_all_params"] = calibration.orbit_summary(comp["logp"], comp["e"], comp["phi"],
                                                               comp["true_logp"], comp["true_e"], comp["true_phi"])
        for name, m in (("snr_gt_10", comp["snr"] > 10), ("snr_lt_3", comp["snr"] < 3)):
            if m.any():
                out[f"coverage_{name}"] = calibration.central_coverage(comp["logp"][m], comp["true_logp"][m])
        if (~has).any():
            out["false_positive_rate_p50"] = (k["p_comp"][~has] > 0.5).float().mean().item()
        if (comp["snr"] > 10).any():
            out["detection_rate_p50_snr_gt_10"] = (comp["p_comp"][comp["snr"] > 10] > 0.5).float().mean().item()

        # localized class: the main draw's localized companions plus the top-up, same population
        lc = dict(n=int(loc_all.sum()), n_topup=int((loc_all & allk["topup"]).sum()))
        if lc["n"]:
            med = L["logp"].median(-1).values
            lc["period_within_20pct"] = ((10 ** (med - L["true_logp"]) - 1).abs() < 0.2).float().mean().item()
            lc["periodogram_within_20pct"] = ((L["p_best"] / 10 ** L["true_logp"] - 1).abs() < 0.2).float().mean().item()
            lc["coverage"] = calibration.central_coverage(L["logp"], L["true_logp"])
            lc["coverage_all_params"] = calibration.orbit_summary(L["logp"], L["e"], L["phi"], L["true_logp"],
                                                                  L["true_e"], L["true_phi"])
        out["localized"] = lc
        if "periodogram_within_20pct" in lc:   # kept under the old names too
            out["periodogram_within_20pct_localized"] = lc["periodogram_within_20pct"]
            out["killtest"]["period_within_20pct_localized_main_draw_only"] = out["killtest"]["period_within_20pct_localized"]
            out["killtest"]["period_within_20pct_localized"] = lc["period_within_20pct"]
            out["killtest"]["n_localized"] = lc["n"]

        c = th["continue_if"]
        kt = out["killtest"]
        checks = {}
        if judge_coverage:
            for lv in c["coverage_levels"]:
                checks[f"coverage_{lv}"] = abs(kt["coverage"][lv] - lv) <= c["coverage_max_abs_error"]
                if "coverage_localized_max_abs_error" in c and "coverage" in lc:
                    checks[f"coverage_localized_{lv}"] = abs(lc["coverage"][lv] - lv) <= c["coverage_localized_max_abs_error"]
            if "beyond_baseline_coverage_95" in kt:
                checks["beyond_baseline"] = kt["beyond_baseline_coverage_95"] >= c["beyond_baseline_coverage_95_min"]
        else:
            out["coverage_judged"] = False
        checks["period_within_20pct_localized"] = (
            kt["period_within_20pct_localized"] >= c["period_within_20pct_localized_min"])
        checks["speed"] = out["seconds_per_source"] <= c["seconds_per_source_max"]
        out["checks"] = checks
        out["continue"] = all(checks.values())
        if "periodogram_within_20pct_localized" in out:
            deficit = out["periodogram_within_20pct_localized"] - kt["period_within_20pct_localized"]
            out["abandon_localized_deficit"] = deficit > th["abandon_if"]["localized_deficit_vs_periodogram"]
        return out


def _setup(ckpt, thresholds, device):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg, _ = load_model(ckpt, device)
    th = tomllib.load(open(thresholds, "rb"))
    return device, model, cfg, th


def _test_set(th, key, override):
    return th["test_sets"].get(key, 0) if override is None else override


@torch.no_grad()
def run(ckpt, thresholds, n_companion=10000, n_none=10000, n_draws=1000, seed=0, device=None, chunk=256,
        n_localized=None, localized_pool_max=None):
    """Held-out sky regions of our own simulator.

    After the main draw, more companions come from the same held-out prior
    until the localized class has n_localized members (or the pool runs out).
    """
    device, model, cfg, th = _setup(ckpt, thresholds, device)
    sim = Simulator(cfg, device)
    scorer = Scorer(model, sim.featurize, th["localized_class"], n_draws, device, seed)
    gen = torch.Generator(device=device).manual_seed(10_000 + seed)
    got_comp = got_none = 0
    while got_comp < n_companion or got_none < n_none:
        b = sim.batch(chunk, gen, split="val")
        ic = torch.nonzero(b.has_companion).squeeze(1)[: n_companion - got_comp]
        inn = torch.nonzero(~b.has_companion).squeeze(1)[: n_none - got_none]
        sel = torch.cat([ic, inn])
        if sel.numel() == 0:
            continue
        data = tuple(x[sel] for x in (b.t, b.psi, b.f, b.w, b.sigma, b.mask))
        snr = b.meta["a0_mas"][sel] / b.sigma[sel, 0] * b.mask[sel].sum(1).float().sqrt()
        scorer.add(data, b.has_companion[sel], b.log10_period[sel], b.ecc[sel], b.phi_p[sel], snr)
        got_comp += len(ic)
        got_none += len(inn)
    want = _test_set(th, "own_sims_localized_min", n_localized)
    pool_max = _test_set(th, "own_sims_localized_pool_max", localized_pool_max)
    have, drawn = scorer.n_localized(), 0
    while have < want and drawn < pool_max:
        b = sim.batch(4 * chunk, gen, split="val")
        ic = torch.nonzero(b.has_companion).squeeze(1)
        drawn += len(ic)
        data = tuple(x[ic] for x in (b.t, b.psi, b.f, b.w, b.sigma, b.mask))
        loc, p_best = scorer.localized(data)
        keep = torch.nonzero(loc).squeeze(1)[: want - have]
        if keep.numel() == 0:
            continue
        sel = ic[keep]
        snr = b.meta["a0_mas"][sel] / b.sigma[sel, 0] * b.mask[sel].sum(1).float().sqrt()
        scorer.add(tuple(x[keep] for x in data), b.has_companion[sel], b.log10_period[sel], b.ecc[sel],
                   b.phi_p[sel], snr, topup=True, loc=(loc[keep], p_best[keep]))
        have += len(keep)
    return scorer.report(th, dict(test_set="own_sims_heldout_sky", localized_topup_pool=drawn))


@torch.no_grad()
def run_epochalypse(ckpt, root, thresholds, subset="random", n_companion=10000, n_none=10000, n_draws=1000,
                    seed=0, device=None, chunk=256, n_localized=None, localized_pool_max=None):
    """Epochalypse one-companion systems (random or high-SNR) plus companion-free ones.

    With subset="random" the localized class is topped up from more random
    one-companion systems. The high-SNR set is chosen on the truth, so its
    coverage is reported but not judged, and it gets no top-up.
    """
    from . import epochalypse as ep

    device, model, cfg, th = _setup(ckpt, thresholds, device)
    featurize = Featurizer(cfg.features, device=device)
    scorer = Scorer(model, featurize, th["localized_class"], n_draws, device, seed)
    rng = np.random.default_rng(seed)
    t1 = ep.truths(Path(root, "data", "injected_solutions_1_companion.parquet"))
    if subset == "high_snr":
        t1 = t1[ep.high_snr(t1)]
    order = rng.permutation(len(t1))
    pool = t1.iloc[order[n_companion:]]
    t1 = t1.iloc[order[:n_companion]]
    t0 = ep.truths(Path(root, "data", "injected_solutions_0_companion.parquet"), columns=["system_id"])
    t0 = t0.iloc[rng.permutation(len(t0))[:n_none]]
    for pop, tab in (("1_companion", t1), ("0_companion", t0)):
        if len(tab) == 0:
            continue
        epochs = ep.load_epochs(ep.epoch_files(root, pop), system_ids=set(tab["system_id"]))
        present = set(epochs["system_id"].unique())
        tab = tab[tab["system_id"].isin(present)]
        if pop == "1_companion":
            logp, e, phi = ep.orbit_truth(tab)
            snr = tab["snr_total_1"].to_numpy(dtype=float).copy()
        else:
            logp = e = phi = snr = np.zeros(len(tab))
        ids = list(tab["system_id"])
        for i in range(0, len(ids), chunk):
            data = ep.to_batch(epochs, ids[i : i + chunk], device=device)
            n = data[0].shape[0]
            has = torch.full((n,), pop == "1_companion")
            sl = slice(i, i + n)
            scorer.add(data, has, torch.as_tensor(logp[sl]), torch.as_tensor(e[sl]), torch.as_tensor(phi[sl]),
                       torch.as_tensor(snr[sl]))

    want = _test_set(th, "epochalypse_localized_min", n_localized) if subset == "random" else 0
    pool_max = _test_set(th, "epochalypse_localized_pool_max", localized_pool_max)
    have, drawn = scorer.n_localized(), 0
    files = ep.epoch_files(root, "1_companion")
    step = 20 * chunk
    while have < want and drawn < min(pool_max, len(pool)):
        tab = pool.iloc[drawn : drawn + min(step, pool_max - drawn)]
        drawn += len(tab)
        epochs = ep.load_epochs(files, system_ids=set(tab["system_id"]))
        tab = tab[tab["system_id"].isin(set(epochs["system_id"].unique()))]
        ids = list(tab["system_id"])
        logp, e, phi = ep.orbit_truth(tab)
        snr = tab["snr_total_1"].to_numpy(dtype=float).copy()
        for i in range(0, len(ids), chunk):
            if have >= want:
                break
            data = ep.to_batch(epochs, ids[i : i + chunk], device=device)
            loc, p_best = scorer.localized(data)
            keep = torch.nonzero(loc).squeeze(1)[: want - have]
            if keep.numel() == 0:
                continue
            j = (i + keep).cpu().numpy()
            scorer.add(tuple(x[keep] for x in data), torch.ones(len(j), dtype=torch.bool),
                       torch.as_tensor(logp[j]), torch.as_tensor(e[j]), torch.as_tensor(phi[j]),
                       torch.as_tensor(snr[j]), topup=True, loc=(loc[keep], p_best[keep]))
            have += len(j)
    return scorer.report(th, dict(test_set=f"epochalypse_{subset}", localized_topup_pool=drawn),
                         judge_coverage=subset != "high_snr")


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (bool, int, float, str)) or x is None:
        return x
    return float(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--thresholds", default="configs/killtest.toml")
    ap.add_argument("--out")
    ap.add_argument("--epochalypse", help="catalog root; omit to test on our own held-out sims")
    ap.add_argument("--subset", default="random", choices=["random", "high_snr"])
    ap.add_argument("--n-companion", type=int, default=10000)
    ap.add_argument("--n-none", type=int, default=10000)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-localized", type=int, help="localized-class size to top up to (default: thresholds file)")
    ap.add_argument("--localized-pool-max", type=int, help="most extra companions drawn while topping up")
    ap.add_argument("--device")
    a = ap.parse_args(argv)
    if a.epochalypse:
        res = run_epochalypse(a.ckpt, a.epochalypse, a.thresholds, a.subset, a.n_companion, a.n_none, a.draws,
                              a.seed, a.device, n_localized=a.n_localized, localized_pool_max=a.localized_pool_max)
    else:
        res = run(a.ckpt, a.thresholds, a.n_companion, a.n_none, a.draws, a.seed, a.device,
                  n_localized=a.n_localized, localized_pool_max=a.localized_pool_max)
    txt = json.dumps(_jsonable(res), indent=1)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
