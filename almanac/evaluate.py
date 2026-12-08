"""Kill-test evaluation on held-out simulations.

    python -m almanac.evaluate --ckpt runs/kt1/best.pt --thresholds configs/killtest.toml --out runs/kt1/eval.json

Test systems come from sky regions the model never trained on. Speed is wall
time for features + flow draws + exact linear draws, batched, on whatever
device this runs on.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
import warnings

from pathlib import Path

import numpy as np
import torch

from . import calibration, periodogram, posterior
from .features import Featurizer, clean_inputs
from .orbit import DR4_BASELINE_DAYS
from .train import Simulator, load_model

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


RULE_KEYS = ("max_period_over_baseline", "rival_window", "rival_margin")
NULL_SEED = 40_000   # one null sample for every checkpoint and eval seed, so they share a threshold


def localized_mask(dchi2, periods, threshold=50.0, max_period_over_baseline=1.0, rival_window=0.05,
                   rival_margin=10.0, score=None):
    """Our stand-in for "the periodogram localized the period".

    score: what the threshold applies to, one number per star (default: the best dchi2).
    """
    best, idx = dchi2.max(-1)
    p_best = periods[idx]
    far = (periods.unsqueeze(0) / p_best.unsqueeze(1) - 1).abs() > rival_window
    rival = torch.where(far, dchi2, torch.full_like(dchi2, -math.inf)).max(-1).values
    score = best if score is None else score
    ok = (score >= threshold) & (p_best <= max_period_over_baseline * DR4_BASELINE_DAYS) & (best - rival >= rival_margin)
    return ok, p_best


@torch.no_grad()
def robust_periodogram(data, periods, clip_sigma=5.0):
    """Periodogram after dropping outliers, plus a score for its best peak that ignores the sigma scale.

    z = whitened residuals of the single-star fit; s = 1.4826 median|z| is a
    robust sigma. Points with |z| > clip_sigma * s are dropped, sigma is scaled
    by s, and the periodogram is rerun. The best peak scores
    F = (dchi2 / 4) / (chi2 left after that orbit / (n_kept - 9)).
    """
    t, psi, f, w, sigma, mask = data
    sigma, keep, _, _ = clean_inputs(t, psi, f, w, sigma, mask, clip_sigma)
    pj = periodogram.Projector(t, psi, f, w, sigma, keep)
    d = periodogram.periodogram(pj, periods).clamp_min(0)
    best = d.max(-1).values
    n = keep.sum(-1).to(best.dtype)
    F = (best / 4) / ((pj.chi2_single - best).clamp_min(1e-9) / (n - 9).clamp_min(1))
    return d, F


def quantile_threshold(best, fap):
    """Score that a fraction fap of null systems reach, with a 95% order-statistic interval."""
    s = np.sort(np.asarray(best, dtype=np.float64))
    n = len(s)
    k = min(n - 1, int(math.ceil(n * (1 - fap))))
    half = 1.96 * math.sqrt(n * fap * (1 - fap))
    lo, hi = s[max(0, int(k - half))], s[min(n - 1, int(math.ceil(k + half)))]
    thr = float(s[k])
    return thr, (float(lo), float(hi)), float((s >= thr).mean())


def _log(msg):
    """Progress to stderr, so long catalog runs show where they are."""
    import sys

    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


class Scorer:
    """Posterior draws + periodogram baseline for batches of stars, collected for a report."""

    def __init__(self, model, featurize, loc_cfg, n_draws, device, seed, refine_opts=None):
        self.model, self.featurize, self.n_draws = model, featurize, n_draws
        # dict of almanac.refine.refine options: companions' draws get importance-sampled to the exact posterior
        self.refine_opts = refine_opts
        self.rule = {k: v for k, v in loc_cfg.items() if k in RULE_KEYS}
        # "dchi2": best raw dchi2 on the reported sigma; "robust_f": see robust_periodogram
        self.statistic = loc_cfg.get("statistic", "dchi2")
        self.clip_sigma = loc_cfg.get("clip_sigma", 5.0)
        # fixed in the original rule; otherwise set later from null systems or a calibration file
        self.threshold = loc_cfg.get("dchi2_min")
        self.device = device
        self.periods = periodogram.search_grid(oversample=5.0, dtype=torch.float32, device=device)
        self.gen = torch.Generator(device=device).manual_seed(20_000 + seed)
        self.keep = {k: [] for k in ("logp", "e", "phi", "true_logp", "true_e", "true_phi", "has", "p_comp",
                                     "localized", "p_best", "snr", "topup", "ess")}
        self.seconds, self.n = 0.0, 0

    @torch.no_grad()
    def dchi2(self, data):
        return periodogram.periodogram(periodogram.Projector(*data), self.periods).clamp_min(0)

    @torch.no_grad()
    def rule_inputs(self, data):
        """The periodogram the peak and rival come from, and the score the threshold applies to."""
        if self.statistic == "dchi2":
            d = self.dchi2(data)
            return d, d.max(-1).values
        if self.statistic == "robust_f":
            return robust_periodogram(data, self.periods, self.clip_sigma)
        raise ValueError(f"unknown localized statistic {self.statistic!r}")

    @torch.no_grad()
    def localized(self, data):
        if self.threshold is None:
            raise RuntimeError("localized-class threshold not set; call set_threshold first")
        d, score = self.rule_inputs(data)
        return localized_mask(d, self.periods, threshold=self.threshold, score=score, **self.rule)

    def set_threshold(self, value):
        self.threshold = float(value)

    @torch.no_grad()
    def null_scores(self, data):
        """Score of each null system, and whether it meets the rest of the rule (baseline, no rival)."""
        d, score = self.rule_inputs(data)
        ok, _ = localized_mask(d, self.periods, threshold=-math.inf, **self.rule)
        return score.double().cpu(), ok.cpu()

    def threshold_from_nulls(self, scores, others, peak_fap, **extra):
        scores, others = torch.cat(scores).numpy(), torch.cat(others).numpy()
        thr, ci, realized = quantile_threshold(scores, peak_fap)
        return dict(statistic=self.statistic, threshold=thr, threshold_ci95=list(ci), peak_fap=peak_fap,
                    realized_peak_fap=realized, rule_fap=float(((scores >= thr) & others).mean()),
                    n_null=len(scores), **extra)

    @torch.no_grad()
    def null_threshold(self, sim, peak_fap, n_null, chunk=1024, split="val"):
        """Detection threshold from companion-free systems of the same simulator.

        The score the best peak of a null system exceeds with probability
        peak_fap, and how often the whole rule (threshold, period below
        baseline, no rival) fires on those null systems.
        """
        prior0 = dataclasses.replace(sim.cfg.prior, p_companion=0.0)
        gen = torch.Generator(device=self.device).manual_seed(NULL_SEED)
        scores, others, got = [], [], 0
        while got < n_null:
            b = sim.batch(min(chunk, n_null - got), gen, split=split, prior=prior0)
            sc, ok = self.null_scores((b.t, b.psi, b.f, b.w, b.sigma, b.mask))
            scores.append(sc)
            others.append(ok)
            got += b.t.shape[0]
        return self.threshold_from_nulls(scores, others, peak_fap, source="own null sims", null_seed=NULL_SEED,
                                         split=split)

    def n_localized(self):
        if not self.keep["has"]:
            return 0
        return int((torch.cat(self.keep["has"]) & torch.cat(self.keep["localized"])).sum())

    @torch.no_grad()
    def add(self, data, has, true_logp, true_e, true_phi, snr, topup=False, loc=None, G=None, mass=None):
        """topup=True: extra localized systems, used only for the localized-class numbers.

        With refine_opts set, the host mass is needed: `mass` per star, or G to derive it.
        """
        _sync(self.device)
        t0 = time.time()
        feats = self.featurize(*data)
        post = posterior.posterior(self.model, feats, data, n_samples=self.n_draws, generator=self.gen, linear_chunk=16)
        n = data[0].shape[0]
        ess = torch.full((n,), math.nan)
        if self.refine_opts is not None:
            from . import refine

            # only companions: the (P, e, phi_p) draws of companion-free stars enter no metric
            idx = torch.nonzero(torch.as_tensor(has, device=data[0].device)).squeeze(1)
            if idx.numel():
                sub = tuple(x[idx] for x in data)
                fsub = {k: (v[idx] if torch.is_tensor(v) else v) for k, v in feats.items()}
                pick = lambda x: None if x is None else torch.as_tensor(x, device=data[0].device)[idx]
                r = refine.refine(self.model, fsub, sub, pick(G), mass=pick(mass), n_out=self.n_draws,
                                  **self.refine_opts)
                for key in ("log10_period", "ecc", "phi_p"):
                    post[key][idx] = r[key].to(post[key].device, post[key].dtype)
                ess[idx.cpu()] = r["ess"].float()
        _sync(self.device)
        if not topup:
            self.seconds += time.time() - t0
            self.n += n
        loc, p_best = self.localized(data) if loc is None else loc
        for key, v in (("logp", post["log10_period"]), ("e", post["ecc"]), ("phi", post["phi_p"]),
                       ("true_logp", true_logp), ("true_e", true_e), ("true_phi", true_phi), ("has", has),
                       ("p_comp", post["p_companion"]), ("localized", loc), ("p_best", p_best), ("snr", snr),
                       ("topup", torch.full((n,), topup)), ("ess", ess)):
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
        if self.refine_opts is not None:
            e = allk["ess"][~torch.isnan(allk["ess"])]
            if len(e):
                out["refine"] = dict(ess_median=float(e.median()), ess_min=float(e.min()),
                                     frac_ess_below_100=float((e < 100).float().mean()),
                                     options={k: v for k, v in self.refine_opts.items() if k != "prior"})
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


def own_sims_rule(th, scorer, sim, n_null=None, chunk=1024):
    """Set the localized-class threshold for our own sims: fixed if the file gives one, else from null sims."""
    loc = th["localized_class"]
    if "dchi2_min" in loc:
        info = dict(source="fixed", statistic="dchi2", threshold=float(loc["dchi2_min"]))
    else:
        n_null = loc["fap_null_systems"] if n_null is None else n_null
        info = scorer.null_threshold(sim, loc["peak_fap"], n_null, chunk=chunk)
    scorer.set_threshold(info["threshold"])
    return info


def epochalypse_rule(th, scorer, root, nulls, device, chunk=256, n_null=None, step=100_000):
    """Same for Epochalypse data.

    Raw dchi2 uses their own null calibration (periodograms/calibration.json).
    The robust score has no published threshold, so it is calibrated here on
    their companion-free systems in `nulls` (kept apart from the test draw).
    """
    from . import epochalypse as ep

    loc = th["localized_class"]
    if "dchi2_min" in loc:
        info = dict(source="fixed", statistic="dchi2", threshold=float(loc["dchi2_min"]))
    elif scorer.statistic == "dchi2":
        cal = json.loads(Path(root, "periodograms", "calibration.json").read_text())
        info = dict(source="epochalypse calibration.json", statistic="dchi2", threshold=float(cal["thr_orbit"]),
                    peak_fap=cal.get("realized_fp_peak"), n_null=cal.get("n_null_systems"))
        want = loc.get("peak_fap")
        if want and info["peak_fap"] and abs(info["peak_fap"] / want - 1) > 0.2:
            warnings.warn(f"Epochalypse orbit threshold is at peak FAP {info['peak_fap']:.4g}, config asks {want}")
    else:
        n_null = min(loc["fap_null_systems"] if n_null is None else n_null, len(nulls))
        if n_null == 0:
            raise ValueError("no companion-free Epochalypse systems left to calibrate the threshold on")
        files = ep.epoch_files(root, "0_companion")
        scores, others = [], []
        for i in range(0, n_null, step):
            ids = list(nulls["system_id"].iloc[i : min(i + step, n_null)])
            epochs = ep.Epochs(ep.load_epochs(files, system_ids=set(ids)))
            present = epochs.ids()
            ids = [s for s in ids if s in present]
            for j in range(0, len(ids), chunk):
                sc, ok = scorer.null_scores(epochs.batch(ids[j : j + chunk], device=device))
                scores.append(sc)
                others.append(ok)
            _log(f"null threshold: scored {min(i + step, n_null)}/{n_null}")
        info = scorer.threshold_from_nulls(scores, others, loc["peak_fap"], source="epochalypse 0_companion")
        _log(f"null threshold: F >= {info['threshold']:.3f} from {info['n_null']} systems")
    scorer.set_threshold(info["threshold"])
    return info


@torch.no_grad()
def run(ckpt, thresholds, n_companion=10000, n_none=10000, n_draws=1000, seed=0, device=None, chunk=256,
        n_localized=None, localized_pool_max=None, n_null=None, refine_opts=None):
    """Held-out sky regions of our own simulator.

    After the main draw, more companions come from the same held-out prior
    until the localized class has n_localized members (or the pool runs out).
    """
    device, model, cfg, th = _setup(ckpt, thresholds, device)
    # a network trained on an enriched prior is still tested on stars from the real one
    cfg.prior = dataclasses.replace(cfg.prior, enrich_frac=0.0)
    sim = Simulator(cfg, device)
    if refine_opts is not None:
        refine_opts = dict(refine_opts, prior=cfg.prior)
    scorer = Scorer(model, sim.featurize, th["localized_class"], n_draws, device, seed, refine_opts)
    rule = own_sims_rule(th, scorer, sim, n_null, chunk=4 * chunk)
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
        scorer.add(data, b.has_companion[sel], b.log10_period[sel], b.ecc[sel], b.phi_p[sel], snr, G=b.meta["G"][sel])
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
                   b.phi_p[sel], snr, topup=True, loc=(loc[keep], p_best[keep]), G=b.meta["G"][sel])
        have += len(keep)
    return scorer.report(th, dict(test_set="own_sims_heldout_sky", localized_topup_pool=drawn, localized_rule=rule))


def epochalypse_draws(root, subset="random", n_companion=10000, n_none=10000, seed=0):
    """Which Epochalypse systems a run looks at, in the order it looks at them.

    Returns (test companions, top-up pool, test companion-free, threshold
    nulls). Only the truth tables and the seed decide this, so a run on a
    smaller catalog holding just these systems draws exactly the same ones.
    """
    from . import epochalypse as ep

    rng = np.random.default_rng(seed)
    t1 = ep.truths(Path(root, "data", "injected_solutions_1_companion.parquet"), columns=ep.TRUTH_COLUMNS)
    if subset == "high_snr":
        t1 = t1[ep.high_snr(t1)]
    order = rng.permutation(len(t1))
    pool = t1.iloc[order[n_companion:]]
    t1 = t1.iloc[order[:n_companion]]
    t0 = ep.truths(Path(root, "data", "injected_solutions_0_companion.parquet"), columns=["system_id"])
    perm0 = rng.permutation(len(t0))
    return t1, pool, t0.iloc[perm0[:n_none]], t0.iloc[perm0[n_none:]]


@torch.no_grad()
def run_epochalypse(ckpt, root, thresholds, subset="random", n_companion=10000, n_none=10000, n_draws=1000,
                    seed=0, device=None, chunk=256, n_localized=None, localized_pool_max=None, n_null=None,
                    refine_opts=None):
    """Epochalypse one-companion systems (random or high-SNR) plus companion-free ones.

    With subset="random" the localized class is topped up from more random
    one-companion systems. The high-SNR set is chosen on the truth, so its
    coverage is reported but not judged, and it gets no top-up.
    """
    from . import epochalypse as ep

    device, model, cfg, th = _setup(ckpt, thresholds, device)
    featurize = Featurizer(cfg.features, device=device)
    if refine_opts is not None:
        # their hosts' masses come from photometry (mass_st_msun), as a real catalog's would
        refine_opts = dict(refine_opts, prior=cfg.prior)
    scorer = Scorer(model, featurize, th["localized_class"], n_draws, device, seed, refine_opts)
    t1, pool, t0, nulls = epochalypse_draws(root, subset, n_companion, n_none, seed)
    rule = epochalypse_rule(th, scorer, root, nulls, device, chunk, n_null)
    for pop, tab in (("1_companion", t1), ("0_companion", t0)):
        if len(tab) == 0:
            continue
        epochs = ep.Epochs(ep.load_epochs(ep.epoch_files(root, pop), system_ids=set(tab["system_id"])))
        tab = tab[tab["system_id"].isin(epochs.ids())]
        if pop == "1_companion":
            logp, e, phi = ep.orbit_truth(tab)
            snr = tab["snr_total_1"].to_numpy(dtype=float).copy()
        else:
            logp = e = phi = snr = np.zeros(len(tab))
        mass = tab["mass_st_msun"].to_numpy(dtype=float) if "mass_st_msun" in tab else None
        if refine_opts is not None and pop == "1_companion" and mass is None:
            raise SystemExit("--refine needs mass_st_msun in the truth table")
        ids = list(tab["system_id"])
        for i in range(0, len(ids), chunk):
            data = epochs.batch(ids[i : i + chunk], device=device)
            n = data[0].shape[0]
            has = torch.full((n,), pop == "1_companion")
            sl = slice(i, i + n)
            scorer.add(data, has, torch.as_tensor(logp[sl]), torch.as_tensor(e[sl]), torch.as_tensor(phi[sl]),
                       torch.as_tensor(snr[sl]), mass=None if mass is None else torch.as_tensor(mass[sl]))
        _log(f"main draw: {pop} {len(ids)} systems")

    want = _test_set(th, "epochalypse_localized_min", n_localized) if subset == "random" else 0
    pool_max = _test_set(th, "epochalypse_localized_pool_max", localized_pool_max)
    have, drawn = scorer.n_localized(), 0
    files = ep.epoch_files(root, "1_companion")
    step = 100_000   # systems per pass over the shards; each pass reads every shard
    while have < want and drawn < min(pool_max, len(pool)):
        block = pool.iloc[drawn : drawn + min(step, pool_max - drawn)]
        epochs = ep.Epochs(ep.load_epochs(files, system_ids=set(block["system_id"])))
        present = epochs.ids()
        for i in range(0, len(block), chunk):
            if have >= want:
                break
            tab = block.iloc[i : i + chunk]
            drawn += len(tab)   # counts only systems actually looked at
            tab = tab[tab["system_id"].isin(present)]
            if len(tab) == 0:
                continue
            logp, e, phi = ep.orbit_truth(tab)
            snr = tab["snr_total_1"].to_numpy(dtype=float).copy()
            mass = tab["mass_st_msun"].to_numpy(dtype=float) if "mass_st_msun" in tab else None
            data = epochs.batch(list(tab["system_id"]), device=device)
            loc, p_best = scorer.localized(data)
            keep = torch.nonzero(loc).squeeze(1)[: want - have]
            if keep.numel() == 0:
                continue
            j = keep.cpu().numpy()
            scorer.add(tuple(x[keep] for x in data), torch.ones(len(j), dtype=torch.bool),
                       torch.as_tensor(logp[j]), torch.as_tensor(e[j]), torch.as_tensor(phi[j]),
                       torch.as_tensor(snr[j]), topup=True, loc=(loc[keep], p_best[keep]),
                       mass=None if mass is None else torch.as_tensor(mass[j]))
            have += len(j)
        _log(f"top-up: localized {have}/{want}, pool drawn {drawn}")
    return scorer.report(th, dict(test_set=f"epochalypse_{subset}", localized_topup_pool=drawn, localized_rule=rule),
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
    ap.add_argument("--n-null", type=int, help="null systems for the threshold (default: thresholds file)")
    ap.add_argument("--device")
    ap.add_argument("--refine", action="store_true", help="importance-sample companions to the exact posterior")
    ap.add_argument("--refine-round", type=int, default=4000, help="draws per refinement round")
    ap.add_argument("--refine-inner", type=int, default=16, help="draws for the Thiele-Innes integral")
    a = ap.parse_args(argv)
    ropts = dict(n_round=a.refine_round, k=a.refine_inner) if a.refine else None
    if a.epochalypse:
        res = run_epochalypse(a.ckpt, a.epochalypse, a.thresholds, a.subset, a.n_companion, a.n_none, a.draws,
                              a.seed, a.device, n_localized=a.n_localized, localized_pool_max=a.localized_pool_max,
                              n_null=a.n_null, refine_opts=ropts)
    else:
        res = run(a.ckpt, a.thresholds, a.n_companion, a.n_none, a.draws, a.seed, a.device,
                  n_localized=a.n_localized, localized_pool_max=a.localized_pool_max, n_null=a.n_null,
                  refine_opts=ropts)
    txt = json.dumps(_jsonable(res), indent=1)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
