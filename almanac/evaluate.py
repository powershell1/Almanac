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


@torch.no_grad()
def run(ckpt, thresholds, n_companion=10000, n_none=10000, n_draws=1000, seed=0, device=None, chunk=256):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg, _ = load_model(ckpt, device)
    th = tomllib.load(open(thresholds, "rb"))
    loc_cfg = {k: v for k, v in th["localized_class"].items()}
    sim = Simulator(cfg, device)
    fine = Featurizer(cfg.features, device=device)
    fine_periods = periodogram.search_grid(oversample=5.0, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(10_000 + seed)
    gen_lin = torch.Generator(device=device).manual_seed(20_000 + seed)

    keep = dict(logp=[], e=[], phi=[], true_logp=[], true_e=[], true_phi=[], has=[], p_comp=[], localized=[],
                p_best=[], snr=[])
    seconds, n_timed = 0.0, 0
    got_comp = got_none = 0
    while got_comp < n_companion or got_none < n_none:
        b = sim.batch(chunk, gen, split="val")
        ic = torch.nonzero(b.has_companion).squeeze(1)[: n_companion - got_comp]
        inn = torch.nonzero(~b.has_companion).squeeze(1)[: n_none - got_none]
        sel = torch.cat([ic, inn])
        if sel.numel() == 0:
            continue
        data = tuple(x[sel] for x in (b.t, b.psi, b.f, b.w, b.sigma, b.mask))

        _sync(device)
        t0 = time.time()
        feats = sim.featurize(*data)
        post = posterior.posterior(model, feats, data, n_samples=n_draws, generator=gen_lin, linear_chunk=16)
        _sync(device)
        seconds += time.time() - t0
        n_timed += len(sel)

        d = periodogram.circular_periodogram(*data, fine_periods, chunk=64).clamp_min(0)
        loc, p_best = localized_mask(d, fine_periods, **loc_cfg)
        has = b.has_companion[sel]
        keep["logp"].append(post["log10_period"].float().cpu())
        keep["e"].append(post["ecc"].float().cpu())
        keep["phi"].append(post["phi_p"].float().cpu())
        keep["true_logp"].append(b.log10_period[sel].cpu())
        keep["true_e"].append(b.ecc[sel].cpu())
        keep["true_phi"].append(b.phi_p[sel].cpu())
        keep["has"].append(has.cpu())
        keep["p_comp"].append(post["p_companion"].cpu())
        keep["localized"].append(loc.cpu())
        keep["p_best"].append(p_best.cpu())
        a0 = b.meta["a0_mas"][sel]
        keep["snr"].append((a0 / b.sigma[sel, 0] * b.mask[sel].sum(1).float().sqrt()).cpu())
        got_comp += int(has.sum())
        got_none += int((~has).sum())
    k = {name: torch.cat(v) for name, v in keep.items()}

    has = k["has"]
    comp = {name: v[has] for name, v in k.items()}
    out = dict(n_companion=int(has.sum()), n_none=int((~has).sum()), n_draws=n_draws, device=str(device),
               seconds_per_source=seconds / n_timed)
    out["killtest"] = calibration.killtest_metrics(comp["logp"], comp["true_logp"], comp["localized"])
    out["coverage_all_params"] = calibration.orbit_summary(comp["logp"], comp["e"], comp["phi"], comp["true_logp"],
                                                           comp["true_e"], comp["true_phi"])
    for name, m in (("snr_gt_10", comp["snr"] > 10), ("snr_lt_3", comp["snr"] < 3)):
        if m.any():
            out[f"coverage_{name}"] = calibration.central_coverage(comp["logp"][m], comp["true_logp"][m])
    loc = comp["localized"]
    if loc.any():
        pg = ((comp["p_best"][loc] / 10 ** comp["true_logp"][loc] - 1).abs() < 0.2).float().mean().item()
        out["periodogram_within_20pct_localized"] = pg
    # classifier: how often a no-companion star gets p > 0.5, and the reverse
    out["false_positive_rate_p50"] = (k["p_comp"][~has] > 0.5).float().mean().item()
    out["detection_rate_p50_snr_gt_10"] = (comp["p_comp"][comp["snr"] > 10] > 0.5).float().mean().item()

    c = th["continue_if"]
    kt = out["killtest"]
    checks = {f"coverage_{lv}": abs(kt["coverage"][lv] - lv) <= c["coverage_max_abs_error"] for lv in c["coverage_levels"]}
    checks["period_within_20pct_localized"] = kt["period_within_20pct_localized"] >= c["period_within_20pct_localized_min"]
    if "beyond_baseline_coverage_95" in kt:
        checks["beyond_baseline"] = kt["beyond_baseline_coverage_95"] >= c["beyond_baseline_coverage_95_min"]
    checks["speed"] = out["seconds_per_source"] <= c["seconds_per_source_max"]
    out["checks"] = checks
    out["continue"] = all(checks.values())
    if "periodogram_within_20pct_localized" in out:
        deficit = out["periodogram_within_20pct_localized"] - kt["period_within_20pct_localized"]
        out["abandon_localized_deficit"] = deficit > th["abandon_if"]["localized_deficit_vs_periodogram"]
    return out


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
    ap.add_argument("--n-companion", type=int, default=10000)
    ap.add_argument("--n-none", type=int, default=10000)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device")
    a = ap.parse_args(argv)
    res = _jsonable(run(a.ckpt, a.thresholds, a.n_companion, a.n_none, a.draws, a.seed, a.device))
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
