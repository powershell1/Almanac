"""Network posterior vs the importance-sampled (refined) one, on held-out sims.

    python scripts/eval_refine.py --ckpt runs/local_a/best.pt --n-random 300 --n-strong 200 --out runs/local_a/refine.npz

Two sets from the validation sky, all noise types:
* random: companions as drawn. Coverage at 50/68/95 for log10 P, and 95%
  coverage for the ones whose true period is past the baseline.
* strong: true orbit alone gives dchi2 >= 50 with P inside the baseline (a cut
  on the truth, as in exact_check.py: a diagnosis, not a test). Median within
  20%, next to the robust periodogram's best peak.
"""

import argparse
import dataclasses
import math
import time

import numpy as np
import torch

from almanac import evaluate, periodogram, refine
from almanac.orbit import DR4_BASELINE_DAYS
from almanac.train import Simulator, load_model
from localized_breakdown import signal_dchi2

LEVELS = (0.5, 0.68, 0.95)


def ranks(samples, truth):
    """Fraction of draws below the truth, per star."""
    return (samples < truth.unsqueeze(-1)).double().mean(-1)


def draw_set(sim, gen, n, strong, batch=1024):
    got, need = [], n
    while need > 0:
        b = sim.batch(batch, gen, split="val")
        ok = b.has_companion
        if strong:
            ic = torch.nonzero(ok & (b.log10_period < math.log10(DR4_BASELINE_DAYS))).squeeze(1)
            ic = ic[signal_dchi2(b, ic) >= 50]
        else:
            ic = torch.nonzero(ok).squeeze(1)
        ic = ic[:need]
        got.append((b, ic))
        need -= len(ic)
    return got


@torch.no_grad()
def run_set(model, sim, parts, a, gen, periods):
    keys = ("truth", "noise", "net_rank", "net_med", "ref_rank", "ref_med", "ess", "eff", "log_bf", "p_best", "sec")
    r = {k: [] for k in keys}
    for b, ic in parts:
        if not len(ic):
            continue
        data = tuple(x[ic] for x in (b.t, b.psi, b.f, b.w, b.sigma, b.mask))
        feats = sim.featurize(*data)
        truth = b.log10_period[ic].double()
        s = model.sample(feats, a.draws)["log10_period"].double()
        t0 = time.time()
        ref = refine.refine(model, feats, data, b.meta["G"][ic], sim.cfg.prior, n_round=a.n_round, rounds=a.rounds,
                            k=a.inner, n_out=a.draws, gen=gen)
        sec = (time.time() - t0) / len(ic)
        d, _ = evaluate.robust_periodogram(data, periods)
        r["truth"].append(truth)
        r["noise"].append(b.meta["noise_component"][ic])
        r["net_rank"].append(ranks(s, truth))
        r["net_med"].append(s.median(-1).values)
        r["ref_rank"].append(ranks(ref["log10_period"], truth))
        r["ref_med"].append(ref["log10_period"].median(-1).values)
        for k in ("ess", "eff", "log_bf"):
            r[k].append(ref[k])
        r["p_best"].append(periods[d.argmax(-1)].double())
        r["sec"].append(torch.full((len(ic),), sec, dtype=torch.float64))
        print(f"  {sum(len(x) for x in r['truth'])} stars, {sec:.2f} s/star refine", flush=True)
    return {k: torch.cat(v).cpu().numpy() for k, v in r.items()}


def report(name, r):
    hit = lambda med: np.abs(10 ** (med - r["truth"]) - 1) < 0.2
    cov = lambda rk, c: (np.abs(rk - 0.5) < c / 2).mean()
    beyond = 10 ** r["truth"] > DR4_BASELINE_DAYS
    print(f"\n{name}: {len(r['truth'])} stars  (ess median {np.median(r['ess']):.0f}, min {r['ess'].min():.0f}; "
          f"efficiency median {np.median(r['eff']):.3f}; {np.mean(r['sec']):.2f} s/star)")
    print(f"{'':10}{'within20':>9}" + "".join(f"{'cov' + str(int(100 * c)):>8}" for c in LEVELS) + f"{'beyond95':>10}")
    for m in ("net", "ref"):
        rk, med = r[f"{m}_rank"], r[f"{m}_med"]
        b95 = (np.abs(rk[beyond] - 0.5) < 0.475).mean() if beyond.any() else float("nan")
        print(f"{m:10}{hit(med).mean():9.3f}" + "".join(f"{cov(rk, c):8.3f}" for c in LEVELS) + f"{b95:10.3f}")
    print(f"{'pgram':10}{(np.abs(r['p_best'] / 10 ** r['truth'] - 1) < 0.2).mean():9.3f}")
    nom = r["noise"] == 0
    if nom.any() and (~nom).any():
        print("  nominal noise only: " + "  ".join(
            f"{m} within20 {hit(r[f'{m}_med'])[nom].mean():.3f} cov68 {cov(r[f'{m}_rank'][nom], 0.68):.3f}"
            for m in ("net", "ref")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n-random", type=int, default=300)
    ap.add_argument("--n-strong", type=int, default=200)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--n-round", type=int, default=4000)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--inner", type=int, default=16)
    ap.add_argument("--bank")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    model, cfg, _ = load_model(a.ckpt, "cpu")
    if a.bank:
        cfg.banks, cfg.bank_weights = [a.bank], [1.0]
    cfg.prior = dataclasses.replace(cfg.prior, enrich_frac=0.0)  # test stars come from the real prior
    sim = Simulator(cfg, "cpu")
    periods = periodogram.search_grid(oversample=5.0, dtype=torch.float32)
    out = {}
    for name, n, strong in (("strong", a.n_strong, True), ("random", a.n_random, False)):
        if n <= 0:
            continue
        gen = torch.Generator().manual_seed(90_000 + a.seed + (1 if strong else 0))
        print(f"{name}:", flush=True)
        r = run_set(model, sim, draw_set(sim, gen, n, strong), a, gen, periods)
        report(name, r)
        out.update({f"{name}_{k}": v for k, v in r.items()})
    if a.out:
        np.savez(a.out, **out)


if __name__ == "__main__":
    main()
