"""When the orbit is obvious, why does the posterior median still miss?

    python scripts/posterior_shape.py --ckpt runs/kt_s0/best.pt --n 600

Draws held-out companions, keeps the ones whose noiseless orbit alone gives
dchi2 >= --min-signal with a period inside the baseline (a cut on the truth:
fine for a diagnosis, never for a test), and looks at the shape of the
posterior in log P. A miss is a median more than 20% off. For misses, the
question is whether the posterior had the right peak and hedged (mass on the
truth, median dragged off by mass elsewhere) or never found it.
"""

import argparse

import numpy as np
import torch

from almanac import evaluate, posterior
from almanac.orbit import DR4_BASELINE_DAYS
from almanac.train import Simulator, load_model
from localized_breakdown import NOISE, signal_dchi2


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--min-signal", type=float, default=50.0)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device")
    ap.add_argument("--out")
    a = ap.parse_args()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg, _ = load_model(a.ckpt, device)
    sim = Simulator(cfg, device)
    sc = evaluate.Scorer(model, sim.featurize, dict(statistic="robust_f"), a.draws, device, a.seed)
    gen = torch.Generator(device=device).manual_seed(50_000 + a.seed)
    keys = ["noise", "sig", "true_logp", "p_best", "med", "m_true", "m_best", "m_beyond", "m_half", "m_double"]
    r = {k: [] for k in keys}
    have = drawn = 0
    while have < a.n:
        b = sim.batch(a.batch, gen, split="val")
        ic = torch.nonzero(b.has_companion & (b.log10_period < np.log10(DR4_BASELINE_DAYS))).squeeze(1)
        drawn += len(ic)
        sig = signal_dchi2(b, ic)
        keep = torch.nonzero(sig >= a.min_signal).squeeze(1)[: a.n - have]
        if keep.numel() == 0:
            continue
        sel = ic[keep]
        data = tuple(x[sel] for x in (b.t, b.psi, b.f, b.w, b.sigma, b.mask))
        d, _ = sc.rule_inputs(data)
        p_best = sc.periods[d.argmax(-1)]
        post = posterior.posterior(model, sim.featurize(*data), data, n_samples=a.draws, generator=sc.gen,
                                   linear_chunk=16)
        lp = post["log10_period"].double()
        truth = b.log10_period[sel].double().unsqueeze(1)
        near = lambda c: ((10 ** (lp - c) - 1).abs() < 0.2).double().mean(-1)
        r["noise"].append(b.meta["noise_component"][sel])
        r["sig"].append(sig[keep])
        r["true_logp"].append(truth.squeeze(1))
        r["p_best"].append(p_best)
        r["med"].append(lp.median(-1).values)
        r["m_true"].append(near(truth))
        r["m_best"].append(near(torch.log10(p_best.double()).unsqueeze(1)))
        r["m_beyond"].append((10 ** lp > DR4_BASELINE_DAYS).double().mean(-1))
        r["m_half"].append(near(truth - np.log10(2)))
        r["m_double"].append(near(truth + np.log10(2)))
        have += len(keep)
    r = {k: torch.cat(v).double().cpu().numpy() for k, v in r.items()}
    hit = np.abs(10 ** (r["med"] - r["true_logp"]) - 1) < 0.2
    pg_hit = np.abs(r["p_best"] / 10 ** r["true_logp"] - 1) < 0.2
    print(f"{have} systems with signal dchi2 >= {a.min_signal:g}, P < baseline, out of {drawn} companions")
    print(f"median within 20%: {hit.mean():.3f}   robust periodogram within 20%: {pg_hit.mean():.3f}")
    print(f"{'group':<26}{'n':>5}{'m_true':>8}{'m_best':>8}{'m_beyond':>9}{'m_P/2':>7}{'m_2P':>7}{'m_true>.5':>10}")
    groups = [("hits", hit), ("misses", ~hit), ("misses, pgram right", ~hit & pg_hit),
              ("misses, pgram wrong", ~hit & ~pg_hit)]
    groups += [(f"misses, {nm}", ~hit & (r["noise"] == i)) for i, nm in enumerate(NOISE)]
    for name, m in groups:
        if not m.any():
            print(f"{name:<26}{0:5d}")
            continue
        print(f"{name:<26}{int(m.sum()):5d}{r['m_true'][m].mean():8.3f}{r['m_best'][m].mean():8.3f}"
              f"{r['m_beyond'][m].mean():9.3f}{r['m_half'][m].mean():7.3f}{r['m_double'][m].mean():7.3f}"
              f"{(r['m_true'][m] > 0.5).mean():10.3f}")
    miss = ~hit
    if miss.any():
        ratio = 10 ** (r["med"][miss] - r["true_logp"][miss])
        edges = [0, 0.3, 0.45, 0.55, 0.8, 1.25, 1.8, 2.2, 3.5, 10, np.inf]
        counts = np.histogram(ratio, bins=edges)[0]
        print("median / true period for misses:",
              "  ".join(f"[{lo:g},{hi:g}): {c}" for lo, hi, c in zip(edges[:-1], edges[1:], counts)))
        print("hit rate by signal dchi2:", "  ".join(
            f"[{lo:g},{hi:g}): {hit[(r['sig'] >= lo) & (r['sig'] < hi)].mean():.3f} (n={int(((r['sig'] >= lo) & (r['sig'] < hi)).sum())})"
            for lo, hi in ((50, 100), (100, 300), (300, 1e3), (1e3, np.inf)) if ((r['sig'] >= lo) & (r['sig'] < hi)).any()))
    if a.out:
        np.savez(a.out, **r)


if __name__ == "__main__":
    main()
