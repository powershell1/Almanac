"""Is the network's long-period hedge real? Put its posterior next to the exact one.

    python scripts/exact_check.py --ckpt runs/kt3_s0/best.pt --ckpt runs/kt3_s1/best.pt --n 200 --out exact.npz

Draws held-out companions with nominal noise whose true orbit alone gives
dchi2 >= --min-signal at a period inside the baseline (a cut on the truth, as
in posterior_shape.py: fine for a diagnosis, never for a test). For each one it
importance-samples the exact posterior over (log10 P, e, phi_p), see
almanac/exact.py, and compares it with each network and the robust periodogram.

Proposal: both networks' posteriors, the prior, blobs at the truth, at P/2 and
2P, and at the periodogram's best peak, then rounds of blobs fitted to the
weighted draws. Placing proposals at the truth only helps find that mode; the
weights are exact either way. Nominal noise only, because the exact likelihood
is Gaussian with the reported sigma.
"""

import argparse
import math
import time

import numpy as np
import torch

from almanac import evaluate, exact, periodogram
from almanac.features import Featurizer
from almanac.orbit import DR4_BASELINE_DAYS
from almanac.train import Simulator, load_model
from localized_breakdown import signal_dchi2

L2 = math.log10(2.0)
KEYS = ("med", "m_true", "m_beyond", "m_double", "m_half")


class NetProposal:
    """The network's posterior for one star, as a proposal living on the exact side's device."""

    def __init__(self, model, feats, dtype, device):
        self.model, self.feats, self.dtype, self.device = model, feats, dtype, device

    def sample(self, n, gen):
        s = self.model.sample(self.feats, n)
        return tuple(s[k][0].to(self.device, self.dtype) for k in ("log10_period", "ecc", "phi_p"))

    def log_prob(self, u, e, phi, chunk=65536):
        dev = self.feats["mask"].device
        out = [self.model.log_prob(self.feats, *(x[None, i : i + chunk].to(dev).float() for x in (u, e, phi)))[0]
               for i in range(0, len(u), chunk)]
        return torch.cat(out).to(self.device, self.dtype)


def hit(med, truth):
    return np.abs(10 ** (med - truth) - 1) < 0.2


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--min-signal", type=float, default=50.0)
    ap.add_argument("--draws", type=int, default=1000, help="network draws for its own summary")
    ap.add_argument("--n-round", type=int, default=20000, help="exact-posterior draws per round")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--inner", type=int, default=32, help="draws for the Thiele-Innes integral")
    ap.add_argument("--loc-threshold", type=float, default=11.304, help="robust F for the localized flag")
    ap.add_argument("--bank", help="override the checkpoint's scan bank (local testing)")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device")
    ap.add_argument("--exact-device", help="where the exact posterior runs (float64); default --device")
    ap.add_argument("--out")
    a = ap.parse_args()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(a.seed)  # model.sample uses the global generator
    models, cfgs = zip(*[load_model(c, device)[:2] for c in a.ckpt])
    cfg = cfgs[0]
    if a.bank:
        cfg.banks, cfg.bank_weights = [a.bank], [1.0]
    sim = Simulator(cfg, device)
    feat_fns = [Featurizer(c.features, device=device) for c in cfgs]
    periods = periodogram.search_grid(oversample=5.0, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(70_000 + a.seed)
    xdev = torch.device(a.exact_device or device)
    xgen = torch.Generator(device=xdev).manual_seed(80_000 + a.seed)
    nm = len(models)

    rows = []
    t0 = time.time()
    while len(rows) < a.n:
        b = sim.batch(a.batch, gen, split="val")
        ic = torch.nonzero(b.has_companion & (b.log10_period < math.log10(DR4_BASELINE_DAYS))
                           & (b.meta["noise_component"] == 0)).squeeze(1)
        sig = signal_dchi2(b, ic)
        sel = ic[sig >= a.min_signal][: a.n - len(rows)]
        if sel.numel() == 0:
            continue
        sig = sig[sig >= a.min_signal][: len(sel)]
        data = tuple(x[sel] for x in (b.t, b.psi, b.f, b.w, b.sigma, b.mask))
        d, F = evaluate.robust_periodogram(data, periods)
        loc, p_best = evaluate.localized_mask(d, periods, threshold=a.loc_threshold, score=F)
        feats = [fn(*data) for fn in feat_fns]
        net = []
        for model, f in zip(models, feats):
            s = model.sample(f, a.draws)["log10_period"].double()
            net.append(s)
        for j in range(len(sel)):
            i = int(sel[j])
            truth = float(b.log10_period[i])
            star = exact.Star(*(x[i].to(xdev) for x in (b.t, b.psi, b.f, b.w, b.sigma, b.mask)),
                              b.meta["host_mass"][i], b.meta["parallax"][i], cfg.prior)
            dt = star.dtype
            one = lambda f: {k: (v[j : j + 1] if torch.is_tensor(v) else v) for k, v in f.items()}
            nets = [NetProposal(m, one(f), dt, xdev) for m, f in zip(models, feats)]
            pb = math.log10(float(p_best[j]))
            first = [(q, 0.4 / nm) for q in nets]
            first += [(exact.PriorProposal(star), 0.15),
                      (exact.Blob(star, truth, [1e-5, 1e-4, 1e-3, 1e-2, 0.05], float(b.ecc[i]),
                                  [1e-3, 1e-2, 0.05, 0.2], float(b.phi_p[i]), [3e-3, 3e-2, 0.3, 1.0]), 0.25),
                      (exact.Blob(star, truth - L2, [1e-4, 1e-3, 1e-2]), 0.05),
                      (exact.Blob(star, truth + L2, [1e-4, 1e-3, 1e-2]), 0.05),
                      (exact.Blob(star, pb, [1e-4, 1e-3, 1e-2]), 0.05 if abs(10 ** (pb - truth) - 1) > 0.2 else 0)]
            r = exact.importance_sample(star, first, a.n_round, rounds=a.rounds, gen=xgen, k=a.inner)
            ex = exact.summarize(r["u"], r["log_w"], truth)
            row = dict(true_logp=truth, true_e=float(b.ecc[i]), sig=float(sig[j]), loc=bool(loc[j]),
                       p_best=float(p_best[j]), n_draws=len(r["u"]), **{f"ex_{k}": v for k, v in ex.items()})
            for k in range(nm):
                sk = exact.summarize(net[k][j].cpu(), torch.zeros(net[k].shape[1], dtype=torch.float64), truth)
                row.update({f"n{k}_{key}": sk[key] for key in KEYS})
                own = r["src"] == k  # the network's own draws, weighted against it alone
                lw = (r["log_target"] - nets[k].log_prob(r["u"], r["e"], r["phi"]))[own]
                w = torch.softmax(lw, 0)
                row[f"n{k}_eff"] = float(1.0 / (w * w).sum()) / int(own.sum())
            rows.append(row)
            n = len(rows)
            print(f"{n:4d} logP {truth:6.3f} e {row['true_e']:.2f} sig {row['sig']:8.0f} loc {int(row['loc'])} | "
                  f"exact med {ex['med']:6.3f} true {ex['m_true']:.2f} beyond {ex['m_beyond']:.2f} "
                  f"2P {ex['m_double']:.2f} ess {ex['ess']:7.0f} | "
                  + " | ".join(f"net{k} med {row[f'n{k}_med']:6.3f} true {row[f'n{k}_m_true']:.2f} "
                               f"beyond {row[f'n{k}_m_beyond']:.2f} eff {row[f'n{k}_eff']:.3f}" for k in range(nm))
                  + f" | {time.time() - t0:5.0f} s", flush=True)

    r = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    report(r, nm)
    if a.out:
        np.savez(a.out, **r)


def report(r, nm):
    T = r["true_logp"]
    pg = np.abs(r["p_best"] / 10**T - 1) < 0.2
    ex = hit(r["ex_med"], T)
    print(f"\n{len(T)} nominal-noise companions, signal dchi2 >= cut, P < baseline")
    print(f"exact-posterior ESS: median {np.median(r['ex_ess']):.0f}, min {r['ex_ess'].min():.0f}, "
          f"{int((r['ex_ess'] < 50).sum())} below 50")
    groups = [("all", np.ones(len(T), bool)), ("localized (robust F)", r["loc"])]
    head = f"{'within 20%':<28}{'n':>5}{'pgram':>7}{'exact':>7}" + "".join(f"{'net' + str(k):>7}" for k in range(nm))
    print(head)
    for name, m in groups:
        if m.any():
            print(f"{name:<28}{int(m.sum()):5d}{pg[m].mean():7.3f}{ex[m].mean():7.3f}"
                  + "".join(f"{hit(r[f'n{k}_med'], T)[m].mean():7.3f}" for k in range(nm)))
    print(f"\n{'mass (mean)':<28}{'n':>5}{'ex_true':>8}{'ex_beyond':>10}{'ex_2P':>7}{'net_true':>9}{'net_beyond':>11}"
          f"{'net_2P':>7}{'net_eff':>8}{'ex_hit':>7}")
    for k in range(nm):
        nh = hit(r[f"n{k}_med"], T)
        for name, m in ((f"net{k} hits", nh), (f"net{k} misses", ~nh)):
            if m.any():
                print(f"{name:<28}{int(m.sum()):5d}{r['ex_m_true'][m].mean():8.3f}{r['ex_m_beyond'][m].mean():10.3f}"
                      f"{r['ex_m_double'][m].mean():7.3f}{r[f'n{k}_m_true'][m].mean():9.3f}"
                      f"{r[f'n{k}_m_beyond'][m].mean():11.3f}{r[f'n{k}_m_double'][m].mean():7.3f}"
                      f"{np.median(r[f'n{k}_eff'][m]):8.3f}{ex[m].mean():7.3f}")


if __name__ == "__main__":
    main()
