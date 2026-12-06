"""Who lands in the localized class, and how does each kind score?

    python scripts/localized_breakdown.py --ckpt runs/kt_s0/best.pt --n-localized 2000 --out runs/kt_s0/breakdown.npz

Draws held-out companions from the checkpoint's own simulator (bank, prior,
noise mixture), keeps the ones the pre-registered periodogram rule calls
localized, and splits them by noise component and by the dchi2 of the
noiseless orbit signal. --draws 0 skips the model and scores the periodogram
only. A diagnostic after the fact, not part of the kill test.
"""

import argparse

import numpy as np
import torch

from almanac import evaluate, periodogram, posterior
from almanac.orbit import orbit_columns
from almanac.train import Simulator, load_model

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

NOISE = ["nominal", "inflated+jitter", "student-t", "outliers"]


def signal_dchi2(b, sel):
    """dchi2 the true orbit alone would give: noiseless signal through the 5-parameter fit."""
    P = 10 ** b.log10_period[sel]
    D = orbit_columns(b.t[sel], b.psi[sel], P[:, None], b.ecc[sel][:, None], b.phi_p[sel][:, None])
    sig = (D * b.beta[sel][:, None, 5:9]).sum(-1) * b.mask[sel]
    return periodogram.Projector(b.t[sel], b.psi[sel], b.f[sel], sig, b.sigma[sel], b.mask[sel]).chi2_single


def table(r):
    within = lambda logp: np.abs(10 ** (logp - r["true_logp"]) - 1) < 0.2
    pg = np.abs(r["p_best"] / 10 ** r["true_logp"] - 1) < 0.2
    model = within(r["logp_med"]) if "logp_med" in r else None
    groups = [("all", np.ones(len(pg), bool))]
    groups += [(name, r["noise"] == i) for i, name in enumerate(NOISE)]
    groups += [("signal dchi2 < 25", r["signal_dchi2"] < 25), ("signal dchi2 25-50", (r["signal_dchi2"] >= 25) & (r["signal_dchi2"] < 50)),
               ("signal dchi2 >= 50", r["signal_dchi2"] >= 50),
               ("nominal & signal >= 50", (r["noise"] == 0) & (r["signal_dchi2"] >= 50))]
    head = f"{'group':<24}{'n':>6}{'pgram<20%':>11}"
    if model is not None:
        head += f"{'model<20%':>11}{'cov68':>8}{'cov95':>8}"
    print(head)
    for name, m in groups:
        line = f"{name:<24}{int(m.sum()):6d}"
        if not m.any():
            print(line)
            continue
        line += f"{pg[m].mean():11.3f}"
        if model is not None:
            line += f"{model[m].mean():11.3f}{r['in68'][m].mean():8.3f}{r['in95'][m].mean():8.3f}"
        print(line)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--thresholds", default="configs/killtest.toml")
    ap.add_argument("--n-localized", type=int, default=2000)
    ap.add_argument("--pool-max", type=int, default=1_000_000)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device")
    ap.add_argument("--threshold", type=float, help="skip the null-sim calibration, use this threshold")
    ap.add_argument("--n-null", type=int, help="null systems for the threshold (default: thresholds file)")
    ap.add_argument("--out")
    a = ap.parse_args()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg, _ = load_model(a.ckpt, device)
    th = tomllib.load(open(a.thresholds, "rb"))
    sim = Simulator(cfg, device)
    sc = evaluate.Scorer(model, sim.featurize, th["localized_class"], max(a.draws, 1), device, a.seed)
    if a.threshold is not None:
        sc.set_threshold(a.threshold)
    else:
        print("localized rule:", evaluate.own_sims_rule(th, sc, sim, a.n_null, chunk=a.batch))
    gen = torch.Generator(device=device).manual_seed(30_000 + a.seed)
    keys = ["noise", "signal_dchi2", "true_logp", "p_best"] + (["logp_med", "in68", "in95"] if a.draws else [])
    r = {k: [] for k in keys}
    have = drawn = 0
    while have < a.n_localized and drawn < a.pool_max:
        b = sim.batch(a.batch, gen, split="val")
        ic = torch.nonzero(b.has_companion).squeeze(1)
        drawn += len(ic)
        data = tuple(x[ic] for x in (b.t, b.psi, b.f, b.w, b.sigma, b.mask))
        loc, p_best = sc.localized(data)
        keep = torch.nonzero(loc).squeeze(1)[: a.n_localized - have]
        if keep.numel() == 0:
            continue
        sel = ic[keep]
        r["noise"].append(b.meta["noise_component"][sel])
        r["signal_dchi2"].append(signal_dchi2(b, sel))
        r["true_logp"].append(b.log10_period[sel])
        r["p_best"].append(p_best[keep])
        if a.draws:
            sub = tuple(x[keep] for x in data)
            post = posterior.posterior(model, sim.featurize(*sub), sub, n_samples=a.draws, generator=sc.gen,
                                       linear_chunk=16)
            lp = post["log10_period"].float()
            truth = b.log10_period[sel].float().unsqueeze(1)
            r["logp_med"].append(lp.median(-1).values)
            for lv, key in ((0.68, "in68"), (0.95, "in95")):
                q = torch.quantile(lp, torch.tensor([(1 - lv) / 2, (1 + lv) / 2], device=lp.device), dim=-1)
                r[key].append(((truth.squeeze(1) >= q[0]) & (truth.squeeze(1) <= q[1])).float())
        have += len(keep)
    r = {k: torch.cat(v).double().cpu().numpy() for k, v in r.items()}
    r["noise"] = r["noise"].astype(int)
    print(f"{have} localized out of {drawn} companions ({have / max(drawn, 1):.2%})")
    table(r)
    if a.out:
        np.savez(a.out, **r)


if __name__ == "__main__":
    main()
