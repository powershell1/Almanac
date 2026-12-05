"""Does my dchi2 periodogram agree with kepmodel's on the same data?

    python scripts/check_kepmodel.py --n 100

kepmodel's AstroModel.periodogram returns power = 1 - chi2(nu) / chi2_0 for a
circular orbit on top of whatever linear terms you add, so its dchi2 is
power * chi2_0. Here the linear terms are the 5 single-star columns, which is
exactly the null model in almanac.periodogram.
"""

import argparse
import math

import numpy as np
import torch
from kepmodel.astro import AstroModel
from spleaf import term

from almanac import periodogram, simulate
from almanac.orbit import DAYS_PER_YEAR, DR4_BASELINE_DAYS
from almanac.scanlaw import ScanBank


def kepmodel_dchi2(t_days, w, sigma, psi, f, nu0, dnu, nfreq):
    m = AstroModel(t_days, w, np.cos(psi), np.sin(psi), err=term.Error(sigma))
    t_yr = t_days / DAYS_PER_YEAR
    for name, col in (("ra", np.sin(psi)), ("pmra", t_yr * np.sin(psi)), ("dec", np.cos(psi)),
                      ("pmdec", t_yr * np.cos(psi)), ("plx", f)):
        m.add_lin(col, name)
    m.fit_lin()
    chi20, chi2 = m._chi2ogram(nu0, dnu, nfreq)
    return chi20 - chi2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--bank", default="data/nsl_nside16.npz")
    ap.add_argument("--nfreq", type=int, default=3000)
    a = ap.parse_args()
    bank = ScanBank.load(a.bank).to_torch()
    b = simulate.simulate(a.n, bank, prior=simulate.PriorConfig(p_companion=0.8),
                          generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    nu_max = 2 * math.pi / 1.5
    nu0 = 2 * math.pi / (30 * DR4_BASELINE_DAYS)
    dnu = (nu_max - nu0) / (a.nfreq - 1)
    periods = torch.tensor(2 * math.pi / (nu0 + dnu * np.arange(a.nfreq)), dtype=torch.float64)

    pj = periodogram.Projector(b.t, b.psi, b.f, b.w, b.sigma, b.mask)
    ours = periodogram.periodogram(pj, periods).numpy()
    worst, peaks_agree, rows = 0.0, 0, []
    for i in range(a.n):
        m = b.mask[i].numpy()
        theirs = kepmodel_dchi2(b.t[i].numpy()[m] * DAYS_PER_YEAR, b.w[i].numpy()[m], b.sigma[i].numpy()[m],
                                b.psi[i].numpy()[m], b.f[i].numpy()[m], nu0, dnu, a.nfreq)
        rel = np.max(np.abs(ours[i] - theirs) / (np.abs(theirs) + 1.0))
        worst = max(worst, rel)
        peaks_agree += int(np.argmax(ours[i]) == np.argmax(theirs))
        rows.append(rel)
    rows = np.array(rows)
    print(f"{a.n} systems x {a.nfreq} frequencies")
    print(f"max |ours - kepmodel| / (kepmodel + 1): worst {worst:.2e}, median {np.median(rows):.2e}")
    print(f"same highest peak: {peaks_agree}/{a.n}")


if __name__ == "__main__":
    main()
