"""One line per evaluated run, plus the mean over runs. Lcov = coverage on the localized class,
thr = the score a peak needed to count as localized.

    python scripts/summarize_eval.py runs/kt_s0/eval.json runs/kt_s1/eval.json
"""

import json
import math
import sys


def row(d):
    kt = d["killtest"]
    cov = kt["coverage"]
    return dict(
        cov50=cov["0.5"], cov68=cov["0.68"], cov95=cov["0.95"],
        loc20=kt["period_within_20pct_localized"], n_loc=kt["n_localized"],
        thr=d.get("localized_rule", {}).get("threshold", math.nan),
        pg20=d.get("periodogram_within_20pct_localized", math.nan),
        beyond95=kt.get("beyond_baseline_coverage_95", math.nan),
        lcov68=d.get("localized", {}).get("coverage", {}).get("0.68", math.nan),
        lcov95=d.get("localized", {}).get("coverage", {}).get("0.95", math.nan),
        ms=1000 * d["seconds_per_source"], fpr=d.get("false_positive_rate_p50", math.nan),
        go=d["continue"],
    )


def main(paths):
    rows = []
    head = f"{'run':<28}{'cov50':>7}{'cov68':>7}{'cov95':>7}{'loc<20%':>9}{'pgram':>7}{'n_loc':>7}{'thr':>7}{'beyond95':>9}{'Lcov68':>8}{'Lcov95':>8}{'ms/src':>8}{'FPR':>6}  continue"
    print(head)
    for p in paths:
        r = row(json.load(open(p)))
        rows.append(r)
        print(f"{p[-28:]:<28}{r['cov50']:7.3f}{r['cov68']:7.3f}{r['cov95']:7.3f}{r['loc20']:9.3f}{r['pg20']:7.3f}"
              f"{r['n_loc']:7d}{r['thr']:7.1f}{r['beyond95']:9.3f}{r['lcov68']:8.3f}{r['lcov95']:8.3f}{r['ms']:8.1f}{r['fpr']:6.3f}  {r['go']}")
    if len(rows) > 1:
        mean = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0] if k not in ("go", "n_loc")}
        print(f"{'mean':<28}{mean['cov50']:7.3f}{mean['cov68']:7.3f}{mean['cov95']:7.3f}{mean['loc20']:9.3f}"
              f"{mean['pg20']:7.3f}{'':>7}{mean['thr']:7.1f}{mean['beyond95']:9.3f}{mean['lcov68']:8.3f}{mean['lcov95']:8.3f}"
              f"{mean['ms']:8.1f}{mean['fpr']:6.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
