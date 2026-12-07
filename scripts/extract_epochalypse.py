"""Cut the Epochalypse catalog down to the systems the kill-test runs will read.

    python scripts/extract_epochalypse.py ROOT OUT --seeds 0 1 --subsets random high_snr

Every load in a run reads all 320 shards of a population (~410M rows, ~5 min
on Kaggle) to find a few thousand stars, and a full run does about a dozen
loads per seed. The stars a run looks at depend only on the truth tables and
the seed (evaluate.epochalypse_draws), so this collects all of them in one
pass per population and writes a catalog with the same layout:
OUT/data/simulated_astrometry/<pop>/epochs_rank00000_of_00001.parquet, plus
links to ROOT's truth tables and periodograms/. Pointing evaluate at OUT then
gives the same draws as pointing it at ROOT. It fails if any wanted system is
missing, so a run on OUT can't quietly test fewer stars.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from almanac import epochalypse as ep
from almanac.evaluate import epochalypse_draws

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def wanted(root, th, seeds, subsets, n_companion, n_none):
    """system_ids per population that any (seed, subset) run can ask for."""
    loc, ts = th["localized_class"], th["test_sets"]
    want = {"0_companion": set(), "1_companion": set()}
    for seed in seeds:
        for subset in subsets:
            t1, pool, t0, nulls = epochalypse_draws(root, subset, n_companion, n_none, seed)
            want["1_companion"].update(t1["system_id"])
            if subset == "random":
                want["1_companion"].update(pool["system_id"].iloc[: ts["epochalypse_localized_pool_max"]])
            want["0_companion"].update(t0["system_id"])
            want["0_companion"].update(nulls["system_id"].iloc[: loc["fap_null_systems"]])
    return want


def extract(files, ids, out, threads=4):
    """One pass over `files`, keeping rows of `ids`; returns how many distinct systems came out."""
    value_set = pa.array(sorted(ids))
    expr = pc.field("system_id").isin(value_set)

    def one(f):
        return pq.read_table(f, columns=ep.EPOCH_COLUMNS, filters=expr)

    out.parent.mkdir(parents=True, exist_ok=True)
    found, writer, rows = set(), None, 0
    with ThreadPoolExecutor(threads) as pool:
        for k, tab in enumerate(pool.map(one, files)):
            if tab.num_rows:
                if writer is None:
                    writer = pq.ParquetWriter(out, tab.schema, compression="zstd")
                writer.write_table(tab, row_group_size=1 << 20)
                found.update(tab.column("system_id").unique().to_pylist())
                rows += tab.num_rows
            if (k + 1) % 40 == 0:
                log(f"      {out.parent.name}: {k + 1}/{len(files)} shards, {len(found)} systems")
    if writer is not None:
        writer.close()
    return found, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--thresholds", default="configs/killtest.toml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--subsets", nargs="+", default=["random", "high_snr"], choices=["random", "high_snr"])
    ap.add_argument("--n-companion", type=int, default=10000)
    ap.add_argument("--n-none", type=int, default=10000)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    root, out = Path(a.root).resolve(), Path(a.out)
    th = tomllib.load(open(a.thresholds, "rb"))
    want = wanted(root, th, a.seeds, a.subsets, a.n_companion, a.n_none)
    log("wanted: " + ", ".join(f"{p} {len(v)}" for p, v in want.items()))

    (out / "data").mkdir(parents=True, exist_ok=True)
    for name in ("injected_solutions_0_companion.parquet", "injected_solutions_1_companion.parquet"):
        link = out / "data" / name
        if not link.exists():
            os.symlink(root / "data" / name, link)
    if not (out / "periodograms").exists():
        os.symlink(root / "periodograms", out / "periodograms")

    summary = {}
    for pop, ids in want.items():
        t0 = time.time()
        dest = out / "data" / "simulated_astrometry" / pop / "epochs_rank00000_of_00001.parquet"
        found, rows = extract(ep.epoch_files(root, pop), ids, dest, a.threads)
        missing = ids - found
        summary[pop] = dict(wanted=len(ids), found=len(found), rows=rows, minutes=(time.time() - t0) / 60)
        log(f"done  {pop}: {len(found)}/{len(ids)} systems, {rows} rows, {summary[pop]['minutes']:.1f} min")
        if missing:
            raise SystemExit(f"{pop}: {len(missing)} wanted systems have no epochs, e.g. {sorted(missing)[:3]}")
    summary.update(seeds=a.seeds, subsets=a.subsets, n_companion=a.n_companion, n_none=a.n_none)
    (out / "extract.json").write_text(json.dumps(summary, indent=1))
    log("ALL DONE")


if __name__ == "__main__":
    main()
