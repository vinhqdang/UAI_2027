"""Sampling-based certificates versus labelled, pseudo-label and bag-level baselines.

Each task (dataset, n, regime, rep) forms bags, splits them 50/50 into calibration and test bags,
calibrates every method on the calibration bags and records test coverage and set size.

Examples
    python experiments/run_sampling.py --exp main --reps 10
    python experiments/run_sampling.py --exp nsweep --reps 10 --jobs 4
    python experiments/run_sampling.py --exp msweep --reps 10 --out results/sampling_msweep.csv
"""

import argparse
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from llpcp.bags import make_cal_test, pool_embedding  # noqa: E402
from llpcp.data import DATASETS, get_model_probs  # noqa: E402
from llpcp.methods import METHOD_FUNCS  # noqa: E402
from llpcp.sampling import labelled_reference, sampling_all  # noqa: E402

REGIMES = ["random", "group", "cluster", "predclass"]
ALPHA = 0.1
DELTA = 0.1
LABELLED = {"lab_crc", "lab_ucb"}
SAMPLING = {"sm_crc", "sm_ucb", "ad_crc", "ad_ucb", "wc_crc", "wc_ucb"}
ALL_METHODS = ["oracle", "lab_crc", "lab_ucb", "sm_crc", "sm_ucb", "ad_crc", "ad_ucb", "wc_crc", "wc_ucb",
               "pi_crc", "pi_ucb", "mixreg", "pseudo", "soft"]
MSWEEP_METHODS = ["oracle", "lab_ucb", "sm_ucb", "ad_ucb", "wc_ucb", "pi_ucb", "mixreg"]
MSWEEP_SIZES = [100, 200, 400, 800, 1600]

EXPERIMENTS = {
    "main": dict(datasets=DATASETS, ns=[8], regimes=REGIMES,
                 methods=ALL_METHODS, sizes=None),
    "nsweep": dict(datasets=["pendigits", "satimage"], ns=[2, 4, 8, 16, 32], regimes=REGIMES,
                   methods=ALL_METHODS, sizes=None),
    "msweep": dict(datasets=["fashion", "covertype"], ns=[8], regimes=["random", "group"],
                   methods=MSWEEP_METHODS, sizes=MSWEEP_SIZES),
}


def _bag_counts(bag, y, m, K):
    return np.bincount(bag * K + y, minlength=m * K).reshape(m, K).astype(np.int64)


def _calibrate(methods, Pc, yc, cb, counts, seed):
    """Threshold for every requested method on one calibration set."""
    est = {}
    if LABELLED & set(methods):
        est.update(labelled_reference(Pc, yc, cb, ALPHA, DELTA, seed=seed))
    if SAMPLING & set(methods):
        est.update(sampling_all(Pc, cb, counts, ALPHA, DELTA, seed=seed))
    for name in methods:
        if name not in est:
            est[name] = float(METHOD_FUNCS[name](Pc, cb, counts, yc, ALPHA, DELTA))
    return {name: est[name] for name in methods}


def _job(ds, regime, n, rep, methods, sizes):
    t0 = time.perf_counter()
    K = int(ds["K"])
    rng = np.random.default_rng([rep, n, REGIMES.index(regime), zlib.crc32(ds["name"].encode())])
    split = make_cal_test(regime, None, ds["y"], ds["P"], n, rng, Z=ds["Z"])
    ci, cb, ti, tb = split["cal_idx"], split["cal_bag"], split["test_idx"], split["test_bag"]
    m_cal, m_test = split["m_cal"], split["m_test"]
    Pc, yc = ds["P"][ci], ds["y"][ci]
    Pt, yt = ds["P"][ti], ds["y"][ti]
    counts_c = _bag_counts(cb, yc, m_cal, K)
    test_scores = 1.0 - Pt
    rows = []
    for mc in [s for s in (sizes or [m_cal]) if s <= m_cal]:
        if mc < m_cal:
            keep = np.sort(rng.choice(m_cal, mc, replace=False))
            newid = np.full(m_cal, -1, dtype=np.int64)
            newid[keep] = np.arange(mc)
            sel = newid[cb] >= 0
            Ps, ys, bs = Pc[sel], yc[sel], newid[cb[sel]]
            counts_s = _bag_counts(bs, ys, mc, K)
        else:
            Ps, ys, bs, counts_s = Pc, yc, cb, counts_c
        lam = _calibrate(methods, Ps, ys, bs, counts_s, seed=rep)
        for name in methods:
            in_set = test_scores <= lam[name]
            rows.append(dict(
                dataset=ds["name"], regime=regime, n=n, rep=rep, m_cal=mc, method=name,
                lam=float(lam[name]),
                coverage=float(in_set[np.arange(len(yt)), yt].mean()),
                size=float(in_set.sum(axis=1).mean()),
            ))
    return rows, time.perf_counter() - t0, (regime, n, m_test)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--datasets", nargs="+", default=None, choices=DATASETS)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", default=None, help="output CSV path")
    args = parser.parse_args()

    cfg = EXPERIMENTS[args.exp]
    datasets = args.datasets or cfg["datasets"]
    out = args.out or os.path.join(PROJECT_ROOT, "results", f"sampling_{args.exp}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    prepared = {}
    for name in datasets:
        t0 = time.perf_counter()
        d = get_model_probs(name, seed=0)
        prepared[name] = dict(name=name, y=d["y"], P=d["P"], K=int(d["K"]), Z=pool_embedding(d["X"]))
        print(f"[data] {name}: pool N={len(d['y'])} K={d['K']} ({time.perf_counter() - t0:.1f}s)", flush=True)

    tasks = [(prepared[ds], reg, n, rep)
             for ds in datasets for n in cfg["ns"] for reg in cfg["regimes"] for rep in range(args.reps)]
    print(f"[{args.exp}] {len(tasks)} tasks, reps={args.reps}, jobs={args.jobs}", flush=True)

    rows, done = [], 0
    t_start = time.perf_counter()
    results = Parallel(n_jobs=args.jobs, return_as="generator")(
        delayed(_job)(ds, reg, n, rep, cfg["methods"], cfg["sizes"]) for (ds, reg, n, rep) in tasks
    )
    for task_rows, secs, (regime, n, m_test) in results:
        rows.extend(task_rows)
        done += 1
        ds_name = task_rows[0]["dataset"]
        print(f"[{args.exp}] {done}/{len(tasks)} {ds_name} n={n} {regime} rep={task_rows[0]['rep']} "
              f"({secs:.1f}s, m_test={m_test})", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"[{args.exp}] wrote {out} ({len(df)} rows) wall {time.perf_counter() - t_start:.1f}s", flush=True)
    summary = df.groupby(["dataset", "n", "m_cal", "regime", "method"])[["coverage", "size"]].mean()
    print(summary.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
