"""Sampling-based certificates versus labelled, pseudo-label and bag-level baselines.

Each task (dataset, n, regime, rep) forms bags, splits them 50/50 into calibration and test bags,
calibrates every method on the calibration bags and records test coverage and set size.

Examples
    python experiments/run_sampling.py --exp main --reps 10
    python experiments/run_sampling.py --exp nsweep --reps 10 --jobs 4
    python experiments/run_sampling.py --exp msweep --reps 10 --out results/sampling_msweep.csv
    python experiments/run_sampling.py --exp units --reps 10 --jobs 4
    python experiments/run_sampling.py --exp ablation --reps 10
    python experiments/run_sampling.py --exp slack --reps 10
    python experiments/run_sampling.py --exp acs --reps 30 --jobs 4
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

from llpcp.bags import form_bags, make_cal_test, pool_embedding  # noqa: E402
from llpcp.data import DATASETS, get_model_probs  # noqa: E402
from llpcp.methods import METHOD_FUNCS, oracle  # noqa: E402
from llpcp.sampling import labelled_reference, sampling_all, sm_ablation  # noqa: E402

REGIMES = ["random", "group", "cluster", "predclass"]
ALPHA = 0.1
DELTA = 0.1
LABELLED = {"lab_crc", "lab_ucb"}
SAMPLING = {"sm_crc", "sm_ucb", "ad_crc", "ad_ucb", "wc_crc", "wc_ucb", "rc_ucb", "ad3_ucb"}
ABLATION_EXTRA = {"sm_c0", "sm_c4", "sm_noenv", "sm_nocf"}  # sm_ablation computes these and sm_ucb
ALL_METHODS = ["oracle", "lab_crc", "lab_ucb", "sm_crc", "sm_ucb", "ad_crc", "ad_ucb", "wc_crc", "wc_ucb",
               "pi_crc", "pi_ucb", "mixreg", "pseudo", "soft"]
MSWEEP_METHODS = ["oracle", "lab_ucb", "sm_ucb", "ad_ucb", "wc_ucb", "pi_ucb", "mixreg"]
MSWEEP_SIZES = [100, 200, 400, 800, 1600]
UNIT_METHODS = ["oracle", "lab_ucb", "wc_ucb", "sm_ucb", "ad_ucb", "rc_ucb", "ad3_ucb", "mixreg"]
ABLATION_METHODS = ["oracle", "lab_ucb", "sm_ucb", "sm_c0", "sm_c4", "sm_noenv", "sm_nocf"]
ACS_METHODS = ["oracle", "lab_ucb", "mixreg", "wc_ucb", "sm_ucb", "ad_ucb", "rc_ucb", "ad3_ucb"]

EXPERIMENTS = {
    "main": dict(datasets=DATASETS, ns=[8], regimes=REGIMES,
                 methods=ALL_METHODS, sizes=None),
    "nsweep": dict(datasets=["pendigits", "satimage"], ns=[2, 4, 8, 16, 32], regimes=REGIMES,
                   methods=ALL_METHODS, sizes=None),
    "msweep": dict(datasets=["fashion", "covertype"], ns=[8], regimes=["random", "group"],
                   methods=MSWEEP_METHODS, sizes=MSWEEP_SIZES),
    "units": dict(datasets=DATASETS, ns=[4, 8, 16, 32], regimes=["group"],
                  methods=UNIT_METHODS, sizes=None, out="E11_units.csv"),
    "ablation": dict(datasets=["pendigits", "satimage", "covertype"], ns=[8], regimes=["random", "group"],
                     methods=ABLATION_METHODS, sizes=None, out="E12_ablation.csv"),
    "slack": dict(datasets=DATASETS, ns=[8], regimes=["group"], methods=[], sizes=None, out="E13_slack.csv"),
    "acs": dict(datasets=["acsincome"], ns=[8, 32], regimes=["group"], methods=ACS_METHODS, sizes=None,
                out="E14_acs.csv", protocols=["same", "new"], reps=30),
}


def _bag_counts(bag, y, m, K):
    return np.bincount(bag * K + y, minlength=m * K).reshape(m, K).astype(np.int64)


def _calibrate(methods, Pc, yc, cb, counts, seed, unit=None, new_units=False):
    """Threshold for every requested method on one calibration set (unit: unit id per calibration bag)."""
    est = {}
    if LABELLED & set(methods):
        est.update(labelled_reference(Pc, yc, cb, ALPHA, DELTA, seed=seed, unit=unit, new_units=new_units))
    if ABLATION_EXTRA & set(methods):
        est.update(sm_ablation(Pc, cb, counts, ALPHA, DELTA, seed=seed))
    elif SAMPLING & set(methods):
        est.update(sampling_all(Pc, cb, counts, ALPHA, DELTA, seed=seed, unit=unit, new_units=new_units))
    for name in methods:
        if name not in est:
            est[name] = float(METHOD_FUNCS[name](Pc, cb, counts, yc, ALPHA, DELTA))
    return {name: est[name] for name in methods}


def _job(ds, regime, n, rep, methods, sizes, with_unit=False, protocol=None):
    """One task. protocol None: bags from the k-means groups. 'same' / 'new': bags from the given units
    (ds["unit"]) with the units split across calibration and test ('new') or not ('same')."""
    t0 = time.perf_counter()
    K = int(ds["K"])
    new = protocol == "new"
    if protocol is None:
        rng = np.random.default_rng([rep, n, REGIMES.index(regime), zlib.crc32(ds["name"].encode())])
        groups = None
    else:
        rng = np.random.default_rng([rep, n, 7 + int(new), zlib.crc32(ds["name"].encode())])
        groups, with_unit = ds["unit"], True
    split = make_cal_test(regime, None, ds["y"], ds["P"], n, rng, Z=ds["Z"], groups=groups,
                          return_unit=with_unit, split_units=new)
    ci, cb, ti, tb = split["cal_idx"], split["cal_bag"], split["test_idx"], split["test_bag"]
    m_cal, m_test = split["m_cal"], split["m_test"]
    cu = split.get("cal_unit")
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
            us = None if cu is None else cu[keep]
        else:
            Ps, ys, bs, counts_s, us = Pc, yc, cb, counts_c, cu
        lam = _calibrate(methods, Ps, ys, bs, counts_s, seed=rep, unit=us, new_units=new)
        extra = {} if protocol is None else dict(protocol=protocol)
        for name in methods:
            in_set = test_scores <= lam[name]
            rows.append(dict(
                dataset=ds["name"], regime=regime, n=n, rep=rep, m_cal=mc, method=name,
                lam=float(lam[name]),
                coverage=float(in_set[np.arange(len(yt)), yt].mean()),
                size=float(in_set.sum(axis=1).mean()), **extra,
            ))
    return rows, time.perf_counter() - t0, (regime, n, m_test)


def _slack_job(ds, rep, n=8):
    """Unit-level slack of the replicate bound at the labelled split-conformal threshold (group regime)."""
    K, y, P, Z = int(ds["K"]), ds["y"], ds["P"], ds["Z"]
    rng = np.random.default_rng([rep, n, REGIMES.index("group"), zlib.crc32(ds["name"].encode())])
    idx, bag, unit = form_bags("group", None, y, P, n, rng, Z=Z, return_unit=True)
    lam = oracle(P, None, None, y, ALPHA)
    inset = ((1.0 - P[idx]) <= lam).astype(float)
    onehot = np.eye(K)[y[idx]]
    ui = unit[bag]
    U = int(unit.max()) + 1
    sz = np.bincount(ui, minlength=U).astype(float)

    def unit_mean(X):
        out = np.zeros((U, K))
        np.add.at(out, ui, X)
        return out / np.maximum(sz, 1)[:, None]

    g, p, rho = unit_mean(inset), unit_mean(onehot), unit_mean(onehot * inset)
    w = (sz / sz.sum())[:, None]
    mg, mp = (w * g).sum(0), (w * p).sum(0)
    prod = np.sqrt((w * (g - mg) ** 2).sum(0) * (w * (p - mp) ** 2).sum(0))
    cov = (w * (g - mg) * (p - mp)).sum(0)
    return dict(dataset=ds["name"], rep=rep, n=n, lam=float(lam),
                coverage=float((w * rho).sum()),
                slack_per_n=float((prod - cov).sum()), bound_per_n=float(2 * prod.sum()),
                corr_mean=float(cov.sum() / prod.sum()) if prod.sum() > 0 else np.nan,
                unit_size=float(sz[sz > 0].mean()), n_units=int((sz > 0).sum()),
                acc=float((P.argmax(1) == y).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--datasets", nargs="+", default=None, choices=sorted(set(DATASETS) | {"acsincome"}))
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", default=None, help="output CSV path")
    args = parser.parse_args()

    cfg = EXPERIMENTS[args.exp]
    reps = args.reps or cfg.get("reps", 10)
    datasets = args.datasets or cfg["datasets"]
    out = args.out or os.path.join(PROJECT_ROOT, "results", cfg.get("out", f"sampling_{args.exp}.csv"))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    prepared = {}
    for name in datasets:
        t0 = time.perf_counter()
        d = get_model_probs(name, seed=0)
        prepared[name] = dict(name=name, y=d["y"], P=d["P"], K=int(d["K"]), Z=pool_embedding(d["X"]),
                              unit=d.get("unit"))
        print(f"[data] {name}: pool N={len(d['y'])} K={d['K']} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if args.exp == "slack":
        t_start = time.perf_counter()
        jobs = [(prepared[ds], rep) for ds in datasets for rep in range(reps)]
        df = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(_slack_job)(ds, rep) for ds, rep in jobs))
        df.to_csv(out, index=False)
        print(f"[slack] wrote {out} ({len(df)} rows) wall {time.perf_counter() - t_start:.1f}s", flush=True)
        print(df.groupby("dataset")[["coverage", "slack_per_n", "bound_per_n", "corr_mean", "unit_size",
                                     "acc"]].mean().round(3).to_string(), flush=True)
        return

    protocols = cfg.get("protocols") or [None]
    tasks = [(prepared[ds], reg, n, rep, proto)
             for ds in datasets for n in cfg["ns"] for reg in cfg["regimes"] for proto in protocols
             for rep in range(reps)]
    print(f"[{args.exp}] {len(tasks)} tasks, reps={reps}, jobs={args.jobs}", flush=True)

    rows, done = [], 0
    t_start = time.perf_counter()
    with_unit = args.exp == "units"
    results = Parallel(n_jobs=args.jobs, return_as="generator")(
        delayed(_job)(ds, reg, n, rep, cfg["methods"], cfg["sizes"], with_unit, proto)
        for (ds, reg, n, rep, proto) in tasks
    )
    for task_rows, secs, (regime, n, m_test) in results:
        rows.extend(task_rows)
        done += 1
        ds_name = task_rows[0]["dataset"]
        proto = task_rows[0].get("protocol", "")
        print(f"[{args.exp}] {done}/{len(tasks)} {ds_name} n={n} {regime} {proto} "
              f"rep={task_rows[0]['rep']} ({secs:.1f}s, m_test={m_test})", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"[{args.exp}] wrote {out} ({len(df)} rows) wall {time.perf_counter() - t_start:.1f}s", flush=True)
    keys = ["dataset", "n", "m_cal", "regime"] + (["protocol"] if "protocol" in df else []) + ["method"]
    summary = df.groupby(keys)[["coverage", "size"]].mean()
    print(summary.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
