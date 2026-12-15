"""Run experiments E1, E2, E3 and E5 from docs/DESIGN.md.

Examples
    python experiments/run_main.py --exp E1 --reps 100
    python experiments/run_main.py --exp E2 --reps 100 --datasets pendigits synthetic
    python experiments/run_main.py --exp E3 --reps 100
    python experiments/run_main.py --exp E5 --reps 100 --out results/smoke
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from llpcp.bags import pool_embedding  # noqa: E402
from llpcp.data import DATASETS, WEAK_DATASETS, get_model_probs  # noqa: E402
from llpcp.evaluate import run_setting  # noqa: E402

ALL_REGIMES = ["random", "cluster", "predclass"]

EXPERIMENTS = {
    # E1: main table, all datasets x regimes at n=8, alpha=0.1.
    "E1": dict(
        datasets=DATASETS,
        regimes=ALL_REGIMES,
        ns=[8],
        rhos=[None],
        alphas=[0.1],
        slack=False,
        outfile="E1_main.csv",
    ),
    # E2: bag size sweep for two datasets, random and cluster regimes.
    "E2": dict(
        datasets=["pendigits", "synthetic"],
        regimes=["random", "cluster", "predclass"],
        ns=[1, 2, 4, 8, 16, 32, 64],
        rhos=[None],
        alphas=[0.1],
        slack=False,
        outfile="E2_nsweep.csv",
    ),
    # E3: purity sweep at n=16, plus per-bag slack for pi_crc thresholds.
    "E3": dict(
        datasets=["pendigits", "synthetic"],
        regimes=["purity"],
        ns=[16],
        rhos=[0.0, 0.25, 0.5, 0.75, 0.9, 1.0],
        alphas=[0.1],
        slack=True,
        outfile="E3_purity.csv",
    ),
    # E5: alpha sweep at n=8, random and cluster regimes.
    "E5": dict(
        datasets=DATASETS,
        regimes=["random", "cluster"],
        ns=[8],
        rhos=[None],
        alphas=[0.05, 0.1, 0.2],
        slack=False,
        outfile="E5_alpha.csv",
    ),
    # E6: weak classifiers (trained on few points), all regimes at n=8.
    "E6": dict(
        datasets=WEAK_DATASETS,
        regimes=ALL_REGIMES,
        ns=[8],
        rhos=[None],
        alphas=[0.1],
        slack=False,
        outfile="E6_weak.csv",
    ),
}


def _job(ds, regime, n, rho, rep, alphas, delta, want_slack):
    return run_setting(ds, regime, n, rho, rep, alphas, delta, want_slack=want_slack)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--datasets", nargs="+", default=None, choices=DATASETS + WEAK_DATASETS)
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results"))
    args = parser.parse_args()

    cfg = EXPERIMENTS[args.exp]
    datasets = args.datasets or cfg["datasets"]
    os.makedirs(args.out, exist_ok=True)

    # Prepare datasets (model training is cached in data_cache/).
    prepared = {}
    for name in datasets:
        t0 = time.perf_counter()
        m = get_model_probs(name, seed=0)
        Z = pool_embedding(m["X"]) if "cluster" in cfg["regimes"] else None
        prepared[name] = dict(name=name, y=m["y"], P=m["P"], K=m["K"], Z=Z)
        print(f"[data] {name}: pool N={len(m['y'])} K={m['K']} ({time.perf_counter() - t0:.1f}s)", flush=True)

    jobs = []
    for name in datasets:
        for regime in cfg["regimes"]:
            for n in cfg["ns"]:
                for rho in cfg["rhos"]:
                    for rep in range(args.reps):
                        jobs.append((prepared[name], regime, n, rho, rep))
    print(f"[{args.exp}] {len(jobs)} jobs, reps={args.reps}, workers={args.workers}", flush=True)

    t_start = time.perf_counter()
    outputs = Parallel(n_jobs=args.workers)(
        delayed(_job)(ds, regime, n, rho, rep, cfg["alphas"], args.delta, cfg["slack"])
        for (ds, regime, n, rho, rep) in jobs
    )
    wall = time.perf_counter() - t_start

    rows, slack = [], []
    for r, s in outputs:
        rows.extend(r)
        slack.extend(s)
    df = pd.DataFrame(rows)
    keep = ["dataset", "regime", "n", "rho", "alpha", "method", "rep", "coverage", "size", "certified"]
    df = df[keep + ["lam", "seconds"]]
    out_path = os.path.join(args.out, cfg["outfile"])
    df.to_csv(out_path, index=False)
    print(f"[{args.exp}] wrote {out_path} ({len(df)} rows)", flush=True)

    if cfg["slack"]:
        sdf = pd.DataFrame(slack)
        spath = os.path.join(args.out, "E3_slack.csv")
        sdf.to_csv(spath, index=False)
        print(f"[{args.exp}] wrote {spath} ({len(sdf)} rows)", flush=True)

    per_rep = wall / max(1, args.reps)
    print(f"[{args.exp}] wall time {wall:.1f}s; {wall / len(jobs):.2f}s per job "
          f"(4-worker wall per repetition across all settings: {per_rep:.2f}s)", flush=True)
    summary = df.groupby(["dataset", "regime", "n", "rho", "alpha", "method"], dropna=False)[["coverage", "size"]].mean()
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
