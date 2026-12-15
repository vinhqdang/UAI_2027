"""Experiment C: how much label information the bag counts reveal beyond the public model.

For each dataset, regime, bag size n and repetition, bags are formed with
llpcp.bags.form_bags (same rng seeding pattern as llpcp.evaluate.run_setting). Metrics are
computed on the items that end up in bags (leftover items dropped by form_bags have no bag,
so the bag-based attacks are undefined for them):

  acc_model     : argmax_k P_ik == y_i                              (public model only)
  acc_majority  : each item gets the majority label of its bag (ties -> lowest label)
  acc_count     : pseudo-labels from model + counts (max-likelihood, as in methods.pseudo)
  purity        : mean over bags of max_k N_jk / n_j
  info_gain     : acc_count - acc_model (label information revealed by counts beyond the model)

Examples
    python experiments/run_leakage.py
    python experiments/run_leakage.py --reps 5 --workers 2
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

from llpcp.bags import form_bags, pool_embedding  # noqa: E402
from llpcp.budget import pseudo_labels  # noqa: E402
from llpcp.data import get_model_probs  # noqa: E402
from llpcp.evaluate import REGIME_IDS, _bag_counts  # noqa: E402

DATASETS = ["pendigits", "satimage", "covertype", "fashion", "synthetic"]
REGIMES = ["random", "cluster", "predclass"]
NS = [4, 8, 16]


def _leakage_row(ds, regime, n, rep):
    y, P, K = ds["y"], ds["P"], int(ds["K"])
    rng = np.random.default_rng([int(rep), int(n), REGIME_IDS[regime], 0, 0])
    idx, bag = form_bags(regime, None, y, P, n, rng, Z=ds["Z"], rho=None)
    nb = int(bag.max()) + 1
    yi = y[idx]
    Pi = P[idx]
    counts = _bag_counts(bag, yi, nb, K)
    sizes = counts.sum(axis=1)

    acc_model = float(np.mean(Pi.argmax(axis=1) == yi))

    majority = counts.argmax(axis=1)              # ties -> lowest label index
    acc_majority = float(np.mean(majority[bag] == yi))

    sig = pseudo_labels(Pi, bag, counts)
    acc_count = float(np.mean(sig == yi))

    purity = float(np.mean(counts.max(axis=1) / sizes))

    return dict(
        dataset=ds["name"], regime=regime, n=n, rep=rep,
        n_items=len(idx), n_bags=nb,
        acc_model=acc_model, acc_majority=acc_majority, acc_count=acc_count,
        purity=purity, info_gain=acc_count - acc_model,
    )


def _job(ds, regime, n, rep):
    t0 = time.perf_counter()
    row = _leakage_row(ds, regime, n, rep)
    row["seconds"] = time.perf_counter() - t0
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "leakage.csv"))
    args = parser.parse_args()

    prepared = {}
    for name in args.datasets:
        t0 = time.perf_counter()
        m = get_model_probs(name, seed=0)
        Z = pool_embedding(m["X"]) if "cluster" in REGIMES else None
        prepared[name] = dict(name=name, y=m["y"], P=m["P"], K=m["K"], Z=Z)
        print(f"[data] {name}: pool N={len(m['y'])} K={m['K']} ({time.perf_counter() - t0:.1f}s)", flush=True)

    jobs = [(prepared[d], r, n, rep) for d in args.datasets for r in REGIMES
            for n in NS for rep in range(args.reps)]
    print(f"[C] {len(jobs)} jobs, reps={args.reps}, workers={args.workers}", flush=True)
    t_start = time.perf_counter()
    rows = Parallel(n_jobs=args.workers)(
        delayed(_job)(ds, r, n, rep) for (ds, r, n, rep) in jobs
    )
    wall = time.perf_counter() - t_start

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"[C] wrote {args.out} ({len(df)} rows); wall {wall:.1f}s", flush=True)

    metrics = ["acc_model", "acc_majority", "acc_count", "info_gain", "purity"]
    summary = df.groupby(["dataset", "regime", "n"])[metrics].mean()
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
