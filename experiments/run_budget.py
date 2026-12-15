"""Experiment E7: budgeted worst-case method pi_budget over the sensitivity knob gamma.

Bag formation, calibration/test split and rng seeding follow llpcp.evaluate.run_setting
(rng = default_rng([rep, n, REGIME_IDS[regime], 0, 0])), so the reference methods
(oracle, pseudo, pi_crc) see the same bags as the main experiments.

Examples
    python experiments/run_budget.py                      # full E7 (50 reps)
    python experiments/run_budget.py --reps 30 --workers 2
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

from llpcp.bags import make_cal_test, pool_embedding  # noqa: E402
from llpcp.budget import BudgetBounds, pi_budget, true_hamming_fraction  # noqa: E402
from llpcp.data import get_model_probs  # noqa: E402
from llpcp.evaluate import REGIME_IDS, _bag_counts  # noqa: E402
from llpcp.methods import oracle, pi_crc, pseudo  # noqa: E402

DATASETS = ["pendigits", "satimage", "covertype", "fashion"]
REGIMES = ["random", "cluster"]
GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0]
N_BAG = 8
ALPHA = 0.1


def _evaluate(lam, Pt, yt):
    in_set = (1.0 - Pt) <= lam
    cov = float(in_set[np.arange(len(yt)), yt].mean())
    size = float(in_set.sum(axis=1).mean())
    return cov, size


def run_rep(ds, regime, rep, n=N_BAG, alpha=ALPHA):
    y, P, K = ds["y"], ds["P"], int(ds["K"])
    rng = np.random.default_rng([int(rep), int(n), REGIME_IDS[regime], 0, 0])
    split = make_cal_test(regime, None, y, P, n, rng, Z=ds["Z"], rho=None)
    ci, cb = split["cal_idx"], split["cal_bag"]
    ti, tb = split["test_idx"], split["test_bag"]
    m_cal, m_test = split["m_cal"], split["m_test"]
    Pc, yc = P[ci], y[ci]
    Pt, yt = P[ti], y[ti]
    counts_c = _bag_counts(cb, yc, m_cal, K)

    bounds = BudgetBounds(Pc, cb, counts_c)   # shares the pseudo-labels and V(mu) cache
    ham = true_hamming_fraction(yc, cb, counts_c, sig_hat=bounds.sig)
    ham_stats = dict(
        ham_mean=float(ham.mean()),
        ham_p90=float(np.percentile(ham, 90)),
        ham_max=float(ham.max()),
    )

    row_base = dict(dataset=ds["name"], regime=regime, n=n, rep=rep, alpha=alpha,
                    m_cal=m_cal, m_test=m_test, **ham_stats)

    ref = {}
    lam_or = float(oracle(Pc, cb, counts_c, yc, alpha))
    ref["oracle"] = lam_or
    ref["pseudo"] = float(pseudo(Pc, cb, counts_c, yc, alpha))
    ref["pi_crc"] = float(pi_crc(Pc, cb, counts_c, yc, alpha))

    rows = []
    for gamma in GAMMAS:
        lam_b = float(pi_budget(Pc, cb, counts_c, alpha=alpha, gamma=gamma, bounds=bounds))
        row = dict(row_base)
        row["gamma"] = gamma
        row["G"] = int(2 * np.floor(gamma * n / 2 + 1e-9))
        row["viol_cal"] = float(np.mean(np.round(ham * n) > row["G"]))
        row["budget_lam"] = lam_b
        row["budget_cov"], row["budget_size"] = _evaluate(lam_b, Pt, yt)
        for name in ("oracle", "pseudo", "pi_crc"):
            cov, size = _evaluate(ref[name], Pt, yt)
            row[f"{name}_cov"] = cov
            row[f"{name}_size"] = size
        rows.append(row)
    return rows


def _job(ds, regime, rep):
    t0 = time.perf_counter()
    out = run_rep(ds, regime, rep)
    return out, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "E7_budget.csv"))
    args = parser.parse_args()

    prepared = {}
    for name in args.datasets:
        t0 = time.perf_counter()
        m = get_model_probs(name, seed=0)
        Z = pool_embedding(m["X"]) if "cluster" in REGIMES else None
        prepared[name] = dict(name=name, y=m["y"], P=m["P"], K=m["K"], Z=Z)
        print(f"[data] {name}: pool N={len(m['y'])} K={m['K']} ({time.perf_counter() - t0:.1f}s)", flush=True)

    jobs = [(prepared[d], r, rep) for d in args.datasets for r in REGIMES for rep in range(args.reps)]
    print(f"[E7] {len(jobs)} jobs, reps={args.reps}, workers={args.workers}, gammas={GAMMAS}", flush=True)
    t_start = time.perf_counter()
    outputs = Parallel(n_jobs=args.workers)(
        delayed(_job)(ds, r, rep) for (ds, r, rep) in jobs
    )
    wall = time.perf_counter() - t_start

    rows = []
    per_job = []
    for out, sec in outputs:
        rows.extend(out)
        per_job.append(sec)
    df = pd.DataFrame(rows)
    cols = ["dataset", "regime", "n", "gamma", "G", "rep", "alpha", "m_cal", "m_test",
            "budget_cov", "budget_size", "budget_lam",
            "oracle_cov", "oracle_size", "pseudo_cov", "pseudo_size", "pi_crc_cov", "pi_crc_size",
            "ham_mean", "ham_p90", "ham_max", "viol_cal"]
    df = df[cols]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"[E7] wrote {args.out} ({len(df)} rows); wall {wall:.1f}s, "
          f"mean per rep {np.mean(per_job):.2f}s", flush=True)

    # Summary: averaged over reps.
    g = df.groupby(["dataset", "regime", "gamma"])
    summary = g[["budget_cov", "budget_size", "pi_crc_size", "pseudo_size", "oracle_size",
                 "ham_mean", "ham_p90", "ham_max"]].mean()
    summary["budget_cov_sd"] = g["budget_cov"].std()
    summary["oracle_cov"] = g["oracle_cov"].mean()
    summary["pseudo_cov"] = g["pseudo_cov"].mean()
    print(summary.round(4).to_string(), flush=True)

    # Sanity: gamma = 1 must reproduce pi_crc exactly.
    g1 = df[df.gamma == 1.0]
    print(f"[E7] gamma=1 rows: {len(g1)}; mean |budget_size - pi_crc_size| = "
          f"{np.mean(np.abs(g1['budget_size'] - g1['pi_crc_size'])):.2e}", flush=True)


if __name__ == "__main__":
    main()
