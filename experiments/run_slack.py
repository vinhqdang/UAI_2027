"""Slack of the worst-case bag loss at a fixed, informative threshold.

For each dataset and bag regime, the threshold is fixed at the split-conformal
quantile computed with instance labels (level alpha). For every bag we record the
true miscoverage l_j, the worst-case loss L_j, the best-case loss, the majority
share p_j and the impurity bound min(1, 2(1 - p_j)).
"""

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from llpcp.bags import form_bags, pool_embedding  # noqa: E402
from llpcp.data import get_model_probs  # noqa: E402
from llpcp.methods import BagLayout  # noqa: E402
from llpcp.worst_case import sets_to_masks, worst_best_counts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["pendigits", "satimage", "fashion"])
    ap.add_argument("--n", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "slack_fixed.csv"))
    args = ap.parse_args()

    settings = [("random", None), ("cluster", None), ("predclass", None)]
    settings += [("purity", r) for r in (0.5, 0.75, 0.9)]
    rows = []
    for name in args.datasets:
        d = get_model_probs(name)
        y, P, K = d["y"], d["P"], d["K"]
        Z = pool_embedding(d["X"])
        s_true = 1.0 - P[np.arange(len(y)), y]
        k = math.ceil((len(y) + 1) * (1 - args.alpha))
        lam = float(np.sort(s_true)[k - 1])
        in_set = (1.0 - P) <= lam
        masks_all = sets_to_masks(in_set)
        for n in args.n:
            for regime, rho in settings:
                for rep in range(args.reps):
                    rng = np.random.default_rng([rep, n, 7, 0 if rho is None else int(rho * 100)])
                    idx, bag = form_bags(regime, None, y, P, n, rng, Z=Z, rho=rho)
                    m = int(bag.max()) + 1
                    counts = np.zeros((m, K), dtype=np.int64)
                    np.add.at(counts, (bag, y[idx]), 1)
                    sizes = counts.sum(1)
                    layout = BagLayout(bag, m)
                    mw, mb = worst_best_counts(layout.pad(masks_all[idx]), counts, sizes, K)
                    miss = ~in_set[idx, y[idx]]
                    l_true = np.bincount(bag, weights=miss, minlength=m) / sizes
                    pmax = counts.max(1) / sizes
                    for j in range(m):
                        rows.append(dict(dataset=name, regime=regime, rho=rho, n=n, rep=rep,
                                         l_true=l_true[j], L_worst=1 - mw[j] / sizes[j],
                                         L_best=1 - mb[j] / sizes[j], pmax=pmax[j],
                                         bound=min(1.0, 2 * (1 - pmax[j]))))
        print(name, "done", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
