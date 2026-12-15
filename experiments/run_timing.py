"""Experiment E4: runtime of worst/best-case bag counts.

Compares the zeta-transform implementation (vectorised over 200 bags), a per-bag
scipy max-flow loop, and brute-force enumeration (n = 6 only).

Example
    python experiments/run_timing.py --bags 200 --out results
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from llpcp.worst_case import worst_best_brute, worst_best_counts, worst_best_maxflow  # noqa: E402


def random_bags(rng, num_bags, n, K):
    """Random item masks (uniform over subsets) and random label counts summing to n."""
    masks = rng.integers(0, 1 << K, size=(num_bags, n), dtype=np.int64)
    counts = np.zeros((num_bags, K), dtype=np.int64)
    for j in range(num_bags):
        counts[j] = np.bincount(rng.integers(0, K, size=n), minlength=K)
    sizes = np.full(num_bags, n, dtype=np.int64)
    return masks, counts, sizes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bags", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    Ks = [4, 6, 8, 10, 12]
    ns = [8, 32, 128]
    rows = []
    for K in Ks:
        for n in ns:
            masks, counts, sizes = random_bags(rng, args.bags, n, K)

            zeta_times = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                worst_best_counts(masks, counts, sizes, K)
                zeta_times.append(time.perf_counter() - t0)
            rows.append(dict(K=K, n=n, method="zeta", bags=args.bags,
                             seconds=float(np.median(zeta_times))))

            flow_times = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                for j in range(args.bags):
                    worst_best_maxflow(masks[j], counts[j], K)
                flow_times.append(time.perf_counter() - t0)
            rows.append(dict(K=K, n=n, method="maxflow_loop", bags=args.bags,
                             seconds=float(np.median(flow_times))))
            print(f"K={K:2d} n={n:3d} zeta={rows[-2]['seconds']:.4f}s "
                  f"maxflow_loop={rows[-1]['seconds']:.4f}s", flush=True)

        # Brute force only for n = 6 (enumerates up to 6! labelings per bag).
        n = 6
        masks, counts, sizes = random_bags(rng, args.bags, n, K)
        brute_bags = min(args.bags, 50)
        t0 = time.perf_counter()
        for j in range(brute_bags):
            labels_sets = [[k for k in range(K) if (masks[j, i] >> k) & 1] for i in range(n)]
            worst_best_brute(labels_sets, counts[j])
        brute_total = time.perf_counter() - t0
        rows.append(dict(K=K, n=n, method="brute", bags=brute_bags, seconds=brute_total))
        print(f"K={K:2d} n=  6 brute ({brute_bags} bags)={brute_total:.4f}s", flush=True)

    df = pd.DataFrame(rows)
    df["seconds_per_bag"] = df["seconds"] / df["bags"]
    path = os.path.join(args.out, "E4_timing.csv")
    df.to_csv(path, index=False)
    print(f"wrote {path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
