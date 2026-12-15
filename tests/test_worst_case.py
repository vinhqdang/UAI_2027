"""Consistency checks for the worst/best-case bag counts.

Run with:  python -m tests.test_worst_case   (or pytest tests/test_worst_case.py)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llpcp.worst_case import (  # noqa: E402
    sets_to_masks,
    worst_best_brute,
    worst_best_counts,
    worst_best_maxflow,
)


def _random_instance(rng, K, n):
    counts = np.bincount(rng.integers(0, K, size=n), minlength=K).astype(np.int64)
    in_set = rng.random((n, K)) < rng.uniform(0.1, 0.9)
    return in_set, counts


def check_zeta_flow_brute(num_instances=300, seed=0):
    rng = np.random.default_rng(seed)
    for t in range(num_instances):
        K = int(rng.integers(2, 6))
        n = int(rng.integers(1, 7))
        in_set, counts = _random_instance(rng, K, n)
        masks = sets_to_masks(in_set)[None, :]
        mw, mb = worst_best_counts(masks, counts[None, :], np.array([n]), K)
        fw, fb = worst_best_maxflow(masks[0], counts, K)
        labels_sets = [np.flatnonzero(row) for row in in_set]
        bw, bb = worst_best_brute(labels_sets, counts)
        assert int(mw[0]) == fw == bw, (t, mw[0], fw, bw, counts, in_set)
        assert int(mb[0]) == fb == bb, (t, mb[0], fb, bb, counts, in_set)
    return num_instances


def check_batch_matches_single(seed=1):
    """Vectorised evaluation over several bags of unequal size equals per-bag evaluation."""
    rng = np.random.default_rng(seed)
    K = 4
    bags = []
    for _ in range(20):
        n = int(rng.integers(1, 7))
        in_set, counts = _random_instance(rng, K, n)
        bags.append((sets_to_masks(in_set), counts, n))
    nmax = max(b[2] for b in bags)
    masks = np.full((len(bags), nmax), -1, dtype=np.int64)
    counts = np.zeros((len(bags), K), dtype=np.int64)
    sizes = np.zeros(len(bags), dtype=np.int64)
    for j, (mk, cn, n) in enumerate(bags):
        masks[j, :n] = mk
        counts[j] = cn
        sizes[j] = n
    mw, mb = worst_best_counts(masks, counts, sizes, K)
    for j, (mk, cn, n) in enumerate(bags):
        fw, fb = worst_best_maxflow(mk, cn, K)
        assert int(mw[j]) == fw and int(mb[j]) == fb
    return len(bags)


def check_monotone_in_lambda(num_instances=200, seed=2):
    """Per-bag worst/best counts are nondecreasing in lam (sets are nested)."""
    rng = np.random.default_rng(seed)
    for _ in range(num_instances):
        K = int(rng.integers(2, 6))
        n = int(rng.integers(1, 7))
        scores = rng.random((n, K))
        _, counts = _random_instance(rng, K, n)
        lams = np.sort(rng.random(15))
        prev_w = prev_b = None
        for lam in lams:
            masks = sets_to_masks(scores <= lam)[None, :]
            mw, mb = worst_best_counts(masks, counts[None, :], np.array([n]), K)
            if prev_w is not None:
                assert mw[0] >= prev_w and mb[0] >= prev_b
            prev_w, prev_b = int(mw[0]), int(mb[0])
    return num_instances


def check_true_count_within_bounds(num_instances=300, seed=3):
    """The count of true-label covered items lies in [mworst, mbest] for a consistent labeling."""
    rng = np.random.default_rng(seed)
    for _ in range(num_instances):
        K = int(rng.integers(2, 6))
        n = int(rng.integers(1, 7))
        in_set, counts = _random_instance(rng, K, n)
        true_labels = rng.permutation(np.repeat(np.arange(K), counts))
        covered = int(in_set[np.arange(n), true_labels].sum())
        masks = sets_to_masks(in_set)[None, :]
        mw, mb = worst_best_counts(masks, counts[None, :], np.array([n]), K)
        assert mw[0] <= covered <= mb[0]
    return num_instances


def main():
    print("zeta == maxflow == brute:", check_zeta_flow_brute(), "instances ok")
    print("batched == per-bag maxflow:", check_batch_matches_single(), "bags ok")
    print("monotone in lam:", check_monotone_in_lambda(), "instances ok")
    print("true count in [mworst, mbest]:", check_true_count_within_bounds(), "instances ok")
    print("ALL TESTS PASSED")


def test_zeta_flow_brute():
    check_zeta_flow_brute()


def test_batch_matches_single():
    check_batch_matches_single()


def test_monotone_in_lambda():
    check_monotone_in_lambda()


def test_true_count_within_bounds():
    check_true_count_within_bounds()


if __name__ == "__main__":
    main()
