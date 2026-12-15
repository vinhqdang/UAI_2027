"""Checks for the budgeted dual bound used by pi_budget.

Run with:  python -m tests.test_budget   (or pytest tests/test_budget.py)
"""

import os
import sys
from itertools import permutations

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llpcp.budget import (  # noqa: E402
    BudgetBounds,
    bag_dual_values,
    dual_bound,
    pi_budget,
    pseudo_labels,
    true_hamming_fraction,
)
from llpcp.methods import pi_crc  # noqa: E402
from llpcp.worst_case import worst_best_brute  # noqa: E402


def _exact_budgeted(in_set, counts, sig, G):
    """Brute force m_G: min covered count over labelings with counts N and Hamming <= G."""
    counts = np.asarray(counts, dtype=np.int64)
    multiset = [k for k in range(len(counts)) for _ in range(int(counts[k]))]
    best = None
    for perm in set(permutations(multiset)):
        perm = np.asarray(perm)
        if np.sum(perm != sig) > G:
            continue
        covered = int(in_set[np.arange(len(perm)), perm].sum())
        best = covered if best is None else min(best, covered)
    return best


def check_dual_vs_bruteforce(num_instances=200, seed=0):
    rng = np.random.default_rng(seed)
    total = 0
    equal = 0
    worst_checked = 0
    for t in range(num_instances):
        K = int(rng.integers(2, 5))       # K <= 4
        n = int(rng.integers(1, 7))       # n <= 6
        counts = np.bincount(rng.integers(0, K, size=n), minlength=K).astype(np.int64)
        probs = rng.dirichlet(np.ones(K) * rng.uniform(0.2, 2.0), size=n)
        sig = pseudo_labels(probs, np.zeros(n, dtype=np.int64), counts[None, :])
        in_set = rng.random((n, K)) < rng.uniform(0.1, 0.9)

        V = bag_dual_values(in_set, sig, counts)
        labels_sets = [np.flatnonzero(row) for row in in_set]
        worst, _ = worst_best_brute(labels_sets, counts)
        # mu = 0 is the unbudgeted worst case.
        assert V[0] == worst, (t, V[0], worst)
        worst_checked += 1

        for G in range(n + 1):
            bound = dual_bound(V, G)
            exact = _exact_budgeted(in_set, counts, sig, G)
            assert 0.0 <= bound <= exact + 1e-9, (t, G, bound, exact)
            if G == n:
                assert abs(bound - worst) < 1e-9, (t, bound, worst)
            total += 1
            equal += int(abs(bound - exact) < 1e-9)
    print(f"[budget] dual bound <= exact m_G for all {total} (instance, G) pairs; "
          f"bound == exact in {equal}/{total} ({100.0 * equal / total:.1f}%); "
          f"mu=0 equals worst case in {worst_checked}/{num_instances} instances; "
          f"G=n equals worst case in all instances")
    return total, equal


def check_pi_budget_matches_pi_crc(seed=1):
    """gamma = 1 gives G = n, so the budgeted threshold must equal pi_crc."""
    rng = np.random.default_rng(seed)
    K, nb, n = 4, 30, 6
    N = nb * n
    probs = rng.dirichlet(np.ones(K), size=N)
    bag = np.repeat(np.arange(nb), n)
    # Counts are the true label counts of the bags, as in the protocol.
    y = rng.integers(0, K, size=N)
    counts = np.bincount(bag * K + y, minlength=nb * K).reshape(nb, K).astype(np.int64)
    lam_budget = pi_budget(probs, bag, counts, alpha=0.2, gamma=1.0)
    lam_crc = pi_crc(probs, bag, counts, alpha=0.2)
    assert lam_budget == lam_crc, (lam_budget, lam_crc)

    # gamma = 0 should never give a looser (larger) threshold than gamma = 1 needs to be,
    # i.e. the budgeted loss is never larger than the worst-case loss.
    bb = BudgetBounds(probs, bag, counts)
    for lam in np.linspace(0.0, 1.0, 11):
        l0 = bb.losses(lam, 0.0)
        l1 = bb.losses(lam, 1.0)
        assert np.all(l0 <= l1 + 1e-9)
    return True


def check_pseudo_labels_are_map(seed=2):
    """LSA pseudo-labels minimise sum of -log p over Sigma(N) (brute force, small bags)."""
    rng = np.random.default_rng(seed)
    for _ in range(50):
        K = int(rng.integers(2, 4))
        n = int(rng.integers(2, 6))
        counts = np.bincount(rng.integers(0, K, size=n), minlength=K).astype(np.int64)
        probs = rng.dirichlet(np.ones(K), size=n)
        sig = pseudo_labels(probs, np.zeros(n, dtype=np.int64), counts[None, :])
        multiset = [k for k in range(K) for _ in range(int(counts[k]))]
        nll = -np.log(probs + 1e-12)
        best = min(sum(nll[i, perm[i]] for i in range(n)) for perm in set(permutations(multiset)))
        got = sum(nll[i, sig[i]] for i in range(n))
        assert abs(got - best) < 1e-9
        assert np.array_equal(np.bincount(sig, minlength=K), counts)
    return True


def check_hamming_fraction(seed=3):
    rng = np.random.default_rng(seed)
    K, nb, n = 3, 10, 4
    N = nb * n
    probs = rng.dirichlet(np.ones(K), size=N)
    bag = np.repeat(np.arange(nb), n)
    y = rng.integers(0, K, size=N)
    counts = np.bincount(bag * K + y, minlength=nb * K).reshape(nb, K).astype(np.int64)
    frac = true_hamming_fraction(y, bag, counts, probs_cal=probs)
    assert frac.shape == (nb,)
    assert np.all((frac >= 0) & (frac <= 1))
    sig = pseudo_labels(probs, bag, counts)
    manual = np.array([np.mean(y[bag == j] != sig[bag == j]) for j in range(nb)])
    assert np.allclose(frac, manual)
    return True


def main():
    total, equal = check_dual_vs_bruteforce()
    check_pi_budget_matches_pi_crc()
    check_pseudo_labels_are_map()
    check_hamming_fraction()
    print("all budget tests passed")


def test_dual_vs_bruteforce():
    check_dual_vs_bruteforce()


def test_pi_budget_matches_pi_crc():
    check_pi_budget_matches_pi_crc()


def test_pseudo_labels_are_map():
    check_pseudo_labels_are_map()


def test_hamming_fraction():
    check_hamming_fraction()


if __name__ == "__main__":
    main()
