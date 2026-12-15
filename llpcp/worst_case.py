"""Worst-case and best-case label-consistent coverage counts for label-proportion bags.

Notation (see docs/DESIGN.md): each calibration item i has a prediction set C_i,
encoded as a bitmask over K labels. For a bag with label counts N (N_k items of
label k, n = sum_k N_k), the minimum and maximum number of items whose true label
lies in their set, over all labelings consistent with N, are

    m = max_U ( N(U) - n + f(U) ),   f(U) = #{i : U subset of C_i}      (worst)
    M = n + min_T ( N(T) - g(T) ),   g(T) = #{i : C_i subset of T}      (best)

where U and T range over subsets of [K], N(U) = sum_{k in U} N_k. The best case
uses the substitution T = complement(U) of the DESIGN.md formula.
"""

from itertools import permutations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow


def sets_to_masks(in_set):
    """Convert a boolean array (..., K) into int64 bitmasks (bit k set iff label k is in the set)."""
    in_set = np.asarray(in_set, dtype=bool)
    K = in_set.shape[-1]
    weights = np.left_shift(np.int64(1), np.arange(K, dtype=np.int64))
    return (in_set.astype(np.int64) * weights).sum(axis=-1)


def _subset_indicator(K):
    """Matrix A of shape (2^K, K) with A[U, k] = 1 iff k is in U."""
    U = np.arange(1 << K, dtype=np.int64)
    return ((U[:, None] >> np.arange(K, dtype=np.int64)[None, :]) & 1).astype(np.int64)


def _superset_sum(h, K):
    """In-place superset-sum (zeta) transform along the last axis of h, shape (m, 2^K)."""
    m = h.shape[0]
    f = h.copy()
    for b in range(K):
        v = f.reshape(m, 1 << (K - b - 1), 2, 1 << b)
        v[:, :, 0, :] += v[:, :, 1, :]
    return f


def _subset_sum(h, K):
    """Subset-sum (zeta) transform along the last axis of h, shape (m, 2^K)."""
    m = h.shape[0]
    g = h.copy()
    for b in range(K):
        v = g.reshape(m, 1 << (K - b - 1), 2, 1 << b)
        v[:, :, 1, :] += v[:, :, 0, :]
    return g


def worst_best_counts(masks, counts, sizes, K):
    """Worst- and best-case number of covered items for every bag.

    Parameters
    ----------
    masks : int array (m, nmax), bitmask of each item's prediction set; -1 marks absent items.
    counts : int array (m, K), label counts N_jk of each bag.
    sizes : int array (m,), bag sizes n_j (must equal counts.sum(1)).
    K : number of labels.

    Returns
    -------
    mworst, mbest : int64 arrays (m,), min and max over labelings consistent with counts.
    mworst is clipped at zero from below.
    """
    masks = np.asarray(masks, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    m = masks.shape[0]
    S = 1 << K

    # Histogram of item masks per bag over 2^K masks.
    valid = masks >= 0
    bag_ids = np.broadcast_to(np.arange(m, dtype=np.int64)[:, None], masks.shape)[valid]
    flat = bag_ids * S + masks[valid]
    h = np.bincount(flat, minlength=m * S).reshape(m, S).astype(np.int64)

    A = _subset_indicator(K)            # (2^K, K)
    Nvec = counts @ A.T                 # (m, 2^K): N(U) for every U

    f = _superset_sum(h, K)             # f[U] = #{i: U subset of C_i}
    worst = np.max(Nvec - sizes[:, None] + f, axis=1)
    worst = np.maximum(worst, 0)

    g = _subset_sum(h, K)               # g[T] = #{i: C_i subset of T}
    # Best case, with T = complement of U: M = n + min_T (N(T) - g(T)).
    best = sizes + np.min(Nvec - g, axis=1)
    return worst.astype(np.int64), best.astype(np.int64)


def worst_best_maxflow(mask_row, counts, K):
    """Worst- and best-case covered count for one bag via max-flow (cross-check).

    Worst case: maximise the number of items assigned a label outside their set,
    subject to label usage at most N_k (a bipartite flow). The worst-case covered
    count is n minus that maximum. Best case: maximise the number of items assigned
    a label inside their set under the same capacities.
    """
    mask_row = np.asarray(mask_row, dtype=np.int64)
    mask_row = mask_row[mask_row >= 0]
    counts = np.asarray(counts, dtype=np.int64)
    n = int(mask_row.shape[0])

    def _max_matching(agree):
        src, snk = 0, K + n + 1
        rows, cols, caps = [], [], []
        for k in range(K):
            if counts[k] > 0:
                rows.append(src)
                cols.append(1 + k)
                caps.append(int(counts[k]))
        for i in range(n):
            item_node = K + 1 + i
            for k in range(K):
                inside = (mask_row[i] >> k) & 1
                if (inside == 1) == agree:
                    rows.append(1 + k)
                    cols.append(item_node)
                    caps.append(1)
            rows.append(item_node)
            cols.append(snk)
            caps.append(1)
        num_nodes = K + n + 2
        graph = csr_matrix(
            (np.asarray(caps, dtype=np.int32), (np.asarray(rows), np.asarray(cols))),
            shape=(num_nodes, num_nodes),
        )
        return int(maximum_flow(graph, src, snk).flow_value)

    disagree_matching = _max_matching(agree=False)
    agree_matching = _max_matching(agree=True)
    mworst = n - disagree_matching
    mbest = agree_matching
    return max(mworst, 0), mbest


def worst_best_brute(labels_sets, counts):
    """Brute-force worst and best covered counts by enumerating distinct labelings.

    labels_sets : sequence of n iterables of labels (prediction sets of the items).
    counts : length-K label counts of the bag.
    Only intended for small n (n <= 7).
    """
    counts = np.asarray(counts, dtype=np.int64)
    sets = [frozenset(int(k) for k in s) for s in labels_sets]
    multiset = [k for k in range(len(counts)) for _ in range(int(counts[k]))]
    if len(multiset) != len(sets):
        raise ValueError("counts must sum to the number of items")
    worst, best = None, None
    for perm in set(permutations(multiset)):
        covered = sum(1 for lab, s in zip(perm, sets) if lab in s)
        worst = covered if worst is None else min(worst, covered)
        best = covered if best is None else max(best, covered)
    return int(worst), int(best)
