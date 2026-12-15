"""Threshold selection from label proportions with sampling-based (CS) and worst-case (Hall) certificates.

For a threshold lam the prediction set of an instance is {k : 1 - p_k <= lam}. For bag j and label k,
A_jk counts the instances whose set contains k and B_jk counts the label k. Per bag:
  * CS certificate W_j (cs_cert): cross-fitted penalised estimate, unbiased for a bound on coverage
    under the bag sampling model (instances i.i.d. within a bag).
  * Hall certificate H_j: worst-case covered fraction over labelings consistent with the counts.
Selection cross-fits certificate parameters over two folds of calibration bags, forms a monotone
envelope over the threshold grid and returns the smallest lam whose lower confidence bound on
coverage stays at least 1 - alpha.
"""

import math

import numpy as np
from scipy.stats import norm

from .methods import BagLayout
from .worst_case import sets_to_masks, worst_best_counts


def cs_params(A, B, n, c=1.0):
    """Per-label parameters (g0, p0, t) of the CS certificate, fitted on a training fold."""
    g0 = A.mean(0) / n
    p0 = B.mean(0) / n
    vg = np.maximum((A * (A - 1)).mean(0) / (n * (n - 1)) - g0 ** 2, 0)
    vp = np.maximum((B * (B - 1)).mean(0) / (n * (n - 1)) - p0 ** 2, 0)
    t = np.sqrt((vp + c * p0 * (1 - p0) / n + 1e-9) / (vg + c * g0 * (1 - g0) / n + 1e-9))
    return g0, p0, t


def cs_cert(A, B, n, g0, p0, t):
    """CS certificate W_j = sum_k [A B / n - (n-1) pen] for each bag (rows of A and B)."""
    g2 = A * (A - 1) / (n * (n - 1))
    p2 = B * (B - 1) / (n * (n - 1))
    pen = (g0 * B / n + p0 * A / n - g0 * p0
           + 0.5 * t * (g2 - 2 * g0 * A / n + g0 ** 2)
           + 0.5 / t * (p2 - 2 * p0 * B / n + p0 ** 2))
    return (A * B / n - (n - 1) * pen).sum(1)


def threshold_grid(S, n_min=240, n_all=400):
    """Ascending grid of candidate thresholds: score quantiles per instance minimum and over all entries."""
    S = np.asarray(S, dtype=float)
    q_min = np.quantile(S.min(1), np.linspace(0.2, 1, n_min + 1))
    q_all = np.quantile(S.ravel(), np.linspace(0.02, 1, n_all))
    return np.unique(np.concatenate([q_min, q_all, [1.0001]]))


def _folds(m, seed):
    """Random half split of the m bags into two boolean masks."""
    perm = np.random.default_rng(seed).permutation(m)
    f1 = np.zeros(m, dtype=bool)
    f1[perm[: m // 2]] = True
    return f1, ~f1


def certificates(S, bag, counts, n, grid, f1, f2, hall_every=4, need_hall=True):
    """CS and Hall certificates of every bag at every grid threshold.

    S : (N, K) scores 1 - p of the calibration instances; bag : (N,) bag ids in 0..m-1;
    counts : (m, K) label counts; n : bag size; f1, f2 : boolean masks over the m bags.
    Returns Wc, Hc with shape (len(grid), m). Hc is None when need_hall is False.
    Hall values are computed at grid indices 0, hall_every, ... and the last index, and
    forward-filled (coverage is monotone in lam, so this is a valid lower value).
    """
    S = np.asarray(S, dtype=float)
    bag = np.asarray(bag, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    m, K = counts.shape
    L = len(grid)

    Wc = np.zeros((L, m))
    for i, lam in enumerate(grid):
        A = np.zeros((m, K), dtype=np.int64)
        np.add.at(A, bag, (S <= lam).astype(np.int64))
        W = np.zeros(m)
        for tr, ev in ((f1, f2), (f2, f1)):
            W[ev] = cs_cert(A[ev], counts[ev], n, *cs_params(A[tr], counts[tr], n))
        Wc[i] = W

    if not need_hall:
        return Wc, None

    comp = np.arange(0, L, hall_every)
    if comp[-1] != L - 1:
        comp = np.append(comp, L - 1)
    layout = BagLayout(bag, m)
    sizes = counts.sum(1)
    Hcomp = np.empty((len(comp), m))
    for j, i in enumerate(comp):
        masks = sets_to_masks(S <= grid[i])
        Hcomp[j] = worst_best_counts(layout.pad(masks), counts, sizes, K)[0] / n
    pos = np.searchsorted(comp, np.arange(L), side="right") - 1
    return Wc, Hcomp[pos]


def select_index(Wc, Hc, f1, f2, alpha, z, use_cs=True, use_hall=True):
    """Index of the chosen threshold on the grid (L-1 if no threshold meets the target).

    Wc, Hc : (L, mc) certificates of the mc calibration bags on the ascending grid; Hc may be None
    when use_hall is False. For each evaluation fold the certificate (CS or Hall, at any index up
    to i) with the best training-fold score is used at grid index i; the lower bound
    mean - z * std / sqrt(mc) is then walked down from the largest threshold.
    """
    L, mc = Wc.shape
    V = np.zeros((L, mc))
    for tr, te in ((f1, f2), (f2, f1)):
        sc_w = Wc[:, tr].mean(1) - Wc[:, tr].std(1) / math.sqrt(tr.sum()) if use_cs else np.full(L, -np.inf)
        sc_h = Hc[:, tr].mean(1) if use_hall else np.full(L, -np.inf)
        best, src = -np.inf, (Wc, 0)
        for i in range(L):
            if sc_w[i] > best:
                best, src = sc_w[i], (Wc, i)
            if sc_h[i] > best:
                best, src = sc_h[i], (Hc, i)
            V[i, te] = src[0][src[1]][te]

    lcb = V.mean(1) - z * V.std(1, ddof=1) / math.sqrt(mc)
    i = L - 1
    while i > 0 and lcb[i - 1] >= 1 - alpha:
        i -= 1
    return i if lcb[i] >= 1 - alpha else L - 1


def _setup(probs_cal, bag_index, counts, seed):
    S = 1.0 - np.asarray(probs_cal, dtype=float)
    bag = np.asarray(bag_index, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    n = int(counts.sum(1)[0])
    f1, f2 = _folds(counts.shape[0], seed)
    return S, bag, counts, n, f1, f2


def sm_crc(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1, seed=0):
    """CS certificate, no confidence slack (z = 0)."""
    S, bag, counts, n, f1, f2 = _setup(probs_cal, bag_index, counts, seed)
    grid = threshold_grid(S)
    Wc, _ = certificates(S, bag, counts, n, grid, f1, f2, need_hall=False)
    return float(grid[select_index(Wc, None, f1, f2, alpha, 0.0, use_hall=False)])


def sm_ucb(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1, seed=0):
    """CS certificate with a one-sided normal confidence slack at level delta."""
    S, bag, counts, n, f1, f2 = _setup(probs_cal, bag_index, counts, seed)
    grid = threshold_grid(S)
    Wc, _ = certificates(S, bag, counts, n, grid, f1, f2, need_hall=False)
    z = norm.ppf(1.0 - delta)
    return float(grid[select_index(Wc, None, f1, f2, alpha, z, use_hall=False)])


def ad_crc(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1, seed=0):
    """Best of CS and Hall certificates, no confidence slack (z = 0)."""
    S, bag, counts, n, f1, f2 = _setup(probs_cal, bag_index, counts, seed)
    grid = threshold_grid(S)
    Wc, Hc = certificates(S, bag, counts, n, grid, f1, f2)
    return float(grid[select_index(Wc, Hc, f1, f2, alpha, 0.0)])


def ad_ucb(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1, seed=0):
    """Best of CS and Hall certificates with a one-sided normal confidence slack at level delta."""
    S, bag, counts, n, f1, f2 = _setup(probs_cal, bag_index, counts, seed)
    grid = threshold_grid(S)
    Wc, Hc = certificates(S, bag, counts, n, grid, f1, f2)
    z = norm.ppf(1.0 - delta)
    return float(grid[select_index(Wc, Hc, f1, f2, alpha, z)])


def sampling_all(P_cal, bag_cal, counts_cal, alpha, delta=0.1, seed=0):
    """sm_crc, sm_ucb, ad_crc and ad_ucb computed from one set of certificates."""
    S, bag, counts, n, f1, f2 = _setup(P_cal, bag_cal, counts_cal, seed)
    grid = threshold_grid(S)
    Wc, Hc = certificates(S, bag, counts, n, grid, f1, f2)
    z = norm.ppf(1.0 - delta)
    return {
        "sm_crc": float(grid[select_index(Wc, None, f1, f2, alpha, 0.0, use_hall=False)]),
        "sm_ucb": float(grid[select_index(Wc, None, f1, f2, alpha, z, use_hall=False)]),
        "ad_crc": float(grid[select_index(Wc, Hc, f1, f2, alpha, 0.0)]),
        "ad_ucb": float(grid[select_index(Wc, Hc, f1, f2, alpha, z)]),
    }


def labelled_reference(P_cal, y_cal, bag_cal, alpha, delta=0.1, seed=0):
    """Same selection procedure with the true per-bag coverage (needs labels) as the certificate."""
    S = 1.0 - np.asarray(P_cal, dtype=float)
    y = np.asarray(y_cal, dtype=np.int64)
    bag = np.asarray(bag_cal, dtype=np.int64)
    m = int(bag.max()) + 1
    n = int(np.bincount(bag, minlength=m)[0])
    f1, f2 = _folds(m, seed)
    grid = threshold_grid(S)
    Lc = np.empty((len(grid), m))
    rows = np.arange(len(y))
    for i, lam in enumerate(grid):
        covered = (S <= lam)[rows, y].astype(float)
        Lc[i] = np.bincount(bag, weights=covered, minlength=m) / n
    z = norm.ppf(1.0 - delta)
    return {
        "lab_crc": float(grid[select_index(Lc, None, f1, f2, alpha, 0.0, use_hall=False)]),
        "lab_ucb": float(grid[select_index(Lc, None, f1, f2, alpha, z, use_hall=False)]),
    }
