"""Threshold-selection methods for conformal prediction from label proportions.

Every method takes
    probs_cal : (N, K) predicted probabilities of calibration items
    bag_index : (N,) int bag id of each calibration item, in 0..m-1
    counts    : (m, K) label counts of each bag
    y_cal     : (N,) true labels (used only by the oracle)
    alpha, delta : miscoverage level and PAC confidence
and returns a threshold lam on the LAC score s = 1 - p. The prediction set is
{k : 1 - p_k <= lam}.
"""

import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

from .worst_case import sets_to_masks, worst_best_counts

METHODS = ["oracle", "pi_crc", "pi_ucb", "pseudo", "soft", "mixreg"]


# ---------------------------------------------------------------- helpers

def _lam_max():
    return 1.0 + 1e-9


def _candidates(scores):
    """Sorted unique candidate thresholds: all score values plus lam_max."""
    return np.unique(np.concatenate([np.ravel(scores), [_lam_max()]]))


def _smallest_true(cands, cond):
    """Smallest candidate satisfying a monotone (False ... True) predicate, by bisection.

    Returns lam_max (the last candidate) when the predicate is never satisfied.
    """
    lo, hi = 0, len(cands) - 1
    if not cond(cands[hi]):
        return cands[hi]
    while lo < hi:
        mid = (lo + hi) // 2
        if cond(cands[mid]):
            hi = mid
        else:
            lo = mid + 1
    return cands[lo]


def _split_quantile(scores, alpha):
    """Split-conformal quantile of scores at level ceil((N+1)(1-alpha))/N."""
    N = len(scores)
    k = math.ceil((N + 1) * (1.0 - alpha))
    if k > N:
        return _lam_max()
    return float(np.sort(scores)[k - 1])


class BagLayout:
    """Maps items to a padded (m, nmax) array of per-item masks, grouped by bag."""

    def __init__(self, bag_index, m):
        bag_index = np.asarray(bag_index, dtype=np.int64)
        self.m = m
        self.sizes = np.bincount(bag_index, minlength=m).astype(np.int64)
        order = np.argsort(bag_index, kind="stable")
        sorted_bags = bag_index[order]
        starts = np.concatenate([[0], np.cumsum(self.sizes)[:-1]])
        pos = np.arange(len(bag_index)) - starts[sorted_bags]
        self.order = order
        self.rows = sorted_bags
        self.cols = pos
        self.nmax = int(self.sizes.max()) if m > 0 else 0

    def pad(self, masks):
        out = np.full((self.m, self.nmax), -1, dtype=np.int64)
        out[self.rows, self.cols] = masks[self.order]
        return out


def bag_loss_fn(probs_cal, bag_index, counts, K):
    """Return a function lam -> per-bag worst-case loss L_j = 1 - m_j(lam) / n_j."""
    m = counts.shape[0]
    layout = BagLayout(bag_index, m)
    sizes = counts.sum(axis=1).astype(np.int64)
    scores = 1.0 - probs_cal

    def losses(lam):
        masks = sets_to_masks(scores <= lam)
        mworst, _ = worst_best_counts(layout.pad(masks), counts, sizes, K)
        return 1.0 - mworst / sizes

    return losses


# ---------------------------------------------------------------- methods

def oracle(probs_cal, bag_index, counts, y_cal, alpha, delta=0.1):
    """Split conformal on the true instance labels (reference, uses y_cal)."""
    probs_cal = np.asarray(probs_cal)
    y_cal = np.asarray(y_cal, dtype=np.int64)
    s_true = 1.0 - probs_cal[np.arange(len(y_cal)), y_cal]
    return _split_quantile(s_true, alpha)


def pi_crc(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1):
    """Conformal risk control on the bag-level worst-case loss L_j."""
    counts = np.asarray(counts, dtype=np.int64)
    K = counts.shape[1]
    m = counts.shape[0]
    losses = bag_loss_fn(probs_cal, bag_index, counts, K)
    scores = 1.0 - np.asarray(probs_cal)

    def cond(lam):
        rhat = float(np.mean(losses(lam)))
        return (m / (m + 1.0)) * rhat + 1.0 / (m + 1.0) <= alpha

    return _smallest_true(_candidates(scores), cond)


def pi_ucb(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1):
    """PAC bound: Rhat(lam) + sqrt(log(1/delta) / (2m)) <= alpha."""
    counts = np.asarray(counts, dtype=np.int64)
    K = counts.shape[1]
    m = counts.shape[0]
    losses = bag_loss_fn(probs_cal, bag_index, counts, K)
    scores = 1.0 - np.asarray(probs_cal)
    slack =math.sqrt(math.log(1.0 / delta) / (2.0 * m))

    def cond(lam):
        rhat = float(np.mean(losses(lam)))
        return rhat + slack <= alpha

    return _smallest_true(_candidates(scores), cond)


def pseudo(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1):
    """Maximum-likelihood pseudo-labels consistent with bag counts, then split CP."""
    probs_cal = np.asarray(probs_cal)
    bag_index = np.asarray(bag_index, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    N, K = probs_cal.shape
    m = counts.shape[0]
    order = np.argsort(bag_index, kind="stable")
    sizes = np.bincount(bag_index, minlength=m)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    pseudo_labels = np.empty(N, dtype=np.int64)
    log_p = -np.log(probs_cal + 1e-12)
    for j in range(m):
        items = order[starts[j]:starts[j] + sizes[j]]
        if len(items) == 0:
            continue
        slots = np.repeat(np.arange(K), counts[j])
        cost = log_p[np.ix_(items, slots)]
        rows, cols = linear_sum_assignment(cost)
        pseudo_labels[items[rows]] = slots[cols]
    s_pseudo = 1.0 - probs_cal[np.arange(N), pseudo_labels]
    return _split_quantile(s_pseudo, alpha)


def soft(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1, iters=50):
    """Sinkhorn rescaling of probabilities within each bag to match counts, then
    smallest threshold whose estimated mean coverage reaches 1 - alpha."""
    probs_cal = np.asarray(probs_cal, dtype=float)
    bag_index = np.asarray(bag_index, dtype=np.int64)
    counts = np.asarray(counts, dtype=float)
    N, K = probs_cal.shape
    m = counts.shape[0]
    B = csr_matrix((np.ones(N), (bag_index, np.arange(N))), shape=(m, N))

    Q = probs_cal + 1e-12
    for _ in range(iters):
        colsum = B @ Q                                    # (m, K)
        scale = np.where(colsum > 0, counts / np.where(colsum > 0, colsum, 1.0), 0.0)
        Q = Q * scale[bag_index]
        rowsum = Q.sum(axis=1)
        Q = Q / np.where(rowsum > 0, rowsum, 1.0)[:, None]

    scores = 1.0 - probs_cal

    def cond(lam):
        cov = np.sum(Q * (scores <= lam), axis=1).mean()
        return cov >= 1.0 - alpha

    return _smallest_true(_candidates(scores), cond)


def mixreg(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1):
    """Mixture-regression estimator (CP-LLP style, assumes X|Y is bag-invariant)."""
    probs_cal = np.asarray(probs_cal, dtype=float)
    bag_index = np.asarray(bag_index, dtype=np.int64)
    counts = np.asarray(counts, dtype=float)
    N, K = probs_cal.shape
    m = counts.shape[0]
    sizes = counts.sum(axis=1)
    Pi = counts / sizes[:, None]                          # (m, K) proportion matrix
    pibar = Pi.mean(axis=0)
    B = csr_matrix((np.ones(N), (bag_index, np.arange(N))), shape=(m, N))
    scores = 1.0 - probs_cal

    def cov_estimate(lam):
        inside = (scores <= lam).astype(float)
        F = (B @ inside) / sizes[:, None]                 # (m, K): f_jk(lam)
        coef = np.linalg.lstsq(Pi, F, rcond=None)[0]      # (K, K); column k = beta_k
        c = np.diag(coef)
        return float(np.sum(pibar * np.clip(c, 0.0, 1.0)))

    def cond(lam):
        return cov_estimate(lam) >= 1.0 - alpha

    return _smallest_true(_candidates(scores), cond)


METHOD_FUNCS = {
    "oracle": oracle,
    "pi_crc": pi_crc,
    "pi_ucb": pi_ucb,
    "pseudo": pseudo,
    "soft": soft,
    "mixreg": mixreg,
}
