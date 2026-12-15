"""Budgeted worst-case bag coverage ("pi_budget") via Lagrangian weak duality.

For a bag with items i = 1..n, prediction sets C_i, label counts N and reference
labeling sig_hat (maximum-likelihood count-consistent pseudo-labels), the budget is
G = 2 floor(gamma * n / 2) and the quantity of interest is

    m_G = min_{sigma in Sigma(N), Hamming(sigma, sig_hat) <= G} sum_i 1{sigma_i in C_i}.

For any mu >= 0 weak duality gives the valid lower bound

    m_G >= V(mu) - mu * G,
    V(mu) = min_{sigma in Sigma(N)} sum_i [ 1{sigma_i in C_i} + mu * 1{sigma_i != sig_hat_i} ],

where V(mu) is an exact linear assignment problem (items x label slots). The bound used
is max(max_{mu in MU} (V(mu) - mu G), 0). mu = 0 reproduces the unbudgeted worst case.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .methods import _candidates, _smallest_true

MU = np.concatenate([np.arange(0.0, 1.0001, 0.125), [1.5, 2.0, 4.0]])


def pseudo_labels(probs_cal, bag_index, counts):
    """Maximum-likelihood count-consistent pseudo-labels (same computation as methods.pseudo)."""
    probs_cal = np.asarray(probs_cal, dtype=float)
    bag_index = np.asarray(bag_index, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    N, K = probs_cal.shape
    m = counts.shape[0]
    order = np.argsort(bag_index, kind="stable")
    sizes = np.bincount(bag_index, minlength=m)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    labels = np.empty(N, dtype=np.int64)
    log_p = -np.log(probs_cal + 1e-12)
    for j in range(m):
        items = order[starts[j]:starts[j] + sizes[j]]
        if len(items) == 0:
            continue
        slots = np.repeat(np.arange(K), counts[j])
        cost = log_p[np.ix_(items, slots)]
        rows, cols = linear_sum_assignment(cost)
        labels[items[rows]] = slots[cols]
    return labels


def bag_dual_values(in_set_bag, sig_bag, counts_bag):
    """V(mu) for every mu in MU for one bag.

    in_set_bag : (n, K) bool, in_set_bag[i, k] = 1{k in C_i}
    sig_bag    : (n,) int, reference labels sig_hat of the bag's items
    counts_bag : (K,) int, label counts of the bag (sum = n)
    Returns float array of shape (len(MU),).
    """
    counts_bag = np.asarray(counts_bag, dtype=np.int64)
    K = counts_bag.shape[0]
    slots = np.repeat(np.arange(K), counts_bag)
    inC = np.asarray(in_set_bag, dtype=float)[:, slots]
    diff = (slots[None, :] != np.asarray(sig_bag)[:, None]).astype(float)
    V = np.empty(len(MU))
    for t, mu in enumerate(MU):
        cost = inC + mu * diff
        rows, cols = linear_sum_assignment(cost)
        V[t] = cost[rows, cols].sum()
    return V


def dual_bound(V, G):
    """max(max_mu (V(mu) - mu G), 0) for one bag; V has shape (len(MU),)."""
    return max(float(np.max(np.asarray(V) - MU * G)), 0.0)


def dual_bounds(V, G):
    """Vectorised dual bound: V shape (m, len(MU)), G shape (m,) integer budgets."""
    G = np.asarray(G, dtype=float)
    return np.maximum(np.max(V - G[:, None] * MU[None, :], axis=1), 0.0)


def budget_of(gamma, sizes):
    """Per-bag Hamming budget G = 2 floor(gamma * n / 2).

    Two count-consistent labelings differ in 0 or at least 2 positions, so budgets are
    counted in swaps: an odd budget would be equivalent to the next lower even one.
    """
    return (2 * np.floor(gamma * np.asarray(sizes, dtype=float) / 2.0 + 1e-9)).astype(np.int64)


class BudgetBounds:
    """Caches the per-bag dual values V(mu) as a function of the threshold lam.

    V does not depend on gamma, so one object can serve all budgets in a repetition.
    """

    def __init__(self, probs_cal, bag_index, counts):
        self.probs = np.asarray(probs_cal, dtype=float)
        self.bag_index = np.asarray(bag_index, dtype=np.int64)
        self.counts = np.asarray(counts, dtype=np.int64)
        self.m, self.K = self.counts.shape
        self.sizes = self.counts.sum(axis=1)
        self.scores = 1.0 - self.probs
        self.sig = pseudo_labels(self.probs, self.bag_index, self.counts)
        order = np.argsort(self.bag_index, kind="stable")
        starts = np.concatenate([[0], np.cumsum(np.bincount(self.bag_index, minlength=self.m))[:-1]])
        self._bags = []
        for j in range(self.m):
            n_j = int(self.sizes[j])
            items = order[starts[j]:starts[j] + n_j]
            slots = np.repeat(np.arange(self.K), self.counts[j])
            diff = (slots[None, :] != self.sig[items][:, None]).astype(float)
            self._bags.append((items, slots, diff))
        self._cache = {}

    def dual_values(self, lam):
        """(m, len(MU)) array of V_j(mu) at threshold lam (cached)."""
        key = float(lam)
        if key in self._cache:
            return self._cache[key]
        in_set = self.scores <= lam
        V = np.empty((self.m, len(MU)))
        for j, (items, slots, diff) in enumerate(self._bags):
            inC = in_set[np.ix_(items, slots)].astype(float)
            for t, mu in enumerate(MU):
                cost = inC + mu * diff
                rows, cols = linear_sum_assignment(cost)
                V[j, t] = cost[rows, cols].sum()
        self._cache[key] = V
        return V

    def bounds(self, lam, gamma):
        """Per-bag valid lower bound on the number of covered items within the budget."""
        return dual_bounds(self.dual_values(lam), budget_of(gamma, self.sizes))

    def losses(self, lam, gamma):
        """Per-bag loss L^G_j = 1 - bound_j / n_j."""
        return 1.0 - self.bounds(lam, gamma) / self.sizes


def pi_budget(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1, gamma=0.25,
              bounds=None):
    """Conformal risk control on the budgeted worst-case loss L^G_j (sensitivity gamma)."""
    if bounds is None:
        bounds = BudgetBounds(probs_cal, bag_index, counts)
    m = bounds.m

    def cond(lam):
        rhat = float(np.mean(bounds.losses(lam, gamma)))
        return (m / (m + 1.0)) * rhat + 1.0 / (m + 1.0) <= alpha

    return _smallest_true(_candidates(bounds.scores), cond)


def true_hamming_fraction(y_cal, bag_index, counts, probs_cal=None, sig_hat=None):
    """Per-bag Hamming(true labels, sig_hat) / n_j (analysis only)."""
    y_cal = np.asarray(y_cal, dtype=np.int64)
    bag_index = np.asarray(bag_index, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    m = counts.shape[0]
    if sig_hat is None:
        sig_hat = pseudo_labels(probs_cal, bag_index, counts)
    mismatch = np.bincount(bag_index, weights=(y_cal != np.asarray(sig_hat)).astype(float),
                           minlength=m)
    sizes = np.bincount(bag_index, minlength=m).astype(float)
    return mismatch / sizes
