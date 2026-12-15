"""Checks for the sampling-based certificates and the group bag regime.

Run with:  python -m pytest -q tests/test_sampling.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llpcp.bags import form_bags  # noqa: E402
from llpcp.methods import BagLayout  # noqa: E402
from llpcp.sampling import T_MAX, T_MIN, certificates, cs_cert, cs_params, select_index, threshold_grid  # noqa: E402
from llpcp.worst_case import sets_to_masks, worst_best_counts  # noqa: E402


def _sim_single_type(rng, nb, n, pa, pb, rho):
    """Counts (A, B) of nb bags of n i.i.d. pairs with P(a=1)=pa, P(b=1)=pb, P(a=b=1)=rho."""
    cat = rng.choice(4, size=(nb, n), p=[rho, pa - rho, pb - rho, 1 - pa - pb + rho])
    A = ((cat == 0) | (cat == 1)).sum(1)
    B = ((cat == 0) | (cat == 2)).sum(1)
    return A[:, None], B[:, None]


def test_cs_cert_unbiased_identity():
    rng = np.random.default_rng(0)
    n, nb = 6, 200000
    rho, pa, pb = 0.25, 0.4, 0.5
    A, B = _sim_single_type(rng, nb, n, pa, pb, rho)

    g0, p0, t = 0.3, 0.6, 0.7
    W = cs_cert(A, B, n, g0, p0, t)
    expected = rho - (n - 1) / 2 * (np.sqrt(t) * (pa - g0) - (pb - p0) / np.sqrt(t)) ** 2
    se = W.std() / np.sqrt(nb)
    assert abs(W.mean() - expected) <= 4 * se, (W.mean(), expected, se)

    W = cs_cert(A, B, n, 0.4, 0.5, 0.7)
    se = W.std() / np.sqrt(nb)
    assert abs(W.mean() - rho) <= 4 * se, (W.mean(), rho, se)


def test_cs_cert_mixture_upper_bound():
    rng = np.random.default_rng(1)
    n, nb = 6, 200000
    # Two types of bags, (pa, pb, rho); both feasible.
    types = [(0.4, 0.5, 0.25), (0.7, 0.2, 0.1)]
    for _ in range(3):
        g0, p0 = rng.uniform(0.1, 0.9, size=2)
        t = rng.uniform(0.3, 3.0)
        w = rng.uniform(0.2, 0.8)
        n1 = int(round(w * nb))
        A1, B1 = _sim_single_type(rng, n1, n, *types[0])
        A2, B2 = _sim_single_type(rng, nb - n1, n, *types[1])
        A, B = np.vstack([A1, A2]), np.vstack([B1, B2])
        mix_rho = (n1 * types[0][2] + (nb - n1) * types[1][2]) / nb
        W = cs_cert(A, B, n, g0, p0, t)
        se = W.std() / np.sqrt(nb)
        assert W.mean() <= mix_rho + 4 * se, (W.mean(), mix_rho, se)


def test_hall_forward_fill_bounded_by_exact():
    rng = np.random.default_rng(2)
    m, n, K = 30, 4, 4
    bag = np.repeat(np.arange(m), n)
    y = rng.integers(0, K, m * n)
    counts = np.bincount(bag * K + y, minlength=m * K).reshape(m, K)
    S = rng.random((m * n, K))
    grid = threshold_grid(S)
    f1 = np.arange(m) < m // 2
    f2 = ~f1
    Wc, Wtr, Hc = certificates(S, bag, counts, n, grid, f1, f2, hall_every=3)

    L = len(grid)
    layout = BagLayout(bag, m)
    exact = np.array([
        worst_best_counts(layout.pad(sets_to_masks(S <= lam)), counts, counts.sum(1), K)[0] / n
        for lam in grid
    ])
    computed = set(range(0, L, 3)) | {L - 1}
    for i in range(L):
        if i in computed:
            assert np.allclose(Hc[i], exact[i]), i
        else:
            assert np.all(Hc[i] <= exact[i] + 1e-12), i


def test_select_index_extremes():
    m, L = 10, 50
    f1 = np.arange(m) < m // 2
    f2 = ~f1
    zeros = np.zeros((L, m))
    assert select_index(zeros, zeros, f1, f2, 0.1, 0.0) == L - 1
    ones = np.ones((L, m))
    assert select_index(ones, ones, f1, f2, 0.1, 1.2816) == 0
    assert select_index(ones, None, f1, f2, 0.1, 0.0, use_hall=False) == 0


def test_cs_params_t_clipped_degenerate():
    rng = np.random.default_rng(4)
    n, m, K = 8, 12, 3
    A = np.zeros((m, K), dtype=np.int64)
    B = rng.integers(0, n + 1, size=(m, K))
    _, _, t = cs_params(A, B, n)
    assert np.all(t >= T_MIN) and np.all(t <= T_MAX), t
    # constant B with varying A gives a vanishing t, which must be clipped from below
    A2 = rng.integers(0, n + 1, size=(m, K))
    B2 = np.zeros((m, K), dtype=np.int64)
    _, _, t2 = cs_params(A2, B2, n)
    assert np.all(t2 >= T_MIN) and np.all(t2 <= T_MAX), t2


def test_select_index_cs_ignores_wc_without_cs():
    m, L = 10, 50
    f1 = np.arange(m) < m // 2
    f2 = ~f1
    ones = np.ones((L, m))
    zeros = np.zeros((L, m))
    # with use_cs=False only the Hall certificate matters: Wc = ones must be ignored
    assert select_index(ones, zeros, f1, f2, 0.1, 0.0, use_cs=False, use_hall=True) == L - 1


def test_select_index_wtr_only_affects_training_score():
    m, L = 10, 50
    f1 = np.arange(m) < m // 2
    f2 = ~f1
    Wc = np.ones((L, m))
    Hc = np.zeros((L, m))
    # Wtr drives the CS training score: high training values select the CS certificate (value Wc = 1)
    Wtr_high = np.ones((L, m))
    assert select_index(Wc, Hc, f1, f2, 0.1, 0.0, Wtr=Wtr_high) == 0
    # negative training values: the Hall certificate (zeros) has the better training score everywhere,
    # so the evaluation values are zero and no threshold qualifies
    Wtr_low = -np.ones((L, m))
    assert select_index(Wc, Hc, f1, f2, 0.1, 0.0, Wtr=Wtr_low) == L - 1


def test_group_regime_bag_sizes():
    rng = np.random.default_rng(3)
    N, K, n = 1000, 3, 5
    Z = rng.normal(size=(N, 4))
    y = rng.integers(0, K, N)
    P = rng.dirichlet(np.ones(K), N)
    idx, bag = form_bags("group", None, y, P, n, rng, Z=Z, ng=10)
    assert len(idx) == len(bag)
    assert len(np.unique(idx)) == len(idx)
    assert np.all(np.bincount(bag) == n)


def test_finite_unit_bias_formula():
    rng = np.random.default_rng(3)
    n, M, R = 5, 9, 200000
    a = (rng.random(M) < 0.5).astype(int)
    b = np.where(rng.random(M) < 0.7, a, 1 - a)
    ga, pi, rho = a.mean(), b.mean(), (a * b).mean()
    g0, p0, t = 0.4, 0.55, 0.8
    idx = np.argsort(rng.random((R, M)), 1)[:, :n]
    A = a[idx].sum(1)[:, None]
    B = b[idx].sum(1)[:, None]
    W = cs_cert(A, B, n, np.array([g0]), np.array([p0]), np.array([t]))
    extra = (n - 1) / (M - 1) * (t / 2 * ga * (1 - ga) + pi * (1 - pi) / (2 * t) - (rho - ga * pi))
    pred = rho - (n - 1) / 2 * (np.sqrt(t) * (ga - g0) - (pi - p0) / np.sqrt(t)) ** 2 + extra
    assert extra >= 0
    assert abs(W.mean() - pred) < 5 * W.std() / np.sqrt(R)
