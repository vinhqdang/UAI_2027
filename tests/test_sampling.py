"""Checks for the sampling-based certificates and the group bag regime.

Run with:  python -m pytest -q tests/test_sampling.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llpcp.bags import form_bags, make_cal_test  # noqa: E402
from llpcp.methods import BagLayout  # noqa: E402
from llpcp.sampling import (  # noqa: E402
    T_MAX, T_MIN, _unit_folds, _var, certificates, cs_cert, cs_params, labelled_reference, rc_values,
    sampling_all, select_index, sm_ablation, threshold_grid,
)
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


def test_rc_values_unbiased_iid_units():
    rng = np.random.default_rng(7)
    U, r, n = 400, 5, 6
    pa = rng.uniform(0.1, 0.9, U)
    q1 = rng.uniform(0.1, 0.9, U)
    q0 = rng.uniform(0.1, 0.9, U)
    a = (rng.random((U, r, n)) < pa[:, None, None]).astype(float)
    b = (rng.random((U, r, n)) < np.where(a == 1, q1[:, None, None], q0[:, None, None])).astype(float)
    psi, ok = rc_values(a.sum(-1).reshape(-1, 1), b.sum(-1).reshape(-1, 1), n, np.repeat(np.arange(U), r))
    assert ok.all()
    se = psi.reshape(U, r).mean(1).std(ddof=1) / np.sqrt(U)
    rho = pa * q1
    assert abs(psi.mean() - rho.mean()) <= 4 * se, (psi.mean(), rho.mean(), se)


def test_rc_values_unbiased_finite_unit():
    rng = np.random.default_rng(8)
    M, r, n, R = 24, 4, 6, 20000
    a = (rng.random(M) < 0.5).astype(float)
    b = np.where(rng.random(M) < 0.7, a, 1 - a)
    idx = np.argsort(rng.random((R, M)), axis=1).reshape(R, r, n)
    A = a[idx].sum(-1).reshape(-1, 1)
    B = b[idx].sum(-1).reshape(-1, 1)
    psi, _ = rc_values(A, B, n, np.repeat(np.arange(R), r))
    per = psi.reshape(R, r).mean(1)
    se = per.std(ddof=1) / np.sqrt(R)
    assert abs(per.mean() - (a * b).mean()) <= 4 * se, (per.mean(), (a * b).mean(), se)


def test_rc_values_ok_mask_single_bag_units():
    A = np.arange(10).reshape(5, 2) % 3
    psi, ok = rc_values(A, np.ones((5, 2), dtype=int), 4, np.array([0, 0, 1, 2, 2]))
    assert ok.tolist() == [True, True, False, True, True]
    assert psi[2] == 0.0


def test_unit_folds_keep_units_together():
    unit = np.repeat(np.arange(20), [1, 2, 3, 4] * 5)
    f1, f2 = _unit_folds(unit, 0)
    assert np.all(f1 ^ f2)
    assert f1.any() and f2.any()
    for u in np.unique(unit):
        assert len(np.unique(f1[unit == u])) == 1


def test_form_bags_return_unit_keeps_default_output():
    rng0 = np.random.default_rng(3)
    N, K, n = 1000, 3, 5
    Z = rng0.normal(size=(N, 4))
    y = rng0.integers(0, K, N)
    P = rng0.dirichlet(np.ones(K), N)
    idx0, bag0 = form_bags("group", None, y, P, n, np.random.default_rng(9), Z=Z, ng=10)
    idx1, bag1, unit = form_bags("group", None, y, P, n, np.random.default_rng(9), Z=Z, ng=10, return_unit=True)
    assert np.array_equal(idx0, idx1) and np.array_equal(bag0, bag1)
    assert len(unit) == bag1.max() + 1 and np.all(np.diff(unit) >= 0)
    split = make_cal_test("group", None, y, P, n, np.random.default_rng(9), Z=Z, return_unit=True)
    assert len(split["cal_unit"]) == split["m_cal"] and len(split["test_unit"]) == split["m_test"]


def test_select_index_envelope_false_is_direct_walk():
    rng = np.random.default_rng(10)
    m, L, alpha, z = 12, 60, 0.1, 1.2816
    Wc = 0.5 + 0.8 * np.linspace(0, 1, L)[:, None] + 0.1 * rng.normal(size=(L, m))
    f1 = np.arange(m) < m // 2
    f2 = ~f1
    var = sum(te.sum() * Wc[:, te].var(1, ddof=1) for te in (f1, f2)) / m ** 2
    lcb = Wc.mean(1) - z * np.sqrt(var)
    expected = L - 1
    if lcb[-1] >= 1 - alpha:
        i = L - 1
        while i > 0 and lcb[i - 1] >= 1 - alpha:
            i -= 1
        expected = i
    got = select_index(Wc, None, f1, f2, alpha, z, use_hall=False, envelope=False)
    assert got == expected and 0 < got < L - 1, (got, expected)


def test_sampling_all_unit_keys_and_ablation_default():
    rng = np.random.default_rng(11)
    N, K, n = 800, 3, 4
    P = rng.dirichlet(np.ones(K), N)
    y = np.array([rng.choice(K, p=p) for p in P])
    bag = np.repeat(np.arange(N // n), n)
    counts = np.bincount(bag * K + y, minlength=(N // n) * K).reshape(-1, K)
    full = sampling_all(P, bag, counts, 0.1, unit=np.arange(N // n) // 3)
    assert {"rc_ucb", "ad3_ucb"} <= set(full)
    ab = sm_ablation(P, bag, counts, 0.1)
    assert set(ab) == {"sm_ucb", "sm_c0", "sm_c4", "sm_noenv", "sm_nocf"}
    assert ab["sm_ucb"] == full["sm_ucb"]
    # fewer than four units with two or more bags: replicate selection returns the last grid index
    unit = np.arange(N // n)
    unit[:6] = [0, 0, 1, 1, 2, 2]
    few = sampling_all(P, bag, counts, 0.1, unit=unit)
    assert few["rc_ucb"] == 1.0001


def test_cluster_variance_doubles_for_duplicated_bags():
    rng = np.random.default_rng(12)
    U, L = 20, 30
    unit = np.repeat(np.arange(U), 2)
    f1, f2 = _unit_folds(unit, 0)
    base = rng.normal(size=(L, U))
    V = np.repeat(base, 2, axis=1)  # the two bags of each unit are identical
    plain = _var(V, f1, f2)
    clustered = _var(V, f1, f2, unit)
    ratio = clustered / plain
    # per fold: (U_te / (U_te - 1)) * 4 sum_u d_u^2 against (n_te / (n_te - 1)) * 2 sum_u d_u^2, n_te = 2 U_te
    assert np.allclose(ratio, 19 / 9), ratio[:3]
    assert np.all(np.isfinite(clustered)) and np.all(clustered > 0)


def test_form_bags_given_groups():
    rng = np.random.default_rng(13)
    N, K, n, U = 2000, 3, 4, 7
    y = rng.integers(0, K, N)
    P = rng.dirichlet(np.ones(K), N)
    groups = rng.integers(0, U, N)
    idx, bag, unit = form_bags("group", None, y, P, n, rng, groups=groups, return_unit=True)
    assert len(np.unique(idx)) == len(idx) and np.all(np.bincount(bag) == n)
    for b in np.unique(bag):
        assert len(np.unique(groups[idx[bag == b]])) == 1
        assert groups[idx[bag == b][0]] == unit[b]


def test_make_cal_test_split_units_disjoint():
    rng = np.random.default_rng(14)
    N, K, n = 3000, 4, 5
    y = rng.integers(0, K, N)
    P = rng.dirichlet(np.ones(K), N)
    groups = rng.integers(0, 12, N)
    res = make_cal_test("group", None, y, P, n, rng, groups=groups, split_units=True)
    cu, tu = set(res["cal_unit"]), set(res["test_unit"])
    assert cu and tu and not cu & tu
    assert len(res["cal_unit"]) == res["m_cal"] and len(res["test_unit"]) == res["m_test"]
    assert set(res["cal_idx"]).isdisjoint(res["test_idx"])
    assert np.all(np.bincount(res["cal_bag"]) == n) and np.all(np.bincount(res["test_bag"]) == n)


def test_sampling_all_and_labelled_new_units_finite():
    rng = np.random.default_rng(15)
    N, K, n = 1600, 4, 4
    P = rng.dirichlet(np.ones(K), N)
    y = np.array([rng.choice(K, p=p) for p in P])
    bag = np.repeat(np.arange(N // n), n)
    counts = np.bincount(bag * K + y, minlength=(N // n) * K).reshape(-1, K)
    unit = np.arange(N // n) // 5
    out = sampling_all(P, bag, counts, 0.1, unit=unit, new_units=True)
    assert set(out) == {"sm_crc", "sm_ucb", "ad_crc", "ad_ucb", "wc_crc", "wc_ucb", "rc_ucb", "ad3_ucb"}
    assert all(np.isfinite(v) for v in out.values())
    lab = labelled_reference(P, y, bag, 0.1, unit=unit, new_units=True)
    assert set(lab) == {"lab_crc", "lab_ucb"} and all(np.isfinite(v) for v in lab.values())
