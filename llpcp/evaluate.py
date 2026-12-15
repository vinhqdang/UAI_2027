"""One repetition of the calibration/test protocol for all methods."""

import time

import numpy as np

from .bags import make_cal_test
from .methods import METHOD_FUNCS, BagLayout, bag_loss_fn
from .worst_case import sets_to_masks, worst_best_counts

REGIME_IDS = {"random": 0, "cluster": 1, "predclass": 2, "purity": 3}
RISK_METHODS = ("pi_crc", "pi_ucb")


def _bag_counts(bag, y, m, K):
    return np.bincount(bag * K + y, minlength=m * K).reshape(m, K).astype(np.int64)


def run_setting(ds, regime, n, rho, rep, alphas, delta, methods=None, want_slack=False,
                seed_salt=0):
    """Run one repetition for one bag-formation setting.

    ds : dict with keys name, y, P, K, Z (pool embedding for the cluster regime).
    Returns (rows, slack_rows). rows is a list of dicts with one entry per
    (alpha, method). slack_rows is filled only when want_slack is True and holds
    per-test-bag slack for pi_crc at its threshold.
    """
    methods = list(METHOD_FUNCS) if methods is None else list(methods)
    y, P, K = ds["y"], ds["P"], int(ds["K"])
    rho_key = 0 if rho is None else int(round(rho * 1000))
    rng = np.random.default_rng([int(rep), int(n), REGIME_IDS[regime], rho_key, int(seed_salt)])

    split = make_cal_test(regime, None, y, P, n, rng, Z=ds["Z"], rho=rho)
    ci, cb = split["cal_idx"], split["cal_bag"]
    ti, tb = split["test_idx"], split["test_bag"]
    m_cal, m_test = split["m_cal"], split["m_test"]

    Pc, yc = P[ci], y[ci]
    Pt, yt = P[ti], y[ti]
    counts_c = _bag_counts(cb, yc, m_cal, K)
    counts_t = _bag_counts(tb, yt, m_test, K)

    rows, slack_rows = [], []
    for alpha in alphas:
        for method in methods:
            t0 = time.perf_counter()
            lam = float(METHOD_FUNCS[method](Pc, cb, counts_c, yc, alpha, delta))
            elapsed = time.perf_counter() - t0

            in_set = (1.0 - Pt) <= lam
            coverage = float(in_set[np.arange(len(yt)), yt].mean())
            size = float(in_set.sum(axis=1).mean())

            certified = np.nan
            if method in RISK_METHODS:
                rhat = float(np.mean(bag_loss_fn(Pc, cb, counts_c, K)(lam)))
                certified = 1.0 - rhat

            rows.append({
                "dataset": ds["name"],
                "regime": regime,
                "n": n,
                "rho": np.nan if rho is None else rho,
                "alpha": alpha,
                "method": method,
                "rep": rep,
                "coverage": coverage,
                "size": size,
                "certified": certified,
                "lam": lam,
                "seconds": elapsed,
            })

            if want_slack and method == "pi_crc" and alpha == alphas[0]:
                slack_rows.extend(
                    _slack_rows(ds["name"], rho, rep, lam, in_set, yt, tb, counts_t, m_test, n, K)
                )
    return rows, slack_rows


def _slack_rows(name, rho, rep, lam, in_set_test, yt, tb, counts_t, m_test, n, K):
    """Per-bag slack L_j - l_j on test bags at threshold lam, with the bound min(1, 2(1-pmax))."""
    sizes_t = counts_t.sum(axis=1).astype(np.int64)
    masks = sets_to_masks(in_set_test)
    layout = BagLayout(tb, m_test)
    mworst, _ = worst_best_counts(layout.pad(masks), counts_t, sizes_t, K)
    L = 1.0 - mworst / sizes_t
    covered = np.bincount(tb, weights=in_set_test[np.arange(len(yt)), yt].astype(float),
                          minlength=m_test)
    l = 1.0 - covered / sizes_t
    pmax = counts_t.max(axis=1) / sizes_t
    bound = np.minimum(1.0, 2.0 * (1.0 - pmax))
    out = []
    for j in range(m_test):
        out.append({
            "dataset": name,
            "rho": rho,
            "rep": rep,
            "bag": j,
            "n": int(sizes_t[j]),
            "L_worst": float(L[j]),
            "l_true": float(l[j]),
            "slack": float(L[j] - l[j]),
            "pmax": float(pmax[j]),
            "bound": float(bound[j]),
            "lam": lam,
        })
    return out
