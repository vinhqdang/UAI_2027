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
from scipy.stats import norm, t as student_t

from .methods import BagLayout
from .worst_case import sets_to_masks, worst_best_counts

T_MIN, T_MAX = 0.05, 20.0


def cs_params(A, B, n, c=1.0):
    """Per-label parameters (g0, p0, t) of the CS certificate, fitted on a training fold.

    t is clipped to [T_MIN, T_MAX] so that degenerate folds (e.g. all-zero A) give finite parameters.
    """
    g0 = A.mean(0) / n
    p0 = B.mean(0) / n
    vg = np.maximum((A * (A - 1)).mean(0) / (n * (n - 1)) - g0 ** 2, 0)
    vp = np.maximum((B * (B - 1)).mean(0) / (n * (n - 1)) - p0 ** 2, 0)
    t = np.sqrt((vp + c * p0 * (1 - p0) / n + 1e-9) / (vg + c * g0 * (1 - g0) / n + 1e-9))
    t = np.clip(t, T_MIN, T_MAX)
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


def certificates(S, bag, counts, n, grid, f1, f2, hall_every=4, need_hall=True, c=1.0):
    """CS and Hall certificates of every bag at every grid threshold.

    S : (N, K) scores 1 - p of the calibration instances; bag : (N,) bag ids in 0..m-1;
    counts : (m, K) label counts; n : bag size; f1, f2 : boolean masks over the m bags.
    Returns Wc, Wtr, Hc with shape (len(grid), m). Wc is the cross-fitted CS certificate (bags of
    one fold evaluated with parameters fitted on the other fold); Wtr is the in-fold CS certificate
    (bags of each fold evaluated with parameters fitted on that same fold). Hc is None when
    need_hall is False. Hall values are computed at grid indices 0, hall_every, ... and the last
    index, and forward-filled (coverage is monotone in lam, so this is a valid lower value).
    """
    S = np.asarray(S, dtype=float)
    bag = np.asarray(bag, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    m, K = counts.shape
    L = len(grid)

    Wc = np.zeros((L, m))
    Wtr = np.zeros((L, m))
    for i, lam in enumerate(grid):
        A = np.zeros((m, K), dtype=np.int64)
        np.add.at(A, bag, (S <= lam).astype(np.int64))
        params = [cs_params(A[tr], counts[tr], n, c) for tr in (f1, f2)]
        for k, (tr, ev) in enumerate(((f1, f2), (f2, f1))):
            Wc[i, ev] = cs_cert(A[ev], counts[ev], n, *params[k])
            Wtr[i, tr] = cs_cert(A[tr], counts[tr], n, *params[k])

    if not need_hall:
        return Wc, Wtr, None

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
    return Wc, Wtr, Hcomp[pos]


def _walk(lcb, thr):
    """Lowest index of the run of passing grid points that starts at the top; L-1 if the top fails."""
    i = len(lcb) - 1
    while i > 0 and lcb[i - 1] >= thr:
        i -= 1
    return i if lcb[i] >= thr else len(lcb) - 1


def _var(V, f1, f2, cluster=None):
    """Variance of the cross-fitted mean of the (L, mc) values V, one entry per grid index.

    Fold-wise sample variances. With cluster (unit id per bag) the deviations of the bags of each
    evaluation fold are summed within units and the cluster-robust sum of squares is used.
    """
    mc = V.shape[1]
    if cluster is None:
        return sum(te.sum() * V[:, te].var(1, ddof=1) for te in (f1, f2)) / mc ** 2
    var = 0.0
    for te in (f1, f2):
        d = V[:, te] - V[:, te].mean(1, keepdims=True)
        _, inv = np.unique(np.asarray(cluster)[te], return_inverse=True)
        U = int(inv.max()) + 1
        D = d @ np.eye(U)[inv]
        var = var + U / (U - 1) * (D ** 2).sum(1)
    return var / mc ** 2


def _zq(p, f1, f2, unit=None):
    """Upper quantile at level p: normal, or with unit folds Student t with df = units in the smaller fold - 1."""
    if unit is None:
        return norm.ppf(1.0 - p)
    U = min(len(np.unique(unit[f1])), len(np.unique(unit[f2])))
    return student_t.ppf(1.0 - p, U - 1)


def select_index(Wc, Hc, f1, f2, alpha, z, use_cs=True, use_hall=True, Wtr=None, envelope=True, cluster=None):
    """Index of the chosen threshold on the grid (L-1 if no threshold meets the target).

    Wc, Hc : (L, mc) certificates of the mc calibration bags on the ascending grid; Hc may be None
    when use_hall is False. Wtr : optional (L, mc) in-fold CS certificates; when given, the
    training-fold score of the CS certificate is computed from Wtr (so that it does not depend on
    the evaluation fold), otherwise from Wc. Values used on the evaluation fold always come from
    Wc / Hc. For each evaluation fold the certificate (CS or Hall, at any index up to i) with the
    best training-fold score is used at grid index i; the lower bound mean - z * std / sqrt(mc) is
    then walked down from the largest threshold. With envelope=False the value at index i is
    simply Wc[i] on the evaluation fold (no selection among indices). cluster : optional unit id
    per bag; the standard error is then cluster-robust (see _var).
    """
    L, mc = Wc.shape
    V = np.zeros((L, mc))
    W_sc = Wc if Wtr is None else Wtr
    for tr, te in ((f1, f2), (f2, f1)):
        if not envelope:
            V[:, te] = Wc[:, te]
            continue
        sc_w = W_sc[:, tr].mean(1) - W_sc[:, tr].std(1) / math.sqrt(tr.sum()) if use_cs else np.full(L, -np.inf)
        sc_h = Hc[:, tr].mean(1) if use_hall else np.full(L, -np.inf)
        best, src = -np.inf, (Wc, 0)
        for i in range(L):
            if sc_w[i] > best:
                best, src = sc_w[i], (Wc, i)
            if sc_h[i] > best:
                best, src = sc_h[i], (Hc, i)
            V[i, te] = src[0][src[1]][te]

    # standard error of the cross-fitted mean: fold-wise variances (fold means may differ)
    var = _var(V, f1, f2, cluster)
    return _walk(V.mean(1) - z * np.sqrt(var), 1 - alpha)


def _select_insample(W, alpha, z):
    """CS selection without cross-fitting (sm_nocf): envelope scores and bound use the same bags."""
    L, m = W.shape
    sc = W.mean(1) - W.std(1) / math.sqrt(m)
    src = np.zeros(L, dtype=np.int64)
    b = 0
    for i in range(L):
        if sc[i] > sc[b]:
            b = i
        src[i] = b
    V = W[src]
    return _walk(V.mean(1) - z * V.std(1, ddof=1) / math.sqrt(m), 1 - alpha)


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
    Wc, Wtr, _ = certificates(S, bag, counts, n, grid, f1, f2, need_hall=False)
    return float(grid[select_index(Wc, None, f1, f2, alpha, 0.0, use_hall=False, Wtr=Wtr)])


def sm_ucb(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1, seed=0):
    """CS certificate with a one-sided normal confidence slack at level delta."""
    S, bag, counts, n, f1, f2 = _setup(probs_cal, bag_index, counts, seed)
    grid = threshold_grid(S)
    Wc, Wtr, _ = certificates(S, bag, counts, n, grid, f1, f2, need_hall=False)
    z = norm.ppf(1.0 - delta)
    return float(grid[select_index(Wc, None, f1, f2, alpha, z, use_hall=False, Wtr=Wtr)])


def _adaptive(grid, Wc, Wtr, Hc, f1, f2, alpha, z, cluster=None):
    """Smaller of the thresholds certified by the CS certificate and by the Hall certificate at slack z."""
    i_cs = select_index(Wc, None, f1, f2, alpha, z, use_hall=False, Wtr=Wtr, cluster=cluster)
    i_wc = select_index(Wc, Hc, f1, f2, alpha, z, use_cs=False, cluster=cluster)
    return float(grid[min(i_cs, i_wc)])


def ad_crc(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1, seed=0):
    """Smaller threshold of the CS-only and Hall-only selections, no confidence slack (z = 0)."""
    S, bag, counts, n, f1, f2 = _setup(probs_cal, bag_index, counts, seed)
    grid = threshold_grid(S)
    Wc, Wtr, Hc = certificates(S, bag, counts, n, grid, f1, f2)
    return _adaptive(grid, Wc, Wtr, Hc, f1, f2, alpha, 0.0)


def ad_ucb(probs_cal, bag_index, counts, y_cal=None, alpha=0.1, delta=0.1, seed=0):
    """Smaller threshold of the CS-only and Hall-only selections, each at level delta / 2."""
    S, bag, counts, n, f1, f2 = _setup(probs_cal, bag_index, counts, seed)
    grid = threshold_grid(S)
    Wc, Wtr, Hc = certificates(S, bag, counts, n, grid, f1, f2)
    return _adaptive(grid, Wc, Wtr, Hc, f1, f2, alpha, norm.ppf(1.0 - delta / 2))


def rc_values(A, B, n, unit):
    """Replicate certificate psi_j of every bag, built from all bags of its unit.

    A, B : (m, K) per-bag counts; n : bag size; unit : (m,) unit id of each bag.
    Returns (psi, ok): ok marks bags whose unit has at least two bags, psi is 0 elsewhere.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    unit = np.asarray(unit, dtype=np.int64)
    U = int(unit.max()) + 1
    r = np.bincount(unit, minlength=U).astype(float)
    rr = np.maximum(r, 2.0)
    sA = np.zeros((U, A.shape[1]))
    sB = np.zeros((U, A.shape[1]))
    sAB = np.zeros((U, A.shape[1]))
    np.add.at(sA, unit, A)
    np.add.at(sB, unit, B)
    np.add.at(sAB, unit, A * B)
    O = (sA * sB - sAB) / (rr * (rr - 1))[:, None]
    ru = rr[unit][:, None]
    Al = (sA[unit] - A) / (ru - 1)
    Bl = (sB[unit] - B) / (ru - 1)
    psi = (A * B / n - (n - 1) / n ** 2 * (A * Bl + Al * B - O[unit])).sum(1)
    ok = r[unit] >= 2
    return np.where(ok, psi, 0.0), ok


def replicate_certificates(S, bag, counts, n, grid, unit):
    """Replicate certificates of every bag at every grid threshold: (len(grid), m) values and the ok mask."""
    S = np.asarray(S, dtype=float)
    bag = np.asarray(bag, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    m, K = counts.shape
    Rc = np.zeros((len(grid), m))
    for i, lam in enumerate(grid):
        A = np.zeros((m, K), dtype=np.int64)
        np.add.at(A, bag, (S <= lam).astype(np.int64))
        Rc[i], ok = rc_values(A, counts, n, unit)
    return Rc, ok


def _unit_folds(unit, seed):
    """Random half split of the units, as boolean masks over the bags (all bags of a unit share a fold)."""
    _, inv = np.unique(np.asarray(unit, dtype=np.int64), return_inverse=True)
    U = int(inv.max()) + 1
    fu = np.zeros(U, dtype=bool)
    fu[np.random.default_rng(seed).permutation(U)[: U // 2]] = True
    return fu[inv], ~fu[inv]


def _rc_index(Rc, ok, unit, alpha, z, seed, cluster=False):
    """Replicate-certificate selection with unit folds; the last index if fewer than 4 units have two bags.

    cluster=True uses the cluster-robust standard error (units as clusters)."""
    if len(np.unique(unit[ok])) < 4:
        return Rc.shape[0] - 1
    f1, f2 = _unit_folds(unit, seed)
    cl = unit[ok] if cluster else None
    return select_index(Rc[:, ok], None, f1[ok], f2[ok], alpha, z, use_hall=False, Wtr=None, cluster=cl)


def sampling_all(P_cal, bag_cal, counts_cal, alpha, delta=0.1, seed=0, unit=None, new_units=False):
    """sm_crc, sm_ucb, ad_crc, ad_ucb, wc_crc and wc_ucb computed from one set of certificates.

    wc_* use the worst-case (Hall) certificate alone through the same selection procedure.
    With unit (unit id per calibration bag) also rc_ucb (replicate certificate alone) and
    ad3_ucb (smallest threshold of the CS, Hall and replicate selections at level delta / 3).
    With new_units (unit required) the folds are random splits of the units, the standard errors
    are cluster-robust over units and the slack quantiles are Student t with df the number of units
    in the smaller fold minus one.
    """
    S, bag, counts, n, f1, f2 = _setup(P_cal, bag_cal, counts_cal, seed)
    cl = None
    if new_units:
        unit = np.asarray(unit, dtype=np.int64)
        f1, f2 = _unit_folds(unit, seed)
        cl = unit
    grid = threshold_grid(S)
    Wc, Wtr, Hc = certificates(S, bag, counts, n, grid, f1, f2)
    z = _zq(delta, f1, f2, cl)
    z2 = _zq(delta / 2, f1, f2, cl)
    out = {
        "sm_crc": float(grid[select_index(Wc, None, f1, f2, alpha, 0.0, use_hall=False, Wtr=Wtr, cluster=cl)]),
        "sm_ucb": float(grid[select_index(Wc, None, f1, f2, alpha, z, use_hall=False, Wtr=Wtr, cluster=cl)]),
        "ad_crc": _adaptive(grid, Wc, Wtr, Hc, f1, f2, alpha, 0.0, cl),
        "ad_ucb": _adaptive(grid, Wc, Wtr, Hc, f1, f2, alpha, z2, cl),
        "wc_crc": float(grid[select_index(Wc, Hc, f1, f2, alpha, 0.0, use_cs=False, use_hall=True, cluster=cl)]),
        "wc_ucb": float(grid[select_index(Wc, Hc, f1, f2, alpha, z, use_cs=False, use_hall=True, cluster=cl)]),
    }
    if unit is not None:
        unit = np.asarray(unit, dtype=np.int64)
        Rc, ok = replicate_certificates(S, bag, counts, n, grid, unit)
        z3 = _zq(delta / 3, f1, f2, cl)
        i_rc = _rc_index(Rc, ok, unit, alpha, z, seed, cluster=new_units)
        i_cs = select_index(Wc, None, f1, f2, alpha, z3, use_hall=False, Wtr=Wtr, cluster=cl)
        i_wc = select_index(Wc, Hc, f1, f2, alpha, z3, use_cs=False, cluster=cl)
        out["rc_ucb"] = float(grid[i_rc])
        out["ad3_ucb"] = float(grid[min(i_cs, i_wc, _rc_index(Rc, ok, unit, alpha, z3, seed, cluster=new_units))])
    return out


def sm_ablation(P_cal, bag_cal, counts_cal, alpha, delta=0.1, seed=0):
    """CS-only selection (sm_ucb) and its ablations, all at level z = norm.ppf(1 - delta)."""
    S, bag, counts, n, f1, f2 = _setup(P_cal, bag_cal, counts_cal, seed)
    grid = threshold_grid(S)
    z = norm.ppf(1.0 - delta)
    Wc, Wtr, _ = certificates(S, bag, counts, n, grid, f1, f2, need_hall=False)
    out = {
        "sm_ucb": float(grid[select_index(Wc, None, f1, f2, alpha, z, use_hall=False, Wtr=Wtr)]),
        "sm_noenv": float(grid[select_index(Wc, None, f1, f2, alpha, z, use_hall=False, Wtr=Wtr, envelope=False)]),
    }
    for key, c in (("sm_c0", 0.0), ("sm_c4", 4.0)):
        Wc, Wtr, _ = certificates(S, bag, counts, n, grid, f1, f2, need_hall=False, c=c)
        out[key] = float(grid[select_index(Wc, None, f1, f2, alpha, z, use_hall=False, Wtr=Wtr)])
    allb = np.ones(len(f1), dtype=bool)
    Wa, _, _ = certificates(S, bag, counts, n, grid, allb, allb, need_hall=False)
    out["sm_nocf"] = float(grid[_select_insample(Wa, alpha, z)])
    return out


def labelled_reference(P_cal, y_cal, bag_cal, alpha, delta=0.1, seed=0, unit=None, new_units=False):
    """Same selection procedure with the true per-bag coverage (needs labels) as the certificate.

    With new_units (unit id per calibration bag required) the folds, standard errors and quantile
    are those of sampling_all with new_units."""
    S = 1.0 - np.asarray(P_cal, dtype=float)
    y = np.asarray(y_cal, dtype=np.int64)
    bag = np.asarray(bag_cal, dtype=np.int64)
    m = int(bag.max()) + 1
    n = int(np.bincount(bag, minlength=m)[0])
    cl = None
    if new_units:
        cl = np.asarray(unit, dtype=np.int64)
        f1, f2 = _unit_folds(cl, seed)
    else:
        f1, f2 = _folds(m, seed)
    grid = threshold_grid(S)
    Lc = np.empty((len(grid), m))
    rows = np.arange(len(y))
    for i, lam in enumerate(grid):
        covered = (S <= lam)[rows, y].astype(float)
        Lc[i] = np.bincount(bag, weights=covered, minlength=m) / n
    z = _zq(delta, f1, f2, cl)
    return {
        "lab_crc": float(grid[select_index(Lc, None, f1, f2, alpha, 0.0, use_hall=False, cluster=cl)]),
        "lab_ucb": float(grid[select_index(Lc, None, f1, f2, alpha, z, use_hall=False, cluster=cl)]),
    }
