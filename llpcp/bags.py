"""Bag formation regimes and the calibration/test bag split."""

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

REGIMES = ["random", "group", "cluster", "predclass", "purity"]


def pool_embedding(X, max_dim=50, seed=0):
    """Standardise features and project to at most max_dim principal components."""
    Z = StandardScaler().fit_transform(np.asarray(X, dtype=np.float64))
    ncomp = min(max_dim, Z.shape[1])
    return PCA(n_components=ncomp, random_state=seed).fit_transform(Z)


def _group_bags(Z, n, rng, ng, labels=None):
    """Cluster the whole pool into ng groups, then fill bags of n within each group at random.

    Given group labels replace the clustering. Returns (idx, bag, unit): unit gives the group
    (unit) id of each bag.
    """
    if labels is None:
        labels = MiniBatchKMeans(
            n_clusters=ng, n_init=1, random_state=int(rng.integers(2**31 - 1))
        ).fit_predict(Z)
    parts = []
    for g in range(ng):
        members = rng.permutation(np.flatnonzero(labels == g))
        parts.append(members[: (len(members) // n) * n])
    idx = np.concatenate(parts).astype(np.int64)
    bag = np.repeat(np.arange(len(idx) // n), n)
    unit = np.repeat(np.arange(ng), [len(p) // n for p in parts])
    return idx, bag, unit


def _cluster_order(Z, n, rng):
    Ns = Z.shape[0]
    k = max(2, Ns // (4 * n))
    if k >= Ns:
        k = max(2, Ns // 2)
    km = MiniBatchKMeans(
        n_clusters=k, n_init=1, random_state=int(rng.integers(2**31 - 1))
    )
    labels = km.fit_predict(Z)
    pc1 = Z[:, 0]
    return np.lexsort((pc1, labels))


def form_bags(regime, X, y, P, n, rng, Z=None, rho=None, ng=60, return_unit=False, groups=None):
    """Form bags of size n from the pool.

    X is the pool feature matrix (used by the cluster regime unless the embedding Z
    is supplied). Leftover items are dropped at random so that every bag has exactly
    n items. The group regime clusters the pool into ng groups and drops leftovers per
    group; with groups (unit id per pool item) the given groups are used instead of
    clustering. Returns (idx, bag): idx are pool indices of the kept items in bag order
    and bag gives the bag id (0..nb-1) of each kept item. With return_unit (group regime
    only) a third array gives the group id of each bag.
    """
    y = np.asarray(y)
    N = len(y)
    K = int(P.shape[1])
    if return_unit and regime != "group":
        raise ValueError("return_unit is only defined for the group regime")
    if groups is not None and regime != "group":
        raise ValueError("groups are only used by the group regime")
    if regime == "group":
        if groups is None:
            if Z is None:
                Z = pool_embedding(X)
            idx, bag, unit = _group_bags(Z, n, rng, ng)
        else:
            groups = np.asarray(groups, dtype=np.int64)
            idx, bag, unit = _group_bags(None, n, rng, int(groups.max()) + 1, labels=groups)
        return (idx, bag, unit) if return_unit else (idx, bag)
    nb = N // n
    keep = np.sort(rng.permutation(N)[: nb * n])  # random drop of leftover items

    if regime == "random":
        order = keep[rng.permutation(len(keep))]
    elif regime == "cluster":
        if Z is None:
            Z = pool_embedding(X)
        Zs = Z[keep]
        local = _cluster_order(Zs, n, rng)
        order = keep[local]
    elif regime == "predclass":
        pred = P[keep].argmax(axis=1)
        conf = P[keep].max(axis=1)
        local = np.lexsort((-conf, pred))
        order = keep[local]
    elif regime == "purity":
        if rho is None:
            raise ValueError("purity regime requires rho")
        perm = keep[rng.permutation(len(keep))]
        use_label = rng.random(len(perm)) < rho
        key = np.where(use_label, y[perm].astype(float), rng.uniform(0.0, K - 1, len(perm)))
        order = perm[np.argsort(key, kind="stable")]
    else:
        raise ValueError(f"unknown regime {regime}")

    idx = order
    bag = np.repeat(np.arange(nb), n)
    return idx, bag


def split_bags(nb, rng):
    """Random 50/50 split of bag ids into calibration and test bags.

    Returns boolean array is_cal of length nb.
    """
    perm = rng.permutation(nb)
    is_cal = np.zeros(nb, dtype=bool)
    is_cal[perm[: nb // 2]] = True
    return is_cal


def make_cal_test(regime, X, y, P, n, rng, Z=None, rho=None, return_unit=False, groups=None, split_units=False):
    """Form bags, split them into calibration and test, and relabel bag ids to 0..m-1.

    Returns dict with cal_idx, cal_bag, test_idx, test_bag, and the number of bags
    in each split (m_cal, m_test). With return_unit (group regime only) also cal_unit and
    test_unit, the group id of each calibration and test bag. With split_units (group regime)
    whole units are split at random into two halves: the bags of the first half are the
    calibration bags and the bags of the other units are the test bags.
    """
    out = form_bags(regime, X, y, P, n, rng, Z=Z, rho=rho, return_unit=return_unit or split_units,
                    groups=groups)
    idx, bag = out[0], out[1]
    nb = int(bag.max()) + 1 if len(bag) else 0
    if split_units:
        unit = out[2]
        ids = np.unique(unit)
        cal_units = rng.permutation(ids)[: len(ids) // 2]
        is_cal = np.isin(unit, cal_units)
    else:
        is_cal = split_bags(nb, rng)
    new_id = np.full(nb, -1, dtype=np.int64)
    cal_ids = np.flatnonzero(is_cal)
    test_ids = np.flatnonzero(~is_cal)
    new_id[cal_ids] = np.arange(len(cal_ids))
    new_id[test_ids] = np.arange(len(test_ids))

    item_cal = is_cal[bag]
    cal_idx = idx[item_cal]
    cal_bag = new_id[bag[item_cal]]
    test_idx = idx[~item_cal]
    test_bag = new_id[bag[~item_cal]]
    res = {
        "cal_idx": cal_idx,
        "cal_bag": cal_bag,
        "test_idx": test_idx,
        "test_bag": test_bag,
        "m_cal": len(cal_ids),
        "m_test": len(test_ids),
    }
    if return_unit or split_units:
        unit = out[2]
        res["cal_unit"] = unit[cal_ids]
        res["test_unit"] = unit[test_ids]
    return res
