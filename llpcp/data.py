"""Dataset loading and model-probability generation for the LLP conformal experiments."""

import os

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CACHE = os.path.join(PROJECT_ROOT, "data_cache")

DATASETS = ["satimage", "pendigits", "covertype", "fashion", "synthetic"]
# Weak-model variants: same pool, classifier trained on only WEAK_TRAIN points.
WEAK_DATASETS = [d + "_weak" for d in ["satimage", "covertype", "fashion"]]
WEAK_TRAIN = 500
# ACSIncome: income classes from PINCP, unit = state, at most ACS_PER_STATE rows per state.
ACS_CUTS = [20000, 40000, 65000, 100000]
ACS_PER_STATE = 2000


def _fetch(data_id=None, name=None, version=1):
    kwargs = dict(as_frame=False, parser="auto", data_home=DATA_CACHE)
    if data_id is not None:
        bunch = fetch_openml(data_id=data_id, **kwargs)
    else:
        bunch = fetch_openml(name=name, version=version, **kwargs)
    return np.asarray(bunch.data), np.asarray(bunch.target)


def _acs(seed=0):
    """Return (X, y, unit) for ACSIncome: y in 0..4 from PINCP, unit = state id 0..U-1."""
    frame = fetch_openml(data_id=43141, as_frame=True, parser="auto", data_home=DATA_CACHE).frame
    y = np.digitize(frame["PINCP"].to_numpy(dtype=np.float64), ACS_CUTS)
    st = np.unique(frame["ST"].to_numpy(), return_inverse=True)[1]
    X = frame.drop(columns=["PINCP", "ST"]).to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    keep = []
    for u in range(int(st.max()) + 1):
        members = np.flatnonzero(st == u)
        if len(members) > ACS_PER_STATE:
            members = rng.choice(members, ACS_PER_STATE, replace=False)
        keep.append(np.sort(members))
    keep = np.concatenate(keep)
    unit = np.unique(st[keep], return_inverse=True)[1]
    return X[keep], y[keep].astype(np.int64), unit.astype(np.int64)


def _synthetic(seed=0, n=20000, K=5, d=10):
    rng = np.random.default_rng(seed)
    means = rng.normal(0.0, 1.5, size=(K, d))
    y = rng.integers(0, K, size=n)
    X = means[y] + rng.standard_normal(size=(n, d))
    return X, y


def load_raw(name):
    """Return (X, y) with y encoded as integers 0..K-1."""
    if name == "satimage":
        X, y = _fetch(data_id=182)
    elif name == "pendigits":
        X, y = _fetch(data_id=32)
    elif name == "covertype":
        X, y = _fetch(data_id=1596)
        X = X.astype(np.float64)
        X, _, y, _ = train_test_split(X, y, train_size=40000, stratify=y, random_state=0)
    elif name == "fashion":
        X, y = _fetch(data_id=40996)
        X = X.astype(np.float64) / 255.0
    elif name == "synthetic":
        X, y = _synthetic(seed=0)
    elif name == "acsincome":
        X, y, _ = _acs()
    else:
        raise ValueError(f"unknown dataset {name}")
    y = LabelEncoder().fit_transform(y)
    return np.asarray(X, dtype=np.float64), y.astype(np.int64)


def get_model_probs(name, seed=0):
    """Train a classifier on a 40% stratified split and return the 60% pool.

    Returns dict with X (pool features), y (pool labels 0..K-1), P (pool probabilities, N x K),
    and K. Datasets with units (acsincome) also return unit (pool unit id per instance).
    Results are cached as .npz in data_cache/.
    """
    os.makedirs(DATA_CACHE, exist_ok=True)
    path = os.path.join(DATA_CACHE, f"{name}_seed{seed}.npz")
    if os.path.exists(path):
        with np.load(path) as z:
            out = {"X": z["X"], "y": z["y"], "P": z["P"], "K": int(z["K"])}
            if "unit" in z.files:
                out["unit"] = z["unit"]
            return out

    weak = name.endswith("_weak")
    base = name[: -len("_weak")] if weak else name
    unit = None
    if base == "acsincome":
        X, y, unit = _acs()
    else:
        X, y = load_raw(base)
    K = int(y.max()) + 1
    idx_tr, idx_pool = train_test_split(np.arange(len(y)), train_size=0.4, stratify=y, random_state=seed)
    X_tr, X_pool, y_tr, y_pool = X[idx_tr], X[idx_pool], y[idx_tr], y[idx_pool]
    if weak:
        X_tr, _, y_tr, _ = train_test_split(
            X_tr, y_tr, train_size=WEAK_TRAIN, stratify=y_tr, random_state=seed
        )
    if base == "fashion":
        model = MLPClassifier(
            hidden_layer_sizes=(256,), max_iter=30, early_stopping=True, random_state=seed
        )
    else:
        model = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    model.fit(X_tr, y_tr)
    P = model.predict_proba(X_pool)
    out = {
        "X": X_pool.astype(np.float32),
        "y": y_pool.astype(np.int64),
        "P": P.astype(np.float64),
        "K": np.int64(K),
    }
    if unit is not None:
        out["unit"] = unit[idx_pool]
    np.savez_compressed(path, **out)
    res = {"X": out["X"], "y": out["y"], "P": out["P"], "K": K}
    if unit is not None:
        res["unit"] = out["unit"]
    return res
