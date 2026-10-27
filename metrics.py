"""Evaluation metrics, implemented with NumPy + pandas.

Noise convention: label -1 means noise (DBSCAN only).
"""
import numpy as np
import pandas as pd

from dbscan import pairwise_distances


def silhouette_score(X, labels, exclude_noise=True):
    """Mean silhouette s(i) = (b_i - a_i) / max(a_i, b_i).

    a_i = mean distance to the other points of i's cluster,
    b_i = smallest mean distance to the points of another cluster,
    s(i) = 0 for points in singleton clusters. Noise points are dropped
    first (exclude_noise=True). Returns nan if fewer than 2 clusters remain.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    if exclude_noise:
        keep = labels != -1
        X, labels = X[keep], labels[keep]
    clusters = np.unique(labels)
    if len(clusters) < 2:
        return np.nan
    D = pairwise_distances(X)
    # mean distance from every point to every cluster
    onehot = (labels[:, None] == clusters[None, :]).astype(float)
    counts = onehot.sum(0)
    sums = D @ onehot
    own = np.searchsorted(clusters, labels)
    own_count = counts[own]
    a = np.where(own_count > 1, sums[np.arange(len(X)), own] / np.maximum(own_count - 1, 1), 0.0)
    mean_other = sums / counts
    mean_other[np.arange(len(X)), own] = np.inf
    b = mean_other.min(1)
    s = np.where(own_count > 1, (b - a) / np.maximum(a, b), 0.0)
    return float(s.mean())


def _comb2(x):
    x = np.asarray(x, dtype=float)
    return x * (x - 1) / 2.0


def adjusted_rand_index(labels_true, labels_pred):
    """Adjusted Rand Index (Hubert & Arabie, 1985). 1 = identical partitions
    (up to renaming), ~0 = random agreement. Noise (-1) is treated as its own
    group, i.e. it is penalized if it does not match the true structure."""
    table = pd.crosstab(np.asarray(labels_true), np.asarray(labels_pred)).to_numpy()
    n = table.sum()
    sum_ij = _comb2(table).sum()
    sum_a = _comb2(table.sum(1)).sum()
    sum_b = _comb2(table.sum(0)).sum()
    expected = sum_a * sum_b / _comb2(n)
    max_index = (sum_a + sum_b) / 2.0
    if max_index == expected:
        return 1.0
    return float((sum_ij - expected) / (max_index - expected))


def normalized_mutual_info(labels_true, labels_pred):
    """NMI with arithmetic-mean normalization: I(U,V) / ((H(U) + H(V)) / 2)."""
    table = pd.crosstab(np.asarray(labels_true), np.asarray(labels_pred)).to_numpy(dtype=float)
    p = table / table.sum()
    pu, pv = p.sum(1), p.sum(0)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / np.outer(pu, pv)[nz])).sum()
    h = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    denom = (h(pu) + h(pv)) / 2.0
    return 1.0 if denom == 0 else float(mi / denom)


def cluster_summary(labels):
    """Number of clusters, noise fraction and cluster sizes."""
    labels = np.asarray(labels)
    sizes = pd.Series(labels[labels != -1]).value_counts().sort_index()
    return {
        "n_clusters": int(len(sizes)),
        "noise_frac": float(np.mean(labels == -1)),
        "sizes": sizes.to_dict(),
    }
