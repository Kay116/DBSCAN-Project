"""Baseline clustering methods, implemented from scratch with NumPy.

* k-means (Lloyd's algorithm, k-means++ initialization, several restarts)
* agglomerative hierarchical clustering with Ward linkage
  (Lance-Williams update; O(n^3) time, O(n^2) memory -> use for n <= ~2000)
"""
import numpy as np

from dbscan import pairwise_sq_distances


# ---------------------------------------------------------------- k-means
def _kmeans_pp_init(X, k, rng):
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    d2 = pairwise_sq_distances(X, centers[0][None, :]).ravel()
    for _ in range(1, k):
        probs = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        centers.append(X[rng.choice(n, p=probs)])
        d2 = np.minimum(d2, pairwise_sq_distances(X, centers[-1][None, :]).ravel())
    return np.array(centers)


def kmeans(X, k, n_init=10, max_iter=300, tol=1e-8, seed=0):
    """Return (labels, centers, inertia) of the best of `n_init` runs, where
    inertia = within-cluster sum of squared distances (the k-means objective)."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = _kmeans_pp_init(X, k, rng)
        prev = np.inf
        for _ in range(max_iter):
            d2 = pairwise_sq_distances(X, centers)
            labels = d2.argmin(axis=1)
            inertia = d2[np.arange(len(X)), labels].sum()
            for j in range(k):
                members = X[labels == j]
                # an empty cluster is re-seeded at the worst-fit point
                centers[j] = members.mean(axis=0) if len(members) else X[d2.min(1).argmax()]
            if prev - inertia <= tol * max(prev, 1.0):
                break
            prev = inertia
        d2 = pairwise_sq_distances(X, centers)
        labels = d2.argmin(axis=1)
        inertia = d2[np.arange(len(X)), labels].sum()
        if best is None or inertia < best[2]:
            best = (labels, centers.copy(), inertia)
    return best


# ---------------------------------------------------------------- Ward
def agglomerative_ward(X, n_clusters):
    """Ward-linkage agglomerative clustering; returns labels 0..n_clusters-1.

    Works on D_ij = ||x_i - x_j||^2 / 2, the Ward merge cost for two
    singletons, and updates it with the Lance-Williams formula
        D(k, i+j) = [(n_i+n_k) D(k,i) + (n_j+n_k) D(k,j) - n_k D(i,j)] / (n_i+n_j+n_k),
    which equals the increase in within-cluster sum of squares from a merge.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    D = pairwise_sq_distances(X) / 2.0
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    active = np.ones(n, dtype=bool)
    members = {i: [i] for i in range(n)}
    for _ in range(n - n_clusters):
        flat = np.argmin(D)
        i, j = divmod(flat, n)
        if i > j:
            i, j = j, i
        ni, nj, nk = size[i], size[j], size
        new = ((ni + nk) * D[i] + (nj + nk) * D[j] - nk * D[i, j]) / (ni + nj + nk)
        D[i, :] = new
        D[:, i] = new
        D[i, i] = np.inf
        D[j, :] = np.inf
        D[:, j] = np.inf
        D[~active, i] = np.inf
        D[i, ~active] = np.inf
        size[i] = ni + nj
        active[j] = False
        members[i].extend(members.pop(j))
    labels = np.empty(n, dtype=int)
    for c, idx in enumerate(members.values()):
        labels[idx] = c
    return labels
