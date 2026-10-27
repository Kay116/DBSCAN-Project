"""DBSCAN implemented from scratch with NumPy.

Reference: Ester, Kriegel, Sander & Xu (1996), "A Density-Based Algorithm for
Discovering Clusters in Large Spatial Databases with Noise", KDD-96.

Conventions
-----------
* Distances are Euclidean.
* The eps-neighborhood N_eps(p) = {q : ||p - q|| <= eps} INCLUDES p itself,
  so p is a core point iff |N_eps(p)| >= min_pts (same convention as the
  original paper and scikit-learn).
* Labels: clusters are numbered 0, 1, 2, ...; noise is -1.
"""
from collections import deque

import numpy as np

NOISE = -1
UNVISITED = -2


def pairwise_sq_distances(A, B=None):
    """Squared Euclidean distances between rows of A and rows of B.

    Uses ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b, so the work is one matrix
    product. Small negative values from rounding are clipped to 0.
    """
    A = np.asarray(A, dtype=float)
    B = A if B is None else np.asarray(B, dtype=float)
    sq = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    np.maximum(sq, 0.0, out=sq)
    return sq


def pairwise_distances(A, B=None):
    """Euclidean distance matrix between rows of A and rows of B."""
    return np.sqrt(pairwise_sq_distances(A, B))


def region_queries(X, eps, chunk_size=2000):
    """Return a list whose i-th entry is the index array of N_eps(x_i).

    Distances are computed `chunk_size` rows at a time, so memory is
    O(chunk_size * n) instead of O(n^2). Time is O(n^2 d).
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    eps_sq = eps * eps
    neighbors = []
    for start in range(0, n, chunk_size):
        block = pairwise_sq_distances(X[start:start + chunk_size], X)
        for row in block:
            neighbors.append(np.flatnonzero(row <= eps_sq))
    return neighbors


def dbscan(X, eps, min_pts, chunk_size=2000):
    """Cluster the rows of X with DBSCAN.

    Parameters
    ----------
    X : array of shape (n, d)
    eps : float > 0, neighborhood radius
    min_pts : int >= 1, minimum |N_eps(p)| for p to be a core point

    Returns
    -------
    labels : int array (n,), cluster id per point, -1 for noise
    is_core : bool array (n,), True for core points
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    if min_pts < 1:
        raise ValueError("min_pts must be at least 1")
    X = np.asarray(X, dtype=float)
    n = X.shape[0]

    # Step 1: eps-neighborhoods and core points.
    neighbors = region_queries(X, eps, chunk_size)
    sizes = np.fromiter((len(nb) for nb in neighbors), dtype=int, count=n)
    is_core = sizes >= min_pts

    # Step 2: grow clusters from unvisited core points by breadth-first search.
    # Only core points expand the frontier; border points are labeled but
    # do not spread the cluster (density-reachability is not symmetric).
    labels = np.full(n, UNVISITED, dtype=int)
    cluster = -1
    for i in range(n):
        if not is_core[i] or labels[i] != UNVISITED:
            continue
        cluster += 1
        labels[i] = cluster
        queue = deque(neighbors[i])
        while queue:
            j = queue.popleft()
            if labels[j] != UNVISITED:
                continue
            labels[j] = cluster
            if is_core[j]:
                queue.extend(neighbors[j])

    # Step 3: everything not reached from a core point is noise.
    labels[labels == UNVISITED] = NOISE
    return labels, is_core


def k_distances(X, k, chunk_size=2000):
    """Distance from each point to its k-th nearest neighbor (counting itself
    as the 1st), sorted in decreasing order. Plotting this curve and picking
    the "elbow" is the standard heuristic for choosing eps with min_pts = k.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and n")
    out = np.empty(n)
    for start in range(0, n, chunk_size):
        block = pairwise_sq_distances(X[start:start + chunk_size], X)
        out[start:start + len(block)] = np.partition(block, k - 1, axis=1)[:, k - 1]
    return np.sort(np.sqrt(out))[::-1]


def point_types(labels, is_core):
    """Return an array of 'core' / 'border' / 'noise' strings."""
    types = np.where(is_core, "core", "border").astype(object)
    types[labels == NOISE] = "noise"
    return types
