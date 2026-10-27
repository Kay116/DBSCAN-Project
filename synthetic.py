"""Synthetic datasets with known structure, for testing (NumPy only)."""
import numpy as np


def make_moons(n=300, noise=0.05, seed=0):
    """Two interleaving half-circles. Returns (X, y)."""
    rng = np.random.default_rng(seed)
    n1 = n // 2
    n2 = n - n1
    t1 = np.linspace(0, np.pi, n1)
    t2 = np.linspace(0, np.pi, n2)
    upper = np.c_[np.cos(t1), np.sin(t1)]
    lower = np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]
    X = np.vstack([upper, lower]) + rng.normal(scale=noise, size=(n, 2))
    y = np.r_[np.zeros(n1, int), np.ones(n2, int)]
    return X, y


def make_blobs(centers, n_per=100, sd=0.5, seed=0):
    """Gaussian blobs around the given centers. Returns (X, y)."""
    rng = np.random.default_rng(seed)
    centers = np.asarray(centers, dtype=float)
    X = np.vstack([c + rng.normal(scale=sd, size=(n_per, centers.shape[1])) for c in centers])
    y = np.repeat(np.arange(len(centers)), n_per)
    return X, y


# Small example that can be checked by hand (eps = 1, min_pts = 3).
HAND_X = np.array([
    [0, 0], [0, 1], [1, 0], [1, 1],   # unit square: all 4 are core (3 points within 1)
    [2, 0],                           # 2 neighbors (itself, (1,0)) -> border of cluster 0
    [10, 10], [10, 11], [11, 10],     # (10,10) core; the other two are border
    [5, 5],                           # isolated -> noise
    [2, 2],                           # sqrt(2) from (1,1) > 1 -> noise
], dtype=float)
HAND_LABELS = np.array([0, 0, 0, 0, 0, 1, 1, 1, -1, -1])
HAND_CORE = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0], dtype=bool)
