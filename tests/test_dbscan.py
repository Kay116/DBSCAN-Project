"""Correctness tests for our DBSCAN. Run with:  python -m pytest -q"""
import numpy as np
import pytest

from dbscan import dbscan, k_distances, pairwise_distances, region_queries
from metrics import adjusted_rand_index
from baselines import kmeans
from synthetic import HAND_X, HAND_LABELS, HAND_CORE, make_moons, make_blobs


def check_invariants(X, labels, is_core, eps):
    """Properties every correct DBSCAN result must satisfy (Section 2)."""
    D = pairwise_distances(X)
    close = D <= eps + 1e-12
    core = np.flatnonzero(is_core)
    # 1. core points within eps of each other share a cluster
    for i in core:
        nb_core = core[close[i, core]]
        assert np.all(labels[nb_core] == labels[i])
    # 2. every core point is in a cluster
    assert np.all(labels[core] >= 0)
    # 3. every border point is within eps of a core point of its own cluster
    border = np.flatnonzero(~is_core & (labels >= 0))
    for i in border:
        assert np.any(close[i, core] & (labels[core] == labels[i]))
    # 4. no noise point is within eps of any core point
    for i in np.flatnonzero(labels == -1):
        assert not np.any(close[i, core])


def test_hand_example():
    labels, is_core = dbscan(HAND_X, eps=1.0, min_pts=3)
    assert np.array_equal(is_core, HAND_CORE)
    assert np.array_equal(labels, HAND_LABELS)
    check_invariants(HAND_X, labels, is_core, 1.0)


def test_tiny_eps_gives_all_noise():
    X, _ = make_blobs([[0, 0], [5, 5]], n_per=30, seed=1)
    labels, is_core = dbscan(X, eps=1e-6, min_pts=2)
    assert np.all(labels == -1) and not is_core.any()


def test_huge_eps_gives_one_cluster():
    X, _ = make_blobs([[0, 0], [5, 5]], n_per=30, seed=1)
    labels, is_core = dbscan(X, eps=1e6, min_pts=5)
    assert np.all(labels == 0) and is_core.all()


def test_min_pts_one_every_point_is_core():
    X, _ = make_blobs([[0, 0], [5, 5]], n_per=30, seed=2)
    labels, is_core = dbscan(X, eps=0.3, min_pts=1)
    assert is_core.all() and np.all(labels >= 0)


def test_two_moons_recovered_and_kmeans_fails():
    X, y = make_moons(400, noise=0.05, seed=0)
    labels, is_core = dbscan(X, eps=0.2, min_pts=5)
    check_invariants(X, labels, is_core, 0.2)
    assert adjusted_rand_index(y, labels) > 0.95
    km_labels, _, _ = kmeans(X, 2, seed=0)
    assert adjusted_rand_index(y, km_labels) < 0.5


def test_core_and_noise_do_not_depend_on_order():
    X, _ = make_moons(300, noise=0.08, seed=3)
    labels, is_core = dbscan(X, eps=0.15, min_pts=6)
    perm = np.random.default_rng(0).permutation(len(X))
    labels_p, is_core_p = dbscan(X[perm], eps=0.15, min_pts=6)
    assert np.array_equal(is_core[perm], is_core_p)
    assert np.array_equal(labels[perm] == -1, labels_p == -1)
    # core points are grouped identically (up to renaming of clusters)
    core = is_core[perm]
    assert adjusted_rand_index(labels[perm][core], labels_p[core]) == pytest.approx(1.0)


def test_chunking_does_not_change_neighborhoods():
    X, _ = make_blobs([[0, 0], [3, 3]], n_per=50, seed=4)
    a = region_queries(X, 0.7, chunk_size=7)
    b = region_queries(X, 0.7, chunk_size=10_000)
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_k_distances():
    X = np.array([[0.0], [1.0], [3.0]])
    # 2nd-nearest (counting itself first): 1, 1, 2  -> sorted descending
    assert np.allclose(k_distances(X, 2), [2.0, 1.0, 1.0])


def test_bad_parameters():
    with pytest.raises(ValueError):
        dbscan(HAND_X, eps=0, min_pts=3)
    with pytest.raises(ValueError):
        dbscan(HAND_X, eps=1, min_pts=0)


# ----- comparison with a trusted implementation (tests only) ---------------
@pytest.mark.parametrize("eps,min_pts,seed", [(0.2, 5, 0), (0.12, 4, 1), (0.3, 10, 2)])
def test_matches_scikit_learn(eps, min_pts, seed):
    skc = pytest.importorskip("sklearn.cluster")
    X, _ = make_moons(400, noise=0.07, seed=seed)
    labels, is_core = dbscan(X, eps, min_pts)
    ref = skc.DBSCAN(eps=eps, min_samples=min_pts).fit(X)
    ref_core = np.zeros(len(X), bool)
    ref_core[ref.core_sample_indices_] = True
    assert np.array_equal(is_core, ref_core)
    assert np.array_equal(labels == -1, ref.labels_ == -1)
    # identical partitions up to cluster renaming (border ties could differ;
    # with this data they do not)
    assert adjusted_rand_index(ref.labels_, labels) == pytest.approx(1.0)
