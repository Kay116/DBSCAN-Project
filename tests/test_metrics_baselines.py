"""Tests for metrics and baselines. Run with:  python -m pytest -q"""
import numpy as np
import pytest

from baselines import agglomerative_ward, kmeans
from metrics import (adjusted_rand_index, cluster_summary,
                     normalized_mutual_info, silhouette_score)
from preprocess import zscore
from synthetic import make_blobs

FAR_BLOBS = [[0, 0], [20, 0], [0, 20]]


def test_ari_identical_and_renamed():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert adjusted_rand_index(y, y) == pytest.approx(1.0)
    assert adjusted_rand_index(y, np.array([5, 5, 9, 9, 7, 7])) == pytest.approx(1.0)


def test_ari_hand_value():
    # contingency [[2,1],[0,3]]: sum_ij C = 1+3 = 4, rows C(3)+C(3) = 6,
    # cols C(2)+C(4) = 7, C(6,2) = 15 -> expected = 6*7/15 = 2.8,
    # max = (6+7)/2 = 6.5 -> ARI = (4 - 2.8) / (6.5 - 2.8) = 12/37
    y = [0, 0, 0, 1, 1, 1]
    p = [0, 0, 1, 1, 1, 1]
    assert adjusted_rand_index(y, p) == pytest.approx(12 / 37)
    # a partition with only chance-level agreement scores 0
    assert adjusted_rand_index([0, 0, 1, 1], [0, 0, 0, 1]) == pytest.approx(0.0)


def test_nmi_bounds():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert normalized_mutual_info(y, y) == pytest.approx(1.0)
    assert 0 <= normalized_mutual_info(y, [0, 1, 0, 1, 0, 1]) < 0.5


def test_silhouette_far_blobs_close_to_one():
    X, y = make_blobs(FAR_BLOBS, n_per=40, sd=0.5, seed=0)
    assert silhouette_score(X, y) > 0.9


def test_silhouette_excludes_noise_and_single_cluster_nan():
    X, y = make_blobs(FAR_BLOBS, n_per=20, seed=1)
    y_noise = y.copy()
    y_noise[:5] = -1
    assert np.isfinite(silhouette_score(X, y_noise))
    assert np.isnan(silhouette_score(X, np.zeros(len(X), int)))


def test_cluster_summary():
    s = cluster_summary([0, 0, 1, -1])
    assert s["n_clusters"] == 2 and s["noise_frac"] == pytest.approx(0.25)


def test_zscore():
    Z = zscore(np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]]))
    assert np.allclose(Z[:, 0], [-1, 0, 1]) and np.allclose(Z[:, 1], 0)


def test_kmeans_recovers_blobs():
    X, y = make_blobs(FAR_BLOBS, n_per=50, seed=2)
    labels, centers, inertia = kmeans(X, 3, seed=0)
    assert adjusted_rand_index(y, labels) == pytest.approx(1.0)
    assert inertia > 0 and centers.shape == (3, 2)


def test_ward_recovers_blobs():
    X, y = make_blobs(FAR_BLOBS, n_per=30, seed=3)
    assert adjusted_rand_index(y, agglomerative_ward(X, 3)) == pytest.approx(1.0)


def test_ward_matches_scikit_learn():
    skc = pytest.importorskip("sklearn.cluster")
    X, _ = make_blobs([[0, 0], [2, 1], [1, 3], [4, 4]], n_per=40, sd=0.9, seed=5)
    for k in (2, 3, 5):
        ref = skc.AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        assert adjusted_rand_index(ref, agglomerative_ward(X, k)) == pytest.approx(1.0)


def test_metrics_match_scikit_learn():
    skm = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    a = rng.integers(0, 3, 120)
    b = rng.integers(0, 4, 120)
    assert adjusted_rand_index(a, b) == pytest.approx(skm.adjusted_rand_score(a, b))
    assert normalized_mutual_info(a, b) == pytest.approx(skm.normalized_mutual_info_score(a, b))
    assert silhouette_score(X, b) == pytest.approx(skm.silhouette_score(X, b))
