"""Tests for analysis.py and the taxi filters."""
import numpy as np
import pandas as pd

from analysis import (common_silhouette, crosstab_with_noise, noise_cap_sensitivity,
                      select_setting_unsupervised, subsample_stability)
from preprocess import TAXI_FILTERS, clean_taxi, load_taxi, taxi_filter_report
from synthetic import make_blobs


def test_crosstab_has_noise_column():
    tab = crosstab_with_noise([0, 0, 1, 1], [0, -1, 1, 1], {0: "a", 1: "b"})
    assert list(tab.columns) == ["cluster 0", "cluster 1", "noise"]
    assert tab.loc["a", "noise"] == 1 and tab.to_numpy().sum() == 4
    # noise column present even without noise points
    assert "noise" in crosstab_with_noise([0, 1], [0, 1]).columns


def test_common_silhouette_same_points_and_nan_rule():
    X, _ = make_blobs([[0, 0], [10, 0]], n_per=20, sd=0.3, seed=0)
    a = np.r_[np.zeros(20, int), np.ones(20, int)]
    a_noise = a.copy(); a_noise[:3] = -1
    scores, n_common = common_silhouette(X, {"a": a_noise, "b": a}, a_noise != -1)
    assert n_common == 37
    assert np.isclose(scores["a"], scores["b"])
    # a method with one cluster on the common points -> all nan
    scores, _ = common_silhouette(X, {"a": a, "one": np.zeros(40, int)}, np.ones(40, bool))
    assert all(np.isnan(v) for v in scores.values())


def test_select_setting_unsupervised_rules():
    grid = pd.DataFrame({"eps": [1.0, 2.0, 3.0], "min_pts": [4, 4, 4],
                         "n_clusters": [1, 1, 1], "noise_frac": [0.3, 0.08, 0.02],
                         "silhouette": [np.nan] * 3})
    row, rule = select_setting_unsupervised(grid, d=2)
    assert rule == "outliers" and row.eps == 2.0
    caps = noise_cap_sensitivity(grid, d=2, caps=(0.05, 0.10))
    assert list(caps.eps) == [3.0, 2.0]
    grid.loc[1, "n_clusters"] = 2; grid.loc[1, "silhouette"] = 0.5
    row, rule = select_setting_unsupervised(grid, d=2)
    assert rule == "clusters" and row.eps == 2.0


def test_subsample_stability():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(200, 2)) * 0.3, [[8, 8], [-8, 8], [8, -8]]])
    pairs, rates = subsample_stability(X, eps=0.5, min_pts=4, n_pairs=10, frac=0.8, seed=1)
    assert len(pairs) == 10 and (pairs.overlap > 0).all()
    assert pairs.agreement.between(0, 1).all()
    # far outliers are flagged every time they are sampled
    far = rates.iloc[-3:]
    assert ((far.times_flagged == far.times_sampled) | (far.times_sampled == 0)).all()
    assert rates.times_sampled.sum() == 10 * 2 * 162


def _fake_taxi(n=300, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-06-01")
    dur = rng.uniform(1, 60, n); dur[:5] = 400          # too long
    pick = start + pd.to_timedelta(rng.uniform(0, 1e5, n), unit="s")
    df = pd.DataFrame({"tpep_pickup_datetime": pick,
                       "tpep_dropoff_datetime": pick + pd.to_timedelta(dur, unit="m"),
                       "trip_distance": rng.uniform(0.5, 20, n),
                       "fare_amount": rng.uniform(5, 80, n)})
    df.loc[5:7, "fare_amount"] = 600                    # too expensive
    df.loc[8, "trip_distance"] = 0                      # zero distance
    return df


def test_taxi_filters_and_nested_samples():
    raw = _fake_taxi()
    rep = taxi_filter_report(raw)
    assert rep.attrs["n_eligible"] == len(clean_taxi(raw)) == 300 - 9
    assert rep.set_index("feature").loc["duration_min", "n_at_or_above_upper"] == 5
    assert rep.set_index("feature").loc["fare_amount", "n_at_or_above_upper"] == 3
    clean = clean_taxi(raw)
    for col, lo, hi, _ in TAXI_FILTERS:
        assert (clean[col] > lo).all() and (clean[col] < hi).all()
    _, small = load_taxi(n_sample=100, raw=raw)
    _, big = load_taxi(n_sample=250, raw=raw)
    pd.testing.assert_frame_equal(small, big.iloc[:100])
