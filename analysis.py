"""Extra analyses used by experiments/run_experiment.py (NumPy + pandas only).

* select_setting_unsupervised: choose (eps, MinPts) without any labels
* noise_cap_sensitivity: how the outlier fallback depends on its noise cap
* subsample_stability: are the same points flagged as noise across
  subsamples drawn without replacement?
* common_silhouette: silhouette of every method on the SAME points
  (the points DBSCAN put in clusters)
* crosstab_with_noise: true class x cluster table with a noise column
"""
import numpy as np
import pandas as pd

from dbscan import dbscan
from metrics import silhouette_score

NOISE_CAP = 0.20      # max noise fraction for a "clustering" setting
OUTLIER_CAP = 0.10    # max noise fraction in the outlier-detector fallback


def select_setting_unsupervised(grid, d, noise_cap=NOISE_CAP, outlier_cap=OUTLIER_CAP):
    """Pick one row of the eps x MinPts grid without using labels.

    Rule 1: among settings with >= 2 clusters and noise <= noise_cap, take the
    highest silhouette. Rule 2 (no such setting): DBSCAN is used as an outlier
    detector, MinPts = 2d and the smallest eps that flags <= outlier_cap of
    the points. Returns (row, rule) with rule in {"clusters", "outliers"}.
    """
    ok = grid[(grid.n_clusters >= 2) & (grid.noise_frac <= noise_cap)]
    if len(ok):
        return ok.sort_values("silhouette", ascending=False).iloc[0], "clusters"
    cand = grid[(grid.min_pts == 2 * d) & (grid.n_clusters >= 1) & (grid.noise_frac <= outlier_cap)]
    return cand.sort_values("eps").iloc[0], "outliers"


def noise_cap_sensitivity(grid, d, caps=(0.05, 0.10, 0.15, 0.20)):
    """For each noise cap of the outlier fallback, the eps it selects and the
    share of points it flags. Shows how much the cap itself decides the count."""
    rows = []
    for cap in caps:
        cand = grid[(grid.min_pts == 2 * d) & (grid.n_clusters >= 1) & (grid.noise_frac <= cap)]
        if len(cand):
            r = cand.sort_values("eps").iloc[0]
            rows.append({"noise_cap": cap, "eps": r.eps, "min_pts": int(r.min_pts),
                         "n_clusters": int(r.n_clusters), "noise_frac": r.noise_frac})
        else:
            rows.append({"noise_cap": cap, "eps": np.nan, "min_pts": 2 * d,
                         "n_clusters": np.nan, "noise_frac": np.nan})
    return pd.DataFrame(rows)


def subsample_stability(X, eps, min_pts, n_pairs=50, frac=0.8, seed=0):
    """Run DBSCAN on pairs of subsamples drawn WITHOUT replacement and compare
    the noise flags of the points that appear in both subsamples.

    Returns (pairs, rates):
      pairs: one row per pair with the overlap size, the noise fraction of
             each run, flag agreement on the overlap, and the Jaccard index
             of the two flagged sets restricted to the overlap
      rates: one row per point: times sampled, times flagged, flag rate
    eps and min_pts are kept fixed, so a subsample (lower density) tends to
    flag somewhat more points than the full data.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    m = int(round(frac * n))
    rng = np.random.default_rng(seed)
    sampled = np.zeros(n, int)
    flagged = np.zeros(n, int)
    rows = []
    for p in range(n_pairs):
        flags = []
        for _ in range(2):
            idx = np.sort(rng.choice(n, m, replace=False))
            labels, _ = dbscan(X[idx], eps, min_pts)
            f = np.zeros(n, bool)
            f[idx] = labels == -1
            inside = np.zeros(n, bool)
            inside[idx] = True
            sampled[idx] += 1
            flagged[f] += 1
            flags.append((inside, f))
        (in_a, f_a), (in_b, f_b) = flags
        both = in_a & in_b
        a, b = f_a[both], f_b[both]
        union = (a | b).sum()
        rows.append({
            "pair": p, "overlap": int(both.sum()),
            "noise_frac_a": f_a[in_a].mean(), "noise_frac_b": f_b[in_b].mean(),
            "flagged_a_in_overlap": int(a.sum()), "flagged_b_in_overlap": int(b.sum()),
            "flagged_both": int((a & b).sum()),
            "agreement": float((a == b).mean()),
            "jaccard": float((a & b).sum() / union) if union else 1.0,
        })
    rates = pd.DataFrame({"times_sampled": sampled, "times_flagged": flagged})
    rates["flag_rate"] = np.where(sampled > 0, flagged / np.maximum(sampled, 1), np.nan)
    return pd.DataFrame(rows), rates


def common_silhouette(X, labels_by_method, mask):
    """Silhouette of every method on the same points X[mask].

    Returns ({method: score}, n_points). If any method has fewer than two
    clusters on those points, every score is nan, so the methods are only
    compared when all of them can be scored on identical points.
    """
    X = np.asarray(X, dtype=float)
    mask = np.asarray(mask, bool)
    n_common = int(mask.sum())
    sub = {k: np.asarray(v)[mask] for k, v in labels_by_method.items()}
    if any(len(np.unique(v[v != -1])) < 2 for v in sub.values()):
        return {k: np.nan for k in sub}, n_common
    return {k: silhouette_score(X[mask], v) for k, v in sub.items()}, n_common


def crosstab_with_noise(y, labels, class_names=None):
    """Rows = true classes, columns = clusters, with noise (-1) as its own
    column called 'noise' (always present, possibly all zeros)."""
    y = np.asarray(y)
    if class_names is not None:
        y = np.asarray([class_names[v] for v in y])
    labels = np.asarray(labels)
    tab = pd.crosstab(pd.Series(y, name="class"), pd.Series(labels, name="cluster"))
    if -1 not in tab.columns:
        tab[-1] = 0
    cols = [c for c in sorted(tab.columns) if c != -1] + [-1]
    tab = tab[cols]
    tab.columns = [f"cluster {c}" for c in cols[:-1]] + ["noise"]
    return tab
