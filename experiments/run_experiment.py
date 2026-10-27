"""Run DBSCAN and the baselines on one dataset.

Usage (from the repository root):
    python experiments/run_experiment.py seeds
    python experiments/run_experiment.py wholesale
    python experiments/run_experiment.py taxi
    python experiments/run_experiment.py moons      # synthetic sanity check

Outputs go to results/<dataset>_*.csv and results/<dataset>_*.png:
  * k-distance plot (for choosing eps)
  * grid of eps x min_pts with n_clusters, noise %, silhouette, (ARI, NMI)
  * comparison of the best DBSCAN setting with k-means and Ward
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines import agglomerative_ward, kmeans  # noqa: E402
from dbscan import dbscan, k_distances  # noqa: E402
from metrics import (adjusted_rand_index, cluster_summary,  # noqa: E402
                     normalized_mutual_info, silhouette_score)
from preprocess import load_seeds, load_taxi, load_wholesale, pca_2d  # noqa: E402
from synthetic import make_moons  # noqa: E402

RESULTS = ROOT / "results"
WARD_MAX_N = 2000   # O(n^3) baseline: subsample above this size


def load(name):
    """Return (X, y_true or None, k for the baselines)."""
    if name == "seeds":
        X, y, _ = load_seeds()
        return X, y, 3
    if name == "wholesale":
        X, _ = load_wholesale()
        return X, None, None
    if name == "taxi":
        X, _ = load_taxi()
        return X, None, None
    if name == "moons":
        X, y = make_moons(400, noise=0.06, seed=0)
        return X, y, 2
    raise SystemExit(f"unknown dataset {name!r}")


def evaluate(X, labels, y):
    row = cluster_summary(labels)
    row.pop("sizes")
    row["silhouette"] = silhouette_score(X, labels)
    if y is not None:
        row["ARI"] = adjusted_rand_index(y, labels)
        row["NMI"] = normalized_mutual_info(y, labels)
    return row


def choose_k_by_silhouette(X, ks=range(2, 9)):
    scores = {k: silhouette_score(X, kmeans(X, k, seed=0)[0]) for k in ks}
    return max(scores, key=scores.get)


def main(name):
    RESULTS.mkdir(exist_ok=True)
    X, y, k = load(name)
    n, d = X.shape
    print(f"{name}: n = {n}, d = {d}")

    # 1. k-distance curve -> candidate eps values around its elbow
    min_pts_grid = sorted({max(d + 1, 4), 2 * d, 2 * d + 4})
    kd = k_distances(X, 2 * d)
    # geometric grid from well below the typical k-NN distance to beyond the
    # elbow of the k-distance curve (the 95th percentile of kd)
    eps_grid = np.round(np.geomspace(0.5 * np.median(kd), 1.5 * np.quantile(kd, 0.95), 15), 3)

    # 2. sensitivity grid
    rows = []
    for m in min_pts_grid:
        for eps in eps_grid:
            labels, _ = dbscan(X, eps, m)
            rows.append({"eps": eps, "min_pts": m, **evaluate(X, labels, y)})
    grid = pd.DataFrame(rows)
    grid.to_csv(RESULTS / f"{name}_dbscan_grid.csv", index=False)

    # best setting: by ARI if labels exist; otherwise by silhouette among
    # settings that find >= 2 clusters and label <= 20% of points as noise.
    # If no such setting exists, the data has no multi-cluster density
    # structure, and DBSCAN is used as an outlier detector: MinPts = 2d and
    # the smallest eps that labels at most 10% of points as noise.
    if y is not None:
        best = grid.sort_values("ARI", ascending=False).iloc[0]
    else:
        ok = grid[(grid.n_clusters >= 2) & (grid.noise_frac <= 0.2)]
        if len(ok):
            best = ok.sort_values("silhouette", ascending=False).iloc[0]
        else:
            cand = grid[(grid.min_pts == 2 * d) & (grid.n_clusters >= 1) & (grid.noise_frac <= 0.10)]
            best = cand.sort_values("eps").iloc[0]
            print("\nNo setting gives >= 2 clusters with <= 20% noise: DBSCAN finds one dense "
                  f"group plus outliers. Using eps={best.eps}, MinPts={2 * d} "
                  f"({best.noise_frac:.1%} of points flagged as outliers).")
    eps, m = float(best.eps), int(best.min_pts)

    # 3. DBSCAN vs baselines (same preprocessed X, same metrics)
    t = time.perf_counter(); db_labels, _ = dbscan(X, eps, m); t_db = time.perf_counter() - t
    k = k or choose_k_by_silhouette(X)
    t = time.perf_counter(); km_labels = kmeans(X, k, seed=0)[0]; t_km = time.perf_counter() - t
    if n > WARD_MAX_N:
        idx = np.random.default_rng(0).choice(n, WARD_MAX_N, replace=False)
    else:
        idx = np.arange(n)
    t = time.perf_counter(); ward_labels = agglomerative_ward(X[idx], k); t_w = time.perf_counter() - t

    comp = pd.DataFrame([
        {"method": f"DBSCAN (eps={eps}, min_pts={m})", **evaluate(X, db_labels, y), "seconds": t_db},
        {"method": f"k-means (k={k})", **evaluate(X, km_labels, y), "seconds": t_km},
        {"method": f"Ward (k={k})" + (f", n={len(idx)}" if len(idx) < n else ""),
         **evaluate(X[idx], ward_labels, None if y is None else y[idx]), "seconds": t_w},
    ])
    comp.to_csv(RESULTS / f"{name}_comparison.csv", index=False)
    pd.set_option("display.width", 140)
    print("\nTop DBSCAN settings:\n", grid.sort_values(
        "ARI" if y is not None else "silhouette", ascending=False).head(8).to_string(index=False))
    print("\nComparison:\n", comp.round(3).to_string(index=False))

    # 4. figures (matplotlib is used only for plotting)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(kd)
    ax.set(xlabel="points sorted by distance", ylabel=f"{2 * d}-NN distance",
           title=f"{name}: k-distance plot")
    fig.tight_layout(); fig.savefig(RESULTS / f"{name}_kdistance.png", dpi=150); plt.close(fig)

    Z = pca_2d(X)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    for ax, lab, title in zip(axes, [db_labels, km_labels, None],
                              ["DBSCAN (grey = noise)", "k-means",
                               "true labels" if y is not None else
                               ("Ward (grey = not in subsample)" if len(idx) < n else "Ward")]):
        if lab is None:
            if y is not None:
                lab = y
            else:
                lab = np.full(n, -1); lab[idx] = ward_labels
        noise = lab == -1
        ax.scatter(Z[noise, 0], Z[noise, 1], s=8, c="lightgrey")
        ax.scatter(Z[~noise, 0], Z[~noise, 1], s=8, c=lab[~noise], cmap="tab10")
        ax.set_title(title)
    fig.suptitle(f"{name}: first two principal components")
    fig.tight_layout(); fig.savefig(RESULTS / f"{name}_clusters.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "moons")
