"""Run DBSCAN and the baselines on one dataset.

Usage (from the repository root):
    python experiments/run_experiment.py moons      # synthetic sanity check
    python experiments/run_experiment.py seeds      # pilot (labels used only for scoring)
    python experiments/run_experiment.py wholesale
    python experiments/run_experiment.py taxi       # 2,000 trips + 5,000-trip scale run

Outputs go to results/<dataset>_*.csv and results/<dataset>_*.png:
  * k-distance plot (for choosing eps)
  * grid of eps x min_pts with n_clusters, noise %, silhouette, (ARI, NMI)
  * cluster count and noise fraction against eps, one line per MinPts
  * comparison of the selected DBSCAN setting with k-means and Ward on the
    SAME points, with the number of points behind each silhouette and a
    silhouette recomputed on the points DBSCAN assigned to clusters
  * dataset-specific extras (see the end of main)

How settings are chosen
-----------------------
moons (sanity check only): the DBSCAN setting is picked by ARI against the
known moons and k = 2. This shows what DBSCAN CAN do; it is not a fair,
label-free comparison.
seeds, wholesale, taxi: NO labels are used for any choice. DBSCAN uses
analysis.select_setting_unsupervised and k is chosen by k-means silhouette
over k = 2..8. For Seeds, ARI and NMI against the varieties are computed only
afterwards, so the Seeds results are a pilot.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import (OUTLIER_CAP, common_silhouette, crosstab_with_noise,  # noqa: E402
                      noise_cap_sensitivity, select_setting_unsupervised,
                      subsample_stability)
from baselines import agglomerative_ward, kmeans  # noqa: E402
from dbscan import dbscan, k_distances  # noqa: E402
from metrics import (adjusted_rand_index, cluster_summary,  # noqa: E402
                     normalized_mutual_info, silhouette_score)
from preprocess import (TAXI_FILTERS, load_seeds, load_taxi, load_wholesale,  # noqa: E402
                        pca_2d, read_taxi, taxi_filter_report)
from synthetic import make_moons  # noqa: E402

RESULTS = ROOT / "results"
TAXI_N_COMPARE = 2000   # all three methods on the same trips (Ward is O(n^3))
TAXI_N_SCALE = 5000     # DBSCAN and k-means only, to study scale
SEEDS_VARIETIES = {0: "Kama", 1: "Rosa", 2: "Canadian"}


def load(name):
    """Return (X, y or None, k or None, select_by_labels)."""
    if name == "seeds":
        X, y, _ = load_seeds()
        return X, y, None, False          # pilot: labels only for scoring
    if name == "wholesale":
        X, _ = load_wholesale()
        return X, None, None, False
    if name == "taxi":
        X, _ = load_taxi(n_sample=TAXI_N_COMPARE)
        return X, None, None, False
    if name == "moons":
        X, y = make_moons(400, noise=0.06, seed=0)
        return X, y, 2, True              # sanity check: tuned with labels
    raise SystemExit(f"unknown dataset {name!r}")


def evaluate(X, labels, y):
    row = cluster_summary(labels)
    row.pop("sizes")
    row["silhouette"] = silhouette_score(X, labels)
    # number of points the silhouette is averaged over (noise excluded)
    row["n_silhouette"] = int(np.sum(np.asarray(labels) != -1)) if row["n_clusters"] >= 2 else 0
    if y is not None:
        row["ARI"] = adjusted_rand_index(y, labels)
        row["NMI"] = normalized_mutual_info(y, labels)
    return row


def choose_k_by_silhouette(X, ks=range(2, 9)):
    scores = {k: silhouette_score(X, kmeans(X, k, seed=0)[0]) for k in ks}
    return max(scores, key=scores.get)


def sensitivity_grid(X, y):
    n, d = X.shape
    min_pts_grid = sorted({max(d + 1, 4), 2 * d, 2 * d + 4})
    kd = k_distances(X, 2 * d)
    # geometric grid from well below the typical k-NN distance to beyond the
    # elbow of the k-distance curve (the 95th percentile of kd)
    eps_grid = np.round(np.geomspace(0.5 * np.median(kd), 1.5 * np.quantile(kd, 0.95), 15), 3)
    rows = []
    for m in min_pts_grid:
        for eps in eps_grid:
            labels, _ = dbscan(X, eps, m)
            rows.append({"eps": eps, "min_pts": m, **evaluate(X, labels, y)})
    return pd.DataFrame(rows), kd


def timed(f, *args, **kw):
    t = time.perf_counter()
    out = f(*args, **kw)
    return out, time.perf_counter() - t


def main(name):
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 160)
    X, y, k, select_by_labels = load(name)
    n, d = X.shape
    print(f"{name}: n = {n}, d = {d}")
    if name == "seeds":
        print("PILOT: the variety labels are NOT used to choose eps, MinPts or k; "
              "they are used only to compute ARI, NMI and the cross-tabulation.")
    if name == "moons":
        print("SANITY CHECK: DBSCAN setting chosen by ARI against the true moons, k = 2.")

    # 1-2. k-distance curve and eps x MinPts sensitivity grid
    grid, kd = sensitivity_grid(X, y)
    grid.to_csv(RESULTS / f"{name}_dbscan_grid.csv", index=False)

    # choose the DBSCAN setting
    if select_by_labels:
        best, rule = grid.sort_values("ARI", ascending=False).iloc[0], "labels"
    else:
        best, rule = select_setting_unsupervised(grid, d)
        if rule == "outliers":
            print(f"\nNo setting gives >= 2 clusters with <= 20% noise: DBSCAN finds one dense "
                  f"group plus outliers. Using MinPts={2 * d} and the smallest eps that flags "
                  f"<= {OUTLIER_CAP:.0%} of points: eps={best.eps} "
                  f"({best.noise_frac:.1%} flagged).")
    eps, m = float(best.eps), int(best.min_pts)

    # 3. DBSCAN vs baselines: same preprocessed X, same points, same metrics
    (db_labels, _), t_db = timed(dbscan, X, eps, m)
    k = k or choose_k_by_silhouette(X)
    (km_labels, _, _), t_km = timed(kmeans, X, k, seed=0)
    ward_labels, t_w = timed(agglomerative_ward, X, k)
    labels_by_method = {
        f"DBSCAN (eps={eps}, min_pts={m})": (db_labels, t_db),
        f"k-means (k={k})": (km_labels, t_km),
        f"Ward (k={k})": (ward_labels, t_w),
    }
    # silhouette on the points DBSCAN assigned to clusters, for every method
    common, n_common = common_silhouette(
        X, {meth: lab for meth, (lab, _) in labels_by_method.items()}, db_labels != -1)
    comp = pd.DataFrame([
        {"method": meth, "n_points": n, **evaluate(X, lab, y),
         "silhouette_on_dbscan_clustered": common[meth], "n_dbscan_clustered": n_common,
         "seconds": sec}
        for meth, (lab, sec) in labels_by_method.items()])
    comp.to_csv(RESULTS / f"{name}_comparison.csv", index=False)
    print(f"\nDBSCAN setting rule: {rule}")
    print("\nTop DBSCAN settings:\n", grid.sort_values(
        "ARI" if y is not None else "silhouette", ascending=False).head(8).to_string(index=False))
    print("\nComparison (all methods on the same", n, "points):\n",
          comp.round(3).to_string(index=False))
    if np.isnan(list(common.values())).all():
        print(f"Silhouette on the {n_common} DBSCAN-clustered points: n/a "
              "(a method has fewer than 2 clusters on those points).")

    # 4. dataset-specific extras
    extras = {}
    if name == "seeds":
        extras = seeds_extras(y, labels_by_method)
    if name == "wholesale":
        extras = wholesale_extras(X, grid, d, eps, m)
    if name == "taxi":
        taxi_extras(eps, m, k)

    make_figures(name, X, y, kd, d, grid, db_labels, km_labels, ward_labels, extras)


# ---------------------------------------------------------------- extras
def seeds_extras(y, labels_by_method):
    """Variety x cluster tables, with a noise column, for every method."""
    tabs = []
    for meth, (lab, _) in labels_by_method.items():
        tab = crosstab_with_noise(y, lab, SEEDS_VARIETIES)
        print(f"\n{meth}: variety x cluster\n{tab.to_string()}")
        tabs.append(tab.reset_index().assign(method=meth))
    out = pd.concat(tabs, ignore_index=True)
    cols = ["method", "class"] + [c for c in out.columns if c not in ("method", "class")]
    out[cols].fillna(0).to_csv(RESULTS / "seeds_crosstab.csv", index=False)
    return {}


def wholesale_extras(X, grid, d, eps, m):
    """How much the noise cap decides the count, and flag stability."""
    caps = noise_cap_sensitivity(grid, d)
    caps.to_csv(RESULTS / "wholesale_noise_cap.csv", index=False)
    print("\nOutlier fallback under different noise caps:\n", caps.round(3).to_string(index=False))

    full_flags = dbscan(X, eps, m)[0] == -1
    pairs, rates = subsample_stability(X, eps, m, n_pairs=50, frac=0.8, seed=0)
    rates["flagged_full_data"] = full_flags
    pairs.to_csv(RESULTS / "wholesale_stability_pairs.csv", index=False)
    rates.to_csv(RESULTS / "wholesale_flag_rates.csv", index_label="customer")
    s = pairs.mean(numeric_only=True)
    print(f"\nSubsample stability (50 pairs of 80% subsamples without replacement, "
          f"eps={eps}, MinPts={m} fixed):")
    print(f"  mean overlap {s.overlap:.0f} customers; mean noise fraction per run "
          f"{(s.noise_frac_a + s.noise_frac_b) / 2:.1%} (full data {full_flags.mean():.1%})")
    print(f"  flag agreement on the overlap {s.agreement:.3f}; "
          f"Jaccard of the two flagged sets {s.jaccard:.3f}")
    stable = rates.flag_rate >= 0.9
    print(f"  customers flagged in >= 90% of their runs: {stable.sum()}; "
          f"of the {full_flags.sum()} flagged on the full data, "
          f"{(stable & full_flags).sum()} are among them")
    return {"rates": rates}


def taxi_extras(eps, m, k):
    """Eligibility filters, and the 5,000-trip run for scale only."""
    raw = read_taxi()
    rep = taxi_filter_report(raw)
    rep.to_csv(RESULTS / "taxi_filters.csv", index=False)
    print(f"\nTaxi eligibility filters ({rep.attrs['n_raw']:,} raw trips, "
          f"{rep.attrs['n_eligible']:,} eligible). A trip is kept only if "
          + ", ".join(f"{lo:g} < {col} < {hi:g} {unit}" for col, lo, hi, unit in TAXI_FILTERS)
          + ". Trips at or above an upper limit could not be detected as unusual.")
    print(rep.to_string(index=False))

    rows = []
    for n_s in (TAXI_N_COMPARE, TAXI_N_SCALE):
        Xs, sample = load_taxi(n_sample=n_s, raw=raw)
        (lab, _), t_db = timed(dbscan, Xs, eps, m)
        (km, _, _), t_km = timed(kmeans, Xs, k, seed=0)
        rows.append({"n_trips": n_s, "dbscan_seconds": t_db, "kmeans_seconds": t_km,
                     **{f"dbscan_{key}": v for key, v in evaluate(Xs, lab, None).items()},
                     "kmeans_silhouette": silhouette_score(Xs, km),
                     **{f"max_{c}": sample[c].max() for c, *_ in TAXI_FILTERS}})
        if n_s == TAXI_N_COMPARE:
            _, t_w = timed(agglomerative_ward, Xs, k)
            rows[-1]["ward_seconds"] = t_w
    scale = pd.DataFrame(rows)
    scale.to_csv(RESULTS / "taxi_scale.csv", index=False)
    print(f"\nScale (eps={eps}, MinPts={m}, k={k} fixed; Ward is O(n^3) and only run "
          f"on {TAXI_N_COMPARE}):\n", scale.round(3).to_string(index=False))


# ---------------------------------------------------------------- figures
def make_figures(name, X, y, kd, d, grid, db_labels, km_labels, ward_labels, extras):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    n = len(X)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(kd)
    ax.set(xlabel="points sorted by distance", ylabel=f"{2 * d}-NN distance",
           title=f"{name}: k-distance plot")
    fig.tight_layout(); fig.savefig(RESULTS / f"{name}_kdistance.png", dpi=150); plt.close(fig)

    # cluster count and noise fraction against eps, one line per MinPts
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for mp, g in grid.groupby("min_pts"):
        g = g.sort_values("eps")
        axes[0].plot(g.eps, g.n_clusters, marker="o", ms=3, label=f"MinPts = {mp}")
        axes[1].plot(g.eps, g.noise_frac, marker="o", ms=3, label=f"MinPts = {mp}")
    axes[0].set(xlabel="eps", ylabel="number of clusters", title="clusters vs eps")
    axes[1].set(xlabel="eps", ylabel="noise fraction", title="noise vs eps")
    if name == "wholesale":
        axes[1].axhline(OUTLIER_CAP, color="grey", ls="--", lw=1)
        axes[1].text(axes[1].get_xlim()[1], OUTLIER_CAP, f"{OUTLIER_CAP:.0%} noise cap ",
                     ha="right", va="bottom", fontsize=8, color="grey")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{name}: DBSCAN sensitivity")
    fig.tight_layout(); fig.savefig(RESULTS / f"{name}_eps_curves.png", dpi=150); plt.close(fig)

    def scatter(ax, Z, lab, title):
        noise = lab == -1
        ax.scatter(Z[noise, 0], Z[noise, 1], s=8, c="lightgrey")
        ax.scatter(Z[~noise, 0], Z[~noise, 1], s=8, c=lab[~noise], cmap="tab10")
        ax.set_title(title)

    Z = pca_2d(X)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    for ax, lab, title in zip(axes, [db_labels, km_labels, ward_labels],
                              ["DBSCAN (grey = noise)", "k-means", "Ward"]):
        scatter(ax, Z, lab, title)
    fig.suptitle(f"{name}: first two principal components (n = {n})")
    fig.tight_layout(); fig.savefig(RESULTS / f"{name}_clusters.png", dpi=150); plt.close(fig)

    if name == "moons":
        # opening figure: DBSCAN recovers both moons, yet silhouette favors k-means
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
        for ax, lab, meth in zip(axes, [db_labels, km_labels], ["DBSCAN", "k-means"]):
            scatter(ax, X, lab, f"{meth}\nARI = {adjusted_rand_index(y, lab):.2f}   "
                                f"silhouette = {silhouette_score(X, lab):.2f}")
            ax.set_aspect("equal")
        fig.suptitle("Two moons: DBSCAN recovers both moons, yet silhouette favors k-means")
        fig.tight_layout(); fig.savefig(RESULTS / "moons_side_by_side.png", dpi=200); plt.close(fig)

    if name == "wholesale" and "rates" in extras:
        r = extras["rates"]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.hist(r.flag_rate[r.flag_rate > 0], bins=20, color="tab:blue")
        ax.set(xlabel="share of a customer's runs in which it is flagged",
               ylabel="customers (flagged at least once)",
               title="wholesale: outlier-flag stability")
        fig.tight_layout(); fig.savefig(RESULTS / "wholesale_flag_stability.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "moons")
