# A Mathematical and Empirical Study of DBSCAN

MTH 4330 final project: Ei Kay Khaing Myo, Simon Zheng, Moksha Mahey.

We implement DBSCAN (Ester et al., 1996) **from scratch in Python using only
NumPy and pandas**, compare it with k-means and Ward agglomerative clustering
(also written from scratch), and evaluate all methods on three datasets: Seeds,
Wholesale Customers, and a subsample of NYC Yellow Taxi trips.
scikit-learn is used **only inside the test suite**, as a trusted reference to
check correctness. Matplotlib is used only for figures.

## Repository layout

| File | Contents |
|---|---|
| `dbscan.py` | DBSCAN: chunked distance computation, ε-neighborhoods, core points, BFS cluster expansion, k-distance curve |
| `baselines.py` | k-means (k-means++ init, restarts) and Ward agglomerative clustering (Lance–Williams update) |
| `metrics.py` | silhouette score (noise excluded), Adjusted Rand Index, NMI, cluster summary |
| `preprocess.py` | z-scores, dataset loaders (log transform for Wholesale; cleaning and 5,000-trip subsample for Taxi), PCA for 2-D plots |
| `synthetic.py` | two moons, Gaussian blobs, and a 10-point example worked out by hand |
| `experiments/run_experiment.py` | k-distance plot, ε × MinPts sensitivity grid, DBSCAN vs. baselines |
| `tests/` | unit tests (`python -m pytest -q`) |
| `data/raw/` | raw data files, not committed (download links in `data/README.md`) |
| `results/` | CSV tables and figures written by the experiments |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                              # run all tests
python experiments/run_experiment.py moons       # synthetic sanity check
python experiments/run_experiment.py seeds       # needs data/raw/seeds_dataset.txt
python experiments/run_experiment.py wholesale
python experiments/run_experiment.py taxi
```

## How we check correctness

1. **Hand-worked example** (`synthetic.HAND_X`): core, border and noise labels
   computed on paper must match the code exactly.
2. **Invariants** checked on every test run: core points within ε share a
   cluster; every border point is within ε of a core point of its own
   cluster; no noise point is within ε of a core point.
3. **Edge cases**: tiny ε → all noise; huge ε → one cluster; MinPts = 1 → all core.
4. **Synthetic data**: DBSCAN recovers two moons (ARI = 1) while k-means fails.
5. **Order invariance**: shuffling the rows leaves core and noise points unchanged.
6. **Trusted reference (tests only)**: core points, noise points and partitions
   match `sklearn.cluster.DBSCAN`; Ward, ARI, NMI and silhouette match scikit-learn.

## Conventions

* N_ε(p) = {q : ‖p − q‖ ≤ ε} includes p itself; p is core iff |N_ε(p)| ≥ MinPts.
* Label −1 = noise. Silhouette is computed on non-noise points only.
* All methods receive the same preprocessed matrix and are scored with the
  same metrics. Clustering is unsupervised, so there is no train/test split;
  Seeds' variety labels are used only for evaluation (ARI, NMI).
