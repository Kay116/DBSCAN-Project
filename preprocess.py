"""Data loading and preprocessing (NumPy + pandas only).

Every clustering method (DBSCAN and the baselines) receives the SAME
preprocessed matrix for a given dataset.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"


def zscore(X):
    """Standardize each column: z_ij = (x_ij - mean_j) / s_j (sample sd, ddof=1).
    Constant columns are left at 0 instead of dividing by zero."""
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    return (X - mean) / sd


# ---------------------------------------------------------------- Seeds
SEEDS_COLUMNS = ["area", "perimeter", "compactness", "kernel_length",
                 "kernel_width", "asymmetry", "groove_length", "variety"]


def load_seeds(path=DATA_DIR / "seeds_dataset.txt"):
    """UCI Seeds: 210 kernels, 7 geometric features, 3 varieties (1, 2, 3).

    Returns (X, y, df): standardized features, true labels (0, 1, 2) used only
    for evaluation, and the raw DataFrame.
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, names=SEEDS_COLUMNS)
    X = zscore(df[SEEDS_COLUMNS[:-1]].to_numpy())
    y = df["variety"].to_numpy().astype(int) - 1
    return X, y, df


# ---------------------------------------------------------------- Wholesale
WHOLESALE_SPENDING = ["Fresh", "Milk", "Grocery", "Frozen",
                      "Detergents_Paper", "Delicassen"]


def load_wholesale(path=DATA_DIR / "Wholesale customers data.csv"):
    """UCI Wholesale Customers: 440 customers, 6 annual spending columns plus
    Channel and Region (categorical, kept only for interpretation).

    Spending is strongly right-skewed, so we apply log(1 + x) and then z-score.
    Returns (X, df).
    """
    df = pd.read_csv(path)
    X = zscore(np.log1p(df[WHOLESALE_SPENDING].to_numpy(dtype=float)))
    return X, df


# ---------------------------------------------------------------- NYC Taxi
TAXI_FEATURES = ["trip_distance", "duration_min", "fare_amount"]

# Eligibility filters. A trip must satisfy ALL of them to enter the sample,
# so a trip at or beyond an upper limit can never be flagged as unusual.
# (column, lower bound (exclusive), upper bound (exclusive), unit)
TAXI_FILTERS = [
    ("trip_distance", 0.0, 100.0, "miles"),
    ("duration_min", 0.0, 300.0, "minutes"),
    ("fare_amount", 0.0, 500.0, "USD"),
]


def _add_duration(df):
    df = df.copy()
    pickup = pd.to_datetime(df["tpep_pickup_datetime"])
    dropoff = pd.to_datetime(df["tpep_dropoff_datetime"])
    df["duration_min"] = (dropoff - pickup).dt.total_seconds() / 60.0
    return df


def clean_taxi(df):
    """Build features and drop impossible trips from a raw TLC Yellow Taxi table."""
    df = _add_duration(df)
    keep = np.ones(len(df), dtype=bool)
    for col, lo, hi, _ in TAXI_FILTERS:
        keep &= (df[col] > lo).to_numpy() & (df[col] < hi).to_numpy()
    return df.loc[keep].dropna(subset=TAXI_FEATURES)


def taxi_filter_report(df):
    """Table of the eligibility filters: thresholds and how many raw trips
    fall below / above each one (a trip can fail several filters)."""
    df = _add_duration(df)
    rows = []
    for col, lo, hi, unit in TAXI_FILTERS:
        v = df[col]
        rows.append({"feature": col, "unit": unit, "keep_if_above": lo, "keep_if_below": hi,
                     "n_at_or_below_lower": int((v <= lo).sum()),
                     "n_at_or_above_upper": int((v >= hi).sum()),
                     "n_missing": int(v.isna().sum())})
    rep = pd.DataFrame(rows)
    rep.attrs["n_raw"] = len(df)
    rep.attrs["n_eligible"] = len(clean_taxi(df))
    return rep


def read_taxi(path=DATA_DIR / "yellow_tripdata_2026-06.parquet"):
    path = Path(path)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_taxi(path=DATA_DIR / "yellow_tripdata_2026-06.parquet",
              n_sample=5000, seed=4330, raw=None):
    """One month of NYC Yellow Taxi trips -> cleaned random subsample.

    The eligible trips are shuffled once with `seed` and the first `n_sample`
    are kept, so the 2,000-trip sample is contained in the 5,000-trip sample.
    Reading .parquet needs `pyarrow` (a file-format library, not ML); a .csv
    export works too. Features: trip distance, duration (minutes), fare,
    z-scored within the sample. Returns (X, df_sample).
    """
    df = clean_taxi(read_taxi(path) if raw is None else raw)
    order = np.random.default_rng(seed).permutation(len(df))
    sample = df.iloc[order[:min(n_sample, len(df))]]
    X = zscore(sample[TAXI_FEATURES].to_numpy(dtype=float))
    return X, sample.reset_index(drop=True)


# ---------------------------------------------------------------- 2-D view
def pca_2d(X):
    """Project onto the first two principal components (via SVD) for plotting."""
    Xc = np.asarray(X, dtype=float) - np.mean(X, axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T
