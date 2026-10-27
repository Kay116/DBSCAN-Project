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


def clean_taxi(df):
    """Build features and drop impossible trips from a raw TLC Yellow Taxi table."""
    df = df.copy()
    pickup = pd.to_datetime(df["tpep_pickup_datetime"])
    dropoff = pd.to_datetime(df["tpep_dropoff_datetime"])
    df["duration_min"] = (dropoff - pickup).dt.total_seconds() / 60.0
    keep = (
        (df["trip_distance"] > 0) & (df["trip_distance"] < 100)
        & (df["duration_min"] > 0) & (df["duration_min"] < 300)
        & (df["fare_amount"] > 0) & (df["fare_amount"] < 500)
    )
    return df.loc[keep].dropna(subset=TAXI_FEATURES)


def load_taxi(path=DATA_DIR / "yellow_tripdata_2026-06.parquet",
              n_sample=5000, seed=4330):
    """One month of NYC Yellow Taxi trips -> cleaned random subsample.

    Reading .parquet needs `pyarrow` (a file-format library, not ML); a .csv
    export works too. Features: trip distance, duration (minutes), fare.
    Returns (X, df_sample).
    """
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    df = clean_taxi(df)
    sample = df.sample(n=min(n_sample, len(df)), random_state=seed)
    X = zscore(sample[TAXI_FEATURES].to_numpy(dtype=float))
    return X, sample.reset_index(drop=True)


# ---------------------------------------------------------------- 2-D view
def pca_2d(X):
    """Project onto the first two principal components (via SVD) for plotting."""
    Xc = np.asarray(X, dtype=float) - np.mean(X, axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T
