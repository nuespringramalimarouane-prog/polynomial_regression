"""Dataset access, deterministic splitting, scaling, and polynomial features."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "kc_house_data.csv"
if not DATA_PATH.exists():
    DATA_PATH = Path(__file__).resolve().parent / "data" / "kc_house_data.csv"

HOUSE_NUMERIC_FEATURES = (
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
)


def load_data(path=DATA_PATH):
    """Load the original single-feature exercise as (samples, 1) arrays."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    missing = {"sqft_living", "price"}.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}")
    x = frame[["sqft_living"]].to_numpy(dtype=float)
    y = frame[["price"]].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Dataset contains non-finite values.")
    return x, y


def load_house_dataset(path=DATA_PATH):
    """Load numeric house features and ZIP-code indicators separately."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    required = set(HOUSE_NUMERIC_FEATURES + ("zipcode", "price"))
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}")
    numeric = frame.loc[:, HOUSE_NUMERIC_FEATURES].to_numpy(dtype=float)
    zip_codes = pd.get_dummies(
        frame["zipcode"].astype(str), prefix="zipcode", dtype=float
    )
    categorical = zip_codes.to_numpy(dtype=float)
    target = frame["price"].to_numpy(dtype=float)
    if not all(np.isfinite(values).all() for values in (numeric, categorical, target)):
        raise ValueError("Dataset contains non-finite values.")
    return (
        numeric,
        categorical,
        target,
        HOUSE_NUMERIC_FEATURES,
        tuple(zip_codes.columns),
    )


def train_test_split(X, y, test_percentage=0.2, seed=42):
    """Return a reproducible shuffled split while preserving input dimensions."""
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim not in (1, 2) or y.ndim not in (1, 2) or X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have matching first dimensions.")
    if not 0 < test_percentage < 1:
        raise ValueError("test_percentage must be between 0 and 1.")
    if X.shape[0] < 2:
        raise ValueError("At least two observations are required.")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(X.shape[0])
    test_size = max(1, int(X.shape[0] * test_percentage))
    if test_size >= X.shape[0]:
        raise ValueError("The test split leaves no training observations.")
    test_idx, train_idx = indices[:test_size], indices[test_size:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def normalize_features(X_train, X_test):
    """Scale each column using training-only statistics."""
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
    return (X_train - mean) / std, (X_test - mean) / std, mean, std


def generate_polynomial_features(X, degree=2):
    """Generate powers for the original one-variable polynomial exercise."""
    if not isinstance(degree, int) or degree < 0:
        raise ValueError("degree must be a non-negative integer.")
    values = np.asarray(X, dtype=float).reshape(-1, 1)
    if not np.isfinite(values).all():
        raise ValueError("X must contain only finite values.")
    return np.column_stack([values[:, 0] ** power for power in range(degree + 1)])
