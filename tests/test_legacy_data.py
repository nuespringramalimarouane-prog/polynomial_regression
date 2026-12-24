import numpy as np

from polynomial_regression.utils import load_data, train_test_split


def test_load_data():
    X, y = load_data()

    # 1. Row count matches and dataset isn't empty
    assert X.shape[0] == len(y)
    assert X.shape[0] > 0

    # 2. Expected 2D shape: (n_samples, 1 feature)
    assert X.ndim == 2 and X.shape[1] == 1
    assert y.ndim == 2 and y.shape[1] == 1

    # 3. Ensure no missing values (NaNs)
    assert not np.isnan(X).any()
    assert not np.isnan(y).any()


def test_split_data():
    X = np.arange(100).reshape(100, 1)
    y = np.arange(100).reshape(100, 1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_percentage=0.2)

    # Check total rows are preserved
    assert len(X_train) + len(X_test) == len(X)
    assert len(y_train) + len(y_test) == len(y)

    # Check exact 80/20 split sizes
    assert len(X_test) == 20
    assert len(X_train) == 80
