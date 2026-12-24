from polynomial_regression.utils import load_data
import numpy as np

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
