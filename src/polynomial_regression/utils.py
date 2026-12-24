import pandas as pd 

from pathlib import Path
import numpy as np

dir = Path().absolute()

def load_data():

    data_path = dir / "src/data/kc_house_data.csv"

    if(not data_path.exists()):
        raise FileNotFoundError("this file is not found in : " , data_path)

    df :pd.DataFrame = pd.read_csv(data_path)

    
    X = df[["sqft_living"]].to_numpy(dtype=float)  # shape: (n, 1)
    y = df[["price"]].to_numpy(dtype=float)        # shape: (n, 1)

    return X, y



def train_test_split(X,y,test_percentage:float=0.2, seed: int = 42):

    rng = np.random.default_rng(seed)
    n_samples = len(X)
    indices = rng.permutation(n_samples)
    
    test_size = int(n_samples * test_percentage)
    test_idx, train_idx = indices[:test_size], indices[test_size:]
    
    # Works for NumPy arrays (use .iloc if X and y are DataFrames)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def normalize_features(X_train, X_test):

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    std[std == 0] = 1.0

    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std

    return X_train_norm, X_test_norm, mean, std


def generate_polynomial_features(X, degree=2):
    X_poly = np.column_stack([
        X ** power
        for power in range(0, degree + 1)
    ])

    return X_poly



def predict(X,theta):
    return X @ theta


def compute_cost(X, y,theta):
    errors = predict(X, theta) - np.asarray(y, dtype=float)
    if errors.size == 0:
        raise ValueError("Cannot compute cost for an empty dataset.")
    return float(np.mean(errors**2) / 2)





if __name__ == "__main__":
    print(load_data())