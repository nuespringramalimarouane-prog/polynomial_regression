"""Polynomial regression models and deterministic gradient-descent optimizers."""

import numpy as np
from sklearn.preprocessing import PolynomialFeatures

from .utils import generate_polynomial_features, normalize_features, train_test_split


def mini_batch_gradient_descent(X, y, alpha=0.01, epochs=100, batch_size=32, seed=42):
    """Mini-batch optimizer retained for the original educational exercise."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.size or y.size == 0:
        raise ValueError("X must be a 2D matrix aligned with a non-empty target.")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Training data must contain only finite values.")
    if alpha <= 0 or epochs <= 0 or batch_size <= 0:
        raise ValueError("alpha, epochs, and batch_size must be positive.")
    n, features = X.shape
    theta = np.zeros(features, dtype=float)
    cost_history = []
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        indices = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = indices[start : start + batch_size]
            errors = X[batch] @ theta - y[batch]
            theta -= alpha * (X[batch].T @ errors) / len(batch)
        errors = X @ theta - y
        cost_history.append(float(np.mean(errors**2) / 2))
    return theta, cost_history


def fit_polynomial_regression(X, y, degree=3, alpha=0.01, epochs=100, batch_size=32):
    """Fit the original one-feature polynomial model using mini-batch GD."""
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    X_train_poly = generate_polynomial_features(X_train, degree)
    X_test_poly = generate_polynomial_features(X_test, degree)
    X_train_norm, X_test_norm, X_mean, X_std = normalize_features(
        X_train_poly, X_test_poly
    )
    y_train = np.asarray(y_train, dtype=float).reshape(-1)
    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    if y_std <= 0:
        raise ValueError("Target has zero variance.")
    theta, history = mini_batch_gradient_descent(
        X_train_norm,
        (y_train - y_mean) / y_std,
        alpha=alpha,
        epochs=epochs,
        batch_size=batch_size,
    )
    model = {
        "theta": theta,
        "degree": degree,
        "X_mean": X_mean,
        "X_std": X_std,
        "y_mean": y_mean,
        "y_std": y_std,
    }
    return model, history, X_test, y_test


def predict(X, model):
    """Predict with a fitted single-variable polynomial model."""
    features = generate_polynomial_features(X, model["degree"])
    normalized = (features - model["X_mean"]) / model["X_std"]
    predictions = normalized @ model["theta"]
    return (predictions * model["y_std"] + model["y_mean"]).reshape(-1, 1)


def batch_gradient_descent(X, y, alpha=0.05, epochs=5000, l2=1e-7):
    """Full-batch GD using precomputed normal-equation products."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.size or y.size == 0:
        raise ValueError("X must be a 2D matrix aligned with a non-empty target.")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Training data must contain only finite values.")
    if alpha <= 0 or epochs <= 0 or l2 < 0:
        raise ValueError("alpha and epochs must be positive; l2 cannot be negative.")

    design = np.column_stack((np.ones(X.shape[0]), X))
    gram = (design.T @ design) / y.size
    cross = (design.T @ y) / y.size
    lipschitz = float(np.linalg.eigvalsh(gram)[-1])
    if not np.isfinite(lipschitz) or lipschitz <= 0:
        raise ValueError("The training design matrix is degenerate.")
    learning_rate = min(alpha, 1.0 / lipschitz)
    theta = np.zeros(design.shape[1], dtype=float)
    target_square_mean = float(np.mean(y**2))
    history = []

    for _ in range(epochs):
        gradient = gram @ theta - cross
        gradient[1:] += l2 * theta[1:]
        theta -= learning_rate * gradient
        cost = 0.5 * (
            theta @ gram @ theta - 2 * theta @ cross + target_square_mean
        ) + 0.5 * l2 * np.sum(theta[1:] ** 2)
        history.append(float(max(cost, 0.0)))

    return theta[1:], float(theta[0]), history


def fit_house_price_regression(
    X_train, zip_train, y_train, degree=2, alpha=0.05, epochs=6000, l2=1e-7
):
    """Fit polynomial numeric features plus categorical ZIP-code indicators."""
    X_train = np.asarray(X_train, dtype=float)
    zip_train = np.asarray(zip_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).reshape(-1)
    if X_train.ndim != 2 or zip_train.ndim != 2:
        raise ValueError("Numeric and categorical features must be 2D matrices.")
    if X_train.shape[0] != y_train.size or zip_train.shape[0] != y_train.size:
        raise ValueError("Feature matrices and target must have matching rows.")
    transformer = PolynomialFeatures(degree=degree, include_bias=False)
    polynomial = transformer.fit_transform(X_train)
    combined = np.column_stack((polynomial, zip_train))
    normalized, _, feature_mean, feature_std = normalize_features(
        combined, combined[:1]
    )
    target_mean, target_std = float(y_train.mean()), float(y_train.std())
    if target_std <= 0:
        raise ValueError("Target has zero variance.")
    weights, bias, history = batch_gradient_descent(
        normalized,
        (y_train - target_mean) / target_std,
        alpha=alpha,
        epochs=epochs,
        l2=l2,
    )
    model = {
        "transformer": transformer,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "weights": weights,
        "bias": bias,
        "target_mean": target_mean,
        "target_std": target_std,
        "degree": degree,
    }
    return model, history


def predict_house_price(X, zip_codes, model):
    """Predict house prices using a fitted multivariate polynomial model."""
    polynomial = model["transformer"].transform(np.asarray(X, dtype=float))
    combined = np.column_stack((polynomial, np.asarray(zip_codes, dtype=float)))
    normalized = (combined - model["feature_mean"]) / model["feature_std"]
    prediction = normalized @ model["weights"] + model["bias"]
    return prediction * model["target_std"] + model["target_mean"]
