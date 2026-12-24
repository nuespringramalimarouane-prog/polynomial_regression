"""Command-line polynomial regression experiment."""

import argparse

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

from .models import (
    batch_gradient_descent,
    fit_house_price_regression,
    predict_house_price,
)
from .utils import (
    DATA_PATH,
    generate_polynomial_features,
    load_data,
    load_house_dataset,
    normalize_features,
    train_test_split,
)
from .visualization import plot_prediction_diagnostics, plot_training_history


def run_experiment(data_path=None, degree=2, epochs=6000, alpha=0.05, l2=1e-7):
    """Train and evaluate baseline and multivariate polynomial models."""
    dataset_path = data_path if data_path is not None else DATA_PATH
    X, zip_codes, y, numeric_names, zip_names = load_house_dataset(dataset_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, seed=42)
    zip_train, zip_test, _, _ = train_test_split(zip_codes, y, seed=42)

    model, history = fit_house_price_regression(
        X_train,
        zip_train,
        y_train,
        degree=degree,
        alpha=alpha,
        epochs=epochs,
        l2=l2,
    )
    predictions = predict_house_price(X_test, zip_test, model)

    # Fair one-feature polynomial baseline: identical rows and target scaling.
    base_x, base_y = load_data(dataset_path)
    bx_train, bx_test, by_train, by_test = train_test_split(base_x, base_y, seed=42)
    base_train_poly = generate_polynomial_features(bx_train, degree=3)
    base_test_poly = generate_polynomial_features(bx_test, degree=3)
    base_train, base_test, _, _ = normalize_features(base_train_poly, base_test_poly)
    by_train = np.asarray(by_train).reshape(-1)
    by_mean, by_scale = float(by_train.mean()), float(by_train.std())
    base_weights, base_bias, _ = batch_gradient_descent(
        base_train,
        (by_train - by_mean) / by_scale,
        alpha=alpha,
        epochs=epochs,
        l2=l2,
    )
    baseline_predictions = (base_test @ base_weights + base_bias) * by_scale + by_mean
    baseline_r2 = r2_score(np.asarray(by_test).reshape(-1), baseline_predictions)

    return {
        "model": model,
        "history": history,
        "predictions": predictions,
        "y_test": y_test,
        "baseline_r2": baseline_r2,
        "train_r2": r2_score(y_train, predict_house_price(X_train, zip_train, model)),
        "test_r2": r2_score(y_test, predictions),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "feature_count": model["weights"].size,
        "numeric_feature_count": len(numeric_names),
        "zipcode_count": len(zip_names),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train polynomial regression on King County house sales."
    )
    parser.add_argument("--data", help="Path to the King County CSV.")
    parser.add_argument(
        "--degree",
        type=int,
        default=2,
        help="Polynomial degree for numerical house features.",
    )
    parser.add_argument("--epochs", type=int, default=6000)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-7)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.degree not in (1, 2, 3):
        parser.error("degree must be 1, 2, or 3.")
    if args.epochs <= 0 or args.learning_rate <= 0 or args.l2 < 0:
        parser.error(
            "epochs and learning-rate must be positive; l2 cannot be negative."
        )

    result = run_experiment(
        args.data, args.degree, args.epochs, args.learning_rate, args.l2
    )
    print("\nPolynomial regression — King County housing")
    print("--------------------------------------------")
    print("Split                  : reproducible 80% train / 20% test")
    print(f"Numeric input features : {result['numeric_feature_count']}")
    print(f"ZIP-code categories   : {result['zipcode_count']}")
    print(f"Polynomial degree     : {args.degree}")
    print(f"Expanded model inputs : {result['feature_count']}")
    print(f"Single-feature test R²: {result['baseline_r2']:.4f}")
    print(f"Model train R²        : {result['train_r2']:.4f}")
    print(f"Model test R²         : {result['test_r2']:.4f}")
    print(f"Test RMSE             : {result['rmse']:,.2f}")
    print(f"Final training cost   : {result['history'][-1]:.8f}")
    print("--------------------------------------------")

    if not args.no_plots:
        plot_training_history(result["history"])
        plot_prediction_diagnostics(result["y_test"], result["predictions"])


if __name__ == "__main__":
    main()
