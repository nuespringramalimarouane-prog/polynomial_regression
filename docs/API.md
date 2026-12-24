# API reference

## Data utilities

- load_data(path=DATA_PATH): returns one-feature living-area and price arrays, both shaped (samples, 1).
- load_house_dataset(path=DATA_PATH): returns numeric features, ZIP-code indicator matrix, target, and feature-name tuples.
- train_test_split(X, y, test_percentage=0.2, seed=42): reproducible aligned split.
- normalize_features(X_train, X_test): column scaling using training statistics only.
- generate_polynomial_features(X, degree=2): powers for the original single-variable exercise.

## Models

- mini_batch_gradient_descent(X, y, ...): mini-batch educational optimizer.
- fit_polynomial_regression(X, y, degree=3, ...): fit the original one-variable polynomial model.
- predict(X, model): predict with the original model.
- batch_gradient_descent(X, y, ...): full-batch optimizer with a spectral step-size bound.
- fit_house_price_regression(X_train, zip_train, y_train, degree=2, ...): fit polynomial numeric features and categorical ZIP indicators.
- predict_house_price(X, zip_codes, model): predict with the multivariate model.

## CLI

Run python -m polynomial_regression --help for available options.
