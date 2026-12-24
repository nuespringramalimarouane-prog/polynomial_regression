# Usage

## Run the default experiment

    uv run polynomial-regression

The CLI trains the multivariate degree-2 model and prints a single-feature polynomial baseline, train/test R², test RMSE, and final training cost. It then displays the convergence and prediction-diagnostic figures.

## Options

    uv run polynomial-regression --degree 2 --epochs 6000
    uv run polynomial-regression --learning-rate 0.05 --l2 0.0000001
    uv run polynomial-regression --no-plots
    uv run polynomial-regression --data path/to/kc_house_data.csv

Degree 1, 2, and 3 are supported. Degree 2 is the recommended default; degree 3 expands the feature space substantially and may require stronger regularization.

## Original one-variable API

    import numpy as np
    from polynomial_regression import fit_polynomial_regression, predict

    x = np.array([[900.0], [1200.0], [1600.0], [2100.0]])
    y = np.array([[180000.0], [230000.0], [310000.0], [420000.0]])
    model, history, x_test, y_test = fit_polynomial_regression(
        x, y, degree=2
    )
    predictions = predict(x_test, model)
