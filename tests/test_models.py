import numpy as np
from sklearn.metrics import r2_score

from polynomial_regression.models import (
    batch_gradient_descent,
    fit_polynomial_regression,
    predict,
    predict_house_price,
)
from polynomial_regression.utils import (
    load_house_dataset,
    train_test_split,
)


def test_batch_gradient_descent_converges_monotonically():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 3))
    y = 2.0 + 3.0 * x[:, 0] - 1.5 * x[:, 1] + 0.7 * x[:, 2]
    weights, bias, history = batch_gradient_descent(x, y, epochs=500, l2=0)
    prediction = x @ weights + bias
    assert r2_score(y, prediction) > 0.999
    assert history[-1] < history[0]
    assert np.all(np.diff(history) <= 1e-10)


def test_original_polynomial_api_still_trains_and_predicts():
    x = np.arange(1.0, 31.0).reshape(-1, 1)
    y = 4.0 + 2.0 * x + 0.5 * x**2
    model, history, x_test, y_test = fit_polynomial_regression(
        x, y, degree=2, epochs=500, alpha=0.03
    )
    predictions = predict(x_test, model)
    assert predictions.shape == y_test.shape
    assert len(history) == 500
    assert r2_score(y_test.reshape(-1), predictions.reshape(-1)) > 0.98


def test_multivariate_polynomial_house_model_exceeds_baseline_target():
    numeric, zipcode, target, _, _ = load_house_dataset()
    x_train, x_test, y_train, y_test = train_test_split(numeric, target)
    z_train, z_test, _, _ = train_test_split(zipcode, target)
    from polynomial_regression.models import fit_house_price_regression

    model, history = fit_house_price_regression(
        x_train, z_train, y_train, degree=2, epochs=1800
    )
    predictions = predict_house_price(x_test, z_test, model)
    assert r2_score(y_test, predictions) > 0.65
    assert np.all(np.diff(history) <= 1e-10)
    assert history[-1] < history[0]
