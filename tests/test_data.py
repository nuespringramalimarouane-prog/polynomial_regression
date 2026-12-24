import numpy as np
import pytest

from polynomial_regression.utils import (
    generate_polynomial_features,
    load_data,
    load_house_dataset,
    normalize_features,
    train_test_split,
)


def test_load_data_returns_finite_column_arrays():
    x, y = load_data()
    assert x.shape == y.shape
    assert x.ndim == 2 and x.shape[1] == 1
    assert y.ndim == 2 and y.shape[1] == 1
    assert x.shape[0] > 20_000
    assert np.isfinite(x).all() and np.isfinite(y).all()


def test_house_dataset_has_numeric_and_categorical_features():
    numeric, zipcode, target, numeric_names, zip_names = load_house_dataset()
    assert numeric.shape[0] == zipcode.shape[0] == target.size == 21_613
    assert numeric.shape[1] == len(numeric_names) == 17
    assert zipcode.shape[1] == len(zip_names) > 50
    assert np.isfinite(numeric).all()
    assert np.isfinite(zipcode).all()
    assert np.isfinite(target).all()


def test_split_is_reproducible_and_preserves_alignment():
    x = np.arange(200).reshape(100, 2)
    y = np.arange(100)
    first = train_test_split(x, y)
    second = train_test_split(x, y)
    for left, right in zip(first, second, strict=True):
        assert np.array_equal(left, right)
    x_train, x_test, y_train, y_test = first
    assert len(x_train) == 80 and len(x_test) == 20
    assert np.array_equal(x_train[:, 0] // 2, y_train)
    assert np.array_equal(x_test[:, 0] // 2, y_test)


def test_split_rejects_invalid_fraction():
    with pytest.raises(ValueError):
        train_test_split(np.arange(5), np.arange(5), test_percentage=1)


def test_normalization_uses_train_statistics_and_handles_constants():
    train = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    test = np.array([[4.0, 5.0]])
    scaled, scaled_test, mean, std = normalize_features(train, test)
    assert np.allclose(scaled.mean(axis=0), 0)
    assert np.allclose(scaled_test, [[2.449489742783178, 0.0]])
    assert std[1] == 1.0
    assert np.array_equal(mean, [2.0, 5.0])


def test_polynomial_features_include_powers_and_interactions():
    from sklearn.preprocessing import PolynomialFeatures

    result = PolynomialFeatures(2, include_bias=False).fit_transform(
        np.array([[2.0, 3.0]])
    )
    assert np.array_equal(result, [[2.0, 3.0, 4.0, 6.0, 9.0]])


def test_single_feature_polynomial_mapping():
    result = generate_polynomial_features(np.array([2.0, 3.0]), degree=2)
    assert np.array_equal(result, [[1.0, 2.0, 4.0], [1.0, 3.0, 9.0]])
