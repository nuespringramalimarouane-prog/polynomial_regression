# Polynomial Regression Lab

A reproducible educational polynomial-regression project. It preserves the original one-variable exercise and extends it to a multivariate housing-price model using polynomial feature expansion, ZIP-code indicators, and NumPy full-batch gradient descent.

## Highlights

- One-variable polynomial regression for learning polynomial features.
- Degree-2 expansion of 17 numeric housing attributes, including interaction terms.
- ZIP code treated as a categorical variable using one-hot encoding.
- Training-only feature and target scaling to prevent data leakage.
- Stable full-batch gradient descent with a spectral learning-rate bound.
- Smooth cost convergence plot and held-out prediction diagnostics.
- Reproducible 80/20 split, baseline comparison, RMSE, and R-squared reporting.

## Quick start

Python 3.10 or newer:

    uv sync --extra dev
    uv run polynomial-regression

Or with pip:

    python -m venv .venv
    .venv/Scripts/Activate.ps1
    python -m pip install -e ".[dev]"
    python -m polynomial_regression

Headless run and custom training:

    uv run polynomial-regression --no-plots
    uv run polynomial-regression --degree 2 --epochs 6000
    uv run polynomial-regression --learning-rate 0.05 --l2 0.0000001

## Evaluation

The default model uses 17 numeric attributes, their degree-2 polynomial expansion, and one-hot ZIP-code indicators. The fixed seed-42 split reserves 20% of observations for testing. Feature scaling is fitted on training rows only.

The CLI prints a single-feature polynomial baseline and the multivariate model's train/test R-squared and test RMSE. The baseline is intentionally limited to living area; the enhanced model incorporates house quality, condition, location, size, and other attributes.

On the fixed seed-42 split, the degree-2 model reaches approximately **0.8519 test R-squared**, compared with **0.5091** for the one-feature polynomial baseline. This result is specific to this historical dataset and split; it is not a guarantee of current or future house prices.

## Project structure

    polynomial_regression/
    |-- .github/workflows/ci.yml
    |-- data/kc_house_data.csv
    |-- docs/
    |-- src/polynomial_regression/
    |-- tests/
    |-- pyproject.toml
    |-- README.md
    +-- uv.lock

The dataset is also included in built distributions so the installed command-line application can locate it.

## Dataset

The bundled King County dataset contains 21,613 sales records from 2014-2015 and 21 columns covering sale price, living area, property characteristics, and location. The dataset is commonly distributed as the King County House Sales dataset on Kaggle: https://www.kaggle.com/datasets/harlfoxem/housesalesprediction. Retain source attribution and verify source terms before redistribution.

## Documentation

- Architecture: docs/ARCHITECTURE.md
- Mathematics: docs/MATHEMATICS.md
- Usage: docs/USAGE.md
- API: docs/API.md
