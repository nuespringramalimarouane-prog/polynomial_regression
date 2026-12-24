"""Publication-quality training and held-out prediction diagnostics."""

import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(history):
    """Plot the full-batch objective on a logarithmic scale."""
    values = np.asarray(history, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("history must be a non-empty finite sequence.")
    epochs = np.arange(1, values.size + 1)
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=130)
    ax.plot(
        epochs,
        np.maximum(values, np.finfo(float).tiny),
        color="#6554C0",
        linewidth=2.2,
        label="Full-batch training cost",
    )
    ax.scatter(
        [1, len(values)],
        [values[0], values[-1]],
        color=["#D99B3D", "#2D8A69"],
        s=42,
        zorder=3,
    )
    ax.annotate(
        f"Start: {values[0]:.5f}",
        (1, values[0]),
        xytext=(9, 12),
        textcoords="offset points",
        fontsize=9,
    )
    ax.annotate(
        f"Final: {values[-1]:.5f}",
        (len(values), values[-1]),
        xytext=(-8, 12),
        textcoords="offset points",
        ha="right",
        fontsize=9,
    )
    ax.set_yscale("log")
    ax.set_title(
        "Polynomial regression — optimization convergence",
        fontsize=14,
        weight="bold",
        pad=14,
    )
    ax.set_xlabel("Full-batch gradient update")
    ax.set_ylabel("Regularized half mean-squared error (log scale)")
    ax.grid(True, which="both", linestyle="--", linewidth=0.65, alpha=0.25)
    ax.legend(frameon=False)
    ax.margins(x=0.02, y=0.16)
    fig.tight_layout()
    plt.show()


def plot_prediction_diagnostics(y_true, y_pred, seed=42):
    """Display held-out actual-vs-predicted fit and residual distribution."""
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError(
            "Actual and predicted values must be aligned non-empty vectors."
        )
    rng = np.random.default_rng(seed)
    sample = rng.choice(actual.size, min(actual.size, 3500), replace=False)
    low = min(float(actual.min()), float(predicted.min()))
    high = max(float(actual.max()), float(predicted.max()))
    residuals = actual - predicted

    fig, (fit_ax, residual_ax) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=120)
    fit_ax.scatter(
        actual[sample],
        predicted[sample],
        s=12,
        alpha=0.35,
        color="#6554C0",
        edgecolors="none",
    )
    fit_ax.plot(
        [low, high],
        [low, high],
        "--",
        color="#D97757",
        linewidth=2,
        label="Ideal prediction",
    )
    fit_ax.set(
        title="Predicted vs. actual (test set)",
        xlabel="Actual price",
        ylabel="Predicted price",
    )
    fit_ax.legend(frameon=False)
    fit_ax.grid(alpha=0.24, linestyle="--")

    residual_ax.hist(residuals, bins=45, color="#8C83C7", alpha=0.85, edgecolor="white")
    residual_ax.axvline(0, color="#D97757", linestyle="--", linewidth=2)
    residual_ax.set(
        title="Test residual distribution",
        xlabel="Actual − predicted price",
        ylabel="Number of houses",
    )
    residual_ax.grid(axis="y", alpha=0.24, linestyle="--")
    fig.tight_layout()
    plt.show()
