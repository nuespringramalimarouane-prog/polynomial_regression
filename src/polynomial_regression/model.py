import numpy as np

def mini_batch_gradient_descent(
    X, y, alpha=0.15, epochs=100, batch_size=32, seed=42
):


    n,features = X.shape

    theta = np.ones_like(features + 1)

    cost_history = []

    rng = np.random.default_rng(42)

    