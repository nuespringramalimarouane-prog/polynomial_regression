import numpy as np

def mini_batch_gradient_descent(
    X, y, alpha=0.15, epochs=100, batch_size=32, seed=42
):


    n,features = X.shape

    theta = np.ones_like(features + 1)

    cost_history = []

    rng = np.random.default_rng(seed)

    for epoch in range(epochs):

        indices = rng.permutation(n)

        X_shaffled = X[indices]
        y_shaffled = y[indices]

        for start in range(0,n,batch_size):

            end = start + batch_size

            X_batch = X_shaffled[start:end]
            y_batch = y_shaffled[start:end]

            # forward propagation
            predictions = X_batch @ theta

            # errors
            errors = predictions - y_batch

            # gradients 
            gradients = (X_batch.T @ errors) / (len(y_batch))

            theta -= alpha * gradients

        # Calculate cost after completing the epoch
        predictions = X @ theta
        errors = predictions - y

        cost = np.sum(errors ** 2) / (2 * n)

        cost_history.append(cost)

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:3d} | "
                f"Cost = {cost:.6f}"
            )

    return theta, cost_history




            