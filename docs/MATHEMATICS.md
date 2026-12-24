# Mathematical foundations

## Polynomial feature mapping

For a single input variable, a degree-d polynomial model expands the input into powers:

    phi(x) = [1, x, x^2, ..., x^d]

For multiple numeric inputs, polynomial expansion also adds interaction terms. For degree 2, examples include:

    x1, x2, ..., x1^2, x1*x2, ..., x2^2

Categorical ZIP-code indicators are appended separately; they are not treated as continuous values and are not squared or multiplied into polynomial terms.

## Linear model in transformed space

After feature mapping, the model is linear in its parameters:

    y_hat = b + X_poly @ w

The standardized full-batch objective is:

    J(w,b) = (1 / 2m) ||X theta - y||^2 + (lambda / 2)||w||^2

The intercept is not regularized. The gradient is computed over the complete training partition each update.

## Stable gradient descent

For design matrix A (including the intercept), the gradient's Lipschitz constant is bounded by the largest eigenvalue of A.T @ A / m. The implementation uses a learning rate no larger than the reciprocal of this value. It records full-training cost after every update, giving a stable convergence curve.

## Evaluation

The held-out coefficient of determination is:

    R² = 1 - sum((y - y_hat)^2) / sum((y - mean(y))^2)

R² is the fraction of target variance explained on the test partition. It is not the percentage of predictions that are exactly correct.
