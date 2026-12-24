# Architecture

## Components

| Module | Responsibility |
|---|---|
| utils | Dataset loading, splitting, scaling, scalar polynomial features |
| models | Scalar mini-batch exercise and multivariate full-batch optimizer |
| visualization | Cost convergence and held-out prediction diagnostics |
| main | CLI, experiment orchestration, baseline comparison |

## Training pipeline

1. Load the King County dataset and select 17 numeric house attributes.
2. One-hot encode ZIP code separately from continuous/numeric attributes.
3. Generate degree-2 polynomial features from numeric attributes only.
4. Create a deterministic 80/20 split using seed 42.
5. Fit all feature and target scaling statistics on training data only.
6. Train with full-batch gradient descent and a spectral learning-rate bound.
7. Evaluate on the untouched test partition and compare against a single-feature baseline.

## Stability and correctness

The full-batch optimizer records the objective on the complete training set after every update. Unlike mini-batch loss traces, this curve is not affected by per-batch sampling noise. The step size is bounded by the largest eigenvalue of the design Gram matrix. L2 regularization is applied to feature weights, not the intercept.

The original one-feature mini-batch implementation remains available as an educational API. Its cost history is measured after each complete epoch.
