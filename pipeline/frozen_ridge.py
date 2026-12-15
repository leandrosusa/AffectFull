"""Apply the fitted StandardScaler and two ridge outputs to one DINOv2 CLS vector."""

import numpy as np


def predict(weights, vector):
    x = np.asarray(vector, dtype=np.float32).reshape(1, -1).copy()
    if x.shape != (1, 768):
        raise ValueError("Expected 768 DINOv2 features")
    with np.load(weights, allow_pickle=False) as params:
        # Match sklearn StandardScaler's in-place operations on float32 input.
        x -= params["mean"]
        x /= params["scale"]
        y = x @ params["coef"].T + params["intercept"]
    return np.clip(y[0], 1, 7)
