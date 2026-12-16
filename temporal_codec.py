"""Train-derived percentile cuts shared between Colab training and local scoring."""

import numpy as np


def encode(values, cuts):
    """Use code 0 exclusively for missing data. Tied values share the same bin."""
    if values.ndim != 2 or values.shape[1] != len(cuts) or cuts.shape[1] > 254:
        raise ValueError("Invalid feature or quantile shape")
    encoded = np.empty(values.shape, dtype=np.uint8)
    for j, c in enumerate(cuts):
        col = np.ascontiguousarray(values[:, j], dtype=np.float32)
        encoded[:, j] = np.where(
            np.isnan(col), 0, 1 + np.searchsorted(c, col, side="left")
        )
    return encoded
