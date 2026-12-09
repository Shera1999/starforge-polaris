"""Data scaling utilities.

Standalone re-implementation of the z-score standardisation used by the
cINN_SCOOP pipeline (`data_scaling.py:Standardize`), so that both models see
their targets/observations rescaled the same way. Fit on the training split
only, exactly like the cINN convention.
"""
from typing import Dict

import numpy as np


class Standardize:
    """Subtract the mean and divide by the standard deviation, per feature."""

    def __init__(self):
        self.coeffs: Dict[str, np.ndarray] = {}

    def fit(self, data: np.ndarray) -> "Standardize":
        mu = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        self.coeffs = {"mu": mu, "w": 1.0 / std, "w_inv": std}
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.coeffs["mu"]) * self.coeffs["w"]

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        return y * self.coeffs["w_inv"] + self.coeffs["mu"]

    def state_dict(self) -> Dict[str, np.ndarray]:
        return dict(self.coeffs)

    def load_state_dict(self, coeffs: Dict[str, np.ndarray]) -> None:
        self.coeffs = dict(coeffs)
