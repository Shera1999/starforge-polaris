"""Small, serializable feature scalers fitted on the training split only."""
from __future__ import annotations

import numpy as np


class StandardScaler:
    def __init__(self, eps: float = 1e-8):
        self.eps = eps
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, values: np.ndarray) -> "StandardScaler":
        self.mean = np.asarray(values, dtype=np.float64).mean(0)
        std = np.asarray(values, dtype=np.float64).std(0)
        self.scale = np.maximum(std, self.eps)
        return self

    def transform(self, values):
        return (values - self.mean) / self.scale

    def inverse_transform(self, values):
        return values * self.scale + self.mean

    def state_dict(self) -> dict:
        return {"mean": self.mean, "scale": self.scale, "eps": self.eps}

    @classmethod
    def from_state_dict(cls, state: dict) -> "StandardScaler":
        obj = cls(state.get("eps", 1e-8))
        obj.mean = np.asarray(state["mean"])
        obj.scale = np.asarray(state["scale"])
        return obj

