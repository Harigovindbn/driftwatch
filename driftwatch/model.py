"""A tiny logistic-regression model (numpy only) used as the 'deployed model'.

DriftWatch itself does not care what model you run: it only needs the input
columns, the model's score, and (later) the true labels. This module exists so
the sample data has a real model behind it.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd


class LogisticModel:
    def __init__(self, numeric: list[str], categorical: dict[str, list[str]]):
        self.numeric = numeric
        self.categorical = categorical
        self.medians: dict[str, float] = {}
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.weights: np.ndarray | None = None

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.numeric:
            x = df[c].astype(float).fillna(self.medians[c]).to_numpy()
            if c in ("income", "loan_amount"):
                x = np.log(np.clip(x, 1, None))
            cols.append((x - self.means[c]) / self.stds[c])
        for c, cats in self.categorical.items():
            vals = df[c].astype(str).to_numpy()
            for cat in cats[1:]:  # first category is the baseline
                cols.append((vals == cat).astype(float))
        cols.append(np.ones(len(df)))
        return np.column_stack(cols)

    def fit(self, df: pd.DataFrame, y: np.ndarray, epochs: int = 400, lr: float = 0.5,
            l2: float = 1e-3) -> "LogisticModel":
        for c in self.numeric:
            x = df[c].astype(float)
            self.medians[c] = float(x.median())
            x = x.fillna(self.medians[c]).to_numpy()
            if c in ("income", "loan_amount"):
                x = np.log(np.clip(x, 1, None))
            self.means[c] = float(x.mean())
            self.stds[c] = float(x.std()) or 1.0
        X = self._matrix(df)
        w = np.zeros(X.shape[1])
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-X @ w))
            grad = X.T @ (p - y) / len(y) + l2 * w
            w -= lr * grad
        self.weights = w
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-self._matrix(df) @ self.weights))

    def to_json(self) -> str:
        return json.dumps({
            "numeric": self.numeric, "categorical": self.categorical,
            "medians": self.medians, "means": self.means, "stds": self.stds,
            "weights": [round(float(w), 6) for w in self.weights],
        }, indent=1)

    @classmethod
    def from_json(cls, text: str) -> "LogisticModel":
        d = json.loads(text)
        m = cls(d["numeric"], d["categorical"])
        m.medians, m.means, m.stds = d["medians"], d["means"], d["stds"]
        m.weights = np.array(d["weights"])
        return m


def sigmoid(z):
    return 1 / (1 + np.exp(-z)) if isinstance(z, np.ndarray) else 1 / (1 + math.exp(-z))
