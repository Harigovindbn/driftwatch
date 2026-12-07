"""Synthetic 'loan default' world used for the sample data and the evaluation.

The world is fully known, so we can switch drift on at an exact batch and
measure how long the monitor takes to notice. Nothing here is real customer
data.

A deployed model scores daily batches of loan applications. Drift types:

  mean_shift      a numeric input moves by `magnitude` reference std-devs
  scale_change    a numeric input's spread is multiplied by `magnitude`
  category_shift  a share `magnitude` of rows switches to `category`
  new_category    a share `magnitude` of rows gets an unseen `category`
  missing_spike   an extra share `magnitude` of a column becomes empty
  unit_change     a share `magnitude` of rows is sent in different units
                  (value x `factor`), e.g. a pipeline change to thousands
  concept         inputs unchanged, but the link between inputs and default
                  changes (strength `magnitude`); only labels reveal it
  none            no drift (control scenario, used to count false alarms)

`ramp` > 1 makes the drift grow linearly over that many batches (gradual).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from functools import lru_cache

import numpy as np
import pandas as pd

from .model import LogisticModel

NUMERIC = ["age", "income", "credit_score", "loan_amount", "months_employed"]
CATEGORICAL = {
    "region": ["Dubai", "Abu Dhabi", "Sharjah", "Ajman", "Ras Al Khaimah"],
    "employment": ["salaried", "self_employed", "government", "contract"],
}
REGION_P = [0.40, 0.25, 0.20, 0.08, 0.07]
EMPLOY_P = [0.50, 0.20, 0.20, 0.10]
TARGET = "defaulted"
SCORE = "score"


@dataclass
class Scenario:
    id: str
    type: str
    feature: str | None = None
    magnitude: float = 0.0
    category: str | None = None
    factor: float = 1.0
    onset: int | None = None
    n_batches: int = 60
    batch_size: int = 500
    seed: int = 0
    label_lag: int = 7
    ramp: int = 1
    notes: str = ""

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def base_population(n: int, rng: np.random.Generator) -> pd.DataFrame:
    age = np.clip(np.round(rng.normal(36, 9, n)), 21, 65)
    income = np.round(rng.lognormal(math.log(15000), 0.45, n), -1)        # AED / month
    credit = np.clip(np.round(rng.normal(680, 60, n)), 300, 900)
    loan = np.round(rng.lognormal(math.log(80000), 0.6, n), -2)           # AED
    months = np.round(rng.gamma(2.0, 30.0, n))
    months[rng.random(n) < 0.03] = np.nan                                 # 3% missing normally
    region = rng.choice(CATEGORICAL["region"], n, p=REGION_P)
    employment = rng.choice(CATEGORICAL["employment"], n, p=EMPLOY_P)
    return pd.DataFrame({
        "age": age, "income": income, "credit_score": credit, "loan_amount": loan,
        "months_employed": months, "region": region, "employment": employment,
    })


EMPLOY_EFFECT = {"salaried": 0.0, "self_employed": 0.4, "government": -0.5, "contract": 0.6}
REGION_EFFECT = {"Dubai": 0.0, "Abu Dhabi": -0.1, "Sharjah": 0.15, "Ajman": 0.25,
                 "Ras Al Khaimah": 0.1}


def true_logit(df: pd.DataFrame, concept: float = 0.0) -> np.ndarray:
    credit = df["credit_score"].astype(float).fillna(680).to_numpy()
    income = df["income"].astype(float).fillna(15000).clip(lower=500).to_numpy()
    loan = df["loan_amount"].astype(float).fillna(80000).clip(lower=1000).to_numpy()
    age = df["age"].astype(float).fillna(36).to_numpy()
    months = df["months_employed"].astype(float).fillna(60).to_numpy()
    emp = df["employment"].map(EMPLOY_EFFECT).fillna(0.3).to_numpy()
    reg = df["region"].map(REGION_EFFECT).fillna(0.2).to_numpy()
    z = (-1.0 - 0.016 * (credit - 680) + 1.2 * np.log(loan / (income * 6))
         - 0.02 * (age - 36) - 0.006 * (months - 60) + emp + reg)
    if concept:
        # economic downturn: more defaults overall and credit score matters less
        z = z + concept * (1.0 + 0.012 * (credit - 680) + 0.3 * (emp > 0.3))
    return z


def labels(df: pd.DataFrame, rng: np.random.Generator, concept: float = 0.0) -> np.ndarray:
    p = 1 / (1 + np.exp(-true_logit(df, concept)))
    return (rng.random(len(df)) < p).astype(int)


@lru_cache(maxsize=1)
def deployed_model() -> LogisticModel:
    """Train the 'production' model once, deterministically."""
    rng = np.random.default_rng(7)
    train = base_population(8000, rng)
    y = labels(train, rng)
    return LogisticModel(NUMERIC, CATEGORICAL).fit(train, y)


def reference_data(n: int = 5000, seed: int = 11) -> pd.DataFrame:
    """Validation data the model was approved on: inputs, score and label."""
    rng = np.random.default_rng(seed)
    df = base_population(n, rng)
    df[TARGET] = labels(df, rng)
    df[SCORE] = np.round(deployed_model().predict_proba(df), 4)
    return df


_REF_STATS: dict[str, tuple[float, float]] = {}


def _ref_mean_std(feature: str) -> tuple[float, float]:
    if not _REF_STATS:
        ref = base_population(20000, np.random.default_rng(99))
        for c in NUMERIC:
            x = ref[c].astype(float)
            _REF_STATS[c] = (float(x.mean()), float(x.std()))
    return _REF_STATS[feature]


def apply_drift(df: pd.DataFrame, sc: Scenario, intensity: float,
                rng: np.random.Generator) -> pd.DataFrame:
    if intensity <= 0 or sc.type in ("none", "concept"):
        return df
    df = df.copy()
    f, mag = sc.feature, sc.magnitude
    n = len(df)
    if sc.type == "mean_shift":
        _, sd = _ref_mean_std(f)
        df[f] = df[f] + mag * sd * intensity
    elif sc.type == "scale_change":
        mu, _ = _ref_mean_std(f)
        df[f] = mu + (df[f] - mu) * (1 + (mag - 1) * intensity)
    elif sc.type in ("category_shift", "new_category"):
        hit = rng.random(n) < mag * intensity
        df.loc[hit, f] = sc.category
    elif sc.type == "missing_spike":
        hit = rng.random(n) < mag * intensity
        df.loc[hit, f] = np.nan
    elif sc.type == "unit_change":
        hit = rng.random(n) < mag * intensity
        df.loc[hit, f] = df.loc[hit, f] * sc.factor
    else:
        raise ValueError(f"unknown drift type {sc.type}")
    if f in ("age",):
        df[f] = df[f].clip(18, 80).round()
    if f == "credit_score":
        df[f] = df[f].clip(300, 900).round()
    return df


def intensity_at(sc: Scenario, t: int) -> float:
    if sc.onset is None or t < sc.onset:
        return 0.0
    return min(1.0, (t - sc.onset + 1) / max(1, sc.ramp))


def generate_stream(sc: Scenario) -> list[pd.DataFrame]:
    """One DataFrame per batch with inputs, model score and true label."""
    rng = np.random.default_rng(sc.seed)
    model = deployed_model()
    out = []
    for t in range(sc.n_batches):
        df = base_population(sc.batch_size, rng)
        k = intensity_at(sc, t)
        df = apply_drift(df, sc, k, rng)
        concept = sc.magnitude * k if sc.type == "concept" else 0.0
        df[TARGET] = labels(df, rng, concept)
        df[SCORE] = np.round(model.predict_proba(df), 4)
        df.insert(0, "batch", t)
        out.append(df)
    return out
