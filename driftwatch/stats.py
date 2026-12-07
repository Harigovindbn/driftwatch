"""Drift statistics, written with numpy only so every formula is visible.

- PSI (Population Stability Index) for numeric and categorical columns
- Two-sample Kolmogorov-Smirnov test (statistic + asymptotic p-value)
- Two-proportion z-test (used for missing-value rates and accuracy)
"""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-4  # floor for empty bins so log() never sees zero


def quantile_edges(reference: np.ndarray, bins: int = 10) -> np.ndarray:
    """Bin edges at the reference quantiles (deciles by default).

    The outer edges are -inf / +inf so live values outside the training range
    still land in the first or last bin. Duplicate edges (from repeated values,
    e.g. integer ages) are dropped.
    """
    ref = reference[~np.isnan(reference)]
    qs = np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1])
    inner = np.unique(qs)
    return np.concatenate(([-np.inf], inner, [np.inf]))


def bin_shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    v = values[~np.isnan(values)]
    if len(v) == 0:
        return np.full(len(edges) - 1, 1.0 / (len(edges) - 1))
    # right-closed bins: (edge_i, edge_i+1]
    idx = np.searchsorted(edges[1:-1], v, side="left")
    counts = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    return counts / counts.sum()


def psi_from_shares(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(reference: np.ndarray, current: np.ndarray, bins: int = 10,
                edges: np.ndarray | None = None) -> float:
    if edges is None:
        edges = quantile_edges(reference, bins)
    return psi_from_shares(bin_shares(reference, edges), bin_shares(current, edges))


def category_shares(values, categories: list[str]) -> np.ndarray:
    """Share of each known category plus one final slot for 'unseen'."""
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    index = {c: i for i, c in enumerate(categories)}
    counts = np.zeros(len(categories) + 1)
    for v in vals:
        counts[index.get(str(v), len(categories))] += 1
    return counts / n if n else counts


def psi_categorical(reference, current, categories: list[str] | None = None) -> float:
    if categories is None:
        categories = sorted({str(v) for v in reference if isinstance(v, str)})
    return psi_from_shares(category_shares(reference, categories),
                           category_shares(current, categories))


def _kolmogorov_sf(lam: float) -> float:
    """P(K > lam) for the Kolmogorov distribution (series form)."""
    if lam < 0.2:
        return 1.0
    total = 0.0
    for k in range(1, 101):
        term = 2.0 * (-1) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam)
        total += term
        if abs(term) < 1e-12:
            break
    return min(max(total, 0.0), 1.0)


def ks_2samp(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sample KS statistic D and asymptotic two-sided p-value.

    D is the largest vertical gap between the two empirical CDFs. Ties are
    handled by evaluating both CDFs on the pooled sorted values.
    """
    a = np.sort(a[~np.isnan(a)])
    b = np.sort(b[~np.isnan(b)])
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0, 1.0
    pooled = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, pooled, side="right") / n
    cdf_b = np.searchsorted(b, pooled, side="right") / m
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    en = math.sqrt(n * m / (n + m))
    p = _kolmogorov_sf((en + 0.12 + 0.11 / en) * d)
    return d, p


def _gamma_q(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x) (Numerical Recipes method)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1:  # series for P, then Q = 1 - P
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(500):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-14:
                break
        return max(0.0, 1.0 - s * math.exp(-x + a * math.log(x) - gln))
    b = x + 1 - a  # continued fraction for Q
    c, d = 1e300, 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return min(1.0, math.exp(-x + a * math.log(x) - gln) * h)


def chi2_sf(x: float, dof: int) -> float:
    return _gamma_q(dof / 2.0, x / 2.0)


def chi2_goodness(expected_shares: np.ndarray, observed_counts: np.ndarray) -> tuple[float, float]:
    """Chi-square test of live category counts against reference shares.

    Categories with a reference share of zero (the 'unseen' slot) are skipped:
    unseen values are handled by their own rule.
    """
    n = observed_counts.sum()
    mask = expected_shares > 0
    exp = expected_shares[mask] * n
    obs = observed_counts[mask]
    if n == 0 or mask.sum() < 2:
        return 0.0, 1.0
    x = float(np.sum((obs - exp) ** 2 / exp))
    return x, chi2_sf(x, int(mask.sum()) - 1)


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """Half the sum of absolute share differences: 0 = same mix, 1 = disjoint."""
    return float(0.5 * np.sum(np.abs(p - q)))


def normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def two_proportion_z(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float]:
    """z statistic and two-sided p-value for p2 - p1."""
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p2 - p1) / se
    return z, 2 * normal_sf(abs(z))


def auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """ROC AUC via the rank-sum (Mann-Whitney) formula, with tie averaging."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    pos, neg = y.sum(), len(y) - y.sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))
