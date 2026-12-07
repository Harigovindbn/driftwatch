import math

import numpy as np
import pytest

from driftwatch import stats


def test_psi_is_zero_for_identical_data():
    x = np.random.default_rng(0).normal(size=2000)
    assert stats.psi_numeric(x, x) == pytest.approx(0.0, abs=1e-12)


def test_psi_matches_hand_calculation():
    expected = np.array([0.5, 0.5])
    actual = np.array([0.7, 0.3])
    by_hand = (0.7 - 0.5) * math.log(0.7 / 0.5) + (0.3 - 0.5) * math.log(0.3 / 0.5)
    assert stats.psi_from_shares(expected, actual) == pytest.approx(by_hand)


def test_psi_grows_with_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=5000)
    small = stats.psi_numeric(ref, rng.normal(0.1, 1, 2000))
    big = stats.psi_numeric(ref, rng.normal(1.0, 1, 2000))
    assert small < 0.1 < 0.2 < big


def test_psi_ignores_missing_values():
    ref = np.array([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 50)
    cur = np.concatenate([ref, [np.nan] * 100])
    assert stats.psi_numeric(ref, cur) == pytest.approx(0.0, abs=1e-9)


def test_categorical_psi_counts_unseen_values():
    ref = ["a"] * 50 + ["b"] * 50
    cur = ["a"] * 40 + ["b"] * 40 + ["c"] * 20
    shares = stats.category_shares(cur, ["a", "b"])
    assert shares.tolist() == pytest.approx([0.4, 0.4, 0.2])
    assert stats.psi_categorical(ref, cur) > 0.2


def test_ks_statistic_by_hand():
    d, p = stats.ks_2samp(np.array([1.0, 2, 3, 4]), np.array([3.0, 4, 5, 6]))
    assert d == pytest.approx(0.5)
    assert 0 < p <= 1


def test_ks_against_scipy_if_available():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=800), rng.normal(0.15, 1, 600)
    d, p = stats.ks_2samp(a, b)
    ref = scipy_stats.ks_2samp(a, b, method="asymp")
    assert d == pytest.approx(ref.statistic)
    assert p == pytest.approx(ref.pvalue, rel=0.1)


@pytest.mark.parametrize("x,dof,expected", [(3.841459, 1, 0.05), (9.487729, 4, 0.05),
                                              (13.276704, 4, 0.01), (0.0, 3, 1.0)])
def test_chi2_sf_known_values(x, dof, expected):
    assert stats.chi2_sf(x, dof) == pytest.approx(expected, abs=1e-5)


def test_two_proportion_z():
    z, p = stats.two_proportion_z(30, 1000, 80, 1000)
    assert z > 4 and p < 1e-4
    assert stats.two_proportion_z(5, 100, 5, 100)[1] == pytest.approx(1.0)


def test_auc_perfect_inverse_and_ties():
    y = np.array([0, 0, 1, 1])
    assert stats.auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert stats.auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert stats.auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
