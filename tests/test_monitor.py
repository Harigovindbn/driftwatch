import numpy as np
import pytest

from driftwatch.evaluate import make_monitor
from driftwatch.simulate import Scenario, generate_stream


@pytest.fixture(scope="module")
def monitor():
    return make_monitor()


def batch(kind="none", feature=None, magnitude=0.0, category=None, factor=1.0, seed=1,
          size=1000):
    sc = Scenario("t", kind, feature, magnitude, category, factor=factor, onset=0,
                  n_batches=1, batch_size=size, seed=seed)
    return generate_stream(sc)[0]


def signal(res, name):
    return next(s for s in res["features"] if s["feature"] == name)


def test_clean_batch_is_not_alerting(monitor):
    for seed in range(5):
        res = monitor.check(batch(seed=seed))
        assert res["status"] != "alert", [s["reasons"] for s in res["features"]]


def test_mean_shift_is_flagged_on_the_right_column(monitor):
    res = monitor.check(batch("mean_shift", "credit_score", 0.6))
    s = signal(res, "credit_score")
    assert s["status"] == "alert"
    assert "moved up" in s["reasons"][0]
    assert signal(res, "age")["status"] != "alert"


def test_spread_change_is_described_as_spread(monitor):
    res = monitor.check(batch("scale_change", "credit_score", 1.6))
    s = signal(res, "credit_score")
    assert s["status"] == "alert"
    assert "wider" in s["reasons"][0]


def test_missing_spike(monitor):
    s = signal(monitor.check(batch("missing_spike", "months_employed", 0.2)), "months_employed")
    assert s["missing_alert"] and s["status"] == "alert"
    assert "Empty in" in " ".join(s["reasons"])


def test_unseen_category(monitor):
    s = signal(monitor.check(batch("new_category", "region", 0.05, "Fujairah")), "region")
    assert s["status"] == "alert"
    assert "Fujairah" in s["unseen_values"]


def test_category_mix_shift(monitor):
    s = signal(monitor.check(batch("category_shift", "employment", 0.25, "contract")),
               "employment")
    assert s["status"] == "alert" and "contract" in s["reasons"][0]


def test_unit_change_is_caught(monitor):
    s = signal(monitor.check(batch("unit_change", "income", 0.3, factor=0.001)), "income")
    assert s["status"] == "alert"


def test_concept_drift_only_shows_in_accuracy(monitor):
    df = batch("concept", magnitude=1.0, size=2000)
    res = monitor.check(df)
    assert res["status"] != "alert"           # inputs look normal ...
    perf = monitor.check_performance(df)
    assert perf["status"] == "alert"          # ... but accuracy fell
    assert perf["accuracy"] < perf["baseline_accuracy"] - 0.1


def test_performance_ok_without_drift(monitor):
    perf = monitor.check_performance(batch(size=2000, seed=9))
    assert perf["status"] == "ok"
    assert perf["baseline_accuracy"] == pytest.approx(0.7602)


def test_columns_missing_from_batch_are_skipped(monitor):
    df = batch().drop(columns=["region"])
    names = [s["feature"] for s in monitor.check(df)["features"]]
    assert "region" not in names and "income" in names
