from driftwatch.evaluate import episodes, evaluate_scenario, make_monitor
from driftwatch.monitor import Config
from driftwatch.simulate import Scenario, generate_stream
from driftwatch.stream import run_stream


def test_episodes():
    assert episodes(["ok", "alert", "alert", "ok", "alert"]) == [1, 4]


def test_single_bad_batch_does_not_raise():
    sc = Scenario("t", "none", n_batches=6, batch_size=400, seed=3)
    batches = generate_stream(sc)
    bad = Scenario("b", "mean_shift", "income", 1.0, onset=0, n_batches=1, batch_size=400,
                   seed=4)
    batches[3] = generate_stream(bad)[0]
    tl = run_stream(make_monitor(), batches, label_lag=2)
    assert tl[3]["check"]["status"] == "alert"
    assert tl[3]["status"] == "warn" and tl[3]["raised"] == []
    assert all(r["status"] != "alert" for r in tl)


def test_persistence_one_raises_immediately():
    bad = Scenario("b", "mean_shift", "income", 1.0, onset=0, n_batches=2, batch_size=400,
                   seed=4)
    tl = run_stream(make_monitor(Config(persistence=1)), generate_stream(bad), label_lag=5)
    assert tl[0]["status"] == "alert" and "income" in tl[0]["raised"]


def test_labels_are_only_used_after_the_lag():
    sc = Scenario("t", "none", n_batches=6, batch_size=300, seed=5)
    tl = run_stream(make_monitor(), generate_stream(sc), label_lag=4)
    assert [r["performance"] is None for r in tl] == [True] * 4 + [False] * 2
    assert tl[5]["performance"]["labelled_batches"] == [0, 1]


def test_detection_delay_and_false_alarms_are_measured():
    sc = Scenario("t", "missing_spike", "income", 0.2, onset=10, n_batches=16,
                  batch_size=500, seed=8)
    row = evaluate_scenario(sc, make_monitor())
    assert row["detected"] and row["delay"] == 1    # persistence 2 -> one batch after onset
    assert row["right_signal"] and row["false_alarms"] == 0
