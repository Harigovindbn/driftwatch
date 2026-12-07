"""The numbers in the README come from these files; check they reproduce."""
import hashlib
import json
from pathlib import Path

from driftwatch.evaluate import evaluate
from driftwatch.simulate import Scenario

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"


def load(name):
    return json.loads((EVAL / name).read_text())


def test_detection_code_is_unchanged_since_freezing():
    frozen = load("FROZEN.json")
    for f, h in frozen["files"].items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f


def test_dev_results_reproduce():
    scs = [Scenario.from_dict(d) for d in load("dev_scenarios.json")]
    assert evaluate(scs)["summary"] == load("dev_results.json")["summary"]


def test_holdout_first_run_reproduces():
    scs = [Scenario.from_dict(d) for d in load("holdout_scenarios.json")]
    assert evaluate(scs)["summary"] == load("holdout_first_run.json")["summary"]
