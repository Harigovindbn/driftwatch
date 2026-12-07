"""Evaluate the monitor on the DEV scenarios and save eval/dev_results.json.

Also saves the persistence trade-off that was used to choose `persistence=2`.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from driftwatch.evaluate import evaluate  # noqa: E402
from driftwatch.monitor import Config  # noqa: E402
from driftwatch.simulate import Scenario  # noqa: E402

scenarios = [Scenario.from_dict(d)
             for d in json.loads((ROOT / "eval" / "dev_scenarios.json").read_text())]
result = evaluate(scenarios)
(ROOT / "eval" / "dev_results.json").write_text(json.dumps(result, indent=1))
s = result["summary"]
print(f"DEV: detected {s['detected']}/{s['drift_scenarios']}, median delay {s['median_delay']} "
      f"batches, p90 {s['p90_delay']}, false alarms {s['false_alarm_episodes']} in "
      f"{s['clean_batches']} clean batches")

if "--tradeoff" in sys.argv:
    rows = []
    for p in (1, 2, 3):
        t = evaluate(scenarios, Config(persistence=p))["summary"]
        rows.append({"persistence": p, "detection_rate": t["detection_rate"],
                     "median_delay": t["median_delay"], "p90_delay": t["p90_delay"],
                     "false_alarm_episodes": t["false_alarm_episodes"],
                     "controls_with_false_alarm": t["controls_with_false_alarm"]})
        print(rows[-1])
    (ROOT / "eval" / "dev_persistence_tradeoff.json").write_text(json.dumps(rows, indent=1))
