"""Run the held-out scenarios ONCE and record the first result.

Refuses to run if the detection code changed since eval/FROZEN.json, and
refuses to overwrite eval/holdout_first_run.json.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from driftwatch.evaluate import evaluate  # noqa: E402
from driftwatch.simulate import Scenario  # noqa: E402
from scripts.freeze import file_hashes  # noqa: E402

frozen = json.loads((ROOT / "eval" / "FROZEN.json").read_text())
if file_hashes() != frozen["files"]:
    sys.exit("Detection code changed since freezing; refusing to run the held-out set.")
out = ROOT / "eval" / "holdout_first_run.json"
if out.exists():
    sys.exit("eval/holdout_first_run.json already exists: the held-out set was already run.")
scenarios = [Scenario.from_dict(d)
             for d in json.loads((ROOT / "eval" / "holdout_scenarios.json").read_text())]
result = evaluate(scenarios)
result["run_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
out.write_text(json.dumps(result, indent=1))
s = result["summary"]
print(json.dumps({k: v for k, v in s.items()}, indent=1))
