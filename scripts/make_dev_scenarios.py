"""Write the DEV scenarios (the ones the thresholds were tuned on).

Usage: python scripts/make_dev_scenarios.py  ->  eval/dev_scenarios.json
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from driftwatch.simulate import Scenario  # noqa: E402

rng = random.Random(2026)
scenarios = []


def add(kind, feature=None, magnitude=0.0, category=None, ramp=1, onset=True, **kw):
    i = len(scenarios) + 1
    scenarios.append(Scenario(
        id=f"dev-{i:02d}-{kind}" + (f"-{feature}" if feature else ""),
        type=kind, feature=feature, magnitude=magnitude, category=category, ramp=ramp,
        onset=rng.randint(20, 35) if onset else None, n_batches=60, batch_size=500,
        seed=1000 + i, label_lag=7, **kw))


for _ in range(10):
    add("none", onset=False)
for f in ["age", "income", "credit_score", "loan_amount", "months_employed"]:
    for m in (0.3, 0.5):
        add("mean_shift", f, m)
add("scale_change", "income", 1.5)
add("scale_change", "credit_score", 0.6)
add("scale_change", "loan_amount", 1.4)
add("scale_change", "age", 1.3)
add("category_shift", "region", 0.15, "Sharjah")
add("category_shift", "employment", 0.15, "contract")
add("category_shift", "region", 0.10, "Ajman")
add("category_shift", "employment", 0.20, "self_employed")
add("new_category", "region", 0.05, "Fujairah")
add("new_category", "employment", 0.03, "student")
add("missing_spike", "months_employed", 0.10)
add("missing_spike", "income", 0.08)
add("missing_spike", "credit_score", 0.10)
add("concept", None, 0.6)
add("concept", None, 0.8)
add("concept", None, 1.0)
add("mean_shift", "income", 0.6, ramp=15)
add("mean_shift", "credit_score", 0.5, ramp=15)

out = ROOT / "eval" / "dev_scenarios.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps([s.to_dict() for s in scenarios], indent=1))
print(f"wrote {len(scenarios)} dev scenarios to {out.relative_to(ROOT)}")
