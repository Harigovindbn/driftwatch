"""Write the HELD-OUT scenarios. Written AFTER eval/FROZEN.json, run once.

Different from dev on purpose: new seeds, smaller and borderline drifts,
slower gradual drifts, batch sizes of 250 and 1000, label delays of 3 and 14,
longer streams, a drift type dev never had (unit_change: part of a column sent
in different units), and missing values in a categorical column.

Usage: python scripts/make_holdout.py  ->  eval/holdout_scenarios.json
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from driftwatch.simulate import Scenario  # noqa: E402

rng = random.Random(777)
scenarios = []


def add(kind, feature=None, magnitude=0.0, category=None, ramp=1, onset=True,
        n_batches=60, batch_size=500, label_lag=7, factor=1.0, notes=""):
    i = len(scenarios) + 1
    scenarios.append(Scenario(
        id=f"hold-{i:02d}-{kind}" + (f"-{feature}" if feature else ""),
        type=kind, feature=feature, magnitude=magnitude, category=category, ramp=ramp,
        factor=factor, onset=(rng.randint(15, n_batches - 25) if onset else None),
        n_batches=n_batches, batch_size=batch_size, seed=5000 + i, label_lag=label_lag,
        notes=notes))


# controls (no drift): smaller batches are noisier, longer streams give more chances to misfire
for _ in range(8):
    add("none", onset=False, batch_size=250)
for _ in range(4):
    add("none", onset=False, batch_size=1000)
for _ in range(4):
    add("none", onset=False, n_batches=90)
# input drift
add("mean_shift", "income", 0.2, notes="small")
add("mean_shift", "credit_score", 0.2, notes="small")
add("mean_shift", "age", 0.2, notes="small")
add("mean_shift", "loan_amount", 0.4, batch_size=250)
add("mean_shift", "months_employed", 0.4, batch_size=250)
add("mean_shift", "age", 0.5, ramp=30, n_batches=90, notes="slow gradual")
add("mean_shift", "loan_amount", 0.5, ramp=30, n_batches=90, notes="slow gradual")
add("scale_change", "months_employed", 1.5)
add("scale_change", "income", 0.7)
add("unit_change", "income", 0.3, factor=0.001, notes="30% of rows in thousands of AED")
add("unit_change", "loan_amount", 0.1, factor=0.01, notes="10% of rows in hundreds")
add("unit_change", "months_employed", 0.5, factor=1 / 12, notes="half of rows in years")
add("category_shift", "region", 0.10, "Dubai", notes="borderline mix change")
add("category_shift", "employment", 0.12, "government")
add("category_shift", "region", 0.08, "Ras Al Khaimah", batch_size=1000)
add("new_category", "region", 0.02, "Umm Al Quwain", notes="borderline unseen share")
add("new_category", "employment", 0.08, "unemployed")
add("missing_spike", "age", 0.05, notes="borderline missing jump")
add("missing_spike", "region", 0.15, notes="categorical column")
add("missing_spike", "loan_amount", 0.30)
# concept drift (only labels can show it)
add("concept", None, 0.4, label_lag=7, notes="mild")
add("concept", None, 0.7, label_lag=14)
add("concept", None, 0.5, label_lag=3, batch_size=1000)

out = ROOT / "eval" / "holdout_scenarios.json"
out.write_text(json.dumps([s.to_dict() for s in scenarios], indent=1))
print(f"wrote {len(scenarios)} held-out scenarios to {out.relative_to(ROOT)}")
