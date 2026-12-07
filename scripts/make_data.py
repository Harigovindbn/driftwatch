"""Generate the sample data (synthetic loan applications; no real people).

  data/reference.csv  5,000 rows the model was approved on (inputs, score, label)
  data/stream.csv     45 daily batches of 500 live rows, with a 'day' column
  data/current.csv    the last 7 days of the stream, for a one-off `check`

The stream tells a story with two problems at known days:
  from day 20 (2026-11-21): incomes drift upward over 10 days (+0.6 std at full size)
  from day 30 (2026-12-01): an economic downturn changes who defaults (concept drift);
                            the inputs look normal, only late-arriving labels show it
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from driftwatch.simulate import (SCORE, TARGET, Scenario, apply_drift, base_population,  # noqa
                                 deployed_model, intensity_at, labels, reference_data)

DAYS, SIZE, START = 45, 500, date(2026, 11, 1)
INCOME = Scenario("demo-income", "mean_shift", "income", 0.6, onset=20, ramp=10)
DOWNTURN = Scenario("demo-downturn", "concept", None, 0.8, onset=30)


def build():
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    reference_data().to_csv(out / "reference.csv", index=False)
    rng = np.random.default_rng(2026)
    model = deployed_model()
    frames = []
    for t in range(DAYS):
        df = base_population(SIZE, rng)
        df = apply_drift(df, INCOME, intensity_at(INCOME, t), rng)
        df[TARGET] = labels(df, rng, DOWNTURN.magnitude * intensity_at(DOWNTURN, t))
        df[SCORE] = np.round(model.predict_proba(df), 4)
        df.insert(0, "day", (START + timedelta(days=t)).isoformat())
        frames.append(df)
    stream = pd.concat(frames, ignore_index=True)
    stream.to_csv(out / "stream.csv", index=False)
    stream[stream["day"] >= (START + timedelta(days=DAYS - 7)).isoformat()] \
        .drop(columns="day").to_csv(out / "current.csv", index=False)
    print(f"wrote data/reference.csv ({5000} rows), data/stream.csv ({len(stream)} rows), "
          f"data/current.csv")


if __name__ == "__main__":
    build()
