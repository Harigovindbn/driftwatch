"""Run the monitor over a sequence of batches (e.g. one per day).

Two things a real deployment has that a one-off comparison does not:

1. Persistence. One noisy batch should not page anyone, so an input or score
   signal must be in 'alert' for `persistence` consecutive batches before it
   becomes a raised alert.
2. Label delay. True outcomes (did the customer default?) arrive later. With
   `label_lag` = 7, accuracy for day 10 can only be checked on day 17. The
   performance check pools the latest `perf_window` labelled batches.
"""
from __future__ import annotations

import pandas as pd

from .monitor import DriftMonitor, _worst


def run_stream(monitor: DriftMonitor, batches: list[pd.DataFrame], label_lag: int = 7,
               batch_names: list | None = None) -> list[dict]:
    c = monitor.config
    names = batch_names or list(range(len(batches)))
    streak: dict[str, int] = {}
    timeline = []
    has_labels = monitor.target is not None and monitor.baseline_accuracy is not None
    for t, batch in enumerate(batches):
        res = monitor.check(batch)
        signals = list(res["features"]) + ([res["prediction"]] if res["prediction"] else [])
        raised = []
        for s in signals:
            key = s["feature"]
            streak[key] = streak.get(key, 0) + 1 if s["status"] == "alert" else 0
            s["streak"] = streak[key]
            if streak[key] >= c.persistence:
                raised.append(key)
        perf = None
        last_labelled = t - label_lag
        if has_labels and last_labelled >= 0 and all(
                monitor.target in b for b in batches[: last_labelled + 1]):
            lo = max(0, last_labelled - c.perf_window + 1)
            labelled = pd.concat(batches[lo: last_labelled + 1], ignore_index=True)
            perf = monitor.check_performance(labelled)
            perf["labelled_batches"] = [names[i] for i in range(lo, last_labelled + 1)]
            if perf["status"] == "alert":
                raised.append("performance")
        if raised:
            status = "alert"
        else:
            status = _worst([s["status"] for s in signals] +
                            ([perf["status"]] if perf else []))
            if status == "alert":      # alerting, but not yet persistent
                status = "warn"
        timeline.append({"batch": names[t], "index": t, "status": status, "raised": raised,
                         "check": res, "performance": perf})
    return timeline


def first_alert(timeline: list[dict], start: int = 0) -> dict | None:
    for row in timeline[start:]:
        if row["status"] == "alert":
            return row
    return None
