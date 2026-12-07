"""Score the monitor on simulated scenarios whose drift start is known.

Per scenario we record
  detected        an alert was raised at or after the drift start
  delay           batches from drift start to the first alert (0 = same batch)
  right_signal    the first alert names the drifted column (or 'performance'
                  for concept drift, where only labels can reveal it)
  false_alarms    separate alert episodes that began before the drift start
                  (or anywhere, in a no-drift control scenario)
"""
from __future__ import annotations

import statistics
from collections import defaultdict

from .monitor import Config, DriftMonitor
from .simulate import (CATEGORICAL, NUMERIC, SCORE, TARGET, Scenario, generate_stream,
                       reference_data)
from .stream import run_stream


def make_monitor(config: Config | None = None) -> DriftMonitor:
    return DriftMonitor(reference_data(), NUMERIC, list(CATEGORICAL), score=SCORE,
                        target=TARGET, config=config)


def episodes(statuses: list[str]) -> list[int]:
    """Start indices of alert episodes (runs of consecutive 'alert')."""
    starts, prev = [], False
    for i, s in enumerate(statuses):
        cur = s == "alert"
        if cur and not prev:
            starts.append(i)
        prev = cur
    return starts


def evaluate_scenario(sc: Scenario, monitor: DriftMonitor) -> dict:
    timeline = run_stream(monitor, generate_stream(sc), label_lag=sc.label_lag)
    statuses = [r["status"] for r in timeline]
    starts = episodes(statuses)
    onset = sc.onset
    clean_end = onset if onset is not None else len(statuses)
    false_alarms = [s for s in starts if s < clean_end]
    out = {"id": sc.id, "type": sc.type, "feature": sc.feature, "magnitude": sc.magnitude,
           "onset": onset, "ramp": sc.ramp, "batch_size": sc.batch_size,
           "label_lag": sc.label_lag, "n_batches": sc.n_batches,
           "clean_batches": clean_end, "false_alarms": len(false_alarms),
           "false_alarm_batches": false_alarms}
    if onset is not None:
        hit = next((r for r in timeline[onset:] if r["status"] == "alert"), None)
        out["detected"] = hit is not None
        out["delay"] = (hit["index"] - onset) if hit else None
        expected = "performance" if sc.type == "concept" else sc.feature
        out["first_alert_signals"] = hit["raised"] if hit else []
        out["right_signal"] = bool(hit and expected in hit["raised"])
    return out


def summarise(rows: list[dict]) -> dict:
    drift = [r for r in rows if r["onset"] is not None]
    detected = [r for r in drift if r["detected"]]
    delays = sorted(r["delay"] for r in detected)
    clean = sum(r["clean_batches"] for r in rows)
    fa = sum(r["false_alarms"] for r in rows)
    controls = [r for r in rows if r["onset"] is None]

    def pct(xs, q):
        if not xs:
            return None
        k = max(0, min(len(xs) - 1, int(round(q * (len(xs) - 1)))))
        return xs[k]

    by_type = defaultdict(list)
    for r in drift:
        by_type[r["type"]].append(r)
    per_type = {}
    for t, rs in sorted(by_type.items()):
        d = [r["delay"] for r in rs if r["detected"]]
        per_type[t] = {
            "scenarios": len(rs),
            "detected": sum(r["detected"] for r in rs),
            "median_delay": statistics.median(d) if d else None,
            "max_delay": max(d) if d else None,
            "right_signal": sum(r["right_signal"] for r in rs),
        }
    return {
        "scenarios": len(rows),
        "drift_scenarios": len(drift),
        "control_scenarios": len(controls),
        "detected": len(detected),
        "detection_rate": round(len(detected) / len(drift), 4) if drift else None,
        "median_delay": statistics.median(delays) if delays else None,
        "p90_delay": pct(delays, 0.9),
        "right_signal": sum(r["right_signal"] for r in drift),
        "right_signal_rate": round(sum(r["right_signal"] for r in detected) / len(detected), 4)
        if detected else None,
        "clean_batches": clean,
        "false_alarm_episodes": fa,
        "false_alarms_per_1000_clean_batches": round(1000 * fa / clean, 2) if clean else None,
        "controls_with_false_alarm": sum(1 for r in controls if r["false_alarms"] > 0),
        "per_type": per_type,
    }


def evaluate(scenarios: list[Scenario], config: Config | None = None) -> dict:
    monitor = make_monitor(config)
    rows = [evaluate_scenario(sc, monitor) for sc in scenarios]
    return {"config": monitor.config.to_dict(), "summary": summarise(rows), "scenarios": rows}
