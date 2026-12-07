"""Command line interface.

  python -m driftwatch check  REFERENCE CURRENT  [options]   one comparison
  python -m driftwatch stream REFERENCE STREAM --batch-col day [options]
  python -m driftwatch eval   eval/dev_scenarios.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .monitor import Config, DriftMonitor
from .report import html_dashboard, text_report
from .stream import run_stream


def read_table(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def infer_columns(df: pd.DataFrame, exclude: set[str]) -> tuple[list[str], list[str]]:
    numeric, categorical = [], []
    for c in df.columns:
        if c in exclude:
            continue
        (numeric if pd.api.types.is_numeric_dtype(df[c]) else categorical).append(c)
    return numeric, categorical


def build_monitor(ref: pd.DataFrame, args) -> DriftMonitor:
    exclude = {x for x in (args.score, args.target, getattr(args, "batch_col", None)) if x}
    exclude |= set(args.ignore.split(",")) if args.ignore else set()
    num, cat = infer_columns(ref, exclude)
    if args.numeric:
        num = args.numeric.split(",")
    if args.categorical:
        cat = args.categorical.split(",")
    config = Config.from_dict(json.loads(Path(args.config).read_text())) if args.config else None
    score = args.score if args.score and args.score in ref else None
    target = args.target if args.target and args.target in ref else None
    return DriftMonitor(ref, num, cat, score=score, target=target,
                        threshold=args.threshold, config=config)


def _common(p):
    p.add_argument("reference", help="CSV/Excel the model was trained or approved on")
    p.add_argument("--score", default=None, help="column with the model's score/probability")
    p.add_argument("--target", default=None, help="column with the true label (0/1), if known")
    p.add_argument("--threshold", type=float, default=0.5, help="score cut-off for class 1")
    p.add_argument("--numeric", help="comma-separated numeric columns (default: inferred)")
    p.add_argument("--categorical", help="comma-separated categorical columns (default: inferred)")
    p.add_argument("--ignore", help="comma-separated columns to skip (ids, timestamps)")
    p.add_argument("--config", help="JSON file overriding thresholds")
    p.add_argument("--html", help="write an HTML dashboard here")
    p.add_argument("--json", help="write the full result as JSON here")
    p.add_argument("--fail-on-alert", action="store_true", help="exit with code 2 on alert")


def _finish(timeline, monitor, last_df, args, title):
    text = text_report(timeline, title)
    print(text)
    if args.html:
        Path(args.html).write_text(html_dashboard(timeline, monitor, last_df, title, text=text),
                                   encoding="utf-8")
        print(f"HTML dashboard: {args.html}")
    if args.json:
        Path(args.json).write_text(json.dumps(timeline, indent=1, default=str))
    if args.fail_on_alert and timeline[-1]["status"] == "alert":
        sys.exit(2)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="driftwatch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="compare one batch of live data with the reference")
    _common(c)
    c.add_argument("current", help="CSV/Excel of recent live data")
    s = sub.add_parser("stream", help="check a file of many batches (e.g. one per day)")
    _common(s)
    s.add_argument("stream", help="CSV/Excel with all batches and a batch column")
    s.add_argument("--batch-col", required=True, help="column that names the batch (e.g. day)")
    s.add_argument("--label-lag", type=int, default=7,
                   help="batches before labels are available (default 7)")
    e = sub.add_parser("eval", help="score the monitor on simulated scenarios")
    e.add_argument("scenarios", help="scenario JSON (eval/dev_scenarios.json)")
    args = ap.parse_args(argv)

    if args.cmd == "eval":
        from .evaluate import evaluate
        from .simulate import Scenario
        scs = [Scenario.from_dict(d) for d in json.loads(Path(args.scenarios).read_text())]
        print(json.dumps(evaluate(scs)["summary"], indent=1))
        return

    ref = read_table(args.reference)
    monitor = build_monitor(ref, args)
    if args.cmd == "check":
        cur = read_table(args.current)
        # in a single check, labels in the current file are used straight away
        timeline = run_stream(monitor, [cur], label_lag=0, batch_names=[Path(args.current).stem])
        timeline[-1]["raised"] = [s["feature"] for s in
                                  timeline[-1]["check"]["features"] +
                                  ([timeline[-1]["check"]["prediction"]]
                                   if timeline[-1]["check"]["prediction"] else [])
                                  if s["status"] == "alert"] + (
            ["performance"] if timeline[-1]["performance"]
            and timeline[-1]["performance"]["status"] == "alert" else [])
        timeline[-1]["status"] = "alert" if timeline[-1]["raised"] else timeline[-1]["status"]
        _finish(timeline, monitor, cur, args, "DriftWatch check")
    else:
        df = read_table(args.stream)
        names = list(dict.fromkeys(df[args.batch_col].tolist()))
        batches = [df[df[args.batch_col] == b].reset_index(drop=True) for b in names]
        timeline = run_stream(monitor, batches, label_lag=args.label_lag,
                              batch_names=[str(n) for n in names])
        _finish(timeline, monitor, batches[-1], args, "DriftWatch stream report")


if __name__ == "__main__":
    main()
