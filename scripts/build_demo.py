"""Build the live demo page (index.html) and docs/sample_report.txt from the sample data."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from driftwatch.monitor import DriftMonitor  # noqa: E402
from driftwatch.report import html_dashboard, text_report  # noqa: E402
from driftwatch.simulate import CATEGORICAL, NUMERIC, SCORE, TARGET  # noqa: E402
from driftwatch.stream import run_stream  # noqa: E402

REPO = "https://github.com/Harigovindbn/driftwatch"


def build():
    ref = pd.read_csv(ROOT / "data" / "reference.csv")
    stream = pd.read_csv(ROOT / "data" / "stream.csv")
    days = list(dict.fromkeys(stream["day"]))
    batches = [stream[stream["day"] == d].reset_index(drop=True) for d in days]
    monitor = DriftMonitor(ref, NUMERIC, list(CATEGORICAL), score=SCORE, target=TARGET)
    timeline = run_stream(monitor, batches, label_lag=7, batch_names=days)
    title = "DriftWatch: loan-default model, 45 days in production"
    text = text_report(timeline, title)
    intro = ('<div class="intro"><b>Live sample report.</b> A loan-default model scored 500 '
             'synthetic applications a day for 45 days. Two problems were planted: incomes '
             'start drifting upward on 2026-11-21, and an economic downturn changes who '
             'defaults from 2026-12-01 (labels arrive 7 days late). This page is the dashboard '
             f'DriftWatch generated. Code, tests and evaluation: <a href="{REPO}">{REPO}</a></div>')
    footer = (f'<a href="{REPO}">Source on GitHub</a> · Built by Harigovind B Nair with Claude. ')
    page = html_dashboard(timeline, monitor, batches[-1], title, intro_html=intro, text=text,
                          footer_html=footer)
    (ROOT / "index.html").write_text(page, encoding="utf-8")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "sample_report.txt").write_text(text, encoding="utf-8")
    first = {}
    for r in timeline:
        for k in r["raised"]:
            first.setdefault(k, r["batch"])
    (ROOT / "docs" / "demo_events.json").write_text(json.dumps(first, indent=1))
    print("index.html + docs/sample_report.txt written; first alerts:", first)


if __name__ == "__main__":
    build()
