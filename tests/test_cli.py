import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "driftwatch", *args], cwd=ROOT,
                          capture_output=True, text=True)


def test_check_reports_alert_and_writes_html(tmp_path):
    out = tmp_path / "r.html"
    p = run("check", "data/reference.csv", "data/current.csv", "--score", "score",
            "--target", "defaulted", "--html", str(out), "--fail-on-alert")
    assert p.returncode == 2, p.stderr
    assert "income" in p.stdout and "Accuracy on these rows" in p.stdout
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>") and "income" in html


def test_check_on_clean_data_passes(tmp_path):
    import pandas as pd
    ref = pd.read_csv(ROOT / "data" / "reference.csv")
    ref.sample(800, random_state=1).to_csv(tmp_path / "cur.csv", index=False)
    p = run("check", "data/reference.csv", str(tmp_path / "cur.csv"), "--score", "score",
            "--target", "defaulted", "--fail-on-alert")
    assert p.returncode == 0, p.stdout + p.stderr


def test_stream_command(tmp_path):
    js = tmp_path / "t.json"
    p = run("stream", "data/reference.csv", "data/stream.csv", "--batch-col", "day",
            "--score", "score", "--target", "defaulted", "--json", str(js))
    assert p.returncode == 0, p.stderr
    timeline = json.loads(js.read_text())
    assert len(timeline) == 45
    first = {}
    for r in timeline:
        for k in r["raised"]:
            first.setdefault(k, r["batch"])
    assert first == json.loads((ROOT / "docs" / "demo_events.json").read_text())
