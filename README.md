# DriftWatch

**Watches a machine-learning model after it goes live: spots when incoming data stops looking like the training data, when the model's scores shift, and when accuracy decays once real outcomes arrive, and explains each problem in plain English.**

[![CI](https://github.com/Harigovindbn/driftwatch/actions/workflows/ci.yml/badge.svg)](https://github.com/Harigovindbn/driftwatch/actions/workflows/ci.yml)

**Live demo (a dashboard DriftWatch generated for a sample loan-default model):** https://harigovindbn.github.io/driftwatch/

![DriftWatch dashboard: status per day, PSI per input with an income drift alert on 24 Nov, and accuracy falling from 76% to 66% after a planted downturn](docs/screenshot.png)

## The problem

A model is trained on last year's data and then used on this year's customers. Prices rise, a partner changes a form, a pipeline starts sending incomes in thousands instead of dirhams, the economy turns. The model keeps answering confidently while getting worse, and nobody notices until a business number goes wrong.

- A study in *Scientific Reports* trained four standard model types on 32 datasets from healthcare, transport, finance and weather, and found **temporal quality degradation in 91% of the 128 model-dataset pairs** [1].
- In a survey of 945 data scientists and ML engineers, **26.2% said it takes them a week or more to detect and fix a model problem**, and **84.3%** said the time it takes to detect and diagnose problems is an issue at least some of the time [2].

Commercial ML-observability platforms solve this, but they are another subscription and another system to integrate. A small team needs something it can run on two CSV files today and understand line by line.

## What it does

For every batch of live data (for example, one day of loan applications) DriftWatch checks:

| Signal | How | Alert when |
| --- | --- | --- |
| Each numeric input | **PSI** over the reference deciles + two-sample **KS test** | PSI ≥ 0.2, or KS p < 0.001 **and** KS gap ≥ 0.10 |
| Each categorical input | PSI + **chi-square test**, unseen-category check | PSI ≥ 0.2, or chi² p < 0.001 **and** ≥ 6% of rows changed category; or ≥ 2% of rows have a value never seen in training |
| Empty values (any column) | two-proportion z-test | +5 percentage points **and** p < 0.001 |
| Model score | PSI of the prediction distribution | PSI ≥ 0.2 |
| Accuracy (when labels arrive) | rolling accuracy over the latest 3 labelled batches vs. accuracy at approval | ≥ 4 points lower **and** ≥ 3 standard errors below |

Two rules make it usable in practice:

- **"Significant and big enough."** With large batches a test will call trivial differences significant. Every statistical test is paired with a minimum effect size.
- **Persistence.** An input or score must alert **two batches in a row** before an alert is raised. On the dev scenarios this removed all 6 false alarms for the cost of one batch of delay (table below).

It also respects **label delay**: true outcomes arrive late (with a 7-day delay, day 10's accuracy can only be checked on day 17), so the accuracy check only uses batches whose labels exist.

The output is a **plain-language report** (what changed, since when, what to do) and a self-contained **HTML dashboard** (status per batch, PSI per input over time, accuracy over time, a signal-by-signal table, and reference-vs-latest distributions). Sample text report: [docs/sample_report.txt](docs/sample_report.txt).

## How to use it

```bash
git clone https://github.com/Harigovindbn/driftwatch && cd driftwatch
pip install -r requirements.txt          # numpy, pandas (+ pytest for the tests)

# One comparison: the data the model was approved on vs. last week's data
python -m driftwatch check data/reference.csv data/current.csv \
    --score score --target defaulted --html report.html

# Many batches (one per day): adds persistence, label delay and the time charts
python -m driftwatch stream data/reference.csv data/stream.csv --batch-col day \
    --score score --target defaulted --label-lag 7 --html dashboard.html
```

Use your own CSV or Excel files: numeric and text columns are detected automatically (override with `--numeric`, `--categorical`, `--ignore`). `--score` and `--target` are optional: without labels DriftWatch still checks inputs and scores. Add `--fail-on-alert` to get exit code 2 on an alert (useful in a scheduled job), `--json` for the full result, and `--config thresholds.json` to change any threshold.

In Python:

```python
from driftwatch.monitor import DriftMonitor
monitor = DriftMonitor(reference_df, numeric=["age", "income"], categorical=["region"],
                       score="score", target="defaulted")
result = monitor.check(todays_df)          # status, PSI/KS/chi² per column, reasons
```

## How accurate is it?

Detection was measured on **simulated drift scenarios with a known start batch**. A synthetic loan-default world (5 numeric and 2 categorical inputs, a logistic-regression model with 76.0% accuracy and AUC 0.789 at approval) produces daily batches; drift is switched on at an exact batch. Control scenarios with no drift count false alarms.

- **Dev set** (38 scenarios: 28 drifts across 6 types, 10 controls): what the thresholds were tuned on.
- **Held-out set** (39 scenarios: 23 drifts, 16 controls): written **after** the code and thresholds were frozen (SHA-256 hashes in [`eval/FROZEN.json`](eval/FROZEN.json)), with new seeds, smaller and borderline drifts, slower gradual drifts, batch sizes of 250 and 1,000, label delays of 3 and 14, 90-batch streams, and a drift type dev never had (part of a column sent in different units). **Run once**; the result is in [`eval/holdout_first_run.json`](eval/holdout_first_run.json) and nothing was tuned afterwards.

Delay = batches from the true drift start to the first raised alert (0 = the same batch). With persistence 2 the fastest possible delay for input drift is 1.

**Overall**

| Set | Drifts detected | Right column named | Median delay | 90th-percentile delay | False alarms (clean batches) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dev | 28 / 28 | 28 / 28 | 1 batch | 7 batches | 0 (1,380) |
| **Held-out (first run)** | **22 / 23 (95.7%)** | **22 / 22** | **1.5 batches** | **12 batches** | **0 (1,694)** |

**Held-out, per drift type**

| Type | Detected | Median delay | Max delay |
| --- | ---: | ---: | ---: |
| Mean shift (incl. small 0.2-std and slow 30-batch ramps) | 7 / 7 | 3 | 14 |
| Spread change | 2 / 2 | 1 | 1 |
| Unit change (new to held-out) | 3 / 3 | 1 | 3 |
| Category mix shift | 2 / 3 | 1.5 | 2 |
| New unseen category | 2 / 2 | 5 | 9 |
| Missing-value spike | 3 / 3 | 1 | 2 |
| Concept drift (labels only) | 3 / 3 | 12 | 15 |

**Choosing persistence (dev set)**

| Persistence | Detected | Median delay | 90th pct delay | False-alarm episodes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 28 / 28 | 0 | 3 | 6 (in 3 of 10 controls) |
| **2 (chosen)** | 28 / 28 | 1 | 7 | 0 |
| 3 | 28 / 28 | 2 | 7 | 0 |

**Known misses and slow cases on the held-out set (honest list)**

- **Missed: a 10% shift of rows into "Dubai"** (Dubai 40% → about 46%). Only about 6% of rows change category, which sits exactly at the 6% minimum-effect threshold, so it never alerted.
- **Slow: concept drift is only visible through labels.** Delays of 12, 15 and 4 batches include label delays of 7, 14 and 3, so DriftWatch alerted 5, 1 and 1 batches after the first affected labels arrived. The mild case (strength 0.4) took the longest after its labels arrived.
- **Slow: gradual drift.** An age shift that grows over 30 batches was flagged after 14 batches (about half its full size); a loan-amount ramp after 8.
- **Slow: a rare unseen category** ("Umm Al Quwain" in 2% of rows, right at the 2% threshold) took 9 batches, because random batches fell just below the threshold.
- Small 0.2-std mean shifts took 1-3 batches; dev had nothing that small.

The dev-to-held-out gap is real but small in detection (100% → 95.7%) and larger in delay (p90 7 → 12): borderline and slow drifts are where any threshold-based monitor struggles. Zero false alarms is on synthetic data whose clean batches really come from the training distribution; real data has seasonality and will produce more (see Limitations).

Reproduce every number:

```bash
python scripts/make_dev_scenarios.py && python scripts/run_dev.py --tradeoff
python -m driftwatch eval eval/holdout_scenarios.json   # same summary as holdout_first_run.json
python -m pytest -q                                     # includes checks that the stored numbers reproduce
```

## Limitations

- **Synthetic evaluation only.** Real data has weekly and seasonal patterns that a fixed reference will flag as drift. In production, compare against a matching period or refresh the reference after each retrain.
- **Univariate checks.** Each column is tested on its own. A change in the relationship between two inputs (with each one unchanged) is only caught through the score or accuracy.
- **Binary classification only** for the accuracy check (score + 0/1 label). Regression metrics are not implemented.
- **Drift is not always harm.** An alert says the data changed, not that the model is wrong; the accuracy check is the one that measures harm, and it needs labels.
- **Thresholds are rules of thumb** (PSI 0.1 / 0.2 is common industry practice) tuned on one synthetic world; tune them for your data with `--config`.
- No alert delivery (email/Slack) or database built in: it is a library + CLI meant to run in a scheduled job.

## Project layout

```
driftwatch/
  stats.py       PSI, KS test, chi-square, two-proportion z-test, AUC (numpy only)
  monitor.py     DriftMonitor: per-column checks, score drift, accuracy check, reasons
  stream.py      runs batches in order: persistence + label delay
  report.py      plain-language report + self-contained HTML dashboard
  simulate.py    synthetic loan-default world and drift injectors
  model.py       small logistic-regression model used as the "deployed" model
  evaluate.py    detection rate, delay, right-signal, false alarms
  __main__.py    CLI: check, stream, eval
scripts/
  make_data.py           sample data in data/
  make_dev_scenarios.py  dev scenarios        run_dev.py          dev results + persistence table
  freeze.py              writes eval/FROZEN.json
  make_holdout.py        held-out scenarios   run_holdout_once.py refuses to run twice or after code changes
  build_demo.py          index.html (live demo) + docs/sample_report.txt
data/            reference.csv, stream.csv (45 days x 500 rows), current.csv (last 7 days)
eval/            scenarios, FROZEN.json, dev_results.json, holdout_first_run.json
tests/           34 pytest tests
index.html       the live demo dashboard (GitHub Pages)
```

## How this was built

I designed and directed this project and built it with Claude (Anthropic's AI assistant) as a coding partner. Every number above comes from the code and data in this repository and can be reproduced with the tests.

Harigovind B Nair · [LinkedIn](https://www.linkedin.com/in/harigovind-balan-nair-7b99b0373)

## Sources

1. Vela, D. et al. "Temporal quality degradation in AI models." *Scientific Reports* 12, 11654 (2022). https://pmc.ncbi.nlm.nih.gov/articles/PMC9270447
2. Arize AI. "The Industry is Ready for Machine Learning Observability at Scale" (survey of 945 data scientists and ML engineers, Nov-Dec 2021). https://arize.com/wp-content/uploads/2022/02/The-Industry-is-Ready-for-Machine-Learning-Observability-at-Scale-Final.pdf

## License

MIT
