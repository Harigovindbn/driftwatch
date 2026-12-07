"""Plain-language text report and a self-contained HTML dashboard."""
from __future__ import annotations

import html
import math

ADVICE = {
    "input": "Check whether the data source changed (new form, new units, a new partner) or "
             "whether the customers really changed. If the change is real, retrain on recent data.",
    "missing": "A sudden jump in empty values is usually a data-pipeline bug. Check the "
               "upstream source before touching the model.",
    "unseen": "The model has never seen this value and treats it like the default category. "
              "Map it to a known value or retrain with examples of it.",
    "prediction": "The model's scores moved. Check whether approvals/rejections changed "
                  "for the business before acting.",
    "performance": "The model is less accurate on recent outcomes. Retrain on recent labelled "
                   "data and review the decision threshold.",
}

COLORS = {"ok": "#1a7f37", "warn": "#b7791f", "alert": "#c53030"}
SERIES = ["#2563eb", "#d97706", "#059669", "#db2777", "#7c3aed", "#0891b2", "#65a30d",
          "#dc2626", "#475569"]


def _esc(x) -> str:
    return html.escape(str(x))


def _signals(check: dict) -> list[dict]:
    return list(check["features"]) + ([check["prediction"]] if check.get("prediction") else [])


def _kind_of(sig: dict) -> str:
    if sig.get("kind") == "prediction":
        return "prediction"
    if sig.get("unseen_share", 0) and any("never seen" in r for r in sig["reasons"]):
        return "unseen"
    if sig.get("missing_alert"):
        return "missing"
    return "input"


# ---------------------------------------------------------------- text report
def text_report(timeline: list[dict], title: str = "DriftWatch report") -> str:
    last = timeline[-1]
    raised_first = {}
    for row in timeline:
        for key in row["raised"]:
            raised_first.setdefault(key, row["batch"])
    single = len(timeline) == 1
    lines = [title, "=" * len(title), ""]
    if single:
        lines.append(f"Rows checked: {last['check']['n_rows']} (file: {last['batch']})")
    else:
        lines.append(f"Batches checked: {len(timeline)} (latest: {last['batch']}, "
                     f"{last['check']['n_rows']} rows)")
    status = last["status"].upper()
    problems = [s for s in _signals(last["check"]) if s["status"] == "alert"
                and s["feature"] in last["raised"]]
    perf = last.get("performance")
    if perf and "performance" in last["raised"]:
        problems.append({"feature": "performance", "reasons": perf["reasons"],
                         "kind": "performance"})
    lines.append(f"Overall status now: {status}"
                 + (f" ({len(problems)} problem{'s' if len(problems) != 1 else ''} "
                    f"need attention)" if problems else ""))
    lines.append("")
    if problems:
        lines.append("What needs attention")
        for i, p in enumerate(problems, 1):
            kind = "performance" if p["feature"] == "performance" else _kind_of(p)
            since = raised_first.get(p["feature"])
            lines.append(f"{i}. {p['feature']}: " + " ".join(p["reasons"])
                         + (f" First raised at batch {since}." if since is not None and not single
                            else ""))
            lines.append(f"   What to do: {ADVICE[kind]}")
        lines.append("")
    watch = [s for s in _signals(last["check"]) if s["status"] in ("warn", "alert")
             and s["feature"] not in last["raised"]]
    if perf and perf["status"] == "warn":
        watch.append({"feature": "performance", "reasons": perf["reasons"]})
    if watch:
        lines.append("Keep an eye on")
        for s in watch:
            lines.append(f"- {s['feature']}: " + " ".join(s["reasons"] or ["borderline."]))
        lines.append("")
    if perf and single:
        lines.append(f"Accuracy on these rows: {perf['accuracy']:.1%} "
                     f"(at approval: {perf['baseline_accuracy']:.1%}); AUC {perf['auc']:.3f} "
                     f"(at approval: {perf['baseline_auc']:.3f}).")
    elif perf:
        lines.append(f"Accuracy on labelled batches {perf['labelled_batches'][0]} to "
                     f"{perf['labelled_batches'][-1]}: {perf['accuracy']:.1%} "
                     f"(at approval: {perf['baseline_accuracy']:.1%}); AUC {perf['auc']:.3f} "
                     f"(at approval: {perf['baseline_auc']:.3f}).")
    else:
        lines.append("Accuracy: no labelled data yet for this period.")
    if not problems and not watch:
        lines.append("All inputs and the model's scores look like the reference data.")
    events = [(b, k) for k, b in raised_first.items()]
    if events and not single:
        lines.append("")
        lines.append("Timeline of alerts")
        for b, k in sorted(events, key=lambda e: [r["batch"] for r in timeline].index(e[0])):
            lines.append(f"- batch {b}: {k} alert raised")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- svg helpers
def _line_chart(series: dict[str, list[float | None]], xlabels: list, height=230,
                hlines: list[tuple[float, str, str]] = (), ymin=None, ymax=None,
                yfmt="{:.2f}", markers: list[tuple[int, str]] = ()) -> str:
    w, h = 760, height
    left, right, top, bottom = 48, 14, 12, 28
    vals = [v for s in series.values() for v in s if v is not None and not math.isnan(v)]
    vals += [y for y, _, _ in hlines]
    lo = min(vals) if ymin is None else ymin
    hi = max(vals) if ymax is None else ymax
    if hi - lo < 1e-9:
        hi = lo + 1
    n = len(xlabels)

    def X(i):
        return left + (w - left - right) * (i / max(1, n - 1))

    def Y(v):
        return top + (h - top - bottom) * (1 - (v - lo) / (hi - lo))

    parts = [f'<div class="chartwrap"><svg viewBox="0 0 {w} {h}" class="chart" role="img">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        parts.append(f'<line x1="{left}" x2="{w - right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" '
                     f'class="grid"/><text x="{left - 6}" y="{Y(v) + 4:.1f}" '
                     f'class="ylab">{yfmt.format(v)}</text>')
    step = max(1, n // 9)
    for i in range(0, n, step):
        parts.append(f'<text x="{X(i):.1f}" y="{h - 8}" class="xlab">{_esc(xlabels[i])}</text>')
    for i, label in markers:
        parts.append(f'<line x1="{X(i):.1f}" x2="{X(i):.1f}" y1="{top}" y2="{h - bottom}" '
                     f'class="marker"/><text x="{X(i) + 4:.1f}" y="{top + 11}" '
                     f'class="mlab">{_esc(label)}</text>')
    for y, label, color in hlines:
        parts.append(f'<line x1="{left}" x2="{w - right}" y1="{Y(y):.1f}" y2="{Y(y):.1f}" '
                     f'stroke="{color}" stroke-dasharray="5 4" stroke-width="1.2"/>'
                     f'<text x="{w - right - 4}" y="{Y(y) - 4:.1f}" class="hlab" '
                     f'fill="{color}">{_esc(label)}</text>')
    for j, (name, s) in enumerate(series.items()):
        color = SERIES[j % len(SERIES)]
        pts, seg = [], []
        for i, v in enumerate(s):
            if v is None or math.isnan(v):
                if len(seg) > 1:
                    pts.append(seg)
                seg = []
            else:
                seg.append(f"{X(i):.1f},{Y(min(max(v, lo), hi)):.1f}")
        if len(seg) > 1:
            pts.append(seg)
        for sg in pts:
            parts.append(f'<polyline points="{" ".join(sg)}" fill="none" stroke="{color}" '
                         f'stroke-width="2"><title>{_esc(name)}</title></polyline>')
    parts.append("</svg></div>")
    legend = "".join(f'<span class="key"><i style="background:{SERIES[j % len(SERIES)]}">'
                     f'</i>{_esc(name)}</span>' for j, name in enumerate(series))
    return "".join(parts) + f'<div class="legend">{legend}</div>'


def _timeline_strip(timeline: list[dict]) -> str:
    cells = []
    for row in timeline:
        tip = f"{row['batch']}: {row['status']}"
        if row["raised"]:
            tip += " (" + ", ".join(row["raised"]) + ")"
        cells.append(f'<span class="cell {row["status"]}" title="{_esc(tip)}"></span>')
    n = len(timeline)
    labels = (f'<div class="striplabels"><span>{_esc(timeline[0]["batch"])}</span>'
              f'<span>{_esc(timeline[n // 2]["batch"])}</span>'
              f'<span>{_esc(timeline[-1]["batch"])}</span></div>')
    return f'<div class="strip" style="--n:{n}">{"".join(cells)}</div>{labels}'


def _fmt_p(p):
    if p is None:
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _signal_table(last: dict) -> str:
    rows = []
    for s in _signals(last["check"]):
        if s["kind"] == "numeric":
            test = f"KS {s['ks_stat']:.2f} (p {_fmt_p(s['ks_p'])})"
        elif s["kind"] == "categorical":
            test = f"chi² p {_fmt_p(s.get('chi2_p'))}"
            if s.get("unseen_share"):
                test += f", unseen {s['unseen_share']:.0%}"
        else:
            test = f"mean {s['mean_ref']:.2f} → {s['mean_cur']:.2f}"
        miss = (f"{s['missing_ref']:.0%} → {s['missing_cur']:.0%}"
                if "missing_cur" in s else "-")
        status = s["status"]
        if s["feature"] in last["raised"]:
            label = "ALERT"
        elif status == "alert":
            label = "alert (1st batch)"
        else:
            label = status
        reason = " ".join(s["reasons"]) or "Looks like the reference data."
        rows.append(f'<tr><td class="name">{_esc(s["feature"])}</td>'
                    f'<td>{_esc(s["kind"])}</td><td class="num">{s["psi"]:.3f}</td>'
                    f'<td>{test}</td><td>{miss}</td>'
                    f'<td><span class="pill {status}">{_esc(label)}</span></td>'
                    f'<td class="why">{_esc(reason)}</td></tr>')
    perf = last.get("performance")
    if perf:
        status = perf["status"]
        label = "ALERT" if "performance" in last["raised"] else status
        rows.append(f'<tr><td class="name">accuracy</td><td>labels</td><td class="num">-</td>'
                    f'<td>{perf["accuracy"]:.1%} vs {perf["baseline_accuracy"]:.1%}</td>'
                    f'<td>n={perf["n_labelled"]}</td>'
                    f'<td><span class="pill {status}">{_esc(label)}</span></td>'
                    f'<td class="why">{_esc(" ".join(perf["reasons"]) or "In line with approval.")}'
                    f'</td></tr>')
    return ('<div class="tablewrap"><table><thead><tr><th>Signal</th><th>Type</th><th>PSI</th>'
            '<th>Test</th><th>Empty values</th><th>Status</th><th>What it means</th></tr>'
            f'</thead><tbody>{"".join(rows)}</tbody></table></div>')


def _bars(monitor, last_batch_df) -> str:
    """Small multiples: reference vs latest shares per bin / category."""
    import numpy as np
    from . import stats
    cards = []
    for f in monitor.numeric + monitor.categorical:
        r = monitor.ref[f]
        if f in monitor.numeric:
            ref_sh = r["shares"]
            cur_sh = stats.bin_shares(last_batch_df[f].astype(float).to_numpy(), r["edges"])
            labels = [f"bin {i + 1}" for i in range(len(ref_sh))]
            sub = "share of rows in each reference decile"
        else:
            vals = last_batch_df[f].dropna().astype(str).tolist()
            ref_sh = r["shares"]
            cur_sh = stats.category_shares(vals, r["categories"])
            labels = r["categories"] + ["(unseen)"]
            sub = "share of rows per category"
        top = max(float(np.max(ref_sh)), float(np.max(cur_sh)), 0.01)
        w, h, pad = 300, 120, 4
        k = len(ref_sh)
        bw = (w - pad * 2) / k
        rects = []
        for i in range(k):
            x = pad + i * bw
            rh = (h - 18) * ref_sh[i] / top
            ch = (h - 18) * cur_sh[i] / top
            rects.append(f'<rect x="{x + 1:.1f}" y="{h - 14 - rh:.1f}" width="{bw / 2 - 1:.1f}" '
                         f'height="{rh:.1f}" class="refbar"><title>{_esc(labels[i])}: '
                         f'reference {ref_sh[i]:.1%}</title></rect>'
                         f'<rect x="{x + bw / 2:.1f}" y="{h - 14 - ch:.1f}" '
                         f'width="{bw / 2 - 1:.1f}" height="{ch:.1f}" class="curbar">'
                         f'<title>{_esc(labels[i])}: latest {cur_sh[i]:.1%}</title></rect>')
            if f in monitor.categorical:
                short = labels[i][:6]
                rects.append(f'<text x="{x + bw / 2:.1f}" y="{h - 3}" class="blab">'
                             f'{_esc(short)}</text>')
        cards.append(f'<div class="mini"><div class="mini-h">{_esc(f)}</div>'
                     f'<div class="mini-s">{sub}</div>'
                     f'<svg viewBox="0 0 {w} {h}">{"".join(rects)}</svg></div>')
    return ('<div class="legend"><span class="key"><i class="refkey"></i>reference</span>'
            '<span class="key"><i class="curkey"></i>latest batch</span></div>'
            f'<div class="minis">{"".join(cards)}</div>')


CSS = """
:root{--bg:#f7f8fa;--card:#fff;--ink:#1f2933;--muted:#5f6b7a;--line:#e3e7ed;--accent:#2563eb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:20px 16px 48px}
header h1{font-size:26px;margin:0 0 2px}header p{margin:0;color:var(--muted)}
.intro{background:#eef4ff;border:1px solid #cfe0ff;border-radius:10px;padding:10px 14px;
margin:14px 0;font-size:14px}.intro a{color:var(--accent)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;
margin:14px 0}.card h2{font-size:17px;margin:0 0 4px}.card .sub{color:var(--muted);font-size:13px;
margin:0 0 10px}
.banner{display:flex;gap:14px;align-items:flex-start}.badge{font-weight:700;color:#fff;
border-radius:8px;padding:6px 12px;font-size:15px;white-space:nowrap}
.badge.ok{background:#1a7f37}.badge.warn{background:#b7791f}.badge.alert{background:#c53030}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:14px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.stat b{display:block;font-size:22px}.stat span{color:var(--muted);font-size:13px}
pre.report{white-space:pre-wrap;font:13px/1.5 ui-monospace,Consolas,monospace;background:#fafbfc;
border:1px solid var(--line);border-radius:8px;padding:12px;margin:0;max-height:420px;overflow:auto}
.strip{display:grid;grid-template-columns:repeat(var(--n),1fr);gap:2px}
.cell{height:26px;border-radius:3px}.cell.ok{background:#b7e4c3}.cell.warn{background:#f6d58e}
.cell.alert{background:#e88a8a}.striplabels{display:flex;justify-content:space-between;
color:var(--muted);font-size:12px;margin-top:4px}
.chartwrap{overflow-x:auto}.chart{width:100%;min-width:560px;height:auto;display:block}.grid{stroke:#eef1f5}.ylab{font-size:11px;
fill:#6b7785;text-anchor:end}.xlab{font-size:11px;fill:#6b7785;text-anchor:middle}
.hlab{font-size:11px;text-anchor:end}.marker{stroke:#9aa5b1;stroke-dasharray:2 3}
.mlab{font-size:11px;fill:#5f6b7a}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:13px;color:var(--muted);margin-top:6px}
.key i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;
vertical-align:-1px}.refkey{background:#c3cad3}.curkey{background:#2563eb}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:720px;font-size:13.5px}
th,td{border-bottom:1px solid var(--line);padding:7px 8px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12.5px}td.num{text-align:right;
font-variant-numeric:tabular-nums}td.name{font-weight:600}td.why{min-width:240px}
.pill{border-radius:999px;padding:1px 8px;font-size:12px;font-weight:600;white-space:nowrap}
.pill.ok{background:#e6f4ea;color:#1a7f37}.pill.warn{background:#fdf3dc;color:#8a5a00}
.pill.alert{background:#fde8e8;color:#b42318}
.minis{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:10px}
.mini{border:1px solid var(--line);border-radius:8px;padding:8px}.mini-h{font-weight:600}
.mini-s{font-size:11.5px;color:var(--muted)}.mini svg{width:100%;height:auto}
.refbar{fill:#c3cad3}.curbar{fill:#2563eb}.blab{font-size:10px;fill:#6b7785;text-anchor:middle}
.help{font-size:13.5px;color:var(--muted)}.help b{color:var(--ink)}
footer{color:var(--muted);font-size:13px;margin-top:22px}footer a{color:var(--accent)}
@media (max-width:640px){.stats{grid-template-columns:repeat(2,1fr)}header h1{font-size:22px}
.banner{flex-direction:column;gap:8px}}
"""


def html_dashboard(timeline: list[dict], monitor, last_batch_df, title="DriftWatch report",
                   intro_html: str = "", text: str | None = None,
                   footer_html: str = "") -> str:
    last = timeline[-1]
    text = text or text_report(timeline, title)
    xl = [r["batch"] for r in timeline]
    n_alert = sum(1 for r in timeline if r["status"] == "alert")
    first = {}
    for r in timeline:
        for k in r["raised"]:
            first.setdefault(k, r["index"])
    perf = last.get("performance")
    acc_str = f"{perf['accuracy']:.0%}" if perf else "n/a"
    stats_html = (
        f'<div class="stats"><div class="stat"><b>{len(timeline)}</b><span>batches checked'
        f'</span></div><div class="stat"><b>{n_alert}</b><span>batches in alert</span></div>'
        f'<div class="stat"><b>{len(first)}</b><span>signals that raised an alert</span></div>'
        f'<div class="stat"><b>{acc_str}</b>'
        f'<span>latest accuracy (approval {monitor.baseline_accuracy:.0%})</span></div></div>'
        if monitor.baseline_accuracy is not None else "")
    sections = [f'<div class="card banner"><span class="badge {last["status"]}">'
                f'{last["status"].upper()}</span><div style="flex:1;min-width:0">'
                f'<h2>Plain-language report</h2><pre class="report">{_esc(text)}</pre>'
                f'</div></div>']
    if len(timeline) > 1:
        markers = [(i, k) for k, i in sorted(first.items(), key=lambda kv: kv[1])]
        sections.append('<div class="card"><h2>Status by batch</h2><p class="sub">Green = ok, '
                        'amber = watch, red = alert raised (an input or score must alert two '
                        'batches in a row; hover a cell for details).</p>'
                        f'{_timeline_strip(timeline)}</div>')
        psi = {f: [next(s["psi"] for s in _signals(r["check"]) if s["feature"] == f)
                   for r in timeline] for f in monitor.numeric + monitor.categorical}
        if monitor.score:
            psi[f"{monitor.score} (model output)"] = [r["check"]["prediction"]["psi"]
                                                      for r in timeline]
        sections.append('<div class="card"><h2>Drift per input (PSI)</h2><p class="sub">'
                        'Population Stability Index of each batch against the reference data. '
                        'Below 0.1 = stable, 0.1-0.2 = watch, above 0.2 = significant shift. '
                        'Vertical lines mark when an input alert was first raised.</p>'
                        + _line_chart(psi, xl, hlines=[(0.1, "watch 0.1", "#b7791f"),
                                                       (0.2, "alert 0.2", "#c53030")],
                                      ymin=0, markers=[m for m in markers if m[1] != 'performance'][:4])
                        + '</div>')
        if monitor.baseline_accuracy is not None:
            acc = [r["performance"]["accuracy"] if r["performance"] else None for r in timeline]
            sections.append('<div class="card"><h2>Accuracy once labels arrive</h2>'
                            '<p class="sub">Accuracy over the latest labelled batches. Labels '
                            'arrive late, so this line starts after the label delay.</p>'
                            + _line_chart({"accuracy (rolling)": acc}, xl,
                                          hlines=[(monitor.baseline_accuracy,
                                                   f"at approval {monitor.baseline_accuracy:.0%}",
                                                   "#1a7f37"),
                                                  (monitor.baseline_accuracy
                                                   - monitor.config.perf_min_drop,
                                                   "alert zone below", "#c53030")],
                                          yfmt="{:.0%}",
                                          markers=[m for m in markers
                                                   if m[1] == "performance"]) + '</div>')
    sections.append('<div class="card"><h2>Latest batch, signal by signal</h2>'
                    f'<p class="sub">Batch {_esc(last["batch"])}, {last["check"]["n_rows"]} rows '
                    f'compared with {monitor.n_ref} reference rows.</p>'
                    + _signal_table(last) + '</div>')
    sections.append('<div class="card"><h2>Reference vs latest batch</h2>'
                    + _bars(monitor, last_batch_df) + '</div>')
    sections.append(
        '<div class="card help"><h2>How to read this</h2>'
        '<p><b>PSI</b> compares how values fall into ten buckets (deciles of the reference '
        'data) now versus then. <b>KS</b> is the biggest gap between the two cumulative '
        'distributions (0 = identical, 1 = completely different); <b>chi²</b> tests whether a '
        'category mix changed. An alert needs a statistically clear change <i>and</i> a change '
        'big enough to matter, so large batches do not alert on trivia.</p>'
        '<p><b>Reference data</b> is the data the model was approved on. Accuracy is compared '
        'with the accuracy measured then.</p></div>')
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{_esc(title)}</title><style>{CSS}</style></head><body><div class="wrap">'
            f'<header><h1>{_esc(title)}</h1><p>Model monitoring: input drift, score drift and '
            f'accuracy decay</p></header>{intro_html}{stats_html}{"".join(sections)}'
            f'<footer>{footer_html}Generated by DriftWatch.</footer></div></body></html>')
