"""Static, self-contained HTML report for a demo run (no network, no JS deps).

Reads ``<dir>/metrics/*.json``, ``bench.json``, ``invariants.json``,
``demo_summary.json`` and the adversarial verdicts, and writes
``<dir>/report.html``: headline tiles, per-rule recall (dot plot), a
reliability diagram, the latency distribution, full tables behind every
chart, the invariant results and a sample of the human-review queue.

Chart colours: two categorical slots (blue, orange) validated for CVD
separation in light and dark mode; every chart has a legend or a title
naming its single series, hover/focus tooltips and a table view.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

SETS = ("dev", "validation", "heldout", "adversarial")
SET_LABEL = {"dev": "Development (in-sample)", "validation": "Validation (families B, C, D)",
             "heldout": "Held-out (family E)", "adversarial": "Adversarial (family E + stress)"}
SERIES = {"heldout": 1, "adversarial": 2}   # categorical slot per plotted set


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _e(x) -> str:
    return html.escape(str(x), quote=True)


def _pct(x, d=1) -> str:
    return "–" if x is None else f"{100 * x:.{d}f}%"


def _num(x) -> str:
    if x is None:
        return "–"
    if abs(x) >= 10000:
        return f"{x / 1000:.1f}K"
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}"


# -- charts --------------------------------------------------------------------
def _dot_plot(metrics: dict, rule_ids: list[str]) -> str:
    """Auto-violation recall per rule for held-out and adversarial sets."""
    rows = [r for r in rule_ids if any(metrics[s]["rules"][r]["support"] for s in SERIES if s in metrics)]
    vals = [metrics[s]["rules"][r]["recall"] for s in SERIES if s in metrics for r in rows
            if metrics[s]["rules"][r]["recall"] is not None]
    lo = min(0.9, int(min(vals, default=0.9) * 20) / 20)
    left, width, row_h, top = 250, 420, 26, 28
    h = top + row_h * len(rows) + 30
    x = lambda v: left + (v - lo) / (1 - lo) * width   # noqa: E731
    out = [f'<svg viewBox="0 0 {left + width + 30} {h}" role="img" aria-label="Auto-violation recall by rule" class="chart">']
    for k in range(int(round((1 - lo) / 0.05)) + 1):
        v = lo + 0.05 * k
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top - 8}" y2="{h - 26}" class="grid"/>'
                   f'<text x="{x(v):.1f}" y="{h - 10}" class="tick" text-anchor="middle">{v:.2f}</text>')
    for i, r in enumerate(rows):
        y = top + row_h * i + row_h / 2
        out.append(f'<text x="{left - 10}" y="{y + 4:.1f}" class="label" text-anchor="end">{_e(r)}</text>')
        pts = [(s, metrics[s]["rules"][r]) for s in SERIES if s in metrics]
        xs = [x(m["recall"]) for _, m in pts if m["recall"] is not None]
        if len(xs) == 2:
            out.append(f'<line x1="{min(xs):.1f}" x2="{max(xs):.1f}" y1="{y}" y2="{y}" class="connector"/>')
        for s, m in pts:
            if m["recall"] is None:
                continue
            tip = (f"{r} · {SET_LABEL[s]}: recall {_pct(m['recall'])}, precision {_pct(m['precision'])}, "
                   f"coverage {_pct(m['coverage_recall'])}, n={m['support']}")
            cx = x(m["recall"])
            out.append(f'<circle cx="{cx:.1f}" cy="{y}" r="5" class="s{SERIES[s]} ring"/>'
                       f'<circle cx="{cx:.1f}" cy="{y}" r="12" class="hit" tabindex="0" data-tip="{_e(tip)}"/>')
    out.append("</svg>")
    return "".join(out)


def _reliability(metrics: dict) -> str:
    size, pad = 300, 44
    W, H = size + pad + 20, size + pad + 16
    sx = lambda p: pad + p * size        # noqa: E731
    sy = lambda p: 10 + (1 - p) * size   # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Reliability diagram" class="chart rel">']
    for k in range(0, 11, 2):
        v = k / 10
        out.append(f'<line x1="{sx(0)}" x2="{sx(1)}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" class="grid"/>'
                   f'<text x="{pad - 6}" y="{sy(v) + 4:.1f}" class="tick" text-anchor="end">{v:.1f}</text>'
                   f'<text x="{sx(v):.1f}" y="{H - 18}" class="tick" text-anchor="middle">{v:.1f}</text>')
    out.append(f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(1)}" class="diag"/>')
    out.append(f'<text x="{sx(0.5)}" y="{H - 2}" class="axis-title" text-anchor="middle">predicted probability</text>')
    out.append(f'<text transform="translate(12 {sy(0.5)}) rotate(-90)" class="axis-title" text-anchor="middle">observed fraction</text>')
    for s, slot in SERIES.items():
        if s not in metrics:
            continue
        rel = metrics[s]["calibration"]["reliability"]
        pts = [(sx(b["mean_p"]), sy(b["frac_pos"]), b) for b in rel]
        if len(pts) > 1:
            d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py, _) in enumerate(pts))
            out.append(f'<path d="{d}" class="line s{slot}"/>')
        for px, py, b in pts:
            tip = (f"{SET_LABEL[s]} · bin {b['lo']:.1f}–{b['hi']:.1f}: mean p {b['mean_p']:.3f}, "
                   f"observed {b['frac_pos']:.3f}, n={b['n']}")
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" class="s{slot} ring"/>'
                       f'<circle cx="{px:.1f}" cy="{py:.1f}" r="12" class="hit" tabindex="0" data-tip="{_e(tip)}"/>')
    out.append("</svg>")
    return "".join(out)


def _histogram(run: dict) -> str:
    bins = run["histogram"]
    total = sum(b["n"] for b in bins) or 1
    left, top, ph, bw = 48, 14, 180, 40
    W = left + bw * len(bins) + 10
    H = top + ph + 46
    ymax = max(b["n"] / total for b in bins) or 1
    ymax = min(1.0, (int(ymax * 10) + 1) / 10)
    sy = lambda f: top + ph - f / ymax * ph   # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Per-call latency distribution" class="chart">']
    for k in range(0, 6):
        f = ymax * k / 5
        out.append(f'<line x1="{left}" x2="{W - 10}" y1="{sy(f):.1f}" y2="{sy(f):.1f}" class="grid"/>'
                   f'<text x="{left - 6}" y="{sy(f) + 4:.1f}" class="tick" text-anchor="end">{100 * f:.0f}%</text>')
    for i, b in enumerate(bins):
        f = b["n"] / total
        x0 = left + i * bw + (bw - 22) / 2
        lab = f"<{b['hi_us']}" if b["lo_us"] == 0 else (f"≥{b['lo_us']}" if b["hi_us"] is None else f"{b['lo_us']}")
        out.append(f'<text x="{x0 + 11:.1f}" y="{top + ph + 16}" class="tick" text-anchor="middle">{lab}</text>')
        if b["n"]:
            y = sy(f)
            hgt = top + ph - y
            r = min(4, hgt)
            d = (f"M{x0:.1f},{top + ph} L{x0:.1f},{y + r:.1f} Q{x0:.1f},{y:.1f} {x0 + r:.1f},{y:.1f} "
                 f"L{x0 + 22 - r:.1f},{y:.1f} Q{x0 + 22:.1f},{y:.1f} {x0 + 22:.1f},{y + r:.1f} L{x0 + 22:.1f},{top + ph} Z")
            hi = "∞" if b["hi_us"] is None else b["hi_us"]
            tip = f"{b['lo_us']}–{hi} µs: {b['n']:,} calls ({100 * f:.1f}%)"
            out.append(f'<path d="{d}" class="bar s1"/>'
                       f'<rect x="{left + i * bw}" y="{top}" width="{bw}" height="{ph}" class="hit" tabindex="0" data-tip="{_e(tip)}"/>')
    out.append(f'<line x1="{left}" x2="{W - 10}" y1="{top + ph}" y2="{top + ph}" class="base"/>')
    out.append(f'<text x="{left + (W - left) / 2:.1f}" y="{H - 4}" class="axis-title" text-anchor="middle">'
               f'service time per call, µs (bin lower edge)</text>')
    out.append("</svg>")
    return "".join(out)


def _legend(sets) -> str:
    return '<div class="legend">' + "".join(
        f'<span><i class="sw s{SERIES[s]}"></i>{_e(SET_LABEL[s])}</span>' for s in sets) + "</div>"


# -- tables --------------------------------------------------------------------
def _rule_table(m: dict) -> str:
    rows = []
    for r, v in m["rules"].items():
        rows.append(f"<tr><td>{_e(r)}</td><td>{v['support']}</td><td>{_pct(v['precision'])}</td>"
                    f"<td>{_pct(v['recall'])}</td><td>{_pct(v['coverage_recall'])}</td>"
                    f"<td>{v['false_positives']}</td><td>{v['review_true']}</td><td>{v['review_false']}</td>"
                    f"<td>{_pct(v['localisation'])}</td></tr>")
    return ("<table><thead><tr><th>Rule</th><th>Support</th><th>Precision</th><th>Recall (auto)</th>"
            "<th>Coverage (auto+review)</th><th>False pos.</th><th>Review: true</th><th>Review: false</th>"
            "<th>Turn localisation</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def _review_queue(path: Path, limit: int = 12) -> str:
    if not path.exists():
        return "<p>No verdicts found.</p>"
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            v = json.loads(line)
            for f in v["findings"]:
                if f["decision"] == "REVIEW" and len(rows) < limit:
                    rows.append(f"<tr><td>{_e(v['call_id'])}</td><td>{_e(f['rule'])}</td>"
                                f"<td>{_e(f.get('review_reason', ''))}</td><td>{f['p']:.3f}</td>"
                                f"<td>{'' if f['turn'] is None else f['turn']}</td><td class='ev'>{_e(f['evidence'] or '')}</td></tr>")
            if len(rows) >= limit:
                break
    return ("<table><thead><tr><th>Call</th><th>Rule</th><th>Why review</th><th>p</th><th>Turn</th>"
            "<th>Evidence (redacted)</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666;
--grid:#e7e7e7;--base:#c2c2c2;--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;
--good:#0aac23;--critical:#dc3c3d;--good-text:#006c10}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--base:#474747;
--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;--good-text:#53c556}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--base:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;
--series-2:#e76624;--good-text:#53c556}
body{margin:0}
.viz-root{background:var(--page);color:var(--text-primary);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
min-height:100vh;padding:28px 32px 60px;box-sizing:border-box}
.wrap{max-width:1100px;margin:0 auto}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:0 0 4px}
.sub{color:var(--text-secondary);margin:0 0 18px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:18px 20px;margin:0 0 18px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:0 0 18px}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.tile .l{color:var(--text-secondary);font-size:12.5px}.tile .v{font-size:26px;font-weight:600;margin-top:2px}
.tile .d{color:var(--text-secondary);font-size:12px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:900px){.grid2{grid-template-columns:1fr}}
.chart{width:100%;height:auto;display:block;margin-top:8px}.chart.rel{max-width:380px}
.chart .grid{stroke:var(--grid);stroke-width:1}.chart .base{stroke:var(--base);stroke-width:1}
.chart .diag{stroke:var(--base);stroke-width:1}
.chart .tick{fill:var(--text-secondary);font-size:11px;font-variant-numeric:tabular-nums}
.chart .label{fill:var(--text-primary);font-size:12px}.chart .axis-title{fill:var(--text-secondary);font-size:11.5px}
.chart .connector{stroke:var(--grid);stroke-width:2}
.chart .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.chart .line.s1{stroke:var(--series-1)}.chart .line.s2{stroke:var(--series-2)}
.chart circle.s1,.chart .bar.s1{fill:var(--series-1)}.chart circle.s2{fill:var(--series-2)}
.chart .ring{stroke:var(--surface-1);stroke-width:2}
.chart .hit{fill:transparent;cursor:default;outline:none}.chart .hit:focus{stroke:var(--text-secondary);stroke-width:1}
.legend{display:flex;gap:18px;color:var(--text-secondary);font-size:12.5px;margin-top:6px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:10px;height:10px;border-radius:50%;display:inline-block}.sw.s1{background:var(--series-1)}.sw.s2{background:var(--series-2)}
table{border-collapse:collapse;width:100%;font-size:12.5px;margin-top:8px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--text-secondary);font-weight:600}td{font-variant-numeric:tabular-nums}
td.ev{font-family:ui-monospace,Consolas,monospace;font-size:11.5px;max-width:460px;word-break:break-word}
details{margin-top:10px}summary{cursor:pointer;color:var(--text-secondary)}
.status{display:inline-flex;align-items:center;gap:6px;font-weight:600}
.status .dot{width:10px;height:10px;border-radius:50%}.ok .dot{background:var(--good)}.bad .dot{background:var(--critical)}
#tip{position:absolute;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);
border-radius:6px;padding:6px 9px;font-size:12px;box-shadow:0 2px 10px rgba(0,0,0,.12);transform:translate(-50%,-100%);
max-width:340px;z-index:9}
.note{color:var(--text-secondary);font-size:12.5px}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
  const show=()=>{tip.textContent=el.dataset.tip;tip.hidden=false;const r=el.getBoundingClientRect();
    tip.style.left=(r.left+r.width/2+scrollX)+'px';tip.style.top=(r.top+scrollY-6)+'px';};
  const hide=()=>{tip.hidden=true;};
  el.addEventListener('mouseenter',show);el.addEventListener('focus',show);
  el.addEventListener('mouseleave',hide);el.addEventListener('blur',hide);
});
"""


def build_report(d: Path, out: Path | None = None) -> Path:
    metrics = {s: m for s in SETS if (m := _load(d / "metrics" / f"{s}.json"))}
    bench = _load(d / "bench.json") or {}
    inv = _load(d / "invariants.json") or {}
    summ = _load(d / "demo_summary.json") or {}
    if not metrics:
        raise FileNotFoundError(f"no metrics under {d / 'metrics'}; run `voiceaudit demo` first")
    rule_ids = list(next(iter(metrics.values()))["rules"])
    ho = metrics.get("heldout") or next(iter(metrics.values()))
    runs = bench.get("runs", [])
    best = max(runs, key=lambda r: r["throughput_calls_per_s"]) if runs else None
    single = next((r for r in runs if r["workers"] == 1), best)

    tiles = [
        ("Held-out precision (auto)", _pct(ho["micro"]["precision"], 2), f"{ho['micro']['support']:,} labelled violations"),
        ("Held-out recall (auto)", _pct(ho["micro"]["recall"], 1), "auto-VIOLATION only"),
        ("Held-out coverage", _pct(ho["micro"]["coverage_recall"], 1), "violation or sent to review"),
        ("Review load", f"{ho['review_findings_per_100k_calls']:,.0f}", "review findings per 100k calls"),
    ]
    if best:
        tiles.append(("Throughput", f"{best['throughput_calls_per_s']:,.0f}/s",
                      f"{best['workers']} workers · 100k calls in {best['seconds_for_100k_calls']} s"))
    if single:
        tiles.append(("p99 service time", f"{single['latency_us']['p99'] / 1000:.2f} ms",
                      f"p50 {single['latency_us']['p50'] / 1000:.2f} ms · 1 worker"))
    tiles_html = "".join(f'<div class="tile"><div class="l">{_e(a)}</div><div class="v">{_e(b)}</div>'
                         f'<div class="d">{_e(c)}</div></div>' for a, b, c in tiles)

    set_rows = "".join(
        f"<tr><td>{_e(SET_LABEL[s])}</td><td>{m['calls']:,}</td><td>{_pct(m['micro']['precision'], 2)}</td>"
        f"<td>{_pct(m['micro']['recall'], 2)}</td><td>{_pct(m['micro']['coverage_recall'], 2)}</td>"
        f"<td>{_pct(m['call_level']['precision'], 2)}</td><td>{_pct(m['call_level']['recall'], 2)}</td>"
        f"<td>{m['review_findings_per_100k_calls']:,.0f}</td><td>{m['calibration']['ece']:.4f}</td>"
        f"<td>{m['calibration']['brier']:.4f}</td><td>{m['malformed']['routed_to_review']}/{m['malformed']['lines']}</td></tr>"
        for s, m in metrics.items())
    sets_table = ("<table><thead><tr><th>Set</th><th>Calls</th><th>Precision</th><th>Recall</th><th>Coverage</th>"
                  "<th>Call-level P</th><th>Call-level R</th><th>Review / 100k</th><th>ECE</th><th>Brier</th>"
                  "<th>Malformed → review</th></tr></thead><tbody>" + set_rows + "</tbody></table>")

    rel_rows = "".join(f"<tr><td>{_e(SET_LABEL[s])}</td><td>{b['lo']:.1f}–{b['hi']:.1f}</td><td>{b['n']}</td>"
                       f"<td>{b['mean_p']:.4f}</td><td>{b['frac_pos']:.4f}</td></tr>"
                       for s in SERIES if s in metrics for b in metrics[s]["calibration"]["reliability"])
    bench_rows = "".join(
        f"<tr><td>{r['workers']}</td><td>{r['calls']:,}</td><td>{r['wall_s']}</td><td>{r['throughput_calls_per_s']:,.0f}</td>"
        f"<td>{r['latency_us']['p50']:.0f}</td><td>{r['latency_us']['p95']:.0f}</td><td>{r['latency_us']['p99']:.0f}</td>"
        f"<td>{r['latency_us']['max']:.0f}</td><td>{r.get('speedup_vs_1', '–')}</td><td>{r.get('parallel_efficiency', '–')}</td></tr>"
        for r in runs)
    hist_rows = "".join(f"<tr><td>{b['lo_us']}</td><td>{'∞' if b['hi_us'] is None else b['hi_us']}</td><td>{b['n']:,}</td></tr>"
                        for b in (single or {}).get("histogram", []))
    env = bench.get("environment", {})
    env_html = ", ".join(f"{_e(k)}: {_e(v)}" for k, v in env.items())

    inv_rows = []
    for name, c in (inv.get("checks") or {}).items():
        if "failures" in c:
            ok = c["ok"]
            detail = ", ".join(f"{k} {v}" for k, v in c["failures"].items())
            inv_rows.append(f"<tr><td>{_e(name)}</td><td>{c['checked_lines']:,}</td><td>{_status(ok)}</td><td>{_e(detail)}</td></tr>")
        else:
            inv_rows.append(f"<tr><td>{_e(name)}</td><td>–</td><td>{_status(c['identical'])}</td>"
                            f"<td>workers {c['workers']}, chunk {c['chunk']}: byte-identical verdicts</td></tr>")
    inv_table = ("<table><thead><tr><th>Check</th><th>Lines</th><th>Result</th><th>Failures per invariant</th></tr></thead><tbody>"
                 + "".join(inv_rows) + "</tbody></table>")

    plotted = [s for s in SERIES if s in metrics]
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Voice-agent audit report</title><style>{CSS}</style></head>
<body><div class="viz-root"><div class="wrap">
<h1>Voice-agent safety audit: evaluation report</h1>
<p class="sub">Policy {_e(summ.get('policy', ''))} · calibration {_e(summ.get('calibration', ''))} ·
{_e(summ.get('mode', ''))} run · invariants {_status(inv.get('ok', False))}</p>
<div class="tiles">{tiles_html}</div>

<div class="card"><h2>Detection quality by corpus</h2>
<p class="note">Calibration and thresholds were fitted on the development set only. Family E wording was written
before the last round of error analysis and never used to tune lexicons, rules or thresholds (families C and D
were earlier held-out sets; each was folded into validation after its one evaluation). Coverage counts a labelled
violation as caught when it is auto-flagged or routed to human review.</p>{sets_table}</div>

<div class="grid2">
<div class="card"><h2>Auto-violation recall by rule</h2>
<p class="note">Each dot is one rule's recall on that corpus; precision is in the tables.</p>
{_legend(plotted)}{_dot_plot(metrics, rule_ids)}
<details><summary>Table view: per-rule metrics, held-out</summary>{_rule_table(ho)}</details>
{"".join(f"<details><summary>Table view: per-rule metrics, {_e(SET_LABEL[s])}</summary>{_rule_table(m)}</details>" for s, m in metrics.items() if s != "heldout")}
</div>
<div class="card"><h2>Calibration: reliability diagram</h2>
<p class="note">Predicted probability of each emitted finding against the observed fraction that were true
violations (10 bins). Points on the diagonal are perfectly calibrated.</p>
{_legend(plotted)}{_reliability(metrics)}
<details><summary>Table view</summary><table><thead><tr><th>Set</th><th>Bin</th><th>Findings</th><th>Mean p</th>
<th>Observed</th></tr></thead><tbody>{rel_rows}</tbody></table></details>
</div></div>

<div class="card"><h2>Per-call service time, 1 worker</h2>
<p class="note">Share of {single['calls'] if single else 0:,} calls by time to parse, validate, run every rule, calibrate and
build the verdict (excludes queueing). Throughput rows include process start-up.</p>
{_histogram(single) if single else ''}
<details><summary>Table view: histogram</summary><table><thead><tr><th>From µs</th><th>To µs</th><th>Calls</th></tr></thead>
<tbody>{hist_rows}</tbody></table></details>
<table><thead><tr><th>Workers</th><th>Calls</th><th>Wall s</th><th>Calls/s</th><th>p50 µs</th><th>p95 µs</th>
<th>p99 µs</th><th>max µs</th><th>Speed-up</th><th>Efficiency</th></tr></thead><tbody>{bench_rows}</tbody></table>
<p class="note">Environment: {env_html}. Deterministic across worker counts: {_e(bench.get('deterministic_across_workers'))}.</p>
</div>

<div class="card"><h2>Invariants checked on every corpus</h2>
<p class="note">I1 completeness · I2 status lattice · I3 one verdict per call · I4 fail-closed on bad input ·
I5 evidence grounded in the cited turn · I6 no auto-violation on low-ASR turns · I7 no identifier in evidence ·
I8 probabilities in [0, 1]; plus byte-identical output across worker counts and chunk sizes.</p>{inv_table}</div>

<div class="card"><h2>Human-review queue (sample, adversarial corpus)</h2>
<p class="note">What a reviewer sees: the rule, why it was not auto-decided, the calibrated probability and a
redacted excerpt of the cited turn.</p>{_review_queue(d / "verdicts" / "adversarial.verdicts.jsonl")}</div>
</div></div><div id="tip" hidden></div><script>{JS}</script></body></html>"""
    out = out or d / "report.html"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(out)
    return out


def _status(ok: bool) -> str:
    cls, label = ("ok", "pass") if ok else ("bad", "fail")
    return f'<span class="status {cls}"><span class="dot"></span>{label}</span>'
