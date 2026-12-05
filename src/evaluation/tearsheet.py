"""Self-contained static HTML + inline SVG telemetry tear-sheet generator (zero CDN)."""

from __future__ import annotations

import html
from pathlib import Path

from .ablation import AblationReport


def _polyline_points(
    xs: list[float],
    ys: list[float],
    width: int,
    height: int,
    pad_l: int,
    pad_r: int,
    pad_t: int,
    pad_b: int,
    y_min: float,
    y_max: float,
) -> str:
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n = len(xs)
    if n == 0:
        return ""
    x_min, x_max = xs[0], xs[-1] if xs[-1] > xs[0] else xs[0] + 1.0
    span_y = y_max - y_min if y_max > y_min else 1.0
    pts: list[str] = []
    stride = max(1, n // 400)
    for i in range(0, n, stride):
        px = pad_l + ((xs[i] - x_min) / (x_max - x_min)) * plot_w
        py = pad_t + (1.0 - (ys[i] - y_min) / span_y) * plot_h
        pts.append(f"{px:.1f},{py:.1f}")
    if (n - 1) % stride != 0:
        px = pad_l + plot_w
        py = pad_t + (1.0 - (ys[-1] - y_min) / span_y) * plot_h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def _render_multiline_svg(
    title: str,
    series: list[tuple[str, str, list[float]]],
    y_label: str,
    ref_lines: list[tuple[float, str, str]] | None = None,
    width: int = 920,
    height: int = 290,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 72, 24, 54, 34
    all_vals = [v for _, _, ys in series for v in ys]
    if ref_lines:
        all_vals.extend(val for val, _, _ in ref_lines)
    y_min = min(all_vals) if all_vals else -1.0
    y_max = max(all_vals) if all_vals else 1.0
    margin = 0.08 * (y_max - y_min if y_max > y_min else 1.0)
    y_min -= margin
    y_max += margin

    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    grid_lines: list[str] = []
    for k in range(5):
        frac = k / 4.0
        y = pad_t + frac * plot_h
        val = y_max - frac * (y_max - y_min)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            f'stroke="#233044" stroke-dasharray="3,3" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#94a3b8" '
            f'font-size="11">{val:.1f}</text>'
        )

    refs_svg = ""
    if ref_lines:
        for val, color, lbl in ref_lines:
            ry = pad_t + (1.0 - (val - y_min) / (y_max - y_min)) * plot_h
            refs_svg += (
                f'<line x1="{pad_l}" y1="{ry:.1f}" x2="{width - pad_r}" y2="{ry:.1f}" '
                f'stroke="{color}" stroke-dasharray="5,4" stroke-width="1.2"/>'
                f'<text x="{width - pad_r - 4}" y="{ry - 4:.1f}" text-anchor="end" '
                f'fill="{color}" font-size="10">{html.escape(lbl)}</text>'
            )

    paths_svg = ""
    legend_svg = ""
    lx = pad_l
    for name, color, ys in series:
        xs = [float(i) for i in range(len(ys))]
        pts = _polyline_points(xs, ys, width, height, pad_l, pad_r, pad_t, pad_b, y_min, y_max)
        paths_svg += (
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>'
        )
        legend_svg += (
            f'<rect x="{lx}" y="31" width="14" height="4" fill="{color}" rx="2"/>'
            f'<text x="{lx + 19}" y="36" fill="#e2e8f0" font-size="11.5">{html.escape(name)}</text>'
        )
        lx += max(170, len(name) * 7 + 44)

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0e1624"/>'
        f'<text x="{pad_l}" y="20" fill="#f8fafc" font-size="13.5" font-weight="600">'
        f'{html.escape(title)} ({html.escape(y_label)})</text>'
        f'{legend_svg}'
        f'{"".join(grid_lines)}'
        f'{refs_svg}'
        f'{paths_svg}'
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle" '
        f'fill="#94a3b8" font-size="11">Simulation Step (t)</text>'
        f'</svg>'
    )


def generate_tearsheet_html(
    report: AblationReport,
    output_path: str | Path,
    max_inventory_lots: int = 100,
) -> Path:
    """Export a self-contained static HTML telemetry tear-sheet with inline SVG charts."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    colors = {
        "NaiveSymmetricMM": "#f87171",
        "AvellanedaStoikovMM": "#fbbf24",
        "AdaptiveToxicityAwareMM": "#34d399",
    }

    traces = report.featured_traces
    pnl_series = [
        (name, colors.get(name, "#60a5fa"), [r.pnl for r in tr.records])
        for name, tr in traces.items()
    ]
    inv_series = [
        (name, colors.get(name, "#60a5fa"), [float(r.inventory_lots) for r in tr.records])
        for name, tr in traces.items()
    ]

    adaptive_trace = traces.get("AdaptiveToxicityAwareMM")
    spread_tox_svg = ""
    if adaptive_trace is not None:
        spread_series = [
            ("Quoted Spread (ticks)", "#38bdf8", [float(r.spread_ticks) for r in adaptive_trace.records]),
            ("Online p_toxic x 20", "#f472b6", [r.p_toxic * 20.0 for r in adaptive_trace.records]),
        ]
        spread_tox_svg = _render_multiline_svg(
            "AdaptiveToxicityAwareMM: Spread vs. Online Toxicity Regime",
            spread_series,
            "ticks / scaled prob",
            ref_lines=[(18.0, "#fb7185", "Cooldown Threshold (0.90 x 20)")],
        )

    pnl_svg = _render_multiline_svg(
        "Cumulative PnL Trajectory (Featured Out-of-Sample Episode)",
        pnl_series,
        "USD ($)",
        ref_lines=[(0.0, "#64748b", "Breakeven $0")],
    )
    inv_svg = _render_multiline_svg(
        "Inventory Trajectory vs. Hard RiskGuard Caps",
        inv_series,
        "Lots",
        ref_lines=[
            (float(max_inventory_lots), "#ef4444", f"+Cap ({max_inventory_lots})"),
            (float(-max_inventory_lots), "#ef4444", f"-Cap (-{max_inventory_lots})"),
        ],
    )

    total_violations = sum(a.total_invariant_violations for a in report.aggregates.values())
    inv_badge = (
        '<span class="badge pass">PASS — 0 Invariant Violations Across All Runs</span>'
        if total_violations == 0
        else f'<span class="badge fail">FAIL — {total_violations} Violations</span>'
    )

    agg_rows = ""
    for name in ("NaiveSymmetricMM", "AvellanedaStoikovMM", "AdaptiveToxicityAwareMM"):
        a = report.aggregates.get(name)
        if a is None:
            continue
        agg_rows += (
            f"<tr>"
            f"<td><strong>{html.escape(name)}</strong></td>"
            f"<td>${a.mean_pnl:,.2f} &plusmn; ${a.std_pnl:,.2f}</td>"
            f"<td>{a.mean_sharpe:.2f}</td>"
            f"<td>{a.mean_sortino:.2f}</td>"
            f"<td>${a.mean_max_drawdown:,.2f}<br/><span class='sub'>(worst ${a.worst_max_drawdown:,.2f})</span></td>"
            f"<td>{a.mean_adverse_ticks_per_lot:.3f} t/l<br/><span class='sub'>(${a.mean_adverse_cost_usd:,.2f})</span></td>"
            f"<td>{a.mean_fill_ratio * 100:.2f}%</td>"
            f"<td>{a.p50_latency_us:.1f} / {a.p95_latency_us:.1f} / {a.p99_latency_us:.1f} &mu;s</td>"
            f"<td>{a.total_invariant_violations}</td>"
            f"</tr>"
        )

    scen_rows = ""
    for sc_name, s_map in report.by_scenario.items():
        for name in ("NaiveSymmetricMM", "AvellanedaStoikovMM", "AdaptiveToxicityAwareMM"):
            a = s_map.get(name)
            if a is None:
                continue
            scen_rows += (
                f"<tr>"
                f"<td>{html.escape(sc_name)}</td>"
                f"<td>{html.escape(name)}</td>"
                f"<td>${a.mean_pnl:,.2f}</td>"
                f"<td>{a.mean_sharpe:.2f}</td>"
                f"<td>${a.mean_max_drawdown:,.2f}</td>"
                f"<td>{a.mean_adverse_ticks_per_lot:.3f}</td>"
                f"</tr>"
            )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Adversarial Market-Making Telemetry Tear-Sheet</title>
<style>
  * {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #080d17; color: #e2e8f0; margin: 0; padding: 24px; }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  h1, h2 {{ margin: 0 0 12px 0; color: #f8fafc; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 20px; }}
  .badge {{ display: inline-block; padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .pass {{ background: #064e3b; color: #34d399; border: 1px solid #10b981; }}
  .fail {{ background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }}
  .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 18px; margin-bottom: 20px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; }}
  th, td {{ padding: 7px 6px; border-bottom: 1px solid #1e293b; text-align: right; vertical-align: top; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ color: #94a3b8; font-weight: 600; font-size: 10.5px; text-transform: uppercase; }}
  .sub {{ color: #94a3b8; font-size: 10.5px; }}
</style>
</head>
<body>
<div class="container">
  <h1>Adversarial Market-Making Agent — Telemetry Tear-Sheet</h1>
  <div class="meta">
    Out-of-Sample Seeds: {html.escape(", ".join(str(s) for s in report.seeds))} &bull;
    Scenarios: {len(report.by_scenario)} &bull;
    Total Episodes: {len(report.episodes)} &bull;
    Benchmark Wall Time: {report.wall_time_sec:.2f}s &nbsp;&nbsp; {inv_badge}
  </div>

  <div class="card">
    <h2>Overall Multi-Scenario Ablation Summary</h2>
    <table>
      <thead>
        <tr>
          <th>Strategy</th><th>Mean PnL (&plusmn; Std)</th><th>Sharpe</th><th>Sortino</th>
          <th>Max DD</th><th>Adverse Sel.</th><th>Fill %</th>
          <th>Lat p50/p95/p99</th><th>Viol</th>
        </tr>
      </thead>
      <tbody>{agg_rows}</tbody>
    </table>
  </div>

  <div class="card">{pnl_svg}</div>
  <div class="card">{inv_svg}</div>
  <div class="card">{spread_tox_svg}</div>

  <div class="card">
    <h2>Per-Scenario Breakdown</h2>
    <table>
      <thead>
        <tr><th>Scenario</th><th>Strategy</th><th>Mean PnL</th><th>Sharpe</th><th>Max DD</th><th>Adverse (ticks/lot)</th></tr>
      </thead>
      <tbody>{scen_rows}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out
