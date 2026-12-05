"""CLI entrypoint for make run and make benchmark."""

from __future__ import annotations

import argparse
import sys

from src.evaluation.ablation import load_config, run_ablation
from src.evaluation.tearsheet import generate_tearsheet_html


def _print_summary_table(report) -> None:
    header = (
        f"{'Strategy':<25} | {'Mean PnL ($)':>12} | {'Sharpe':>7} | {'Sortino':>7} | "
        f"{'Max DD ($)':>10} | {'AdvSel (t/l)':>12} | {'Fill %':>7} | "
        f"{'Lat p50/p95/p99 (us)':>21} | {'Viol':>4}"
    )
    print("\n=== Out-of-Sample Multi-Scenario Ablation Results ===")
    print(f"Seeds: {report.seeds} | Scenarios: {len(report.by_scenario)} | Episodes: {len(report.episodes)} | Wall Time: {report.wall_time_sec:.2f}s")
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for name in ("NaiveSymmetricMM", "AvellanedaStoikovMM", "AdaptiveToxicityAwareMM"):
        a = report.aggregates.get(name)
        if a is None:
            continue
        lat_str = f"{a.p50_latency_us:5.1f}/{a.p95_latency_us:5.1f}/{a.p99_latency_us:5.1f}"
        print(
            f"{name:<25} | {a.mean_pnl:>12,.2f} | {a.mean_sharpe:>7.2f} | {a.mean_sortino:>7.2f} | "
            f"{a.mean_max_drawdown:>10,.2f} | {a.mean_adverse_ticks_per_lot:>12.3f} | "
            f"{a.mean_fill_ratio * 100:>6.2f}% | {lat_str:>21} | {a.total_invariant_violations:>4}"
        )
    print("-" * len(header))

    print("\n=== Per-Scenario Mean PnL ($) & Adverse Selection (ticks/lot) ===")
    sc_hdr = f"{'Scenario':<28} | {'Naive PnL':>11} | {'AS PnL':>11} | {'Adaptive PnL':>12} | {'Naive Adv':>9} | {'AS Adv':>9} | {'Adapt Adv':>9}"
    print(sc_hdr)
    print("-" * len(sc_hdr))
    for sc_name, s_map in report.by_scenario.items():
        n_a = s_map["NaiveSymmetricMM"]
        as_a = s_map["AvellanedaStoikovMM"]
        ad_a = s_map["AdaptiveToxicityAwareMM"]
        print(
            f"{sc_name:<28} | {n_a.mean_pnl:>11,.2f} | {as_a.mean_pnl:>11,.2f} | {ad_a.mean_pnl:>12,.2f} | "
            f"{n_a.mean_adverse_ticks_per_lot:>9.3f} | {as_a.mean_adverse_ticks_per_lot:>9.3f} | {ad_a.mean_adverse_ticks_per_lot:>9.3f}"
        )
    print("-" * len(sc_hdr))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Adversarial Market-Making Benchmark CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run out-of-sample multi-scenario ablation & generate tear-sheet")
    run_p.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    run_p.add_argument("--benchmark", action="store_true", help="Run extended 10-seed benchmark")
    run_p.add_argument("--tearsheet", default=None, help="Override HTML tear-sheet path")

    args = parser.parse_args(argv)
    if args.command == "run":
        cfg = load_config(args.config)
        seeds_override = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010] if args.benchmark else None
        report = run_ablation(cfg, seeds_override=seeds_override)
        _print_summary_table(report)

        out_path = args.tearsheet or cfg.evaluation.get("tearsheet_path", "artifacts/tearsheet.html")
        tearsheet_file = generate_tearsheet_html(
            report,
            output_path=out_path,
            max_inventory_lots=cfg.risk.max_inventory_lots,
        )
        print(f"\nExported self-contained HTML tear-sheet: {tearsheet_file}")

        violations = sum(a.total_invariant_violations for a in report.aggregates.values())
        if violations > 0:
            print(f"ERROR: {violations} runtime invariant violations detected!", file=sys.stderr)
            return 1
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
