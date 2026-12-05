"""Quantitative performance, adverse selection, and latency metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.market.simulator import SimulationTrace


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    """Computed metrics for one strategy-scenario-seed simulation trace."""

    scenario_name: str
    strategy_name: str
    seed: int
    total_pnl: float
    realized_pnl: float
    sharpe: float
    sortino: float
    max_drawdown: float
    max_drawdown_pct: float
    adverse_selection_ticks_per_lot: float
    adverse_selection_cost_usd: float
    fill_ratio: float
    total_volume_lots: int
    final_inventory_lots: int
    max_abs_inventory_lots: int
    p50_latency_us: float
    p95_latency_us: float
    p99_latency_us: float
    invariant_violations: int


@dataclass(frozen=True, slots=True)
class StrategyAggregateMetrics:
    """Aggregated metrics across scenarios and out-of-sample seeds."""

    strategy_name: str
    n_episodes: int
    mean_pnl: float
    std_pnl: float
    mean_sharpe: float
    mean_sortino: float
    mean_max_drawdown: float
    worst_max_drawdown: float
    mean_adverse_ticks_per_lot: float
    mean_adverse_cost_usd: float
    mean_fill_ratio: float
    p50_latency_us: float
    p95_latency_us: float
    p99_latency_us: float
    total_invariant_violations: int


def compute_episode_metrics(trace: SimulationTrace) -> EpisodeMetrics:
    """Compute full quantitative metrics for a single SimulationTrace."""
    recs = trace.records
    n = len(recs)
    if n == 0:
        raise ValueError("Cannot compute metrics on an empty trace")

    pnls = np.array([r.pnl for r in recs], dtype=np.float64)
    step_rets = np.diff(pnls, prepend=0.0)
    mean_r = float(np.mean(step_rets))
    std_r = float(np.std(step_rets, ddof=1)) if n > 1 else 0.0
    scale = math.sqrt(float(n))
    sharpe = (mean_r / std_r) * scale if std_r > 1e-9 else 0.0

    downside = np.minimum(step_rets, 0.0)
    down_rms = float(np.sqrt(np.mean(downside * downside)))
    sortino = (mean_r / down_rms) * scale if down_rms > 1e-9 else 0.0

    latencies_us = np.array([r.decision_ns / 1000.0 for r in recs], dtype=np.float64)
    p50, p95, p99 = (float(x) for x in np.percentile(latencies_us, [50.0, 95.0, 99.0]))

    adv_lots = trace.adverse_selection_lots_total
    adv_ticks_per_lot = (
        trace.adverse_selection_ticks_total / float(adv_lots) if adv_lots > 0 else 0.0
    )
    unit_mult = float(trace.ledger.unit_multiplier)
    adv_cost_usd = trace.adverse_selection_ticks_total * unit_mult

    fill_ratio = (
        trace.total_filled_lots / float(trace.total_quoted_lots)
        if trace.total_quoted_lots > 0
        else 0.0
    )
    max_abs_inv = max(abs(r.inventory_lots) for r in recs)

    return EpisodeMetrics(
        scenario_name=trace.scenario_name,
        strategy_name=trace.strategy_name,
        seed=trace.seed,
        total_pnl=float(pnls[-1]),
        realized_pnl=float(trace.ledger.realized_pnl),
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=float(trace.ledger.max_drawdown),
        max_drawdown_pct=float(trace.ledger.max_drawdown_pct),
        adverse_selection_ticks_per_lot=adv_ticks_per_lot,
        adverse_selection_cost_usd=adv_cost_usd,
        fill_ratio=fill_ratio,
        total_volume_lots=trace.ledger.total_volume_lots,
        final_inventory_lots=trace.ledger.position_lots,
        max_abs_inventory_lots=max_abs_inv,
        p50_latency_us=p50,
        p95_latency_us=p95,
        p99_latency_us=p99,
        invariant_violations=len(trace.invariant_violations),
    )


def aggregate_metrics(episodes: list[EpisodeMetrics]) -> StrategyAggregateMetrics:
    """Aggregate episode metrics for one strategy across scenarios and seeds."""
    if not episodes:
        raise ValueError("Cannot aggregate empty episode list")
    strat_name = episodes[0].strategy_name
    pnls = np.array([e.total_pnl for e in episodes], dtype=np.float64)
    return StrategyAggregateMetrics(
        strategy_name=strat_name,
        n_episodes=len(episodes),
        mean_pnl=float(np.mean(pnls)),
        std_pnl=float(np.std(pnls, ddof=1)) if len(pnls) > 1 else 0.0,
        mean_sharpe=float(np.mean([e.sharpe for e in episodes])),
        mean_sortino=float(np.mean([e.sortino for e in episodes])),
        mean_max_drawdown=float(np.mean([e.max_drawdown for e in episodes])),
        worst_max_drawdown=float(np.max([e.max_drawdown for e in episodes])),
        mean_adverse_ticks_per_lot=float(
            np.mean([e.adverse_selection_ticks_per_lot for e in episodes])
        ),
        mean_adverse_cost_usd=float(np.mean([e.adverse_selection_cost_usd for e in episodes])),
        mean_fill_ratio=float(np.mean([e.fill_ratio for e in episodes])),
        p50_latency_us=float(np.median([e.p50_latency_us for e in episodes])),
        p95_latency_us=float(np.percentile([e.p95_latency_us for e in episodes], 95)),
        p99_latency_us=float(np.max([e.p99_latency_us for e in episodes])),
        total_invariant_violations=sum(e.invariant_violations for e in episodes),
    )
