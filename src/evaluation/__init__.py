"""Metrics computation, multi-scenario ablation runner, and static HTML tear-sheet generator."""

from .ablation import AblationReport, StrategyFactory, load_config, run_ablation
from .metrics import (
    EpisodeMetrics,
    StrategyAggregateMetrics,
    aggregate_metrics,
    compute_episode_metrics,
)
from .tearsheet import generate_tearsheet_html

__all__ = [
    "AblationReport",
    "EpisodeMetrics",
    "StrategyAggregateMetrics",
    "StrategyFactory",
    "aggregate_metrics",
    "compute_episode_metrics",
    "generate_tearsheet_html",
    "load_config",
    "run_ablation",
]
