"""Config loader and multi-scenario, multi-seed ablation runner."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from src.features.microstructure import MicrostructureFeatureEngine
from src.market.simulator import MarketSimulator, ScenarioConfig, SimulationTrace, StrategyProtocol
from src.risk.guard import RiskConfig, RiskGuard
from src.strategy.policies import (
    AdaptiveToxicityAwareMM,
    AvellanedaStoikovMM,
    NaiveSymmetricMM,
)

from .metrics import (
    EpisodeMetrics,
    StrategyAggregateMetrics,
    aggregate_metrics,
    compute_episode_metrics,
)


class MarketCfgModel(BaseModel):
    tick_size: str = "0.01"
    lot_size: int = 1
    initial_mid_ticks: int = 10000
    n_steps: int = 2000
    dt: float = 0.005
    initial_cash: str = "100000.00"
    base_sigma_ticks: float = 1.8
    mean_reversion: float = 0.002


class RiskCfgModel(BaseModel):
    max_inventory_lots: int = 100
    max_order_lots: int = 25
    max_drawdown_abs: str = "4000.00"
    max_drawdown_pct: float = 0.04
    max_orders_per_step: int = 4
    min_spread_ticks: int = 1
    max_price_deviation_ticks: int = 400
    cooldown_steps: int = 12


class FeaturesCfgModel(BaseModel):
    ewma_vol_alpha: float = 0.08
    ofi_alpha: float = 0.18
    microprice_alpha: float = 0.25
    vpin_bucket_volume: int = 60
    vpin_window_buckets: int = 24


class ScenarioCfgModel(BaseModel):
    name: str
    description: str = ""
    n_steps: int = 2000
    noise_rate: float = 0.65
    informed_rate: float = 0.15
    sniper_rate: float = 0.12
    spoofer_rate: float = 0.08
    jump_prob: float = 0.025
    jump_std_ticks: float = 6.0
    vol_shock_prob: float = 0.01
    vol_shock_mult: float = 2.5
    vol_shock_duration: int = 60
    drought_prob: float = 0.10
    competing_mm_lots: int = 0
    competing_mm_tight_half: int = 1
    competing_mm_wide_half: int = 2
    competing_mm_tight_prob: float = 0.70


class AppConfig(BaseModel):
    market: MarketCfgModel = Field(default_factory=MarketCfgModel)
    risk: RiskCfgModel = Field(default_factory=RiskCfgModel)
    features: FeaturesCfgModel = Field(default_factory=FeaturesCfgModel)
    strategies: dict[str, dict[str, Any]] = Field(default_factory=dict)
    evaluation: dict[str, Any] = Field(default_factory=dict)
    scenarios: list[ScenarioCfgModel] = Field(default_factory=list)


def load_config(path: str | Path) -> AppConfig:
    """Load and validate YAML configuration with Pydantic."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return AppConfig.model_validate(raw)


StrategyFactory = Callable[[], StrategyProtocol]


@dataclass(slots=True)
class AblationReport:
    """Full benchmark results across all strategies, scenarios, and seeds."""

    seeds: list[int]
    episodes: list[EpisodeMetrics]
    aggregates: dict[str, StrategyAggregateMetrics]
    by_scenario: dict[str, dict[str, StrategyAggregateMetrics]]
    featured_traces: dict[str, SimulationTrace]
    wall_time_sec: float


def build_strategy_factories(cfg: AppConfig) -> list[tuple[str, StrategyFactory]]:
    """Construct reproducible strategy factories from validated config."""
    f_cfg = cfg.features
    s_cfg = cfg.strategies

    def make_fe() -> MicrostructureFeatureEngine:
        return MicrostructureFeatureEngine(
            ewma_vol_alpha=f_cfg.ewma_vol_alpha,
            ofi_alpha=f_cfg.ofi_alpha,
            microprice_alpha=f_cfg.microprice_alpha,
            vpin_bucket_volume=f_cfg.vpin_bucket_volume,
            vpin_window_buckets=f_cfg.vpin_window_buckets,
        )

    naive_p = s_cfg.get("naive", {})
    as_p = s_cfg.get("avellaneda_stoikov", {})
    ad_p = s_cfg.get("adaptive_toxicity", {})

    return [
        (
            "NaiveSymmetricMM",
            lambda: NaiveSymmetricMM(
                half_spread_ticks=int(naive_p.get("half_spread_ticks", 2)),
                quote_lots=int(naive_p.get("quote_lots", 10)),
            ),
        ),
        (
            "AvellanedaStoikovMM",
            lambda: AvellanedaStoikovMM(
                gamma=float(as_p.get("gamma", 0.12)),
                kappa=float(as_p.get("kappa", 1.4)),
                horizon_steps=int(as_p.get("horizon_steps", 40)),
                quote_lots=int(as_p.get("quote_lots", 10)),
                min_half_spread_ticks=int(as_p.get("min_half_spread_ticks", 1)),
                feature_engine=make_fe(),
            ),
        ),
        (
            "AdaptiveToxicityAwareMM",
            lambda: AdaptiveToxicityAwareMM(
                gamma=float(ad_p.get("gamma", 0.12)),
                kappa=float(ad_p.get("kappa", 1.4)),
                horizon_steps=int(ad_p.get("horizon_steps", 40)),
                base_quote_lots=int(ad_p.get("base_quote_lots", 12)),
                min_quote_lots=int(ad_p.get("min_quote_lots", 2)),
                min_half_spread_ticks=float(ad_p.get("min_half_spread_ticks", 1.0)),
                competitive_kappa_boost=float(ad_p.get("competitive_kappa_boost", 2.2)),
                vol_scale_ref=float(ad_p.get("vol_scale_ref", 1.15)),
                edge_vol_coeff=float(ad_p.get("edge_vol_coeff", 0.95)),
                toxicity_spread_coeff=float(ad_p.get("toxicity_spread_coeff", 6.5)),
                toxicity_skew_coeff=float(ad_p.get("toxicity_skew_coeff", 4.5)),
                toxicity_cooldown_threshold=float(ad_p.get("toxicity_cooldown_threshold", 0.88)),
                cooldown_steps=int(cfg.risk.cooldown_steps),
                online_lr=float(ad_p.get("online_lr", 0.15)),
                online_l2=float(ad_p.get("online_l2", 0.005)),
                markout_horizon=int(ad_p.get("markout_horizon", 3)),
                adverse_markout_ticks=float(ad_p.get("adverse_markout_ticks", 1.5)),
                feature_engine=make_fe(),
            ),
        ),
    ]


def run_ablation(cfg: AppConfig, seeds_override: list[int] | None = None) -> AblationReport:
    """Execute full out-of-sample ablation benchmark across scenarios and seeds."""
    import time

    t_start = time.perf_counter()
    seeds = seeds_override or [int(s) for s in cfg.evaluation.get("seeds", [101, 202, 303, 404, 505])]
    risk_cfg = RiskConfig(
        max_inventory_lots=cfg.risk.max_inventory_lots,
        max_order_lots=cfg.risk.max_order_lots,
        max_drawdown_abs=Decimal(cfg.risk.max_drawdown_abs),
        max_drawdown_pct=cfg.risk.max_drawdown_pct,
        max_orders_per_step=cfg.risk.max_orders_per_step,
        min_spread_ticks=cfg.risk.min_spread_ticks,
        max_price_deviation_ticks=cfg.risk.max_price_deviation_ticks,
    )

    factories = build_strategy_factories(cfg)
    episodes: list[EpisodeMetrics] = []
    by_strategy: dict[str, list[EpisodeMetrics]] = defaultdict(list)
    by_scen_strat: dict[str, dict[str, list[EpisodeMetrics]]] = defaultdict(lambda: defaultdict(list))
    featured_traces: dict[str, SimulationTrace] = {}

    markout_horizon = int(cfg.strategies.get("adaptive_toxicity", {}).get("markout_horizon", 3))
    featured_scenario = cfg.scenarios[0].name if cfg.scenarios else ""
    featured_seed = seeds[0]

    for sc_m in cfg.scenarios:
        sc = ScenarioConfig(
            name=sc_m.name,
            description=sc_m.description,
            n_steps=sc_m.n_steps,
            initial_mid_ticks=cfg.market.initial_mid_ticks,
            tick_size=Decimal(cfg.market.tick_size),
            lot_size=Decimal(cfg.market.lot_size),
            initial_cash=Decimal(cfg.market.initial_cash),
            base_sigma_ticks=cfg.market.base_sigma_ticks,
            mean_reversion=cfg.market.mean_reversion,
            noise_rate=sc_m.noise_rate,
            informed_rate=sc_m.informed_rate,
            sniper_rate=sc_m.sniper_rate,
            spoofer_rate=sc_m.spoofer_rate,
            jump_prob=sc_m.jump_prob,
            jump_std_ticks=sc_m.jump_std_ticks,
            vol_shock_prob=sc_m.vol_shock_prob,
            vol_shock_mult=sc_m.vol_shock_mult,
            vol_shock_duration=sc_m.vol_shock_duration,
            drought_prob=sc_m.drought_prob,
            competing_mm_lots=sc_m.competing_mm_lots,
            competing_mm_tight_half=sc_m.competing_mm_tight_half,
            competing_mm_wide_half=sc_m.competing_mm_wide_half,
            competing_mm_tight_prob=sc_m.competing_mm_tight_prob,
        )
        sim = MarketSimulator(sc)

        for strat_name, factory in factories:
            for seed in seeds:
                strat = factory()
                guard = RiskGuard(risk_cfg)
                trace = sim.run(strat, guard, seed=seed, markout_horizon=markout_horizon)
                ep = compute_episode_metrics(trace)
                episodes.append(ep)
                by_strategy[strat_name].append(ep)
                by_scen_strat[sc.name][strat_name].append(ep)

                if sc.name == featured_scenario and seed == featured_seed:
                    featured_traces[strat_name] = trace

    aggregates = {k: aggregate_metrics(v) for k, v in by_strategy.items()}
    by_scenario_agg = {
        sc_name: {s_name: aggregate_metrics(eps) for s_name, eps in s_map.items()}
        for sc_name, s_map in by_scen_strat.items()
    }
    wall_time = time.perf_counter() - t_start

    return AblationReport(
        seeds=seeds,
        episodes=episodes,
        aggregates=aggregates,
        by_scenario=by_scenario_agg,
        featured_traces=featured_traces,
        wall_time_sec=wall_time,
    )
