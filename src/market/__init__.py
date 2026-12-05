"""Event-driven Limit Order Book and adversarial counterparty simulator."""

from .agents import (
    CompetingTightMM,
    CounterpartyAgent,
    InformedMomentumSweeper,
    LatencySnipingBot,
    MarketRegimeState,
    NoiseTrader,
    QuoteStufferSpoofer,
    VolatilityShockRegime,
)
from .lob import LimitOrderBook
from .simulator import MarketSimulator, ScenarioConfig, SimulationTrace, StepRecord

__all__ = [
    "CompetingTightMM",
    "CounterpartyAgent",
    "InformedMomentumSweeper",
    "LatencySnipingBot",
    "LimitOrderBook",
    "MarketRegimeState",
    "MarketSimulator",
    "NoiseTrader",
    "QuoteStufferSpoofer",
    "ScenarioConfig",
    "SimulationTrace",
    "StepRecord",
    "VolatilityShockRegime",
]
