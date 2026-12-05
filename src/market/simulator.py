"""Event-driven market simulator orchestrating MM strategies and adversarial flow."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Protocol

import numpy as np

from src.domain.ledger import PnLLedger
from src.domain.types import AgentAction, BookSnapshot, DesiredQuote, Fill, OrderType, Side
from src.market.agents import (
    CompetingTightMM,
    CounterpartyAgent,
    InformedMomentumSweeper,
    LatencySnipingBot,
    MarketRegimeState,
    NoiseTrader,
    QuoteStufferSpoofer,
    VolatilityShockRegime,
)
from src.market.lob import LimitOrderBook


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Configuration for a reproducible adversarial market simulation scenario."""

    name: str
    description: str = ""
    n_steps: int = 2000
    initial_mid_ticks: int = 10000
    tick_size: Decimal = Decimal("0.01")
    lot_size: Decimal = Decimal("1")
    initial_cash: Decimal = Decimal("100000.00")
    base_sigma_ticks: float = 1.8
    mean_reversion: float = 0.002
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


class StrategyProtocol(Protocol):
    name: str

    def reset(self) -> None: ...

    def on_step(
        self,
        snapshot: BookSnapshot,
        ledger: PnLLedger,
        mm_fills: list[Fill],
    ) -> tuple[DesiredQuote, float]:
        """Return (DesiredQuote, p_toxic)."""
        ...


class RiskGuardProtocol(Protocol):
    def reset(self) -> None: ...

    def filter(
        self,
        quote: DesiredQuote,
        snapshot: BookSnapshot,
        ledger: PnLLedger,
        step: int,
    ) -> AgentAction: ...


@dataclass(slots=True)
class StepRecord:
    """Compact per-step telemetry for evaluation and HTML tear-sheet plotting."""

    step: int
    fair_ticks: float
    mid_ticks: float
    spread_ticks: int
    inventory_lots: int
    equity: float
    pnl: float
    p_toxic: float
    halted: bool
    bid_px: int | None
    ask_px: int | None
    bid_sz: int
    ask_sz: int
    mm_fill_lots: int
    decision_ns: int


@dataclass(slots=True)
class SimulationTrace:
    """Complete output of a single seeded strategy-scenario run."""

    scenario_name: str
    strategy_name: str
    seed: int
    ledger: PnLLedger
    records: list[StepRecord] = field(default_factory=list)
    adverse_selection_ticks_total: float = 0.0
    adverse_selection_lots_total: int = 0
    total_quoted_lots: int = 0
    total_filled_lots: int = 0
    invariant_violations: list[str] = field(default_factory=list)


class MarketSimulator:
    """Deterministic seeded event-driven market simulator."""

    def __init__(self, scenario: ScenarioConfig) -> None:
        self.scenario = scenario

    def _build_counterparties(self) -> tuple[VolatilityShockRegime, list[CounterpartyAgent]]:
        sc = self.scenario
        vol_regime = VolatilityShockRegime(
            vol_shock_prob=sc.vol_shock_prob,
            vol_shock_mult=sc.vol_shock_mult,
            vol_shock_duration=sc.vol_shock_duration,
            jump_prob=sc.jump_prob,
            jump_std_ticks=sc.jump_std_ticks,
            drought_prob=sc.drought_prob,
        )
        agents: list[CounterpartyAgent] = [
            NoiseTrader(arrival_rate=sc.noise_rate),
            InformedMomentumSweeper(activity_rate=sc.informed_rate),
            QuoteStufferSpoofer(spoof_rate=sc.spoofer_rate),
            LatencySnipingBot(snipe_rate=sc.sniper_rate),
        ]
        return vol_regime, agents

    def run(
        self,
        strategy: StrategyProtocol,
        risk_guard: RiskGuardProtocol,
        seed: int,
        markout_horizon: int = 3,
    ) -> SimulationTrace:
        """Execute a complete deterministic simulation for one strategy and seed."""
        rng = np.random.default_rng(seed)
        sc = self.scenario
        lob = LimitOrderBook()
        ledger = PnLLedger(
            tick_size=sc.tick_size,
            lot_size=sc.lot_size,
            initial_cash=sc.initial_cash,
            owner_id="mm_agent",
        )
        strategy.reset()
        risk_guard.reset()

        regime = MarketRegimeState(
            fair_ticks=float(sc.initial_mid_ticks),
            anchor_ticks=float(sc.initial_mid_ticks),
            base_sigma_ticks=sc.base_sigma_ticks,
            current_sigma_ticks=sc.base_sigma_ticks,
            mean_reversion=sc.mean_reversion,
            fair_history=[float(sc.initial_mid_ticks)],
        )

        vol_regime, agents = self._build_counterparties()
        competing_mm = (
            CompetingTightMM(
                quote_lots=sc.competing_mm_lots,
                tight_half_spread_ticks=sc.competing_mm_tight_half,
                wide_half_spread_ticks=sc.competing_mm_wide_half,
                tight_prob=sc.competing_mm_tight_prob,
            )
            if sc.competing_mm_lots > 0
            else None
        )
        # Seed initial book depth so step 0 has valid BBO
        for offset in (1, 2, 3):
            lob.submit_order("noise_trader", Side.BUY, sc.initial_mid_ticks - offset, 10, timestamp_step=0)
            lob.submit_order("noise_trader", Side.SELL, sc.initial_mid_ticks + offset, 10, timestamp_step=0)

        trace = SimulationTrace(
            scenario_name=sc.name,
            strategy_name=strategy.name,
            seed=seed,
            ledger=ledger,
        )

        last_mm_fills: list[Fill] = []
        # Pending MM fills for post-fill adverse selection measurement:
        # (target_eval_step, side_sign, fill_price_ticks, qty_lots)
        pending_markouts: list[tuple[int, int, int, int]] = []
        fair_by_step: list[float] = []

        for step in range(sc.n_steps):
            lob.begin_step()
            # Cancel prior step MM & competing MM quotes before reading non-self public book
            lob.cancel_all_for_owner("mm_agent")
            if competing_mm is not None:
                lob.cancel_all_for_owner(competing_mm.owner_id)
            step_mm_fills: list[Fill] = []

            # Causal competing MM updates resting quotes from non-self public state (zero lookahead)
            if competing_mm is not None:
                ext_snap = lob.snapshot(timestamp_step=step, depth=1)
                competing_mm.quote_from_public_snapshot(
                    lob, ext_snap.mid_ticks, ext_snap.last_trade_ticks, rng, step
                )

            snapshot = lob.snapshot(timestamp_step=step, depth=5)

            # 1. Strategy + RiskGuard decision (timed in nanoseconds for latency telemetry)
            t0 = time.perf_counter_ns()
            desired, p_toxic = strategy.on_step(snapshot, ledger, last_mm_fills)
            action = risk_guard.filter(desired, snapshot, ledger, step)
            t1 = time.perf_counter_ns()

            # Verify runtime safety invariants on emitted action
            if action.bid_size_lots > 0 and action.ask_size_lots > 0:
                if action.bid_price_ticks is None or action.ask_price_ticks is None:
                    trace.invariant_violations.append(f"step={step}: missing quote price with positive size")
                elif action.bid_price_ticks >= action.ask_price_ticks:
                    trace.invariant_violations.append(
                        f"step={step}: crossed quote bid={action.bid_price_ticks} >= ask={action.ask_price_ticks}"
                    )

            # 2. Submit new MM resting orders
            if not action.halted:
                if action.bid_size_lots > 0 and action.bid_price_ticks is not None:
                    trace.total_quoted_lots += action.bid_size_lots
                    _, f_b = lob.submit_order(
                        owner_id="mm_agent",
                        side=Side.BUY,
                        price_ticks=action.bid_price_ticks,
                        qty_lots=action.bid_size_lots,
                        order_type=OrderType.LIMIT,
                        timestamp_step=step,
                    )
                    step_mm_fills.extend(f_b)
                if action.ask_size_lots > 0 and action.ask_price_ticks is not None:
                    trace.total_quoted_lots += action.ask_size_lots
                    _, f_a = lob.submit_order(
                        owner_id="mm_agent",
                        side=Side.SELL,
                        price_ticks=action.ask_price_ticks,
                        qty_lots=action.ask_size_lots,
                        order_type=OrderType.LIMIT,
                        timestamp_step=step,
                    )
                    step_mm_fills.extend(f_a)

            # 3. Evolve latent regime & run adversarial counterparties
            vol_regime.act(lob, regime, rng, step)
            for agent in agents:
                agent_fills = agent.act(lob, regime, rng, step)
                for fill in agent_fills:
                    if fill.maker_id == "mm_agent" or fill.taker_id == "mm_agent":
                        step_mm_fills.append(fill)

            # 4. Exact Decimal ledger settlement
            mm_fill_lots = 0
            for fill in step_mm_fills:
                ledger.apply_fill(fill)
                if fill.maker_id == "mm_agent" and fill.taker_id != "mm_agent":
                    mm_fill_lots += fill.qty_lots
                    mm_side_sign = fill.taker_side.opposite.sign
                    pending_markouts.append(
                        (step + markout_horizon, mm_side_sign, fill.price_ticks, fill.qty_lots)
                    )
                elif fill.taker_id == "mm_agent" and fill.maker_id != "mm_agent":
                    mm_fill_lots += fill.qty_lots
                    mm_side_sign = fill.taker_side.sign
                    pending_markouts.append(
                        (step + markout_horizon, mm_side_sign, fill.price_ticks, fill.qty_lots)
                    )

            trace.total_filled_lots += mm_fill_lots
            last_mm_fills = step_mm_fills

            # Record fair value for adverse selection markout evaluation
            fair_by_step.append(regime.fair_ticks)
            while pending_markouts and pending_markouts[0][0] <= step:
                _, s_sign, f_px, q_lots = pending_markouts.pop(0)
                # Adverse selection cost = how much price moved AGAINST our fill after execution
                # If MM bought (+1) at f_px and fair drops to f_t < f_px, adverse cost = (f_px - f_t) > 0
                adverse_ticks = s_sign * (f_px - regime.fair_ticks)
                trace.adverse_selection_ticks_total += adverse_ticks * q_lots
                trace.adverse_selection_lots_total += q_lots

            # Check hard inventory invariant
            max_inv = getattr(risk_guard, "max_inventory_lots", None)
            if max_inv is not None and abs(ledger.position_lots) > max_inv:
                trace.invariant_violations.append(
                    f"step={step}: inventory {ledger.position_lots} exceeded cap {max_inv}"
                )

            # 5. Mark-to-market update
            post_snap = lob.snapshot(timestamp_step=step, depth=1)
            mark_ticks = post_snap.mid_ticks if post_snap.mid_ticks is not None else regime.fair_ticks
            eq = ledger.update_mark(mark_ticks)
            pnl = eq - ledger.initial_cash

            spread = (
                (action.ask_price_ticks - action.bid_price_ticks)
                if (action.bid_price_ticks is not None and action.ask_price_ticks is not None and not action.halted)
                else 0
            )
            trace.records.append(
                StepRecord(
                    step=step,
                    fair_ticks=regime.fair_ticks,
                    mid_ticks=float(mark_ticks),
                    spread_ticks=spread,
                    inventory_lots=ledger.position_lots,
                    equity=float(eq),
                    pnl=float(pnl),
                    p_toxic=float(p_toxic),
                    halted=action.halted,
                    bid_px=action.bid_price_ticks,
                    ask_px=action.ask_price_ticks,
                    bid_sz=action.bid_size_lots,
                    ask_sz=action.ask_size_lots,
                    mm_fill_lots=mm_fill_lots,
                    decision_ns=t1 - t0,
                )
            )

        return trace
