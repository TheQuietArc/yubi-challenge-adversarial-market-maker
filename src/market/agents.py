"""Pluggable adversarial counterparty agents and regime controller."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from src.domain.types import Fill, OrderType, Side
from src.market.lob import LimitOrderBook


@dataclass(slots=True)
class MarketRegimeState:
    """Latent fundamental market state (hidden from market-making agents)."""

    fair_ticks: float
    anchor_ticks: float
    base_sigma_ticks: float
    current_sigma_ticks: float
    mean_reversion: float = 0.002
    vol_shock_remaining: int = 0
    in_drought: bool = False
    upcoming_jump_ticks: float = 0.0
    upcoming_jump_countdown: int = 0
    step_index: int = 0
    fair_history: list[float] = field(default_factory=list)


class CounterpartyAgent(ABC):
    """Base class for simulated exchange counterparties."""

    owner_id: str

    @abstractmethod
    def act(
        self,
        lob: LimitOrderBook,
        regime: MarketRegimeState,
        rng: np.random.Generator,
        step: int,
    ) -> list[Fill]:
        """Generate orders/cancellations and return fills produced."""


class VolatilityShockRegime(CounterpartyAgent):
    """Drives latent jump-diffusion fair value, volatility spikes, and liquidity droughts."""

    def __init__(
        self,
        vol_shock_prob: float = 0.01,
        vol_shock_mult: float = 2.5,
        vol_shock_duration: int = 60,
        jump_prob: float = 0.025,
        jump_std_ticks: float = 6.0,
        drought_prob: float = 0.10,
        owner_id: str = "regime_engine",
    ) -> None:
        self.owner_id = owner_id
        self.vol_shock_prob = vol_shock_prob
        self.vol_shock_mult = vol_shock_mult
        self.vol_shock_duration = vol_shock_duration
        self.jump_prob = jump_prob
        self.jump_std_ticks = jump_std_ticks
        self.drought_prob = drought_prob

    def act(
        self,
        lob: LimitOrderBook,
        regime: MarketRegimeState,
        rng: np.random.Generator,
        step: int,
    ) -> list[Fill]:
        # Volatility regime transitions
        if regime.vol_shock_remaining > 0:
            regime.vol_shock_remaining -= 1
            if regime.vol_shock_remaining == 0:
                regime.current_sigma_ticks = regime.base_sigma_ticks
                regime.in_drought = False
        elif rng.random() < self.vol_shock_prob:
            regime.vol_shock_remaining = self.vol_shock_duration
            regime.current_sigma_ticks = regime.base_sigma_ticks * self.vol_shock_mult

        # Liquidity drought (more likely during vol shock)
        effective_drought_prob = self.drought_prob * (2.0 if regime.vol_shock_remaining > 0 else 1.0)
        regime.in_drought = bool(rng.random() < min(0.85, effective_drought_prob))

        # Schedule or execute fundamental jump (gives InformedMomentumSweeper 1-step lead)
        jump = 0.0
        if regime.upcoming_jump_countdown > 0:
            regime.upcoming_jump_countdown -= 1
            if regime.upcoming_jump_countdown == 0:
                jump = regime.upcoming_jump_ticks
                regime.upcoming_jump_ticks = 0.0
        elif rng.random() < self.jump_prob:
            # Magnitude >= 3 ticks so jumps are meaningful
            raw_j = float(rng.normal(0.0, self.jump_std_ticks))
            if abs(raw_j) < 2.5:
                raw_j = 2.5 if raw_j >= 0 else -2.5
            regime.upcoming_jump_ticks = raw_j
            regime.upcoming_jump_countdown = 1

        # Diffusive move + mean reversion + realized jump
        mr = regime.mean_reversion * (regime.anchor_ticks - regime.fair_ticks)
        diffusion = float(rng.normal(0.0, regime.current_sigma_ticks))
        regime.fair_ticks = max(20.0, regime.fair_ticks + mr + diffusion + jump)
        regime.step_index = step
        regime.fair_history.append(regime.fair_ticks)
        return []


class NoiseTrader(CounterpartyAgent):
    """Random buy/sell Poisson/Bernoulli flow and background liquidity provider."""

    def __init__(
        self,
        arrival_rate: float = 0.65,
        owner_id: str = "noise_trader",
        max_resting_orders: int = 18,
    ) -> None:
        self.owner_id = owner_id
        self.arrival_rate = arrival_rate
        self.max_resting_orders = max_resting_orders

    def act(
        self,
        lob: LimitOrderBook,
        regime: MarketRegimeState,
        rng: np.random.Generator,
        step: int,
    ) -> list[Fill]:
        fills: list[Fill] = []

        # Trim stale noise orders so book stays bounded and fresh around fair value
        existing = lob.owner_order_ids(self.owner_id)
        if regime.in_drought:
            # During liquidity drought, background LPs pull quotes aggressively
            for oid in existing[: max(0, len(existing) - 2)]:
                lob.cancel_order(oid)
        elif len(existing) > self.max_resting_orders:
            for oid in existing[: len(existing) - self.max_resting_orders]:
                lob.cancel_order(oid)

        fair = int(round(regime.fair_ticks))

        # Replenish passive background deeper-book liquidity unless in severe drought
        if not regime.in_drought:
            levels_to_seed = 2 if regime.vol_shock_remaining == 0 else 1
            for _ in range(levels_to_seed):
                offset = int(rng.integers(4, 11))
                qty = int(rng.integers(4, 12))
                side = Side.BUY if rng.random() < 0.5 else Side.SELL
                px = max(1, fair - offset) if side is Side.BUY else fair + offset
                _, f = lob.submit_order(
                    owner_id=self.owner_id,
                    side=side,
                    price_ticks=px,
                    qty_lots=qty,
                    order_type=OrderType.LIMIT,
                    timestamp_step=step,
                )
                fills.extend(f)

        # Uninformed noise market/IOC demand paying the spread
        if rng.random() < self.arrival_rate:
            n_trades = 1 + int(rng.random() < 0.55) + int(rng.random() < 0.25)
            for _ in range(n_trades):
                side = Side.BUY if rng.random() < 0.5 else Side.SELL
                qty = int(rng.integers(2, 7))
                _, f = lob.submit_order(
                    owner_id=self.owner_id,
                    side=side,
                    price_ticks=0,
                    qty_lots=qty,
                    order_type=OrderType.MARKET,
                    timestamp_step=step,
                )
                fills.extend(f)

        return fills


class InformedMomentumSweeper(CounterpartyAgent):
    """Trades aggressively ahead of imminent fundamental jumps (adverse selection)."""

    def __init__(
        self,
        activity_rate: float = 0.20,
        owner_id: str = "informed_sweeper",
    ) -> None:
        self.owner_id = owner_id
        self.activity_rate = activity_rate

    def act(
        self,
        lob: LimitOrderBook,
        regime: MarketRegimeState,
        rng: np.random.Generator,
        step: int,
    ) -> list[Fill]:
        fills: list[Fill] = []
        has_imminent_jump = (
            regime.upcoming_jump_countdown > 0 and abs(regime.upcoming_jump_ticks) >= 2.0
        )

        # Informed traders cluster around upcoming jumps and momentum bursts
        trigger = has_imminent_jump or (rng.random() < self.activity_rate * 0.25)
        if not trigger:
            return fills

        if has_imminent_jump:
            # Sweep the profitable side ahead of the fundamental jump
            if rng.random() > min(0.95, 0.25 + 1.8 * self.activity_rate):
                return fills
            side = Side.BUY if regime.upcoming_jump_ticks > 0 else Side.SELL
            sweep_lots = int(rng.integers(5, 14))
        else:
            # Momentum continuation following recent fair-value drift
            if len(regime.fair_history) >= 4:
                drift = regime.fair_history[-1] - regime.fair_history[-4]
            else:
                drift = 0.0
            if abs(drift) < 1.5:
                return fills
            side = Side.BUY if drift > 0 else Side.SELL
            sweep_lots = int(rng.integers(4, 10))

        # Aggressive IOC capped near fair value + expected jump
        fair_target = regime.fair_ticks + regime.upcoming_jump_ticks
        limit_px = max(1, int(round(fair_target + (4 if side is Side.BUY else -4))))
        _, f = lob.submit_order(
            owner_id=self.owner_id,
            side=side,
            price_ticks=limit_px,
            qty_lots=sweep_lots,
            order_type=OrderType.IOC,
            timestamp_step=step,
        )
        fills.extend(f)
        return fills


class LatencySnipingBot(CounterpartyAgent):
    """Picks off stale resting quotes whenever fair value diverges past quote price."""

    def __init__(
        self,
        snipe_rate: float = 0.20,
        edge_threshold_ticks: float = 1.2,
        owner_id: str = "latency_sniper",
    ) -> None:
        self.owner_id = owner_id
        self.snipe_rate = snipe_rate
        self.edge_threshold_ticks = edge_threshold_ticks

    def act(
        self,
        lob: LimitOrderBook,
        regime: MarketRegimeState,
        rng: np.random.Generator,
        step: int,
    ) -> list[Fill]:
        fills: list[Fill] = []
        if rng.random() > min(0.95, self.snipe_rate * 2.2):
            return fills

        fair = regime.fair_ticks
        best_ask = lob.best_ask()
        best_bid = lob.best_bid()

        # Snipe underpriced ask
        if best_ask is not None and best_ask < fair - self.edge_threshold_ticks:
            snipe_qty = min(max(1, lob.best_ask_lots()), int(rng.integers(4, 14)))
            _, f = lob.submit_order(
                owner_id=self.owner_id,
                side=Side.BUY,
                price_ticks=max(1, int(np.floor(fair))),
                qty_lots=snipe_qty,
                order_type=OrderType.IOC,
                timestamp_step=step,
            )
            fills.extend(f)

        # Snipe overpriced bid
        if best_bid is not None and best_bid > fair + self.edge_threshold_ticks:
            snipe_qty = min(max(1, lob.best_bid_lots()), int(rng.integers(4, 14)))
            _, f = lob.submit_order(
                owner_id=self.owner_id,
                side=Side.SELL,
                price_ticks=max(1, int(np.ceil(fair))),
                qty_lots=snipe_qty,
                order_type=OrderType.IOC,
                timestamp_step=step,
            )
            fills.extend(f)

        return fills


class QuoteStufferSpoofer(CounterpartyAgent):
    """Injects bursty one-sided top-of-book spoof orders and cancels them before fill."""

    def __init__(
        self,
        spoof_rate: float = 0.10,
        owner_id: str = "quote_spoofer",
    ) -> None:
        self.owner_id = owner_id
        self.spoof_rate = spoof_rate
        self._last_spoof_side: Side | None = None

    def act(
        self,
        lob: LimitOrderBook,
        regime: MarketRegimeState,
        rng: np.random.Generator,
        step: int,
    ) -> list[Fill]:
        fills: list[Fill] = []

        # Always cancel previous step's spoof orders immediately (classic layering/spoofing)
        lob.cancel_all_for_owner(self.owner_id)

        if rng.random() >= self.spoof_rate:
            self._last_spoof_side = None
            return fills

        spoof_side = Side.BUY if rng.random() < 0.5 else Side.SELL
        self._last_spoof_side = spoof_side
        b_bid = lob.best_bid()
        b_ask = lob.best_ask()
        fair = int(round(regime.fair_ticks))

        # Place large non-marketable spoof wall 1-2 ticks behind BBO to distort book imbalance/OFI
        for layer in (1, 2):
            qty = int(rng.integers(20, 45))
            if spoof_side is Side.BUY:
                ref = b_bid if b_bid is not None else fair - 1
                px = max(1, ref - layer)
            else:
                ref = b_ask if b_ask is not None else fair + 1
                px = ref + layer
            _, f = lob.submit_order(
                owner_id=self.owner_id,
                side=spoof_side,
                price_ticks=px,
                qty_lots=qty,
                order_type=OrderType.LIMIT,
                timestamp_step=step,
                is_spoof=True,
            )
            fills.extend(f)

        # Occasionally nibble opposite side to trick naive OFI followers
        if rng.random() < 0.35:
            opp = spoof_side.opposite
            _, f = lob.submit_order(
                owner_id=self.owner_id,
                side=opp,
                price_ticks=0,
                qty_lots=int(rng.integers(1, 3)),
                order_type=OrderType.MARKET,
                timestamp_step=step,
            )
            fills.extend(f)

        return fills


class CompetingTightMM:
    """Strictly causal competing market-maker quoting tight ±1..±2 tick depth on public state."""

    def __init__(
        self,
        quote_lots: int = 12,
        tight_half_spread_ticks: int = 1,
        wide_half_spread_ticks: int = 2,
        tight_prob: float = 0.70,
        owner_id: str = "competing_mm",
    ) -> None:
        self.owner_id = owner_id
        self.quote_lots = max(0, quote_lots)
        self.tight_half_spread_ticks = max(1, tight_half_spread_ticks)
        self.wide_half_spread_ticks = max(self.tight_half_spread_ticks, wide_half_spread_ticks)
        self.tight_prob = tight_prob
        self._last_pub_mid: float = 10000.0

    def reset(self) -> None:
        self._last_pub_mid = 10000.0

    def quote_from_public_snapshot(
        self,
        lob: LimitOrderBook,
        mid_ticks: float | None,
        last_trade_ticks: int | None,
        rng: np.random.Generator,
        step: int,
    ) -> list[Fill]:
        """Cancel-replace tight quotes using ONLY non-self public state (zero lookahead)."""
        if self.quote_lots <= 0:
            return []

        if mid_ticks is not None:
            self._last_pub_mid = 0.4 * self._last_pub_mid + 0.6 * mid_ticks
        if last_trade_ticks is not None:
            self._last_pub_mid = 0.6 * self._last_pub_mid + 0.4 * float(last_trade_ticks)

        ref = int(round(self._last_pub_mid))
        half = (
            self.tight_half_spread_ticks
            if rng.random() < self.tight_prob
            else self.wide_half_spread_ticks
        )
        bid_px = max(1, ref - half)
        ask_px = max(bid_px + 2, ref + half)

        fills: list[Fill] = []
        _, fb = lob.submit_order(
            owner_id=self.owner_id,
            side=Side.BUY,
            price_ticks=bid_px,
            qty_lots=self.quote_lots,
            order_type=OrderType.LIMIT,
            timestamp_step=step,
        )
        fills.extend(fb)
        _, fa = lob.submit_order(
            owner_id=self.owner_id,
            side=Side.SELL,
            price_ticks=ask_px,
            qty_lots=self.quote_lots,
            order_type=OrderType.LIMIT,
            timestamp_step=step,
        )
        fills.extend(fa)
        return fills
