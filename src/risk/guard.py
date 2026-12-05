"""Unbypassable RiskGuard firewall enforcing inventory, drawdown, spread, and rate invariants."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from src.domain.ledger import PnLLedger
from src.domain.types import AgentAction, BookSnapshot, DesiredQuote


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Configuration for hard non-negotiable risk firewall limits."""

    max_inventory_lots: int = 100
    max_order_lots: int = 25
    max_drawdown_abs: Decimal = Decimal("4000.00")
    max_drawdown_pct: float = 0.04
    max_orders_per_step: int = 4
    min_spread_ticks: int = 1
    max_price_deviation_ticks: int = 400

    def __post_init__(self) -> None:
        if self.max_inventory_lots < 0:
            raise ValueError("max_inventory_lots must be >= 0")
        if self.max_order_lots < 0:
            raise ValueError("max_order_lots must be >= 0")
        if self.min_spread_ticks < 1:
            raise ValueError("min_spread_ticks must be >= 1")
        if self.max_price_deviation_ticks < 1:
            raise ValueError("max_price_deviation_ticks must be >= 1")


class RiskGuard:
    """Deterministic safety firewall between Strategy and Exchange LOB."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        self.max_inventory_lots = self.config.max_inventory_lots
        self._killed: bool = False
        self._last_step: int = -1
        self._orders_this_step: int = 0
        self._last_ref_mid_ticks: int | None = None

    def reset(self) -> None:
        self._killed = False
        self._last_step = -1
        self._orders_this_step = 0
        self._last_ref_mid_ticks = None

    @property
    def is_killed(self) -> bool:
        return self._killed

    @staticmethod
    def _sanitize_int(value: Any, *, allow_zero: bool) -> tuple[int | None, bool]:
        """Safely convert numeric input to bounded int; reject NaN/inf/bool/invalid."""
        if value is None or isinstance(value, bool):
            return None, value is not None
        try:
            if isinstance(value, Decimal):
                if not value.is_finite():
                    return None, True
                num = float(value)
            elif isinstance(value, (int, float)):
                num = float(value)
            else:
                return None, True
        except (TypeError, ValueError, OverflowError):
            return None, True

        if not math.isfinite(num):
            return None, True

        # Prevent extreme float overflow on round()
        if num > 1_000_000_000 or num < -1_000_000_000:
            rounded = 1_000_000_000 if num > 0 else -1_000_000_000
            was_clamped = True
        else:
            rounded = int(round(num))
            was_clamped = False

        if allow_zero:
            if rounded < 0:
                return 0, True
            return rounded, was_clamped
        if rounded <= 0:
            return None, True
        return rounded, was_clamped

    def _reference_mid(self, snapshot: BookSnapshot) -> int | None:
        mid = snapshot.mid_ticks
        if mid is not None and math.isfinite(mid) and mid >= 1.0:
            ref = int(round(mid))
            self._last_ref_mid_ticks = ref
            return ref
        return self._last_ref_mid_ticks

    def filter(
        self,
        quote: DesiredQuote,
        snapshot: BookSnapshot,
        ledger: PnLLedger,
        step: int,
    ) -> AgentAction:
        """Validate, clamp, or halt DesiredQuote into an invariant-safe AgentAction."""
        if step != self._last_step:
            self._last_step = step
            self._orders_this_step = 0

        flags: list[str] = []
        ref_mid = self._reference_mid(snapshot)
        mark_ticks = snapshot.mid_ticks if snapshot.mid_ticks is not None else ref_mid

        # 1. Drawdown kill-switch check (latching)
        if not self._killed:
            dd_abs = ledger.current_drawdown(mark_ticks)
            dd_pct = ledger.current_drawdown_pct(mark_ticks)
            if dd_abs >= self.config.max_drawdown_abs or dd_pct >= self.config.max_drawdown_pct:
                self._killed = True

        if self._killed:
            return AgentAction(
                bid_price_ticks=None,
                bid_size_lots=0,
                ask_price_ticks=None,
                ask_size_lots=0,
                halted=True,
                reason="drawdown_kill_switch",
                clamped_flags=("kill_switch",),
            )

        # 2. Sanitize raw prices & sizes against NaN/inf/invalid values
        bid_px, bad_bp = self._sanitize_int(quote.bid_price_ticks, allow_zero=False)
        ask_px, bad_ap = self._sanitize_int(quote.ask_price_ticks, allow_zero=False)
        bid_sz, bad_bs = self._sanitize_int(quote.bid_size_lots, allow_zero=True)
        ask_sz, bad_as = self._sanitize_int(quote.ask_size_lots, allow_zero=True)

        if bad_bp or bad_ap or bad_bs or bad_as:
            flags.append("sanitized_nonfinite_or_invalid")

        bid_sz = 0 if bid_sz is None or bid_px is None else bid_sz
        ask_sz = 0 if ask_sz is None or ask_px is None else ask_sz
        if bid_sz == 0:
            bid_px = None
        if ask_sz == 0:
            ask_px = None

        # 3. Clamp order sizes by per-order limit and remaining hard inventory capacity
        pos = ledger.position_lots
        max_inv = self.config.max_inventory_lots
        max_ord = self.config.max_order_lots

        buy_headroom = max(0, max_inv - pos)
        sell_headroom = max(0, max_inv + pos)

        clamped_bid_sz = min(bid_sz, max_ord, buy_headroom)
        if clamped_bid_sz != bid_sz:
            flags.append("clamped_bid_size")
        bid_sz = clamped_bid_sz
        if bid_sz == 0:
            bid_px = None

        clamped_ask_sz = min(ask_sz, max_ord, sell_headroom)
        if clamped_ask_sz != ask_sz:
            flags.append("clamped_ask_size")
        ask_sz = clamped_ask_sz
        if ask_sz == 0:
            ask_px = None

        # 4. Clamp extreme price deviations around reference mid
        if ref_mid is not None:
            lo = max(1, ref_mid - self.config.max_price_deviation_ticks)
            hi = ref_mid + self.config.max_price_deviation_ticks
            if bid_px is not None:
                c_bid = max(lo, min(hi, bid_px))
                if c_bid != bid_px:
                    flags.append("clamped_bid_price")
                    bid_px = c_bid
            if ask_px is not None:
                c_ask = max(lo, min(hi, ask_px))
                if c_ask != ask_px:
                    flags.append("clamped_ask_price")
                    ask_px = c_ask

        # 5. Enforce zero crossed quotes (bid_px < ask_px by >= min_spread_ticks)
        min_sp = self.config.min_spread_ticks
        if bid_px is not None and ask_px is not None and bid_sz > 0 and ask_sz > 0:
            if ask_px - bid_px < min_sp:
                flags.append("uncrossed_quote")
                mid = (bid_px + ask_px) // 2
                half_low = (min_sp + 1) // 2
                bid_px = max(1, mid - half_low)
                ask_px = bid_px + min_sp
                if ref_mid is not None:
                    # Ensure uncrossed prices remain inside valid deviation bounds if possible
                    lo = max(1, ref_mid - self.config.max_price_deviation_ticks)
                    hi = ref_mid + self.config.max_price_deviation_ticks
                    if ask_px > hi:
                        ask_px = max(lo + min_sp, hi)
                        bid_px = max(1, ask_px - min_sp)
                    elif bid_px < lo:
                        bid_px = lo
                        ask_px = bid_px + min_sp

        # 6. Rate limiting per step
        remaining_rate = max(0, self.config.max_orders_per_step - self._orders_this_step)
        needed = (1 if bid_sz > 0 else 0) + (1 if ask_sz > 0 else 0)
        if needed > remaining_rate:
            flags.append("rate_limited")
            if remaining_rate == 0:
                bid_px, bid_sz = None, 0
                ask_px, ask_sz = None, 0
            elif remaining_rate == 1 and bid_sz > 0 and ask_sz > 0:
                # Keep the inventory-reducing side
                if pos > 0:
                    bid_px, bid_sz = None, 0
                else:
                    ask_px, ask_sz = None, 0

        emitted = (1 if bid_sz > 0 else 0) + (1 if ask_sz > 0 else 0)
        self._orders_this_step += emitted

        halted = bid_sz == 0 and ask_sz == 0
        reason = quote.reason if not halted else (quote.reason or "risk_halted")

        return AgentAction(
            bid_price_ticks=bid_px,
            bid_size_lots=bid_sz,
            ask_price_ticks=ask_px,
            ask_size_lots=ask_sz,
            halted=halted,
            reason=reason,
            clamped_flags=tuple(flags),
        )
