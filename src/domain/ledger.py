"""Exact Decimal & FIFO tick/lot PnL and position ledger."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from decimal import Decimal

from .types import Fill, Side


@dataclass(slots=True)
class _OpenLot:
    qty_lots: int
    price_ticks: int


@dataclass(slots=True)
class PnLLedger:
    """Exact Decimal accounting ledger using FIFO lot matching (zero float drift)."""

    tick_size: Decimal = Decimal("0.01")
    lot_size: Decimal = Decimal("1")
    initial_cash: Decimal = Decimal("100000.00")
    owner_id: str = "mm_agent"

    cash: Decimal = field(init=False)
    position_lots: int = field(default=0, init=False)
    realized_pnl: Decimal = field(default=Decimal("0"), init=False)
    total_volume_lots: int = field(default=0, init=False)
    maker_fills: int = field(default=0, init=False)
    taker_fills: int = field(default=0, init=False)
    peak_equity: Decimal = field(init=False)
    max_drawdown: Decimal = field(default=Decimal("0"), init=False)
    max_drawdown_pct: float = field(default=0.0, init=False)
    _open_lots: deque[_OpenLot] = field(default_factory=deque, init=False)
    _open_cost_tick_lots: int = field(default=0, init=False)
    _last_mark_ticks: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.tick_size = Decimal(self.tick_size)
        self.lot_size = Decimal(self.lot_size)
        self.initial_cash = Decimal(self.initial_cash)
        self.cash = self.initial_cash
        self.peak_equity = self.initial_cash

    @property
    def unit_multiplier(self) -> Decimal:
        """Value of 1 tick * 1 lot in currency units."""
        return self.tick_size * self.lot_size

    def apply_fill(self, fill: Fill) -> None:
        """Apply an execution fill if our owner_id participated as maker or taker."""
        if fill.maker_id == self.owner_id and fill.taker_id == self.owner_id:
            # Self-trade: net zero cash/inventory change
            return

        if fill.maker_id == self.owner_id:
            side = fill.taker_side.opposite
            self.maker_fills += 1
        elif fill.taker_id == self.owner_id:
            side = fill.taker_side
            self.taker_fills += 1
        else:
            return

        qty = fill.qty_lots
        px_ticks = fill.price_ticks
        notional = Decimal(qty * px_ticks) * self.unit_multiplier
        self.total_volume_lots += qty
        self._last_mark_ticks = px_ticks

        if side is Side.BUY:
            self.cash -= notional
            self._apply_signed_trade(qty, px_ticks)
        else:
            self.cash += notional
            self._apply_signed_trade(-qty, px_ticks)

    def _apply_signed_trade(self, signed_qty: int, price_ticks: int) -> None:
        """Update position and exact FIFO realized PnL without division."""
        if signed_qty == 0:
            return

        # Adding to flat or same-direction position
        if self.position_lots == 0 or (self.position_lots > 0) == (signed_qty > 0):
            abs_q = abs(signed_qty)
            self._open_lots.append(_OpenLot(qty_lots=abs_q, price_ticks=price_ticks))
            self._open_cost_tick_lots += abs_q * price_ticks
            self.position_lots += signed_qty
            return

        # Closing / flipping existing opposite position
        remaining = abs(signed_qty)
        closing_sign = 1 if self.position_lots > 0 else -1
        while remaining > 0 and self._open_lots:
            head = self._open_lots[0]
            matched = min(remaining, head.qty_lots)
            # If long (+1), closing is SELL: profit = (price_ticks - head.price_ticks) * matched
            # If short (-1), closing is BUY: profit = (head.price_ticks - price_ticks) * matched
            pnl_tick_lots = closing_sign * (price_ticks - head.price_ticks) * matched
            self.realized_pnl += Decimal(pnl_tick_lots) * self.unit_multiplier
            self._open_cost_tick_lots -= matched * head.price_ticks
            head.qty_lots -= matched
            remaining -= matched
            if head.qty_lots == 0:
                self._open_lots.popleft()

        self.position_lots += signed_qty

        # Any leftover quantity opens a new position in the opposite direction
        if remaining > 0:
            self._open_lots.append(_OpenLot(qty_lots=remaining, price_ticks=price_ticks))
            self._open_cost_tick_lots += remaining * price_ticks

    def mark_price_decimal(self, mark_ticks: float | int | Decimal | None) -> Decimal:
        """Convert a mark price in ticks to exact Decimal (with 0.5 tick granularity for mid)."""
        if mark_ticks is None:
            if self._last_mark_ticks is not None:
                return Decimal(self._last_mark_ticks) * self.tick_size
            return Decimal("0")
        if isinstance(mark_ticks, Decimal):
            return mark_ticks * self.tick_size
        if isinstance(mark_ticks, int):
            return Decimal(mark_ticks) * self.tick_size
        # Convert float half-ticks cleanly: e.g. 10000.5 -> Decimal("10000.5")
        return Decimal(str(mark_ticks)) * self.tick_size

    def unrealized_pnl(self, mark_ticks: float | int | Decimal | None) -> Decimal:
        """Compute exact unrealized PnL against mark_ticks."""
        if self.position_lots == 0:
            return Decimal("0")
        mark_px = self.mark_price_decimal(mark_ticks)
        pos_val = Decimal(self.position_lots) * self.lot_size * mark_px
        signed_cost = (
            Decimal(self._open_cost_tick_lots if self.position_lots > 0 else -self._open_cost_tick_lots)
            * self.unit_multiplier
        )
        return pos_val - signed_cost

    def equity(self, mark_ticks: float | int | Decimal | None) -> Decimal:
        """Compute total account equity = cash + mark-to-market position."""
        mark_px = self.mark_price_decimal(mark_ticks)
        return self.cash + Decimal(self.position_lots) * self.lot_size * mark_px

    def total_pnl(self, mark_ticks: float | int | Decimal | None) -> Decimal:
        """Total PnL = equity - initial_cash (equals realized + unrealized exactly)."""
        return self.equity(mark_ticks) - self.initial_cash

    def update_mark(self, mark_ticks: float | int | Decimal | None) -> Decimal:
        """Update peak equity and drawdown trackers, returning current equity."""
        eq = self.equity(mark_ticks)
        if eq > self.peak_equity:
            self.peak_equity = eq
        dd = self.peak_equity - eq
        if dd > self.max_drawdown:
            self.max_drawdown = dd
        if self.peak_equity > Decimal("0"):
            dd_pct = float(dd / self.peak_equity)
            if dd_pct > self.max_drawdown_pct:
                self.max_drawdown_pct = dd_pct
        return eq

    def current_drawdown(self, mark_ticks: float | int | Decimal | None) -> Decimal:
        """Current peak-to-trough dollar drawdown."""
        eq = self.equity(mark_ticks)
        return max(Decimal("0"), self.peak_equity - eq)

    def current_drawdown_pct(self, mark_ticks: float | int | Decimal | None) -> float:
        """Current peak-to-trough fractional drawdown."""
        if self.peak_equity <= Decimal("0"):
            return 0.0
        return float(self.current_drawdown(mark_ticks) / self.peak_equity)
