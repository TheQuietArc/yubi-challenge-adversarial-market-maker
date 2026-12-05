"""Core domain types using integer tick/lot arithmetic and Decimal conversions."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Any


class Side(StrEnum):
    """Order or trade side."""

    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1

    @property
    def opposite(self) -> Side:
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(StrEnum):
    """Supported order execution types."""

    LIMIT = "LIMIT"
    MARKET = "MARKET"
    IOC = "IOC"


def ticks_to_decimal(ticks: int, tick_size: Decimal) -> Decimal:
    """Convert integer price ticks to exact Decimal price."""
    return Decimal(ticks) * tick_size


def decimal_to_ticks(price: Decimal, tick_size: Decimal) -> int:
    """Convert Decimal price to nearest integer ticks."""
    return int((price / tick_size).to_integral_value(rounding=ROUND_HALF_UP))


def lots_to_decimal(lots: int, lot_size: Decimal) -> Decimal:
    """Convert integer lot quantity to exact Decimal units."""
    return Decimal(lots) * lot_size


@dataclass(slots=True)
class Order:
    """Represents a single order in the Limit Order Book."""

    order_id: int
    owner_id: str
    side: Side
    price_ticks: int
    qty_lots: int
    order_type: OrderType = OrderType.LIMIT
    timestamp_step: int = 0
    seq_num: int = 0
    remaining_lots: int = field(init=False)
    is_spoof: bool = False

    def __post_init__(self) -> None:
        if self.qty_lots <= 0:
            raise ValueError(f"Order qty_lots must be positive, got {self.qty_lots}")
        if self.order_type is OrderType.LIMIT and self.price_ticks <= 0:
            raise ValueError(f"Limit order price_ticks must be positive, got {self.price_ticks}")
        self.remaining_lots = self.qty_lots


@dataclass(frozen=True, slots=True)
class Fill:
    """Immutable execution fill record."""

    fill_id: int
    maker_order_id: int
    taker_order_id: int
    maker_id: str
    taker_id: str
    taker_side: Side
    price_ticks: int
    qty_lots: int
    timestamp_step: int


@dataclass(frozen=True, slots=True)
class BookLevel:
    """Aggregated depth at a single price level."""

    price_ticks: int
    total_lots: int
    order_count: int


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Point-in-time Limit Order Book snapshot visible to agents."""

    timestamp_step: int
    best_bid_ticks: int | None
    best_ask_ticks: int | None
    best_bid_lots: int
    best_ask_lots: int
    bid_levels: tuple[BookLevel, ...]
    ask_levels: tuple[BookLevel, ...]
    last_trade_ticks: int | None = None
    last_trade_lots: int = 0
    last_trade_side: Side | None = None
    step_buy_volume_lots: int = 0
    step_sell_volume_lots: int = 0
    step_fills: tuple[Fill, ...] = ()

    @property
    def spread_ticks(self) -> int | None:
        if self.best_bid_ticks is None or self.best_ask_ticks is None:
            return None
        return self.best_ask_ticks - self.best_bid_ticks

    @property
    def mid_ticks(self) -> float | None:
        if self.best_bid_ticks is not None and self.best_ask_ticks is not None:
            return 0.5 * (self.best_bid_ticks + self.best_ask_ticks)
        if self.best_bid_ticks is not None:
            return float(self.best_bid_ticks)
        if self.best_ask_ticks is not None:
            return float(self.best_ask_ticks)
        if self.last_trade_ticks is not None:
            return float(self.last_trade_ticks)
        return None


@dataclass(frozen=True, slots=True)
class DesiredQuote:
    """Unvalidated strategy quoting output (may contain floats/NaNs before RiskGuard)."""

    bid_price_ticks: Any
    bid_size_lots: Any
    ask_price_ticks: Any
    ask_size_lots: Any
    reason: str = ""


@dataclass(frozen=True, slots=True)
class AgentAction:
    """Validated, invariant-preserving quoting action emitted by RiskGuard."""

    bid_price_ticks: int | None
    bid_size_lots: int
    ask_price_ticks: int | None
    ask_size_lots: int
    halted: bool = False
    reason: str = ""
    clamped_flags: tuple[str, ...] = ()
