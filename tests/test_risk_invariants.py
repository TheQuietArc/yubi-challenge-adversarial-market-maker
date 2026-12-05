"""Property-based Hypothesis tests proving RiskGuard safety invariants under extreme fuzzing."""

from __future__ import annotations

import math
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from src.domain.ledger import PnLLedger
from src.domain.types import BookSnapshot, DesiredQuote, Fill, Side
from src.risk.guard import RiskConfig, RiskGuard

fuzz_values = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1_000_000, max_value=1_000_000),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=8),
)


@settings(max_examples=250, deadline=None)
@given(
    bid_px=fuzz_values,
    ask_px=fuzz_values,
    bid_sz=fuzz_values,
    ask_sz=fuzz_values,
    pos_lots=st.integers(min_value=-100, max_value=100),
    best_bid=st.one_of(st.none(), st.integers(min_value=500, max_value=20_000)),
    spread=st.integers(min_value=1, max_value=50),
)
def test_risk_guard_never_emits_crossed_or_oversized_quotes(
    bid_px: object,
    ask_px: object,
    bid_sz: object,
    ask_sz: object,
    pos_lots: int,
    best_bid: int | None,
    spread: int,
) -> None:
    cfg = RiskConfig(
        max_inventory_lots=100,
        max_order_lots=25,
        max_drawdown_abs=Decimal("4000.00"),
        max_drawdown_pct=0.05,
        max_orders_per_step=4,
        min_spread_ticks=1,
        max_price_deviation_ticks=400,
    )
    guard = RiskGuard(cfg)
    ledger = PnLLedger(
        tick_size=Decimal("0.01"),
        lot_size=Decimal("1"),
        initial_cash=Decimal("100000.00"),
        owner_id="mm_agent",
    )
    if pos_lots != 0:
        # Inject valid position via synthetic fill at mark
        ref = best_bid if best_bid is not None else 10_000
        taker_side = Side.SELL if pos_lots > 0 else Side.BUY
        ledger.apply_fill(
            Fill(
                fill_id=1,
                maker_order_id=1,
                taker_order_id=2,
                maker_id="mm_agent",
                taker_id="noise",
                taker_side=taker_side,
                price_ticks=ref,
                qty_lots=abs(pos_lots),
                timestamp_step=0,
            )
        )
        ledger.update_mark(ref)

    best_ask = (best_bid + spread) if best_bid is not None else None
    snap = BookSnapshot(
        timestamp_step=1,
        best_bid_ticks=best_bid,
        best_ask_ticks=best_ask,
        best_bid_lots=10 if best_bid is not None else 0,
        best_ask_lots=10 if best_ask is not None else 0,
        bid_levels=(),
        ask_levels=(),
    )

    action = guard.filter(
        DesiredQuote(
            bid_price_ticks=bid_px,
            bid_size_lots=bid_sz,
            ask_price_ticks=ask_px,
            ask_size_lots=ask_sz,
        ),
        snap,
        ledger,
        step=1,
    )

    # 1. Sizes are strictly bounded integer lots
    assert isinstance(action.bid_size_lots, int)
    assert isinstance(action.ask_size_lots, int)
    assert 0 <= action.bid_size_lots <= cfg.max_order_lots
    assert 0 <= action.ask_size_lots <= cfg.max_order_lots

    # 2. Inventory cap can never be violated by filling either side
    assert abs(ledger.position_lots + action.bid_size_lots) <= cfg.max_inventory_lots
    assert abs(ledger.position_lots - action.ask_size_lots) <= cfg.max_inventory_lots

    # 3. Active prices are finite positive ints and never crossed
    if action.bid_size_lots > 0:
        assert isinstance(action.bid_price_ticks, int) and action.bid_price_ticks >= 1
    if action.ask_size_lots > 0:
        assert isinstance(action.ask_price_ticks, int) and action.ask_price_ticks >= 1
    if action.bid_size_lots > 0 and action.ask_size_lots > 0:
        assert action.bid_price_ticks is not None and action.ask_price_ticks is not None
        assert action.ask_price_ticks - action.bid_price_ticks >= cfg.min_spread_ticks
        assert math.isfinite(action.bid_price_ticks) and math.isfinite(action.ask_price_ticks)


def test_drawdown_kill_switch_latches_permanently() -> None:
    cfg = RiskConfig(max_inventory_lots=50, max_order_lots=20, max_drawdown_abs=Decimal("500.00"))
    guard = RiskGuard(cfg)
    ledger = PnLLedger(
        tick_size=Decimal("0.01"),
        lot_size=Decimal("1"),
        initial_cash=Decimal("100000.00"),
        owner_id="mm_agent",
    )
    # Buy 50 lots at 10000 ($100.00)
    ledger.apply_fill(
        Fill(1, 1, 2, "mm_agent", "adv", Side.SELL, 10000, 50, 0)
    )
    ledger.update_mark(10000)
    assert not guard.is_killed

    # Mark crashes by 1200 ticks ($12.00 * 50 = $600 drawdown > $500 limit)
    crash_snap = BookSnapshot(1, 8799, 8801, 5, 5, (), ())
    action = guard.filter(DesiredQuote(8799, 10, 8801, 10), crash_snap, ledger, step=1)
    assert action.halted is True
    assert guard.is_killed is True
    assert action.bid_size_lots == 0 and action.ask_size_lots == 0

    # Even if market recovers, kill switch stays latched
    recover_snap = BookSnapshot(2, 10000, 10002, 5, 5, (), ())
    action2 = guard.filter(DesiredQuote(10000, 10, 10002, 10), recover_snap, ledger, step=2)
    assert action2.halted is True
    assert action2.bid_size_lots == 0 and action2.ask_size_lots == 0


def test_rate_limiter_enforces_max_orders_per_step() -> None:
    cfg = RiskConfig(max_orders_per_step=1)
    guard = RiskGuard(cfg)
    ledger = PnLLedger(owner_id="mm_agent")
    # Make MM long 10 lots so rate limiter keeps the inventory-reducing ask side
    ledger.apply_fill(Fill(1, 1, 2, "mm_agent", "noise", Side.SELL, 10000, 10, 0))
    snap = BookSnapshot(1, 9999, 10001, 5, 5, (), ())
    action = guard.filter(DesiredQuote(9999, 5, 10001, 5), snap, ledger, step=1)
    assert action.bid_size_lots == 0
    assert action.ask_size_lots == 5
    # Second call in same step is blocked
    action2 = guard.filter(DesiredQuote(9999, 5, 10001, 5), snap, ledger, step=1)
    assert action2.halted is True
