"""Unit and property-based tests for LimitOrderBook and exact PnLLedger invariants."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from src.domain.ledger import PnLLedger
from src.domain.types import OrderType, Side
from src.market.lob import LimitOrderBook


def test_price_time_priority_and_cancel() -> None:
    lob = LimitOrderBook()
    o1, _ = lob.submit_order("alice", Side.BUY, 100, 5, timestamp_step=1)
    o2, _ = lob.submit_order("bob", Side.BUY, 100, 5, timestamp_step=2)
    o3, _ = lob.submit_order("carol", Side.BUY, 101, 4, timestamp_step=3)
    o4, _ = lob.submit_order("dave", Side.BUY, 100, 5, timestamp_step=4)

    # Cancel middle FIFO order o2 at tick 100
    assert lob.cancel_order(o2) is True
    assert lob.cancel_order(o2) is False  # idempotent cancel

    # Sell 11 lots at price 100: must fill o3 (price 101, 4 lots), then o1 (price 100, 5 lots), then o4 (2 lots)
    _, fills = lob.submit_order("taker", Side.SELL, 100, 11, timestamp_step=5)
    assert [(f.maker_id, f.price_ticks, f.qty_lots) for f in fills] == [
        ("carol", 101, 4),
        ("alice", 100, 5),
        ("dave", 100, 2),
    ]
    assert lob.has_order(o3) is False
    assert lob.has_order(o1) is False
    assert lob.has_order(o4) is True
    assert lob.best_bid() == 100
    assert lob.best_bid_lots() == 3

    # Filled orders cannot be double-filled or canceled
    assert lob.cancel_order(o1) is False
    assert lob.cancel_order(o3) is False


def test_zero_double_fills_on_partial_and_full_exhaustion() -> None:
    lob = LimitOrderBook()
    oid, _ = lob.submit_order("maker", Side.SELL, 200, 10, timestamp_step=0)

    _, fills1 = lob.submit_order("t1", Side.BUY, 200, 6, OrderType.IOC, timestamp_step=1)
    assert len(fills1) == 1 and fills1[0].qty_lots == 6
    assert lob.best_ask_lots() == 4

    _, fills2 = lob.submit_order("t2", Side.BUY, 200, 10, OrderType.IOC, timestamp_step=2)
    assert len(fills2) == 1 and fills2[0].qty_lots == 4
    assert lob.best_ask() is None
    assert lob.has_order(oid) is False

    # Subsequent buyer gets zero fills
    _, fills3 = lob.submit_order("t3", Side.BUY, 200, 5, OrderType.IOC, timestamp_step=3)
    assert fills3 == []


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_conservation_of_shares_cash_and_zero_float_drift(seed: int) -> None:
    rng = np.random.default_rng(seed)
    lob = LimitOrderBook()
    owners = ["mm", "a1", "a2", "a3"]
    tick_size = Decimal("0.01")
    lot_size = Decimal("1")
    initial_cash = Decimal("50000.00")
    ledgers = {
        o: PnLLedger(tick_size=tick_size, lot_size=lot_size, initial_cash=initial_cash, owner_id=o)
        for o in owners
    }

    all_fills = []
    for step in range(150):
        lob.begin_step()
        owner = owners[int(rng.integers(0, len(owners)))]
        side = Side.BUY if rng.random() < 0.5 else Side.SELL
        otype = OrderType.MARKET if rng.random() < 0.25 else OrderType.LIMIT
        px = int(rng.integers(990, 1011)) if otype is OrderType.LIMIT else 0
        qty = int(rng.integers(1, 15))

        if rng.random() < 0.2:
            existing = lob.owner_order_ids(owner)
            if existing:
                lob.cancel_order(existing[0])

        _, fills = lob.submit_order(owner, side, px, qty, otype, timestamp_step=step)
        for f in fills:
            all_fills.append(f)
            for ldg in ledgers.values():
                ldg.apply_fill(f)

    # Zero double-fills: unique fill_ids and every fill strictly positive qty
    fill_ids = [f.fill_id for f in all_fills]
    assert len(fill_ids) == len(set(fill_ids))
    assert all(f.qty_lots > 0 for f in all_fills)

    # Conservation of shares across all participants
    total_shares = sum(ldg.position_lots for ldg in ledgers.values())
    assert total_shares == 0

    # Conservation of cash across all participants (exact Decimal equality!)
    total_cash_delta = sum((ldg.cash - ldg.initial_cash) for ldg in ledgers.values())
    assert total_cash_delta == Decimal("0")

    # Exact accounting identity: realized + unrealized == total_pnl for every participant
    mark = Decimal("1000")
    for ldg in ledgers.values():
        assert ldg.realized_pnl + ldg.unrealized_pnl(mark) == ldg.total_pnl(mark)
