"""O(1)-amortized price-time FIFO Limit Order Book matching engine."""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass, field

from src.domain.types import BookLevel, BookSnapshot, Fill, Order, OrderType, Side


@dataclass(slots=True)
class _PriceLevel:
    """Single price level with O(1) FIFO queue and O(1) arbitrary cancel via dict."""

    price_ticks: int
    orders: dict[int, Order] = field(default_factory=dict)
    total_lots: int = 0

    def add(self, order: Order) -> None:
        self.orders[order.order_id] = order
        self.total_lots += order.remaining_lots

    def remove(self, order_id: int) -> Order | None:
        order = self.orders.pop(order_id, None)
        if order is not None:
            self.total_lots -= order.remaining_lots
        return order

    def first_order(self) -> Order | None:
        if not self.orders:
            return None
        return next(iter(self.orders.values()))

    def reduce_head(self, order: Order, qty_lots: int) -> None:
        order.remaining_lots -= qty_lots
        self.total_lots -= qty_lots
        if order.remaining_lots == 0:
            self.orders.pop(order.order_id, None)

    def is_empty(self) -> bool:
        return not self.orders


class LimitOrderBook:
    """Event-driven Limit Order Book enforcing strict price-time priority and conservation."""

    def __init__(self) -> None:
        self._bid_levels: dict[int, _PriceLevel] = {}
        self._ask_levels: dict[int, _PriceLevel] = {}
        self._bid_heap: list[int] = []  # negated price_ticks for max-heap
        self._ask_heap: list[int] = []  # positive price_ticks for min-heap

        self._orders_by_id: dict[int, Order] = {}
        self._owner_orders: dict[str, set[int]] = defaultdict(set)

        self._next_order_id: int = 1
        self._next_seq_num: int = 1
        self._next_fill_id: int = 1

        self._last_trade_ticks: int | None = None
        self._last_trade_lots: int = 0
        self._last_trade_side: Side | None = None
        self._step_buy_volume: int = 0
        self._step_sell_volume: int = 0
        self._step_fills: list[Fill] = []

    def begin_step(self) -> None:
        """Reset per-step trade tape accumulators."""
        self._step_buy_volume = 0
        self._step_sell_volume = 0
        self._step_fills.clear()

    def _clean_best_bid(self) -> int | None:
        while self._bid_heap:
            px = -self._bid_heap[0]
            lvl = self._bid_levels.get(px)
            if lvl is not None and not lvl.is_empty():
                return px
            heapq.heappop(self._bid_heap)
            if lvl is not None and lvl.is_empty():
                self._bid_levels.pop(px, None)
        return None

    def _clean_best_ask(self) -> int | None:
        while self._ask_heap:
            px = self._ask_heap[0]
            lvl = self._ask_levels.get(px)
            if lvl is not None and not lvl.is_empty():
                return px
            heapq.heappop(self._ask_heap)
            if lvl is not None and lvl.is_empty():
                self._ask_levels.pop(px, None)
        return None

    def best_bid(self) -> int | None:
        """Return best bid price in ticks in O(1) amortized time."""
        return self._clean_best_bid()

    def best_ask(self) -> int | None:
        """Return best ask price in ticks in O(1) amortized time."""
        return self._clean_best_ask()

    def best_bid_lots(self) -> int:
        px = self._clean_best_bid()
        return self._bid_levels[px].total_lots if px is not None else 0

    def best_ask_lots(self) -> int:
        px = self._clean_best_ask()
        return self._ask_levels[px].total_lots if px is not None else 0

    def has_order(self, order_id: int) -> bool:
        return order_id in self._orders_by_id

    def active_order_count(self) -> int:
        return len(self._orders_by_id)

    def owner_order_ids(self, owner_id: str) -> tuple[int, ...]:
        return tuple(self._owner_orders.get(owner_id, ()))

    def submit_order(
        self,
        owner_id: str,
        side: Side,
        price_ticks: int,
        qty_lots: int,
        order_type: OrderType = OrderType.LIMIT,
        timestamp_step: int = 0,
        is_spoof: bool = False,
    ) -> tuple[int, list[Fill]]:
        """Submit an order, match aggressively against resting liquidity, and rest remainder if LIMIT."""
        oid = self._next_order_id
        self._next_order_id += 1
        seq = self._next_seq_num
        self._next_seq_num += 1

        order = Order(
            order_id=oid,
            owner_id=owner_id,
            side=side,
            price_ticks=price_ticks,
            qty_lots=qty_lots,
            order_type=order_type,
            timestamp_step=timestamp_step,
            seq_num=seq,
            is_spoof=is_spoof,
        )

        fills = self._match(order, timestamp_step)

        if order.remaining_lots > 0 and order_type is OrderType.LIMIT:
            self._rest_order(order)

        return oid, fills

    def _match(self, taker: Order, timestamp_step: int) -> list[Fill]:
        fills: list[Fill] = []
        is_buy = taker.side is Side.BUY

        while taker.remaining_lots > 0:
            best_opp_px = self._clean_best_ask() if is_buy else self._clean_best_bid()
            if best_opp_px is None:
                break

            if taker.order_type is not OrderType.MARKET:
                if is_buy and taker.price_ticks < best_opp_px:
                    break
                if not is_buy and taker.price_ticks > best_opp_px:
                    break

            levels = self._ask_levels if is_buy else self._bid_levels
            level = levels[best_opp_px]

            while taker.remaining_lots > 0 and not level.is_empty():
                maker = level.first_order()
                assert maker is not None
                trade_qty = min(taker.remaining_lots, maker.remaining_lots)
                taker.remaining_lots -= trade_qty
                level.reduce_head(maker, trade_qty)

                if maker.remaining_lots == 0:
                    self._orders_by_id.pop(maker.order_id, None)
                    owner_set = self._owner_orders.get(maker.owner_id)
                    if owner_set is not None:
                        owner_set.discard(maker.order_id)

                fill = Fill(
                    fill_id=self._next_fill_id,
                    maker_order_id=maker.order_id,
                    taker_order_id=taker.order_id,
                    maker_id=maker.owner_id,
                    taker_id=taker.owner_id,
                    taker_side=taker.side,
                    price_ticks=best_opp_px,
                    qty_lots=trade_qty,
                    timestamp_step=timestamp_step,
                )
                self._next_fill_id += 1
                fills.append(fill)
                self._step_fills.append(fill)

                self._last_trade_ticks = best_opp_px
                self._last_trade_lots = trade_qty
                self._last_trade_side = taker.side
                if taker.side is Side.BUY:
                    self._step_buy_volume += trade_qty
                else:
                    self._step_sell_volume += trade_qty

            if level.is_empty():
                levels.pop(best_opp_px, None)

        return fills

    def _rest_order(self, order: Order) -> None:
        levels = self._bid_levels if order.side is Side.BUY else self._ask_levels
        heap = self._bid_heap if order.side is Side.BUY else self._ask_heap
        px = order.price_ticks
        level = levels.get(px)
        if level is None:
            level = _PriceLevel(price_ticks=px)
            levels[px] = level
            heapq.heappush(heap, -px if order.side is Side.BUY else px)
        elif level.is_empty():
            heapq.heappush(heap, -px if order.side is Side.BUY else px)
        level.add(order)
        self._orders_by_id[order.order_id] = order
        self._owner_orders[order.owner_id].add(order.order_id)

    def cancel_order(self, order_id: int) -> bool:
        """Cancel a resting order in O(1) time. Returns True if removed."""
        order = self._orders_by_id.pop(order_id, None)
        if order is None:
            return False
        owner_set = self._owner_orders.get(order.owner_id)
        if owner_set is not None:
            owner_set.discard(order_id)
        levels = self._bid_levels if order.side is Side.BUY else self._ask_levels
        level = levels.get(order.price_ticks)
        if level is not None:
            level.remove(order_id)
            if level.is_empty():
                levels.pop(order.price_ticks, None)
        return True

    def cancel_all_for_owner(self, owner_id: str) -> int:
        """Cancel every active resting order owned by owner_id."""
        order_ids = list(self._owner_orders.get(owner_id, ()))
        count = 0
        for oid in order_ids:
            if self.cancel_order(oid):
                count += 1
        return count

    def _top_levels(self, is_bid: bool, depth: int) -> tuple[BookLevel, ...]:
        levels = self._bid_levels if is_bid else self._ask_levels
        if not levels:
            return ()
        prices = sorted(levels.keys(), reverse=is_bid)[:depth]
        out: list[BookLevel] = []
        for px in prices:
            lvl = levels[px]
            if lvl.total_lots > 0:
                out.append(
                    BookLevel(
                        price_ticks=px,
                        total_lots=lvl.total_lots,
                        order_count=len(lvl.orders),
                    )
                )
        return tuple(out)

    def snapshot(self, timestamp_step: int, depth: int = 5) -> BookSnapshot:
        """Capture current top-of-book and step trade summary."""
        b_bid = self.best_bid()
        b_ask = self.best_ask()
        return BookSnapshot(
            timestamp_step=timestamp_step,
            best_bid_ticks=b_bid,
            best_ask_ticks=b_ask,
            best_bid_lots=self._bid_levels[b_bid].total_lots if b_bid is not None else 0,
            best_ask_lots=self._ask_levels[b_ask].total_lots if b_ask is not None else 0,
            bid_levels=self._top_levels(True, depth),
            ask_levels=self._top_levels(False, depth),
            last_trade_ticks=self._last_trade_ticks,
            last_trade_lots=self._last_trade_lots,
            last_trade_side=self._last_trade_side,
            step_buy_volume_lots=self._step_buy_volume,
            step_sell_volume_lots=self._step_sell_volume,
            step_fills=tuple(self._step_fills),
        )
