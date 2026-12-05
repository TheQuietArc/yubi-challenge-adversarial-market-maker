"""Edge-case tests for microstructure features and all three quoting strategies."""

from __future__ import annotations

import math
from decimal import Decimal

from src.domain.ledger import PnLLedger
from src.domain.types import BookSnapshot, Fill, Side
from src.features.microstructure import MicrostructureFeatureEngine
from src.risk.guard import RiskConfig, RiskGuard
from src.strategy.policies import (
    AdaptiveToxicityAwareMM,
    AvellanedaStoikovMM,
    NaiveSymmetricMM,
)


def _all_strategies():
    return [
        NaiveSymmetricMM(),
        AvellanedaStoikovMM(),
        AdaptiveToxicityAwareMM(),
    ]


def test_zero_liquidity_and_one_sided_book_resilience() -> None:
    empty_snap = BookSnapshot(
        timestamp_step=0,
        best_bid_ticks=None,
        best_ask_ticks=None,
        best_bid_lots=0,
        best_ask_lots=0,
        bid_levels=(),
        ask_levels=(),
    )
    one_sided_bid = BookSnapshot(
        timestamp_step=1,
        best_bid_ticks=9995,
        best_ask_ticks=None,
        best_bid_lots=5,
        best_ask_lots=0,
        bid_levels=(),
        ask_levels=(),
    )
    one_sided_ask = BookSnapshot(
        timestamp_step=2,
        best_bid_ticks=None,
        best_ask_ticks=10005,
        best_bid_lots=0,
        best_ask_lots=5,
        bid_levels=(),
        ask_levels=(),
    )

    for strat in _all_strategies():
        guard = RiskGuard(RiskConfig())
        ledger = PnLLedger()
        for snap in (empty_snap, one_sided_bid, one_sided_ask):
            desired, p_tox = strat.on_step(snap, ledger, [])
            assert math.isfinite(p_tox) and 0.0 <= p_tox <= 1.0
            action = guard.filter(desired, snap, ledger, snap.timestamp_step)
            if action.bid_size_lots > 0 and action.ask_size_lots > 0:
                assert action.bid_price_ticks is not None and action.ask_price_ticks is not None
                assert action.bid_price_ticks < action.ask_price_ticks


def test_flash_crash_triggers_toxicity_widening_and_kill_switch() -> None:
    strat = AdaptiveToxicityAwareMM(base_quote_lots=12, min_quote_lots=2)
    guard = RiskGuard(RiskConfig(max_inventory_lots=50, max_drawdown_abs=Decimal("600.00")))
    ledger = PnLLedger(initial_cash=Decimal("100000.00"))

    # Acquire 30 lots at 10000 before flash crash
    ledger.apply_fill(Fill(1, 1, 2, "mm_agent", "adv", Side.SELL, 10000, 30, 0))
    ledger.update_mark(10000)

    p_tox_list = []
    # Rapid 250-tick drop per step ($75/step on 30 lots) -> breaches $600 drawdown at step 8
    for step in range(1, 13):
        mid = 10000 - step * 250
        snap = BookSnapshot(
            timestamp_step=step,
            best_bid_ticks=mid - 2,
            best_ask_ticks=mid + 2,
            best_bid_lots=1,
            best_ask_lots=25,
            bid_levels=(),
            ask_levels=(),
            last_trade_ticks=mid - 2,
            last_trade_lots=30,
            last_trade_side=Side.SELL,
            step_buy_volume_lots=0,
            step_sell_volume_lots=60,
        )
        desired, p_tox = strat.on_step(snap, ledger, [])
        p_tox_list.append(p_tox)
        action = guard.filter(desired, snap, ledger, step)
        ledger.update_mark(mid)
        if step >= 8:
            assert guard.is_killed is True
            assert action.halted is True

    assert max(p_tox_list) > 0.65


def test_stale_feed_triggers_defensive_posture() -> None:
    strat = AdaptiveToxicityAwareMM(stale_feed_threshold=10)
    ledger = PnLLedger()
    stale_snap_base = dict(
        best_bid_ticks=9999,
        best_ask_ticks=10001,
        best_bid_lots=10,
        best_ask_lots=10,
        bid_levels=(),
        ask_levels=(),
        last_trade_ticks=10000,
        step_buy_volume_lots=0,
        step_sell_volume_lots=0,
    )

    last_desired = None
    last_p = 0.0
    for step in range(15):
        snap = BookSnapshot(timestamp_step=step, **stale_snap_base)
        last_desired, last_p = strat.on_step(snap, ledger, [])

    assert last_desired is not None
    assert last_desired.reason == "stale_feed_defensive"
    assert last_desired.bid_size_lots == 0
    assert last_desired.ask_size_lots == 0
    assert last_p >= 0.80


def test_extreme_toxic_sweep_online_adaptation_and_size_throttling() -> None:
    strat = AdaptiveToxicityAwareMM(
        base_quote_lots=12,
        min_quote_lots=2,
        markout_horizon=2,
        adverse_markout_ticks=1.0,
    )
    ledger = PnLLedger()

    # Step 0 benign quote
    snap0 = BookSnapshot(0, 9999, 10001, 15, 15, (), (), step_buy_volume_lots=10, step_sell_volume_lots=10)
    d0, p0 = strat.on_step(snap0, ledger, [])
    assert d0.bid_size_lots >= 6

    # Repeatedly fill MM bid and immediately drop price by 8 ticks (adverse toxic sweeps)
    for k in range(1, 20):
        mid = 10000 - k * 8
        fill = Fill(k, k, k + 100, "mm_agent", "informed", Side.SELL, mid + 6, 10, k - 1)
        snap = BookSnapshot(
            timestamp_step=k,
            best_bid_ticks=mid - 1,
            best_ask_ticks=mid + 2,
            best_bid_lots=2,
            best_ask_lots=20,
            bid_levels=(),
            ask_levels=(),
            last_trade_ticks=mid - 1,
            step_buy_volume_lots=0,
            step_sell_volume_lots=50,
        )
        d_k, p_k = strat.on_step(snap, ledger, [fill])

    assert strat.classifier.n_updates > 0
    assert strat.classifier.ewma_adverse_rate > 0.45
    assert p_k > p0
    assert min(d_k.bid_size_lots, d_k.ask_size_lots) < d0.bid_size_lots


def test_feature_engine_o1_vpin_and_nan_free_outputs() -> None:
    fe = MicrostructureFeatureEngine(vpin_bucket_volume=20, vpin_window_buckets=5)
    for step in range(30):
        snap = BookSnapshot(
            timestamp_step=step,
            best_bid_ticks=10000 - (step % 3),
            best_ask_ticks=10002 + (step % 3),
            best_bid_lots=10,
            best_ask_lots=10,
            bid_levels=(),
            ask_levels=(),
            step_buy_volume_lots=35 if step % 2 == 0 else 5,
            step_sell_volume_lots=5 if step % 2 == 0 else 35,
        )
        f = fe.update(snap)
        assert math.isfinite(f.mid_ticks)
        assert math.isfinite(f.microprice_ticks)
        assert math.isfinite(f.ewma_vol_ticks) and f.ewma_vol_ticks > 0
        assert 0.0 <= f.vpin <= 1.0
        assert -1.0 <= f.toxic_direction <= 1.0
