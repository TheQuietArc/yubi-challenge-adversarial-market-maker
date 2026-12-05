"""O(1) incremental microstructure estimators: microprice, EWMA vol, OFI, and VPIN."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from src.domain.types import BookSnapshot


@dataclass(frozen=True, slots=True)
class MicrostructureFeatures:
    """Immutable snapshot of causal microstructure signals at step t."""

    mid_ticks: float
    microprice_ticks: float
    microprice_drift_ticks: float
    spread_ticks: float
    ewma_vol_ticks: float
    slow_vol_ticks: float
    vol_shock_ratio: float
    ofi_norm: float
    trade_imbalance_ema: float
    vpin: float
    toxic_direction: float
    depth_ratio: float
    book_vs_trade_div: float
    has_liquidity: bool


class MicrostructureFeatureEngine:
    """Strictly O(1) incremental feature engine with zero lookahead."""

    def __init__(
        self,
        ewma_vol_alpha: float = 0.08,
        ofi_alpha: float = 0.18,
        microprice_alpha: float = 0.25,
        vpin_bucket_volume: int = 60,
        vpin_window_buckets: int = 24,
    ) -> None:
        self.ewma_vol_alpha = ewma_vol_alpha
        self.ofi_alpha = ofi_alpha
        self.microprice_alpha = microprice_alpha
        self.vpin_bucket_volume = max(1, vpin_bucket_volume)
        self.vpin_window_buckets = max(1, vpin_window_buckets)

        self._prev_bid_px: int | None = None
        self._prev_ask_px: int | None = None
        self._prev_bid_lots: int = 0
        self._prev_ask_lots: int = 0

        self._last_mid: float = 10000.0
        self._has_mid: bool = False
        self._prev_mid: float | None = None
        self._ema_microprice: float | None = None

        self._ewma_var: float = 2.0
        self._slow_var: float = 2.0
        self._ofi_ema: float = 0.0
        self._trade_imb_ema: float = 0.0
        self._ema_depth: float = 20.0
        self._ema_spread: float = 2.0

        # O(1) rolling VPIN state
        self._vpin_buckets: deque[float] = deque(maxlen=self.vpin_window_buckets)
        self._vpin_sum: float = 0.0
        self._cur_bucket_buy: float = 0.0
        self._cur_bucket_sell: float = 0.0
        self._last_vpin: float = 0.25

    def reset(self) -> None:
        self._prev_bid_px = None
        self._prev_ask_px = None
        self._prev_bid_lots = 0
        self._prev_ask_lots = 0
        self._last_mid = 10000.0
        self._has_mid = False
        self._prev_mid = None
        self._ema_microprice = None
        self._ewma_var = 2.0
        self._slow_var = 2.0
        self._ofi_ema = 0.0
        self._trade_imb_ema = 0.0
        self._ema_depth = 20.0
        self._ema_spread = 2.0
        self._vpin_buckets.clear()
        self._vpin_sum = 0.0
        self._cur_bucket_buy = 0.0
        self._cur_bucket_sell = 0.0
        self._last_vpin = 0.25

    def _update_vpin(self, buy_vol: int, sell_vol: int) -> float:
        rem_buy = float(max(0, buy_vol))
        rem_sell = float(max(0, sell_vol))
        total_rem = rem_buy + rem_sell
        cap = float(self.vpin_bucket_volume)

        while total_rem > 1e-9:
            cur_fill = self._cur_bucket_buy + self._cur_bucket_sell
            space = cap - cur_fill
            take = min(total_rem, space)
            buy_frac = rem_buy / total_rem
            sell_frac = rem_sell / total_rem

            self._cur_bucket_buy += take * buy_frac
            self._cur_bucket_sell += take * sell_frac
            rem_buy -= take * buy_frac
            rem_sell -= take * sell_frac
            total_rem = rem_buy + rem_sell

            if self._cur_bucket_buy + self._cur_bucket_sell >= cap - 1e-9:
                bucket_imb = abs(self._cur_bucket_buy - self._cur_bucket_sell) / cap
                if len(self._vpin_buckets) == self.vpin_window_buckets:
                    self._vpin_sum -= self._vpin_buckets[0]
                self._vpin_buckets.append(bucket_imb)
                self._vpin_sum += bucket_imb
                self._cur_bucket_buy = 0.0
                self._cur_bucket_sell = 0.0
                self._last_vpin = self._vpin_sum / len(self._vpin_buckets)

        return self._last_vpin

    def update(self, snapshot: BookSnapshot) -> MicrostructureFeatures:
        """Update all microstructure signals in O(1) time from a BookSnapshot."""
        b_bid = snapshot.best_bid_ticks
        b_ask = snapshot.best_ask_ticks
        b_bid_lots = snapshot.best_bid_lots
        b_ask_lots = snapshot.best_ask_lots

        has_liquidity = b_bid is not None and b_ask is not None and b_bid_lots > 0 and b_ask_lots > 0

        if b_bid is not None and b_ask is not None:
            mid = 0.5 * (b_bid + b_ask)
            spread = float(max(1, b_ask - b_bid))
            self._last_mid = mid
            self._has_mid = True
        elif b_bid is not None:
            mid = float(b_bid) + 0.5 * self._ema_spread
            spread = self._ema_spread
            self._last_mid = mid
            self._has_mid = True
        elif b_ask is not None:
            mid = max(1.0, float(b_ask) - 0.5 * self._ema_spread)
            spread = self._ema_spread
            self._last_mid = mid
            self._has_mid = True
        elif snapshot.last_trade_ticks is not None:
            mid = float(snapshot.last_trade_ticks)
            spread = self._ema_spread
            self._last_mid = mid
            self._has_mid = True
        else:
            mid = self._last_mid
            spread = self._ema_spread

        # Microprice (volume-weighted BBO)
        if b_bid is not None and b_ask is not None and (b_bid_lots + b_ask_lots) > 0:
            # Cap extreme single-side lot counts at BBO to resist BBO layering
            eff_bid = min(float(b_bid_lots), 40.0)
            eff_ask = min(float(b_ask_lots), 40.0)
            microprice = (b_bid * eff_ask + b_ask * eff_bid) / (eff_bid + eff_ask)
        else:
            microprice = mid

        if self._ema_microprice is None:
            self._ema_microprice = microprice
        else:
            a_mp = self.microprice_alpha
            self._ema_microprice = (1.0 - a_mp) * self._ema_microprice + a_mp * microprice
        microprice_drift = microprice - self._ema_microprice

        # EWMA volatility (fast + slow baseline for shock detection)
        if self._prev_mid is not None:
            diff = mid - self._prev_mid
            sq = min(diff * diff, 400.0)  # guard extreme stale-feed jump spikes from blowing up variance
            a_v = self.ewma_vol_alpha
            a_slow = a_v * 0.15
            self._ewma_var = (1.0 - a_v) * self._ewma_var + a_v * sq
            self._slow_var = (1.0 - a_slow) * self._slow_var + a_slow * sq
        self._prev_mid = mid

        ewma_vol = math.sqrt(max(1e-4, self._ewma_var))
        slow_vol = math.sqrt(max(1e-4, self._slow_var))
        vol_shock_ratio = min(4.0, ewma_vol / max(0.3, slow_vol)) - 1.0

        # Order Flow Imbalance (OFI)
        ofi_raw = 0.0
        if b_bid is not None and self._prev_bid_px is not None:
            if b_bid > self._prev_bid_px:
                ofi_raw += b_bid_lots
            elif b_bid == self._prev_bid_px:
                ofi_raw += b_bid_lots - self._prev_bid_lots
            else:
                ofi_raw -= self._prev_bid_lots

        if b_ask is not None and self._prev_ask_px is not None:
            if b_ask < self._prev_ask_px:
                ofi_raw -= b_ask_lots
            elif b_ask == self._prev_ask_px:
                ofi_raw -= b_ask_lots - self._prev_ask_lots
            else:
                ofi_raw += self._prev_ask_lots

        self._prev_bid_px = b_bid
        self._prev_ask_px = b_ask
        self._prev_bid_lots = b_bid_lots
        self._prev_ask_lots = b_ask_lots

        # Depth & spread ratios
        cur_depth = float(b_bid_lots + b_ask_lots)
        self._ema_depth = 0.96 * self._ema_depth + 0.04 * max(1.0, cur_depth)
        self._ema_spread = 0.95 * self._ema_spread + 0.05 * spread
        depth_ratio = min(2.0, cur_depth / max(1.0, self._ema_depth))

        ofi_scaled = max(-3.0, min(3.0, ofi_raw / max(4.0, self._ema_depth * 0.5)))
        a_o = self.ofi_alpha
        self._ofi_ema = (1.0 - a_o) * self._ofi_ema + a_o * ofi_scaled

        # Trade flow imbalance (spoof-proof executed tape)
        step_buy = snapshot.step_buy_volume_lots
        step_sell = snapshot.step_sell_volume_lots
        tot_trade = step_buy + step_sell
        if tot_trade > 0:
            t_imb = (step_buy - step_sell) / float(tot_trade)
            self._trade_imb_ema = 0.78 * self._trade_imb_ema + 0.22 * t_imb
        else:
            self._trade_imb_ema *= 0.94

        vpin = self._update_vpin(step_buy, step_sell)

        # Divergence between resting OFI and executed trade imbalance (detects spoofing)
        book_vs_trade_div = abs(self._ofi_ema - self._trade_imb_ema)

        # Directional toxic pressure in [-1, 1]
        raw_dir = 0.70 * self._trade_imb_ema + 0.30 * max(-1.0, min(1.0, microprice_drift / max(0.5, spread)))
        toxic_direction = max(-1.0, min(1.0, raw_dir))

        return MicrostructureFeatures(
            mid_ticks=mid,
            microprice_ticks=microprice,
            microprice_drift_ticks=microprice_drift,
            spread_ticks=spread,
            ewma_vol_ticks=ewma_vol,
            slow_vol_ticks=slow_vol,
            vol_shock_ratio=vol_shock_ratio,
            ofi_norm=self._ofi_ema,
            trade_imbalance_ema=self._trade_imb_ema,
            vpin=vpin,
            toxic_direction=toxic_direction,
            depth_ratio=depth_ratio,
            book_vs_trade_div=book_vs_trade_div,
            has_liquidity=has_liquidity,
        )
