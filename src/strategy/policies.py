"""Market-making strategies: Naive baseline, Avellaneda-Stoikov, and AdaptiveToxicityAwareMM."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.domain.ledger import PnLLedger
from src.domain.types import BookSnapshot, DesiredQuote, Fill
from src.features.microstructure import MicrostructureFeatureEngine, MicrostructureFeatures


def _sigmoid(z: float) -> float:
    if z >= 30.0:
        return 1.0
    if z <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


class OnlineToxicityClassifier:
    """Pure-NumPy O(1) online L2-regularized logistic + Bayesian hazard toxicity estimator."""

    N_FEATURES = 8

    def __init__(self, lr: float = 0.15, l2: float = 0.005) -> None:
        self.lr = lr
        self.l2 = l2
        # Prior-aligned initial weights: [bias, vpin, abs_trade_imb, vol_shock, mp_drift, ofi_conf, drought, adverse_ewma]
        self.weights = np.array([-1.6, 1.4, 0.9, 0.8, 0.4, 0.3, 0.7, 1.5], dtype=np.float64)
        self.n_updates: int = 0
        self.ewma_adverse_rate: float = 0.15

    def reset(self) -> None:
        self.weights = np.array([-1.6, 1.4, 0.9, 0.8, 0.4, 0.3, 0.7, 1.5], dtype=np.float64)
        self.n_updates = 0
        self.ewma_adverse_rate = 0.15

    def featurize(self, f: MicrostructureFeatures) -> np.ndarray:
        """Build bounded, regime-invariant feature vector in O(1) time."""
        # Spoof-gated OFI: discount OFI when resting book diverges sharply from executed trades
        spoof_discount = 1.0 / (1.0 + 1.5 * f.book_vs_trade_div)
        ofi_confirmed = min(2.0, abs(f.ofi_norm)) * spoof_discount
        mp_drift_norm = min(2.0, abs(f.microprice_drift_ticks) / max(0.5, f.spread_ticks))
        drought_score = max(0.0, min(1.0, 1.0 - f.depth_ratio))
        vol_shock = max(-0.5, min(3.0, f.vol_shock_ratio))
        return np.array(
            [
                1.0,
                max(0.0, min(1.0, f.vpin)),
                max(0.0, min(1.0, abs(f.trade_imbalance_ema))),
                vol_shock,
                mp_drift_norm,
                ofi_confirmed,
                drought_score,
                self.ewma_adverse_rate,
            ],
            dtype=np.float64,
        )

    def predict_proba(self, x: np.ndarray, f: MicrostructureFeatures) -> float:
        """Predict causal probability p_toxic in [0, 1] combining online ML and Bayesian hazard prior."""
        z_ml = float(np.dot(self.weights, x))
        p_ml = _sigmoid(z_ml)

        # Unsupervised structural Bayesian hazard prior (guards cold start and sudden droughts)
        z_prior = (
            2.4 * (f.vpin - 0.50)
            + 1.3 * max(0.0, f.vol_shock_ratio)
            + 1.2 * max(0.0, 1.0 - f.depth_ratio)
            + 1.6 * max(0.0, self.ewma_adverse_rate - 0.25)
            - 0.75
        )
        p_prior = _sigmoid(z_prior)

        alpha = self.n_updates / (self.n_updates + 8.0)
        p = alpha * p_ml + (1.0 - alpha) * p_prior
        return max(0.0, min(1.0, p))

    def update(self, x: np.ndarray, label_toxic: float) -> None:
        """One O(1) online SGD step on causal realized markout label."""
        self.ewma_adverse_rate = 0.85 * self.ewma_adverse_rate + 0.15 * label_toxic
        z = float(np.dot(self.weights, x))
        pred = _sigmoid(z)
        err = pred - label_toxic
        # Update weights with L2 shrinkage (do not regularize bias term w[0])
        reg = self.l2 * self.weights
        reg[0] = 0.0
        self.weights -= self.lr * (err * x + reg)
        np.clip(self.weights, -5.0, 5.0, out=self.weights)
        self.n_updates += 1


class NaiveSymmetricMM:
    """Baseline 1: fixed symmetric half-spread around midprice, no inventory/toxicity awareness."""

    name = "NaiveSymmetricMM"

    def __init__(self, half_spread_ticks: int = 2, quote_lots: int = 10) -> None:
        self.half_spread_ticks = max(1, half_spread_ticks)
        self.quote_lots = max(1, quote_lots)
        self._last_mid: float = 10000.0

    def reset(self) -> None:
        self._last_mid = 10000.0

    def on_step(
        self,
        snapshot: BookSnapshot,
        ledger: PnLLedger,
        mm_fills: list[Fill],
    ) -> tuple[DesiredQuote, float]:
        mid = snapshot.mid_ticks
        if mid is not None and math.isfinite(mid):
            self._last_mid = mid
        else:
            mid = self._last_mid

        bid_px = max(1, int(math.floor(mid - self.half_spread_ticks)))
        ask_px = max(bid_px + 2, int(math.ceil(mid + self.half_spread_ticks)))
        return DesiredQuote(bid_px, self.quote_lots, ask_px, self.quote_lots, "naive_symmetric"), 0.0


class AvellanedaStoikovMM:
    """Baseline 2: classical Avellaneda-Stoikov reservation price & symmetric optimal spread."""

    name = "AvellanedaStoikovMM"

    def __init__(
        self,
        gamma: float = 0.12,
        kappa: float = 1.4,
        horizon_steps: int = 40,
        quote_lots: int = 10,
        min_half_spread_ticks: int = 1,
        feature_engine: MicrostructureFeatureEngine | None = None,
    ) -> None:
        self.gamma = max(1e-4, gamma)
        self.kappa = max(1e-4, kappa)
        self.horizon_steps = max(1, horizon_steps)
        self.quote_lots = max(1, quote_lots)
        self.min_half_spread_ticks = max(1, min_half_spread_ticks)
        self.features = feature_engine or MicrostructureFeatureEngine()

    def reset(self) -> None:
        self.features.reset()

    def on_step(
        self,
        snapshot: BookSnapshot,
        ledger: PnLLedger,
        mm_fills: list[Fill],
    ) -> tuple[DesiredQuote, float]:
        f = self.features.update(snapshot)
        tau = self.horizon_steps / 40.0
        sigma_sq = f.ewma_vol_ticks * f.ewma_vol_ticks
        q_norm = ledger.position_lots / 20.0

        skew = max(-4.0, min(4.0, q_norm * self.gamma * sigma_sq * tau))
        reservation = f.mid_ticks - skew
        half_spread = 0.5 * self.gamma * sigma_sq * tau + (1.0 / self.gamma) * math.log(
            1.0 + self.gamma / self.kappa
        )
        half_spread = max(float(self.min_half_spread_ticks), half_spread)

        bid_px = max(1, int(math.floor(reservation - half_spread)))
        ask_px = max(bid_px + 1, int(math.ceil(reservation + half_spread)))
        return DesiredQuote(bid_px, self.quote_lots, ask_px, self.quote_lots, "avellaneda_stoikov"), 0.0


@dataclass(slots=True)
class _PendingFillLabel:
    eval_step: int
    features_vec: np.ndarray
    mm_side_sign: int
    fill_price_ticks: int


class AdaptiveToxicityAwareMM:
    """Main agent: AS inventory skew + O(1) online ML toxicity classifier + asymmetric protection."""

    name = "AdaptiveToxicityAwareMM"

    def __init__(
        self,
        gamma: float = 0.04,
        kappa: float = 0.45,
        horizon_steps: int = 40,
        base_quote_lots: int = 12,
        min_quote_lots: int = 2,
        min_half_spread_ticks: float = 1.0,
        competitive_kappa_boost: float = 2.2,
        vol_scale_ref: float = 1.15,
        edge_vol_coeff: float = 0.95,
        toxicity_spread_coeff: float = 6.5,
        toxicity_skew_coeff: float = 4.5,
        toxicity_cooldown_threshold: float = 0.88,
        cooldown_steps: int = 6,
        online_lr: float = 0.15,
        online_l2: float = 0.005,
        markout_horizon: int = 3,
        adverse_markout_ticks: float = 1.5,
        stale_feed_threshold: int = 25,
        feature_engine: MicrostructureFeatureEngine | None = None,
    ) -> None:
        self.gamma = max(1e-4, gamma)
        self.kappa = max(1e-4, kappa)
        self.horizon_steps = max(1, horizon_steps)
        self.base_quote_lots = max(1, base_quote_lots)
        self.min_quote_lots = max(1, min_quote_lots)
        self.min_half_spread_ticks = max(0.5, min_half_spread_ticks)
        self.competitive_kappa_boost = max(0.0, competitive_kappa_boost)
        self.vol_scale_ref = max(0.1, vol_scale_ref)
        self.edge_vol_coeff = max(0.0, edge_vol_coeff)
        self.toxicity_spread_coeff = toxicity_spread_coeff
        self.toxicity_skew_coeff = toxicity_skew_coeff
        self.toxicity_cooldown_threshold = toxicity_cooldown_threshold
        self.cooldown_steps = max(1, cooldown_steps)
        self.markout_horizon = max(1, markout_horizon)
        self.adverse_markout_ticks = adverse_markout_ticks
        self.stale_feed_threshold = max(5, stale_feed_threshold)

        self.features = feature_engine or MicrostructureFeatureEngine()
        self.classifier = OnlineToxicityClassifier(lr=online_lr, l2=online_l2)

        self._pending_labels: deque[_PendingFillLabel] = deque()
        self._last_x: np.ndarray | None = None
        self._cooldown_remaining: int = 0
        self._stale_count: int = 0
        self._prev_sig: tuple[int | None, int | None, int, int, int | None] | None = None

    def reset(self) -> None:
        self.features.reset()
        self.classifier.reset()
        self._pending_labels.clear()
        self._last_x = None
        self._cooldown_remaining = 0
        self._stale_count = 0
        self._prev_sig = None

    def on_step(
        self,
        snapshot: BookSnapshot,
        ledger: PnLLedger,
        mm_fills: list[Fill],
    ) -> tuple[DesiredQuote, float]:
        step = snapshot.timestamp_step
        f = self.features.update(snapshot)

        # Detect stale feed (zero book changes and zero trades for consecutive steps)
        sig = (
            snapshot.best_bid_ticks,
            snapshot.best_ask_ticks,
            snapshot.best_bid_lots,
            snapshot.best_ask_lots,
            snapshot.last_trade_ticks,
        )
        if sig == self._prev_sig and snapshot.step_buy_volume_lots == 0 and snapshot.step_sell_volume_lots == 0:
            self._stale_count += 1
        else:
            self._stale_count = 0
        self._prev_sig = sig

        # Record any fills from previous step for causal post-fill markout labeling
        if self._last_x is not None and mm_fills:
            for fill in mm_fills:
                if fill.maker_id == ledger.owner_id and fill.taker_id != ledger.owner_id:
                    s_sign = fill.taker_side.opposite.sign
                elif fill.taker_id == ledger.owner_id and fill.maker_id != ledger.owner_id:
                    s_sign = fill.taker_side.sign
                else:
                    continue
                self._pending_labels.append(
                    _PendingFillLabel(
                        eval_step=step + self.markout_horizon,
                        features_vec=self._last_x.copy(),
                        mm_side_sign=s_sign,
                        fill_price_ticks=fill.price_ticks,
                    )
                )

        # Consume matured fill labels strictly causally (zero leakage)
        while self._pending_labels and self._pending_labels[0].eval_step <= step:
            item = self._pending_labels.popleft()
            adverse_ticks = item.mm_side_sign * (item.fill_price_ticks - f.mid_ticks)
            if adverse_ticks >= self.adverse_markout_ticks:
                self.classifier.update(item.features_vec, 1.0)
            elif adverse_ticks <= 0.25:
                self.classifier.update(item.features_vec, 0.0)

        x = self.classifier.featurize(f)
        self._last_x = x
        p_toxic = self.classifier.predict_proba(x, f)

        # Safe feed-staleness / zero-liquidity check
        is_stale = self._stale_count >= self.stale_feed_threshold
        if is_stale or not f.has_liquidity:
            p_toxic = max(p_toxic, 0.72 if not f.has_liquidity else 0.85)

        # Cooldown trigger when toxicity exceeds extreme regime threshold
        if p_toxic >= self.toxicity_cooldown_threshold:
            self._cooldown_remaining = max(self._cooldown_remaining, self.cooldown_steps)
        elif self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        # Fair anchor: dampen microprice drift if spoofing divergence is high, blend fresh trade print
        spoof_damp = 1.0 / (1.0 + 2.0 * f.book_vs_trade_div)
        fair_est = f.mid_ticks + spoof_damp * (f.microprice_ticks - f.mid_ticks)
        if snapshot.last_trade_ticks is not None and (
            snapshot.step_buy_volume_lots + snapshot.step_sell_volume_lots > 0
        ):
            trade_wt = 0.25 + 0.30 * p_toxic
            fair_est = (1.0 - trade_wt) * fair_est + trade_wt * float(snapshot.last_trade_ticks)

        # Avellaneda-Stoikov reservation price + smooth volatility/edge-aware kappa modulation
        tau = self.horizon_steps / 40.0
        sigma_sq = f.ewma_vol_ticks * f.ewma_vol_ticks
        q_norm = ledger.position_lots / 20.0
        eff_gamma = self.gamma * (1.0 + 0.75 * p_toxic)

        # Continuous spread compression in calm vol & benign flow; decays smoothly under vol/toxicity
        calm_vol_factor = math.exp(-((f.ewma_vol_ticks / self.vol_scale_ref) ** 2))
        benign_flow_factor = (1.0 - p_toxic) ** 2
        eff_kappa = self.kappa * (1.0 + self.competitive_kappa_boost * calm_vol_factor * benign_flow_factor)

        skew = max(-4.0, min(4.0, q_norm * eff_gamma * sigma_sq * tau))
        reservation = fair_est - skew
        as_half = 0.5 * eff_gamma * sigma_sq * tau + (1.0 / eff_gamma) * math.log(
            1.0 + eff_gamma / eff_kappa
        )
        vol_edge_floor = self.edge_vol_coeff * f.ewma_vol_ticks
        base_half = max(self.min_half_spread_ticks, vol_edge_floor, as_half)

        # Non-linear toxicity spread widening + asymmetric directional skew
        tox_widen = self.toxicity_spread_coeff * (p_toxic ** 1.6)
        half_bid = base_half + tox_widen
        half_ask = base_half + tox_widen

        # Asymmetric exposure protection: widen the side being run over by toxic flow
        if f.toxic_direction > 0.05:
            # Toxic buyers lifting asks -> widen ask & lean reservation slightly up
            asym = self.toxicity_skew_coeff * p_toxic * f.toxic_direction
            half_ask += asym
            reservation += 0.35 * asym
        elif f.toxic_direction < -0.05:
            # Toxic sellers hitting bids -> widen bid & lean reservation slightly down
            asym = self.toxicity_skew_coeff * p_toxic * (-f.toxic_direction)
            half_bid += asym
            reservation -= 0.35 * asym

        bid_px = max(1, int(round(reservation - half_bid)))
        ask_px = max(bid_px + 1, int(round(reservation + half_ask)))

        # Passive BBO guard: avoid crossing external BBO purely from noise/skew
        if snapshot.best_ask_ticks is not None and bid_px >= snapshot.best_ask_ticks:
            bid_px = max(1, snapshot.best_ask_ticks - 1)
        if snapshot.best_bid_ticks is not None and ask_px <= snapshot.best_bid_ticks:
            ask_px = max(bid_px + 1, snapshot.best_bid_ticks + 1)

        # Dynamic quote sizing (shrinks sharply under high toxicity)
        size_scale = max(0.15, 1.0 - 0.85 * (p_toxic ** 1.3))
        quote_sz = max(self.min_quote_lots, int(round(self.base_quote_lots * size_scale)))

        bid_sz = quote_sz
        ask_sz = quote_sz

        # During cooldown or stale feed: only quote inventory-reducing side defensively (or pause if flat)
        if self._cooldown_remaining > 0 or is_stale:
            if ledger.position_lots > 0:
                bid_sz = 0
                ask_sz = min(quote_sz, ledger.position_lots)
            elif ledger.position_lots < 0:
                ask_sz = 0
                bid_sz = min(quote_sz, -ledger.position_lots)
            else:
                bid_sz = 0
                ask_sz = 0
            reason = "stale_feed_defensive" if is_stale else "toxicity_cooldown"
            return DesiredQuote(bid_px, bid_sz, ask_px, ask_sz, reason), p_toxic

        return DesiredQuote(bid_px, bid_sz, ask_px, ask_sz, "adaptive_toxicity_mm"), p_toxic
