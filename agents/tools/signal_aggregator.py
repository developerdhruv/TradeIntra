from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config.settings import SIGNAL_WEIGHTS
from data.ingestion.nse_data import (
    compute_pcr,
    compute_max_pain,
)
from signals.technical.vwap      import compute_vwap_signal
from signals.technical.orb       import compute_orb_signal, compute_orb_levels
from signals.technical.order_flow import compute_order_flow_signal
from signals.technical.supertrend import compute_supertrend_signal
from signals.options.oi_analysis  import compute_oi_signal, classify_oi_move, score_oi_classification
from signals.macro.fii_dii        import compute_fii_dii_signal

log = logging.getLogger(__name__)


@dataclass
class SignalSnapshot:
    symbol:          str
    timestamp:       str
    spot_price:      float

    # Individual signal outputs
    vwap:            dict = field(default_factory=dict)
    orb:             dict = field(default_factory=dict)
    order_flow:      dict = field(default_factory=dict)
    supertrend:      dict = field(default_factory=dict)
    pcr:             dict = field(default_factory=dict)
    oi_analysis:     dict = field(default_factory=dict)
    india_vix:       dict = field(default_factory=dict)
    fii_dii:         dict = field(default_factory=dict)
    gift_nifty:      dict = field(default_factory=dict)
    ml_xgboost:      dict = field(default_factory=dict)
    regime:          dict = field(default_factory=dict)

    # Aggregated
    composite_score: float = 0.0
    signal_alignment: str  = "neutral"
    top_signals:     list  = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "symbol":          self.symbol,
            "timestamp":       self.timestamp,
            "spot_price":      self.spot_price,
            "signals": {
                "vwap":        self.vwap,
                "orb":         self.orb,
                "order_flow":  self.order_flow,
                "supertrend":  self.supertrend,
                "pcr":         self.pcr,
                "oi_analysis": self.oi_analysis,
                "india_vix":   self.india_vix,
                "fii_dii":     self.fii_dii,
                "gift_nifty":  self.gift_nifty,
                "ml_xgboost":  self.ml_xgboost,
                "regime":      self.regime,
            },
            "composite_score":  self.composite_score,
            "signal_alignment": self.signal_alignment,
            "top_signals":      self.top_signals,
        }


def _score(sig: dict, key: str = "score") -> float:
    return float(sig.get(key, 0.0))


class SignalAggregator:
    """
    Computes all signals and returns a SignalSnapshot.
    Injected as a tool into the LangGraph agent.
    """

    def __init__(
        self,
        regime_detector=None,
        price_predictor=None,
    ):
        self._regime    = regime_detector
        self._predictor = price_predictor

    def aggregate(
        self,
        symbol:       str,
        df_1m:        object,    # pd.DataFrame
        df_5m:        object,    # pd.DataFrame
        ticks:        list,
        options_chain: object,   # pd.DataFrame
        india_vix_data: dict,
        fii_dii_data:   dict,
        gift_nifty_data: dict,
        prev_spot:    float,
    ) -> SignalSnapshot:
        import pandas as pd
        from datetime import datetime

        spot = float(df_5m["close"].iloc[-1]) if df_5m is not None and len(df_5m) > 0 else prev_spot

        snap = SignalSnapshot(
            symbol      = symbol,
            timestamp   = datetime.now().isoformat(),
            spot_price  = spot,
        )

        # ── Technical signals ─────────────────────────────────────────────
        try:
            snap.vwap = compute_vwap_signal(df_5m)
        except Exception as e:
            log.debug("VWAP signal error: %s", e)

        try:
            orb_levels = compute_orb_levels(df_1m)
            snap.orb   = compute_orb_signal(df_1m, orb_levels)
        except Exception as e:
            log.debug("ORB signal error: %s", e)

        try:
            snap.order_flow = compute_order_flow_signal(ticks)
        except Exception as e:
            log.debug("Order flow error: %s", e)

        try:
            snap.supertrend = compute_supertrend_signal(df_5m)
        except Exception as e:
            log.debug("Supertrend error: %s", e)

        # ── Options signals ───────────────────────────────────────────────
        try:
            if options_chain is not None and not options_chain.empty:
                snap.pcr = compute_pcr(options_chain)
                max_pain = compute_max_pain(options_chain)
                snap.oi_analysis = compute_oi_signal(
                    options_chain, spot, prev_spot, max_pain
                )
        except Exception as e:
            log.debug("Options signal error: %s", e)

        # ── Macro signals ─────────────────────────────────────────────────
        snap.india_vix  = india_vix_data or {}
        snap.gift_nifty = gift_nifty_data or {}
        try:
            snap.fii_dii = compute_fii_dii_signal(fii_dii_data or {})
        except Exception as e:
            log.debug("FII/DII signal error: %s", e)

        # ── ML signals ────────────────────────────────────────────────────
        if self._predictor:
            try:
                snap.ml_xgboost = self._predictor.predict(
                    df_5m, vix=snap.india_vix.get("vix", 15.0)
                )
            except Exception as e:
                log.debug("ML predictor error: %s", e)

        if self._regime:
            try:
                snap.regime = self._regime.predict(df_5m)
            except Exception as e:
                log.debug("Regime detector error: %s", e)

        # ── Composite score ───────────────────────────────────────────────
        signal_map = {
            "vwap_deviation":    _score(snap.vwap),
            "orb_breakout":      _score(snap.orb),
            "order_flow_imbal":  _score(snap.order_flow),
            "supertrend":        _score(snap.supertrend),
            "pcr_signal":        _score(snap.pcr),
            "oi_unwinding":      _score(snap.oi_analysis),
            "india_vix":         snap.india_vix.get("size_multiplier", 0.75) - 0.5,
            "fii_dii_flow":      _score(snap.fii_dii),
            "gift_nifty_premium":snap.gift_nifty.get("signal", 0.0),
            "ml_xgboost":        _score(snap.ml_xgboost),
        }

        weights    = SIGNAL_WEIGHTS
        total_w    = sum(weights.get(k, 0) for k in signal_map)
        if total_w > 0:
            composite = sum(
                signal_map[k] * weights.get(k, 0)
                for k in signal_map
            ) / total_w
        else:
            composite = 0.0

        snap.composite_score = round(float(np.clip(composite, -1.0, 1.0)), 4)

        # Alignment classification
        bull_count = sum(1 for v in signal_map.values() if v > 0.2)
        bear_count = sum(1 for v in signal_map.values() if v < -0.2)
        total      = len(signal_map)

        if bull_count >= total * 0.7:
            snap.signal_alignment = "strongly_bullish"
        elif bull_count >= total * 0.5:
            snap.signal_alignment = "mildly_bullish"
        elif bear_count >= total * 0.7:
            snap.signal_alignment = "strongly_bearish"
        elif bear_count >= total * 0.5:
            snap.signal_alignment = "mildly_bearish"
        else:
            snap.signal_alignment = "mixed"

        # Top 3 signals by magnitude
        snap.top_signals = sorted(
            [{"name": k, "score": round(v, 3)} for k, v in signal_map.items()],
            key=lambda x: abs(x["score"]),
            reverse=True,
        )[:3]

        return snap
