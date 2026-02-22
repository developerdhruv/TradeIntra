from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import IST, ORB_PERIOD_MINUTES


@dataclass
class ORBLevels:
    high:     float
    low:      float
    mid:      float
    range:    float
    atr_ratio: float     # ORB range / ATR — measures significance


def compute_orb_levels(df_1m: pd.DataFrame) -> Optional[ORBLevels]:
    """
    Compute ORB levels from 1-minute OHLCV data.
    df_1m must have columns: ts, open, high, low, close, volume
    """
    if df_1m is None or df_1m.empty:
        return None

    df = df_1m.copy()
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"])
        df = df.sort_values("ts")

    # ORB window: 9:15 AM to 9:15 + ORB_PERIOD_MINUTES
    orb_end = time(9, 15 + ORB_PERIOD_MINUTES)
    orb_mask = df["ts"].dt.time.between(time(9, 15), orb_end)
    orb = df[orb_mask]

    if len(orb) < ORB_PERIOD_MINUTES // 2:   # need at least half the bars
        return None

    orb_high  = float(orb["high"].max())
    orb_low   = float(orb["low"].min())
    orb_range = orb_high - orb_low
    orb_mid   = (orb_high + orb_low) / 2.0

    # ATR over the session for normalisation
    if len(df) >= 14:
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - df["close"].shift()).abs(),
            (df["low"]  - df["close"].shift()).abs(),
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
    else:
        atr = orb_range

    return ORBLevels(
        high=orb_high,
        low=orb_low,
        mid=orb_mid,
        range=orb_range,
        atr_ratio=round(orb_range / max(atr, 0.01), 3),
    )


def compute_orb_signal(
    df_1m: pd.DataFrame,
    orb: Optional[ORBLevels] = None,
    volume_multiplier: float = 1.5,   # breakout bar volume vs ORB avg
) -> dict:
    """
    Returns signal dict for the current ORB state.

    score > 0.5  → BUY breakout above ORB high
    score < -0.5 → SELL breakdown below ORB low
    score ~ 0    → inside ORB range (wait)
    """
    if df_1m is None or df_1m.empty:
        return {"score": 0.0, "description": "no data", "state": "wait"}

    if orb is None:
        orb = compute_orb_levels(df_1m)

    if orb is None:
        return {"score": 0.0, "description": "ORB not formed yet", "state": "wait"}

    df = df_1m.copy().sort_values("ts") if "ts" in df_1m.columns else df_1m.copy()
    latest = df.iloc[-1]
    current_close = float(latest["close"])
    current_vol   = float(latest["volume"])

    # Volume reference: average volume during ORB
    if "ts" in df.columns:
        orb_end = time(9, 15 + ORB_PERIOD_MINUTES)
        orb_bars = df[df["ts"].dt.time.between(time(9, 15), orb_end)]
        avg_orb_vol = float(orb_bars["volume"].mean()) if not orb_bars.empty else current_vol
    else:
        avg_orb_vol = current_vol

    vol_ratio = current_vol / max(avg_orb_vol, 1)

    # Narrow range warning (ORB < 0.3× ATR → unreliable)
    if orb.atr_ratio < 0.3:
        return {
            "score": 0.0,
            "description": f"ORB range too narrow (ATR ratio {orb.atr_ratio:.2f}) — skip",
            "state": "narrow_range",
            "orb_high": orb.high,
            "orb_low": orb.low,
        }

    if current_close > orb.high:
        # Bullish breakout
        breakout_strength = (current_close - orb.high) / max(orb.range, 0.01)
        vol_score = min(1.0, vol_ratio / volume_multiplier)
        score = min(1.0, 0.5 + breakout_strength * 0.3 + vol_score * 0.2)
        target   = orb.high + 1.5 * orb.range
        stop     = orb.mid
        return {
            "score":      round(score, 3),
            "state":      "breakout_long",
            "orb_high":   orb.high,
            "orb_low":    orb.low,
            "target":     round(target, 2),
            "stop":       round(stop, 2),
            "vol_ratio":  round(vol_ratio, 2),
            "description": (
                f"ORB breakout LONG @ {current_close:.1f} "
                f"(vol {vol_ratio:.1f}× ORB avg), "
                f"target {target:.1f}, stop {stop:.1f}"
            ),
        }

    elif current_close < orb.low:
        # Bearish breakdown
        breakdown_strength = (orb.low - current_close) / max(orb.range, 0.01)
        vol_score = min(1.0, vol_ratio / volume_multiplier)
        score = max(-1.0, -(0.5 + breakdown_strength * 0.3 + vol_score * 0.2))
        target   = orb.low - 1.5 * orb.range
        stop     = orb.mid
        return {
            "score":      round(score, 3),
            "state":      "breakout_short",
            "orb_high":   orb.high,
            "orb_low":    orb.low,
            "target":     round(target, 2),
            "stop":       round(stop, 2),
            "vol_ratio":  round(vol_ratio, 2),
            "description": (
                f"ORB breakdown SHORT @ {current_close:.1f} "
                f"(vol {vol_ratio:.1f}× ORB avg), "
                f"target {target:.1f}, stop {stop:.1f}"
            ),
        }

    else:
        # Inside range
        proximity_to_high = (current_close - orb.low) / max(orb.range, 0.01)
        return {
            "score":      0.0,
            "state":      "inside_range",
            "orb_high":   orb.high,
            "orb_low":    orb.low,
            "proximity":  round(proximity_to_high, 3),
            "description": (
                f"Inside ORB [{orb.low:.1f} – {orb.high:.1f}], "
                f"price @ {current_close:.1f} ({proximity_to_high*100:.0f}% from low)"
            ),
        }
