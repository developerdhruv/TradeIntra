from __future__ import annotations

import numpy as np
import pandas as pd


def compute_vwap_signal(
    df: pd.DataFrame,   # OHLCV with columns: close, high, low, volume, vwap
    std_multiplier: float = 1.5,
) -> dict:
    """
    Returns a signal dict:
      score      : float in [-1, 1]  (negative = bearish, positive = bullish)
      deviation  : current price deviation from VWAP in std units
      band_upper : VWAP + N * std
      band_lower : VWAP - N * std
      description: human-readable explanation
    """
    if df is None or len(df) < 10:
        return {"score": 0.0, "description": "insufficient data", "deviation": 0.0}

    df = df.copy().sort_values("ts") if "ts" in df.columns else df.copy()
    close = df["close"].values
    vwap  = df["vwap"].values

    # Price deviation from VWAP
    deviations = close - vwap
    std = np.std(deviations) if len(deviations) > 1 else 1.0
    current_dev = deviations[-1]
    dev_z = current_dev / max(std, 0.01)

    band_upper = vwap[-1] + std_multiplier * std
    band_lower = vwap[-1] - std_multiplier * std
    current_close = close[-1]
    current_vwap  = vwap[-1]

    # VWAP slope (last 5 bars)
    if len(vwap) >= 5:
        slope = (vwap[-1] - vwap[-5]) / max(vwap[-5], 0.01) * 100
    else:
        slope = 0.0

    # Signal logic
    if current_close > band_upper:
        # Extended above VWAP → mean-reversion SHORT or continuation SHORT
        score = -0.7
        description = f"Price {current_close:.1f} above VWAP band {band_upper:.1f} → stretched"
    elif current_close < band_lower:
        # Extended below VWAP → mean-reversion LONG
        score = 0.7
        description = f"Price {current_close:.1f} below VWAP band {band_lower:.1f} → oversold bounce"
    elif current_close > current_vwap:
        # Above VWAP but within band → mild bullish
        score = min(0.4, dev_z * 0.2)
        description = f"Price above VWAP (z={dev_z:.2f}), slope={slope:.3f}%"
    elif current_close < current_vwap:
        # Below VWAP → mild bearish
        score = max(-0.4, dev_z * 0.2)
        description = f"Price below VWAP (z={dev_z:.2f}), slope={slope:.3f}%"
    else:
        score = 0.0
        description = "Price at VWAP — neutral"

    # Amplify/reduce by VWAP slope
    if slope > 0.1 and score > 0:
        score = min(1.0, score * 1.2)
    elif slope < -0.1 and score < 0:
        score = max(-1.0, score * 1.2)

    return {
        "score":       round(score, 3),
        "deviation":   round(current_dev, 2),
        "deviation_z": round(dev_z, 3),
        "vwap":        round(current_vwap, 2),
        "band_upper":  round(band_upper, 2),
        "band_lower":  round(band_lower, 2),
        "slope":       round(slope, 4),
        "description": description,
    }
