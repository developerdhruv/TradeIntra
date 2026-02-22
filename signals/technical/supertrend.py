from __future__ import annotations

import numpy as np
import pandas as pd


def compute_supertrend(
    df: pd.DataFrame,   # columns: high, low, close
    period: int = 10,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """
    Compute Supertrend and return df with added columns:
    atr, basic_upper, basic_lower, final_upper, final_lower, supertrend, direction
    direction: 1 = bullish (price above), -1 = bearish (price below)
    """
    df = df.copy()
    hl2 = (df["high"] + df["low"]) / 2

    # True Range
    df["tr"] = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"]  - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = df["tr"].ewm(span=period, adjust=False).mean()

    df["basic_upper"] = hl2 + multiplier * df["atr"]
    df["basic_lower"] = hl2 - multiplier * df["atr"]

    final_upper = [np.nan] * len(df)
    final_lower = [np.nan] * len(df)
    supertrend  = [np.nan] * len(df)
    direction   = [1] * len(df)

    for i in range(1, len(df)):
        bu = df["basic_upper"].iloc[i]
        bl = df["basic_lower"].iloc[i]
        prev_fu = final_upper[i - 1] if not np.isnan(final_upper[i - 1]) else bu
        prev_fl = final_lower[i - 1] if not np.isnan(final_lower[i - 1]) else bl
        prev_close = df["close"].iloc[i - 1]
        close = df["close"].iloc[i]

        # Upper band logic
        final_upper[i] = bu if bu < prev_fu or prev_close > prev_fu else prev_fu
        # Lower band logic
        final_lower[i] = bl if bl > prev_fl or prev_close < prev_fl else prev_fl

        # Direction
        if supertrend[i - 1] == final_upper[i - 1]:
            # Previously bearish
            direction[i] = -1 if close < final_upper[i] else 1
        else:
            # Previously bullish
            direction[i] = 1 if close > final_lower[i] else -1

        supertrend[i] = final_lower[i] if direction[i] == 1 else final_upper[i]

    df["final_upper"] = final_upper
    df["final_lower"] = final_lower
    df["supertrend"]  = supertrend
    df["st_direction"] = direction
    return df


def compute_supertrend_signal(df: pd.DataFrame) -> dict:
    """
    Returns signal from Supertrend on the given OHLCV DataFrame.
    """
    if df is None or len(df) < 15:
        return {"score": 0.0, "description": "insufficient data"}

    df_st = compute_supertrend(df)
    current  = df_st.iloc[-1]
    previous = df_st.iloc[-2]

    direction = int(current["st_direction"])
    prev_dir  = int(previous["st_direction"])
    close     = float(current["close"])
    st_line   = float(current["supertrend"])

    flipped   = direction != prev_dir
    distance  = abs(close - st_line) / max(st_line, 0.01) * 100  # % distance

    if direction == 1:
        # Bullish
        score = 0.8 if flipped else min(0.6, 0.3 + distance * 0.05)
        description = (
            f"Supertrend BULLISH {'↑ FLIP' if flipped else ''} | "
            f"price {close:.1f} > ST {st_line:.1f} ({distance:.2f}% above)"
        )
    else:
        # Bearish
        score = -0.8 if flipped else max(-0.6, -(0.3 + distance * 0.05))
        description = (
            f"Supertrend BEARISH {'↓ FLIP' if flipped else ''} | "
            f"price {close:.1f} < ST {st_line:.1f} ({distance:.2f}% below)"
        )

    return {
        "score":       round(score, 3),
        "direction":   "bullish" if direction == 1 else "bearish",
        "flipped":     flipped,
        "supertrend":  round(st_line, 2),
        "close":       round(close, 2),
        "atr":         round(float(current["atr"]), 2),
        "description": description,
    }
