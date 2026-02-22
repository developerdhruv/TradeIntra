from __future__ import annotations

import numpy as np
import pandas as pd


def classify_oi_move(price_change: float, oi_change: float) -> str:
    """
    Classic OI interpretation matrix:

    Price ↑, OI ↑ → Long Buildup (bullish continuation)
    Price ↑, OI ↓ → Short Covering (bullish but weaker — could fade)
    Price ↓, OI ↑ → Short Buildup (bearish continuation)
    Price ↓, OI ↓ → Long Unwinding (bearish but weaker — could bounce)
    """
    if price_change > 0 and oi_change > 0:
        return "long_buildup"
    elif price_change > 0 and oi_change <= 0:
        return "short_covering"
    elif price_change <= 0 and oi_change > 0:
        return "short_buildup"
    else:
        return "long_unwinding"


def score_oi_classification(classification: str) -> float:
    """Convert OI classification to directional score."""
    return {
        "long_buildup":    0.7,
        "short_covering":  0.3,
        "short_buildup":  -0.7,
        "long_unwinding": -0.3,
    }.get(classification, 0.0)


def compute_oi_levels(chain: pd.DataFrame, spot_price: float) -> dict:
    """
    Identify key OI-based support/resistance levels from the options chain.

    Highest CE OI strike = resistance (gamma wall — sellers protect)
    Highest PE OI strike = support   (gamma wall — sellers protect)

    Returns:
      resistance: list of top resistance strikes with OI
      support:    list of top support strikes with OI
      atm_strike: nearest strike to spot
      ce_oi_skew: CE heavy (bearish sentiment) vs PE heavy (bullish sentiment)
    """
    if chain.empty:
        return {
            "resistance": [],
            "support": [],
            "atm_strike": round(spot_price / 50) * 50,
            "ce_oi_skew": 0.0,
            "signal": 0.0,
        }

    df = chain.copy()
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df = df.dropna(subset=["strike"])

    # Find ATM
    df["dist"] = (df["strike"] - spot_price).abs()
    atm_strike = float(df.loc[df["dist"].idxmin(), "strike"])

    # OTM CE (resistance) — strikes above spot
    otm_ce = df[df["strike"] > spot_price].nlargest(3, "ce_oi")
    # OTM PE (support) — strikes below spot
    otm_pe = df[df["strike"] < spot_price].nlargest(3, "pe_oi")

    resistance = [
        {"strike": row["strike"], "ce_oi": row["ce_oi"]}
        for _, row in otm_ce.iterrows()
    ]
    support = [
        {"strike": row["strike"], "pe_oi": row["pe_oi"]}
        for _, row in otm_pe.iterrows()
    ]

    # ATM OI skew
    atm_row = df[df["strike"] == atm_strike]
    if not atm_row.empty:
        ce_atm = float(atm_row["ce_oi"].sum())
        pe_atm = float(atm_row["pe_oi"].sum())
        total_atm = ce_atm + pe_atm
        # Positive skew = more PE at ATM → bullish (put sellers dominate)
        ce_oi_skew = (pe_atm - ce_atm) / max(total_atm, 1)
    else:
        ce_oi_skew = 0.0

    signal = float(np.clip(ce_oi_skew * 1.5, -0.6, 0.6))

    return {
        "resistance":  resistance,
        "support":     support,
        "atm_strike":  atm_strike,
        "ce_oi_skew":  round(ce_oi_skew, 4),
        "signal":      round(signal, 3),
    }


def compute_oi_signal(
    chain: pd.DataFrame,
    spot_price: float,
    prev_spot: float,
    max_pain: float,
) -> dict:
    """
    Composite OI signal combining:
    - OI levels (support/resistance proximity)
    - ATM OI skew
    - Max pain pull
    - Overall F&O sentiment (PCR derived)
    """
    if chain.empty:
        return {"score": 0.0, "description": "no chain data"}

    levels = compute_oi_levels(chain, spot_price)

    # Price vs max pain
    if max_pain > 0:
        mp_distance = (spot_price - max_pain) / max(max_pain, 1) * 100
        # Price above max pain → gravitational pull downward (expiry day more pronounced)
        mp_signal = float(np.clip(-mp_distance / 2, -0.5, 0.5))
    else:
        mp_signal = 0.0
        mp_distance = 0.0

    # Proximity to OI walls
    res_wall = levels["resistance"][0]["strike"] if levels["resistance"] else spot_price * 1.05
    sup_wall = levels["support"][0]["strike"]    if levels["support"]    else spot_price * 0.95

    dist_to_res = (res_wall - spot_price) / max(spot_price, 1) * 100
    dist_to_sup = (spot_price - sup_wall) / max(spot_price, 1) * 100

    # Closer to support → less downside room (somewhat bullish)
    wall_signal = float(np.clip((dist_to_res - dist_to_sup) / 5, -0.4, 0.4))

    # Composite
    score = 0.5 * levels["signal"] + 0.3 * mp_signal + 0.2 * wall_signal
    score = float(np.clip(score, -1.0, 1.0))

    description = (
        f"OI analysis: ATM skew={levels['ce_oi_skew']:.3f}, "
        f"resistance={res_wall:.0f} ({dist_to_res:.1f}% away), "
        f"support={sup_wall:.0f} ({dist_to_sup:.1f}% away), "
        f"max_pain={max_pain:.0f} ({mp_distance:+.1f}%)"
    )

    return {
        "score":        round(score, 3),
        "levels":       levels,
        "max_pain":     max_pain,
        "mp_signal":    round(mp_signal, 3),
        "wall_signal":  round(wall_signal, 3),
        "description":  description,
    }
