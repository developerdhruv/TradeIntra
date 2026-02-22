from __future__ import annotations
import numpy as np


# Thresholds in INR Crores
SIGNIFICANT_FLOW = 500      # ₹500 Cr
LARGE_FLOW       = 2_000    # ₹2,000 Cr
MASSIVE_FLOW     = 5_000    # ₹5,000 Cr


def flow_magnitude_score(net_crores: float) -> float:
    """
    Convert net flow (INR Cr) to a [0, 1] magnitude weight.
    Non-linear: additional flow has diminishing marginal impact.
    """
    abs_flow = abs(net_crores)
    if abs_flow < SIGNIFICANT_FLOW:
        return abs_flow / SIGNIFICANT_FLOW * 0.3
    elif abs_flow < LARGE_FLOW:
        return 0.3 + (abs_flow - SIGNIFICANT_FLOW) / (LARGE_FLOW - SIGNIFICANT_FLOW) * 0.4
    elif abs_flow < MASSIVE_FLOW:
        return 0.7 + (abs_flow - LARGE_FLOW) / (MASSIVE_FLOW - LARGE_FLOW) * 0.2
    else:
        return 0.9 + min(0.1, (abs_flow - MASSIVE_FLOW) / MASSIVE_FLOW * 0.1)


def compute_fii_dii_signal(data: dict) -> dict:
    """
    data: output from nse_data.fetch_fii_dii()
    Returns a directional signal score [-1, 1].
    """
    fii_net = float(data.get("fii_net", 0.0))
    dii_net = float(data.get("dii_net", 0.0))

    fii_dir = 1 if fii_net > 0 else -1
    dii_dir = 1 if dii_net > 0 else -1

    fii_mag = flow_magnitude_score(fii_net)
    dii_mag = flow_magnitude_score(dii_net)

    # FII carries 70% weight, DII 30%
    fii_contribution = fii_dir * fii_mag * 0.70
    dii_contribution = dii_dir * dii_mag * 0.30

    raw_score = fii_contribution + dii_contribution
    score = float(np.clip(raw_score, -1.0, 1.0))

    # Classification
    if fii_dir == 1 and dii_dir == 1:
        sentiment = "strongly bullish"
    elif fii_dir == 1 and dii_dir == -1:
        sentiment = "mildly bullish (FII buying, DII selling)"
    elif fii_dir == -1 and dii_dir == 1:
        sentiment = "mildly bearish (FII selling, DII buying)"
    else:
        sentiment = "strongly bearish"

    return {
        "score":     round(score, 3),
        "fii_net":   fii_net,
        "dii_net":   dii_net,
        "sentiment": sentiment,
        "description": (
            f"FII: ₹{fii_net:+,.0f}Cr  DII: ₹{dii_net:+,.0f}Cr → {sentiment}"
        ),
    }
