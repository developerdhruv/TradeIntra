from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd


class OrderFlowAnalyser:
    """
    Stateful: accumulates ticks over the session.
    Call update(tick) on each incoming tick, then signal() to get current score.
    """

    def __init__(self, window: int = 200):
        self.window = window
        self._ticks: deque[dict] = deque(maxlen=window)
        self._cum_delta: float = 0.0
        self._prev_ltp: float | None = None

    def update(self, tick: dict) -> None:
        bid_qty = tick.get("bid_qty", 0)
        ask_qty = tick.get("ask_qty", 0)
        ltp     = tick.get("ltp", 0.0)
        vol     = tick.get("volume", 0)

        # Tick rule: classify this tick as buy or sell initiated
        if self._prev_ltp is not None:
            if ltp > self._prev_ltp:
                direction = 1    # up-tick → buy
            elif ltp < self._prev_ltp:
                direction = -1   # down-tick → sell
            else:
                direction = 0
            self._cum_delta += direction * max(vol, 0)

        self._prev_ltp = ltp
        self._ticks.append({
            "ltp":     ltp,
            "bid_qty": bid_qty,
            "ask_qty": ask_qty,
            "volume":  vol,
        })

    def signal(self) -> dict:
        if len(self._ticks) < 20:
            return {"score": 0.0, "description": "insufficient ticks"}

        ticks = list(self._ticks)
        bid_qtys = np.array([t["bid_qty"] for t in ticks], dtype=float)
        ask_qtys = np.array([t["ask_qty"] for t in ticks], dtype=float)

        # OFI: net bid minus ask pressure
        total = bid_qtys + ask_qtys
        net   = bid_qtys - ask_qtys
        ofi_raw   = np.sum(net) / max(np.sum(total), 1)

        # Recent OFI (last 20 ticks) vs session OFI
        recent_net   = np.sum(net[-20:])
        recent_total = np.sum(total[-20:])
        ofi_recent   = recent_net / max(recent_total, 1)

        # Cumulative delta normalised
        cum_delta_norm = np.tanh(self._cum_delta / max(np.sum([t["volume"] for t in ticks]), 1) * 10)

        # Composite score
        score = 0.4 * np.clip(ofi_raw * 3, -1, 1) \
              + 0.4 * np.clip(ofi_recent * 3, -1, 1) \
              + 0.2 * cum_delta_norm

        score = float(np.clip(score, -1.0, 1.0))

        direction = "bullish" if score > 0.2 else "bearish" if score < -0.2 else "neutral"
        return {
            "score":          round(score, 3),
            "ofi_session":    round(float(ofi_raw), 4),
            "ofi_recent":     round(float(ofi_recent), 4),
            "cum_delta":      round(self._cum_delta, 0),
            "direction":      direction,
            "description":    (
                f"OFI {direction}: session={ofi_raw:.3f}, "
                f"recent={ofi_recent:.3f}, Δ={self._cum_delta:.0f}"
            ),
        }


def compute_order_flow_signal(ticks: list[dict]) -> dict:
    """Stateless version — pass a list of recent tick dicts."""
    analyser = OrderFlowAnalyser(window=len(ticks) + 1)
    for t in ticks:
        analyser.update(t)
    return analyser.signal()
