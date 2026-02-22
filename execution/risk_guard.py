from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from config.settings import (
    IST,
    MAX_CAPITAL_DEPLOYED,
    MAX_DAILY_LOSS_PCT,
    MAX_OPEN_POSITIONS,
    MAX_SINGLE_TRADE_RISK,
    KELLY_FRACTION,
    SQUARE_OFF_CUTOFF,
    VIX_PANIC_THRESHOLD,
    VIX_ELEVATED_THRESHOLD,
)
from config.instruments import lot_size

log = logging.getLogger(__name__)


class RiskGuard:
    def __init__(self, capital: float):
        self.capital = capital

    def check_trade(
        self,
        action:        str,           # BUY / SELL
        symbol:        str,
        size_lots:     int,
        entry_price:   float,
        stop_price:    float,
        open_positions: list[dict],
        daily_pnl_pct:  float,
        india_vix:      float,
        conviction:     float = 0.5,
    ) -> tuple[bool, str, int]:
        """
        Returns (approved, reason, adjusted_lots).
        adjusted_lots may be smaller than requested after sizing adjustments.
        """
        if action not in ("BUY", "SELL"):
            return True, "non-trade action, no check needed", size_lots

        # ── Hard blocks ───────────────────────────────────────────────────

        if daily_pnl_pct <= -MAX_DAILY_LOSS_PCT:
            return False, f"Kill switch: daily P&L {daily_pnl_pct:.2f}% ≤ -{MAX_DAILY_LOSS_PCT*100:.0f}%", 0

        if len(open_positions) >= MAX_OPEN_POSITIONS:
            return False, f"Max positions ({MAX_OPEN_POSITIONS}) reached", 0

        if india_vix >= VIX_PANIC_THRESHOLD:
            return False, f"India VIX panic zone ({india_vix:.1f} ≥ {VIX_PANIC_THRESHOLD})", 0

        now = datetime.now(tz=IST)
        if now.time() >= SQUARE_OFF_CUTOFF and action in ("BUY", "SELL"):
            return False, "No new entries after 3:20 PM IST", 0

        # ── Soft blocks → size reduction ──────────────────────────────────

        lot  = lot_size(symbol)
        risk_per_lot = abs(entry_price - stop_price) * lot

        if risk_per_lot <= 0:
            return False, "Invalid entry/stop (risk = 0)", 0

        # Max loss cap
        max_risk_inr = self.capital * MAX_SINGLE_TRADE_RISK
        max_lots_by_risk = int(max_risk_inr / risk_per_lot)

        # Kelly sizing
        win_rate_proxy = 0.5 + conviction * 0.25   # rough 50–75% win rate from conviction
        kelly_fraction = KELLY_FRACTION * (2 * win_rate_proxy - 1)
        kelly_lots     = max(1, int(self.capital * kelly_fraction / max(entry_price * lot, 1)))

        # VIX multiplier
        if india_vix >= VIX_ELEVATED_THRESHOLD:
            vix_mult = 0.5
        elif india_vix >= 16:
            vix_mult = 0.75
        else:
            vix_mult = 1.0

        final_lots = min(size_lots, max_lots_by_risk, kelly_lots)
        final_lots = max(1, int(final_lots * vix_mult))

        reason = (
            f"Approved: {final_lots} lots "
            f"(requested={size_lots}, risk_cap={max_lots_by_risk}, "
            f"kelly={kelly_lots}, vix_mult={vix_mult:.2f})"
        )
        log.info(reason)
        return True, reason, final_lots

    def should_force_square_off(self, open_positions: list[dict]) -> bool:
        """Returns True if we must square off all positions right now."""
        now = datetime.now(tz=IST)
        return bool(open_positions) and now.time() >= SQUARE_OFF_CUTOFF

    def max_deployable_lots(
        self,
        symbol:      str,
        entry_price: float,
        stop_price:  float,
    ) -> int:
        """Compute maximum lots we can trade respecting all risk limits."""
        lot = lot_size(symbol)
        risk_per_lot = abs(entry_price - stop_price) * lot
        if risk_per_lot <= 0:
            return 0
        max_risk_inr = self.capital * MAX_SINGLE_TRADE_RISK
        return max(0, int(max_risk_inr / risk_per_lot))
