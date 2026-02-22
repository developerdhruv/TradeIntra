from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from config.settings import IST

log = logging.getLogger(__name__)


@dataclass
class Position:
    symbol:      str
    exchange:    str
    side:        str          # BUY / SELL
    quantity:    int          # in shares (lot_size × lots)
    lots:        int
    entry_price: float
    ltp:         float = 0.0
    stop:        float = 0.0
    target:      float = 0.0
    order_id:    str   = ""
    opened_at:   datetime = field(default_factory=lambda: datetime.now(tz=IST))
    closed_at:   Optional[datetime] = None
    realised_pnl: float = 0.0

    @property
    def unrealised_pnl(self) -> float:
        """Current MTM P&L in INR."""
        if self.side == "BUY":
            return (self.ltp - self.entry_price) * self.quantity
        else:
            return (self.entry_price - self.ltp) * self.quantity

    @property
    def unrealised_pnl_pct(self) -> float:
        return self.unrealised_pnl / max(self.entry_price * self.quantity, 1) * 100

    @property
    def is_stopped_out(self) -> bool:
        if self.stop <= 0:
            return False
        if self.side == "BUY":
            return self.ltp <= self.stop
        return self.ltp >= self.stop

    @property
    def is_at_target(self) -> bool:
        if self.target <= 0:
            return False
        if self.side == "BUY":
            return self.ltp >= self.target
        return self.ltp <= self.target

    def to_dict(self) -> dict:
        return {
            "symbol":           self.symbol,
            "exchange":         self.exchange,
            "side":             self.side,
            "quantity":         self.quantity,
            "lots":             self.lots,
            "entry_price":      self.entry_price,
            "ltp":              self.ltp,
            "stop":             self.stop,
            "target":           self.target,
            "unrealised_pnl":   round(self.unrealised_pnl, 2),
            "unrealised_pnl_pct": round(self.unrealised_pnl_pct, 3),
            "order_id":         self.order_id,
            "opened_at":        self.opened_at.isoformat(),
        }


class PositionTracker:
    def __init__(self, capital: float, kite_client=None):
        self.capital       = capital
        self.kite          = kite_client
        self._positions:   dict[str, Position] = {}   # symbol → Position
        self._trade_log:   list[dict]           = []
        self._daily_realised: float             = 0.0

    # ── Position lifecycle ────────────────────────────────────────────────────

    def open_position(
        self,
        symbol:      str,
        exchange:    str,
        side:        str,
        lots:        int,
        lot_size_:   int,
        entry_price: float,
        stop:        float,
        target:      float,
        order_id:    str = "",
    ) -> Position:
        qty = lots * lot_size_
        pos = Position(
            symbol       = symbol,
            exchange     = exchange,
            side         = side,
            quantity     = qty,
            lots         = lots,
            entry_price  = entry_price,
            ltp          = entry_price,
            stop         = stop,
            target       = target,
            order_id     = order_id,
        )
        self._positions[symbol] = pos
        log.info("Opened position: %s %s %d lots @ %.2f | SL=%.2f TGT=%.2f",
                 side, symbol, lots, entry_price, stop, target)
        return pos

    def close_position(self, symbol: str, exit_price: float, reason: str = "") -> Optional[dict]:
        pos = self._positions.pop(symbol, None)
        if not pos:
            return None

        pnl = pos.unrealised_pnl  # calculated at exit_price if we update ltp first
        pos.ltp = exit_price
        pnl = pos.unrealised_pnl
        pos.realised_pnl = pnl
        pos.closed_at    = datetime.now(tz=IST)

        self._daily_realised += pnl
        trade_record = {
            **pos.to_dict(),
            "exit_price":   exit_price,
            "realised_pnl": round(pnl, 2),
            "pnl_pct":      round(pnl / max(pos.entry_price * pos.quantity, 1) * 100, 3),
            "reason":       reason,
            "closed_at":    pos.closed_at.isoformat(),
        }
        self._trade_log.append(trade_record)
        log.info("Closed position: %s @ %.2f | P&L ₹%.2f (%.2f%%) — %s",
                 symbol, exit_price, pnl, trade_record["pnl_pct"], reason)
        return trade_record

    # ── LTP updates ──────────────────────────────────────────────────────────

    def update_ltp(self, symbol: str, ltp: float) -> None:
        pos = self._positions.get(symbol)
        if pos:
            pos.ltp = ltp

    def check_exits(self) -> list[str]:
        """Return symbols that have hit their stop or target."""
        to_exit = []
        for sym, pos in self._positions.items():
            if pos.is_stopped_out:
                log.warning("Stop hit for %s: ltp=%.2f, stop=%.2f", sym, pos.ltp, pos.stop)
                to_exit.append((sym, "stop_loss"))
            elif pos.is_at_target:
                log.info("Target hit for %s: ltp=%.2f, target=%.2f", sym, pos.ltp, pos.target)
                to_exit.append((sym, "target"))
        return to_exit

    # ── Queries ───────────────────────────────────────────────────────────────

    def get_open_positions(self) -> list[dict]:
        return [p.to_dict() for p in self._positions.values()]

    def get_total_unrealised_pnl(self) -> float:
        return sum(p.unrealised_pnl for p in self._positions.values())

    def get_daily_pnl(self) -> float:
        return self._daily_realised + self.get_total_unrealised_pnl()

    def get_daily_pnl_pct(self) -> float:
        return self.get_daily_pnl() / max(self.capital, 1) * 100

    def get_trade_log(self) -> list[dict]:
        return self._trade_log.copy()

    def reconcile_with_broker(self) -> None:
        """Pull positions from Kite API and update our internal tracker."""
        if not self.kite:
            return
        try:
            broker_positions = self.kite.positions().get("net", [])
            for bp in broker_positions:
                sym = bp.get("tradingsymbol")
                qty = bp.get("quantity", 0)
                if sym in self._positions and qty == 0:
                    # Broker shows closed (auto square-off)
                    log.info("Broker squared off %s — removing from tracker.", sym)
                    self._positions.pop(sym, None)
        except Exception as e:
            log.warning("Broker reconciliation failed: %s", e)
