from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from enum import Enum
from typing import Optional

from config.settings import IST, KITE_ACCESS_TOKEN, KITE_API_KEY
from config.instruments import lot_size
from execution.risk_guard import RiskGuard

log = logging.getLogger(__name__)


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT  = "LIMIT"
    SL     = "SL"
    SL_M   = "SL-M"


class ProductType(str, Enum):
    MIS = "MIS"   # Intraday margin — auto squared off by broker at end of day
    NRML = "NRML" # Normal (F&O overnight)
    CNC  = "CNC"  # Cash-and-carry (equity delivery)


class Order:
    def __init__(
        self,
        symbol:       str,
        exchange:     str,
        transaction:  str,    # BUY / SELL
        quantity:     int,    # in shares/lots
        order_type:   OrderType,
        product:      ProductType = ProductType.MIS,
        price:        float = 0.0,
        trigger_price: float = 0.0,
        tag:          str = "tadeintra",
    ):
        self.symbol        = symbol
        self.exchange      = exchange
        self.transaction   = transaction
        self.quantity      = quantity
        self.order_type    = order_type
        self.product       = product
        self.price         = price
        self.trigger_price = trigger_price
        self.tag           = tag
        self.order_id: Optional[str] = None
        self.status:   str           = "PENDING"
        self.filled_qty: int         = 0
        self.avg_price:  float       = 0.0
        self.placed_at:  datetime    = datetime.now(tz=IST)


class OrderManager:
    """
    Thin wrapper around KiteConnect's order API.
    Paper-trading mode (PAPER=True) simulates fills without real orders.
    """

    def __init__(self, kite_client, risk_guard: RiskGuard, paper: bool = True):
        self.kite       = kite_client
        self.risk_guard = risk_guard
        self.paper      = paper
        self._orders:   list[Order] = []
        self._paper_fill_count = 0

    def place_order(self, order: Order) -> Optional[str]:
        """Place order via Kite API or simulate in paper mode. Returns order_id."""
        if self.paper:
            return self._paper_place(order)

        try:
            order_id = self.kite.place_order(
                tradingsymbol  = order.symbol,
                exchange       = order.exchange,
                transaction_type = order.transaction,
                quantity       = order.quantity,
                order_type     = order.order_type.value,
                product        = order.product.value,
                price          = order.price if order.order_type == OrderType.LIMIT else None,
                trigger_price  = order.trigger_price or None,
                tag            = order.tag,
                variety        = "regular",
            )
            order.order_id = str(order_id)
            order.status   = "OPEN"
            self._orders.append(order)
            log.info("Placed %s: %s %s %d qty → order_id=%s",
                     order.order_type, order.transaction, order.symbol,
                     order.quantity, order_id)
            return str(order_id)
        except Exception as e:
            log.error("Order placement failed for %s: %s", order.symbol, e)
            return None

    def _paper_place(self, order: Order) -> str:
        """Simulate order fill at current LTP (paper trading)."""
        self._paper_fill_count += 1
        oid = f"PAPER-{self._paper_fill_count:05d}"
        order.order_id   = oid
        order.status     = "COMPLETE"
        order.filled_qty = order.quantity
        order.avg_price  = order.price or order.trigger_price or 0.0
        self._orders.append(order)
        log.info("[PAPER] %s %s %d @ %.2f → %s",
                 order.transaction, order.symbol, order.quantity, order.avg_price, oid)
        return oid

    def cancel_order(self, order_id: str) -> bool:
        if self.paper:
            return True
        try:
            self.kite.cancel_order(variety="regular", order_id=order_id)
            return True
        except Exception as e:
            log.error("Cancel failed for %s: %s", order_id, e)
            return False

    def square_off_all(self, open_positions: list[dict]) -> list[str]:
        """Emergency or end-of-day square-off of all open positions."""
        order_ids = []
        for pos in open_positions:
            # Reverse transaction to close
            close_txn = "SELL" if pos["side"] == "BUY" else "BUY"
            order = Order(
                symbol      = pos["symbol"],
                exchange    = pos.get("exchange", "NSE"),
                transaction = close_txn,
                quantity    = pos["quantity"],
                order_type  = OrderType.MARKET,
                product     = ProductType.MIS,
                tag         = "square_off",
            )
            oid = self.place_order(order)
            if oid:
                order_ids.append(oid)
        return order_ids

    async def twap_execute(
        self,
        symbol:      str,
        exchange:    str,
        transaction: str,
        total_qty:   int,
        slices:      int = 5,
        interval_s:  float = 30.0,
    ) -> list[str]:
        """
        TWAP: split large orders into `slices` child orders spaced by interval_s seconds.
        Reduces market impact for orders > 5 lots.
        """
        slice_qty  = total_qty // slices
        remainder  = total_qty % slices
        order_ids  = []

        for i in range(slices):
            qty = slice_qty + (remainder if i == slices - 1 else 0)
            if qty <= 0:
                continue
            order = Order(
                symbol      = symbol,
                exchange    = exchange,
                transaction = transaction,
                quantity    = qty,
                order_type  = OrderType.MARKET,
                product     = ProductType.MIS,
                tag         = f"twap_{i+1}of{slices}",
            )
            oid = self.place_order(order)
            if oid:
                order_ids.append(oid)
            if i < slices - 1:
                await asyncio.sleep(interval_s)

        return order_ids

    def get_order_history(self) -> list[dict]:
        return [
            {
                "order_id":   o.order_id,
                "symbol":     o.symbol,
                "transaction": o.transaction,
                "quantity":   o.quantity,
                "avg_price":  o.avg_price,
                "status":     o.status,
                "placed_at":  o.placed_at.isoformat(),
            }
            for o in self._orders
        ]
