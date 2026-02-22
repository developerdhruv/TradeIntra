import asyncio
import logging
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Callable, Optional

import pandas as pd

from config.settings import IST
from data.storage.tick_store import TickStore

log = logging.getLogger(__name__)

TIMEFRAMES = {
    "1m":  timedelta(minutes=1),
    "3m":  timedelta(minutes=3),
    "5m":  timedelta(minutes=5),
    "15m": timedelta(minutes=15),
}


def _floor_ts(ts: datetime, tf: timedelta) -> datetime:
    """Floor timestamp to the nearest timeframe boundary."""
    epoch = datetime(ts.year, ts.month, ts.day, tzinfo=ts.tzinfo)
    total_seconds = int((ts - epoch).total_seconds())
    floored = total_seconds - (total_seconds % int(tf.total_seconds()))
    return epoch + timedelta(seconds=floored)


class OHLCVBuilder:
    """
    Maintains a partial-candle state per (symbol, timeframe).
    Emits completed bars via an optional on_bar callback.
    """

    def __init__(
        self,
        store: TickStore,
        on_bar: Optional[Callable[[str, str, dict], None]] = None,
    ):
        self.store = store
        self.on_bar = on_bar
        # {(symbol, timeframe): {ts_start, open, high, low, close, volume, oi, tpv, total_vol}}
        self._partials: dict[tuple, dict] = defaultdict(dict)

    def process_tick(self, tick: dict) -> list[dict]:
        """Feed one tick. Returns list of completed bars (if any)."""
        completed = []
        ts: datetime  = tick["ts"]
        symbol: str   = tick["symbol"]
        ltp: float    = tick.get("ltp", 0.0)
        vol: int      = tick.get("volume", 0)
        oi: int       = tick.get("oi", 0)

        for tf_name, tf_delta in TIMEFRAMES.items():
            bar_start = _floor_ts(ts, tf_delta)
            key = (symbol, tf_name)
            p = self._partials[key]

            if not p or p["ts"] != bar_start:
                # Previous bar completed → emit
                if p:
                    bar = self._finalise(p, symbol, tf_name)
                    completed.append(bar)
                    if self.on_bar:
                        self.on_bar(symbol, tf_name, bar)

                # Start new partial bar
                self._partials[key] = {
                    "ts":       bar_start,
                    "open":     ltp,
                    "high":     ltp,
                    "low":      ltp,
                    "close":    ltp,
                    "volume":   vol,
                    "oi":       oi,
                    "tpv":      ltp * vol,   # for VWAP
                    "total_vol": vol,
                }
            else:
                # Update existing partial bar
                p["high"]  = max(p["high"], ltp)
                p["low"]   = min(p["low"],  ltp)
                p["close"] = ltp
                p["volume"] = vol   # cumulative session volume from Kite
                # Tick volume (delta) for VWAP calculation
                tick_vol = max(vol - p.get("_prev_vol", 0), 0)
                p["tpv"] += ltp * tick_vol
                p["total_vol"] += tick_vol
                p["_prev_vol"] = vol
                p["oi"] = oi

        if completed:
            self.store.upsert_ohlcv(completed)

        return completed

    @staticmethod
    def _finalise(p: dict, symbol: str, timeframe: str) -> dict:
        vwap = p["tpv"] / max(p["total_vol"], 1)
        return {
            "ts":        p["ts"],
            "symbol":    symbol,
            "timeframe": timeframe,
            "open":      p["open"],
            "high":      p["high"],
            "low":       p["low"],
            "close":     p["close"],
            "volume":    p["volume"],
            "oi":        p["oi"],
            "vwap":      round(vwap, 2),
        }

    def snapshot(self, symbol: str, timeframe: str) -> dict | None:
        """Return live (incomplete) current bar."""
        p = self._partials.get((symbol, timeframe))
        if not p:
            return None
        return self._finalise(dict(p), symbol, timeframe)


class BarStreamProcessor:
    """
    Async task that drains the tick_queue, builds OHLCV bars,
    and triggers downstream signal computation via on_bar.
    """

    def __init__(
        self,
        tick_queue: asyncio.Queue,
        store: TickStore,
        on_bar: Optional[Callable] = None,
    ):
        self.tick_queue = tick_queue
        self.builder = OHLCVBuilder(store=store, on_bar=on_bar)

    async def run(self):
        log.info("BarStreamProcessor started.")
        while True:
            try:
                tick = await asyncio.wait_for(self.tick_queue.get(), timeout=5.0)
                self.builder.process_tick(tick)
                self.tick_queue.task_done()
            except asyncio.TimeoutError:
                pass   # normal during market close
            except asyncio.CancelledError:
                log.info("BarStreamProcessor shutting down.")
                break
            except Exception as e:
                log.exception("BarStreamProcessor error: %s", e)
