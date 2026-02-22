import asyncio
import logging
import time
from collections import defaultdict, deque
from datetime import datetime

from kiteconnect import KiteTicker
from zoneinfo import ZoneInfo

from config.settings import IST, KITE_API_KEY, KITE_ACCESS_TOKEN
from data.storage.tick_store import TickStore

log = logging.getLogger(__name__)

# Ring buffer depth per symbol (keep last N ticks in RAM for fast signal access)
RING_BUFFER_SIZE = 2000


class KiteFeed:
    """
    Wraps KiteTicker in an async-friendly interface.

    KiteTicker runs its own internal thread (uses websocket-client).
    We bridge into asyncio via a thread-safe queue.
    """

    def __init__(
        self,
        tokens: list[int],
        tick_store: TickStore,
        tick_queue: asyncio.Queue | None = None,
        mode: str = "full",   # 'ltp' | 'quote' | 'full'
    ):
        self.tokens = tokens
        self.store = tick_store
        self.queue = tick_queue or asyncio.Queue(maxsize=10_000)
        self.mode = mode
        self._loop: asyncio.AbstractEventLoop | None = None

        # In-memory ring buffers — {symbol: deque[dict]}
        self.buffers: dict[str, deque] = defaultdict(
            lambda: deque(maxlen=RING_BUFFER_SIZE)
        )

        self._ticker = KiteTicker(KITE_API_KEY, KITE_ACCESS_TOKEN)
        self._ticker.on_connect    = self._on_connect
        self._ticker.on_ticks      = self._on_ticks
        self._ticker.on_close      = self._on_close
        self._ticker.on_error      = self._on_error
        self._ticker.on_reconnect  = self._on_reconnect
        self._ticker.on_noreconnect = self._on_noreconnect

    # ── KiteTicker callbacks (run in KiteTicker's internal thread) ───────────

    def _on_connect(self, ws, response):
        log.info("KiteFeed connected. Subscribing to %d tokens.", len(self.tokens))
        ws.subscribe(self.tokens)
        ws.set_mode(ws.MODE_FULL if self.mode == "full" else ws.MODE_QUOTE, self.tokens)

    def _on_ticks(self, ws, ticks: list[dict]):
        for raw in ticks:
            tick = self._normalise(raw)
            # Write to ring buffer immediately (lock-free, single consumer)
            symbol = tick["symbol"]
            self.buffers[symbol].append(tick)
            # Persist to DuckDB
            self.store.insert_tick(tick)
            # Publish to asyncio queue (thread-safe bridge)
            if self._loop and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(
                    self._put_nowait, tick
                )

    def _put_nowait(self, tick: dict):
        try:
            self.queue.put_nowait(tick)
        except asyncio.QueueFull:
            log.warning("Tick queue full — dropping tick for %s", tick.get("symbol"))

    def _on_close(self, ws, code, reason):
        log.warning("KiteFeed closed: %s %s", code, reason)

    def _on_error(self, ws, code, reason):
        log.error("KiteFeed error: %s %s", code, reason)

    def _on_reconnect(self, ws, attempts):
        log.info("KiteFeed reconnecting (attempt %d)…", attempts)

    def _on_noreconnect(self, ws):
        log.critical("KiteFeed gave up reconnecting.")

    # ── Normalisation ────────────────────────────────────────────────────────

    @staticmethod
    def _normalise(raw: dict) -> dict:
        """Flatten KiteTicker's raw tick dict into our schema."""
        depth = raw.get("depth", {})
        bids = depth.get("buy", [{}])
        asks = depth.get("sell", [{}])

        return {
            "ts":      datetime.fromtimestamp(
                           raw.get("exchange_timestamp", time.time()) / 1000
                           if isinstance(raw.get("exchange_timestamp"), int)
                           else time.time(),
                           tz=IST,
                       ),
            "symbol":  raw.get("tradingsymbol", str(raw.get("instrument_token", ""))),
            "token":   raw.get("instrument_token"),
            "ltp":     raw.get("last_price", 0.0),
            "volume":  raw.get("volume_traded", 0),
            "bid":     bids[0].get("price", 0.0) if bids else 0.0,
            "ask":     asks[0].get("price", 0.0) if asks else 0.0,
            "oi":      raw.get("oi", 0),
            "bid_qty": bids[0].get("quantity", 0) if bids else 0,
            "ask_qty": asks[0].get("quantity", 0) if asks else 0,
        }

    # ── Public API ───────────────────────────────────────────────────────────

    def latest(self, symbol: str) -> dict | None:
        """Return the most recent tick for a symbol (from ring buffer)."""
        buf = self.buffers.get(symbol)
        return buf[-1] if buf else None

    def recent_ticks(self, symbol: str, n: int = 100) -> list[dict]:
        """Return the last N ticks from ring buffer."""
        buf = self.buffers.get(symbol, deque())
        return list(buf)[-n:]

    async def start(self):
        """Connect the WebSocket feed. Blocks until cancelled."""
        self._loop = asyncio.get_running_loop()
        log.info("Starting KiteFeed for %d instruments…", len(self.tokens))
        # KiteTicker.connect() is blocking; run in executor so we don't block the event loop
        await asyncio.get_event_loop().run_in_executor(
            None, lambda: self._ticker.connect(threaded=False)
        )

    def stop(self):
        self._ticker.close()
