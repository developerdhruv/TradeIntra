import asyncio
import logging
import os
from datetime import datetime, time
from pathlib import Path

import httpx
from dotenv import load_dotenv

# Load .env before any config imports
load_dotenv()

from config.settings import (
    IST, MARKET_OPEN, MARKET_CLOSE, PRE_MARKET_START, SQUARE_OFF_CUTOFF,
    KITE_API_KEY, KITE_ACCESS_TOKEN, DUCKDB_PATH,
)
from config.instruments import get_watchlist_tokens, NSE_FNO_STOCKS, lot_size

from data.storage.tick_store       import TickStore
from data.ingestion.kite_feed      import KiteFeed
from data.ingestion.nse_data       import (
    fetch_fii_dii, fetch_india_vix, fetch_options_chain, fetch_gift_nifty_premium,
)
from data.processors.ohlcv         import BarStreamProcessor

from signals.ml.regime_detector    import RegimeDetector
from signals.ml.price_predictor    import PricePredictor

from agents.tools.signal_aggregator import SignalAggregator
from agents.orchestrator            import TradingOrchestrator

from execution.risk_guard           import RiskGuard
from execution.order_manager        import OrderManager, Order, OrderType, ProductType
from execution.position_tracker     import PositionTracker

# ── Logging setup ──────────────────────────────────────────────────────────────

Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"logs/session_{datetime.now(tz=IST).strftime('%Y%m%d')}.log"),
    ],
)
log = logging.getLogger("tadeintra.main")

# ── Configuration ──────────────────────────────────────────────────────────────

CAPITAL         = float(os.environ.get("CAPITAL_INR", "1000000"))   # ₹10L default
PAPER_TRADING   = os.environ.get("PAPER_TRADING", "true").lower() == "true"
TRADE_SYMBOL    = os.environ.get("TRADE_SYMBOL", "NIFTY")           # primary symbol
DECISION_INTERVAL_S = 300   # run agent cycle every 5 minutes


# ── Macro data state (refreshed periodically) ──────────────────────────────────

class MacroState:
    fii_dii:    dict = {}
    india_vix:  dict = {}
    gift_nifty: dict = {}
    options_chain = None

    async def refresh(self, client: httpx.AsyncClient, nifty_spot: float = 22000.0):
        log.info("Refreshing macro data…")
        self.fii_dii   = await fetch_fii_dii(client)
        self.india_vix = await fetch_india_vix(client)
        self.gift_nifty = await fetch_gift_nifty_premium(nifty_spot, client)
        self.options_chain = await fetch_options_chain(TRADE_SYMBOL, client)
        log.info(
            "Macro refreshed | VIX=%.1f regime=%s | FII=₹%.0fCr | GIFT premium=%.2f%%",
            self.india_vix.get("vix", 0),
            self.india_vix.get("regime", "?"),
            self.fii_dii.get("fii_net", 0),
            self.gift_nifty.get("premium_pct", 0),
        )


# ── Main async loop ────────────────────────────────────────────────────────────

async def run_session():
    log.info("=" * 60)
    log.info("tadeintra starting | capital=₹%.0f | paper=%s | symbol=%s",
             CAPITAL, PAPER_TRADING, TRADE_SYMBOL)
    log.info("=" * 60)

    # ── Initialise all components ──────────────────────────────────────────
    store          = TickStore(DUCKDB_PATH)
    regime_det     = RegimeDetector()
    predictor      = PricePredictor()
    aggregator     = SignalAggregator(regime_detector=regime_det, price_predictor=predictor)
    risk_guard     = RiskGuard(capital=CAPITAL)
    pos_tracker    = PositionTracker(capital=CAPITAL)
    orchestrator   = TradingOrchestrator(
        signal_aggregator=aggregator,
        position_tracker=pos_tracker,
        capital=CAPITAL,
    )
    macro          = MacroState()
    tick_queue     = asyncio.Queue(maxsize=50_000)

    # Kite client (real)
    kite = None
    if not PAPER_TRADING:
        try:
            from kiteconnect import KiteConnect
            kite = KiteConnect(api_key=KITE_API_KEY)
            kite.set_access_token(KITE_ACCESS_TOKEN)
            log.info("Kite client initialised.")
        except Exception as e:
            log.error("Kite init failed: %s — falling back to paper mode.", e)
            PAPER_TRADING = True

    order_mgr = OrderManager(kite_client=kite, risk_guard=risk_guard, paper=PAPER_TRADING)

    # ── Pre-market data fetch ──────────────────────────────────────────────
    async with httpx.AsyncClient(timeout=15) as http_client:
        await macro.refresh(http_client)

    # ── Weekly Monday retraining ───────────────────────────────────────────
    if datetime.now(tz=IST).weekday() == 0:   # Monday
        log.info("Monday — retraining ML models…")
        # In production: load last 90-day 5-min data from TickStore, then train
        # regime_det.train(historical_5m_df)
        # predictor.train(historical_5m_df)
        log.info("ML retraining skipped (no historical data on first run).")

    # ── WebSocket feed ─────────────────────────────────────────────────────
    tokens = get_watchlist_tokens()
    feed   = KiteFeed(tokens=tokens, tick_store=store, tick_queue=tick_queue)

    last_bar_update: dict = {}    # {(symbol, tf): last_completed_bar}

    def on_bar(symbol: str, timeframe: str, bar: dict):
        last_bar_update[(symbol, timeframe)] = bar

    bar_processor = BarStreamProcessor(
        tick_queue=tick_queue,
        store=store,
        on_bar=on_bar,
    )

    # ── Decision loop ──────────────────────────────────────────────────────
    async def decision_loop():
        last_macro_refresh = 0.0
        prev_spot          = 0.0

        while True:
            now = datetime.now(tz=IST)

            # Wait until market opens
            if now.time() < MARKET_OPEN:
                wait_s = (
                    datetime.combine(now.date(), MARKET_OPEN, tzinfo=IST) - now
                ).total_seconds()
                log.info("Waiting %.0f seconds for market open (9:15 AM IST)…", wait_s)
                await asyncio.sleep(max(1, wait_s))
                continue

            # Stop at market close
            if now.time() >= MARKET_CLOSE:
                log.info("Market closed. Session complete.")
                break

            # ── Force square-off at 3:20 PM ──────────────────────────────
            if risk_guard.should_force_square_off(pos_tracker.get_open_positions()):
                log.warning("3:20 PM IST — auto square-off all positions.")
                sq_orders = order_mgr.square_off_all(pos_tracker.get_open_positions())
                for sym in list(pos_tracker._positions.keys()):
                    ltp = feed.latest(sym)
                    exit_p = ltp["ltp"] if ltp else 0.0
                    pos_tracker.close_position(sym, exit_p, reason="eod_square_off")
                log.info("Square-off complete: %d orders placed.", len(sq_orders))
                await asyncio.sleep(120)   # wait until close
                continue

            # ── Refresh macro every 30 min ────────────────────────────────
            import time as _time
            if _time.time() - last_macro_refresh > 1800:
                async with httpx.AsyncClient(timeout=15) as http_client:
                    await macro.refresh(http_client, nifty_spot=prev_spot or 22000)
                last_macro_refresh = _time.time()

            # ── Check stop/target exits ───────────────────────────────────
            exit_list = pos_tracker.check_exits()
            for sym, reason in exit_list:
                pos = pos_tracker._positions.get(sym)
                if pos:
                    ltp_data = feed.latest(sym)
                    exit_p   = ltp_data["ltp"] if ltp_data else pos.ltp
                    order_mgr.square_off_all([pos.to_dict()])
                    pos_tracker.close_position(sym, exit_p, reason=reason)

            # ── Agent decision cycle ──────────────────────────────────────
            df_1m = store.get_ohlcv(TRADE_SYMBOL, timeframe="1m",  limit=78)
            df_5m = store.get_ohlcv(TRADE_SYMBOL, timeframe="5m",  limit=78)

            if df_5m.empty:
                log.debug("Waiting for OHLCV data…")
                await asyncio.sleep(10)
                continue

            df_1m = df_1m.sort_values("ts") if not df_1m.empty else df_1m
            df_5m = df_5m.sort_values("ts")
            prev_spot = float(df_5m["close"].iloc[-1]) if not df_5m.empty else prev_spot

            recent_ticks = feed.recent_ticks(TRADE_SYMBOL, n=500)

            decision = orchestrator.run_cycle(
                symbol          = TRADE_SYMBOL,
                df_1m           = df_1m,
                df_5m           = df_5m,
                ticks           = recent_ticks,
                options_chain   = macro.options_chain,
                india_vix_data  = macro.india_vix,
                fii_dii_data    = macro.fii_dii,
                gift_nifty_data = macro.gift_nifty,
                prev_spot       = prev_spot,
            )

            # ── Execute decision ──────────────────────────────────────────
            action    = decision.get("action", "HOLD")
            symbol    = decision.get("symbol", TRADE_SYMBOL)
            entry     = decision.get("entry") or prev_spot
            stop      = decision.get("stop")  or 0.0
            target    = decision.get("target") or 0.0
            conviction = decision.get("conviction", 0.0)
            req_lots  = decision.get("size_lots", 1)

            log.info(
                "AGENT: %s %s | entry=%.2f stop=%.2f target=%.2f conviction=%.2f | %s",
                action, symbol, entry, stop, target, conviction,
                decision.get("reasoning", "")[:80],
            )

            # Log to store
            store.log_decision({
                "ts":        datetime.now(tz=IST),
                "symbol":    symbol,
                "action":    action,
                "conviction": conviction,
                "size_lots": req_lots,
                "reasoning": decision.get("reasoning", ""),
                "signals":   decision,
            })

            if action in ("BUY", "SELL"):
                approved, reason, final_lots = risk_guard.check_trade(
                    action          = action,
                    symbol          = symbol,
                    size_lots       = req_lots,
                    entry_price     = entry,
                    stop_price      = stop,
                    open_positions  = pos_tracker.get_open_positions(),
                    daily_pnl_pct   = pos_tracker.get_daily_pnl_pct(),
                    india_vix       = macro.india_vix.get("vix", 15.0),
                    conviction      = conviction,
                )
                if approved and final_lots > 0:
                    lot_sz = lot_size(symbol)
                    qty    = final_lots * lot_sz
                    order  = Order(
                        symbol      = symbol,
                        exchange    = "NFO" if symbol in ("NIFTY", "BANKNIFTY") else "NSE",
                        transaction = action,
                        quantity    = qty,
                        order_type  = OrderType.MARKET,
                        product     = ProductType.MIS,
                    )
                    oid = order_mgr.place_order(order)
                    if oid:
                        pos_tracker.open_position(
                            symbol      = symbol,
                            exchange    = order.exchange,
                            side        = action,
                            lots        = final_lots,
                            lot_size_   = lot_sz,
                            entry_price = entry,
                            stop        = stop,
                            target      = target,
                            order_id    = oid,
                        )
                else:
                    log.info("Trade blocked by risk guard: %s", reason)

            elif action == "SQUARE_OFF":
                positions = pos_tracker.get_open_positions()
                order_mgr.square_off_all(positions)
                for p in positions:
                    ltp_data = feed.latest(p["symbol"])
                    exit_p   = ltp_data["ltp"] if ltp_data else p["entry_price"]
                    pos_tracker.close_position(p["symbol"], exit_p, reason="agent_square_off")

            await asyncio.sleep(DECISION_INTERVAL_S)

    # ── Run all tasks concurrently ─────────────────────────────────────────
    try:
        await asyncio.gather(
            feed.start(),                  # WebSocket feed (blocks)
            bar_processor.run(),           # Tick → OHLCV processor
            decision_loop(),               # Agent decision loop
        )
    except asyncio.CancelledError:
        log.info("Session cancelled cleanly.")
    finally:
        feed.stop()
        store.close()
        log.info("Daily P&L: ₹%.2f (%.3f%%)",
                 pos_tracker.get_daily_pnl(),
                 pos_tracker.get_daily_pnl_pct())
        log.info("Trade log: %d trades", len(pos_tracker.get_trade_log()))


def main():
    try:
        asyncio.run(run_session())
    except KeyboardInterrupt:
        log.info("Interrupted by user.")


if __name__ == "__main__":
    main()
