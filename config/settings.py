import os
from zoneinfo import ZoneInfo
from datetime import time

IST = ZoneInfo("Asia/Kolkata")

# ── Market Hours (IST) ────────────────────────────────────────────────────────
MARKET_OPEN        = time(9, 15)
MARKET_CLOSE       = time(15, 30)
PRE_MARKET_START   = time(9, 0)
SQUARE_OFF_CUTOFF  = time(15, 20)   # Hard square-off before SEBI deadline
ORB_PERIOD_MINUTES = 15             # Opening Range: first 15 min candles

# ── Broker — Zerodha KiteConnect ──────────────────────────────────────────────
KITE_API_KEY     = os.environ.get("KITE_API_KEY", "")
KITE_API_SECRET  = os.environ.get("KITE_API_SECRET", "")
KITE_ACCESS_TOKEN = os.environ.get("KITE_ACCESS_TOKEN", "")  # refreshed daily

# ── Broker — AngelOne SmartAPI (fallback) ─────────────────────────────────────
ANGEL_API_KEY    = os.environ.get("ANGEL_API_KEY", "")
ANGEL_CLIENT_ID  = os.environ.get("ANGEL_CLIENT_ID", "")
ANGEL_PASSWORD   = os.environ.get("ANGEL_PASSWORD", "")
ANGEL_TOTP_KEY   = os.environ.get("ANGEL_TOTP_KEY", "")

# ── LLM — Anthropic ───────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
LLM_MODEL         = "claude-sonnet-4-6"
LLM_MAX_TOKENS    = 4096

# ── News / Sentiment ──────────────────────────────────────────────────────────
NEWSAPI_KEY       = os.environ.get("NEWSAPI_KEY", "")

# ── Storage ───────────────────────────────────────────────────────────────────
DUCKDB_PATH  = os.environ.get("DUCKDB_PATH", "data/market.duckdb")
REDIS_URL    = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
LOG_DIR      = "logs"

# ── Universe ──────────────────────────────────────────────────────────────────
# NSE F&O core indices (KiteConnect instrument tokens)
INDEX_UNIVERSE = {
    "NIFTY 50":     256265,
    "NIFTY BANK":   260105,
    "INDIA VIX":    264969,
    "NIFTY FIN SERVICE": 257801,
    "NIFTY MIDCAP SELECT": 288009,
}

# Top liquid F&O stocks — Nifty 50 heavyweights
STOCK_UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "ITC", "SBIN", "BAJFINANCE", "AXISBANK",
    "KOTAKBANK", "MARUTI", "LT", "ASIANPAINT", "TITAN",
    "ULTRACEMCO", "WIPRO", "SUNPHARMA", "NTPC", "ONGC",
]

# ── Risk Parameters ───────────────────────────────────────────────────────────
MAX_CAPITAL_DEPLOYED    = 0.80    # never deploy > 80% of capital
MAX_SINGLE_TRADE_RISK   = 0.01    # 1% of capital per trade
MAX_DAILY_LOSS_PCT      = 0.02    # 2% daily loss → kill switch
MAX_OPEN_POSITIONS      = 5
POSITION_SIZE_METHOD    = "fractional_kelly"  # or "fixed_fractional"
KELLY_FRACTION          = 0.25    # quarter-Kelly for safety

# ── Signal Weights (ensemble) ─────────────────────────────────────────────────
SIGNAL_WEIGHTS = {
    "vwap_deviation":     0.15,
    "orb_breakout":       0.12,
    "order_flow_imbal":   0.15,
    "supertrend":         0.08,
    "pcr_signal":         0.12,   # Put/Call Ratio
    "oi_unwinding":       0.10,   # OI change analysis
    "india_vix":          0.10,   # Volatility regime
    "fii_dii_flow":       0.08,   # Institutional flows
    "gift_nifty_premium": 0.05,   # Pre-market direction
    "ml_xgboost":         0.05,
}

# ── Regime Thresholds ─────────────────────────────────────────────────────────
VIX_CALM_THRESHOLD    = 14.0   # < 14 → low vol, trend-following works
VIX_ELEVATED_THRESHOLD = 20.0  # > 20 → high vol, reduce size
VIX_PANIC_THRESHOLD   = 30.0   # > 30 → stay flat or only short

# ── Backtesting ───────────────────────────────────────────────────────────────
BACKTEST_START = "2024-01-01"
BACKTEST_END   = "2024-12-31"
TRANSACTION_COST_PCT = 0.0003   # ~3 bps (brokerage + STT + exchange charges)
SLIPPAGE_TICKS = 1
