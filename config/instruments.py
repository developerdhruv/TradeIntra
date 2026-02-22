from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Instrument:
    symbol: str
    exchange: str               # NSE / NFO / BSE
    token: int
    lot_size: int = 1
    tick_size: float = 0.05
    segment: str = "EQ"         # EQ / FUT / OPT / IDX
    expiry: Optional[str] = None
    strike: Optional[float] = None
    option_type: Optional[str] = None   # CE / PE


# ── Cash-market instruments ───────────────────────────────────────────────────
NSE_INDICES: dict[str, Instrument] = {
    "NIFTY":    Instrument("NIFTY 50",    "NSE", 256265, segment="IDX"),
    "BANKNIFTY":Instrument("NIFTY BANK",  "NSE", 260105, segment="IDX"),
    "INDIAVIX": Instrument("INDIA VIX",   "NSE", 264969, segment="IDX"),
    "FINNIFTY": Instrument("NIFTY FIN SERVICE", "NSE", 257801, segment="IDX"),
    "MIDCPNIFTY":Instrument("NIFTY MIDCAP SELECT", "NSE", 288009, segment="IDX"),
    "GIFTNIFTY":Instrument("GIFT NIFTY",  "NSE", 0,      segment="IDX"),  # token resolved at runtime
}

# Nifty 50 heavyweights with lot sizes (F&O)
NSE_FNO_STOCKS: dict[str, Instrument] = {
    "RELIANCE":    Instrument("RELIANCE",    "NFO", 738561, lot_size=250),
    "TCS":         Instrument("TCS",         "NFO", 2953217, lot_size=150),
    "HDFCBANK":    Instrument("HDFCBANK",    "NFO", 341249, lot_size=550),
    "INFY":        Instrument("INFY",        "NFO", 408065, lot_size=300),
    "ICICIBANK":   Instrument("ICICIBANK",   "NFO", 1270529, lot_size=700),
    "SBIN":        Instrument("SBIN",        "NFO", 779521,  lot_size=1500),
    "BAJFINANCE":  Instrument("BAJFINANCE",  "NFO", 4267265, lot_size=125),
    "AXISBANK":    Instrument("AXISBANK",    "NFO", 1510401, lot_size=1200),
    "KOTAKBANK":   Instrument("KOTAKBANK",   "NFO", 492033,  lot_size=400),
    "MARUTI":      Instrument("MARUTI",      "NFO", 2815745, lot_size=100),
    "LT":          Instrument("LT",          "NFO", 2939649, lot_size=150),
    "WIPRO":       Instrument("WIPRO",       "NFO", 969473,  lot_size=1500),
    "SUNPHARMA":   Instrument("SUNPHARMA",   "NFO", 857857,  lot_size=700),
    "NTPC":        Instrument("NTPC",        "NFO", 2977281, lot_size=3000),
    "ONGC":        Instrument("ONGC",        "NFO", 633601,  lot_size=1925),
}

# F&O lot sizes for index products
INDEX_LOT_SIZES: dict[str, int] = {
    "NIFTY":     50,
    "BANKNIFTY": 15,
    "FINNIFTY":  40,
    "MIDCPNIFTY":75,
}

# Circuit filter levels (SEBI mandated) — stock-specific limits vary; these are defaults
CIRCUIT_FILTERS = {
    "indices":  [0.10],                  # 10% circuit on index triggers market halt
    "stocks":   [0.05, 0.10, 0.20],     # 5/10/20% upper/lower circuits
}


def get_nifty50_tokens() -> list[int]:
    """Return all NSE equity tokens for Nifty50 stocks."""
    return [instr.token for instr in NSE_FNO_STOCKS.values()]


def get_watchlist_tokens() -> list[int]:
    """All tokens to subscribe on the WebSocket (indices + stocks)."""
    tokens = [instr.token for instr in NSE_INDICES.values() if instr.token != 0]
    tokens += get_nifty50_tokens()
    return tokens


def lot_size(symbol: str) -> int:
    """Return lot size for a given symbol."""
    if symbol in INDEX_LOT_SIZES:
        return INDEX_LOT_SIZES[symbol]
    if symbol in NSE_FNO_STOCKS:
        return NSE_FNO_STOCKS[symbol].lot_size
    return 1
