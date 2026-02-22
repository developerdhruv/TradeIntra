import asyncio
import logging
from datetime import date, datetime
from functools import wraps
from typing import Optional

import httpx
import pandas as pd

log = logging.getLogger(__name__)

# NSE base URL (public — no auth required for market data endpoints)
NSE_BASE = "https://www.nseindia.com"
NSE_API  = "https://www.nseindia.com/api"

# Shared session headers (NSE rejects requests without a browser UA)
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": NSE_BASE,
}

_session_cookies: dict = {}


async def _get_nse_session(client: httpx.AsyncClient) -> None:
    """Warm up NSE session cookies (required for API calls)."""
    global _session_cookies
    r = await client.get(NSE_BASE, headers=HEADERS, follow_redirects=True)
    _session_cookies = dict(r.cookies)


async def _nse_get(url: str, client: httpx.AsyncClient) -> dict | list:
    """GET from NSE API with cookie refresh on 403."""
    global _session_cookies
    if not _session_cookies:
        await _get_nse_session(client)
    r = await client.get(
        url,
        headers={**HEADERS, "Cookie": "; ".join(f"{k}={v}" for k, v in _session_cookies.items())},
        follow_redirects=True,
        timeout=10,
    )
    if r.status_code == 403:
        await _get_nse_session(client)
        r = await client.get(url, headers=HEADERS, follow_redirects=True, timeout=10)
    r.raise_for_status()
    return r.json()


# ── FII / DII Flows ──────────────────────────────────────────────────────────

async def fetch_fii_dii(client: httpx.AsyncClient) -> dict:
    """
    Returns today's provisional FII and DII net buy/sell in INR crores.
    Positive = net buyers, negative = net sellers.
    """
    try:
        data = await _nse_get(f"{NSE_API}/fiidiiTradeReact", client)
        # NSE returns a list; take last entry (today's provisional)
        today = data[-1] if isinstance(data, list) else {}
        return {
            "date":       today.get("date", str(date.today())),
            "fii_net":    float(str(today.get("fiiNet", "0")).replace(",", "") or 0),
            "dii_net":    float(str(today.get("diiNet", "0")).replace(",", "") or 0),
            "fii_buy":    float(str(today.get("fiiBuy", "0")).replace(",", "") or 0),
            "fii_sell":   float(str(today.get("fiiSell", "0")).replace(",", "") or 0),
            "dii_buy":    float(str(today.get("diiBuy", "0")).replace(",", "") or 0),
            "dii_sell":   float(str(today.get("diiSell", "0")).replace(",", "") or 0),
        }
    except Exception as e:
        log.warning("FII/DII fetch failed: %s", e)
        return {"fii_net": 0.0, "dii_net": 0.0}


# ── Options Chain ─────────────────────────────────────────────────────────────

async def fetch_options_chain(
    symbol: str,   # "NIFTY" or "BANKNIFTY" or any F&O stock
    client: httpx.AsyncClient,
) -> pd.DataFrame:
    """
    Fetch the full NSE options chain for nearest weekly/monthly expiry.
    Returns a DataFrame with columns:
        strike, expiry, ce_oi, ce_change_oi, ce_ltp, pe_oi, pe_change_oi, pe_ltp
    """
    try:
        url = f"{NSE_API}/option-chain-indices?symbol={symbol}" \
              if symbol in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY") \
              else f"{NSE_API}/option-chain-equities?symbol={symbol}"
        data = await _nse_get(url, client)
        records = data.get("records", {}).get("data", [])
        rows = []
        for rec in records:
            strike = rec.get("strikePrice")
            expiry = rec.get("expiryDate")
            ce = rec.get("CE", {})
            pe = rec.get("PE", {})
            rows.append({
                "strike":          strike,
                "expiry":          expiry,
                "ce_oi":           ce.get("openInterest", 0),
                "ce_change_oi":    ce.get("changeinOpenInterest", 0),
                "ce_ltp":          ce.get("lastPrice", 0.0),
                "ce_iv":           ce.get("impliedVolatility", 0.0),
                "pe_oi":           pe.get("openInterest", 0),
                "pe_change_oi":    pe.get("changeinOpenInterest", 0),
                "pe_ltp":          pe.get("lastPrice", 0.0),
                "pe_iv":           pe.get("impliedVolatility", 0.0),
            })
        df = pd.DataFrame(rows).dropna(subset=["strike"])
        return df
    except Exception as e:
        log.warning("Options chain fetch failed for %s: %s", symbol, e)
        return pd.DataFrame()


# ── Put/Call Ratio ────────────────────────────────────────────────────────────

def compute_pcr(chain: pd.DataFrame) -> dict:
    """
    Compute Put/Call Ratio from options chain.
    PCR > 1.2 → oversold (bullish contrarian signal)
    PCR < 0.7 → overbought (bearish contrarian signal)
    PCR 0.8–1.0 → neutral
    """
    if chain.empty:
        return {"pcr_oi": 1.0, "pcr_vol": 1.0, "signal": 0.0}

    total_pe_oi = chain["pe_oi"].sum()
    total_ce_oi = chain["ce_oi"].sum()
    pcr_oi = total_pe_oi / max(total_ce_oi, 1)

    # Signal: positive = bullish, negative = bearish
    if pcr_oi > 1.3:
        signal = 0.6    # excessive puts → market likely to bounce
    elif pcr_oi > 1.1:
        signal = 0.3
    elif pcr_oi < 0.7:
        signal = -0.6   # excessive calls → market likely to fall
    elif pcr_oi < 0.9:
        signal = -0.3
    else:
        signal = 0.0

    return {"pcr_oi": round(pcr_oi, 3), "signal": signal}


# ── Max Pain ─────────────────────────────────────────────────────────────────

def compute_max_pain(chain: pd.DataFrame) -> float:
    """
    Max Pain = strike price at which total option buyer losses are maximised.
    Market tends to gravitate toward max pain on expiry day.
    Returns the max-pain strike price.
    """
    if chain.empty:
        return 0.0

    strikes = sorted(chain["strike"].unique())
    pain_values = {}

    for test_strike in strikes:
        total_loss = 0.0
        for _, row in chain.iterrows():
            s = row["strike"]
            # CE holders lose when test_strike > strike
            if test_strike > s:
                total_loss += (test_strike - s) * row["ce_oi"]
            # PE holders lose when test_strike < strike
            elif test_strike < s:
                total_loss += (s - test_strike) * row["pe_oi"]
        pain_values[test_strike] = total_loss

    max_pain_strike = min(pain_values, key=pain_values.get)
    return float(max_pain_strike)


# ── India VIX ────────────────────────────────────────────────────────────────

async def fetch_india_vix(client: httpx.AsyncClient) -> dict:
    """
    Fetch India VIX spot value and derive a volatility regime signal.
    """
    from config.settings import VIX_CALM_THRESHOLD, VIX_ELEVATED_THRESHOLD, VIX_PANIC_THRESHOLD
    try:
        data = await _nse_get(f"{NSE_API}/allIndices", client)
        for idx in data.get("data", []):
            if "INDIA VIX" in idx.get("indexSymbol", ""):
                vix = float(idx.get("last", 0))
                prev = float(idx.get("previousClose", vix))
                change_pct = ((vix - prev) / max(prev, 0.01)) * 100

                if vix < VIX_CALM_THRESHOLD:
                    regime = "calm"
                    size_multiplier = 1.0
                elif vix < VIX_ELEVATED_THRESHOLD:
                    regime = "normal"
                    size_multiplier = 0.75
                elif vix < VIX_PANIC_THRESHOLD:
                    regime = "elevated"
                    size_multiplier = 0.5
                else:
                    regime = "panic"
                    size_multiplier = 0.25

                return {
                    "vix":             vix,
                    "vix_change_pct":  round(change_pct, 2),
                    "regime":          regime,
                    "size_multiplier": size_multiplier,
                }
    except Exception as e:
        log.warning("India VIX fetch failed: %s", e)
    return {"vix": 15.0, "regime": "normal", "size_multiplier": 0.75}


# ── GIFT Nifty Pre-Market Premium ────────────────────────────────────────────

async def fetch_gift_nifty_premium(
    nifty_spot: float,
    client: httpx.AsyncClient,
) -> dict:
    """
    GIFT Nifty (SGX Nifty successor) trades nearly 24/7.
    Its premium/discount to previous Nifty close signals gap direction.
    Returns estimated gap % for the Indian session open.
    """
    try:
        # GIFT Nifty via NSE IFSC data
        data = await _nse_get(f"{NSE_API}/giftnifty", client)
        gift_price = float(data.get("lastPrice", nifty_spot))
        premium = gift_price - nifty_spot
        premium_pct = (premium / max(nifty_spot, 1)) * 100

        # Signal: strong gap-up → positive, gap-down → negative
        signal = max(-1.0, min(1.0, premium_pct / 2.0))
        return {
            "gift_price":     gift_price,
            "premium":        round(premium, 2),
            "premium_pct":    round(premium_pct, 3),
            "signal":         round(signal, 3),
            "expected_open":  "gap_up" if premium_pct > 0.3
                              else "gap_down" if premium_pct < -0.3
                              else "flat",
        }
    except Exception as e:
        log.warning("GIFT Nifty fetch failed: %s", e)
        return {"premium_pct": 0.0, "signal": 0.0, "expected_open": "flat"}
