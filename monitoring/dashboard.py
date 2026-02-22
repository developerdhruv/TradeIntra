from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Page config must be first Streamlit call ──────────────────────────────────
st.set_page_config(
    page_title="tadeintra — NSE Intraday Agent",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Lazy imports (avoid failing if optional deps missing) ─────────────────────
try:
    import plotly.graph_objects as go
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from config.settings import DUCKDB_PATH
from data.storage.tick_store import TickStore


# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_resource
def get_store() -> TickStore:
    return TickStore(DUCKDB_PATH)


def score_color(score: float) -> str:
    if score > 0.4:
        return "🟢"
    elif score > 0.1:
        return "🟡"
    elif score < -0.4:
        return "🔴"
    elif score < -0.1:
        return "🟠"
    return "⚪"


def render_signal_row(name: str, score: float, description: str):
    col1, col2, col3 = st.columns([2, 1, 5])
    col1.markdown(f"**{name}**")
    col2.markdown(f"{score_color(score)} `{score:+.3f}`")
    col3.caption(description[:120])


# ── Main dashboard ────────────────────────────────────────────────────────────

def main():
    store = get_store()

    # Header
    st.title("📈 tadeintra — NSE Intraday Agent Dashboard")
    st.caption(f"Session: {date.today().strftime('%A, %d %B %Y')} | Auto-refreshes every 5s")

    # Sidebar — symbol selector
    with st.sidebar:
        st.header("Settings")
        symbol = st.selectbox(
            "Symbol",
            ["NIFTY", "BANKNIFTY", "RELIANCE", "HDFCBANK", "INFY", "ICICIBANK", "TCS"],
            index=0,
        )
        timeframe = st.selectbox("Timeframe", ["1m", "3m", "5m", "15m"], index=2)
        auto_refresh = st.checkbox("Auto-refresh (5s)", value=True)

    # ── Row 1: Key metrics ─────────────────────────────────────────────────
    r1c1, r1c2, r1c3, r1c4, r1c5 = st.columns(5)

    df_ohlcv = store.get_ohlcv(symbol, timeframe=timeframe, limit=200)

    if not df_ohlcv.empty:
        df_ohlcv = df_ohlcv.sort_values("ts")
        current_price = float(df_ohlcv["close"].iloc[-1])
        prev_price    = float(df_ohlcv["close"].iloc[-2]) if len(df_ohlcv) > 1 else current_price
        change_pct    = (current_price - prev_price) / max(prev_price, 0.01) * 100
        current_vwap  = float(df_ohlcv["vwap"].iloc[-1])
        vwap_dev      = (current_price - current_vwap) / max(current_vwap, 0.01) * 100
    else:
        current_price = 0.0
        change_pct    = 0.0
        current_vwap  = 0.0
        vwap_dev      = 0.0

    r1c1.metric("LTP", f"₹{current_price:,.2f}", f"{change_pct:+.2f}%")
    r1c2.metric("VWAP", f"₹{current_vwap:,.2f}", f"{vwap_dev:+.2f}% dev")

    # Decisions today
    decisions = store.get_decisions_today()
    n_buys   = len(decisions[decisions["action"] == "BUY"]) if not decisions.empty else 0
    n_sells  = len(decisions[decisions["action"] == "SELL"]) if not decisions.empty else 0

    r1c3.metric("Trades Today", f"{n_buys + n_sells}", f"B:{n_buys} S:{n_sells}")
    r1c4.metric("Agent Decisions", len(decisions))

    if not decisions.empty:
        last_action = decisions["action"].iloc[0]
        last_conv   = decisions.get("conviction", pd.Series([0])).iloc[0]
        r1c5.metric("Last Action", last_action, f"conv={last_conv:.2f}")
    else:
        r1c5.metric("Last Action", "—")

    st.divider()

    # ── Row 2: Price chart + Signals ──────────────────────────────────────
    col_chart, col_signals = st.columns([3, 1])

    with col_chart:
        st.subheader(f"{symbol} — {timeframe} Candlestick")
        if not df_ohlcv.empty and HAS_PLOTLY:
            fig = go.Figure()

            # Candlestick
            fig.add_trace(go.Candlestick(
                x=df_ohlcv["ts"],
                open=df_ohlcv["open"],
                high=df_ohlcv["high"],
                low=df_ohlcv["low"],
                close=df_ohlcv["close"],
                name="Price",
                increasing_line_color="#00C853",
                decreasing_line_color="#D50000",
            ))

            # VWAP
            fig.add_trace(go.Scatter(
                x=df_ohlcv["ts"],
                y=df_ohlcv["vwap"],
                line=dict(color="#FF6D00", width=1.5, dash="dot"),
                name="VWAP",
            ))

            fig.update_layout(
                height=420,
                margin=dict(l=10, r=10, t=30, b=10),
                xaxis_rangeslider_visible=False,
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
            )
            st.plotly_chart(fig, use_container_width=True)
        elif not df_ohlcv.empty:
            st.line_chart(df_ohlcv.set_index("ts")["close"])
        else:
            st.info("Waiting for market data…")

    with col_signals:
        st.subheader("Signal Scoreboard")
        if not decisions.empty:
            signals_json = decisions["signals_json"].iloc[0]
            try:
                sigs = json.loads(signals_json) if isinstance(signals_json, str) else {}
                for name, key in [
                    ("VWAP",        "vwap"),
                    ("ORB",         "orb"),
                    ("Order Flow",  "order_flow"),
                    ("Supertrend",  "supertrend"),
                    ("PCR",         "pcr"),
                    ("OI Analysis", "oi_analysis"),
                    ("FII/DII",     "fii_dii"),
                    ("XGBoost",     "ml_xgboost"),
                ]:
                    sig = sigs.get(key, {})
                    render_signal_row(
                        name,
                        float(sig.get("score", 0.0)),
                        sig.get("description", "—"),
                    )
            except Exception:
                st.info("Signal data not available yet.")
        else:
            st.info("No agent decisions recorded today.")

    st.divider()

    # ── Row 3: Trade log + Agent decisions ────────────────────────────────
    col_trades, col_decisions = st.columns(2)

    with col_trades:
        st.subheader("Agent Decision Log")
        if not decisions.empty:
            display_cols = ["ts", "symbol", "action", "conviction", "size_lots", "reasoning"]
            display_cols = [c for c in display_cols if c in decisions.columns]
            df_show = decisions[display_cols].head(20)
            df_show["ts"] = pd.to_datetime(df_show["ts"]).dt.strftime("%H:%M:%S")
            st.dataframe(df_show, use_container_width=True, height=300)
        else:
            st.info("No decisions yet today.")

    with col_decisions:
        st.subheader("OHLCV Data")
        if not df_ohlcv.empty:
            show = df_ohlcv[["ts", "open", "high", "low", "close", "volume", "vwap"]].tail(15)
            show["ts"] = pd.to_datetime(show["ts"]).dt.strftime("%H:%M")
            st.dataframe(show, use_container_width=True, height=300)
        else:
            st.info("No bars yet.")

    # ── Auto-refresh ──────────────────────────────────────────────────────
    if auto_refresh:
        time.sleep(5)
        st.rerun()


if __name__ == "__main__":
    main()
