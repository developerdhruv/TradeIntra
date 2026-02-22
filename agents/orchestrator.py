from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, TypedDict

import anthropic

from config.settings import (
    ANTHROPIC_API_KEY, LLM_MODEL, LLM_MAX_TOKENS,
    IST, SQUARE_OFF_CUTOFF,
)
from agents.prompts.system_prompt import SYSTEM_PROMPT

log = logging.getLogger(__name__)


# ── State schema for LangGraph ────────────────────────────────────────────────

class AgentState(TypedDict):
    # Inputs
    symbol:          str
    signal_snapshot: dict           # output of SignalAggregator.aggregate().to_dict()
    positions:       list[dict]     # current open positions
    daily_pnl_pct:   float          # today's P&L as % of capital
    capital:         float          # available capital in INR

    # LLM outputs
    llm_raw:         str            # raw LLM response
    decision:        dict           # parsed decision JSON

    # Risk outputs
    risk_approved:   bool
    risk_reason:     str

    # Final
    final_action:    str
    error:           str


# ── Node implementations ──────────────────────────────────────────────────────

def build_market_context(state: AgentState) -> str:
    """Format state into a rich markdown prompt for the LLM."""
    snap   = state["signal_snapshot"]
    sigs   = snap.get("signals", {})
    pos    = state.get("positions", [])
    pnl    = state.get("daily_pnl_pct", 0.0)
    now    = datetime.now(tz=IST)

    # Time context
    minutes_to_close = max(0, (15 * 60 + 20) - (now.hour * 60 + now.minute))
    time_context = f"{now.strftime('%H:%M')} IST — {minutes_to_close} min to square-off"

    # Format signals concisely
    def fmt(sig: dict) -> str:
        score = sig.get("score", "N/A")
        desc  = sig.get("description", "")
        return f"score={score:+.3f} | {desc}" if isinstance(score, float) else desc

    context = f"""
## MARKET SNAPSHOT — {state['symbol']} @ ₹{snap['spot_price']:,.2f}
**Time:** {time_context}
**Composite Score:** {snap['composite_score']:+.4f}
**Signal Alignment:** {snap['signal_alignment']}

## TECHNICAL SIGNALS
| Signal        | Details |
|---------------|---------|
| VWAP          | {fmt(sigs.get('vwap', {}))} |
| ORB           | {fmt(sigs.get('orb', {}))} |
| Order Flow    | {fmt(sigs.get('order_flow', {}))} |
| Supertrend    | {fmt(sigs.get('supertrend', {}))} |

## OPTIONS SIGNALS
| Signal        | Details |
|---------------|---------|
| PCR           | {sigs.get('pcr', {}).get('pcr_oi', 'N/A')} → {sigs.get('pcr', {}).get('signal', 0):+.3f} |
| OI Analysis   | {fmt(sigs.get('oi_analysis', {}))} |

## MACRO SIGNALS
| Signal          | Details |
|-----------------|---------|
| India VIX       | {sigs.get('india_vix', {}).get('vix', 'N/A')} — regime: {sigs.get('india_vix', {}).get('regime', 'N/A')} |
| FII/DII Flows   | {fmt(sigs.get('fii_dii', {}))} |
| GIFT Nifty      | premium={sigs.get('gift_nifty', {}).get('premium_pct', 0):+.2f}%, open={sigs.get('gift_nifty', {}).get('expected_open', 'N/A')} |

## ML / REGIME
| Signal         | Details |
|----------------|---------|
| XGBoost        | {fmt(sigs.get('ml_xgboost', {}))} |
| Market Regime  | {fmt(sigs.get('regime', {}))} |

## PORTFOLIO STATE
- Open Positions: {len(pos)} — {', '.join(p.get('symbol', '') + ' ' + p.get('side', '') for p in pos) or 'none'}
- Today's P&L: {pnl:+.2f}% of capital
- Capital Available: ₹{state.get('capital', 0):,.0f}

## TOP SIGNALS BY MAGNITUDE
{json.dumps(snap.get('top_signals', []), indent=2)}
"""
    return context.strip()


def node_llm_reason(state: AgentState) -> AgentState:
    """Call Claude to synthesise signals and produce a trade decision."""
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    market_context = build_market_context(state)

    # Force HOLD near square-off cutoff
    now = datetime.now(tz=IST)
    if now.time() >= SQUARE_OFF_CUTOFF and state.get("positions"):
        state["decision"] = {
            "action": "SQUARE_OFF",
            "symbol": state["symbol"],
            "size_lots": -1,   # -1 = all
            "conviction": 1.0,
            "reasoning":  "Auto square-off: 3:20 PM IST cutoff reached (SEBI mandate)",
            "entry": None, "target": None, "stop": None,
            "risk_reward": None, "warnings": ["Mandatory end-of-day square-off"],
        }
        state["final_action"] = "SQUARE_OFF"
        return state

    try:
        response = client.messages.create(
            model=LLM_MODEL,
            max_tokens=LLM_MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": market_context}],
        )
        raw = response.content[0].text
        state["llm_raw"] = raw

        # Parse JSON from response
        # Claude is instructed to return pure JSON — find the JSON block
        import re
        json_match = re.search(r'\{[\s\S]*\}', raw)
        if json_match:
            decision = json.loads(json_match.group())
        else:
            decision = json.loads(raw)

        # Validate required fields
        decision.setdefault("action",     "HOLD")
        decision.setdefault("symbol",     state["symbol"])
        decision.setdefault("size_lots",  0)
        decision.setdefault("conviction", 0.0)
        decision.setdefault("reasoning",  "")
        decision.setdefault("warnings",   [])

        state["decision"] = decision
        log.info(
            "LLM decision: %s %s (conviction=%.2f)",
            decision["action"], decision["symbol"], decision["conviction"]
        )

    except json.JSONDecodeError as e:
        log.error("Failed to parse LLM response as JSON: %s\nRaw: %s", e, state.get("llm_raw", ""))
        state["decision"] = {
            "action": "HOLD", "symbol": state["symbol"],
            "size_lots": 0, "conviction": 0.0,
            "reasoning": f"JSON parse error: {e}",
            "warnings": ["LLM response parsing failed — defaulting to HOLD"],
        }
    except Exception as e:
        log.error("LLM call failed: %s", e)
        state["decision"] = {
            "action": "HOLD", "symbol": state["symbol"],
            "size_lots": 0, "conviction": 0.0,
            "reasoning": f"LLM error: {e}",
            "warnings": ["LLM call failed — defaulting to HOLD"],
        }

    return state


def node_risk_check(state: AgentState) -> AgentState:
    """
    Deterministic risk guardrails — overrides LLM if limits are breached.
    Even a 1.0-conviction LLM call must pass these checks.
    """
    from config.settings import (
        MAX_DAILY_LOSS_PCT, MAX_OPEN_POSITIONS, MAX_SINGLE_TRADE_RISK,
        VIX_PANIC_THRESHOLD,
    )

    decision = state.get("decision", {})
    action   = decision.get("action", "HOLD")
    reasons  = []

    # 1. Daily loss kill switch
    if state.get("daily_pnl_pct", 0) <= -MAX_DAILY_LOSS_PCT:
        reasons.append(f"Daily loss limit hit ({state['daily_pnl_pct']:.2f}%)")

    # 2. Too many open positions
    if action in ("BUY", "SELL") and len(state.get("positions", [])) >= MAX_OPEN_POSITIONS:
        reasons.append(f"Max positions ({MAX_OPEN_POSITIONS}) already open")

    # 3. Panic VIX — no new entries
    vix = state["signal_snapshot"].get("signals", {}).get("india_vix", {}).get("vix", 0)
    if action in ("BUY", "SELL") and vix > VIX_PANIC_THRESHOLD:
        reasons.append(f"India VIX in panic zone ({vix:.1f} > {VIX_PANIC_THRESHOLD})")

    # 4. Low conviction
    if action in ("BUY", "SELL") and decision.get("conviction", 0) < 0.45:
        reasons.append(f"Conviction too low ({decision.get('conviction', 0):.2f} < 0.45)")

    # 5. VOLATILE regime — no new entries
    regime = state["signal_snapshot"].get("signals", {}).get("regime", {}).get("regime", "")
    if action in ("BUY", "SELL") and regime == "VOLATILE":
        reasons.append("Regime is VOLATILE — no new entries allowed")

    if reasons:
        state["risk_approved"] = False
        state["risk_reason"]   = "; ".join(reasons)
        state["final_action"]  = "HOLD"
        state["decision"]["action"] = "HOLD"
        state["decision"]["warnings"].extend(reasons)
        log.warning("Risk check BLOCKED trade: %s", reasons)
    else:
        state["risk_approved"] = True
        state["risk_reason"]   = "all checks passed"
        state["final_action"]  = action

    return state


def node_should_execute(state: AgentState) -> str:
    """Conditional edge: route to execute or hold."""
    action = state.get("final_action", "HOLD")
    if action in ("BUY", "SELL", "SQUARE_OFF") and state.get("risk_approved", False):
        return "execute"
    return "hold"


# ── Build the LangGraph ────────────────────────────────────────────────────────

def build_graph():
    """
    Construct and compile the LangGraph agent graph.
    Returns a compiled graph ready for .invoke().
    """
    try:
        from langgraph.graph import StateGraph, END
    except ImportError:
        log.error("langgraph not installed. pip install langgraph")
        raise

    graph = StateGraph(AgentState)

    # Nodes
    graph.add_node("llm_reason",  node_llm_reason)
    graph.add_node("risk_check",  node_risk_check)

    # Simple pass-through nodes for clarity
    graph.add_node("execute", lambda s: {**s, "final_action": s["decision"]["action"]})
    graph.add_node("hold",    lambda s: {**s, "final_action": "HOLD"})

    # Edges
    graph.set_entry_point("llm_reason")
    graph.add_edge("llm_reason", "risk_check")
    graph.add_conditional_edges(
        "risk_check",
        node_should_execute,
        {"execute": "execute", "hold": "hold"},
    )
    graph.add_edge("execute", END)
    graph.add_edge("hold",    END)

    return graph.compile()


# ── Convenience wrapper ───────────────────────────────────────────────────────

class TradingOrchestrator:
    def __init__(self, signal_aggregator, position_tracker, capital: float = 1_000_000):
        self.aggregator = signal_aggregator
        self.positions  = position_tracker
        self.capital    = capital
        self._graph     = build_graph()

    def run_cycle(
        self,
        symbol:     str,
        df_1m,
        df_5m,
        ticks:      list,
        options_chain,
        india_vix_data:  dict,
        fii_dii_data:    dict,
        gift_nifty_data: dict,
        prev_spot:  float,
    ) -> dict:
        """Execute one decision cycle. Returns the final decision dict."""

        snap = self.aggregator.aggregate(
            symbol          = symbol,
            df_1m           = df_1m,
            df_5m           = df_5m,
            ticks           = ticks,
            options_chain   = options_chain,
            india_vix_data  = india_vix_data,
            fii_dii_data    = fii_dii_data,
            gift_nifty_data = gift_nifty_data,
            prev_spot       = prev_spot,
        )

        open_pos    = self.positions.get_open_positions() if self.positions else []
        daily_pnl   = self.positions.get_daily_pnl_pct() if self.positions else 0.0

        initial_state: AgentState = {
            "symbol":          symbol,
            "signal_snapshot": snap.to_dict(),
            "positions":       open_pos,
            "daily_pnl_pct":   daily_pnl,
            "capital":         self.capital,
            "llm_raw":         "",
            "decision":        {},
            "risk_approved":   False,
            "risk_reason":     "",
            "final_action":    "HOLD",
            "error":           "",
        }

        result = self._graph.invoke(initial_state)
        return result.get("decision", {"action": "HOLD"})
