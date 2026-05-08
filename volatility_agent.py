"""
Volatility Agent for XAUUSD — analyses market volatility regime, Bollinger
Band state, ATR dynamics, and current trading session to provide context
that shapes the Decision Agent's risk parameters.
"""

import copy
import json

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def detect_trading_session(datetime_str: str) -> dict:
    """
    Detect which trading session we're in based on UTC time.
    Gold volatility varies dramatically by session.
    """
    from datetime import datetime

    try:
        dt = datetime.fromisoformat(datetime_str.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return {"session": "unknown", "volatility_profile": "normal"}

    hour = dt.hour

    # Session times in UTC
    if 0 <= hour < 7:
        return {
            "session": "asian",
            "volatility_profile": "low",
            "note": "Asian session — typically low volatility, range-bound. Avoid breakout trades.",
        }
    elif 7 <= hour < 12:
        return {
            "session": "london",
            "volatility_profile": "high",
            "note": "London session — highest gold liquidity, strong directional moves. Best for trend trades.",
        }
    elif 12 <= hour < 17:
        return {
            "session": "new_york",
            "volatility_profile": "very_high",
            "note": "NY session / London-NY overlap — peak volatility, US data releases. Use wider stops.",
        }
    elif 17 <= hour < 21:
        return {
            "session": "new_york_afternoon",
            "volatility_profile": "medium",
            "note": "NY afternoon — fading volatility, avoid new entries late in session.",
        }
    else:
        return {
            "session": "off_hours",
            "volatility_profile": "very_low",
            "note": "Off-hours — very thin liquidity, wide spreads. Avoid trading.",
        }


def create_volatility_agent(llm, xau_toolkit):
    """
    Create a volatility analysis agent that assesses current market
    volatility regime using ATR, Bollinger Bands, and session context.
    """

    def volatility_agent_node(state):
        tools = [
            xau_toolkit.compute_atr,
            xau_toolkit.compute_bollinger_bands,
        ]
        time_frame = state["time_frame"]
        kline_data = state["kline_data"]

        # Detect trading session from last candle timestamp
        last_datetime = kline_data.get("Datetime", ["unknown"])[-1]
        session_info = detect_trading_session(last_datetime)

        # Compute ATR directly (don't need LLM for computation)
        atr_result = xau_toolkit.compute_atr.invoke(
            {"kline_data": copy.deepcopy(kline_data), "period": 14}
        )
        bb_result = xau_toolkit.compute_bollinger_bands.invoke(
            {"kline_data": copy.deepcopy(kline_data), "period": 20, "nbdev": 2.0}
        )

        # Build context for LLM analysis
        vol_context = {
            "timeframe": time_frame,
            "session": session_info,
            "atr": {
                "current": atr_result["current_atr"],
                "average": atr_result["avg_atr"],
                "state": atr_result["volatility_state"],
                "recent_values": atr_result["atr"][-10:],
            },
            "bollinger": {
                "width_pct": bb_result["bb_width_pct"],
                "position_pct": bb_result["bb_position_pct"],
                "signal": bb_result["bb_signal"],
            },
        }

        prompt = f"""You are a volatility analyst for XAUUSD (gold) operating on {time_frame} data.

Analyse the following volatility metrics and provide a concise volatility assessment:

{json.dumps(vol_context, indent=2)}

Your report must cover:
1. **Volatility regime** — is the market in expansion, contraction, or transition?
2. **Session context** — how does the current trading session affect expected volatility?
3. **Bollinger Band state** — is price squeezing (pending breakout) or expanding?
4. **Risk adjustment** — should stop-losses be widened or tightened based on current ATR?
5. **Trade quality** — rate current conditions for trade entry (good / marginal / avoid).

Keep the report concise and actionable (under 200 words).
"""

        response = llm.invoke(prompt)

        return {
            "volatility_report": response.content,
            "atr_current": atr_result["current_atr"],
            "atr_average": atr_result["avg_atr"],
            "volatility_state": atr_result["volatility_state"],
            "session_info": session_info,
            "bb_width_pct": bb_result["bb_width_pct"],
            "bb_position_pct": bb_result["bb_position_pct"],
        }

    return volatility_agent_node
