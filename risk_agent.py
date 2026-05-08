"""
Risk Management Agent for XAUUSD — computes ATR-based stop-loss/take-profit,
position sizing, and provides risk parameters to the Decision Agent.
"""

import json
import copy

from langchain_core.tools import tool
from typing import Annotated


# Default risk config — can be overridden per-user
DEFAULT_RISK_CONFIG = {
    "account_balance": 10000,       # USD
    "risk_per_trade_pct": 1.0,      # Risk 1% of account per trade
    "max_daily_loss_pct": 3.0,      # Stop trading after 3% daily loss
    "atr_sl_multiplier": 1.5,       # SL = 1.5x ATR from entry
    "atr_tp_multiplier": 2.5,       # TP = 2.5x ATR (gives ~1.67 R:R)
    "max_spread_pips": 3.0,         # Don't trade if spread > 3 pips
    "lot_size_gold": 100,           # 1 standard lot = 100 oz gold
    "pip_value_per_lot": 10.0,      # $10 per pip per standard lot for XAUUSD
}


def compute_risk_params(
    entry_price: float,
    direction: str,  # "LONG" or "SHORT"
    current_atr: float,
    risk_config: dict = None,
) -> dict:
    """
    Compute position sizing and SL/TP based on ATR.
    
    For XAUUSD:
    - 1 pip = $0.01 (price moves in $0.01 increments)
    - 1 standard lot = 100 oz
    - pip value per lot = $1 per $0.01 move × 100 oz = $100 per $1 move
    """
    cfg = {**DEFAULT_RISK_CONFIG, **(risk_config or {})}

    sl_distance = current_atr * cfg["atr_sl_multiplier"]
    tp_distance = current_atr * cfg["atr_tp_multiplier"]

    if direction.upper() == "LONG":
        stop_loss = round(entry_price - sl_distance, 2)
        take_profit = round(entry_price + tp_distance, 2)
    else:
        stop_loss = round(entry_price + sl_distance, 2)
        take_profit = round(entry_price - tp_distance, 2)

    # Position sizing
    risk_amount = cfg["account_balance"] * (cfg["risk_per_trade_pct"] / 100)
    # For gold: $1 move on 1 lot = $100
    # sl_distance is in price (dollars), so risk per lot = sl_distance × 100
    risk_per_lot = sl_distance * 100
    lot_size = risk_amount / risk_per_lot if risk_per_lot > 0 else 0.01
    lot_size = round(max(0.01, min(lot_size, 10.0)), 2)  # Clamp

    rr_ratio = round(tp_distance / sl_distance, 2) if sl_distance > 0 else 0

    return {
        "entry_price": entry_price,
        "direction": direction.upper(),
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "sl_distance": round(sl_distance, 2),
        "tp_distance": round(tp_distance, 2),
        "risk_reward_ratio": rr_ratio,
        "lot_size": lot_size,
        "risk_amount_usd": round(risk_amount, 2),
        "potential_profit_usd": round(lot_size * tp_distance * 100, 2),
        "potential_loss_usd": round(lot_size * sl_distance * 100, 2),
    }


def create_risk_agent(llm, xau_toolkit):
    """
    Create a risk management agent that analyses volatility context and
    provides specific SL/TP levels and position sizing.
    """

    def risk_agent_node(state):
        kline_data = state["kline_data"]
        time_frame = state["time_frame"]

        # Get current ATR
        atr_current = state.get("atr_current")
        atr_average = state.get("atr_average")
        volatility_state = state.get("volatility_state", "normal")
        session_info = state.get("session_info", {})

        # If ATR not computed yet, compute it
        if atr_current is None:
            atr_result = xau_toolkit.compute_atr.invoke(
                {"kline_data": copy.deepcopy(kline_data), "period": 14}
            )
            atr_current = atr_result["current_atr"]
            atr_average = atr_result["avg_atr"]
            volatility_state = atr_result["volatility_state"]

        # Get current price
        last_close = kline_data["Close"][-1]

        # Compute EMA context for trend filter
        ema_result = xau_toolkit.compute_ema_crossovers.invoke(
            {"kline_data": copy.deepcopy(kline_data)}
        )

        # Compute Fibonacci for key levels
        fib_result = xau_toolkit.compute_fibonacci_levels.invoke(
            {"kline_data": copy.deepcopy(kline_data), "lookback": 50}
        )

        # Compute pivot points
        pivot_result = xau_toolkit.compute_pivot_points.invoke(
            {"kline_data": copy.deepcopy(kline_data)}
        )

        # Prepare risk context for LLM
        risk_context = {
            "current_price": last_close,
            "timeframe": time_frame,
            "atr": {"current": atr_current, "average": atr_average, "state": volatility_state},
            "session": session_info.get("session", "unknown"),
            "session_volatility": session_info.get("volatility_profile", "normal"),
            "ema_alignment": ema_result["ema_alignment"],
            "price_vs_ema200": ema_result["price_vs_ema200"],
            "recent_crossover": ema_result["recent_crossover"],
            "fibonacci": {
                "swing_trend": fib_result["swing_trend"],
                "nearest_fib": fib_result["nearest_fib"],
                "key_levels": fib_result["fib_levels"],
            },
            "pivots": {
                "pivot": pivot_result["pivot"],
                "r1": pivot_result["r1"], "s1": pivot_result["s1"],
                "r2": pivot_result["r2"], "s2": pivot_result["s2"],
                "price_vs_pivot": pivot_result["price_vs_pivot"],
            },
        }

        # Pre-compute risk params for both directions
        long_risk = compute_risk_params(last_close, "LONG", atr_current)
        short_risk = compute_risk_params(last_close, "SHORT", atr_current)

        prompt = f"""You are a risk management specialist for XAUUSD gold trading on {time_frame} timeframe.

Analyse the following market context and provide a risk assessment:

{json.dumps(risk_context, indent=2)}

Pre-computed risk parameters:
- LONG: SL={long_risk['stop_loss']}, TP={long_risk['take_profit']}, R:R={long_risk['risk_reward_ratio']}, Lots={long_risk['lot_size']}
- SHORT: SL={short_risk['stop_loss']}, TP={short_risk['take_profit']}, R:R={short_risk['risk_reward_ratio']}, Lots={short_risk['lot_size']}

Your risk report must cover:
1. **Key levels** — nearest Fibonacci and pivot support/resistance that could affect SL/TP placement
2. **SL/TP adjustment** — should the pre-computed levels be adjusted based on nearby key levels?
3. **Position sizing** — is the calculated lot size appropriate given current volatility?
4. **Trade filter** — any reasons to AVOID trading right now (session, volatility, conflicting signals)?
5. **Risk grade** — rate overall trade risk as LOW / MEDIUM / HIGH / DO_NOT_TRADE

Keep the report concise (under 200 words). Focus on actionable risk parameters.
"""

        response = llm.invoke(prompt)

        return {
            "risk_report": response.content,
            "risk_params_long": long_risk,
            "risk_params_short": short_risk,
            "ema_alignment": ema_result["ema_alignment"],
            "fib_levels": fib_result["fib_levels"],
            "pivot_levels": {
                "pivot": pivot_result["pivot"],
                "r1": pivot_result["r1"], "s1": pivot_result["s1"],
                "r2": pivot_result["r2"], "s2": pivot_result["s2"],
            },
        }

    return risk_agent_node
