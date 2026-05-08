"""
Extended agent state for the XAUUSD-improved QuantAgent.
Adds volatility, risk, and gold-specific fields to the original state.
"""

from typing import Annotated, List, Optional, TypedDict

from langchain_core.messages import BaseMessage


class XAUAgentState(TypedDict):
    """State type for the improved XAUUSD multi-agent system."""

    # ── Core data ──
    kline_data: Annotated[dict, "OHLCV dictionary for computing indicators"]
    time_frame: Annotated[str, "Timeframe label (e.g., '1hour', '4hour')"]
    stock_name: Annotated[str, "Asset name — always 'XAUUSD' for gold"]

    # ── Indicator Agent (original) ──
    rsi: Annotated[List[float], "RSI values"]
    macd: Annotated[List[float], "MACD line values"]
    macd_signal: Annotated[List[float], "MACD signal line values"]
    macd_hist: Annotated[List[float], "MACD histogram values"]
    stoch_k: Annotated[List[float], "Stochastic %K values"]
    stoch_d: Annotated[List[float], "Stochastic %D values"]
    roc: Annotated[List[float], "Rate of Change values"]
    willr: Annotated[List[float], "Williams %R values"]
    indicator_report: Annotated[str, "Indicator agent summary report"]

    # ── Pattern Agent ──
    pattern_image: Annotated[str, "Base64 K-line chart"]
    pattern_image_filename: Annotated[str, "Local file path to K-line chart"]
    pattern_image_description: Annotated[str, "Description of K-line image"]
    pattern_report: Annotated[str, "Pattern agent summary report"]

    # ── Trend Agent ──
    trend_image: Annotated[str, "Base64 trend chart"]
    trend_image_filename: Annotated[str, "Local file path to trend chart"]
    trend_image_description: Annotated[str, "Description of trend chart"]
    trend_report: Annotated[str, "Trend analysis summary"]

    # ── Volatility Agent (NEW) ──
    volatility_report: Annotated[str, "Volatility regime analysis"]
    atr_current: Annotated[Optional[float], "Current ATR value"]
    atr_average: Annotated[Optional[float], "Average ATR value"]
    volatility_state: Annotated[str, "Volatility state: high/normal/low"]
    session_info: Annotated[dict, "Trading session context"]
    bb_width_pct: Annotated[Optional[float], "Bollinger Band width as %"]
    bb_position_pct: Annotated[Optional[float], "Price position within BB"]

    # ── Risk Agent (NEW) ──
    risk_report: Annotated[str, "Risk management analysis"]
    risk_params_long: Annotated[dict, "SL/TP/sizing for LONG"]
    risk_params_short: Annotated[dict, "SL/TP/sizing for SHORT"]
    ema_alignment: Annotated[str, "EMA 20/50/200 alignment state"]
    fib_levels: Annotated[dict, "Fibonacci retracement levels"]
    pivot_levels: Annotated[dict, "Pivot point levels"]

    # ── Decision Agent ──
    analysis_results: Annotated[str, "Computed analysis result"]
    messages: Annotated[List[BaseMessage], "Chat messages for LLM prompts"]
    decision_prompt: Annotated[str, "Decision prompt for reflection"]
    final_trade_decision: Annotated[str, "Final LONG/SHORT decision"]
