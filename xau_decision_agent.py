"""
XAUUSD-tuned Decision Agent v3 — lets the LLM decide hold duration
based on market conditions, weights RSI+MACD as the primary signal
(backed by 3-year backtest data), and feeds raw indicator values
directly for transparent decision-making.
"""

import copy
import json

import numpy as np
import pandas as pd
import talib


def compute_decision_indicators(kline_data: dict) -> dict:
    """
    Compute RSI, MACD, and Stochastic directly from kline_data
    so the decision agent sees raw numbers, not just the text report.
    """
    close = pd.Series(kline_data["Close"], dtype=float)
    high = pd.Series(kline_data["High"], dtype=float)
    low = pd.Series(kline_data["Low"], dtype=float)

    # RSI
    rsi = talib.RSI(close, timeperiod=14)
    rsi_current = float(rsi.iloc[-1]) if not np.isnan(rsi.iloc[-1]) else 50.0
    rsi_prev = float(rsi.iloc[-2]) if not np.isnan(rsi.iloc[-2]) else 50.0

    # MACD
    macd_line, macd_signal, macd_hist = talib.MACD(close)
    hist_current = float(macd_hist.iloc[-1]) if not np.isnan(macd_hist.iloc[-1]) else 0.0
    hist_prev = float(macd_hist.iloc[-2]) if not np.isnan(macd_hist.iloc[-2]) else 0.0
    hist_prev2 = float(macd_hist.iloc[-3]) if not np.isnan(macd_hist.iloc[-3]) else 0.0

    # MACD histogram direction (key signal from backtest)
    macd_turning_up = hist_current > hist_prev > hist_prev2
    macd_turning_down = hist_current < hist_prev < hist_prev2

    # Stochastic
    stoch_k, stoch_d = talib.STOCH(high, low, close)
    stoch_k_val = float(stoch_k.iloc[-1]) if not np.isnan(stoch_k.iloc[-1]) else 50.0

    # EMA positions
    ema20 = talib.EMA(close, timeperiod=20)
    ema50 = talib.EMA(close, timeperiod=50)
    price = float(close.iloc[-1])
    e20 = float(ema20.iloc[-1]) if not np.isnan(ema20.iloc[-1]) else price
    e50 = float(ema50.iloc[-1]) if not np.isnan(ema50.iloc[-1]) else price

    # RSI+MACD composite signal (the backtest-proven strategy)
    rsi_macd_signal = "NEUTRAL"
    if rsi_current < 40 and macd_turning_up:
        rsi_macd_signal = "LONG"
    elif rsi_current > 60 and macd_turning_down:
        rsi_macd_signal = "SHORT"
    elif rsi_current < 45 and hist_current > hist_prev:
        rsi_macd_signal = "LEAN_LONG"
    elif rsi_current > 55 and hist_current < hist_prev:
        rsi_macd_signal = "LEAN_SHORT"

    return {
        "rsi": round(rsi_current, 2),
        "rsi_prev": round(rsi_prev, 2),
        "rsi_direction": "rising" if rsi_current > rsi_prev else "falling",
        "macd_histogram": round(hist_current, 4),
        "macd_hist_prev": round(hist_prev, 4),
        "macd_turning_up": macd_turning_up,
        "macd_turning_down": macd_turning_down,
        "stochastic_k": round(stoch_k_val, 2),
        "ema20": round(e20, 2),
        "ema50": round(e50, 2),
        "price": round(price, 2),
        "price_vs_ema20": "above" if price > e20 else "below",
        "price_vs_ema50": "above" if price > e50 else "below",
        "rsi_macd_signal": rsi_macd_signal,
    }


def create_xau_decision_agent(llm):
    """
    Gold-specific trade decision agent with dynamic hold duration
    and RSI+MACD as the primary weighted signal.
    """

    def trade_decision_node(state) -> dict:
        indicator_report = state.get("indicator_report", "No indicator report available.")
        pattern_report = state.get("pattern_report", "No pattern report available.")
        trend_report = state.get("trend_report", "No trend report available.")
        volatility_report = state.get("volatility_report", "No volatility report available.")
        risk_report = state.get("risk_report", "No risk report available.")
        time_frame = state["time_frame"]

        # Risk parameters
        risk_long = state.get("risk_params_long", {})
        risk_short = state.get("risk_params_short", {})
        ema_alignment = state.get("ema_alignment", "unknown")
        fib_levels = state.get("fib_levels", {})
        pivot_levels = state.get("pivot_levels", {})
        session_info = state.get("session_info", {})
        atr_current = state.get("atr_current", 0)
        atr_average = state.get("atr_average", 0)
        volatility_state = state.get("volatility_state", "normal")
        bb_width_pct = state.get("bb_width_pct", 0)

        # Compute raw indicator values for transparent decision-making
        kline_data = state.get("kline_data", {})
        raw_indicators = {}
        if kline_data and "Close" in kline_data:
            try:
                raw_indicators = compute_decision_indicators(kline_data)
            except Exception:
                pass

        rsi_macd_signal = raw_indicators.get('rsi_macd_signal', 'NEUTRAL')

        prompt = f"""You are an expert XAUUSD (gold) quantitative trader operating on {time_frame} candlestick data.

### XAUUSD-SPECIFIC CONTEXT
- **Psychological levels**: Gold respects $50/$100 round numbers strongly. Price stalls, reverses, or accelerates at these.
- **Session dynamics**: London (07-12 UTC) = best directional moves. Asian = range-bound. NY = volatile whipsaws.
- **Spread sensitivity**: Spreads widen during off-hours and news. Factor into timing.

### CURRENT MARKET CONTEXT
- EMA alignment: {ema_alignment}
- Session: {json.dumps(session_info, default=str)}
- ATR: current={atr_current}, average={atr_average}, state={volatility_state}
- Bollinger Band width: {bb_width_pct}%
- Key Fibonacci levels: {json.dumps(fib_levels)}
- Pivot levels: {json.dumps(pivot_levels)}

### RAW INDICATOR VALUES (computed directly from price data)
{json.dumps(raw_indicators, indent=2)}

### BACKTEST-PROVEN PRIMARY SIGNAL: RSI + MACD
The RSI+MACD strategy was backtested over 3 years of XAUUSD data (2023-2026) and outperformed all other strategies:
- **RSI+MACD: Profit Factor 1.34, Sharpe 2.25, 96 trades** <- BEST
- EMA crossover: PF 1.07, Sharpe 0.49, 172 trades
- BB bounce: PF 0.92, Sharpe -0.61, 120 trades
- Combined: PF 1.10, Sharpe 0.73, 138 trades

The RSI+MACD composite signal above reads: **{rsi_macd_signal}**
- LONG/SHORT = strong signal (RSI extreme + MACD histogram turning) -- trust this, give it 50% weight
- LEAN_LONG/LEAN_SHORT = moderate signal -- give it 30% weight
- NEUTRAL = no RSI+MACD edge -- rely on other agents

### SIGNAL WEIGHTING
1. **RSI + MACD composite** (50% weight) -- the backtest-proven primary signal. This is your anchor.
2. **Trend direction from EMA + trend report** (20% weight) -- trade with the trend when RSI+MACD agrees
3. **Pattern recognition** (15% weight) -- confirms entries, doesn't override RSI+MACD
4. **Volatility + session context** (10% weight) -- adjusts confidence and hold duration
5. **Key levels (Fib + pivots)** (5% weight) -- fine-tunes SL/TP placement

### YOUR TASK
Choose: **LONG**, **SHORT**, or **HOLD**.

**Default is LONG or SHORT.** Mixed signals are normal. Look for the weight of evidence.

**HOLD only when:**
- ATR is above 1.5x average (volatility_state = "high") -- genuine whipsaw danger
- RSI+MACD says NEUTRAL AND all other agents contradict each other
- Risk report explicitly says "DO_NOT_TRADE"

**Session guidance:**
- Asian/off-hours: use LOW confidence, NOT hold
- London/NY: trade normally

### HOLD DURATION -- YOU DECIDE
Do NOT use a fixed candle count. Decide the optimal hold duration based on:
- **ATR**: Higher ATR = faster targets hit = shorter hold. Lower ATR = slower = longer hold.
- **Trend strength**: Strong trend (aligned EMAs, high RSI momentum) = hold longer. Weak trend = quick profits.
- **Session**: Entering London open? Hold 4-8 hours. Late NY? Hold shorter.
- **Key levels**: Estimate candles to reach TP based on current ATR per candle.
- **Bollinger width**: Narrow = squeeze pending, could resolve fast. Wide = already expanded.

Express hold duration as a specific time estimate (e.g., "2-3 hours", "until London close", "4-6 candles").

### RISK PARAMETERS
- LONG setup: SL={risk_long.get('stop_loss', 'N/A')}, TP={risk_long.get('take_profit', 'N/A')}, R:R={risk_long.get('risk_reward_ratio', 'N/A')}, Lots={risk_long.get('lot_size', 'N/A')}
- SHORT setup: SL={risk_short.get('stop_loss', 'N/A')}, TP={risk_short.get('take_profit', 'N/A')}, R:R={risk_short.get('risk_reward_ratio', 'N/A')}, Lots={risk_short.get('lot_size', 'N/A')}

---

### AGENT REPORTS

**1. Technical Indicator Report**
{indicator_report}

**2. Pattern Report**
{pattern_report}

**3. Trend Report**
{trend_report}

**4. Volatility Report**
{volatility_report}

**5. Risk Report**
{risk_report}

---

### OUTPUT FORMAT (strict JSON)

```json
{{
    "asset": "XAUUSD",
    "timeframe": "{time_frame}",
    "decision": "<LONG or SHORT or HOLD>",
    "confidence": "<HIGH / MEDIUM / LOW>",
    "primary_signal": "{rsi_macd_signal}",
    "entry_price": "<float or null if HOLD>",
    "stop_loss": "<float or null if HOLD>",
    "take_profit": "<float or null if HOLD>",
    "lot_size": "<float or null if HOLD>",
    "risk_reward_ratio": "<float or null if HOLD>",
    "hold_duration": "<your estimated hold time based on market analysis>",
    "hold_reasoning": "<why this duration -- reference ATR, trend strength, session, or key levels>",
    "signal_breakdown": {{
        "rsi_macd": "<LONG/SHORT/NEUTRAL and why>",
        "trend": "<bullish/bearish/neutral>",
        "pattern": "<what pattern if any>",
        "volatility": "<favorable/unfavorable>",
        "levels": "<key nearby support/resistance>"
    }},
    "justification": "<concise overall reasoning>",
    "key_risk": "<primary risk>",
    "invalidation": "<price level or condition>"
}}
```
"""

        response = llm.invoke(prompt)

        return {
            "final_trade_decision": response.content,
            "messages": [response],
            "decision_prompt": prompt,
        }

    return trade_decision_node
