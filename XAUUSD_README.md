# QuantAgent XAUUSD — Improved Gold Trading Bot

> Fork of [QuantAgent](https://github.com/Y-Research-SBU/QuantAgent) with gold-specific enhancements.

## What's New

### 1. Gold-Specific Indicators (`xau_indicators.py`)
- **ATR** — Average True Range for volatility measurement and dynamic stop-loss
- **Bollinger Bands** — Squeeze detection, mean-reversion signals
- **EMA 20/50/200 Crossovers** — Trend direction and macro bias
- **Fibonacci Retracements** — Key support/resistance from swing high/low
- **Pivot Points** — Institutional decision levels

### 2. Volatility Agent (`volatility_agent.py`)
Analyses ATR regime, Bollinger Band state, and **trading session** (Asian/London/NY) 
to rate market conditions as good/marginal/avoid for trade entry.

### 3. Risk Management Agent (`risk_agent.py`)
- ATR-based dynamic stop-loss and take-profit
- Position sizing based on account risk percentage
- Integration with Fibonacci and Pivot levels for SL/TP adjustment
- Trade quality filtering

### 4. Historical Data Loader (`xau_data_loader.py`)
- Reads histdata.com parquet/CSV files
- Resamples M1 → M5/M15/H1/H4/D1
- Sliding windows for walk-forward analysis
- Multi-timeframe windows in one call

### 5. Backtesting Engine (`xau_backtester.py`)
- Walk-forward backtest on historical M1 data
- Candle-by-candle SL/TP simulation
- Performance metrics: win rate, profit factor, Sharpe, max drawdown
- Rule-based mode (no LLM needed) for fast iteration

### 6. Gold-Tuned Decision Agent (`xau_decision_agent.py`)
- XAUUSD-specific context: psychological levels, USD correlation, session dynamics
- Integrates all 5 agent reports (indicator, pattern, trend, volatility, risk)
- Structured JSON output with entry, SL, TP, lot size, confidence

---

## Quick Start

### A) Run a Backtest (No LLM Required)

```bash
python xau_backtester.py \
  --data /path/to/xauusd_m1_full.parquet \
  --timeframe h1 \
  --start 2024-01-01 \
  --end 2024-07-01 \
  --atr-sl 1.5 \
  --atr-tp 2.5
```

### B) Run Full Agent Analysis (Requires API Key)

```python
from xau_trading_graph import XAUTradingGraph

# Configure for Anthropic (or use "openai")
config = {
    "agent_llm_provider": "anthropic",
    "agent_llm_model": "claude-haiku-4-5-20251001",
    "graph_llm_provider": "anthropic",
    "graph_llm_model": "claude-haiku-4-5-20251001",
    "agent_llm_temperature": 0.1,
    "graph_llm_temperature": 0.1,
}

# Initialise with your data
graph = XAUTradingGraph(
    config=config,
    data_path="/path/to/xauusd_m1_full.parquet"
)

# Analyse at a specific point in time (for backtesting)
result = graph.analyse(
    timeframe="h1",
    n_candles=100,
    end_date="2024-06-01"
)

# Print the decision
print(result["final_trade_decision"])
print(result["volatility_report"])
print(result["risk_report"])
```

### C) Use with Live Data (via yfinance / web interface)

The original web interface still works — just import `XAUTradingGraph` 
instead of `TradingGraph` in `web_interface.py`.

---

## File Map

```
Original QuantAgent files (unchanged):
  trading_graph.py        — Original orchestrator
  graph_setup.py          — Original graph wiring
  agent_state.py          — Original state definition
  indicator_agent.py      — RSI, MACD, Stoch, ROC, Williams %R
  pattern_agent.py        — Vision-based chart pattern recognition
  trend_agent.py          — Trendline analysis via charts
  decision_agent.py       — Original generic decision maker
  graph_util.py           — Technical tools + chart generation
  web_interface.py        — Flask web UI

New XAUUSD files:
  xau_trading_graph.py    — Improved orchestrator with all 6 agents
  xau_graph_setup.py      — Wiring: Indicator→Pattern→Trend→Volatility→Risk→Decision
  xau_agent_state.py      — Extended state with volatility/risk fields
  xau_indicators.py       — ATR, BB, EMA, Fibonacci, Pivots
  xau_decision_agent.py   — Gold-tuned decision prompt
  volatility_agent.py     — Session + ATR + BB analysis
  risk_agent.py           — Position sizing + SL/TP management
  xau_data_loader.py      — Parquet loader + multi-TF resampler
  xau_backtester.py       — Walk-forward backtesting engine
```

---

## Backtest Results (H1, 2023–2026)

```
Total trades:     49
Win rate:         51.0%
Profit factor:    1.75
Total PnL:        $1,788.38
Max drawdown:     $604.69
Sharpe ratio:     4.34
```

These are from the **rule-based** backtester (no LLM). Full agent
backtesting with LLM analysis should improve accuracy but costs
API tokens per decision.

---

## Tuning Tips

- **ATR SL multiplier** (`--atr-sl`): Lower = tighter stops, more trades stopped out. 
  1.5× works well for H1, use 2.0× for H4.
- **ATR TP multiplier** (`--atr-tp`): Higher = larger targets, fewer wins but bigger. 
  2.5× gives ~1.67 R:R ratio.
- **Timeframe**: H1 gives the best balance of signal quality and trade frequency 
  for gold. H4 for fewer, higher-conviction trades.
- **Session filter**: Adding a London-session-only filter typically improves win rate 
  by 5-10% (gold trends most reliably during London hours).

## ⚠️ Disclaimer

This is for educational and research purposes only. Not financial advice.
Past backtest performance does not guarantee future results. Always use 
proper risk management and never trade with money you can't afford to lose.
