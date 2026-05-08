"""
Extended technical indicators for XAUUSD trading.
Adds ATR, Bollinger Bands, EMA crossovers, Fibonacci retracements,
and Pivot Points on top of the original QuantAgent indicators.
"""

from typing import Annotated

import numpy as np
import pandas as pd
import talib
from langchain_core.tools import tool


class XAUIndicatorTools:
    """Gold-specific indicator tools to supplement the base QuantAgent toolkit."""

    @staticmethod
    @tool
    def compute_atr(
        kline_data: Annotated[dict, "OHLC dict with 'High', 'Low', 'Close' keys."],
        period: Annotated[int, "ATR lookback period"] = 14,
    ) -> dict:
        """
        Compute Average True Range — essential for gold volatility measurement.
        Used to set dynamic stop-loss and gauge if the market is expanding or contracting.
        """
        df = pd.DataFrame(kline_data)
        atr = talib.ATR(df["High"], df["Low"], df["Close"], timeperiod=period)
        current_atr = float(atr.iloc[-1]) if not np.isnan(atr.iloc[-1]) else 0.0
        avg_atr = float(atr.dropna().mean())
        return {
            "atr": atr.fillna(0).round(4).tolist()[-28:],
            "current_atr": round(current_atr, 4),
            "avg_atr": round(avg_atr, 4),
            "volatility_state": (
                "high" if current_atr > avg_atr * 1.3
                else "low" if current_atr < avg_atr * 0.7
                else "normal"
            ),
        }

    @staticmethod
    @tool
    def compute_bollinger_bands(
        kline_data: Annotated[dict, "Dict with 'Close' key."],
        period: Annotated[int, "BB period"] = 20,
        nbdev: Annotated[float, "Number of std deviations"] = 2.0,
    ) -> dict:
        """
        Compute Bollinger Bands — gold often mean-reverts within bands
        and breakouts beyond bands signal strong momentum.
        """
        df = pd.DataFrame(kline_data)
        upper, middle, lower = talib.BBANDS(
            df["Close"], timeperiod=period, nbdevup=nbdev, nbdevdn=nbdev
        )
        last_close = float(df["Close"].iloc[-1])
        last_upper = float(upper.iloc[-1]) if not np.isnan(upper.iloc[-1]) else last_close
        last_lower = float(lower.iloc[-1]) if not np.isnan(lower.iloc[-1]) else last_close

        bb_width = (last_upper - last_lower) / last_close * 100  # percentage
        bb_position = (
            (last_close - last_lower) / (last_upper - last_lower) * 100
            if (last_upper - last_lower) > 0 else 50.0
        )

        return {
            "bb_upper": upper.fillna(0).round(2).tolist()[-28:],
            "bb_middle": middle.fillna(0).round(2).tolist()[-28:],
            "bb_lower": lower.fillna(0).round(2).tolist()[-28:],
            "bb_width_pct": round(bb_width, 4),
            "bb_position_pct": round(bb_position, 2),
            "bb_signal": (
                "overbought_squeeze" if bb_position > 95
                else "oversold_squeeze" if bb_position < 5
                else "upper_band" if bb_position > 80
                else "lower_band" if bb_position < 20
                else "mid_range"
            ),
        }

    @staticmethod
    @tool
    def compute_ema_crossovers(
        kline_data: Annotated[dict, "Dict with 'Close' key."],
    ) -> dict:
        """
        Compute EMA 20/50/200 crossover signals — the 20/50 cross is
        a primary signal for gold trend changes, and position relative
        to the 200 EMA defines the macro trend.
        """
        df = pd.DataFrame(kline_data)
        ema20 = talib.EMA(df["Close"], timeperiod=20)
        ema50 = talib.EMA(df["Close"], timeperiod=50)
        ema200 = talib.EMA(df["Close"], timeperiod=200)

        last_close = float(df["Close"].iloc[-1])
        e20 = float(ema20.iloc[-1]) if not np.isnan(ema20.iloc[-1]) else last_close
        e50 = float(ema50.iloc[-1]) if not np.isnan(ema50.iloc[-1]) else last_close
        e200 = float(ema200.iloc[-1]) if not np.isnan(ema200.iloc[-1]) else last_close

        # Detect recent crossovers (last 3 candles)
        cross_20_50 = "none"
        if len(ema20.dropna()) >= 3 and len(ema50.dropna()) >= 3:
            prev_diff = float(ema20.dropna().iloc[-3]) - float(ema50.dropna().iloc[-3])
            curr_diff = e20 - e50
            if prev_diff < 0 and curr_diff > 0:
                cross_20_50 = "golden_cross"
            elif prev_diff > 0 and curr_diff < 0:
                cross_20_50 = "death_cross"

        return {
            "ema20": ema20.fillna(0).round(2).tolist()[-28:],
            "ema50": ema50.fillna(0).round(2).tolist()[-28:],
            "ema200": ema200.fillna(0).round(2).tolist()[-28:],
            "price_vs_ema200": "above" if last_close > e200 else "below",
            "ema_alignment": (
                "bullish" if e20 > e50 > e200
                else "bearish" if e20 < e50 < e200
                else "mixed"
            ),
            "recent_crossover": cross_20_50,
        }

    @staticmethod
    @tool
    def compute_fibonacci_levels(
        kline_data: Annotated[dict, "Dict with 'High', 'Low', 'Close' keys."],
        lookback: Annotated[int, "Candles to find swing high/low"] = 50,
    ) -> dict:
        """
        Compute Fibonacci retracement levels from the most recent
        significant swing high and low. Gold respects Fib levels
        particularly well at 38.2%, 50%, and 61.8%.
        """
        df = pd.DataFrame(kline_data)
        recent = df.tail(lookback)

        swing_high = float(recent["High"].max())
        swing_low = float(recent["Low"].min())
        diff = swing_high - swing_low

        last_close = float(df["Close"].iloc[-1])

        # Determine if we're in an upswing or downswing
        high_idx = recent["High"].idxmax()
        low_idx = recent["Low"].idxmin()

        if isinstance(high_idx, int) and isinstance(low_idx, int):
            trend = "up" if low_idx < high_idx else "down"
        else:
            trend = "up" if recent.index.get_loc(low_idx) < recent.index.get_loc(high_idx) else "down"

        # Fib levels from swing low to swing high
        fib_levels = {
            "0.0": round(swing_low, 2),
            "23.6": round(swing_low + diff * 0.236, 2),
            "38.2": round(swing_low + diff * 0.382, 2),
            "50.0": round(swing_low + diff * 0.500, 2),
            "61.8": round(swing_low + diff * 0.618, 2),
            "78.6": round(swing_low + diff * 0.786, 2),
            "100.0": round(swing_high, 2),
        }

        # Find nearest Fib level
        nearest_level = min(
            fib_levels.items(),
            key=lambda x: abs(float(x[1]) - last_close),
        )

        return {
            "swing_high": swing_high,
            "swing_low": swing_low,
            "fib_levels": fib_levels,
            "swing_trend": trend,
            "nearest_fib": f"{nearest_level[0]}% at {nearest_level[1]}",
            "price_position": round(
                (last_close - swing_low) / diff * 100 if diff > 0 else 50, 2
            ),
        }

    @staticmethod
    @tool
    def compute_pivot_points(
        kline_data: Annotated[dict, "Dict with 'High', 'Low', 'Close' keys."],
    ) -> dict:
        """
        Compute classic pivot points from the previous completed candle.
        Gold institutional traders use pivot levels as key decision points.
        """
        df = pd.DataFrame(kline_data)

        # Use the previous candle for pivot calculation
        prev = df.iloc[-2] if len(df) >= 2 else df.iloc[-1]
        h, l, c = float(prev["High"]), float(prev["Low"]), float(prev["Close"])

        pivot = (h + l + c) / 3
        r1 = 2 * pivot - l
        s1 = 2 * pivot - h
        r2 = pivot + (h - l)
        s2 = pivot - (h - l)
        r3 = h + 2 * (pivot - l)
        s3 = l - 2 * (h - pivot)

        last_close = float(df["Close"].iloc[-1])

        return {
            "pivot": round(pivot, 2),
            "r1": round(r1, 2), "r2": round(r2, 2), "r3": round(r3, 2),
            "s1": round(s1, 2), "s2": round(s2, 2), "s3": round(s3, 2),
            "price_vs_pivot": "above" if last_close > pivot else "below",
            "nearest_resistance": round(
                min([r1, r2, r3], key=lambda x: abs(x - last_close) if x > last_close else float("inf")), 2
            ),
            "nearest_support": round(
                min([s1, s2, s3], key=lambda x: abs(x - last_close) if x < last_close else float("inf")), 2
            ),
        }
