"""
XAUUSD Data Loader — reads histdata.com M1 parquet files and resamples
to any timeframe (M5, M15, H1, H4, D1). Also provides sliding windows
for backtesting and live-style analysis.
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple


TIMEFRAME_MAP = {
    "1min": "1min", "m1": "1min",
    "5min": "5min", "m5": "5min",
    "15min": "15min", "m15": "15min",
    "30min": "30min", "m30": "30min",
    "1hour": "1h", "h1": "1h", "1h": "1h",
    "4hour": "4h", "h4": "4h", "4h": "4h",
    "1day": "1D", "d1": "1D", "daily": "1D",
}


def load_xau_parquet(path: str) -> pd.DataFrame:
    """Load XAUUSD M1 data from parquet file."""
    df = pd.read_parquet(path)
    # Normalise column names to QuantAgent format
    df = df.rename(columns={
        "open": "Open", "high": "High",
        "low": "Low", "close": "Close",
        "volume": "Volume",
    })
    if df.index.name in ("timestamp", "Datetime"):
        df.index.name = "Datetime"
    elif "Datetime" not in df.columns and "timestamp" not in df.columns:
        df.index.name = "Datetime"

    # Ensure datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        if "Datetime" in df.columns:
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df.set_index("Datetime", inplace=True)
        elif "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df.set_index("timestamp", inplace=True)
            df.index.name = "Datetime"

    return df


def resample_ohlc(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample M1 data to a higher timeframe."""
    tf = TIMEFRAME_MAP.get(timeframe.lower(), timeframe)

    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
        agg["Volume"] = "sum"

    resampled = df.resample(tf).agg(agg).dropna()
    return resampled


def get_analysis_window(
    df: pd.DataFrame,
    timeframe: str = "h1",
    n_candles: int = 100,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Get the most recent n_candles at the given timeframe,
    optionally ending at a specific date (for backtesting).
    """
    resampled = resample_ohlc(df, timeframe)
    if end_date:
        resampled = resampled.loc[:end_date]
    return resampled.tail(n_candles)


def get_multi_timeframe_windows(
    df: pd.DataFrame,
    end_date: Optional[str] = None,
    n_candles: int = 100,
) -> dict:
    """
    Return analysis windows across M15, H1, H4 simultaneously
    for multi-timeframe analysis. Each window as dict for QuantAgent state.
    """
    result = {}
    for tf_label, tf_code in [("m15", "15min"), ("h1", "1h"), ("h4", "4h")]:
        window = get_analysis_window(df, tf_code, n_candles, end_date)
        result[tf_label] = dataframe_to_kline_dict(window)
    return result


def dataframe_to_kline_dict(df: pd.DataFrame) -> dict:
    """Convert a DataFrame into the dict format QuantAgent expects."""
    out = df.reset_index()
    out["Datetime"] = out["Datetime"].astype(str)
    return out.to_dict(orient="list")


def generate_backtest_dates(
    df: pd.DataFrame,
    timeframe: str = "h1",
    start: Optional[str] = None,
    end: Optional[str] = None,
    step_candles: int = 1,
) -> list:
    """
    Generate a list of end-dates for walk-forward backtesting.
    Each date is one step forward, giving the backtester a new
    candle to evaluate.
    """
    resampled = resample_ohlc(df, timeframe)
    if start:
        resampled = resampled.loc[start:]
    if end:
        resampled = resampled.loc[:end]

    dates = resampled.index.tolist()
    # Skip the first 100 candles (warm-up for indicators)
    return dates[100::step_candles]


if __name__ == "__main__":
    # Quick test
    df = load_xau_parquet("/mnt/user-data/uploads/xauusd_m1_full.parquet")
    print(f"Loaded {len(df)} M1 candles")
    print(f"Date range: {df.index[0]} → {df.index[-1]}")

    h1 = resample_ohlc(df, "h1")
    print(f"\nH1 candles: {len(h1)}")

    window = get_analysis_window(df, "h4", 30, "2024-06-01")
    print(f"\nH4 window (30 candles ending 2024-06-01):")
    print(f"  From: {window.index[0]}  To: {window.index[-1]}")
    print(f"  Close range: {window['Close'].min():.2f} – {window['Close'].max():.2f}")
