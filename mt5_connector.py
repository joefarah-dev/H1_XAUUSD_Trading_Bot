"""
MT5 Connector — handles MetaTrader 5 connection, candle data retrieval,
and order execution for XAUUSD automated trading.

Requirements:
    pip install MetaTrader5

Note: MetaTrader5 Python package only works on Windows with MT5 installed.
"""

import time
from datetime import datetime, timedelta
from typing import Optional, Tuple

import numpy as np
import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None
    print("WARNING: MetaTrader5 not installed. Run: pip install MetaTrader5")


# ─────────────────────────────────────────────────────────
# MT5 timeframe mapping
# ─────────────────────────────────────────────────────────

MT5_TIMEFRAMES = {
    "m1":  mt5.TIMEFRAME_M1  if mt5 else 1,
    "m5":  mt5.TIMEFRAME_M5  if mt5 else 5,
    "m15": mt5.TIMEFRAME_M15 if mt5 else 15,
    "m30": mt5.TIMEFRAME_M30 if mt5 else 30,
    "h1":  mt5.TIMEFRAME_H1  if mt5 else 16385,
    "h4":  mt5.TIMEFRAME_H4  if mt5 else 16388,
    "d1":  mt5.TIMEFRAME_D1  if mt5 else 16408,
}

# How often to poll for new candles (seconds) per timeframe
POLL_INTERVALS = {
    "m1": 60, "m5": 300, "m15": 900, "m30": 1800,
    "h1": 3600, "h4": 14400, "d1": 86400,
}


class MT5Connector:
    """
    Manages the MetaTrader 5 connection, fetches candle data,
    and executes trades for XAUUSD.
    """

    def __init__(
        self,
        symbol: str = "XAUUSD",
        mt5_path: Optional[str] = None,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
    ):
        self.symbol = symbol
        self.mt5_path = mt5_path
        self.login = login
        self.password = password
        self.server = server
        self.connected = False

    # ─────────────────────────────────────────────────────
    # Connection
    # ─────────────────────────────────────────────────────

    def connect(self) -> bool:
        """Initialize MT5 connection."""
        if mt5 is None:
            print("ERROR: MetaTrader5 package not installed.")
            return False

        # Build init kwargs
        kwargs = {}
        if self.mt5_path:
            kwargs["path"] = self.mt5_path
        if self.login:
            kwargs["login"] = self.login
        if self.password:
            kwargs["password"] = self.password
        if self.server:
            kwargs["server"] = self.server

        if not mt5.initialize(**kwargs):
            print(f"MT5 init failed: {mt5.last_error()}")
            return False

        # Verify symbol is available
        info = mt5.symbol_info(self.symbol)
        if info is None:
            # Try common alternatives
            for alt in ["XAUUSD", "GOLD", "XAUUSDm", "XAUUSD.a", "Gold"]:
                info = mt5.symbol_info(alt)
                if info is not None:
                    print(f"Symbol '{self.symbol}' not found, using '{alt}' instead.")
                    self.symbol = alt
                    break

        if info is None:
            print(f"ERROR: Symbol '{self.symbol}' not found on this broker.")
            self.disconnect()
            return False

        # Enable symbol for trading
        if not info.visible:
            mt5.symbol_select(self.symbol, True)

        # Store broker-specific symbol properties
        self.point = info.point             # 0.01 for 2-digit gold
        self.digits = info.digits           # 2
        self.contract_size = info.trade_contract_size  # 100.0 oz
        self.tick_value = info.trade_tick_value         # 1.0
        self.tick_size = info.trade_tick_size           # 0.01
        self.volume_min = info.volume_min   # 0.01
        self.volume_max = info.volume_max
        self.volume_step = info.volume_step # 0.01

        self.connected = True
        account = mt5.account_info()
        print(f"Connected to MT5: {account.server}")
        print(f"Account: {account.login} | Balance: ${account.balance:.2f} | Leverage: 1:{account.leverage}")
        print(f"Symbol: {self.symbol} | Spread: {info.spread} pts | "
              f"Contract: {self.contract_size} | Point: {self.point} | "
              f"Min lot: {self.volume_min}")
        return True

    def disconnect(self):
        """Shutdown MT5 connection."""
        if mt5 is not None:
            mt5.shutdown()
        self.connected = False
        print("MT5 disconnected.")

    # ─────────────────────────────────────────────────────
    # Data retrieval
    # ─────────────────────────────────────────────────────

    def get_candles(self, timeframe: str = "h1", count: int = 100) -> Optional[pd.DataFrame]:
        """
        Fetch the latest N candles from MT5.
        Returns DataFrame with columns: Datetime, Open, High, Low, Close, Volume
        """
        tf = MT5_TIMEFRAMES.get(timeframe.lower())
        if tf is None:
            print(f"Unknown timeframe: {timeframe}")
            return None

        rates = mt5.copy_rates_from_pos(self.symbol, tf, 0, count)
        if rates is None or len(rates) == 0:
            print(f"Failed to get candles: {mt5.last_error()}")
            return None

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.rename(columns={
            "time": "Datetime",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "tick_volume": "Volume",
        })
        return df[["Datetime", "Open", "High", "Low", "Close", "Volume"]]

    def get_kline_dict(self, timeframe: str = "h1", count: int = 100) -> Optional[dict]:
        """
        Fetch candles and return as the dict format QuantAgent expects.
        """
        df = self.get_candles(timeframe, count)
        if df is None:
            return None

        return {
            "Datetime": df["Datetime"].astype(str).tolist(),
            "Open": df["Open"].tolist(),
            "High": df["High"].tolist(),
            "Low": df["Low"].tolist(),
            "Close": df["Close"].tolist(),
        }

    def get_current_price(self) -> Optional[Tuple[float, float, float]]:
        """Get current bid, ask, and spread."""
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return None
        spread = round(tick.ask - tick.bid, 2)
        return tick.bid, tick.ask, spread

    def get_account_info(self) -> dict:
        """Get account balance, equity, and margin info."""
        info = mt5.account_info()
        if info is None:
            return {}
        return {
            "balance": info.balance,
            "equity": info.equity,
            "margin": info.margin,
            "free_margin": info.margin_free,
            "profit": info.profit,
            "leverage": info.leverage,
        }

    def is_market_open(self) -> tuple:
        """
        Check if the market is currently open for trading.
        Uses MT5's symbol trade mode and tick freshness.
        
        Returns: (is_open: bool, reason: str)
        """
        # Check symbol trade mode
        info = mt5.symbol_info(self.symbol)
        if info is None:
            return False, "Cannot get symbol info"

        # MT5 trade modes:
        # SYMBOL_TRADE_MODE_DISABLED = 0
        # SYMBOL_TRADE_MODE_LONGONLY = 1
        # SYMBOL_TRADE_MODE_SHORTONLY = 2
        # SYMBOL_TRADE_MODE_CLOSEONLY = 3
        # SYMBOL_TRADE_MODE_FULL = 4
        if info.trade_mode == 0:
            return False, "Trading disabled for this symbol"
        if info.trade_mode == 3:
            return False, "Close-only mode (market closing)"

        # Check tick freshness — if last tick is older than 5 minutes, market is likely closed
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return False, "No tick data available"

        import time as _time
        tick_age = _time.time() - tick.time
        if tick_age > 300:  # 5 minutes
            return False, f"Stale tick data ({int(tick_age)}s old) — market likely closed"

        # Check if spread is abnormally wide (>5x normal = market closing/opening)
        if info.spread > info.spread * 5 and info.spread > 500:
            return False, f"Abnormal spread ({info.spread} pts) — market unstable"

        return True, "Market open"

    # ─────────────────────────────────────────────────────
    # Order execution
    # ─────────────────────────────────────────────────────

    def open_trade(
        self,
        direction: str,
        lot_size: float,
        stop_loss: float,
        take_profit: float,
        comment: str = "QuantAgent",
        magic: int = 123456,
    ) -> Optional[dict]:
        """
        Open a market order.

        Args:
            direction: "LONG" or "SHORT"
            lot_size: Trade volume (e.g., 0.01 for micro lot)
            stop_loss: SL price
            take_profit: TP price
            comment: Order comment
            magic: Magic number for tracking bot orders

        Returns:
            Order result dict or None on failure
        """
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            print(f"Cannot get price for {self.symbol}")
            return None

        symbol_info = mt5.symbol_info(self.symbol)
        if symbol_info is None:
            print(f"Cannot get symbol info for {self.symbol}")
            return None

        # Clamp lot size to broker limits
        min_lot = symbol_info.volume_min
        max_lot = symbol_info.volume_max
        lot_step = symbol_info.volume_step
        lot_size = max(min_lot, min(lot_size, max_lot))
        # Round to lot step
        lot_size = round(round(lot_size / lot_step) * lot_step, 2)

        # Round SL/TP to symbol's digit precision
        digits = symbol_info.digits
        stop_loss = round(stop_loss, digits)
        take_profit = round(take_profit, digits)

        if direction.upper() == "LONG":
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask
        else:
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": lot_size,
            "type": order_type,
            "price": price,
            "sl": stop_loss,
            "tp": take_profit,
            "deviation": 20,  # Max slippage in points
            "magic": magic,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result is None:
            print(f"Order send failed: {mt5.last_error()}")
            return None

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"Order failed — retcode: {result.retcode}, comment: {result.comment}")
            return None

        print(f"ORDER OPENED: {direction} {lot_size} lots @ {price:.2f} | "
              f"SL: {stop_loss:.2f} | TP: {take_profit:.2f} | "
              f"Ticket: {result.order}")

        return {
            "ticket": result.order,
            "direction": direction.upper(),
            "price": price,
            "lot_size": lot_size,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
        }

    def close_trade(self, ticket: int, comment: str = "QuantAgent close") -> bool:
        """Close a specific position by ticket number."""
        position = None
        positions = mt5.positions_get(ticket=ticket)
        if positions and len(positions) > 0:
            position = positions[0]
        else:
            print(f"Position {ticket} not found.")
            return False

        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return False

        # Reverse the position
        if position.type == mt5.ORDER_TYPE_BUY:
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": position.volume,
            "type": order_type,
            "position": ticket,
            "price": price,
            "deviation": 20,
            "magic": position.magic,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"Close failed: {mt5.last_error() if result is None else result.comment}")
            return False

        print(f"POSITION CLOSED: ticket {ticket} @ {price:.2f}")
        return True

    def modify_sl(self, ticket: int, new_sl: float) -> bool:
        """Modify the stop-loss of an open position (for trailing)."""
        positions = mt5.positions_get(ticket=ticket)
        if not positions or len(positions) == 0:
            print(f"Position {ticket} not found for SL modification.")
            return False

        position = positions[0]
        symbol_info = mt5.symbol_info(self.symbol)
        digits = symbol_info.digits if symbol_info else 2
        new_sl = round(new_sl, digits)

        # Don't modify if SL hasn't actually changed
        if abs(new_sl - position.sl) < symbol_info.point * 2:
            return False

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": self.symbol,
            "position": ticket,
            "sl": new_sl,
            "tp": position.tp,  # Keep existing TP
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"SL modify failed: {mt5.last_error() if result is None else result.comment}")
            return False

        print(f"  TRAILING SL: ticket {ticket} SL moved to ${new_sl:.2f}")
        return True

    def close_all(self, magic: int = 123456, comment: str = "QuantAgent close all") -> int:
        """Close all positions opened by this bot (matching magic number)."""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return 0

        closed = 0
        for pos in positions:
            if pos.magic == magic:
                if self.close_trade(pos.ticket, comment):
                    closed += 1

        if closed > 0:
            print(f"Closed {closed} position(s).")
        return closed

    # ─────────────────────────────────────────────────────
    # Position queries
    # ─────────────────────────────────────────────────────

    def get_open_positions(self, magic: int = 123456) -> list:
        """Get all open positions for this bot."""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return []
        return [p for p in positions if p.magic == magic]

    def has_open_position(self, magic: int = 123456) -> bool:
        """Check if there's already an open position."""
        return len(self.get_open_positions(magic)) > 0

    def get_daily_pnl(self, magic: int = 123456) -> float:
        """
        Get today's realized P&L from closed trades.
        Uses deal history for the current day.
        """
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        tomorrow = today + timedelta(days=1)

        deals = mt5.history_deals_get(today, tomorrow, group=f"*{self.symbol}*")
        if deals is None:
            return 0.0

        total_pnl = sum(d.profit + d.commission + d.swap
                        for d in deals if d.magic == magic)
        return round(total_pnl, 2)