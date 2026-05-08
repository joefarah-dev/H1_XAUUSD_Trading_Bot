"""
XAUUSD Autonomous Trading Bot v4 — Full-featured with LLM + pure rules modes.

Features:
  - 6-agent LLM pipeline (default) or pure RSI+MACD rules (--no-llm)
  - M15 quick checks every 15 min (trailing + RSI+MACD reversal detection)
  - Multi-position support (max_open_positions config)
  - H4 RSI trend filter (toggleable)
  - ATR 90% volatility filter
  - Market hours detection
  - Cooldown on opens only

Usage:
    python mt5_bot.py --timeframe h1 --max-lot 0.05 --max-spread 100 --no-llm
    python mt5_bot.py --timeframe h1 --provider openai --max-daily-loss 20
"""

import argparse
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timedelta
from typing import Optional

from mt5_connector import MT5Connector, POLL_INTERVALS


# ─────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────

BOT_CONFIG = {
    "symbol": "XAUUSD",
    "timeframe": "h1",
    "candle_count": 100,

    # Risk
    "risk_per_trade_pct": 5.0,
    "max_daily_loss_pct": 5.0,
    "max_consecutive_losses": 5,
    "max_open_positions": 1,
    "min_lot": 0.01,
    "max_lot": 0.1,

    # Filters
    "min_confidence": "MEDIUM",
    "skip_sessions": [],
    "min_spread_check": True,
    "max_spread": 100,
    "max_spread_pct_of_sl": 10,
    "h4_rsi_filter": True,

    # Timing
    "cooldown_minutes": 60,
    "poll_extra_seconds": 10,

    # Exits
    "close_on_reversal": True,
    "close_on_hold": False,
    "max_hold_candles": 0,
    "trailing_stop": True,
    "trail_atr_mult": 1.0,

    # LLM
    "agent_llm_provider": "openai",
    "agent_llm_model": "gpt-4o-mini",
    "graph_llm_provider": "openai",
    "graph_llm_model": "gpt-4o",
    "agent_llm_temperature": 0.1,
    "graph_llm_temperature": 0.1,

    # Bot ID
    "magic": 2025056,
    "no_llm": False,
}


def confidence_rank(conf: str) -> int:
    return {"HIGH": 3, "MEDIUM": 2, "LOW": 1}.get(conf.upper(), 0)


def parse_decision(raw: str) -> dict:
    """Extract JSON decision from LLM output, handling nested objects."""
    start = raw.find("{")
    if start != -1:
        depth = 0
        end = start
        for i in range(start, len(raw)):
            if raw[i] == '{':
                depth += 1
            elif raw[i] == '}':
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end > start:
            try:
                return json.loads(raw[start:end])
            except json.JSONDecodeError:
                pass
    result = {"decision": None, "confidence": "LOW"}
    d = re.search(r'"decision"\s*:\s*"(LONG|SHORT|HOLD)"', raw, re.IGNORECASE)
    if d:
        result["decision"] = d.group(1).upper()
    c = re.search(r'"confidence"\s*:\s*"(HIGH|MEDIUM|LOW)"', raw, re.IGNORECASE)
    if c:
        result["confidence"] = c.group(1).upper()
    for key in ["stop_loss", "take_profit", "lot_size", "entry_price",
                 "risk_reward_ratio", "hold_duration", "primary_signal", "hold_reasoning"]:
        m = re.search(rf'"{key}"\s*:\s*"?([^",\n}}]+)"?', raw)
        if m:
            val = m.group(1).strip().strip('"')
            try:
                result[key] = float(val)
            except ValueError:
                result[key] = val
    return result


# ─────────────────────────────────────────────────────────
# Bot
# ─────────────────────────────────────────────────────────

class XAUTradingBot:
    def __init__(self, config=None, mt5_kwargs=None):
        self.config = {**BOT_CONFIG, **(config or {})}
        self.mt5_kwargs = mt5_kwargs or {}
        self.mt5 = None
        self.graph = None
        self.consecutive_losses = 0
        self.last_trade_time = None
        self.trade_log = []
        self.running = False
        self._last_counted_deal = 0

    def setup(self) -> bool:
        print("=" * 60)
        print(f"  {self.config['symbol']} Trading Bot — Initializing")
        print("=" * 60)
        self.mt5 = MT5Connector(symbol=self.config["symbol"], **self.mt5_kwargs)
        if not self.mt5.connect():
            return False
        if not self.config.get("no_llm"):
            from xau_trading_graph import XAUTradingGraph
            self.trading_graph = XAUTradingGraph(config={
                k: self.config[k] for k in [
                    "agent_llm_provider", "agent_llm_model",
                    "graph_llm_provider", "graph_llm_model",
                    "agent_llm_temperature", "graph_llm_temperature",
                ]
            })
            self.graph = self.trading_graph.graph
            print("LLM pipeline ready.")
        else:
            self.graph = None
            print("Pure rules mode — NO LLM, zero API cost.")
        print("=" * 60)
        return True

    # ─────────────────────────────────────────────────
    # Shared helpers
    # ─────────────────────────────────────────────────

    def compute_rules_signal(self, kline_data: dict) -> dict:
        """Compute RSI+MACD signal from price data."""
        import talib as _ta
        import pandas as pd
        import numpy as np

        close = pd.Series(kline_data["Close"], dtype=float)
        high = pd.Series(kline_data["High"], dtype=float)
        low = pd.Series(kline_data["Low"], dtype=float)

        rsi = _ta.RSI(close, 14)
        _, _, macd_hist = _ta.MACD(close)
        ema200 = _ta.EMA(close, 200)
        atr = _ta.ATR(high, low, close, 14)

        r = float(rsi.iloc[-1]) if not np.isnan(rsi.iloc[-1]) else 50
        h = float(macd_hist.iloc[-1]) if not np.isnan(macd_hist.iloc[-1]) else 0
        hp = float(macd_hist.iloc[-2]) if not np.isnan(macd_hist.iloc[-2]) else 0
        hp2 = float(macd_hist.iloc[-3]) if not np.isnan(macd_hist.iloc[-3]) else 0
        e200 = float(ema200.iloc[-1]) if not np.isnan(ema200.iloc[-1]) else float(close.iloc[-1])
        cur_atr = float(atr.iloc[-1]) if not np.isnan(atr.iloc[-1]) else 0
        price = float(close.iloc[-1])

        signal = "NEUTRAL"
        if r < 40 and h > hp and hp > hp2 and price > e200:
            signal = "LONG"
        elif r > 60 and h < hp and hp < hp2 and price < e200:
            signal = "SHORT"
        elif r < 45 and h > hp:
            signal = "LEAN_LONG"
        elif r > 55 and h < hp:
            signal = "LEAN_SHORT"

        return {"signal": signal, "rsi": round(r, 2), "macd_hist": round(h, 4),
                "atr": round(cur_atr, 2), "price": round(price, 2)}

    def check_h4_rsi(self, direction: str) -> tuple:
        """Check H4 RSI filter. Returns (ok, h4_rsi_value)."""
        if not self.config.get("h4_rsi_filter"):
            return True, None
        try:
            import talib as _ta
            import pandas as pd
            import numpy as np
            h4_kline = self.mt5.get_kline_dict("h4", 30)
            if h4_kline:
                h4_close = pd.Series(h4_kline["Close"], dtype=float)
                h4_rsi = _ta.RSI(h4_close, timeperiod=14)
                val = float(h4_rsi.iloc[-1]) if not np.isnan(h4_rsi.iloc[-1]) else 50
                if direction == "LONG" and val < 40:
                    return False, val
                if direction == "SHORT" and val > 60:
                    return False, val
                return True, val
        except Exception:
            pass
        return True, None

    def get_atr_info(self, kline_data: dict) -> float:
        """Get current ATR from kline data."""
        try:
            from xau_indicators import XAUIndicatorTools
            import copy
            result = XAUIndicatorTools.compute_atr.invoke(
                {"kline_data": copy.deepcopy(kline_data), "period": 14})
            return result["current_atr"]
        except Exception:
            return 0

    # ─────────────────────────────────────────────────
    # Preflight
    # ─────────────────────────────────────────────────

    def preflight_checks(self) -> tuple:
        magic = self.config["magic"]

        positions = self.mt5.get_open_positions(magic)
        max_pos = self.config.get("max_open_positions", 1)
        if len(positions) >= max_pos:
            return False, f"At position limit ({len(positions)}/{max_pos})"

        account = self.mt5.get_account_info()
        balance = account.get("balance", 0)
        daily_pnl = self.mt5.get_daily_pnl(magic)
        max_loss = balance * (self.config["max_daily_loss_pct"] / 100)
        if daily_pnl < 0 and abs(daily_pnl) >= max_loss:
            return False, f"Daily loss limit: ${daily_pnl:.2f} (max: -${max_loss:.2f})"

        if self.consecutive_losses >= self.config["max_consecutive_losses"]:
            return False, f"Consecutive losses: {self.consecutive_losses}"

        if self.last_trade_time:
            elapsed = (datetime.now() - self.last_trade_time).total_seconds() / 60
            if elapsed < self.config["cooldown_minutes"]:
                return False, f"Cooldown: {self.config['cooldown_minutes'] - elapsed:.0f} min"

        if self.config["min_spread_check"]:
            try:
                import MetaTrader5 as mt5_lib
                info = mt5_lib.symbol_info(self.config["symbol"])
                if info and info.spread > self.config["max_spread"]:
                    return False, f"Spread: {info.spread} pts (max: {self.config['max_spread']})"
            except Exception:
                pass

        # ATR 90% filter
        try:
            import copy
            from xau_indicators import XAUIndicatorTools
            kline = self.mt5.get_kline_dict(self.config["timeframe"], 60)
            if kline:
                atr_result = XAUIndicatorTools.compute_atr.invoke(
                    {"kline_data": copy.deepcopy(kline), "period": 14})
                cur = atr_result["current_atr"]
                avg = atr_result["avg_atr"]
                if avg > 0 and cur < avg * 0.9:
                    return False, f"ATR low: {cur:.2f} ({cur/avg*100:.0f}% of avg {avg:.2f})"
        except Exception:
            pass

        return True, "OK"

    # ─────────────────────────────────────────────────
    # LLM analysis
    # ─────────────────────────────────────────────────

    def run_analysis(self) -> Optional[dict]:
        tf = self.config["timeframe"]
        print(f"  Fetching {self.config['candle_count']} {tf} candles...")
        kline_data = self.mt5.get_kline_dict(tf, self.config["candle_count"])
        if not kline_data:
            print("  ERROR: No candle data"); return None

        print(f"  Latest: {kline_data['Datetime'][-1]} | Close: ${kline_data['Close'][-1]:.2f}")

        import static_util
        initial_state = {
            "kline_data": kline_data, "time_frame": tf, "stock_name": self.config["symbol"],
            "messages": [], "analysis_results": None,
            "pattern_image": static_util.generate_kline_image(kline_data)["pattern_image"],
            "trend_image": static_util.generate_trend_image(kline_data)["trend_image"],
        }

        print("  Running 6-agent pipeline...")
        try:
            state = self.graph.invoke(initial_state)
        except Exception as e:
            print(f"  ERROR: {e}"); traceback.print_exc(); return None

        print(f"  Volatility: {state.get('volatility_state','?')} | "
              f"ATR: {state.get('atr_current','?')} | "
              f"Session: {state.get('session_info',{}).get('session','?')} | "
              f"EMA: {state.get('ema_alignment','?')}")

        sig = self.compute_rules_signal(kline_data)
        print(f"  RSI: {sig['rsi']} | MACD hist: {sig['macd_hist']} | Signal: {sig['signal']}")

        return state

    # ─────────────────────────────────────────────────
    # Decision evaluation (LLM mode)
    # ─────────────────────────────────────────────────

    def evaluate_decision(self, state: dict) -> Optional[dict]:
        raw = state.get("final_trade_decision", "")
        if not raw:
            print("  No decision."); return None

        decision = parse_decision(raw)
        direction = decision.get("decision")
        confidence = decision.get("confidence", "LOW")

        if direction == "HOLD":
            print(f"  HOLD — {decision.get('justification','')[:80]}"); return None
        if direction not in ("LONG", "SHORT"):
            print(f"  Unclear: {direction}"); return None

        if confidence_rank(confidence) < confidence_rank(self.config["min_confidence"]):
            print(f"  FILTERED: Confidence {confidence} < {self.config['min_confidence']}"); return None

        primary = decision.get("primary_signal", "NEUTRAL")
        if primary == "NEUTRAL" and confidence != "HIGH":
            print(f"  FILTERED: NEUTRAL signal, need HIGH, got {confidence}"); return None

        session = state.get("session_info", {}).get("session", "")
        if session in self.config["skip_sessions"]:
            print(f"  FILTERED: {session} session"); return None

        # H4 RSI filter
        ok, h4_val = self.check_h4_rsi(direction)
        if not ok:
            print(f"  FILTERED: H4 RSI {h4_val:.1f} — wrong side for {direction}"); return None
        if h4_val is not None:
            print(f"  H4 RSI: {h4_val:.1f} — OK for {direction}")

        risk = state.get(f"risk_params_{direction.lower()}", {})
        sl = decision.get("stop_loss") or risk.get("stop_loss")
        tp = decision.get("take_profit") or risk.get("take_profit")
        lot = decision.get("lot_size") or risk.get("lot_size", 0.01)
        if not sl or not tp:
            print("  ERROR: Missing SL/TP"); return None

        lot = max(self.config["min_lot"], min(float(lot), self.config["max_lot"]))

        # Spread check
        price_info = self.mt5.get_current_price()
        if price_info:
            _, _, spread = price_info
            entry = price_info[1] if direction == "LONG" else price_info[0]
            sl_dist = abs(entry - float(sl))
            if sl_dist > 0:
                pct = (spread / sl_dist) * 100
                if pct > self.config.get("max_spread_pct_of_sl", 10):
                    print(f"  FILTERED: Spread {pct:.1f}% of SL"); return None
                print(f"  Spread: ${spread:.2f} ({pct:.1f}% of SL) — OK")

        return {"direction": direction, "confidence": confidence,
                "stop_loss": float(sl), "take_profit": float(tp), "lot_size": lot,
                "primary_signal": decision.get("primary_signal", ""),
                "justification": decision.get("justification", ""),
                "hold_duration": decision.get("hold_duration", ""),
                "hold_reasoning": decision.get("hold_reasoning", ""),
                "rr_ratio": decision.get("risk_reward_ratio", "")}

    # ─────────────────────────────────────────────────
    # Pure rules entry
    # ─────────────────────────────────────────────────

    def rules_entry(self) -> Optional[dict]:
        import talib as _ta
        import pandas as pd
        import numpy as np
        from risk_agent import compute_risk_params

        kline = self.mt5.get_kline_dict(self.config["timeframe"], 100)
        if not kline:
            print("  ERROR: No candle data"); return None

        price = float(kline["Close"][-1])
        print(f"  Latest: {kline['Datetime'][-1]} | Close: ${price:.2f}")

        sig = self.compute_rules_signal(kline)
        print(f"  RSI: {sig['rsi']} | MACD hist: {sig['macd_hist']} | Signal: {sig['signal']} | ATR: {sig['atr']}")

        if sig["signal"] not in ("LONG", "SHORT", "LEAN_LONG", "LEAN_SHORT"):
            print(f"  NO SIGNAL: {sig['signal']}"); return None

        direction = "LONG" if "LONG" in sig["signal"] else "SHORT"

        ok, h4_val = self.check_h4_rsi(direction)
        if not ok:
            print(f"  FILTERED: H4 RSI {h4_val:.1f} — wrong side for {direction}"); return None
        if h4_val is not None:
            print(f"  H4 RSI: {h4_val:.1f} — OK for {direction}")

        rp = compute_risk_params(price, direction, sig["atr"], {
            "account_balance": self.mt5.get_account_info().get("balance", 10000),
            "risk_per_trade_pct": self.config["risk_per_trade_pct"],
            "atr_sl_multiplier": 1.5, "atr_tp_multiplier": 2.5})
        lot = max(self.config["min_lot"], min(rp["lot_size"], self.config["max_lot"]))

        # Spread check
        price_info = self.mt5.get_current_price()
        if price_info:
            _, _, spread = price_info
            sl_dist = abs(price - rp["stop_loss"])
            if sl_dist > 0:
                pct = (spread / sl_dist) * 100
                if pct > self.config.get("max_spread_pct_of_sl", 10):
                    print(f"  FILTERED: Spread {pct:.1f}% of SL"); return None
                print(f"  Spread: ${spread:.2f} ({pct:.1f}% of SL) — OK")

        return {"direction": direction, "confidence": "RULES",
                "stop_loss": rp["stop_loss"], "take_profit": rp["take_profit"],
                "lot_size": lot, "primary_signal": sig["signal"],
                "justification": f"RSI={sig['rsi']}, MACD={sig['macd_hist']}",
                "hold_duration": "", "hold_reasoning": "", "rr_ratio": rp["risk_reward_ratio"]}

    # ─────────────────────────────────────────────────
    # Trade execution
    # ─────────────────────────────────────────────────

    def execute_trade(self, params: dict) -> bool:
        print(f"\n  >>> EXECUTING: {params['direction']} {params['lot_size']} lots")
        print(f"      SL: ${params['stop_loss']:.2f} | TP: ${params['take_profit']:.2f} | "
              f"Conf: {params['confidence']}")
        print(f"      Signal: {params.get('primary_signal','N/A')} | Hold: {params.get('hold_duration','N/A')}")

        result = self.mt5.open_trade(
            direction=params["direction"], lot_size=params["lot_size"],
            stop_loss=params["stop_loss"], take_profit=params["take_profit"],
            comment=f"QA_{params['confidence']}", magic=self.config["magic"])

        if result:
            self.last_trade_time = datetime.now()
            self.trade_log.append({
                "time": str(self.last_trade_time), "direction": params["direction"],
                "price": result["price"], "sl": params["stop_loss"],
                "tp": params["take_profit"], "lot": params["lot_size"],
                "confidence": params["confidence"], "ticket": result["ticket"]})
            print(f"  >>> Ticket #{result['ticket']}")
            return True
        print("  >>> FAILED"); return False

    # ─────────────────────────────────────────────────
    # Closed trade tracking
    # ─────────────────────────────────────────────────

    def check_closed_trades(self):
        magic = self.config["magic"]
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        try:
            import MetaTrader5 as mt5_lib
            deals = mt5_lib.history_deals_get(today, today + timedelta(days=1),
                                               group=f"*{self.config['symbol']}*")
            if not deals:
                return
            bot_deals = [d for d in deals if d.magic == magic and d.entry == 1]
            if bot_deals:
                last = bot_deals[-1]
                if last.deal == self._last_counted_deal:
                    return
                self._last_counted_deal = last.deal
                if last.profit < 0:
                    self.consecutive_losses += 1
                else:
                    self.consecutive_losses = 0
        except Exception:
            pass

    # ─────────────────────────────────────────────────
    # Position management — loops all positions
    # ─────────────────────────────────────────────────

    def manage_positions(self) -> str:
        magic = self.config["magic"]
        positions = self.mt5.get_open_positions(magic)
        if not positions:
            return "no_position"

        tf = self.config["timeframe"]
        candle_sec = {"m1":60,"m5":300,"m15":900,"m30":1800,"h1":3600,"h4":14400,"d1":86400}.get(tf, 3600)
        kline = self.mt5.get_kline_dict(tf, 20)
        current_atr = self.get_atr_info(kline) if kline else 0

        # Compute RSI+MACD signal once for reversal check
        rsi_macd_signal = "NEUTRAL"
        if self.config.get("close_on_reversal"):
            fresh = self.mt5.get_kline_dict(tf, 100)
            if fresh:
                rsi_macd_signal = self.compute_rules_signal(fresh)["signal"]

        results = []
        for pos in positions:
            pos_dir = "LONG" if pos.type == 0 else "SHORT"
            ticket = pos.ticket
            current_price = float(kline["Close"][-1]) if kline else pos.price_open
            price_move = (current_price - pos.price_open) if pos_dir == "LONG" else (pos.price_open - current_price)

            try:
                import MetaTrader5 as mt5_lib
                elapsed = mt5_lib.symbol_info_tick(self.config["symbol"]).time - pos.time
            except Exception:
                elapsed = 0
            candles = max(0, int(elapsed / candle_sec))

            print(f"  #{ticket}: {pos_dir} | Entry: ${pos.price_open:.2f} | "
                  f"P&L: ${pos.profit:.2f} (move: {price_move:+.2f}) | {candles}c | ATR: {current_atr:.2f}")

            # Time exit
            max_c = self.config.get("max_hold_candles", 0)
            if max_c > 0 and candles >= max_c:
                print(f"    TIME EXIT #{ticket}")
                self.mt5.close_trade(ticket, f"QA_time_{candles}c")
                self.check_closed_trades()
                results.append(f"time_exit #{ticket}"); continue

            # Reversal exit (RSI+MACD signal must flip, not just LLM opinion)
            if self.config.get("close_on_reversal"):
                flipped = False
                if pos_dir == "LONG" and rsi_macd_signal in ("SHORT", "LEAN_SHORT"):
                    flipped = True
                elif pos_dir == "SHORT" and rsi_macd_signal in ("LONG", "LEAN_LONG"):
                    flipped = True

                if flipped:
                    print(f"    REVERSAL #{ticket}: signal flipped to {rsi_macd_signal}")
                    self.mt5.close_trade(ticket, f"QA_rev_{rsi_macd_signal}")
                    self.check_closed_trades()
                    results.append(f"reversal #{ticket} -> {rsi_macd_signal}"); continue

            # Trailing
            if self.config.get("trailing_stop") and kline and current_atr > 0:
                trail_dist = current_atr * self.config.get("trail_atr_mult", 1.0)
                min_prof = current_atr * 1.0

                if price_move >= min_prof:
                    if pos_dir == "LONG":
                        high = max(float(h) for h in kline["High"][-5:])
                        new_sl = round(high - trail_dist, 2)
                        if new_sl > pos.sl and new_sl < current_price - (current_atr * 0.3):
                            self.mt5.modify_sl(ticket, new_sl)
                        else:
                            print(f"    Trail #{ticket}: SL stays ${pos.sl:.2f}")
                    else:
                        low = min(float(l) for l in kline["Low"][-5:])
                        new_sl = round(low + trail_dist, 2)
                        if new_sl < pos.sl and new_sl > current_price + (current_atr * 0.3):
                            self.mt5.modify_sl(ticket, new_sl)
                        else:
                            print(f"    Trail #{ticket}: SL stays ${pos.sl:.2f}")
                else:
                    print(f"    Trail #{ticket}: need {min_prof:.2f} move, have {price_move:.2f}")

            results.append(f"#{ticket}: {pos_dir} P&L=${pos.profit:.2f}")

        return " | ".join(results)

    # ─────────────────────────────────────────────────
    # M15 quick check — loops all positions
    # ─────────────────────────────────────────────────

    def quick_check(self) -> str:
        magic = self.config["magic"]
        positions = self.mt5.get_open_positions(magic)
        if not positions:
            return "no_position"

        kline_m15 = self.mt5.get_kline_dict("m15", 50)
        if not kline_m15:
            return "no_data"

        current_price = float(kline_m15["Close"][-1])

        # ATR from analysis timeframe
        kline_tf = self.mt5.get_kline_dict(self.config["timeframe"], 20)
        current_atr = self.get_atr_info(kline_tf) if kline_tf else 0

        results = []
        for pos in positions:
            pos_dir = "LONG" if pos.type == 0 else "SHORT"
            ticket = pos.ticket
            price_move = (current_price - pos.price_open) if pos_dir == "LONG" else (pos.price_open - current_price)

            print(f"    M15 #{ticket}: Price=${current_price:.2f} | Move={price_move:+.2f}")

            # Trailing
            if self.config.get("trailing_stop") and current_atr > 0:
                trail_dist = current_atr * self.config.get("trail_atr_mult", 1.0)
                min_prof = current_atr * 1.0

                if price_move >= min_prof:
                    if pos_dir == "LONG":
                        high = max(float(h) for h in kline_m15["High"][-10:])
                        new_sl = round(high - trail_dist, 2)
                        if new_sl > pos.sl and new_sl < current_price - (current_atr * 0.3):
                            self.mt5.modify_sl(ticket, new_sl)
                    else:
                        low = min(float(l) for l in kline_m15["Low"][-10:])
                        new_sl = round(low + trail_dist, 2)
                        if new_sl < pos.sl and new_sl > current_price + (current_atr * 0.3):
                            self.mt5.modify_sl(ticket, new_sl)
                else:
                    print(f"      Trail: need {min_prof:.2f} move, have {price_move:.2f}")

            results.append(f"#{ticket} {pos_dir} move={price_move:+.2f}")

        return "ok: " + " | ".join(results)

    # ─────────────────────────────────────────────────
    # Single cycle
    # ─────────────────────────────────────────────────

    def run_once(self) -> str:
        mode = " [RULES]" if self.config.get("no_llm") else ""
        print(f"\n{'=' * 60}")
        print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} — Analysis cycle{mode}")
        print(f"{'=' * 60}")

        magic = self.config["magic"]

        # Manage existing positions
        positions = self.mt5.get_open_positions(magic)
        if positions:
            manage_result = self.manage_positions()
            print(f"  Result: {manage_result}")

        # Check if we can open more
        current_positions = self.mt5.get_open_positions(magic)
        max_pos = self.config.get("max_open_positions", 1)
        if len(current_positions) >= max_pos:
            return manage_result if positions else "at_limit"

        # Preflight
        ok, reason = self.preflight_checks()
        if not ok:
            print(f"  SKIP: {reason}")
            return f"skip: {reason}"

        # Entry
        if self.config.get("no_llm"):
            params = self.rules_entry()
        else:
            state = self.run_analysis()
            if not state:
                return "error: analysis failed"
            params = self.evaluate_decision(state)

        if not params:
            return "filtered"

        if self.execute_trade(params):
            return f"traded: {params['direction']} {params['lot_size']} lots"
        return "error: execution failed"

    # ─────────────────────────────────────────────────
    # Main loop
    # ─────────────────────────────────────────────────

    def run(self):
        tf = self.config["timeframe"]
        extra = self.config["poll_extra_seconds"]
        check_interval = 900

        print(f"\nBot running on {tf}. M15 checks between candles.")
        print(f"Max positions: {self.config.get('max_open_positions', 1)}")
        print(f"Press Ctrl+C to stop.\n")

        self.running = True
        cycles = 0
        last_hour = -1

        try:
            while self.running:
                now = datetime.now()

                # Market hours
                market_open, reason = self.mt5.is_market_open()
                if not market_open:
                    magic = self.config["magic"]
                    positions = self.mt5.get_open_positions(magic)
                    if positions:
                        print(f"\n  {now.strftime('%H:%M:%S')} — Market closed ({reason})")
                        for p in positions:
                            d = "LONG" if p.type == 0 else "SHORT"
                            print(f"    #{p.ticket}: {d} P&L=${p.profit:.2f} — SL/TP active")
                    else:
                        print(f"\n  {now.strftime('%H:%M:%S')} — Market closed ({reason})")
                    print(f"{'─' * 60}")
                    time.sleep(300)
                    last_hour = -1
                    continue

                is_full = (now.hour != last_hour)

                if is_full:
                    cycles += 1
                    last_hour = now.hour
                    self.check_closed_trades()

                    # Pre-analysis M15 check
                    magic = self.config["magic"]
                    if self.mt5.has_open_position(magic):
                        print(f"  {now.strftime('%H:%M:%S')} — Pre-analysis M15 check")
                        print(f"    {self.quick_check()}")
                        if not self.mt5.has_open_position(magic):
                            self.check_closed_trades()

                    status = self.run_once()
                    print(f"  Result: {status}")

                    # Summary
                    acct = self.mt5.get_account_info()
                    positions = self.mt5.get_open_positions(self.config["magic"])
                    print(f"\n  Balance: ${acct.get('balance',0):.2f} | "
                          f"Equity: ${acct.get('equity',0):.2f} | "
                          f"Daily PnL: ${self.mt5.get_daily_pnl(self.config['magic']):.2f} | "
                          f"Open: {len(positions)} | "
                          f"Consec losses: {self.consecutive_losses} | "
                          f"Cycle: {cycles}")

                    now = datetime.now()
                    next_candle = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
                    time_to_next = (next_candle - now).total_seconds() + extra

                    if self.mt5.has_open_position(self.config["magic"]):
                        sleep_time = min(check_interval, max(60, time_to_next))
                        print(f"  Next M15 in {sleep_time:.0f}s | Full at ~{next_candle.strftime('%H:%M')}")
                    else:
                        sleep_time = max(60, time_to_next)
                        print(f"  Next analysis at ~{next_candle.strftime('%H:%M')} ({sleep_time:.0f}s)")
                else:
                    magic = self.config["magic"]
                    if self.mt5.has_open_position(magic):
                        print(f"\n  {now.strftime('%H:%M:%S')} — M15 quick check")
                        status = self.quick_check()
                        print(f"    {status}")

                        if not self.mt5.has_open_position(magic):
                            last_hour = -1
                            self.check_closed_trades()
                            sleep_time = 30
                        else:
                            next_candle = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
                            sleep_time = min(check_interval, max(60, (next_candle - now).total_seconds() + extra))
                    else:
                        next_candle = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
                        sleep_time = max(60, (next_candle - now).total_seconds() + extra)
                        print(f"\n  {now.strftime('%H:%M:%S')} — Waiting for {next_candle.strftime('%H:%M')} ({sleep_time:.0f}s)")

                print(f"{'─' * 60}")
                time.sleep(max(1, sleep_time))

        except KeyboardInterrupt:
            print("\n\nStopped by user.")
        finally:
            self.running = False
            print(f"\nCycles: {cycles} | Trades: {len(self.trade_log)}")
            for t in self.trade_log:
                print(f"  {t['time']} | {t['direction']} {t['lot']} @ ${t['price']:.2f} | "
                      f"SL=${t['sl']:.2f} TP=${t['tp']:.2f} | #{t['ticket']}")
            self.mt5.disconnect()

    def stop(self):
        self.running = False


# ─────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="XAUUSD Trading Bot")
    p.add_argument("--timeframe", default="h1")
    p.add_argument("--risk", type=float, default=1.0)
    p.add_argument("--max-daily-loss", type=float, default=5.0)
    p.add_argument("--max-lot", type=float, default=0.1)
    p.add_argument("--min-confidence", default="MEDIUM", choices=["LOW","MEDIUM","HIGH"])
    p.add_argument("--cooldown", type=int, default=60)
    p.add_argument("--symbol", default="XAUUSD")
    p.add_argument("--max-spread", type=int, default=100)
    p.add_argument("--magic", type=int, default=2025053)
    p.add_argument("--max-positions", type=int, default=1)
    p.add_argument("--login", type=int)
    p.add_argument("--password")
    p.add_argument("--server")
    p.add_argument("--mt5-path")
    p.add_argument("--provider", default="openai", choices=["openai","anthropic","qwen","minimax"])
    p.add_argument("--model")
    p.add_argument("--once", action="store_true")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--no-h4-filter", action="store_true", help="Disable H4 RSI filter")

    args = p.parse_args()

    config = {
        "symbol": args.symbol, "timeframe": args.timeframe,
        "risk_per_trade_pct": args.risk, "max_daily_loss_pct": args.max_daily_loss,
        "max_lot": args.max_lot, "max_spread": args.max_spread,
        "min_confidence": args.min_confidence, "cooldown_minutes": args.cooldown,
        "agent_llm_provider": args.provider, "graph_llm_provider": args.provider,
        "no_llm": args.no_llm, "magic": args.magic,
        "max_open_positions": args.max_positions,
        "h4_rsi_filter": not args.no_h4_filter,
    }

    models = {
        "openai": ("gpt-4o-mini", "gpt-4o"),
        "anthropic": ("claude-haiku-4-5-20251001", "claude-haiku-4-5-20251001"),
        "qwen": ("qwen3-max", "qwen3-vl-plus"),
        "minimax": ("MiniMax-M2.7", "MiniMax-M2.7"),
    }
    agent_m, graph_m = models.get(args.provider, ("gpt-4o-mini", "gpt-4o"))
    config["agent_llm_model"] = agent_m
    config["graph_llm_model"] = args.model or graph_m

    mt5_kw = {}
    if args.login: mt5_kw["login"] = args.login
    if args.password: mt5_kw["password"] = args.password
    if args.server: mt5_kw["server"] = args.server
    if args.mt5_path: mt5_kw["mt5_path"] = args.mt5_path

    bot = XAUTradingBot(config=config, mt5_kwargs=mt5_kw)
    if not bot.setup():
        sys.exit(1)

    if args.once:
        print("\n--- Single cycle ---")
        print(f"Result: {bot.run_once()}")
        bot.mt5.disconnect()
    else:
        bot.run()


if __name__ == "__main__":
    main()