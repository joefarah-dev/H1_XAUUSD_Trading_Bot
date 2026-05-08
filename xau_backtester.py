"""
Final backtest matching the live bot config exactly:
  - Lean + strict RSI+MACD signals
  - H4 RSI filter (>40 for LONG, <60 for SHORT)
  - ATR 90% filter
  - M15 trailing at 1.0x ATR
  - No reversal exits, no time exits

Change risk_pct to test different lot sizes.
"""
import numpy as np
import pandas as pd
import talib
from xau_data_loader import load_xau_parquet, resample_ohlc

data_path = "data/xagusd_m1_full.parquet"
start = "2023-01-01"
end = "2026-01-01"
CONTRACT_SIZE = 5000

print("Loading data...")
raw = load_xau_parquet(data_path)
h1 = resample_ohlc(raw, "h1").loc[start:end]
m15 = resample_ohlc(raw, "m15").loc[start:end]
h4 = resample_ohlc(raw, "h4").loc[start:end]

# H1 indicators
h1_close = h1["Close"]; h1_high = h1["High"]; h1_low = h1["Low"]
h1_rsi = talib.RSI(h1_close, 14)
_, _, h1_macd_hist = talib.MACD(h1_close)
h1_ema200 = talib.EMA(h1_close, 200)
h1_atr = talib.ATR(h1_high, h1_low, h1_close, 14)
h1_atr_avg = h1_atr.rolling(50).mean()

# H4 RSI
h4_rsi = talib.RSI(h4["Close"], 14)

def get_h4_rsi(dt):
    s = h4["Close"].loc[:dt]
    if len(s) < 2: return 50
    loc = h4.index.get_loc(s.index[-1])
    if loc < 20: return 50
    v = h4_rsi.iloc[loc]
    return float(v) if not np.isnan(v) else 50


def run(account_balance, risk_pct, max_positions=1):
    """
    Run backtest with given account balance and risk percentage.
    Lot sizing: risk_amount / (SL_distance × 100 oz per lot)
    """
    risk_amount = account_balance * (risk_pct / 100)
    trades = []
    open_positions = []  # List of active positions

    for i in range(200, len(h1)):
        dt = h1.index[i]

        # ── Check exits on all open positions ──
        still_open = []
        for pos in open_positions:
            # Get M15 candles since last check
            m15_slice = m15.loc[pos["last_check"]:dt].iloc[1:]
            closed = False

            for _, candle in m15_slice.iterrows():
                ch = float(candle["High"]); cl = float(candle["Low"]); cc = float(candle["Close"])

                if pos["sig"] == "LONG":
                    if cl <= pos["current_sl"]:
                        pnl = (pos["current_sl"] - pos["entry"]) * pos["lot"] * CONTRACT_SIZE
                        trades.append({"pnl": round(pnl,2), "exit":"SL", "sig":pos["sig"], "type":pos["type"], "lot":pos["lot"], "date":pos["date"]})
                        closed = True; break
                    if ch >= pos["tp"]:
                        pnl = (pos["tp"] - pos["entry"]) * pos["lot"] * CONTRACT_SIZE
                        trades.append({"pnl": round(pnl,2), "exit":"TP", "sig":pos["sig"], "type":pos["type"], "lot":pos["lot"], "date":pos["date"]})
                        closed = True; break
                    if cc - pos["entry"] >= pos["min_prof"]:
                        ns = round(ch - pos["trail_dist"], 2)
                        if ns > pos["current_sl"] and ns < cc - (pos["atr"]*0.3):
                            pos["current_sl"] = ns
                else:
                    if ch >= pos["current_sl"]:
                        pnl = (pos["entry"] - pos["current_sl"]) * pos["lot"] * CONTRACT_SIZE
                        trades.append({"pnl": round(pnl,2), "exit":"SL", "sig":pos["sig"], "type":pos["type"], "lot":pos["lot"], "date":pos["date"]})
                        closed = True; break
                    if cl <= pos["tp"]:
                        pnl = (pos["entry"] - pos["tp"]) * pos["lot"] * CONTRACT_SIZE
                        trades.append({"pnl": round(pnl,2), "exit":"TP", "sig":pos["sig"], "type":pos["type"], "lot":pos["lot"], "date":pos["date"]})
                        closed = True; break
                    if pos["entry"] - cc >= pos["min_prof"]:
                        ns = round(cl + pos["trail_dist"], 2)
                        if ns < pos["current_sl"] and ns > cc + (pos["atr"]*0.3):
                            pos["current_sl"] = ns

            if not closed:
                pos["last_check"] = dt
                still_open.append(pos)

        open_positions = still_open

        # ── Try new entry if under position limit ──
        if len(open_positions) >= max_positions:
            continue

        # ATR 90% filter
        cur_atr = h1_atr.iloc[i]; cur_atr_avg = h1_atr_avg.iloc[i]
        if np.isnan(cur_atr) or np.isnan(cur_atr_avg) or cur_atr <= 0: continue
        if cur_atr < cur_atr_avg * 0.9: continue

        # Signal
        r = float(h1_rsi.iloc[i])
        h = float(h1_macd_hist.iloc[i])
        hp = float(h1_macd_hist.iloc[i-1])
        hp2 = float(h1_macd_hist.iloc[i-2])
        e200 = float(h1_ema200.iloc[i])
        c = float(h1_close.iloc[i])
        if any(np.isnan(x) for x in [r,h,hp,hp2,e200]): continue

        sig = None; sig_type = None
        if r < 40 and h > hp and hp > hp2 and c > e200: sig = "LONG"; sig_type = "STRICT"
        elif r > 60 and h < hp and hp < hp2 and c < e200: sig = "SHORT"; sig_type = "STRICT"
        elif r < 45 and h > hp: sig = "LONG"; sig_type = "LEAN"
        elif r > 55 and h < hp: sig = "SHORT"; sig_type = "LEAN"
        if not sig: continue

        # # H4 RSI filter
        h4r = get_h4_rsi(dt)
        if sig == "LONG" and h4r < 40: continue
        if sig == "SHORT" and h4r > 60: continue

        # Position sizing
        sl_dist = float(cur_atr) * 1.5
        tp_dist = float(cur_atr) * 2.5
        lot = risk_amount / (sl_dist * CONTRACT_SIZE)
        lot = round(max(0.01, min(lot, 10.0)), 2)

        entry_price = c
        if sig == "LONG":
            sl = entry_price - sl_dist; tp = entry_price + tp_dist
        else:
            sl = entry_price + sl_dist; tp = entry_price - tp_dist

        open_positions.append({
            "entry": entry_price, "sig": sig, "type": sig_type,
            "current_sl": sl, "tp": tp, "lot": lot,
            "atr": float(cur_atr),
            "trail_dist": float(cur_atr) * 1.0,
            "min_prof": float(cur_atr) * 1.0,
            "date": str(dt), "last_check": dt,
        })

    # Close remaining positions at last price
    last = float(m15["Close"].iloc[-1])
    for pos in open_positions:
        pnl = ((last - pos["entry"]) if pos["sig"] == "LONG" else (pos["entry"] - last)) * pos["lot"] * CONTRACT_SIZE
        trades.append({"pnl": round(pnl,2), "exit":"END", "sig":pos["sig"], "type":pos["type"], "lot":pos["lot"], "date":pos["date"]})

    return trades


def print_results(name, trades):
    if not trades:
        print(f"\n  {name}: 0 trades")
        return

    pnls = [t["pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    pf = abs(sum(wins)/sum(losses)) if losses and sum(losses) != 0 else float("inf")

    peak = max_dd = running = 0
    for p in pnls:
        running += p
        if running > peak: peak = running
        dd = peak - running
        if dd > max_dd: max_dd = dd

    pnl_arr = np.array(pnls)
    sharpe = round(pnl_arr.mean()/pnl_arr.std()*(252**0.5), 2) if len(pnl_arr)>1 and pnl_arr.std()>0 else 0

    strict = [t for t in trades if t["type"] == "STRICT"]
    lean = [t for t in trades if t["type"] == "LEAN"]
    longs = [t for t in trades if t["sig"] == "LONG"]
    shorts = [t for t in trades if t["sig"] == "SHORT"]
    exits = {}
    for t in trades:
        exits[t["exit"]] = exits.get(t["exit"], 0) + 1

    print(f"\n  {name}")
    print(f"  {'='*60}")
    print(f"  Trades:        {len(trades)} ({len(strict)} strict + {len(lean)} lean)")
    print(f"  Win rate:      {round(len(wins)/len(trades)*100,1)}%")
    print(f"  Total PnL:     ${sum(pnls):,.2f}")
    print(f"  Avg win:       ${sum(wins)/len(wins):,.2f}" if wins else "  Avg win:       $0")
    print(f"  Avg loss:      ${sum(losses)/len(losses):,.2f}" if losses else "  Avg loss:      $0")
    print(f"  Profit factor: {pf:.2f}")
    print(f"  Max drawdown:  ${max_dd:,.2f}")
    print(f"  Sharpe:        {sharpe}")
    print(f"  Exits:         {exits}")
    if longs:
        lw = len([t for t in longs if t["pnl"]>0])
        print(f"  LONG:          {len(longs)} trades, WR {round(lw/len(longs)*100,1)}%, PnL ${sum(t['pnl'] for t in longs):,.2f}")
    if shorts:
        sw = len([t for t in shorts if t["pnl"]>0])
        print(f"  SHORT:         {len(shorts)} trades, WR {round(sw/len(shorts)*100,1)}%, PnL ${sum(t['pnl'] for t in shorts):,.2f}")
    print(f"  Avg lot size:  {round(sum(t['lot'] for t in trades)/len(trades), 3)}")


# ═══════════════════════════════════════════════════════
# TEST DIFFERENT RISK LEVELS
# ═══════════════════════════════════════════════════════

print("=" * 70)
print("  RISK LEVEL COMPARISON — Lean + H4 RSI + ATR 90% + M15 trail 1.0x")
print("=" * 70)

configs = [
    # ("$10k account, 1% risk", 10000, 1.0),
    # ("$10k account, 2% risk", 10000, 2.0),
    # ("$10k account, 3% risk", 10000, 3.0),
    # ("$10k account, 5% risk", 10000, 5.0),
    # ("$10k account, 5% risk, 2 pos", 10000, 5.0, 2), # Special: max 2 positions
    # ("$10k account, 5% risk, 3 pos", 10000, 5.0, 3), # Special: max 3 positions
    ("$1000 account, 1% risk", 200, 1.0),
    ("$1000 account, 5% risk", 200, 5.0),
    ("$1000 account, 5% risk, 2 pos", 200, 5.0, 2), # Special: max 2 positions
    ("$1000 account, 5% risk, 3 pos", 200, 5.0, 3), # Special: max 3 positions
    # ("$600 account, 0.01 lot fixed", 600, -1),  # Special: fixed lot
]

summary = []
for config in configs:
    name, bal, risk = config[:3]
    positions = config[3] if len(config) > 3 else 1
    if risk == -1:
        # Fixed 0.01 lot — override the lot calc
        trades = run(bal, 1.0)
        for t in trades:
            # Recalculate PnL with fixed 0.01 lot
            orig_lot = t["lot"]
            if orig_lot > 0:
                t["pnl"] = round(t["pnl"] * (0.01 / orig_lot), 2)
            t["lot"] = 0.01
    else:
        trades = run(bal, risk, positions)

    print_results(f"{name} — {positions} positions", trades)

    if trades:
        pnls = [t["pnl"] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        pf = abs(sum(wins)/sum(losses)) if losses and sum(losses)!=0 else 0
        peak=max_dd=running=0
        for p in pnls:
            running+=p
            if running>peak: peak=running
            dd=peak-running
            if dd>max_dd: max_dd=dd
        summary.append({
            "name": name, "trades": len(trades),
            "pnl": round(sum(pnls),2), "pf": round(pf,2),
            "max_dd": round(max_dd,2),
            "dd_pct": round(max_dd/bal*100,1),
        })

print("\n" + "=" * 80)
print("  SUMMARY")
print("=" * 80)
print(f"  {'Config':<30} {'Trades':>7} {'PnL':>12} {'PF':>7} {'MaxDD':>10} {'DD%':>7}")
print("-" * 80)
for s in summary:
    print(f"  {s['name']:<30} {s['trades']:>7} ${s['pnl']:>10,.2f} {s['pf']:>7.2f} "
          f"${s['max_dd']:>8,.2f} {s['dd_pct']:>6.1f}%")
print("=" * 80)