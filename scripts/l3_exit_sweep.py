"""C 离场优化扫描 · ema50缓冲 × trail × time_stop_days
保留 be=0.05(已标定)，扫三杠杆让赢家奔跑。按总收益排序输出。
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P
from scripts.l3_fullstack import build_panel, fetch_universe
import sepa.engine as engine

def run(panel, ema_buf, trail, ts_days, ts_move=0.02):
    P.dist_suppress_thresh = 4; P.stop_mode="pivot"; P.pivot_stop_buffer=0.02
    P.use_breakeven=True; P.be_activate_pct=0.05; P.be_stop_buffer=0.005
    P.ema50_break_buffer = ema_buf
    P.trail_stop_pct = trail
    P.time_stop_days = ts_days
    P.time_stop_min_move = ts_move
    sig = "sig_accel" if P.use_earnings_accel else "entry_signal"
    t, eq, npos = engine.run_portfolio(panel, 1_000_000.0, P, sig, 10, use_trail=True)
    s = engine.summarize_portfolio(t, eq, 1_000_000.0, npos)
    return s

def main():
    syms = fetch_universe()
    panel = build_panel(syms)
    print("panel", panel.height, "rows")
    base = run(panel, 0.0, 0.15, 5)
    print("BASE  ret %+6.2f%%  dd %5.1f%%  win %4.1f%%  payoff %5.2f  avgW %+5.2f%%  n %d" % (
        base["total_ret"]*100, base["max_dd"]*100, base["win_rate"]*100,
        base["payoff"], base["avg_win"]*100, base["n_trades"]))
    print("-"*90)
    rows = []
    for ema_buf in [0.0, 0.02, 0.05, 0.08]:
        for trail in [0.15, 0.20, 0.25]:
            for ts in [5, 8, 10]:
                s = run(panel, ema_buf, trail, ts)
                rows.append((ema_buf, trail, ts, s))
    rows.sort(key=lambda x: -x[3]["total_ret"])
    print("%-7s %-6s %-5s %-9s %-7s %-7s %-7s %-6s %-5s" % (
        "emaBuf","trail","tsDays","ret%","dd%","win%","payoff","avgW%","n"))
    for ema_buf, trail, ts, s in rows[:15]:
        print("%-7.2f %-6.2f %-5d %+8.2f%% %6.1f%% %6.1f%% %6.2f %+5.2f%% %4d" % (
            ema_buf, trail, ts, s["total_ret"]*100, s["max_dd"]*100,
            s["win_rate"]*100, s["payoff"], s["avg_win"]*100, s["n_trades"]))
    json.dump([{"ema_buf":e,"trail":t,"ts":d,**s} for e,t,d,s in rows],
              open("data_cache/l3_exit_sweep.json","w"), indent=2, default=str)
    print("saved data_cache/l3_exit_sweep.json")

if __name__ == "__main__":
    main()
