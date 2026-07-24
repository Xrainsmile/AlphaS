"""L3 保本止损扫描 · 找提胜率的最优激活阈值
================================================
固定 be_stop_buffer=0.005，扫描 be_activate_pct in {off,0.03,0.04,0.05,0.06}，
对比胜率/盈亏比/收益/回撤，并拆平仓原因，确认"冲高回落变小赢"是否成立。
"""
import json
import os
import sys
import time
from collections import defaultdict

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P
from scripts.l3_fullstack import build_panel, fetch_universe
import sepa.engine as engine

BE = [("off", None), ("0.03", 0.03), ("0.04", 0.04), ("0.05", 0.05), ("0.06", 0.06)]


def main():
    syms = fetch_universe()
    t0 = time.time()
    panel = build_panel(syms)
    print("panel %d rows (%.0fs)" % (panel.height, time.time() - t0))
    sys.stdout.flush()

    rows_out = []
    for name, act in BE:
        P.dist_suppress_thresh = 4
        P.stop_mode = "pivot"
        P.pivot_stop_buffer = 0.02
        P.trail_stop_pct = 0.15
        P.use_breakeven = (act is not None)
        if act is not None:
            P.be_activate_pct = act
            P.be_stop_buffer = 0.005
        sig = "sig_accel" if P.use_earnings_accel else "entry_signal"

        t, eq, npos = engine.run_portfolio(
            panel, init_equity=1_000_000.0, params=P, signal_col=sig,
            max_positions=10, use_trail=True)
        s = engine.summarize_portfolio(t, eq, 1_000_000.0, npos)
        by_reason = defaultdict(int)
        for tr in t:
            by_reason[tr["reason"]] += 1
        print("be=%-5s win%% %5.1f  payoff %5.2f  ret %+6.2f%%  dd %5.1f%%  n %3d | stop %d time %d ema %d" % (
            name, s["win_rate"] * 100, s["payoff"], s["total_ret"] * 100,
            s["max_dd"] * 100, s["n_trades"], by_reason["stop"],
            by_reason["time_stop"], by_reason["ema50_break"]))
        sys.stdout.flush()
        rows_out.append({"be": name, **s, "reason": dict(by_reason)})

    json.dump(rows_out, open("data_cache/l3_breakeven_sweep.json", "w"), indent=2, default=str)
    print("saved data_cache/l3_breakeven_sweep.json")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
