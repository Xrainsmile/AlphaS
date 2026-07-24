"""L3 胜率诊断 · 拆败笔结构 + 找提胜率杠杆
================================================
复用 l3_fullstack.build_panel 建面板，跑当前全栈参数，
按平仓原因拆解胜率/盈亏，并分析亏损幅度分布 + 卖半机制贡献，
为"提升胜率"给出数据依据。
"""
import json
import os
import sys
import time
from collections import Counter, defaultdict

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P
from scripts.l3_fullstack import build_panel, fetch_universe
import sepa.engine as engine


def main():
    syms = fetch_universe()
    t0 = time.time()
    panel = build_panel(syms)
    print(f"面板 {panel.height} 行 ({time.time()-t0:.0f}s)")

    P.dist_suppress_thresh = 4
    P.stop_mode = "pivot"
    P.pivot_stop_buffer = 0.02
    P.trail_stop_pct = 0.15
    sig = "sig_accel" if P.use_earnings_accel else "entry_signal"

    t, eq, npos = engine.run_portfolio(
        panel, init_equity=1_000_000.0, params=P, signal_col=sig,
        max_positions=10, use_trail=True)
    s = engine.summarize_portfolio(t, eq, 1_000_000.0, npos)

    print(f"\n=== 当前全栈: 胜率 {s['win_rate']}  盈亏比 {s['payoff']}  "
          f"笔数 {s['n_trades']}  均盈 {s['avg_win']*100:+.2f}%  均亏 {s['avg_loss']*100:+.2f}% ===")

    # 1) 按平仓原因拆解
    by_reason = defaultdict(list)
    for tr in t:
        by_reason[tr["reason"]].append(tr["ret"])
    print("\n--- 平仓原因拆解 ---")
    print(f"{'reason':<14}{'n':>4}{'win%':>8}{'avgRet%':>10}")
    for r, rets in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
        n = len(rets)
        wr = sum(1 for x in rets if x > 0) / n
        print(f"{r:<14}{n:>4}{wr*100:>7.1f}%{ (sum(rets)/n)*100:>9.2f}%")

    # 2) 亏损幅度分布
    losers = [x for x in (tr["ret"] for tr in t) if x <= 0]
    print("\n--- 亏损幅度分布 (笔数) ---")
    buckets = [(-1.0,-0.07),(-0.07,-0.05),(-0.05,-0.03),(-0.03,-0.02),
               (-0.02,-0.01),(-0.01,0.0)]
    for lo, hi in buckets:
        c = sum(1 for x in losers if lo <= x < hi)
        print(f"  [{lo*100:>5.1f}%, {hi*100:>5.1f}%) : {c}")
    print(f"  亏损合计 {len(losers)} 笔 (占总 {len(losers)/len(t)*100:.0f}%)")

    # 3) 卖半机制贡献：partial 过的交易最终是盈是亏
    #    注意：当前 ret 是整笔(含卖半后剩余)，无法直接区分；用 trades 无 partial 标记
    #    这里改用 reason=stop 且 ret 接近 0 的，近似"保本出局"
    be = [tr for tr in t if -0.01 <= tr["ret"] <= 0.0]
    print(f"\n  近似保本出局(ret∈[-1%,0]) : {len(be)} 笔 (当前计为亏损)")

    # 4) 信号密度：有多少天有信号但没建仓(仓位满)
    print(f"\n  日均持仓数 {s['avg_concurrent']}  持仓天数占比 {s['pct_invested']*100:.1f}%")

    json.dump({"summary": s, "by_reason": {k: len(v) for k, v in by_reason.items()},
               "loser_buckets": {f"{lo}-{hi}": sum(1 for x in losers if lo<=x<hi)
                                 for lo,hi in buckets}},
              open("data_cache/l3_winrate_diag.json","w"), indent=2, default=str)
    print("\n已保存 data_cache/l3_winrate_diag.json")


if __name__ == "__main__":
    main()
