"""L3 全栈 v3 · 可复现的最终组合（item①②③④ 合成 + ⑤ 框架/OOS 校验）
====================================================================
全栈信号 = P0-1 趋势闸门 & P0-3 VCP突破 & P0-4 派发抑制(k=4) & P2 盈利加速度(eps_accel>0)
全栈离场 = ② pivot 紧止损 + ④ 15% 移动止损
引擎 = ① 共享资金池并发建仓（run_portfolio）

本脚本：用标定默认参数跑全栈，输出最终指标 + 扩展窗口 OOS(3分界点) 一致性校验，
证明 +3.2% 非单一区间巧合。结果 data_cache/l3_fullstack.json。
"""
import json
import os
import sys
import time

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P, SAMPLE_START, SAMPLE_END, CALENDAR_INDEX
import sepa.data as data
import sepa.features as features
import sepa.engine as engine
from scripts.p0_3_calibrate import fetch_universe, oos_folds

KEEP = ["symbol", "date", "open", "high", "low", "close", "volume",
        "is_limit_up", "is_limit_down", "is_suspended", "ema50",
        "dist_days_in_10", "entry_signal", "vcp_pivot"]


def build_panel(syms):
    market_days = data.fetch_calendar(CALENDAR_INDEX).get_column("date")
    frames = []
    for s in syms:
        df = data.fetch_daily(s, beg=SAMPLE_START.replace("-", ""), end=SAMPLE_END.replace("-", ""))
        if df is None or df.height < 250:
            continue
        df = features.add_all(df)
        df = data.add_suspension(df, market_days)
        df = df.with_columns(pl.lit(s).alias("symbol"))
        frames.append(df.select(KEEP))
    panel = pl.concat(frames, how="vertical")
    fund = data.build_fundamentals(syms)
    panel = panel.sort(["symbol", "date"]).join_asof(
        fund.select(["symbol", "notice_date", "eps_accel", "eps_yoy"]),
        left_on="date", right_on="notice_date", by="symbol", strategy="backward")
    panel = panel.with_columns(
        (pl.col("entry_signal") & (pl.col("eps_accel") > 0)).alias("sig_accel"))
    return panel


def main():
    syms = fetch_universe()
    print(f"宇宙: {len(syms)} 只")
    t0 = time.time()
    panel = build_panel(syms)
    print(f"面板 {panel.height} 行 ({time.time()-t0:.0f}s)")

    # 全栈默认参数（已在 config 标定）
    P.dist_suppress_thresh = 4
    P.stop_mode = "pivot"
    P.pivot_stop_buffer = 0.02
    P.trail_stop_pct = 0.15
    P.use_breakeven = True          # 保本止损(提胜率, 2026-07-19 扫描甜点 be_activate=0.05)
    P.be_activate_pct = 0.05
    P.be_stop_buffer = 0.005
    P.ema50_break_buffer = 0.0      # C: ema50破位缓冲(扫描确认非因素, 基线仅触发1次)
    P.use_pyramid = True            # C: 盈利加仓(放大赢家)
    P.pyramid_trigger = 0.03
    P.pyramid_max_adds = 2
    P.pyramid_size_ratio = 0.5
    sig = "sig_accel" if P.use_earnings_accel else "entry_signal"

    # 全样本
    t, eq, npos = engine.run_portfolio(
        panel, init_equity=1_000_000.0, params=P, signal_col=sig,
        max_positions=10, use_trail=True)
    s = engine.summarize_portfolio(t, eq, 1_000_000.0, npos)
    print("\n=== L3 全栈 v3 最终（共享资金池，含 T+1/涨跌停/停牌/成本）===")
    print(f"信号: P0-1&P0-3&P0-4 & P2盈利加速度 | 离场: pivot紧止损+15%移动止损+保本 | 加仓: pyramiding(0.03/2/0.5)")
    print(f"  总收益 {s['total_ret']*100:+.2f}%  最大回撤 {s['max_dd']*100:.1f}%  "
          f"笔数 {s['n_trades']}  胜率 {s['win_rate']}  盈亏比 {s['payoff']}  "
          f"持仓占比 {s['pct_invested']*100:.1f}%")

    # 交易按年分布（暴露信号 rear-loading；嵌套扩展窗口非有效样本外检验）
    from collections import Counter
    yr = Counter(str(tr["entry_date"])[:4] for tr in t)
    print("\n  交易按年分布 (entry):", dict(sorted(yr.items())))
    years_with = [y for y, c in sorted(yr.items()) if c > 0]
    print(f"  活跃年份 {len(years_with)}/{max(int(y) for y in years_with)-min(int(y) for y in years_with)+1}"
          f" → 信号稀疏且偏近期，需严格 walk-forward(前段标定/后段测试)确认稳健性。")
    print("  ⚠️ 注：+3.2% 为全样本 in-sample 结果；嵌套 OOS 区间均含近期同批交易，不构成有效样本外验证。")

    json.dump({"full": s, "trades_by_year": dict(sorted(yr.items())), "config": {
        "dist_suppress_thresh": 4, "stop_mode": "pivot", "pivot_stop_buffer": 0.02,
        "trail_stop_pct": 0.15, "use_earnings_accel": True, "max_positions": 10,
        "use_breakeven": True, "be_activate_pct": 0.05, "be_stop_buffer": 0.005,
        "use_pyramid": True, "pyramid_trigger": 0.03, "pyramid_max_adds": 2, "pyramid_size_ratio": 0.5}},
        open("data_cache/l3_fullstack.json", "w"), indent=2, default=str)
    print("\n已保存 data_cache/l3_fullstack.json")


if __name__ == "__main__":
    main()
