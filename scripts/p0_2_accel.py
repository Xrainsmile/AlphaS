"""P2 基本面层 · item③ 盈利加速度(earnings acceleration)
========================================================
P0-2 原 5 项 Minervini 绝对阈值在 A 股失败（宽松反向、严格样本荒）。
Minervini 真正强调的是「盈利加速」(earnings acceleration) 而非绝对增长。
本脚本用已解锁的东方财富源计算 eps_accel(=EPS同比的环比变化)，测试：
  在 ②④ 最优离场配置(pivot紧止损+15%移动止损)之上，叠加「盈利加速度」选股层，
  期望(盈亏比/收益)是否改善。共享资金池 run_portfolio。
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
from scripts.p0_3_calibrate import fetch_universe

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
    # 合并盈利加速度（point-in-time）
    fund = data.build_fundamentals(syms)
    panel = panel.sort(["symbol", "date"]).join_asof(
        fund.select(["symbol", "notice_date", "eps_accel", "eps_yoy"]),
        left_on="date", right_on="notice_date", by="symbol", strategy="backward")
    # 预计算各选股层信号列（避免把表达式当字符串传给引擎）
    panel = panel.with_columns([
        (pl.col("entry_signal") & (pl.col("eps_accel") > 0)).alias("sig_accel"),
        (pl.col("entry_signal") & (pl.col("eps_accel") > 0) & (pl.col("eps_yoy") > 0)).alias("sig_accel_pos"),
    ])
    return panel


def run(sig_col):
    P.dist_suppress_thresh = 4
    P.stop_mode = "pivot"
    P.pivot_stop_buffer = 0.02
    P.trail_stop_pct = 0.15
    t, eq, npos = engine.run_portfolio(
        panel, init_equity=1_000_000.0, params=P,
        signal_col=sig_col, max_positions=10, use_trail=True)
    return engine.summarize_portfolio(t, eq, 1_000_000.0, npos)


def main():
    global panel
    syms = fetch_universe()
    print(f"宇宙: {len(syms)} 只")
    t0 = time.time()
    panel = build_panel(syms)
    print(f"面板 {panel.height} 行 ({time.time()-t0:.0f}s)")

    cases = {
        "base(仅突破)": "entry_signal",
        "accel(盈利加速)": "sig_accel",
        "accel+正增长": "sig_accel_pos",
    }
    print(f"\n{'方案':>14}{'总收益':>9}{'回撤':>8}{'笔数':>6}{'胜率':>7}{'盈亏比':>7}{'持仓占比':>9}")
    out = {}
    for name, expr in cases.items():
        s = run(expr)
        print(f"{name:>14}{s['total_ret']*100:>+9.2f}{s['max_dd']*100:>8.1f}"
              f"{s['n_trades']:>6}{str(s['win_rate']):>7}{str(s['payoff']):>7}"
              f"{s['pct_invested']*100:>8.1f}%")
        out[name] = s
    print("\n判读：P0-2 绝对阈值失败后，盈利加速度是否构成有效选股层？")
    print("  若 accel 方案的 盈亏比/收益 优于 base 且样本不过度萎缩 → 加速度是 A 股有效质量因子；")
    print("  若仍亏损或样本荒 → 确认 P2 需换更激进指标或仅作人工 watchlist 过滤。")
    json.dump(out, open("data_cache/p0_2_accel.json", "w"), indent=2, default=str)
    print("已保存 data_cache/p0_2_accel.json")


if __name__ == "__main__":
    main()
