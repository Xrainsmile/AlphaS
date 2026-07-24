"""
Phase 0 验证脚本
================
1) 拉取验证标的(默认贵州茅台 sh600519) 日线 + 交易日历(上证指数)
2) 跑特征层(add_all) → 打印近 30 根 + Stage2 通过率（与富途截图人工比对）
3) 跑引擎(单标的 VCP 突破策略) → 打印交易与评估指标（仅验证管线，非结论）
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import polars as pl
from config import VALIDATE_SYMBOL, VALIDATE_NAME, CALENDAR_INDEX
from sepa import data, features, engine


def main():
    print(f"[1/4] 拉取 {VALIDATE_NAME}({VALIDATE_SYMBOL}) 日线 ...")
    df = data.fetch_daily(VALIDATE_SYMBOL)  # 东方财富全历史（前复权）
    idx = data.fetch_calendar(CALENDAR_INDEX)  # 交易日历（指数全历史）
    mkt_days = data.trading_days(idx)
    df = data.add_suspension(df, mkt_days)
    print(f"      行情行数={len(df)}  市场交易日={len(mkt_days)}")

    print("[2/4] 计算特征层 ...")
    df = features.add_all(df)
    df = df.filter(pl.col("date").is_not_null())

    cols = ["date", "close", "ema10", "ema20", "ema50", "ema120",
            "ema120_slope_pct", "stage2_hard_pass", "trend_score",
            "pivot", "vcp_breakout", "dist_days_in_10", "tennis_pullback",
            "is_limit_up", "is_limit_down", "is_suspended"]
    print(f"\n[3/4] {VALIDATE_NAME} 最近 30 根特征（人工比对富途截图）：")
    with pl.Config(tbl_rows=30, tbl_cols=len(cols), float_precision=3):
        print(df.select(cols).tail(30))

    # Stage2 通过率（近 250 根）
    recent = df.tail(250)
    pass_rate = recent.filter(pl.col("stage2_hard_pass")).height / max(recent.height, 1)
    brk_n = recent.filter(pl.col("vcp_breakout")).height
    print(f"\n      近250根 Stage2 硬闸门通过率={pass_rate:.2%}  突破信号次数={brk_n}")

    print(f"\n[4/4] 引擎回测（单标的 VCP 突破，仅验证管线）...")
    trades, eq = engine.run_single(df)
    print(f"      交易次数={len(trades)}")
    for t in trades[:10]:
        print("      ", t)
    print("      评估:", engine.summarize(trades, eq))


if __name__ == "__main__":
    main()
