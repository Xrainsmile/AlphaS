"""L3 修复扫描 · item②(pivot紧止损) + item④(移动止损标定)
=========================================================
假设：策略绝对负期望的根因是「离场太宽 + 盈利跑不掉」。在风险定仓下：
  - pivot 紧止损（跌破枢轴即失效）→ 放大盈利仓位股数 → 提盈亏比（item②）
  - 移动止损（让利润奔跑）→ 提盈亏比（item④）
扫描 stop_mode × pivot_buffer × trail%，用共享资金池找最优期望配置。
（注：全样本扫描属 in-sample，最终需 OOS 确认；本报告标注候选。）
"""
import json
import os
import sys
import time
from pathlib import Path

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
    return pl.concat(frames, how="vertical")


def main():
    syms = fetch_universe()
    print(f"宇宙: {len(syms)} 只")
    t0 = time.time()
    panel = build_panel(syms)
    print(f"面板 {panel.height} 行 ({time.time()-t0:.0f}s)")

    P.dist_suppress_thresh = 4  # 正式规则
    rows = []
    print(f"\n{'stop_mode':>9}{'buf':>6}{'trail%':>7}{'总收益':>9}{'回撤':>8}"
          f"{'笔数':>6}{'胜率':>7}{'盈亏比':>7}")
    for mode in ["pct", "pivot"]:
        for buf in ([0.0] if mode == "pct" else [0.02, 0.05]):
            for trail in [0.0, 0.10, 0.15, 0.20]:
                P.stop_mode = mode
                P.pivot_stop_buffer = buf
                P.trail_stop_pct = trail
                t, eq, npos = engine.run_portfolio(
                    panel, init_equity=1_000_000.0, params=P,
                    signal_col="entry_signal", max_positions=10, use_trail=(trail > 0))
                s = engine.summarize_portfolio(t, eq, 1_000_000.0, npos)
                tag = f"{mode}{int(buf*100) if buf else 0}"
                print(f"{tag:>9}{buf:>6}{trail*100:>6.0f}{s['total_ret']*100:>+9.2f}"
                      f"{s['max_dd']*100:>8.1f}{s['n_trades']:>6}{str(s['win_rate']):>7}"
                      f"{str(s['payoff']):>7}")
                rows.append({"stop_mode": mode, "pivot_buf": buf, "trail": trail, **s})

    best = max(rows, key=lambda r: r["total_ret"])
    print(f"\n最优(in-sample): stop_mode={best['stop_mode']} buf={best['pivot_buf']} "
          f"trail={best['trail']*100:.0f}% → 总收益 {best['total_ret']*100:+.2f}%, "
          f"回撤 {best['max_dd']*100:.1f}%, 盈亏比 {best['payoff']}")
    print("⚠️ 全样本扫描属 in-sample，候选需 OOS 确认（下一步 walk-forward 标定）。")

    json.dump(rows, open("data_cache/l3_fix.json", "w"), indent=2, default=str)
    print("已保存 data_cache/l3_fix.json")


if __name__ == "__main__":
    main()
