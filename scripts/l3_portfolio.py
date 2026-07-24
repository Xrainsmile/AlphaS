"""L3 组合回测 v2 · 共享资金池并发建仓（解决 item①「绝对收益≈0」失真）
========================================================================
旧 L3（l3_backtest.py）是「每只独立子账户等权平均」→ 114/115 账户空跑，把 99 笔
真实交易的收益稀释成≈0。本脚本用共享资金池 + 并发建仓 + 仓位上限重建组合回测，
并扫描：① 入场放松（P0-4 派发抑制阈值 3/4/5 → 信号量 vs 收益）；② 移动止损(让利奔跑)。

复用：115 只宽基宇宙 + 东方财富全历史 + 现有信号(entry_signal=闸门&VCP突破)。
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
        "dist_days_in_10", "entry_signal"]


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


def run_cfg(panel, dist_th, max_pos, trail):
    P.dist_suppress_thresh = dist_th
    P.trail_stop_pct = 0.15 if trail else 0.0
    t, eq, npos = engine.run_portfolio(
        panel, init_equity=1_000_000.0, params=P,
        signal_col="entry_signal", max_positions=max_pos, use_trail=trail)
    return engine.summarize_portfolio(t, eq, 1_000_000.0, npos), t


def main():
    syms = fetch_universe()
    print(f"宇宙: {len(syms)} 只")
    t0 = time.time()
    panel = build_panel(syms)
    print(f"面板 {panel.height} 行 ({time.time()-t0:.0f}s)")

    # 旧 L3 基准
    try:
        old = json.load(open("data_cache/l3_backtest.json"))
        old_ret = old.get("full_signal_ret")
        print(f"\n[基准] 旧 L3(独立子账户平均) 全样本策略净收益 = {old_ret*100:+.2f}%  "
              f"(被空跑账户稀释，参考价值有限)")
    except Exception:
        old_ret = None

    print("\n=== 组合回测 v2（共享资金池，含 T+1/涨跌停/停牌/成本+滑点）===")
    print(f"{'dist':>5}{'maxpos':>7}{'trail':>6}{'总收益':>9}{'最大回撤':>9}"
          f"{'笔数':>6}{'胜率':>7}{'盈亏比':>7}{'均仓':>6}{'持仓占比':>9}")
    results = []
    for dist_th in [3, 4, 5]:
        for max_pos in [5, 10, 20]:
            for trail in [False, True]:
                s, _ = run_cfg(panel, dist_th, max_pos, trail)
                tag = f"trail{int(trail)}"
                print(f"{dist_th:>5}{max_pos:>7}{tag:>6}"
                      f"{s['total_ret']*100:>+9.2f}{s['max_dd']*100:>9.1f}"
                      f"{s['n_trades']:>6}{str(s['win_rate']):>7}{str(s['payoff']):>7}"
                      f"{s['avg_concurrent']:>6}{s['pct_invested']*100:>8.1f}%")
                results.append({"dist": dist_th, "maxpos": max_pos, "trail": trail, **s})

    # 选基准配置：dist=4（正式规则）、maxpos=10、trail=False，并看 trail 增益
    base = next(r for r in results if r["dist"] == 4 and r["maxpos"] == 10 and not r["trail"])
    base_tr = next(r for r in results if r["dist"] == 4 and r["maxpos"] == 10 and r["trail"])
    print("\n判读：")
    print(f"  组合 v2 基准(dist=4,maxpos=10): 总收益 {base['total_ret']*100:+.2f}%, "
          f"回撤 {base['max_dd']*100:.1f}%, 笔数 {base['n_trades']}, 持仓占比 {base['pct_invested']*100:.1f}%")
    print(f"  +移动止损(dist=4,maxpos=10,trail): 总收益 {base_tr['total_ret']*100:+.2f}%, "
          f"回撤 {base_tr['max_dd']*100:.1f}%  → 让利奔跑对收益/回撤的影响")
    print(f"  入场放松(dist=3 vs 5): 信号量与持仓占比上升，观察收益是否同步上升(或过度交易拖累)")
    if old_ret is not None:
        print(f"  对比旧 L3 平均法 {old_ret*100:+.2f}%：v2 才是资金真实占用下的可落地产出")

    json.dump(results, open("data_cache/l3_portfolio.json", "w"), indent=2, default=str)
    print("\n已保存 data_cache/l3_portfolio.json")


if __name__ == "__main__":
    main()
