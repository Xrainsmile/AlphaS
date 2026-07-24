"""SEPA 实证 · 逆势买点(SEPA 自有, 非通用量化) 全市场回测
==============================================================
战略：忠于 SEPA 做实证（用户 2026-07-20 决策）。不再转通用均值回归。
SEPA 不止"买突破"，Minervini 也教逆势买点：
  · 网球回弹(P1-2)：强股(趋势闸门过)回踩 EMA20 不破、量缩、快速收回 → 买弱不买强股里的弱
  · shakeout / spring：强股于低量下探创新低(洗盘)后回收 → 买震仓低点
这些都建立在 stage2_hard_pass(强股) 之上，是"买强股里的弱"，属 SEPA，非通用均值回归。

方法：与突破证伪完全相同的引擎/参数/全市场面板(含退市)，仅替换入场信号，苹果对苹果。
"""
import os, sys, time
import polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P
import sepa.data as data, sepa.engine as engine
from scripts.l3_fullmarket import build_panel


def build():
    t0 = time.time()
    active = [s for s in data.fetch_all_symbols() if s.startswith(("sh", "sz"))]
    dl = data.fetch_delisted_symbols()
    delisted = [s for s in dl["symbol"].to_list() if s.startswith(("sh", "sz"))]
    syms = sorted(set(active + delisted))
    print(f"[panel] 全市场(sh/sz): {len(syms)} 只")
    panel = build_panel(syms).sort(["symbol", "date"])

    # shakeout / spring：20日新低 + 低量(量<0.7*20日均量) + 回收(收盘>开盘且未收在最低)
    vol_ma20 = pl.col("volume").rolling_mean(20)
    new_low = pl.col("low") <= pl.col("low").rolling_min(20).shift(1)
    spring = (new_low & (pl.col("volume") < 0.7 * vol_ma20)
              & (pl.col("close") > pl.col("low")) & (pl.col("close") >= pl.col("open")))

    panel = panel.with_columns(spring.alias("spring"))
    # SEPA 逆势买点必须建立在强股(趋势闸门过)之上
    panel = panel.with_columns(
        (pl.col("stage2_hard_pass") & pl.col("tennis_pullback")).alias("tennis_sepa"),
        (pl.col("stage2_hard_pass") & pl.col("spring")).alias("spring_sepa"),
    )
    print(f"[build] {panel.height} 行 ({time.time()-t0:.0f}s)")
    return panel


def run(panel: pl.DataFrame, col: str):
    """与突破证伪完全相同的参数（use_pyramid=False, pivot止损, 保本, trail0.15, time_stop）。"""
    P.dist_suppress_thresh = 4
    P.stop_mode = "pivot"; P.pivot_stop_buffer = 0.02
    P.use_breakeven = True; P.be_activate_pct = 0.05; P.be_stop_buffer = 0.005
    P.trail_stop_pct = 0.15; P.time_stop_days = 5; P.time_stop_min_move = 0.02
    P.use_pyramid = False
    t, eq, npos = engine.run_portfolio(panel, 1_000_000.0, P, col, 10, use_trail=True)
    return engine.summarize_portfolio(t, eq, 1_000_000.0, npos)


def show(col: str, s: dict):
    print("%-16s ret %+7.2f%%  dd %5.1f%%  win %3.0f%%  payoff %5.2f  n %4d  util %4.1f%%" % (
        col, s["total_ret"] * 100, s["max_dd"] * 100, s["win_rate"] * 100,
        s["payoff"], s["n_trades"], s["pct_invested"] * 100))


def main():
    t0 = time.time()
    panel = build()
    print("\n=== SEPA 逆势买点 · 全市场(同引擎/同参数/苹果对苹果) ===")
    print("-- 基准: SEPA 突破 entry_signal --")
    show("breakout", run(panel, "entry_signal"))
    print("-- 网球回弹(P1-2): 强股+回踩EMA20反弹 --")
    show("tennis_sepa", run(panel, "tennis_sepa"))
    print("-- shakeout/spring: 强股+低量创新低回收 --")
    show("spring_sepa", run(panel, "spring_sepa"))
    print("\n总耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
