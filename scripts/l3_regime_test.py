"""Regime 能否救 A 股动量 · 多条件市场闸门(wiki market-gate v3) 实验
==============================================================
修复旧版硬伤：regime_up = close > 250MA 是单条件、极滞后，且非 Minervini 市场闸门，
导致"没救回来"无法构成结论（可能只是 gate 太烂）。

新 regime 定义（实验版 · binary · 多条件）：
  C1: idx.close > idx.ma50
  C2: idx.ma50 斜率向上 (ma50 - ma50.shift(20) > 0)
  C3(宽度, 数据可得时加): 当日站上自身 50MA 的个股比例 > 50% (全A股宽度代理)
  regime_up = C1 & C2 (& C3)
指数：沪深300 sh000300(系统性风险代表性优于上证, 作主); 上证 sh000001(敏感性对照)。

实验 3 对照组（同 panel 同参数）：
  baseline : entry_signal                      已知负, 作基准
  A        : entry_signal & regime_up          纯 regime 增益
  B        : entry_signal & regime_up & (rs_pct>=0.80)   regime + RS 联合
"""
import os, sys, time
import polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P
import sepa.data as data, sepa.engine as engine
from scripts.l3_fullmarket import build_panel


def make_regime(idx_sym: str, warmup: str = "20100101") -> pl.DataFrame:
    """对给定指数构建多条件 regime（指数 fqt=0，不复权）。"""
    idx = data.fetch_daily(idx_sym, beg=warmup, end="20500101", fqt=0)
    idx = idx.sort("date")
    idx = idx.with_columns(pl.col("close").rolling_mean(50).alias("ma50"))
    idx = idx.with_columns(
        (pl.col("close") > pl.col("ma50")).alias("c1"),
        ((pl.col("ma50") - pl.col("ma50").shift(20)) > 0).alias("c2"),
    )
    idx = idx.with_columns((pl.col("c1") & pl.col("c2")).alias("regime_c12"))
    return idx.select(["date", "close", "ma50", "c1", "c2", "regime_c12"])


def breadth_from_panel(panel: pl.DataFrame) -> pl.DataFrame:
    """全A股宽度代理：每日站上自身 50MA 的个股比例 -> [date, breadth]。"""
    b = panel.with_columns((pl.col("close") > pl.col("ema50")).alias("abv50"))
    return b.group_by("date").agg(pl.col("abv50").mean().alias("breadth"))


def build(panel_start: str = "2017-01-01"):
    t0 = time.time()
    idx300 = make_regime("sh000300")
    idx_sz = make_regime("sh000001")
    print(f"[regime] 沪深300 C1&C2 占比 {idx300['regime_c12'].mean()*100:.1f}% | "
          f"上证 C1&C2 占比 {idx_sz['regime_c12'].mean()*100:.1f}%")

    active = [s for s in data.fetch_all_symbols() if s.startswith(("sh", "sz"))]
    dl = data.fetch_delisted_symbols()
    delisted = [s for s in dl["symbol"].to_list() if s.startswith(("sh", "sz"))]
    syms = sorted(set(active + delisted))
    print(f"[panel] 全市场(sh/sz): {len(syms)} 只")
    panel = build_panel(syms).sort(["symbol", "date"])

    # RS 分位（250d 收益截面，与原脚本一致）
    panel = panel.with_columns(
        (pl.col("close") / pl.col("close").shift(250).over("symbol") - 1).alias("ret_250d"))
    panel = panel.with_columns(
        (pl.col("ret_250d").rank("ordinal").over("date") / pl.col("ret_250d").count().over("date"))
        .alias("rs_pct"))

    # 宽度 C3
    br = breadth_from_panel(panel)

    # join 沪深300 / 上证 regime + 宽度
    panel = panel.join(idx300.select(["date", "regime_c12"]).rename({"regime_c12": "r300_c12"}),
                       on="date", how="left")
    panel = panel.join(idx_sz.select(["date", "regime_c12"]).rename({"regime_c12": "rsz_c12"}),
                       on="date", how="left")
    panel = panel.join(br, on="date", how="left")
    panel = panel.with_columns(
        (pl.col("r300_c12") & (pl.col("breadth") > 0.5)).alias("r300_c123"))

    # 信号列（3 对照组 + 上证敏感性 + C3 对照）
    panel = panel.with_columns(
        (pl.col("entry_signal") & pl.col("r300_c12")).alias("A_c12"),
        (pl.col("entry_signal") & pl.col("r300_c123")).alias("A_c123"),
        (pl.col("entry_signal") & pl.col("r300_c12") & (pl.col("rs_pct") >= 0.80)).alias("B_c12"),
        (pl.col("entry_signal") & pl.col("r300_c123") & (pl.col("rs_pct") >= 0.80)).alias("B_c123"),
        (pl.col("entry_signal") & pl.col("rsz_c12")).alias("A_sz"),
        (pl.col("entry_signal") & pl.col("rsz_c12") & (pl.col("rs_pct") >= 0.80)).alias("B_sz"),
    )
    print(f"[build] 完成 ({time.time()-t0:.0f}s), 面板 {panel.height} 行")
    return panel, idx300, idx_sz, br


def run(panel: pl.DataFrame, col: str):
    """同参数（与 3 对照组完全一致），仅信号列不同。"""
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
    panel, idx300, idx_sz, br = build()

    print("\n=== Regime 定义占比 (沪深300 sh000300, fqt=0) ===")
    print("  C1 (close>ma50)      : %.1f%%" % (idx300["c1"].mean() * 100))
    print("  C2 (ma50斜率up)      : %.1f%%" % (idx300["c2"].mean() * 100))
    print("  C1&C2                : %.1f%%" % (idx300["regime_c12"].mean() * 100))
    print("  宽度>50%% 日占比       : %.1f%%" % ((br["breadth"] > 0.5).mean() * 100))
    print("  C1&C2&宽度(r300_c123) : %.1f%%" % (panel["r300_c123"].mean() * 100))
    print("  对照 上证 C1&C2       : %.1f%%" % (idx_sz["regime_c12"].mean() * 100))

    print("\n=== 实验 (同 panel 同参数) ===")
    print("-- baseline: entry_signal (已知负, 基准) --")
    show("baseline", run(panel, "entry_signal"))
    print("-- A: entry & regime_up (纯 regime 增益) --")
    show("A_c12 (C1&C2)", run(panel, "A_c12"))
    show("A_c123 (+宽度)", run(panel, "A_c123"))
    print("-- B: entry & regime_up & rs>=0.80 (regime+RS 联合) --")
    show("B_c12 (C1&C2)", run(panel, "B_c12"))
    show("B_c123 (+宽度)", run(panel, "B_c123"))

    print("\n=== 敏感性: 上证 sh000001 regime ===")
    show("A_sz", run(panel, "A_sz"))
    show("B_sz", run(panel, "B_sz"))

    print("\n总耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
