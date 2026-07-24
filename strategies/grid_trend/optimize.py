"""参数扫描：在 pilot 宇宙上寻优网格参数，输出 CAGR / 回撤排名。

python -m strategies.grid_trend.optimize [--start 2005-01-01] [--topn 40]
"""
from __future__ import annotations
import argparse

import polars as pl

from . import data as D
from .backtest import GridParams, run, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--topn", type=int, default=40)
    ap.add_argument("--equity", type=float, default=1_000_000.0)
    args = ap.parse_args()

    print("[optimize] 加载面板 + 均线 ...")
    df = D.load_panel(args.start)
    df = D.add_mas(df)  # 一次性算好所有窗口均线，regime 后续按需重算（廉价）
    symbols = D.liquid_universe(df, top_n=args.topn, min_bars=1200)
    print(f"[optimize] pilot 宇宙 {len(symbols)} 只")

    grid_pcts = [0.03, 0.04, 0.05, 0.06, 0.08]
    ma_longs = [60, 120, 250]
    n_lines_list = [4, 6, 8]
    sell_caps = [4, 6, 8, 999]   # 999 = 只买不卖（让利润奔跑）
    slope_threshs = [0.0, 0.01]

    rows = []
    for ma_long in ma_longs:
        for slope in slope_threshs:
            reg = D.add_regime(df, ma_long=ma_long, slope_thresh=slope)
            parts = reg.partition_by("symbol", as_dict=True, maintain_order=False)
            parts = {k[0] if isinstance(k, tuple) else k: v for k, v in parts.items()}
            master = reg["date"].unique().sort().to_numpy()
            for g in grid_pcts:
                for nl in n_lines_list:
                    for sc in sell_caps:
                        P = GridParams(grid_pct=g, n_lines=nl, sell_cap_lines=sc,
                                       max_tranches=nl, ma_long=ma_long, slope_thresh=slope)
                        _, eq, _ = run(reg, symbols, P, total_equity=args.equity, parts=parts)
                        m = metrics(master, eq)
                        rows.append((m["cagr"], m["max_drawdown"], m["total_return"],
                                     g, nl, sc, ma_long, slope))

    rows.sort(key=lambda r: r[0], reverse=True)
    print(f"{'CAGR%':>8} {'MaxDD%':>8} {'TotRet%':>8} {'grid%':>7} {'nln':>4} {'sell':>5} {'maL':>5} {'slp':>6}")
    for cagr, mdd, tr, g, nl, sc, ml, sl in rows[:15]:
        scs = "HOLD" if sc >= 999 else str(sc)
        print(f"{cagr*100:8.2f} {mdd*100:8.2f} {tr*100:8.2f} {g*100:7.1f} {nl:4d} {scs:>5} {ml:5d} {sl:6.3f}")


if __name__ == "__main__":
    main()
