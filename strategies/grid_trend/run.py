"""CLI 入口：python -m strategies.grid_trend.run pilot|full [选项]

pilot : 流动性前 top_n 只蓝筹（快，默认 40）
full  : 全市场（含退市 4500+ 只，较慢）
"""
from __future__ import annotations
import argparse
import sys

import polars as pl

from . import data as D
from .backtest import GridParams, run, metrics


def build_panel(start, end, ma_long, slope_thresh):
    df = D.load_panel(start, end)
    df = D.add_mas(df)
    df = D.add_regime(df, ma_long=ma_long, slope_thresh=slope_thresh)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "full"])
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--topn", type=int, default=40)
    ap.add_argument("--equity", type=float, default=1_000_000.0)
    ap.add_argument("--grid-pct", type=float, default=0.05)
    ap.add_argument("--n-lines", type=int, default=6)
    ap.add_argument("--sell-cap", type=int, default=6, help="涨过该档才卖在反弹；设很大=只买不卖(让利润奔跑)")
    ap.add_argument("--max-tranches", type=int, default=6)
    ap.add_argument("--ma-long", type=int, default=120)
    ap.add_argument("--slope-thresh", type=float, default=0.0)
    args = ap.parse_args()

    print(f"[grid_trend] 加载面板 {args.start} ~ {args.end or 'now'} ...")
    df = build_panel(args.start, args.end, args.ma_long, args.slope_thresh)

    if args.mode == "pilot":
        symbols = D.liquid_universe(df, top_n=args.topn, min_bars=1200)
        print(f"[grid_trend] pilot 宇宙 {len(symbols)} 只")
    else:
        symbols = df["symbol"].unique().to_list()
        print(f"[grid_trend] full 宇宙 {len(symbols)} 只")

    P = GridParams(
        grid_pct=args.grid_pct,
        n_lines=args.n_lines,
        sell_cap_lines=args.sell_cap,
        max_tranches=args.max_tranches,
        ma_long=args.ma_long,
        slope_thresh=args.slope_thresh,
    )
    master, eq, stats = run(df, symbols, P, total_equity=args.equity)
    m = metrics(master, eq)
    tot_trades = sum(s["trades"] for s in stats)
    print("=" * 52)
    print(f"  模式        : {args.mode}")
    print(f"  标的数      : {len(stats)}")
    print(f"  总成交笔数  : {tot_trades}")
    print(f"  区间        : {str(master[0])[:10]} ~ {str(master[-1])[:10]} ({m['years']:.1f}年)")
    print(f"  总收益率    : {m['total_return']*100:6.2f}%")
    print(f"  年化(CAGR)  : {m['cagr']*100:6.2f}%")
    print(f"  最大回撤    : {m['max_drawdown']*100:6.2f}%")
    print("=" * 52)
    return m


if __name__ == "__main__":
    main()
