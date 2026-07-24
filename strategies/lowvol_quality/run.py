"""CLI：python -m strategies.lowvol_quality.run [pilot|full]

pilot: 流动性前 ~120 只（基本面抓取量可控，首跑较慢但会缓存）
full : 更宽宇宙（更慢）
"""
from __future__ import annotations
import argparse

import polars as pl

from . import data as D
from .backtest import LVQParams, run, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="pilot", choices=["pilot", "full"])
    ap.add_argument("--start", default="2009-01-01")
    ap.add_argument("--topn", type=int, default=120)
    ap.add_argument("--n-hold", type=int, default=25)
    ap.add_argument("--industry-cap", type=float, default=0.30)
    ap.add_argument("--equity", type=float, default=1_000_000.0)
    args = ap.parse_args()

    print(f"[lowvol_quality] 加载面板 {args.start} ~ now ...")
    panel = D.load_panel(args.start)
    panel = D.add_lowvol(panel)

    # ① point-in-time 宇宙：每个季末月按截至当日滚动流动性选 top_n（消除生存偏差）
    rebal = D.rebalance_dates(panel, (3, 6, 9, 12))
    pit = D.pit_liquid_universe(panel, rebal, top_n=args.topn)
    all_syms = sorted({s for v in pit.values() for s in v})
    print(f"[lowvol_quality] PIT 宇宙（去重）{len(all_syms)} 只；抓取/加载基本面(缓存) ...")
    fund = D.build_fundamentals(all_syms, workers=12)
    print(f"[lowvol_quality] 获得基本面 {len(fund)} 只")
    industry_map = D.load_industry_map()
    if not industry_map:
        print("[lowvol_quality] 行业映射不可用 -> 暂不设行业上限（industry_cap=1.0）")
        args.industry_cap = 1.0
    dps = D.load_dividend_dps()
    print(f"[lowvol_quality] 行业映射 {len(industry_map)} 只, 分红 {len(dps)} 只")

    P = LVQParams(n_hold=args.n_hold, industry_cap=args.industry_cap, total_equity=args.equity)
    master, eq, stats = run(panel, pit, fund, dps, industry_map, P)
    m = metrics(master, eq)
    print("=" * 52)
    print(f"  模式        : {args.mode} (PIT宇宙 {len(all_syms)} 只)")
    print(f"  持有数      : {stats['last_holdings']} (均值 {stats['avg_holdings']:.1f})")
    print(f"  总成交笔数  : {stats['trades']}")
    print(f"  区间        : {str(master[0])[:10]} ~ {str(master[-1])[:10]} ({m['years']:.1f}年)")
    print(f"  总收益率    : {m['total_return']*100:6.2f}%")
    print(f"  年化(CAGR)  : {m['cagr']*100:6.2f}%")
    print(f"  最大回撤    : {m['max_drawdown']*100:6.2f}%")
    print("=" * 52)


if __name__ == "__main__":
    main()
