"""
参数扫描：在试点蓝筹上寻找「股灾+高股息+吃股息+长期持有（不含打新）」的较优参数组合。

扫描维度：
  entry_dd : 股灾进场阈值（越深越晚进场，避免抄底在半山腰）
  exit_dd  : 复苏退出阈值；None=永久持有
  min_years: 连续分红年数质量门（早期太严会致篮子过小）
  rebal    : 年度再平衡周期；None=不换仓
  reinvest : 分红现金是否再投入

输出按 CAGR 降序，并标注最大回撤。
"""
import sys
import os
import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from strategies.dividend_crash import data as D
from strategies.dividend_crash.backtest import run_backtest, Params

PILOT_SYMS = [
    "sh601398", "sh601939", "sh601288", "sh601988", "sh601328", "sh600036",
    "sh600900", "sh600941", "sh601088", "sh601225", "sh600028", "sh601006",
    "sh601318", "sh600377", "sz000895", "sh600188", "sz000651", "sz000333",
    "sh600585", "sh601668", "sh601186", "sh601390", "sh600019", "sh600104",
]


def main():
    print("加载指数/分红...")
    idx = D.fetch_index("sh000300")
    div = pl.concat([D.fetch_dividend_one(s) for s in PILOT_SYMS], how="vertical")
    print(f"  分红 {div.height} 条 / {div['symbol'].n_unique()} 只")

    grid = []
    for entry_dd in (0.25, 0.35, 0.45):
        for exit_dd in (None, 0.10, 0.05):
            for min_years in (2, 3):
                for rebal in (None, 1):
                    grid.append(dict(entry_dd=entry_dd, exit_dd=exit_dd,
                                     min_years=min_years, rebal=rebal, reinvest=True))

    rows = []
    for g in grid:
        p = Params(entry_dd=g["entry_dd"], exit_dd=g["exit_dd"], min_years=g["min_years"],
                   rebalance_years=g["rebal"], reinvest=g["reinvest"])
        r = run_backtest(p, div, idx)
        rows.append({
            "entry_dd": g["entry_dd"], "exit_dd": g["exit_dd"], "min_years": g["min_years"],
            "rebal": g["rebal"], "CAGR": r["cagr"], "tot_ret": r["total_ret"],
            "max_dd": r["max_dd"], "div": r["div_income"],
            "buys": r["n_buys"],
        })
    rows.sort(key=lambda x: (x["CAGR"] if x["CAGR"] is not None else -9), reverse=True)
    print(f"\n{'entry':>6} {'exit':>6} {'myr':>4} {'rebal':>6} {'CAGR':>8} {'totRet':>8} {'maxDD':>7} {'div':>12} {'buys':>5}")
    for x in rows:
        print(f"{x['entry_dd']:>6.2f} {str(x['exit_dd']):>6} {x['min_years']:>4} "
              f"{str(x['rebal']):>6} {x['CAGR']:>8.4f} {x['tot_ret']:>8.3f} {x['max_dd']:>7.3f} "
              f"{x['div']:>12.0f} {x['buys']:>5}")
    best = rows[0]
    print(f"\n最佳(试点): entry_dd={best['entry_dd']} exit_dd={best['exit_dd']} "
          f"min_years={best['min_years']} rebal={best['rebal']} -> CAGR={best['CAGR']}")


if __name__ == "__main__":
    main()
