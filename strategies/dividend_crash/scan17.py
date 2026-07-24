"""
定向扫描：把 ② 质量加权 lev1.5 (全量 CAGR 14.42%) 推到 >=17%。

扫描维度（在 RECOMMENDED 基础上，use_quality=True, weight=quality, PB<=2/FCF>=1/ROE>=8%, lev1.5）：
  leverage : {1.5, 1.8, 2.0, 2.2}       # 主导 CAGR 的杠杆杆
  weight   : {quality, yieldq}          # 质量加权 vs 股息率×质量
  gate     : hard(PB2/FCF1/ROE8) / soft(PB3/FCF0.5/ROE0)   # 软化质量门
  top_n    : {30, 50}                   # 篮子容量

同时打印 entry_dd=0.55 在全量沪深300 上真实触发的「股灾进场窗口」。

用法：python -m strategies.dividend_crash.scan17
"""
import sys
import os
import polars as pl
from datetime import timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from strategies.dividend_crash import data as D
from strategies.dividend_crash import signals as S
from strategies.dividend_crash.backtest import Params, run_backtest

RECOMMENDED = dict(entry_dd=0.55, exit_dd=None, min_years=2, min_yield=0.04,
                   top_n=30, rebalance_years=1, reinvest=True, weight="equal",
                   leverage=1.5)


def print_crash_windows(idx, entry_dd=0.55):
    sig = S.crash_signal(idx, entry_dd, 252, 0.05)
    dates = sig["date"].to_list()
    flags = sig["in_crash"].to_list()
    # 找连续 in_crash 区间的起点
    windows = []
    in_win = False
    for d, f in zip(dates, flags):
        if f and not in_win:
            windows.append(d)
            in_win = True
        elif not f:
            in_win = False
    print(f"\n[股灾进场窗口 entry_dd={entry_dd}] 共 {len(windows)} 段起点:")
    for w in windows:
        print("   ", w)


def main():
    print("加载指数(沪深300) + 全量分红表...")
    idx = D.fetch_index("sh000300")
    div = D.load_dividend_table()
    print(f"  分红 {div.height} 条 / {div['symbol'].n_unique()} 只")

    print_crash_windows(idx, 0.55)

    hard = dict(max_pb=2.0, min_fcf_cov=1.0, min_roe=0.08)
    soft = dict(max_pb=3.0, min_fcf_cov=0.5, min_roe=0.0)

    combos = []
    for lev in (1.5, 1.8, 2.0, 2.2):
        for weight in ("quality", "yieldq"):
            for gname, g in (("hard", hard), ("soft", soft)):
                for top_n in (30, 50):
                    combos.append((lev, weight, gname, g, top_n))

    rows = []
    for lev, weight, gname, g, top_n in combos:
        p = Params(**{**RECOMMENDED, "use_quality": True, "weight": weight,
                      "leverage": lev, "top_n": top_n,
                      "max_pb": g["max_pb"], "min_fcf_cov": g["min_fcf_cov"],
                      "min_roe": g["min_roe"]})
        r = run_backtest(p, div, idx)
        rows.append({
            "lev": lev, "weight": weight, "gate": gname, "top_n": top_n,
            "CAGR": r["cagr"], "tot_ret": r["total_ret"], "max_dd": r["max_dd"],
            "sharpe": r["sharpe"], "div": r["div_income"], "buys": r["n_buys"],
        })
        print(f"  done lev={lev} w={weight} gate={gname} n={top_n} -> "
              f"CAGR={r['cagr']:.4f} DD={r['max_dd']:.3f} Sharpe={r['sharpe']}")

    rows.sort(key=lambda x: (x["CAGR"] if x["CAGR"] is not None else -9), reverse=True)
    print(f"\n{'lev':>5} {'weight':>8} {'gate':>5} {'top_n':>6} {'CAGR':>8} {'totRet':>8} {'maxDD':>7} {'Sharpe':>7} {'div':>12} {'buys':>5}  >=17%?")
    for x in rows:
        hit = "★" if (x["CAGR"] or 0) >= 0.17 else ""
        print(f"{x['lev']:>5.1f} {x['weight']:>8} {x['gate']:>5} {x['top_n']:>6} "
              f"{x['CAGR']:>8.4f} {x['tot_ret']:>8.3f} {x['max_dd']:>7.3f} "
              f"{x['sharpe']:>7.3f} {x['div']:>12.0f} {x['buys']:>5}  {hit}")
    best = rows[0]
    print(f"\n最佳: lev={best['lev']} weight={best['weight']} gate={best['gate']} "
          f"top_n={best['top_n']} -> CAGR={best['CAGR']} maxDD={best['max_dd']} Sharpe={best['sharpe']}")


if __name__ == "__main__":
    main()
