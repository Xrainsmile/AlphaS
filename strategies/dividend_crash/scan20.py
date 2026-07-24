"""
扫描「再投资效率 / 持有结构」维度（不加杠杆 leverage=1.0），目标逼近 20% 且控回撤。

固定无杠杆：leverage=1.0, entry_dd=0.55, exit_dd=None(永久持有),
min_years=2, min_yield=0.04, min_price=2.0, fin_rate=0.045(无杠杆下不影响)。

变动维度（共 4×2×4×3 = 96 组）：
  rebalance_years : {1, 2, 3, None}        # 再平衡频率（影响 DRIP 再投效率 + 卖出缴税损耗）
  reinvest        : {True, False}          # 红利再投（DRIP 命门）
  weight          : {equal, yield, quality, yieldq}   # 配权结构
  gate            : hard(PB2/FCF1/ROE8) / soft(PB3/FCF0.5/ROE0) / none(质量关) / soft2(PB3/FCF0.5/ROE0但use_quality=False=不过门仅打分)  # 质量门
  top_n           : {20, 30, 50}           # 篮子容量

注：none 模式 = use_quality=False（不门、不打分，纯股息率选股）。

用法：python -m strategies.dividend_crash.scan20
"""
import sys
import os
import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from strategies.dividend_crash import data as D
from strategies.dividend_crash import signals as S
from strategies.dividend_crash.backtest import Params, run_backtest

BASE = dict(entry_dd=0.55, exit_dd=None, min_years=2, min_yield=0.04,
            min_price=2.0, rebalance_years=1, reinvest=True, weight="equal",
            leverage=1.0, use_quality=False)


def print_crash_windows(idx, entry_dd=0.55):
    sig = S.crash_signal(idx, entry_dd, 252, 0.05)
    dates = sig["date"].to_list()
    flags = sig["in_crash"].to_list()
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


# gate 配置：(use_quality, max_pb, min_fcf_cov, min_roe)
GATES = {
    "none": dict(use_quality=False, max_pb=2.0, min_fcf_cov=1.0, min_roe=0.0),
    "hard": dict(use_quality=True,  max_pb=2.0, min_fcf_cov=1.0, min_roe=0.08),
    "soft": dict(use_quality=True,  max_pb=3.0, min_fcf_cov=0.5, min_roe=0.0),
}


def main():
    print("加载指数(沪深300) + 全量分红表...")
    idx = D.fetch_index("sh000300")
    div = D.load_dividend_table()
    print(f"  分红 {div.height} 条 / {div['symbol'].n_unique()} 只")

    print_crash_windows(idx, 0.55)

    rows = []
    groups = []
    for rb in (1, 2, 3, None):
        for ri in (True, False):
            for w in ("equal", "yield", "quality", "yieldq"):
                for gname, g in GATES.items():
                    for tn in (20, 30, 50):
                        groups.append((rb, ri, w, gname, g, tn))

    total = len(groups)
    print(f"共 {total} 组，开始扫描（无杠杆）...")
    done = 0
    for rb, ri, w, gname, g, tn in groups:
        p = Params(**{**BASE, "rebalance_years": rb, "reinvest": ri,
                      "weight": w, "top_n": tn,
                      "use_quality": g["use_quality"], "max_pb": g["max_pb"],
                      "min_fcf_cov": g["min_fcf_cov"], "min_roe": g["min_roe"]})
        r = run_backtest(p, div, idx)
        rows.append({
            "rb": ("N" if rb is None else rb), "reinvest": "DRIP" if ri else "cash",
            "weight": w, "gate": gname, "top_n": tn,
            "CAGR": r["cagr"], "tot_ret": r["total_ret"], "max_dd": r["max_dd"],
            "sharpe": r["sharpe"], "div": r["div_income"], "buys": r["n_buys"],
        })
        done += 1
        print(f"  [{done}/{total}] rb={rows[-1]['rb']} {rows[-1]['reinvest']} w={w} "
              f"gate={gname} n={tn} -> CAGR={r['cagr']:.4f} DD={r['max_dd']:.3f} "
              f"Sharpe={r['sharpe']}")

    rows.sort(key=lambda x: (x["CAGR"] if x["CAGR"] is not None else -9), reverse=True)
    print(f"\n{'rb':>3} {'reinv':>5} {'weight':>8} {'gate':>5} {'n':>3} "
          f"{'CAGR':>8} {'totRet':>8} {'maxDD':>7} {'Sharpe':>7} {'div':>12}  >=17%?")
    for x in rows:
        hit = "★" if (x["CAGR"] or 0) >= 0.17 else ""
        print(f"{str(x['rb']):>3} {x['reinvest']:>5} {x['weight']:>8} {x['gate']:>5} "
              f"{x['top_n']:>3} {x['CAGR']:>8.4f} {x['tot_ret']:>8.3f} {x['max_dd']:>7.3f} "
              f"{x['sharpe']:>7.3f} {x['div']:>12.0f}  {hit}")
    best = rows[0]
    print(f"\n最佳: rb={best['rb']} reinvest={best['reinvest']} weight={best['weight']} "
          f"gate={best['gate']} top_n={best['top_n']} -> "
          f"CAGR={best['CAGR']} maxDD={best['max_dd']} Sharpe={best['sharpe']}")


if __name__ == "__main__":
    main()
