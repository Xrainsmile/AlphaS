"""
P3 组合层编排：把你提出的「核心-卫星」组合做真实回测。

袖口数据（均为离线可得）：
  - 沪深300(新浪)        → 中证A500 ETF 代理（宽基β，2014-2026）
  - 国债指数(新浪)       → 短债/国债 ETF 代理（2014-2026）
  - 现金(1.5%/年)        → 货基/应急仓
  - div_cycle(B)         → 主动高股息质量核心（本地缓存离线回测，真实净值）
  - 红利低波100(代理)    → 由 l5_panel+分红表构建的因子组合

说明：
  - 红利低波100 / 自由现金流 ETF 太新、东财被沙箱拦截、新浪无代码，
    故 红利低波 用因子代理构建；自由现金流 暂缺（原版 10% 权重归一化消化）。
  - 可转债双低(P2) 尚未建，改进版中其 15% 暂未计入（待建后并入）。
"""
import os
import sys
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from strategies.portfolio.engine import run_portfolio
from strategies.portfolio import sleeves as SL


def _fmt(x, d=2):
    return f"{x*100:.{d}f}%" if x == x else "n/a"


def _report(res, label):
    print(f"\n{'='*60}\n  {label}\n{'='*60}")
    print(f"  窗口 {res.dates[0]} ~ {res.dates[-1]}  ({len(res.dates)} 交易日, "
          f"再平衡 {len(res.rebalance_dates)} 次)")
    print(f"  CAGR        : {_fmt(res.cagr)}")
    print(f"  最大回撤    : {_fmt(res.max_dd)}")
    print(f"  夏普        : {res.sharpe:.3f}")
    print(f"  年化波动    : {_fmt(res.ann_vol)}")
    print(f"  组合权重    : " + ", ".join(f"{k}={_fmt(v,1)}" for k, v in res.weights.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2014-03-21")
    ap.add_argument("--end", default="2026-07-22")
    args = ap.parse_args()
    START, END = args.start, args.end

    print(">> 拉取沪深300(→A500代理) 与 国债指数(→债券代理) ...", flush=True)
    s300 = SL.sina_index_sleeve("sh000300", "沪深300(A500代理)")
    bond = SL.sina_index_sleeve("sh000012", "国债指数(债券代理)")
    ref_dates = s300.dates  # 最全交易日历
    cash = SL.cash_sleeve(0.015, ref_dates)

    print(">> 构建 div_cycle(B) 主动核心（本地缓存离线回测）...", flush=True)
    divc = SL.div_cycle_sleeve(start="2013-01-01", end=END, label="B")

    print(">> 构建 红利低波100 因子代理（l5_panel+分红表）...", flush=True)
    dlvo = SL.build_dividend_lowvol(start=START, end=END, top_n=100, ref_dates=ref_dates)

    # 袖口池
    all_sleeves = [s300, bond, cash, divc, dlvo]

    # 三套组合（基线）
    combos = {
        "原版(代理) 沪深300 50 / 红利低波 20 / 国债 15 / 现金 15": {
            "沪深300(A500代理)": 50, "红利低波100(代理)": 20,
            "国债指数(债券代理)": 15, "现金(1.5%)": 15,
        },
        "改进版(建议) div_cycle 40 / 沪深300 20 / 红利低波 15 / 国债 15 / 现金 10": {
            "div_cycle(B)": 40, "沪深300(A500代理)": 20, "红利低波100(代理)": 15,
            "国债指数(债券代理)": 15, "现金(1.5%)": 10,
        },
        "纯被动基准 沪深300 80 / 国债 15 / 现金 5": {
            "沪深300(A500代理)": 80, "国债指数(债券代理)": 15, "现金(1.5%)": 5,
        },
    }

    # 权重复利扫描：目标把组合推到 12%（用户新验收线）。
    # 理论：组合 CAGR ≤ 最高袖口(div_cycle 11.22%)，故加 div_cycle 权重是主要杠杆，
    # 同时观察回撤是否可控。
    sweep = {
        "S1 全仓 div_cycle(B)": {"div_cycle(B)": 100},
        "S2 div_cycle 80 / 国债 20": {"div_cycle(B)": 80, "国债指数(债券代理)": 20},
        "S3 div_cycle 70 / 沪深300 15 / 国债 15": {
            "div_cycle(B)": 70, "沪深300(A500代理)": 15, "国债指数(债券代理)": 15},
        "S4 div_cycle 60 / 红利低波 25 / 国债 15": {
            "div_cycle(B)": 60, "红利低波100(代理)": 25, "国债指数(债券代理)": 15},
        "S5 div_cycle 75 / 沪深300 10 / 国债 10 / 现金 5": {
            "div_cycle(B)": 75, "沪深300(A500代理)": 10,
            "国债指数(债券代理)": 10, "现金(1.5%)": 5},
    }
    combos = {**combos, **sweep}

    for label, w in combos.items():
        # 仅用本组合涉及的袖口
        used = [s for s in all_sleeves if s.name in w]
        res = run_portfolio(w, used, rebalance_period=252, start=START, end=END, label=label)
        _report(res, label)


if __name__ == "__main__":
    main()
