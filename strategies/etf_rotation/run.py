"""
ETF / 指数动量轮动 —— 运行入口（数据：AKShare · 新浪源，免费、Python 直连）。

用法：
  python -m strategies.etf_rotation.run fetch       # 联网拉取 6 类资产 + 短债（新浪源，需外网）
  python -m strategies.etf_rotation.run verify      # 打印各资产行数/起止日，确认数据可用
  python -m strategies.etf_rotation.run backtest    # 用缓存数据回测（需先 fetch）
  python -m strategies.etf_rotation.run smoke       # 合成数据冒烟测试（离线校验引擎，非真实结果）

⚠️ 口径：指数走新浪「价格指数」（未含分红）；ETF 序列含分红（≈总收益）。混用对动量排名有
   轻微偏差（高股息 ETF 略占优）。fcf800(563580) 2025-07 才上市，其信号自 ~2026-01 起才有效。
   严谨全收益口径建议改用聚宽 JQData（见手册 §数据来源）。
"""
from __future__ import annotations
import os, sys
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from . import data as D
from . import signals as S
from .backtest import Params, run_backtest


def cmd_fetch():
    print("[fetch] 拉取候选资产（需联网）...")
    D.fetch_all()


def cmd_verify():
    print("[verify] 各资产数据概况（新浪源）：")
    D.verify_data()


def cmd_backtest():
    print("[backtest] 加载缓存序列...")
    series = D.load_all()
    print(f"  资产: {list(series)}")
    res = run_backtest(series, Params(start="2012-01-01", end="2026-07-23"))
    _print(res)


def cmd_smoke():
    """用合成随机游走序列离线校验引擎可跑通（非真实收益）。"""
    print("[smoke] 合成数据（仅校验引擎，非真实结果）...")
    import numpy as np
    rng = np.random.default_rng(42)
    dates = pl.date_range(date(2012, 1, 1), date(2026, 7, 23), "1d", eager=True).to_list()
    series = {}
    for k, meta in D.ASSETS.items():
        n = len(dates)
        drift = 0.0002 if meta["rankable"] else 0.00005
        shocks = rng.normal(drift, 0.012, n)
        price = [100.0]
        for s in shocks[1:]:
            price.append(price[-1] * (1 + s))
        series[k] = pl.DataFrame({"date": dates, "close": price})
    res = run_backtest(series, Params())
    _print(res)


def _print(res: dict):
    print("\n=== ETF 动量轮动 回测结果 ===")
    print(f"  区间 {res['start']} ~ {res['end']}  ({res['n_years']} 年)")
    print(f"  CAGR {res['cagr']}%   最大回撤 {res['max_dd']}%   夏普 {res['sharpe']}")
    print(f"  期末权益 {res['final_equity']:,}   总交易(替换) {res['total_trades']} 笔")
    print(f"  趋势降仓年份: {res['de_risk_years']}")
    print("  年度收益(%):")
    for y, r in res["yearly"]:
        print(f"    {y}: {r:+.1f}")
    print("  调仓日志(前 12 条):")
    for d, st, nr, w in res["trade_log"][:12]:
        print(f"    {d}  状态={st}  替换{nr}  {w}")


if __name__ == "__main__":
    from datetime import date
    cmd = sys.argv[1] if len(sys.argv) > 1 else "backtest"
    {"fetch": cmd_fetch, "verify": cmd_verify, "backtest": cmd_backtest,
     "smoke": cmd_smoke}.get(cmd, cmd_backtest)()
