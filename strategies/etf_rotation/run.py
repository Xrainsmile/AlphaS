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
from datetime import date
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))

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


def cmd_benchmark():
    """统一基准对比：策略净值 vs 全收益基准（接入 common/benchmark.py）。

    基准优先级：① 东财全收益指数（沪深300全收益，带名称校验）→ ② 回退到
    沪深300ETF(510300, 新浪源含分红≈总收益) 作为全收益口径代理（离线可用）。
    任一基准缺失则跳过对比、仅报策略自身指标。
    """
    from benchmark import benchmark_metrics, format_report  # noqa: E402
    import akshare as ak

    print("[benchmark] 加载缓存序列并回测...")
    series = D.load_all()
    res = run_backtest(series, Params(start="2012-01-01", end="2026-07-23"))
    _print(res)

    # 策略日收益 + 净值 + 日期
    s_ret = pl.Series("s", res["daily_ret"])
    s_eq = pl.Series("e", [e for _, e in res["equity_curve"]])
    s_dt = pl.Series("d", [date.fromisoformat(d) if isinstance(d, str) else d
                           for d in res["dates"]])

    # ---- 取基准序列 ----
    bench_ret = None
    bench_name = None
    try:
        from benchmark import fetch_total_return_index
        df = fetch_total_return_index("csi300_tr", beg="20100101", end="20260101")
        df = df.filter(pl.col("date") >= pl.lit(res["start"]).str.strptime(pl.Date, "%Y-%m-%d"))
        valid = df["close"].shift(1).is_not_null()
        ret = (df["close"] / df["close"].shift(1) - 1.0).filter(valid)
        dates = df["date"].filter(valid)
        bench_ret, bench_name = ret, "沪深300全收益(东财)"
    except Exception as e:
        print(f"  [基准] 东财全收益不可用（{str(e)[:50]}），回退到 510300 ETF 代理...")
    if bench_ret is None:
        try:
            pdf = ak.fund_etf_hist_sina(symbol="sh510300")
            df = pl.from_pandas(pdf)
            if df["date"].dtype == pl.String:
                df = df.with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"))
            df = df.sort("date").filter(
                pl.col("date") >= pl.lit(res["start"]).str.strptime(pl.Date, "%Y-%m-%d"))
            valid = df["close"].shift(1).is_not_null()
            ret = (df["close"] / df["close"].shift(1) - 1.0).filter(valid)
            dates = df["date"].filter(valid)
            bench_ret, bench_name = ret, "沪深300ETF(510300,含分红≈总收益)"
        except Exception as e:
            print(f"  [基准] 代理基准也失败：{e}")
    if bench_ret is None:
        print("  [基准] 无可用基准，跳过对比。")
        return

    # 对齐到策略交易日历（inner join by date）
    # 注意：daily_ret 比 dates 少 1 行（首日无收益）；用 dates[1:] 与 daily_ret 对齐
    s_dt1 = s_dt.slice(1)
    s_eq1 = s_eq.slice(1)
    bench_df = pl.DataFrame({"date": dates, "b": bench_ret}).sort("date")
    strat_df = pl.DataFrame({"date": s_dt1, "s": s_ret, "e": s_eq1}).sort("date")
    j = strat_df.join(bench_df, on="date", how="inner")
    if j.height < 2:
        print("  [基准] 对齐后样本不足，跳过。")
        return
    r = benchmark_metrics(
        strat_ret=j["s"], bench_ret=j["b"],
        strat_equity=j["e"].cast(pl.Float64), dates=j["date"])
    print("\n" + format_report(r, bench_name))
    print(f"\n  对齐样本: {j.height} 交易日 ({j['date'][0]} ~ {j['date'][-1]})")


def cmd_walkforward():
    """walk-forward 样本外验证（无偷窥）：训练窗复核参数 + OOS 窗固定参数累积。"""
    from .walk_forward import run_walk_forward, format_wf  # noqa: E402
    print("[walkforward] 加载缓存序列...")
    series = D.load_all()
    res = run_walk_forward(series, overall_start="2012-01-01", overall_end="2026-07-23")
    print("\n" + format_wf(res))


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
     "benchmark": cmd_benchmark, "walkforward": cmd_walkforward,
     "smoke": cmd_smoke}.get(cmd, cmd_backtest)()
