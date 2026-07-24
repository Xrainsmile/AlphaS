"""div_cycle 验证套件（#8 补齐）：红利指数全收益对比 / 全史样本外 / 去信号消融 / 多启动日。

联网后运行：
  python -m strategies.div_cycle.validate

红利指数对比依赖东财全收益 secid，需联网；secid 未校验时会主动报错（名称不含「全收益」），
届时按提示修正 strategies/common/benchmark.py 的 TR_INDEX_SECIDS 即可。
"""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import polars as pl
from strategies.div_cycle.backtest import Params, run_backtest
from strategies.div_cycle.run import _sweep_start_dates
import strategies.dividend_crash.data as D
import strategies.common.pit_universe as PIT
from strategies.common import benchmark as BM


def _bplus(inv, start=None, end=None, entry_dd=0.55):
    kw = dict(period_years=5, entry_dd=entry_dd, min_years=2, min_yield=0.025,
              max_decline=0.30, min_price=2.0, rebalance_years=1, reinvest=True,
              weight="equal", leverage=1.0, use_quality=True, max_pb=3.0,
              min_fcf_cov=0.5, min_roe=0.0, fill_next_open=True,
              force_period_liquidation=False, differential_rebalance=True,
              investable_fn=inv)
    if start:
        kw["start_date"] = start
    if end:
        kw["end_date"] = end
    return Params(**kw)


def _bench_compare(res, key):
    eq = pl.DataFrame(res["equity_curve"], schema=["date", "equity"])
    eq = eq.with_columns(pl.col("date").cast(pl.Date))
    eq = eq.with_columns((pl.col("equity") / pl.col("equity").shift(1) - 1).alias("ret"))
    bench = BM.fetch_total_return_index(key, beg="20140101", end="20260701")
    bench = bench.with_columns(pl.col("date").cast(pl.Date))
    bench = bench.with_columns((pl.col("close") / pl.col("close").shift(1) - 1).alias("bret"))
    m = eq.join(bench.select(["date", "bret", "close"]), on="date", how="inner").sort("date")
    s = m["ret"].to_series().drop_nulls()
    b = m["bret"].to_series().drop_nulls()
    eqs = m["equity"].to_series().drop_nulls()
    dt = m["date"].to_series()[1:]
    r = BM.benchmark_metrics(s, b, strat_equity=eqs, dates=dt)
    print(BM.format_report(r, key))


def main():
    idx = D.fetch_index("sh000300")
    div = D.load_dividend_table()
    try:
        u = PIT.build_default_universe(use_cache=True)
        inv = u.investable_fn
    except Exception:
        inv = None

    print("── B+ 2014-2026 与全收益基准对比 ──")
    res = run_backtest(_bplus(inv, "2014-01-02", "2026-07-01"), div, idx)
    print(f"  B+ CAGR={res['cagr']}  DD={res['max_dd']}  Sharpe={res['sharpe']}")
    print("  [secid 校验]")
    try:
        for k, m in BM.verify_tr_secids().items():
            print(f"    {k}: {m}")
    except Exception as e:
        print(f"    ! verify 失败(离线?): {e}")
    for key in ["csi300_tr", "csi_div_tr"]:
        try:
            _bench_compare(res, key)
        except Exception as e:
            print(f"  ! 基准 {key} 对比失败: {e}")

    print("\n── 全史样本外 B+ (2005-2026) ──")
    r2 = run_backtest(_bplus(inv), div, idx)
    print(f"  B+ 全史 CAGR={r2['cagr']}  DD={r2['max_dd']}  Sharpe={r2['sharpe']}")

    print("\n── 去大跌信号消融 B+_nodip (entry_dd=0.99) ──")
    r3 = run_backtest(_bplus(inv, entry_dd=0.99), div, idx)
    print(f"  B+_nodip CAGR={r3['cagr']}  DD={r3['max_dd']}  "
          f"(与全史 B+ 一致则证「大跌买」零贡献)")

    print("\n── 多启动日敏感性（固定 B+，扫 2014~2022）──")
    _sweep_start_dates(div, idx, inv)


if __name__ == "__main__":
    main()
