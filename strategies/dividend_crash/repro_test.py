"""
复现性一致性测试（P0 最高优先级）。

运行同一回测两次，断言逐日净值、每笔交易、每期持仓完全一致。
在解决「数字漂移」之前，参数排名 / 策略间比较 / 样本外复现 都不可信。

用法：
  python -m strategies.dividend_crash.repro_test
"""
import os
import sys

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from strategies.dividend_crash import data as D
from strategies.dividend_crash import backtest as B
from strategies.dividend_crash.backtest import Params
from strategies.common import benchmark as BM

PILOT_SYMS = [
    "sh601398", "sh601939", "sh601288", "sh601988", "sh601328", "sh600036",
    "sh600900", "sh600941", "sh601088", "sh601225", "sh600028", "sh601006",
    "sh601318", "sh600377", "sz000895", "sh600188", "sz000651", "sz000333",
    "sh600585", "sh601668", "sh601186", "sh601390", "sh600019", "sh600104",
]


def main():
    print("加载指数(沪深300 fqt=0)...")
    idx = D.fetch_index("sh000300")
    print("加载试点分红表...")
    div = pl.concat([D.fetch_dividend_one(s) for s in PILOT_SYMS], how="vertical")

    def run_fn():
        return B.run_backtest(Params(entry_dd=0.55, exit_dd=None, min_years=2,
                                     min_yield=0.04, top_n=30, rebalance_years=1,
                                     reinvest=True, weight="equal", leverage=1.5),
                               div, idx)

    print("复现性校验（两次运行逐日净值/交易必须一致）...")
    ok = BM.repro_check(run_fn)
    print("REPRO OK ✅" if ok else "REPRO FAILED ❌")


if __name__ == "__main__":
    main()
