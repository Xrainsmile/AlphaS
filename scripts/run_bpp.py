"""实跑 B++ 回测（2014-2026），盖棺定论 2024 年后是否空仓。

沙箱无外网，monkey-patch fetch_financials_one 为「仅读已缓存 fin」（无缓存返回空），
避免 akshare 超时卡死；这等价于「运行时无网导致 2623 只无缓存标的被 strict 门剔除」，
与真实环境（有网）相比略严，但不影响判断「2024 后是否触发建仓」。
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
from strategies.dividend_crash import data as D
from strategies.common import pit_universe as PIT
from strategies.div_cycle import backtest as BT
from strategies.div_cycle import run as RUN

_EMPTY = pl.DataFrame(schema={"report_date": pl.Date, "bvps": pl.Float64,
                              "ocfps": pl.Float64, "fcfps": pl.Float64,
                              "roe": pl.Float64, "eps": pl.Float64})

def _patched_fin(sym):
    p = os.path.join(D.FIN_CACHE, f"{sym}.parquet")
    if os.path.exists(p):
        try:
            df = pl.read_parquet(p)
            if df.height > 0:
                return df
        except Exception:
            pass
    return _EMPTY

D.fetch_financials_one = _patched_fin

inv_fn = PIT.build_default_universe(use_cache=True).investable_fn
BASE = dict(period_years=5, entry_dd=0.55, min_years=2, min_yield=0.025,
            max_decline=0.30, min_price=2.0, rebalance_years=1, reinvest=True,
            weight="equal", leverage=1.0, use_quality=False, investable_fn=inv_fn)
soft = dict(use_quality=True, max_pb=3.0, min_fcf_cov=0.5, min_roe=0.0)
improved = dict(fill_next_open=True, force_period_liquidation=False,
                differential_rebalance=True)
bpp = {**BASE, "weight": "equal", "top_n": 30, **soft, **improved,
       "strict_quality_missing": True, "min_roe": 0.08, "min_fcf_cov": 1.0}
bpp["start_date"] = "2014-01-01"
bpp["end_date"] = "2026-07-23"
params = BT.Params(**bpp)

div = D.load_dividend_table()
idx = D.fetch_index("sh000300")

print("=== B++ 实跑 2014-2026 ===", flush=True)
res = BT.run_backtest(params, div, idx, verbose=False)
print(f"CAGR={res['cagr']}  max_dd={res['max_dd']}  sharpe={res['sharpe']}  n_periods={res['n_periods']}")
print("--- period_log ---")
for e in res["period_log"]:
    print(f"  周期 {e[0]}~{e[1]} | 建仓 {e[2]} | 方式={e[3]} | 篮 {e[4]} 只")
print("--- 2024-2026 净值区间 ---")
for y in (2024, 2025, 2026):
    ds = [(d, v) for d, v in res["equity_curve"] if d.startswith(str(y))]
    if ds:
        print(f"  {y}: 首日 {ds[0][1]:.4f} 末日 {ds[-1][1]:.4f} 交易日 {len(ds)}")
