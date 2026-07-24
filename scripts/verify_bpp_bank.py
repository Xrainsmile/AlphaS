"""B++ 银行分支 ON vs OFF 对照，量化其对 CAGR 的影响。"""
import os, sys
import polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from strategies.dividend_crash import data as D
from strategies.div_cycle.backtest import Params, run_backtest
from strategies.common import pit_universe as PIT
from strategies.common import industry as IND

idx = D.fetch_index("sh000300")
div = D.load_dividend_table()
u = PIT.build_default_universe(use_cache=True)
inv_fn = u.investable_fn
real_is_bank = IND.is_bank_fn_factory()
real_bank_fin = IND.bank_fin_fn_factory()


def run_bpp(is_bank_fn, bank_fin_fn, tag):
    kw = dict(period_years=5, entry_dd=0.55, min_years=2, min_yield=0.025,
              max_decline=0.30, min_price=2.0, rebalance_years=1, reinvest=True,
              weight="equal", leverage=1.0, use_quality=True, max_pb=3.0,
              min_fcf_cov=1.0, min_roe=0.08, top_n=30,
              fill_next_open=True, force_period_liquidation=False,
              differential_rebalance=True,
              strict_quality_missing=True,
              investable_fn=inv_fn,
              is_bank_fn=is_bank_fn, bank_fin_fn=bank_fin_fn,
              bank_car_min=0.105, bank_pcr_min=1.50)
    res = run_backtest(Params(**kw), div, idx)
    cagr = float(str(res.get('cagr')).replace('%', ''))
    dd = float(str(res.get('max_dd')).replace('%', ''))
    sh = float(str(res.get('sharpe')).replace('%', ''))
    print(f"  [{tag}] CAGR {cagr:.2f}%  回撤 {dd:.1f}%  夏普 {sh:.3f}  "
          f"区间 {res.get('start')}~{res.get('end')}")
    return cagr, dd, sh


print("=== B++ 银行分支 对照 ===")
on = run_bpp(real_is_bank, real_bank_fin, "ON  银行豁免FCF/卡CAR·拨备")
# OFF：伪造 is_bank_fn 恒 False → 银行走普通 FCF/ROE 门（等价无分支）
off = run_bpp(lambda s: False, lambda s, d: None, "OFF 银行走普通FCF门")
print(f"\n→ 差值(ON-OFF): CAGR {on[0]-off[0]:+.2f} pt  回撤 {on[1]-off[1]:+.1f} pt")
