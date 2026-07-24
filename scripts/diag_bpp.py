"""诊断 B++ 在 2024-2026 为何选不出篮（空仓根因定位）。

对 2024-2026 每月首交易日，分别用：
  - 严格 B++ 参数（strict_quality_missing + ROE≥8% + FCF≥1 + PB≤3）
  - 放松版（去质量门/去缺失剔除/放松 PB）
调用 select_high_dividend，打印篮子只数。
若严格全程 0、放松有值 → 质量门太严；若两者皆 0 → 全市场无高股息候选（数据/分红问题）。
"""
import os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
from datetime import date

from strategies.dividend_crash import data as D
from strategies.dividend_crash import signals as S
from strategies.common import pit_universe as PIT
from strategies.common import industry as IND

div = D.load_dividend_table()
idx = D.fetch_index("sh000300")
inv_fn = PIT.build_default_universe(use_cache=True).investable_fn
is_bank_fn = IND.is_bank_fn_factory()
bank_fin_fn = IND.bank_fin_fn_factory()

EMPTY = pl.DataFrame(schema={"report_date": pl.Date, "bvps": pl.Float64,
                             "ocfps": pl.Float64, "fcfps": pl.Float64,
                             "roe": pl.Float64, "eps": pl.Float64})
fin_cache = {}

def fin_fn(s):
    """仅用已缓存的 fin（模拟回测运行时无外网场景；无缓存→空，触发 strict 剔除）。"""
    if s in fin_cache:
        return fin_cache[s]
    p = os.path.join(D.FIN_CACHE, f"{s}.parquet")
    if os.path.exists(p):
        try:
            df = pl.read_parquet(p)
            if df.height > 0:
                fin_cache[s] = df
                return df
        except Exception:
            pass
    fin_cache[s] = EMPTY
    return EMPTY

_pc = {}
def price_fn(s, d):
    df = _pc.get(s)
    if df is None:
        df = D.fetch_raw(s)
        _pc[s] = df
    if df.height == 0:
        return None
    sub = df.filter(pl.col("date") <= d)
    if sub.height == 0:
        return None
    return sub.tail(1)["close"][0]

def run(as_of, **override):
    kw = dict(min_yield=0.025, min_years=2, max_decline=0.30, top_n=30, min_price=2.0,
              use_quality=True, max_pb=3.0, min_fcf_cov=1.0, min_roe=0.08,
              strict_quality_missing=True, fin_fn=fin_fn, investable_fn=inv_fn,
              is_bank_fn=is_bank_fn, bank_fin_fn=bank_fin_fn)
    kw.update(override)
    return S.select_high_dividend(div, price_fn, as_of, **kw)

days = sorted({d for d in idx["date"].to_list()
               if date(2024, 1, 1) <= d <= date(2026, 7, 23)})
bym = collections.defaultdict(list)
for d in days:
    bym[d.year * 12 + d.month].append(d)

print(f"{'月份首交易日':12} {'严格B++':>8} {'放松版':>8}")
for k in sorted(bym):
    d = bym[k][0]
    strict = run(d)
    relaxed = run(d, min_yield=0.0, min_fcf_cov=0.0, min_roe=0.0,
                  strict_quality_missing=False, max_pb=9.0)
    print(f"{str(d):12} {len(strict):>8} {len(relaxed):>8}")
