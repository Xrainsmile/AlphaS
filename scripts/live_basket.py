"""给实时日期生成 B++ 篮子（离线，用缓存数据）。

用法：
  python scripts/live_basket.py 2026-07-24
  python scripts/live_basket.py 2026-01-05   # 看当时的再平衡篮
"""
import os, sys, glob
from datetime import date, datetime
import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from strategies.dividend_crash import data as D
from strategies.dividend_crash import signals as S
from strategies.common import pit_universe as PIT
from strategies.common import industry as IND

AS_OF = date(2026, 7, 24) if len(sys.argv) < 2 else datetime.strptime(sys.argv[1], "%Y-%m-%d").date()

# 银行分支工厂（与 backtest 引擎一致；不再传 None 关掉分支）
try:
    is_bank_fn = IND.is_bank_fn_factory()
    bank_fin_fn = IND.bank_fin_fn_factory()
except Exception as e:
    print(f"[银行分支] 构建失败，降级为普通 FCF 门: {e}")
    is_bank_fn = bank_fin_fn = None

# ---- PIT 可投性 ----
try:
    U = PIT.build_default_universe(use_cache=True)
    inv_fn = U.investable_fn
    print(f"[PIT] 证券池 {U.report()['universe_size']} 只")
except Exception as e:
    print(f"[PIT] 失败，降级不约束: {e}")
    inv_fn = None

div = D.load_dividend_table()
print(f"[div] {div.height} 条 / {div['symbol'].n_unique()} 只, 截止 {div['ex_div_date'].max()}")

RAW = D.RAW_CACHE

def price_fn(sym, as_of):
    p = os.path.join(RAW, f"{sym}.parquet")
    if not os.path.exists(p):
        return None
    try:
        df = pl.read_parquet(p, columns=["date", "close"]).filter(pl.col("date") <= as_of)
    except Exception:
        return None
    if df.height == 0:
        return None
    return float(df.tail(1)["close"][0])

def fin_fn(sym):
    return D.fetch_financials_one(sym)

# B++ 参数（与 run.py 一致）；fin_fn 必须传实际财报函数（否则 strict 门会错杀全部）
kw = dict(min_yield=0.025, min_years=2, max_decline=0.30, top_n=30,
          min_price=2.0, use_quality=True, max_pb=3.0, min_fcf_cov=1.0,
          min_roe=0.08, strict_quality_missing=True,
          fin_fn=D.fetch_financials_one,
          is_bank_fn=is_bank_fn, bank_fin_fn=bank_fin_fn,
          bank_car_min=0.105, bank_pcr_min=1.50, investable_fn=inv_fn)

basket = S.select_high_dividend(div, price_fn, AS_OF, **kw)
print(f"\n=== B++ 篮子 @ {AS_OF}  共 {len(basket)} 只 (equal 权重 ≈ {100/len(basket):.1f}%/只) ===")
rows = []
for i, (sym, yld, qw) in enumerate(basket, 1):
    px = price_fn(sym, AS_OF)
    print(f"  {i:2d}. {sym}  股息率 {yld*100:.2f}%  价 {px:.2f}  qw {qw:.3f}")
    rows.append(dict(rank=i, symbol=sym, dividend_yield=round(yld, 6),
                     price=px, quality_weight=round(qw, 4)))

# 落盘：strategies/div_cycle/baskets/<date>.json
out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "strategies", "div_cycle", "baskets")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, f"{AS_OF.isoformat()}.json")
import json
params_meta = dict(min_yield=kw["min_yield"], min_years=kw["min_years"],
                   max_decline=kw["max_decline"], top_n=kw["top_n"],
                   min_price=kw["min_price"], use_quality=kw["use_quality"],
                   max_pb=kw["max_pb"], min_fcf_cov=kw["min_fcf_cov"],
                   min_roe=kw["min_roe"], strict_quality_missing=kw["strict_quality_missing"],
                   bank_car_min=kw["bank_car_min"], bank_pcr_min=kw["bank_pcr_min"],
                   bank_branch_on=is_bank_fn is not None)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(dict(as_of=AS_OF.isoformat(), n=len(basket),
                   weight_scheme="equal", params=params_meta, basket=rows),
              f, ensure_ascii=False, indent=2)
print(f"\n[落盘] 篮子已写入 {out_path}")
