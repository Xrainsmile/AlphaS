"""对比 B++ 篮子的两种银行处理口径（2026-07-24）。

A: is_bank_fn=None  → 银行走普通 FCF 门（当前 run.py B++ 实际行为）
B: 手册 3.4          → is_bank_fn 启用，银行豁免 FCF、改卡 CAR/拨备
"""
import os, sys
from datetime import date
import polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from strategies.dividend_crash import data as D
from strategies.dividend_crash import signals as S
from strategies.common import pit_universe as PIT
from strategies.common import industry as IND

AS_OF = date(2026, 7, 24)
U = PIT.build_default_universe(use_cache=True); inv_fn = U.investable_fn
div = D.load_dividend_table()
RAW = D.RAW_CACHE

def price_fn(sym, as_of):
    p = os.path.join(RAW, f"{sym}.parquet")
    if not os.path.exists(p): return None
    df = pl.read_parquet(p, columns=["date", "close"]).filter(pl.col("date") <= as_of)
    return float(df.tail(1)["close"][0]) if df.height else None

base = dict(min_yield=0.025, min_years=2, max_decline=0.30, top_n=30,
            min_price=2.0, use_quality=True, max_pb=3.0, min_fcf_cov=1.0,
            min_roe=0.08, strict_quality_missing=True, fin_fn=D.fetch_financials_one,
            investable_fn=inv_fn)

# A: 当前逻辑
kwA = {**base, "is_bank_fn": None, "bank_fin_fn": None}
# B: 手册 3.4
is_bank_fn = IND.is_bank_fn_factory()
bank_fin_fn = IND.bank_fin_fn_factory()
kwB = {**base, "is_bank_fn": is_bank_fn, "bank_fin_fn": bank_fin_fn}

def names(b): return {s for s, _, _ in b}

bA = S.select_high_dividend(div, price_fn, AS_OF, **kwA)
bB = S.select_high_dividend(div, price_fn, AS_OF, **kwB)
setA, setB = names(bA), names(bB)

print(f"\n=== A 当前逻辑(银行走FCF门): {len(bA)} 只 ===")
print("  银行:", sorted(s.replace('sh','').replace('sz','') for s in setA if is_bank_fn(s)))
print(f"\n=== B 手册3.4(银行豁免FCF卡CAR/拨备): {len(bB)} 只 ===")
print("  银行:", sorted(s.replace('sh','').replace('sz','') for s in setB if is_bank_fn(s)))

onlyA = setA - setB
onlyB = setB - setA
print(f"\n--- 差异 ---")
print(f"  B 比 A 多出 {len(onlyB)} 只: {sorted(s.replace('sh','').replace('sz','') for s in onlyB)}")
print(f"  A 有但 B 没有 {len(onlyA)} 只: {sorted(s.replace('sh','').replace('sz','') for s in onlyA)}")

# 只看银行维度的增减
bankA = {s for s in setA if is_bank_fn(s)}
bankB = {s for s in setB if is_bank_fn(s)}
print(f"\n  银行数: A={len(bankA)}  B={len(bankB)}  (B 多 {len(bankB)-len(bankA)} 家)")
print(f"  B 新增银行: {sorted(s.replace('sh','').replace('sz','') for s in (bankB-bankA))}")
print(f"  B 剔除银行: {sorted(s.replace('sh','').replace('sz','') for s in (bankA-bankB))}")
