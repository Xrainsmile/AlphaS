import os, sys
from datetime import date, datetime, timedelta
import polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from strategies.dividend_crash import data as D
from strategies.dividend_crash import signals as S
from strategies.common import pit_universe as PIT

AS_OF = date(2026, 7, 24)
try:
    U = PIT.build_default_universe(use_cache=True); inv_fn = U.investable_fn
    print("[PIT] ok", U.report()['universe_size'])
except Exception as e:
    print("[PIT] fail", e); inv_fn = None

div = D.load_dividend_table()
lo = AS_OF - timedelta(days=365)
win = div.filter(pl.col("ex_div_date") >= lo).filter(pl.col("ex_div_date") <= AS_OF)
print("trailing 365d 有除息的标的数:", win["symbol"].n_unique())

RAW = D.RAW_CACHE
def price_fn(sym, as_of):
    p = os.path.join(RAW, f"{sym}.parquet")
    if not os.path.exists(p): return None
    try:
        df = pl.read_parquet(p, columns=["date","close"]).filter(pl.col("date") <= as_of)
    except Exception: return None
    return float(df.tail(1)["close"][0]) if df.height else None

# 逐候选看通过率
cand = (win.group_by("symbol", maintain_order=True).agg(pl.col("dps").sum().round(6).alias("tdps")))
print("候选总计:", cand.height)
pass_yield=pass_price=pass_years=pass_decline=pass_fin=pass_gates=0
examples_no_fin=[]; examples_fail_gate=[]
for r in cand.iter_rows(named=True):
    sym=r["symbol"]
    if inv_fn is not None and not inv_fn(sym, AS_OF): continue
    px = price_fn(sym, AS_OF)
    if px is None or px < 2.0: continue
    yld = round(r["tdps"]/px, 6)
    if yld < 0.025: continue
    div_sym = div.filter(pl.col("symbol")==sym)
    if S._years_with_dividend(div_sym, AS_OF, 2) < 2: continue
    yd = S._yearly_dps(div_sym, AS_OF)
    if len(yd)>=2:
        if yd[-2][1] > 0 and (yd[-1][1]-yd[-2][1])/yd[-2][1] < -0.30: continue
    fin = D.fetch_financials_one(sym)
    if fin is None or fin.height==0:
        if len(examples_no_fin)<5: examples_no_fin.append(sym)
        continue
    # quality gates
    q = S.quality_diag(div_sym, fin, AS_OF, px)
    if q["pb"] is not None and q["pb"] > 3.0: 
        if len(examples_fail_gate)<8: examples_fail_gate.append((sym,'pb',round(q['pb'],2)))
        continue
    if q["fcf_cov"] is not None and q["fcf_cov"] < 1.0:
        if len(examples_fail_gate)<8: examples_fail_gate.append((sym,'fcf',round(q['fcf_cov'],2)))
        continue
    if q["roe"] is not None and q["roe"] < 0.08:
        if len(examples_fail_gate)<8: examples_fail_gate.append((sym,'roe',round(q['roe'],3)))
        continue
    pass_gates += 1

print("通过全部质量门(含缺失剔除)的候选:", pass_gates)
print("无财报示例:", examples_no_fin)
print("质量门失败示例:", examples_fail_gate)
