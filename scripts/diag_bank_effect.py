"""深挖：启用 is_bank_fn 后，是否有「A 因 FCF<1 被剔、B 因豁免通过」的银行？
若有，它们的股息率是否够高、能挤进 top30？"""
import os, sys
from datetime import date, timedelta
import polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from strategies.dividend_crash import data as D
from strategies.dividend_crash import signals as S
from strategies.common import pit_universe as PIT
from strategies.common import industry as IND

AS_OF = date(2026, 7, 24)
U = PIT.build_default_universe(use_cache=True); inv_fn = U.investable_fn
div = D.load_dividend_table(); RAW = D.RAW_CACHE
def price_fn(sym, as_of):
    p = os.path.join(RAW, f"{sym}.parquet")
    if not os.path.exists(p): return None
    df = pl.read_parquet(p, columns=["date","close"]).filter(pl.col("date") <= as_of)
    return float(df.tail(1)["close"][0]) if df.height else None

lo = AS_OF - timedelta(days=365)
win = div.filter(pl.col("ex_div_date") >= lo).filter(pl.col("ex_div_date") <= AS_OF).sort(["symbol","ex_div_date"])
cand = win.group_by("symbol", maintain_order=True).agg(pl.col("dps").sum().round(6).alias("tdps"))

is_bank_fn = IND.is_bank_fn_factory()
bank_fin_fn = IND.bank_fin_fn_factory()

rows = []
for r in cand.iter_rows(named=True):
    sym = r["symbol"]
    if inv_fn is not None and not inv_fn(sym, AS_OF): continue
    px = price_fn(sym, AS_OF)
    if px is None or px < 2.0: continue
    yld = round(r["tdps"]/px, 6)
    if yld < 0.025: continue
    div_sym = div.filter(pl.col("symbol") == sym)
    if S._years_with_dividend(div_sym, AS_OF, 2) < 2: continue
    yd = S._yearly_dps(div_sym, AS_OF)
    if len(yd) >= 2 and yd[-2][1] > 0 and (yd[-1][1]-yd[-2][1])/yd[-2][1] < -0.30: continue
    fin = D.fetch_financials_one(sym)
    is_bank = is_bank_fn(sym)
    bank_fin = bank_fin_fn(sym, AS_OF) if is_bank else None
    q = S.quality_diag(div_sym, fin, AS_OF, px, is_bank=is_bank, bank_fin=bank_fin)
    # A 逻辑：银行走 FCF 门
    a_pass = q["has_fin"]
    if q["pb"] is not None and q["pb"] > 3.0: a_pass = False
    if (not is_bank) and q["fcf_cov"] is not None and q["fcf_cov"] < 1.0: a_pass = False
    if q["roe"] is not None and q["roe"] < 0.08: a_pass = False
    if is_bank and bank_fin is not None:
        if q.get("car") is not None and q["car"] < 0.105: a_pass = False
        if q.get("pcr") is not None and q["pcr"] < 1.50: a_pass = False
    # B 逻辑：银行豁免 FCF（即上面那行 (not is_bank) 不卡银行）
    b_pass = q["has_fin"]
    if q["pb"] is not None and q["pb"] > 3.0: b_pass = False
    # FCF 门对银行豁免
    if q["roe"] is not None and q["roe"] < 0.08: b_pass = False
    if is_bank and bank_fin is not None:
        if q.get("car") is not None and q["car"] < 0.105: b_pass = False
        if q.get("pcr") is not None and q["pcr"] < 1.50: b_pass = False
    if is_bank and (not a_pass) and b_pass:
        rows.append((sym, "B豁免FCF新增", round(yld*100,2), q["fcf_cov"], q.get("car"), q.get("pcr")))
    elif is_bank and a_pass and (not b_pass):
        rows.append((sym, "B因CAR/拨备剔除", round(yld*100,2), q["fcf_cov"], q.get("car"), q.get("pcr")))

print("银行维度 A→B 的资格变化（仅银行，FCF豁免/CAR拨备影响者）:")
for s, why, y, fcf, car, pcr in rows:
    print(f"  {s.replace('sh','').replace('sz','')}  {why}  股息率{y}%  fcf_cov={fcf}  car={car}  pcr={pcr}")

# 全部合格者（B口径）按股息率排序，看第30名门槛 & 银行位置
allB = []
for r in cand.iter_rows(named=True):
    sym = r["symbol"]
    if inv_fn is not None and not inv_fn(sym, AS_OF): continue
    px = price_fn(sym, AS_OF)
    if px is None or px < 2.0: continue
    yld = round(r["tdps"]/px, 6)
    if yld < 0.025: continue
    div_sym = div.filter(pl.col("symbol") == sym)
    if S._years_with_dividend(div_sym, AS_OF, 2) < 2: continue
    yd = S._yearly_dps(div_sym, AS_OF)
    if len(yd) >= 2 and yd[-2][1] > 0 and (yd[-1][1]-yd[-2][1])/yd[-2][1] < -0.30: continue
    fin = D.fetch_financials_one(sym)
    is_bank = is_bank_fn(sym)
    bank_fin = bank_fin_fn(sym, AS_OF) if is_bank else None
    q = S.quality_diag(div_sym, fin, AS_OF, px, is_bank=is_bank, bank_fin=bank_fin)
    ok = q["has_fin"]
    if q["pb"] is not None and q["pb"] > 3.0: ok = False
    if q["roe"] is not None and q["roe"] < 0.08: ok = False
    if is_bank and bank_fin is not None:
        if q.get("car") is not None and q["car"] < 0.105: ok = False
        if q.get("pcr") is not None and q["pcr"] < 1.50: ok = False
    if ok:
        allB.append((sym, yld*100, is_bank))
allB.sort(key=lambda x: -x[1])
print(f"\nB口径全体合格者 {len(allB)} 只；第30名股息率门槛 = {allB[29][1]:.2f}%")
banks_in_top30 = [s for s,y,b in allB[:30] if b]
print(f"前30名中银行 {len(banks_in_top30)} 家: {[s.replace('sh','').replace('sz','') for s in banks_in_top30]}")
banks_outside = [(s,round(y,2)) for s,y,b in allB[30:] if b]
print(f"合格但跌出前30的银行 {len(banks_outside)} 家: {[(s.replace('sh','').replace('sz',''),y) for s,y in banks_outside]}")
