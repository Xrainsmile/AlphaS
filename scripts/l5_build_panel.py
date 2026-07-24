import os, sys, time
import polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import CALENDAR_INDEX
import sepa.data as data
import sepa.features as features

PANEL_START = "2015-01-01"
OUT = os.path.join(ROOT, "data_cache", "l5_panel.parquet")
KEEP = ["symbol","date","open","high","low","close","volume",
        "is_limit_up","is_limit_down","is_suspended","ema50",
        "stage2_hard_pass","entry_signal","vcp_pivot","vcp_contraction_ok",
        "vcp_n_contractions","dist_days_in_10","ret_250d"]

def main():
    syms = [s for s in data.fetch_all_symbols() if s.startswith(("sh","sz"))]
    print(f"[L5] 候选宇宙: {len(syms)} 只", flush=True)
    md = data.fetch_calendar(CALENDAR_INDEX).get_column("date")
    frames=[]; t0=time.time(); n=0; skip=0
    for s in syms:
        try:
            df = data.fetch_daily(s, beg=PANEL_START.replace("-",""), end="20500101")
        except Exception:
            skip+=1; continue
        if df is None or df.height<1200:   # 剔除 Sina 脏缓存(1023)与短历史股
            skip+=1; continue
        try:
            df=features.add_all(df); df=features.add_vcp_contraction(df); df=data.add_suspension(df,md)
        except Exception:
            skip+=1; continue
        df=df.with_columns(pl.lit(s).alias("symbol"))
        frames.append(df.select(KEEP)); n+=1
        if n%500==0: print(f"  {n} 只 {time.time()-t0:.0f}s", flush=True)
    panel=pl.concat(frames,how="vertical")
    panel=panel.with_columns((pl.col("ret_250d").rank("ordinal").over("date")/pl.col("ret_250d").count().over("date")).alias("rs_pct"))
    panel=panel.with_columns((pl.col("rs_pct")-pl.col("rs_pct").shift(60)).alias("rs_trend"))
    fund=data.build_fundamentals(panel["symbol"].unique().to_list())
    panel=panel.sort(["symbol","date"]).join_asof(fund.select(["symbol","notice_date","eps_accel"]),left_on="date",right_on="notice_date",by="symbol",strategy="backward")
    panel=panel.with_columns((pl.col("eps_accel").fill_null(0)>0).alias("eps_accel_ok"))
    panel.write_parquet(OUT)
    print(f"面板 {panel.height} 行 {panel['symbol'].n_unique()} 只(剔除{skip}) -> {OUT} {time.time()-t0:.0f}s", flush=True)

if __name__=="__main__": main()
