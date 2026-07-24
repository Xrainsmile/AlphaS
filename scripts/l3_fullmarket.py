"""B 全市场回测 · 5879只(在交易+退市)验证信号密度提升 + pyramiding 分散度
阶段1: 建特征面板(sh/sz, date>=2017) 用 entry_signal 量密度
阶段2: 仅对触发信号的标的拉基本面 → eps_accel → sig_accel 复跑
"""
import os, sys, time
import polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P, SAMPLE_START, CALENDAR_INDEX
import sepa.data as data
import sepa.features as features
import sepa.engine as engine

KEEP = ["symbol","date","open","high","low","close","volume",
        "is_limit_up","is_limit_down","is_suspended",
        "ema10","ema20","ema50","ema120","dist_days_in_10",
        "stage2_hard_pass","tennis_pullback","entry_signal","vcp_pivot"]
PANEL_START = "2017-01-01"

def build_panel(syms):
    md = data.fetch_calendar(CALENDAR_INDEX).get_column("date")
    frames = []
    t0 = time.time(); n = 0
    for s in syms:
        try:
            df = data.fetch_daily(s, beg=PANEL_START.replace("-",""), end="20500101")
        except Exception:
            continue
        if df is None or df.height < 250:
            continue
        df = features.add_all(df)
        df = data.add_suspension(df, md)
        df = df.with_columns(pl.lit(s).alias("symbol"))
        frames.append(df.select(KEEP))
        n += 1
        if n % 500 == 0:
            print(f"  建面板 {n}/{len(syms)} ({time.time()-t0:.0f}s)")
    panel = pl.concat(frames, how="vertical")
    print(f"  面板 {panel.height} 行, {panel['symbol'].n_unique()} 只 ({time.time()-t0:.0f}s)")
    return panel

def run(panel, sig_col):
    P.dist_suppress_thresh=4; P.stop_mode="pivot"; P.pivot_stop_buffer=0.02
    P.use_breakeven=True; P.be_activate_pct=0.05; P.be_stop_buffer=0.005
    P.ema50_break_buffer=0.0; P.trail_stop_pct=0.15; P.time_stop_days=5; P.time_stop_min_move=0.02
    P.use_pyramid=True; P.pyramid_trigger=0.03; P.pyramid_max_adds=2; P.pyramid_size_ratio=0.5
    t,eq,npos=engine.run_portfolio(panel,1_000_000.0,P,sig_col,10,use_trail=True)
    s=engine.summarize_portfolio(t,eq,1_000_000.0,npos)
    return s,t

def main():
    active = [s for s in data.fetch_all_symbols() if s.startswith(("sh","sz"))]
    dl = data.fetch_delisted_symbols()
    delisted = [s for s in dl["symbol"].to_list() if s.startswith(("sh","sz"))]
    syms = sorted(set(active+delisted))
    print(f"[B] 全市场(sh/sz): 在交易{len(active)} + 退市{len(delisted)} = {len(syms)} 只")
    panel = build_panel(syms)

    print("\n=== 阶段1: entry_signal(无基本面) 量信号密度 ===")
    s1,t1 = run(panel, "entry_signal")
    print(f"  ret {s1['total_ret']*100:+.2f}%  dd {s1['max_dd']*100:.1f}%  win {s1['win_rate']*100:.0f}%  "
          f"payoff {s1['payoff']}  n {s1['n_trades']}  持仓占比 {s1['pct_invested']*100:.1f}%")
    sig_syms = sorted(set(tr["symbol"] for tr in t1))
    print(f"  触发信号标的: {len(sig_syms)} 只")

    print("\n=== 阶段2: 仅对信号标的拉基本面 → eps_accel → sig_accel 复跑 ===")
    fund = data.build_fundamentals(sig_syms)
    panel2 = panel.sort(["symbol","date"]).join_asof(
        fund.select(["symbol","notice_date","eps_accel","eps_yoy"]),
        left_on="date", right_on="notice_date", by="symbol", strategy="backward")
    panel2 = panel2.with_columns(
        (pl.col("entry_signal") & (pl.col("eps_accel")>0)).alias("sig_accel"))
    s2,t2 = run(panel2, "sig_accel")
    print(f"  ret {s2['total_ret']*100:+.2f}%  dd {s2['max_dd']*100:.1f}%  win {s2['win_rate']*100:.0f}%  "
          f"payoff {s2['payoff']}  n {s2['n_trades']}  持仓占比 {s2['pct_invested']*100:.1f}%")
    # pyramiding 分散度
    pyr=[x for x in t2 if x.get("n_adds",0)>0]
    total_ret=sum(x["ret"] for x in t2); top1=max((x["ret"] for x in t2), default=0)
    print(f"  pyramided: {len(pyr)}/{len(t2)}笔  top1占sum {100*top1/total_ret:.0f}%(vs 115股320%)")
    import json
    json.dump({"stage1_entry":s1,"stage2_accel":s2,"n_sig_syms":len(sig_syms),
               "n_pyr":len(pyr),"top1_pct_of_sum":round(100*top1/total_ret,1) if total_ret else None},
              open("data_cache/l3_fullmarket.json","w"),indent=2,default=str)
    print("saved data_cache/l3_fullmarket.json")

if __name__=="__main__": main()
