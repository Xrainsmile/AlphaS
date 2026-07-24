"""A RS截面排名测试 · 全市场上把entry过滤为"最强股突破"
ret_250d 每日截面分位 rs_pct, entry & rs_pct>=阈值。测 0.80/0.90/0.95。
"""
import os, sys, time
import polars as pl
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,ROOT)
from config import PARAMS as P
import sepa.data as data, sepa.engine as engine
from scripts.l3_fullmarket import build_panel

active=[s for s in data.fetch_all_symbols() if s.startswith(("sh","sz"))]
dl=data.fetch_delisted_symbols(); delisted=[s for s in dl["symbol"].to_list() if s.startswith(("sh","sz"))]
panel=build_panel(sorted(set(active+delisted)))

# RS 截面分位: 每日对 ret_250d 排名(需 add_rs 已算 ret_250d; build_panel 的 KEEP 没含它, 重算)
# KEEP 未保留 ret_250d, 这里从 features 补: 直接在 panel 上重算 250日收益
panel=panel.sort(["symbol","date"])
panel=panel.with_columns((pl.col("close")/pl.col("close").shift(250).over("symbol")-1).alias("ret_250d"))
# 每日截面分位(0-1), 仅对有 ret_250d 的行
panel=panel.with_columns(
    (pl.col("ret_250d").rank("ordinal").over("date") / pl.col("ret_250d").count().over("date")).alias("rs_pct"))
print("rs_pct 非空:", panel["rs_pct"].is_not_null().sum(), "行; 每日中位数股票数:",
      panel.group_by("date").len().median())

def run(sig_col):
    P.dist_suppress_thresh=4; P.stop_mode="pivot"; P.pivot_stop_buffer=0.02
    P.use_breakeven=True; P.be_activate_pct=0.05; P.be_stop_buffer=0.005
    P.trail_stop_pct=0.15; P.time_stop_days=5; P.time_stop_min_move=0.02
    P.use_pyramid=False  # 先看基础期望
    t,eq,npos=engine.run_portfolio(panel,1_000_000.0,P,sig_col,10,use_trail=True)
    return engine.summarize_portfolio(t,eq,1_000_000.0,npos), t

# 基线
s0,_=run("entry_signal")
print("baseline entry_signal        ret %+7.2f%%  dd %5.1f%%  win %3.0f%%  payoff %5.2f  n %4d  util %4.1f%%"%(
    s0["total_ret"]*100,s0["max_dd"]*100,s0["win_rate"]*100,s0["payoff"],s0["n_trades"],s0["pct_invested"]*100))

for thr in [0.80, 0.90, 0.95]:
    col=f"sig_rs{int(thr*100)}"
    panel=panel.with_columns((pl.col("entry_signal") & (pl.col("rs_pct")>=thr)).alias(col))
    s,t=run(col)
    print("entry & rs_pct>=%-4.2f        ret %+7.2f%%  dd %5.1f%%  win %3.0f%%  payoff %5.2f  n %4d  util %4.1f%%"%(
        thr,s["total_ret"]*100,s["max_dd"]*100,s["win_rate"]*100,s["payoff"],s["n_trades"],s["pct_invested"]*100))
