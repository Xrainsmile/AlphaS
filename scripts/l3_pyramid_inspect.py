"""检验 pyramiding 是否分散在多赢家(非单一104%驱动)"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P
from scripts.l3_fullstack import build_panel, fetch_universe
import sepa.engine as engine

syms=fetch_universe(); panel=build_panel(syms)
P.dist_suppress_thresh=4; P.stop_mode="pivot"; P.pivot_stop_buffer=0.02
P.use_breakeven=True; P.be_activate_pct=0.05; P.be_stop_buffer=0.005
P.ema50_break_buffer=0.0; P.trail_stop_pct=0.15; P.time_stop_days=5; P.time_stop_min_move=0.02
P.use_pyramid=True; P.pyramid_trigger=0.03; P.pyramid_max_adds=2; P.pyramid_size_ratio=0.5
sig="sig_accel" if P.use_earnings_accel else "entry_signal"
t,eq,npos=engine.run_portfolio(panel,1_000_000.0,P,sig,10,use_trail=True)
s=engine.summarize_portfolio(t,eq,1_000_000.0,npos)
print("ret %+6.2f%% dd %5.1f%% win %4.1f%% payoff %5.2f n %d"%(s["total_ret"]*100,s["max_dd"]*100,s["win_rate"]*100,s["payoff"],s["n_trades"]))
pyr=[x for x in t if x["n_adds"]>0]
print("pyramided trades:",len(pyr),"of",len(t))
print("  adds分布:", {a:sum(1 for x in pyr if x["n_adds"]==a) for a in [1,2]})
wins=[x for x in pyr if x["ret"]>0]; loss=[x for x in pyr if x["ret"]<=0]
print("  pyramided wins:",len(wins)," losses:",len(loss))
print("  pyramided top5 by ret:")
for x in sorted(t,key=lambda z:-z["ret"])[:5]:
    print("    %+6.2f%%  adds=%d  %s %s"%(x["ret"]*100,x["n_adds"],x["symbol"],x["reason"]))
# 贡献: 总收益 = sum(ret_i * notional_i)/init; 近似用 ret 排序看集中度
total=sum(x["ret"] for x in t)
top1=max(x["ret"] for x in t)
print("  sum(ret)=%.3f  top1=%.3f (%.0f%% of sum)"%(total,top1,100*top1/total if total else 0))
