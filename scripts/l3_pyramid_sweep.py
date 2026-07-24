"""C Pyramiding 扫描 · 放大赢家
保留已标定的离场(be=0.05, trail=0.15, ts=5)。扫 pyramid_trigger/max_adds/size_ratio。
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P
from scripts.l3_fullstack import build_panel, fetch_universe
import sepa.engine as engine

def run(panel, trig, max_adds, ratio, on=True):
    P.dist_suppress_thresh=4; P.stop_mode="pivot"; P.pivot_stop_buffer=0.02
    P.use_breakeven=True; P.be_activate_pct=0.05; P.be_stop_buffer=0.005
    P.ema50_break_buffer=0.0; P.trail_stop_pct=0.15; P.time_stop_days=5; P.time_stop_min_move=0.02
    P.use_pyramid=on
    if on:
        P.pyramid_trigger=trig; P.pyramid_max_adds=max_adds; P.pyramid_size_ratio=ratio
    sig="sig_accel" if P.use_earnings_accel else "entry_signal"
    t,eq,npos=engine.run_portfolio(panel,1_000_000.0,P,sig,10,use_trail=True)
    s=engine.summarize_portfolio(t,eq,1_000_000.0,npos)
    n_add=sum(1 for x in t if x.get("n_adds",0)>0) if "n_adds" in t[0] else 0
    return s, t

def main():
    syms=fetch_universe(); panel=build_panel(syms)
    print("panel",panel.height,"rows")
    s0,_=run(panel,0.03,1,0.5,on=False)
    print("BASE(no pyramid) ret %+6.2f%% dd %5.1f%% win %4.1f%% payoff %5.2f avgW %+5.2f%% n %d" % (
        s0["total_ret"]*100,s0["max_dd"]*100,s0["win_rate"]*100,s0["payoff"],s0["avg_win"]*100,s0["n_trades"]))
    print("-"*95)
    rows=[]
    for trig in [0.03,0.05,0.08]:
        for max_adds in [1,2]:
            for ratio in [0.5,1.0]:
                s,t=run(panel,trig,max_adds,ratio,on=True)
                rows.append((trig,max_adds,ratio,s))
    rows.sort(key=lambda x:-x[3]["total_ret"])
    print("%-6s %-5s %-6s %-9s %-7s %-7s %-7s %-6s %-5s"%("trig","maxA","ratio","ret%","dd%","win%","payoff","avgW%","n"))
    for trig,ma,ratio,s in rows:
        print("%-6.2f %-5d %-6.2f %+8.2f%% %6.1f%% %6.1f%% %6.2f %+5.2f%% %4d"%(
            trig,ma,ratio,s["total_ret"]*100,s["max_dd"]*100,s["win_rate"]*100,s["payoff"],s["avg_win"]*100,s["n_trades"]))
    json.dump([{"trig":t,"max_adds":m,"ratio":r,**s} for t,m,r,s in rows],
              open("data_cache/l3_pyramid_sweep.json","w"),indent=2,default=str)
    print("saved data_cache/l3_pyramid_sweep.json")

if __name__=="__main__": main()
