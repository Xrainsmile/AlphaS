"""检查 be=0.05 下保本止损是否产生小赢"""
import os, sys, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P
from scripts.l3_fullstack import build_panel, fetch_universe
import sepa.engine as engine

syms = fetch_universe()
panel = build_panel(syms)
P.dist_suppress_thresh = 4; P.stop_mode="pivot"; P.pivot_stop_buffer=0.02
P.trail_stop_pct = 0.15; P.use_breakeven=True; P.be_activate_pct=0.05; P.be_stop_buffer=0.005
sig = "sig_accel" if P.use_earnings_accel else "entry_signal"
t, eq, npos = engine.run_portfolio(panel, init_equity=1_000_000.0, params=P, signal_col=sig, max_positions=10, use_trail=True)

stops = [x for x in t if x["reason"]=="stop"]
print("stop count:", len(stops))
wins = [x for x in stops if x["ret"]>0]
print("  stop winners:", len(wins), " losers:", len(stops)-len(wins))
print("  stop winner rets:", [round(x['ret']*100,2) for x in wins][:20])
buckets = collections.Counter()
for x in t:
    r=x['ret']
    if r>0.10: buckets['>10%']+=1
    elif r>0.05: buckets['5-10%']+=1
    elif r>0.0: buckets['0-5%']+=1
    elif r>-0.02: buckets['-2~0%']+=1
    elif r>-0.05: buckets['-5~-2%']+=1
    else: buckets['<-5%']+=1
print("ret buckets:", dict(buckets))
print("win rate:", round(sum(1 for x in t if x['ret']>0)/len(t),3))
