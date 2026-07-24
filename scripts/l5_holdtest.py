import os, sys, time
import polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P
import sepa.engine as engine

panel = pl.read_parquet(os.path.join(ROOT,"data_cache","l5_panel.parquet"))
# 真 SEPA 领头羊信号
panel = panel.with_columns(
    (pl.col("entry_signal") & (pl.col("rs_pct")>=0.90) & (pl.col("rs_trend")>0) & pl.col("eps_accel_ok")).alias("lead_r10"))
sig_syms = panel.filter(pl.col("lead_r10"))["symbol"].unique().to_list()
sub = panel.filter(pl.col("symbol").is_in(sig_syms))
dates = panel.get_column("date").unique().sort(); split = dates[int(len(dates)*0.60)]
calib = sub.filter(pl.col("date")<split); test = sub.filter(pl.col("date")>=split)
print(f"lead_r10 涉及股={len(sig_syms)} CALIB<{split} TEST>={split}", flush=True)

def run(sub, tstop, trail, pyr=False):
    P.dist_suppress_thresh=4; P.stop_mode="pivot"; P.pivot_stop_buffer=0.02
    P.use_breakeven=True; P.be_activate_pct=0.05; P.be_stop_buffer=0.005
    P.ema50_break_buffer=0.0; P.trail_stop_pct=trail; P.time_stop_days=tstop; P.time_stop_min_move=0.02
    P.use_pyramid=pyr; P.pyramid_trigger=0.03; P.pyramid_max_adds=2; P.pyramid_size_ratio=0.5
    t,eq,np_ = engine.run_portfolio(sub, 1_000_000.0, P, "lead_r10", 10, use_trail=True)
    return engine.summarize_portfolio(t, eq, 1_000_000.0, np_)

for tstop,trail in [(5,0.15),(0,0.15),(0,0.25),(20,0.20)]:
    sc=run(calib,tstop,trail); st=run(test,tstop,trail)
    print(f"[tstop={tstop} trail={trail}] CALIB ret={sc['total_ret']*100:+.2f}% n={sc['n_trades']} | TEST ret={st['total_ret']*100:+.2f}% dd={st['max_dd']*100:.1f}% win={st['win_rate']*100:.0f}% pay={st['payoff']:.2f} n={st['n_trades']}", flush=True)
