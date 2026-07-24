import os, sys, time
import polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P
import sepa.engine as engine

panel = pl.read_parquet(os.path.join(ROOT,"data_cache","l5_panel.parquet"))
print(f"面板 {panel.height} 行 {panel['symbol'].n_unique()} 只", flush=True)

def setup_params(pyr=False):
    P.dist_suppress_thresh=4; P.stop_mode="pivot"; P.pivot_stop_buffer=0.02
    P.use_breakeven=True; P.be_activate_pct=0.05; P.be_stop_buffer=0.005
    P.ema50_break_buffer=0.0; P.trail_stop_pct=0.15; P.time_stop_days=5; P.time_stop_min_move=0.02
    P.use_pyramid=pyr; P.pyramid_trigger=0.03; P.pyramid_max_adds=2; P.pyramid_size_ratio=0.5

def run_sub(sub, col, pyr=False):
    setup_params(pyr)
    t,eq,np_ = engine.run_portfolio(sub, 1_000_000.0, P, col, 10, use_trail=True)
    return engine.summarize_portfolio(t, eq, 1_000_000.0, np_), t

dates = panel.get_column("date").unique().sort()
split = dates[int(len(dates)*0.60)]
print(f"walk-forward split: CALIB<{split} | TEST>={split}", flush=True)

# 构造多组信号
panel = panel.with_columns([
    (pl.col("entry_signal") & (pl.col("rs_pct")>=0.80) & pl.col("eps_accel_ok")).alias("base_r20"),
    (pl.col("entry_signal") & (pl.col("rs_pct")>=0.90) & (pl.col("rs_trend")>0) & pl.col("eps_accel_ok")).alias("lead_r10"),
    (pl.col("entry_signal") & (pl.col("rs_pct")>=0.95) & (pl.col("rs_trend")>0) & pl.col("eps_accel_ok")).alias("lead_r5"),
    (pl.col("entry_signal") & (pl.col("rs_pct")>=0.90) & (pl.col("rs_trend")>0) & pl.col("eps_accel_ok")
        & pl.col("vcp_contraction_ok") & (pl.col("vcp_n_contractions")>=2) & (pl.col("vcp_n_contractions")<=4)).alias("lead_r10_vcp"),
])

groups = {"base_r20":"entry&RS前20%&eps(对照旧)", "lead_r10":"entry&RS前10%&RS↑&eps",
          "lead_r5":"entry&RS前5%&RS↑&eps", "lead_r10_vcp":"+VCP收缩计数"}

for col,label in groups.items():
    sig_syms = panel.filter(pl.col(col))["symbol"].unique().to_list()
    sub = panel.filter(pl.col("symbol").is_in(sig_syms))
    n_sig = int(panel.filter(pl.col(col)).height)
    calib = sub.filter(pl.col("date")<split)
    test  = sub.filter(pl.col("date")>=split)
    sc,_ = run_sub(calib, col)
    st,_ = run_sub(test,  col)
    print(f"\n[{label}] 信号数={n_sig} 涉及股={len(sig_syms)}")
    print(f"  CALIB(<{split}) ret={sc['total_ret']*100:+.2f}% dd={sc['max_dd']*100:.1f}% win={sc['win_rate']*100:.0f}% pay={sc['payoff']:.2f} n={sc['n_trades']}")
    print(f"  TEST(>={split}) ret={st['total_ret']*100:+.2f}% dd={st['max_dd']*100:.1f}% win={st['win_rate']*100:.0f}% pay={st['payoff']:.2f} n={st['n_trades']} util={st['pct_invested']*100:.1f}%")
