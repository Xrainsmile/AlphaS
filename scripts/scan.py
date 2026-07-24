"""快速扫描：哪些标的最近处于 Stage2 且有 VCP 突破信号（用于选验证标的）。"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sepa import data, features

SYMS = ["sh600519","sz300750","sz002594","sh600036","sh601318","sz000858",
        "sz300059","sh688981","sh600900","sh601012","sz000001","sh601899"]
print(f"{'symbol':<12}{'close':>10}{'ema120':>10}{'slope%':>8}{'S2':>5}{'brk':>5}{'score':>6}")
for s in SYMS:
    try:
        df = data.fetch_daily(s)  # 东方财富全历史
        df = features.add_trend_gate(df)
        r = df.select(["close","ema120","ema120_slope_pct","stage2_hard_pass","trend_score"]).tail(1).to_dicts()[0]
        brk = features.add_vcp(df).select("vcp_breakout").tail(1).to_dicts()[0]["vcp_breakout"]
        print(f"{s:<12}{r['close']:>10.2f}{r['ema120']:>10.2f}{r['ema120_slope_pct']:>8.2f}"
              f"{str(r['stage2_hard_pass']):>5}{str(brk):>5}{r['trend_score']:>6}")
    except Exception as e:
        print(f"{s:<12} ERR {e}")
