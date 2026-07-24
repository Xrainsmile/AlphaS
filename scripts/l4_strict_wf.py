"""L4 严格 SEPA 复合信号 · 全市场 walk-forward 标定
=====================================================
诚实诊断：上次"全市场证伪"用的是宽松 entry_signal(gate+任意VCP突破+质量门直通)，
缺 RS 排名、缺 VCP 收缩计数、参数未 walk-forward。本脚本补上真 Minervini 复合信号：

  严格信号 = 趋势闸门(stage2_hard_pass)
           & VCP 收缩计数(vcp_contraction_ok, cnt in [min_c,max_c])
           & 突破放量(close>pivot & vol>vol_mult*vol20)
           & RS 截面前 rs_top% (ret_250d 每日分位)
           & 盈利加速度(eps_accel>0)
           & 派发干净(dist_days_in_10 <= k)

walk-forward：前段(calib) 网格搜索最优 (rs_top, vol_mult, min_c, max_c, dist_k)，
              后段(test) 用最优参数实跑引擎。先看无 pyramiding 的真实期望方向。
"""
import os, sys, time, json
import polars as pl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P, SAMPLE_START, CALENDAR_INDEX
import sepa.data as data
import sepa.features as features
import sepa.engine as engine

KEEP = ["symbol","date","open","high","low","close","volume",
        "is_limit_up","is_limit_down","is_suspended","ema50",
        "stage2_hard_pass","entry_signal","vcp_pivot","vcp_contraction_ok",
        "vcp_n_contractions","dist_days_in_10","ret_250d"]
PANEL_START = "2015-01-01"

def build_panel(syms):
    md = data.fetch_calendar(CALENDAR_INDEX).get_column("date")
    frames = []; t0=time.time(); n=0
    for s in syms:
        try:
            df = data.fetch_daily(s, beg=PANEL_START.replace("-",""), end="20500101")
        except Exception:
            continue
        if df is None or df.height < 300:
            continue
        df = features.add_all(df)
        df = features.add_vcp_contraction(df)   # 收缩计数
        df = data.add_suspension(df, md)
        df = df.with_columns(pl.lit(s).alias("symbol"))
        frames.append(df.select(KEEP))
        n+=1
        if n%500==0: print(f"  面板 {n}/{len(syms)} ({time.time()-t0:.0f}s)")
    panel = pl.concat(frames, how="vertical")
    # RS 截面分位: 每日对 ret_250d 排名
    panel = panel.with_columns(
        (pl.col("ret_250d").rank("ordinal").over("date")/pl.col("ret_250d").count().over("date")).alias("rs_pct"))
    print(f"  面板 {panel.height} 行 {panel['symbol'].n_unique()} 只 ({time.time()-t0:.0f}s)")
    return panel

def strict_signal(panel, rs_top, vol_mult, min_c, max_c, dist_k):
    """构造严格复合信号列。"""
    vol20 = pl.col("volume").rolling_mean(20)
    brk = (pl.col("close") > pl.col("vcp_pivot")*P.vcp_pivot_buffer) & (pl.col("volume") > vol_mult*vol20)
    sig = (
        pl.col("stage2_hard_pass")
        & pl.col("vcp_contraction_ok")
        & (pl.col("vcp_n_contractions") >= min_c)
        & (pl.col("vcp_n_contractions") <= max_c)
        & brk
        & (pl.col("rs_pct") >= (1 - rs_top/100))
        & pl.col("eps_accel_ok")        # 由基本面 join 产生
        & (pl.col("dist_days_in_10") <= dist_k)
    )
    return panel.with_columns(sig.alias("strict_sig"))

def run_engine(panel, sig_col, use_pyramid=False):
    P.dist_suppress_thresh=4; P.stop_mode="pivot"; P.pivot_stop_buffer=0.02
    P.use_breakeven=True; P.be_activate_pct=0.05; P.be_stop_buffer=0.005
    P.ema50_break_buffer=0.0; P.trail_stop_pct=0.15; P.time_stop_days=5; P.time_stop_min_move=0.02
    P.use_pyramid=use_pyramid; P.pyramid_trigger=0.03; P.pyramid_max_adds=2; P.pyramid_size_ratio=0.5
    t,eq,npos = engine.run_portfolio(panel, 1_000_000.0, P, sig_col, 10, use_trail=True)
    s = engine.summarize_portfolio(t, eq, 1_000_000.0, npos)
    return s, t

def main():
    active=[s for s in data.fetch_all_symbols() if s.startswith(("sh","sz"))]
    dl=data.fetch_delisted_symbols(); delisted=[s for s in dl["symbol"].to_list() if s.startswith(("sh","sz"))]
    syms=sorted(set(active+delisted))
    print(f"[L4] 全市场: {len(syms)} 只")
    panel = build_panel(syms)

    # 基本面(盈利加速度) join (point-in-time)
    fund = data.build_fundamentals([s for s in panel["symbol"].unique().to_list()])
    panel = panel.sort(["symbol","date"]).join_asof(
        fund.select(["symbol","notice_date","eps_accel"]),
        left_on="date", right_on="notice_date", by="symbol", strategy="backward")
    panel = panel.with_columns((pl.col("eps_accel").fill_null(0) > 0).alias("eps_accel_ok"))

    # walk-forward 切分: 前 60% 标定, 后 40% 测试
    dates = panel.get_column("date").unique().sort()
    split = dates[int(len(dates)*0.60)]
    calib_mask = panel["date"] < split
    test_mask  = panel["date"] >= split
    print(f"  walk-forward 切分: calib < {split} ({calib_mask.sum()} 行) | test >= {split} ({test_mask.sum()} 行)")

    # ---- 标定网格 ----
    RS_TOPS=[20,15,10]; VOLS=[1.8,2.5,3.0]; MINC=[2,3]; MAXC=[4,6]; DISTK=[2,3,4]
    print("\n=== 标定阶段(无 pyramiding, 看期望方向) ===")
    best=None
    for rs in RS_TOPS:
        for vm in VOLS:
            for mc in MINC:
                for xc in MAXC:
                    if mc>xc: continue
                    for dk in DISTK:
                        p = strict_signal(panel, rs, vm, mc, xc, dk)
                        sub = p.filter(calib_mask)
                        s,_ = run_engine(sub, "strict_sig", use_pyramid=False)
                        if s["n_trades"]<30: continue
                        # 目标: 期望(ret) 与 胜率/盈亏比 平衡; 这里以 total_ret 排序
                        key=(rs,vm,mc,xc,dk)
                        rec={"key":key,"ret":s["total_ret"],"dd":s["max_dd"],
                             "win":s["win_rate"],"payoff":s["payoff"],"n":s["n_trades"]}
                        if best is None or s["total_ret"]>best["ret"]:
                            best=rec
                        print(f"  rs{rs} vol{vm} c[{mc},{xc}] dist{dk} | ret {s['total_ret']*100:+.2f}% "
                              f"dd {s['max_dd']*100:.1f}% win {s['win_rate']*100:.0f}% pay {s['payoff']:.2f} n {s['n_trades']}")
    print(f"\n  标定最优: {best}")
    rs,vm,mc,xc,dk = best["key"]

    # ---- 测试阶段 ----
    print("\n=== 测试阶段 (walk-forward OOS, 用标定最优参数) ===")
    p = strict_signal(panel, rs, vm, mc, xc, dk)
    # 无 pyramiding
    s_no,_ = run_engine(p.filter(test_mask), "strict_sig", use_pyramid=False)
    print(f"  [OOS 无pyr] ret {s_no['total_ret']*100:+.2f}%  dd {s_no['max_dd']*100:.1f}%  "
          f"win {s_no['win_rate']*100:.0f}%  payoff {s_no['payoff']:.2f}  n {s_no['n_trades']}  util {s_no['pct_invested']*100:.1f}%")
    # 有 pyramiding
    s_py,_ = run_engine(p.filter(test_mask), "strict_sig", use_pyramid=True)
    print(f"  [OOS +pyr] ret {s_py['total_ret']*100:+.2f}%  dd {s_py['max_dd']*100:.1f}%  "
          f"win {s_py['win_rate']*100:.0f}%  payoff {s_py['payoff']:.2f}  n {s_py['n_trades']}  util {s_py['pct_invested']*100:.1f}%")

    # 对照: 宽松 entry_signal 同窗口
    s_lo,_ = run_engine(p.filter(test_mask), "entry_signal", use_pyramid=False)
    print(f"  [对照 宽松] ret {s_lo['total_ret']*100:+.2f}%  dd {s_lo['max_dd']*100:.1f}%  n {s_lo['n_trades']}")

    json.dump({"best_calib":best,
               "oos_no_pyr":s_no,"oos_pyr":s_py,"oos_loose":s_lo,
               "split_date":str(split)},
              open("data_cache/l4_strict_wf.json","w"), indent=2, default=str)
    print("\nsaved data_cache/l4_strict_wf.json")

if __name__=="__main__": main()
