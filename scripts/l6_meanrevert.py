#!/usr/bin/env python3
"""
l6_meanrevert.py — 在 SEPA 回测引擎上做「均值回归」风格调优（朝 20% 目标）。

背景（2026-07-20 已证伪结论）:
  SEPA 突破体系(VCP/RS领头羊/eps动量)在 A 股全市场为负期望(全市场 entry_signal -45.5%)，
  115只 +8.19% 是生存者偏差(单笔 sz300450 占114%)。唯一亮点是「均值回归」CALIB +16.59%，
  但 TEST -99%(接了退市垃圾飞刀)。本脚本目标: 在严格质量门下把均值回归做成稳健正期望。

信号设计（均值回归 = 急跌后博反弹）:
  dd20 = 1 - close / rolling_max(high,20)        # 距20日高点回撤
  signal = (dd20 in [band_lo, band_hi])           # 真实回调(非垃圾阴跌、非浅调)
           & quality_gate                         # 避开退市/垃圾(基本面或相对强度门)
           & (close > trash_floor)                # 价格>阈值，排除仙股/退市仙股
           & (not is_suspended)
退出沿用引擎: 紧止损 + 短持有期时间止损 + 反弹卖半(take_profit_partial)。

用法:
  python3 scripts/l6_meanrevert.py                # 默认扫描若干 (band, gate) 组合
  python3 scripts/l6_meanrevert.py --band 0.15 0.40 --gate eps   # 单组合
  python3 scripts/l6_meanrevert.py --split 2018-01-01            # 指定 walk-forward 分界
"""
import os, sys, json, time, argparse, datetime as dt
import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import PARAMS as P
import sepa.engine as engine
import sepa.features as features
import sepa.reporting as reporting

PANEL = os.path.join(ROOT, "data_cache", "l5_panel.parquet")
OUT = os.path.join(ROOT, "data_cache", "l6_mr_sweep.json")


def build_features(panel: pl.DataFrame) -> pl.DataFrame:
    panel = panel.sort(["symbol", "date"])
    panel = panel.with_columns([
        pl.col("high").rolling_max(window_size=20).over("symbol").alias("maxhi20"),
        (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("prev_ret"),
    ])
    panel = panel.with_columns(
        (1 - pl.col("close") / pl.col("maxhi20")).alias("dd20")
    )
    return panel


def gate_expr(name):
    if name == "eps":
        return pl.col("eps_accel_ok")
    if name == "rs50":
        return pl.col("rs_pct") >= 0.50
    if name == "rs70":
        return pl.col("rs_pct") >= 0.70
    if name == "stage2":
        return pl.col("stage2_hard_pass")
    if name == "none":
        return pl.lit(True)
    raise ValueError(name)


def make_signal(panel, mode, band_lo, band_hi, gate, trash_floor=2.0):
    base = gate_expr(gate) & (pl.col("close") > trash_floor) & (~pl.col("is_suspended").fill_null(False))
    if mode == "dd":
        sig = (pl.col("dd20") >= band_lo) & (pl.col("dd20") <= band_hi) & base
    elif mode == "crash":
        # 前一日收益率在 [band_lo, band_hi]（负值区间），即急跌次日反转
        sig = (pl.col("prev_ret") >= band_lo) & (pl.col("prev_ret") <= band_hi) & base
    else:
        raise ValueError(mode)
    return panel.with_columns(sig.alias("mr_signal"))


def mr_params(mode):
    """均值回归专用参数: 紧止损、短持有、反弹卖半、禁用趋势类退出/抑制。"""
    P.stop_loss = -0.06
    P.time_stop_days = 8 if mode == "dd" else 1
    P.time_stop_min_move = 0.0
    P.take_profit_partial = 0.08 if mode == "dd" else 0.0
    P.trail_stop_pct = 0.0
    P.ema50_break_buffer = 1.0          # 禁用 ema50 破位(均值回归本就低于EMA50)
    P.dist_suppress_thresh = 999        # 禁用派发日抑制(那是突破体系的逻辑)
    P.use_breakeven = False
    P.use_pyramid = False
    P.max_position = 0.20
    P.risk_per_trade = 0.015
    P.stop_mode = "fixed"
    return P


def run_combo(panel, mode, band_lo, band_hi, gate, split, dd_limit=None, regime=False):
    feats = build_features(panel)
    sig_panel = make_signal(feats, mode, band_lo, band_hi, gate)
    sig_syms = sig_panel.filter(pl.col("mr_signal"))["symbol"].unique().to_list()
    if not sig_syms:
        return None
    sub = sig_panel.filter(pl.col("symbol").is_in(sig_syms))
    calib = sub.filter(pl.col("date") < split)
    test = sub.filter(pl.col("date") >= split)
    params = mr_params(mode)

    def run(p):
        if p.height == 0:
            return ({"n_trades": 0, "total_ret": None, "max_dd": None,
                     "win_rate": None, "payoff": None, "pct_invested": 0.0}, [], [], [])
        p2 = features.add_regime_layer(p) if regime else p
        t, eq, np_ = engine.run_portfolio(
            p2, 1_000_000.0, params, "mr_signal", 10, use_trail=False,
            portfolio_dd_limit=dd_limit,
            exposure_col=("market_exposure_coef" if regime else None),
        )
        return (engine.summarize_portfolio(t, eq, 1_000_000.0, np_), t, eq, np_)

    sc, tc, ec, npc = run(calib)
    st, tt, et, npt = run(test)
    return {
        "mode": mode, "band": [band_lo, band_hi], "gate": gate, "split": str(split),
        "n_sig_syms": len(sig_syms),
        "CALIB": sc, "TEST": st,
        "CALIB_t": tc, "TEST_t": tt, "CALIB_eq": ec, "TEST_eq": et,
        "CALIB_np": npc, "TEST_np": npt,
        "dd_limit": dd_limit, "regime": regime,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", nargs=2, type=float, default=None)
    ap.add_argument("--gate", default=None)
    ap.add_argument("--mode", default="dd", choices=["dd", "crash"])
    ap.add_argument("--split", default="2018-01-01")
    ap.add_argument("--trash", type=float, default=2.0)
    ap.add_argument("--dd-limit", type=float, default=None,
                    help="组合层回撤熔断阈值(如0.15=超15%暂停新仓并减半已有仓位)")
    ap.add_argument("--regime", action="store_true",
                    help="启用指数择时(5档暴露调节器)作为 max_positions/risk 逐日乘子")
    ap.add_argument("--no-report", action="store_true",
                    help="关闭 TEST 段详细归因报告(reporting.py)")
    args = ap.parse_args()
    split = dt.datetime.strptime(args.split, "%Y-%m-%d").date()

    t0 = time.time()
    print(f"[load] {PANEL}", flush=True)
    panel = pl.read_parquet(PANEL)
    print(f"[loaded] {panel.height} rows {panel['symbol'].n_unique()} symbols  "
          f"date {panel['date'].min()}..{panel['date'].max()}", flush=True)

    if args.band:
        combos = [(args.band[0], args.band[1], args.gate or "eps")]
    else:
        if args.mode == "crash":
            bands = [(-0.11, -0.095), (-0.11, -0.07), (-0.11, 0.0)]
        else:
            bands = [(0.15, 0.40), (0.20, 0.45), (0.10, 0.30), (0.25, 0.50)]
        gates = ["eps", "rs50", "rs70", "none"]
        combos = [(b[0], b[1], g) for b in bands for g in gates]

    results = []
    do_report = not args.no_report
    for (lo, hi, g) in combos:
        r = run_combo(panel, args.mode, lo, hi, g, split, dd_limit=args.dd_limit, regime=args.regime)
        if r is None:
            print(f"[skip] band={lo},{hi} gate={g} 无信号", flush=True)
            continue
        c, t = r["CALIB"], r["TEST"]
        tag = f"[band {lo:.2f}-{hi:.2f} gate={g}" + \
              (f" dd={args.dd_limit}" if args.dd_limit else "") + \
              (f" regime" if args.regime else "") + "]"
        print(tag, flush=True)
        print(f"   CALIB ret={c['total_ret']*100:+.2f}% dd={c['max_dd']*100:.1f}% "
              f"win={c['win_rate']*100 if c['win_rate'] else 0:.0f}% "
              f"pay={c['payoff']} n={c['n_trades']} util={c['pct_invested']*100:.0f}%", flush=True)
        print(f"   TEST  ret={t['total_ret']*100:+.2f}% dd={t['max_dd']*100:.1f}% "
              f"win={t['win_rate']*100 if t['win_rate'] else 0:.0f}% "
              f"pay={t['payoff']} n={t['n_trades']} util={t['pct_invested']*100:.0f}%", flush=True)
        if do_report and r["TEST_t"]:
            _syms = sorted({t.get("symbol") for t in r["TEST_t"] if t.get("symbol")})
            _sector = reporting.build_sector_map(_syms)
            reporting.report(r["TEST_t"], r["TEST_eq"], r["TEST_np"], 1_000_000.0,
                             sector_map=_sector,
                             title=f"TEST归因 · {args.mode}/{g} band[{lo},{hi}]")
        results.append(r)

    with open(OUT, "w") as f:
        json.dump(results, f, default=str, indent=2)
    print(f"\n[done] {len(results)} combos in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
