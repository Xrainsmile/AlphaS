#!/usr/bin/env python3
"""
l6_dd_scan.py — 组合层回撤熔断(portfolio_dd_limit)阈值 walk-forward 扫描。

目的(见 P1·回撤控制待办): dd_limit 单一参数易过拟合，需做 walk-forward
验证阈值(10%/15%/20%)。本脚本只加载一次 l5_panel，对「最佳均值回归组合」
(dd 模式, band 0.15-0.40, gate=eps) 在多个 OOS 分界下，比较
dd_limit ∈ {None, 0.10, 0.15, 0.20} 的 CALIB/TEST 收益与回撤。

关键: 信号(mr_signal)与特征只算一次，4 个 dd 阈值复用同一信号分别跑组合回测，
避免重复 build_features。

用法:
  python3 scripts/l6_dd_scan.py
"""
import os, sys, time, datetime as dt
import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import importlib.util
spec = importlib.util.spec_from_file_location("l6", os.path.join(ROOT, "scripts", "l6_meanrevert.py"))
l6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l6)
import sepa.engine as engine

PANEL = l6.PANEL
DD_LIMITS = [None, 0.10, 0.15, 0.20]
# (band_lo, band_hi, gate, split) —— 多 OOS 分界做 walk-forward
FOLDS = [
    (0.15, 0.40, "eps", "2016-01-01"),
    (0.15, 0.40, "eps", "2018-01-01"),
]


def main():
    t0 = time.time()
    print(f"[load] {PANEL}", flush=True)
    panel = pl.read_parquet(PANEL)
    print(f"[loaded] {panel.height} rows {panel['symbol'].n_unique()} symbols", flush=True)

    feats = l6.build_features(panel)  # 特征只算一次

    for (lo, hi, g, split_s) in FOLDS:
        split = dt.datetime.strptime(split_s, "%Y-%m-%d").date()
        sig = l6.make_signal(feats, "dd", lo, hi, g)
        syms = sig.filter(pl.col("mr_signal"))["symbol"].unique().to_list()
        if not syms:
            print(f"\n=== band[{lo},{hi}] gate={g} split={split_s}: 无信号，跳过 ===")
            continue
        sub = sig.filter(pl.col("symbol").is_in(syms))
        calib = sub.filter(pl.col("date") < split)
        test = sub.filter(pl.col("date") >= split)
        params = l6.mr_params("dd")
        print(f"\n=== band[{lo},{hi}] gate={g} split={split_s} | "
              f"sig_syms={len(syms)} CALIB={calib.height} TEST={test.height} ===", flush=True)
        print(f"  {'dd':<6}{'CALIB_ret':>11}{'CALIB_dd':>10}{'CALIB_n':>9}"
              f"{'TEST_ret':>11}{'TEST_dd':>10}{'TEST_n':>9}{'TEST_util':>11}", flush=True)

        def run(p):
            if p.height == 0:
                return None
            t, eq, np_ = engine.run_portfolio(
                p, 1_000_000.0, params, "mr_signal", 10, use_trail=False,
                portfolio_dd_limit=dd, exposure_col=None)
            return engine.summarize_portfolio(t, eq, 1_000_000.0, np_)

        for dd in DD_LIMITS:
            c = run(calib)
            ts = run(test)
            if c is None or ts is None:
                print(f"  {str(dd):<6} 无数据", flush=True)
                continue
            print(f"  {str(dd):<6}{c['total_ret']*100:>+10.2f}%{c['max_dd']*100:>9.1f}%"
                  f"{c['n_trades']:>9}{ts['total_ret']*100:>+10.2f}%{ts['max_dd']*100:>9.1f}%"
                  f"{ts['n_trades']:>9}{ts['pct_invested']*100:>10.0f}%", flush=True)

    print(f"\n[done] dd_limit walk-forward scan in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
