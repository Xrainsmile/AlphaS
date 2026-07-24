"""L3 组合回测 · 确认 VCP 突破的「入场 Alpha」扣成本后仍为正
=========================================================
复用：115 只宽基宇宙 + 东方财富全历史（与 P0-3 同口径）
引擎：sepa.engine.run_single（事件驱动 / T+1 / 涨跌停 / 停牌 / 成本+滑点）
信号：
  - 策略  = entry_signal  = stage2_hard_pass & vcp_breakout（标定组合 base40/tight0.9/vol1.8）
  - 基准  = stage2_hard_pass（仅闸门，无入场时机控制）
OOS 方案：扩展窗口 walk-forward（参数已在 P0-3 标定，本回测对参数选择属样本外）
核心问题：entry_signal 组合的净收益是否显著优于 gate-only 组合？若是 → 入场 Alpha 扣成本仍存活。
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import PARAMS as P, SAMPLE_START, SAMPLE_END, CALENDAR_INDEX
import sepa.data as data
import sepa.features as features
import sepa.engine as engine
# 复用 P0-3 的 115 只宽基宇宙（确保面板一致）
from scripts.p0_3_calibrate import fetch_universe


def build_name(sym: str, market_days) -> pl.DataFrame | None:
    df = data.fetch_daily(sym, beg=SAMPLE_START.replace("-", ""), end=SAMPLE_END.replace("-", ""))
    if df is None or df.height < 250:
        return None
    df = features.add_all(df)
    df = data.add_suspension(df, market_days)
    # 同时构造基准信号列（仅闸门）
    df = df.with_columns(pl.col("stage2_hard_pass").alias("sig_gate_only"))
    return df


def aggregate_portfolio(per_name_eq: list[dict], init_equity: float) -> list[tuple]:
    """等权组合：每标的独立子账户(init_equity)，组合权益 = 各标的 norm 权益的均值。
    按统一日期轴对齐（前向填充标的缺失日），得到组合权益曲线。"""
    # 每标的 date->norm_equity
    series = []
    all_dates = set()
    for eq in per_name_eq:
        d = {dt: e / init_equity for dt, e in eq.items()}
        series.append(d)
        all_dates.update(d.keys())
    dates = sorted(all_dates)
    # 每个标的的前向填充序列
    filled = []
    for s in series:
        arr = []
        last = None
        for dt in dates:
            if dt in s:
                last = s[dt]
            arr.append(last if last is not None else 1.0)
        filled.append(arr)
    # 等权均值
    port = [sum(f[i] for f in filled) / len(filled) for i in range(len(dates))]
    return list(zip(dates, port))


def window_return(eq_curve: list[tuple], date_lo) -> float:
    """eq_curve 为 [(date, norm_equity)]，返回 date>=date_lo 区间的组合收益。"""
    sub = [(d, e) for d, e in eq_curve if d >= date_lo]
    if len(sub) < 2:
        return float("nan")
    return sub[-1][1] / sub[0][1] - 1.0


def main():
    init_equity = 1_000_000.0
    syms = fetch_universe()
    print(f"宇宙规模: {len(syms)} 只")

    market_days = data.fetch_calendar(CALENDAR_INDEX).get_column("date")
    print(f"交易日历: {market_days[0]} ~ {market_days[-1]} ({len(market_days)} 日)")

    sig_eq_all: list[dict] = []
    gate_eq_all: list[dict] = []
    sig_trades_all: list = []
    gate_trades_all: list = []

    n_ok = 0
    built: list[pl.DataFrame] = []
    for s in syms:
        df = build_name(s, market_days)
        if df is None:
            continue
        built.append(df)
        n_ok += 1
    print(f"成功回测标的: {n_ok}/{len(syms)}")

    # 含成本：策略信号 + 基准信号
    for df in built:
        t_sig, eq_sig = engine.run_single(df, init_equity=init_equity, params=P,
                                          signal_col="entry_signal")
        t_gate, eq_gate = engine.run_single(df, init_equity=init_equity, params=P,
                                            signal_col="sig_gate_only")
        if not eq_sig or not eq_gate:
            continue
        sig_eq_all.append(dict(eq_sig))
        gate_eq_all.append(dict(eq_gate))
        sig_trades_all.extend(t_sig)
        gate_trades_all.extend(t_gate)

    port_sig = aggregate_portfolio(sig_eq_all, init_equity)
    port_gate = aggregate_portfolio(gate_eq_all, init_equity)

    # ---- 扩展窗口 walk-forward OOS 分段 ----
    dates = sorted({d for d, _ in port_sig})
    n = len(dates)
    K = 4
    bounds = [dates[int(n * (k + 1) / K)] for k in range(K - 1)]
    folds = [(f">= {b}", b) for b in bounds]

    print("\n=== L3 组合回测结果（含 T+1/涨跌停/停牌/成本+滑点）===")
    print("信号: 策略=entry_signal(闸门&VCP突破) | 基准=stage2_hard_pass(仅闸门)")
    print(f"\n{'窗口':>12} | {'策略净收益':>10} | {'基准净收益':>10} | {'净Edge':>10} | {'Edge>0?':>8}")
    full_sig = port_sig[-1][1] / port_sig[0][1] - 1
    full_gate = port_gate[-1][1] / port_gate[0][1] - 1
    print(f"{'全样本':>12} | {full_sig*100:>9.2f}% | {full_gate*100:>9.2f}% | "
          f"{(full_sig-full_gate)*100:>9.2f}% | {'YES' if full_sig>full_gate else 'NO'}")

    edges = []
    for name, b in folds:
        rs = window_return(port_sig, b)
        rg = window_return(port_gate, b)
        edge = rs - rg
        edges.append(edge)
        print(f"{name:>12} | {rs*100:>9.2f}% | {rg*100:>9.2f}% | {edge*100:>9.2f}% | "
              f"{'YES' if rs>rg else 'NO'}")

    n_pos = sum(1 for e in edges if e > 0)
    print(f"\nOOS 分段中净Edge>0 占比: {n_pos}/{len(edges)}")

    # ---- 交易统计 ----
    def trade_stats(trades):
        if not trades:
            return {"n": 0}
        wins = [t for t in trades if t["ret"] > 0]
        losses = [t for t in trades if t["ret"] <= 0]
        wr = len(wins) / len(trades)
        avg_w = sum(t["ret"] for t in wins) / len(wins) if wins else 0
        avg_l = sum(t["ret"] for t in losses) / len(losses) if losses else 0
        payoff = avg_w / abs(avg_l) if avg_l != 0 else float("inf")
        return {
            "n": len(trades), "win_rate": round(wr, 3),
            "avg_win": round(avg_w, 4), "avg_loss": round(avg_l, 4),
            "payoff": round(payoff, 3) if payoff != float("inf") else None,
            "mean_ret": round(sum(t["ret"] for t in trades) / len(trades), 4),
        }

    ss = trade_stats(sig_trades_all)
    gs = trade_stats(gate_trades_all)
    print("\n--- 交易统计 ---")
    print(f"策略(entry_signal): 笔数={ss['n']} 胜率={ss.get('win_rate')} "
          f"均盈={ss.get('avg_win')} 均亏={ss.get('avg_loss')} 盈亏比={ss.get('payoff')} 均值={ss.get('mean_ret')}")
    print(f"基准(gate_only)   : 笔数={gs['n']} 胜率={gs.get('win_rate')} "
          f"均盈={gs.get('avg_win')} 均亏={gs.get('avg_loss')} 盈亏比={gs.get('payoff')} 均值={gs.get('mean_ret')}")

    # ---- 成本拖累（零成本对照，仅策略信号，复用已构建面板）----
    print("\n--- 成本拖累（零成本对照，仅策略信号）---")
    sig_eq_zc: list[dict] = []
    zc = type(P)()
    zc.commission = 0.0; zc.stamp_duty = 0.0; zc.slippage_base = 0.0
    zc.stop_loss = P.stop_loss; zc.time_stop_days = P.time_stop_days
    zc.time_stop_min_move = P.time_stop_min_move; zc.take_profit_partial = P.take_profit_partial
    zc.risk_per_trade = P.risk_per_trade; zc.max_position = P.max_position
    for df in built:
        _, eq = engine.run_single(df, init_equity=init_equity, params=zc, signal_col="entry_signal")
        if eq:
            sig_eq_zc.append(dict(eq))
    if sig_eq_zc:
        port_sig_zc = aggregate_portfolio(sig_eq_zc, init_equity)
        full_zc = port_sig_zc[-1][1] / port_sig_zc[0][1] - 1
        print(f"策略零成本净收益: {full_zc*100:.2f}%  | 含成本: {full_sig*100:.2f}%  "
              f"| 成本拖累: {(full_zc-full_sig)*100:.2f}pct")

    out = {
        "universe_size": len(syms),
        "names_backtested": n_ok,
        "full_signal_ret": full_sig,
        "full_gate_ret": full_gate,
        "net_edge_full": full_sig - full_gate,
        "oos_edges": [{"window": name, "edge": e} for (name, _), e in zip(folds, edges)],
        "n_oos_positive": n_pos,
        "signal_trade_stats": ss,
        "gate_trade_stats": gs,
        "cost_drag_pct": (full_zc - full_sig) if sig_eq_zc else None,
        "signal_zero_cost_ret": full_zc if sig_eq_zc else None,
        "params": {
            "vcp_base_min_days": P.vcp_base_min_days,
            "vcp_last_tightness": P.vcp_last_tightness,
            "vcp_breakout_vol_mult": P.vcp_breakout_vol_mult,
            "commission": P.commission, "stamp_duty": P.stamp_duty,
            "slippage_base": P.slippage_base, "stop_loss": P.stop_loss,
        },
    }
    Path("data_cache/l3_backtest.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\n已保存 data_cache/l3_backtest.json")


if __name__ == "__main__":
    main()
