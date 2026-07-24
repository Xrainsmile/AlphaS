"""
ETF / 指数动量轮动 —— 回测引擎。

每月最后一个交易日算信号 → 下一交易日按目标权重调仓（排名缓冲 + 趋势降仓 + 年换手上限）。
组合日收益 = Σ w_i · r_i；调仓日对换手部分收成本。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
import polars as pl

from . import signals as S
from .data import ASSETS


@dataclass
class Params:
    start: str = "2010-01-01"
    end: str = "2026-07-23"
    cost_rate: float = 0.001          # 单边近似成本（佣+滑点），对换手额计收
    max_replace_per_month: int = 2    # 单月最多替换资产类数（spec 硬约束）
    max_replace_per_year: int = 99    # 年度安全护栏（非 spec 约束，默认放开）
    trend_ma_td: int = 105            # 趋势均线周期（交易日）：105≈5月，原为210≈10月（更快）
    dd_guard: float = 0.20            # 组合层回撤保护：当前回撤≥20%强制避险
    dd_release: float = 0.15          # 滞回释放阈值：回撤≤15%才考虑回补（宽滞回防鞭梢）
    dd_release_both: bool = True      # 释放额外要求：当前计划状态为 both（双正趋势）才回补，防抄半山腰
    init_equity: float = 1_000_000.0


def _month_ends(dates) -> list:
    """从已排序的去重日期序列中，取每月最后一个交易日。"""
    import datetime as dt
    seen = {}
    for d in dates:
        ym = (d.year, d.month)
        seen[ym] = d  # 后者覆盖，留下月末
    return sorted(seen.values())


def run_backtest(series: dict[str, pl.DataFrame], p: Params) -> dict:
    # ---- 1. 统一交易日历 + 各资产日收益面板 ----
    frames = []
    for k, df in series.items():
        r = (df.sort("date")
             .with_columns((pl.col("close") / pl.col("close").shift(1) - 1.0)
                           .alias(f"r_{k}"))
             .select(["date", f"r_{k}"]))
        frames.append(r)
    panel = frames[0]
    for r in frames[1:]:
        panel = panel.join(r, on="date", how="outer")
        if "date_right" in panel.columns:
            panel = panel.with_columns(
                pl.coalesce("date", "date_right").alias("date")
            ).drop("date_right")
    all_cols = [f"r_{k}" for k in series]
    sd = pl.lit(p.start).str.strptime(pl.Date, "%Y-%m-%d")
    ed = pl.lit(p.end).str.strptime(pl.Date, "%Y-%m-%d")
    panel = panel.sort("date").filter(pl.col("date") >= sd).filter(pl.col("date") <= ed)
    # 缺失收益填 0（非交易日/停牌），避免组合断裂
    panel = panel.with_columns([pl.col(c).fill_null(0.0) for c in all_cols])

    dates = panel["date"].to_list()
    if not dates:
        raise RuntimeError("无可用交易日（检查数据区间）")

    # ---- 2. 预计算每月末调仓目标 ----
    me_dates = _month_ends(dates)
    # exec 日 = signal 日的下一交易日
    date_idx = {d: i for i, d in enumerate(dates)}
    plans = {}  # exec_date -> dict(target, state, n_replace, year)
    cur_holdings: list = []
    yearly_replace = {}   # year -> 累计替换
    de_risk_year = set() # 发生降仓的年份
    state_per_month = {} # exec_date -> 'both'/'one'/'none'

    for md in me_dates:
        scores = {}
        trends = {}
        for k, df in series.items():
            if not ASSETS[k]["rankable"]:
                continue
            sc, _ = S.momentum_score(df, md)
            scores[k] = sc
            trends[k] = S.trend_positive(df, md, p.trend_ma_td)
        ranked = S.rank_assets(scores)
        # 趋势状态（用于记录/分配参考）
        if ranked:
            t1 = trends.get(ranked[0], False)
            t2 = trends.get(ranked[1], False) if len(ranked) > 1 else False
            state = "both" if (t1 and t2) else ("one" if t1 else "none")
        else:
            state = "none"

        # 单月替换上限（spec 仅约束「单月最多替换两类资产」；年度不做硬性封顶，
        # 靠排名缓冲自然抑制无效换手）。max_replace_per_year 仅作安全护栏。
        yr = md.year
        used = yearly_replace.get(yr, 0)
        remain = max(0, p.max_replace_per_year - used)

        holdings, nrep = S.select_target(ranked, trends, cur_holdings,
                                         max_replace=min(p.max_replace_per_month, remain))
        # 分配权重
        if not holdings:
            target = {"short_bond": 0.80, "gold": 0.20}
            state_per_month[md] = "none"
            de_risk_year.add(yr)
        else:
            pos_hold = [h for h in holdings if trends.get(h, False)]
            if len(pos_hold) >= 2:
                # 双正趋势 → 满仓前二（去掉 20% 短债地板）：55/45
                ordered = [h for h in ranked if h in holdings][:2]
                target = {ordered[0]: 0.55, ordered[1]: 0.45}
                state_per_month[md] = "both"
            elif len(pos_hold) == 1:
                # 单正趋势 → 75% 权益 / 25% 短债（地板降至 25%）
                target = {pos_hold[0]: 0.75, "short_bond": 0.25}
                state_per_month[md] = "one"
            else:
                target = {"short_bond": 0.80, "gold": 0.20}
                state_per_month[md] = "none"
                de_risk_year.add(yr)

        # 执行日
        i = date_idx[md]
        exec_d = dates[i + 1] if i + 1 < len(dates) else None
        if exec_d is not None:
            plans[exec_d] = dict(target=target, n_replace=nrep, year=yr, state=state_per_month[md])
            yearly_replace[yr] = used + nrep
            cur_holdings = list(holdings)

    # ---- 3. 日度模拟 ----
    equity = p.init_equity
    peak = p.init_equity
    weights = {"short_bond": 0.80, "gold": 0.20}   # 当前计划权重（不含保护覆盖）
    applied_w = dict(weights)                       # 实际生效权重（含回撤保护覆盖）
    guard_active = False
    cur_plan_state = "none"
    eq_curve = []
    total_trades = 0
    trade_log = []
    for row in panel.iter_rows(named=True):
        d = row["date"]
        if d in plans:
            plan = plans[d]
            weights = plan["target"]
            cur_plan_state = plan["state"]
            total_trades += plan["n_replace"]
            trade_log.append((d.isoformat(), plan["state"], plan["n_replace"],
                             "+".join(f"{k}:{v:.0%}" for k, v in weights.items())))
        # 组合层回撤保护（滞回）：回撤≥阈值触发；回落到释放阈值且(可选)双正趋势才回补
        cur_dd = (peak - equity) / peak if peak > 0 else 0.0
        if p.dd_guard > 0:
            if not guard_active and cur_dd >= p.dd_guard:
                guard_active = True
            if guard_active:
                rel = (cur_dd <= p.dd_release) and \
                      (not p.dd_release_both or cur_plan_state == "both")
                if rel:
                    guard_active = False
        eff_w = ({"short_bond": 0.80, "gold": 0.20} if guard_active else weights)
        # 实际生效权重变化 → 计换手成本
        if eff_w != applied_w:
            turn = sum(abs(eff_w.get(k, 0.0) - applied_w.get(k, 0.0))
                       for k in set(eff_w) | set(applied_w)) / 2.0
            equity *= (1.0 - turn * p.cost_rate)
            applied_w = dict(eff_w)
        # 当日组合收益
        day_ret = 0.0
        for k, df in series.items():
            day_ret += eff_w.get(k, 0.0) * row[f"r_{k}"]
        equity *= (1.0 + day_ret)
        peak = max(peak, equity)
        eq_curve.append((d, equity))

    # ---- 4. 指标 ----
    eq_df = pl.DataFrame(eq_curve, schema=["date", "equity"], orient="row").sort("date")
    start_eq = eq_df["equity"][0]
    end_eq = eq_df["equity"][-1]
    n_days = max(1, (eq_df["date"][-1] - eq_df["date"][0]).days)
    years = n_days / 365.25
    cagr = (end_eq / start_eq) ** (1 / years) - 1 if start_eq > 0 else 0.0
    # 回撤
    peak = eq_df["equity"][0]
    mdd = 0.0
    for e in eq_df["equity"]:
        peak = max(peak, e)
        mdd = min(mdd, e / peak - 1)
    # 夏普（日收益年化）
    rets = eq_df["equity"].shift(1)
    daily = (eq_df["equity"] / rets - 1.0).drop_nulls()
    vol = float(daily.std()) * (252 ** 0.5) if daily.len() > 1 else 0.0
    sharpe = (cagr - 0.02) / vol if vol > 0 else 0.0
    # 年度收益
    eq_df = eq_df.with_columns(pl.col("date").dt.year().alias("yr"))
    yearly = []
    for key, g in eq_df.group_by("yr"):
        y = key[0]
        g = g.sort("date")
        yc = g["equity"][-1] / g["equity"][0] - 1
        yearly.append((int(y), round(float(yc) * 100, 2)))
    yearly.sort()

    return dict(
        start=eq_df["date"][0].isoformat(), end=eq_df["date"][-1].isoformat(),
        cagr=round(cagr * 100, 2), max_dd=round(mdd * 100, 2), sharpe=round(sharpe, 3),
        total_trades=total_trades, final_equity=round(end_eq, 0),
        yearly=yearly, trade_log=trade_log, n_years=round(years, 1),
        de_risk_years=sorted(de_risk_year),
        # 供 benchmark 模块使用（与交易/持仓一并参与复现性断言）
        equity_curve=[(d.isoformat(), float(e)) for d, e in zip(eq_df["date"], eq_df["equity"])],
        daily_ret=list(daily.drop_nulls().cast(pl.Float64)),
        dates=[d.isoformat() for d in eq_df["date"]],
    )
