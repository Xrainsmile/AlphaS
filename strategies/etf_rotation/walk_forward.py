"""
ETF 动量轮动 —— 滚动 / walk-forward 样本外（OOS）验证。

目标：验证 V2.1 固定参数（trend_ma_td=105, dd_guard=0.20, dd_release=0.15,
dd_release_both=True）不是「全样本过拟合」，而是跨时段稳健。

方法（无偷窥的 walk-forward）：
  1. 把历史切成连续的「训练窗(可选参数复核) → 样本外窗(固定参数实盘)」对。
  2. 默认：训练窗 3 年用于「参数稳定性复核」（在该窗内扫 trend_ma_td/dd_guard，
     报告最优参数与固定参数之差），样本外窗 1 年直接套用 V2.1 固定参数累积净值。
  3. 累积 OOS 净值曲线 → 计算 OOS 全样本 CAGR / 最大回撤 / 夏普，并与
     「全样本一次性拟合」的 in-sample 数字对比，量化过拟合程度。

关键约束：样本外窗**绝不使用**未来信息；每月调仓信号仅用截至当月的过去数据
（引擎本身已保证，walk-forward 仅控制窗口切片边界）。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
import polars as pl

from . import data as D
from . import signals as S
from .backtest import Params, run_backtest

# V2.1 固定参数（被视为"已发布的实盘参数"，walk-forward 中样本外恒定套用）
FIXED = dict(trend_ma_td=105, dd_guard=0.20, dd_release=0.15, dd_release_both=True,
             cost_rate=0.001, max_replace_per_month=2, max_replace_per_year=99)


@dataclass
class WFSegment:
    train_start: str
    train_end: str
    oos_start: str
    oos_end: str
    oos_cagr: float
    oos_max_dd: float
    oos_sharpe: float
    best_params_in_train: dict = field(default_factory=dict)
    fixed_param_ok: bool = True  # 固定参数在该训练窗内是否接近最优


def _year_offset(d: date, dy: int) -> date:
    y = d.year + dy
    m, day = d.month, d.day
    # 简单处理 2/29
    if m == 2 and day == 29 and (y % 4 != 0 or (y % 100 == 0 and y % 400 != 0)):
        day = 28
    return date(y, m, day)


def _month_offset(d: date, dm: int) -> date:
    """日期加减 dm 个月（日取月末下限）。"""
    m = d.month - 1 + dm
    y = d.year + m // 12
    m = m % 12 + 1
    # 日截断到该月最后一天
    import calendar
    last = calendar.monthrange(y, m)[1]
    return date(y, m, min(d.day, last))


def _train_best(series: dict, start: str, end: str) -> tuple[dict, float]:
    """在训练窗内扫参数，返回 (最优参数字典, 最优CAGR)。"""
    best = None
    best_cagr = -1e9
    for tma in [84, 105, 126]:        # 4/5/6 月均线
        for g in [0.15, 0.18, 0.20, 0.23]:
            r = run_backtest(series, Params(
                start=start, end=end, trend_ma_td=tma, dd_guard=g,
                dd_release=min(0.15, g - 0.05), dd_release_both=True))
            if r["cagr"] > best_cagr:
                best_cagr = r["cagr"]
                best = dict(trend_ma_td=tma, dd_guard=g)
    return best, best_cagr


def run_walk_forward(series: dict, overall_start: str = "2012-01-01",
                     overall_end: str = "2026-07-23",
                     train_years: int = 3, oos_months: int = 6,
                     step_months: int = 6) -> dict:
    """执行 walk-forward（滑动 OOS）。

    每个 OOS 段：训练窗 = [cur-train_years, cur)，OOS 窗 = [cur, cur+oos_months)。
    固定参数恒定套用（测泛化）；同时记录该训练窗内最优参数，作为「理论上限」参照，
    二者 OOS 差距即过拟合度量。OOS 段滑动覆盖全部历史，无重叠拼接净值。
    """
    sd = date.fromisoformat(overall_start)
    ed = date.fromisoformat(overall_end)

    # 训练窗起点必须 ≥ overall_start（保证训练数据存在）
    cur = _year_offset(sd, train_years)
    segments: list[WFSegment] = []
    cum_factor = 1.0
    oos_dates: list[str] = []
    oos_factors: list[float] = []
    # 过拟合上限：每窗用各自训练最优参数跑 OOS 的累积因子
    cum_factor_opt = 1.0
    oos_factors_opt: list[float] = []

    while True:
        oos_end = _month_offset(cur, oos_months)
        if oos_end > ed:
            break
        tr_s = _year_offset(cur, -train_years).isoformat()
        tr_e = cur.isoformat()
        os_s, os_e = cur.isoformat(), oos_end.isoformat()

        # 训练窗参数复核（不用于 OOS 调参，仅记录 + 计算上限）
        best, _ = _train_best(series, tr_s, tr_e)
        # OOS：固定参数（泛化测试）
        r_fixed = run_backtest(series, Params(start=os_s, end=os_e, **FIXED))
        # OOS：训练最优参数（理论上限）
        r_opt = run_backtest(series, Params(
            start=os_s, end=os_e, trend_ma_td=best["trend_ma_td"],
            dd_guard=best["dd_guard"], dd_release=min(0.15, best["dd_guard"] - 0.05),
            dd_release_both=True))

        fixed_ok = (best.get("trend_ma_td") == FIXED["trend_ma_td"]
                    and abs(best.get("dd_guard", 0) - FIXED["dd_guard"]) < 1e-6)

        seg = WFSegment(tr_s, tr_e, os_s, os_e, r_fixed["cagr"], r_fixed["max_dd"],
                        r_fixed["sharpe"], best, fixed_ok)
        segments.append(seg)

        # 拼接 OOS 净值因子（固定参数）
        if r_fixed["equity_curve"]:
            eq0 = r_fixed["equity_curve"][0][1]
            for d, e in r_fixed["equity_curve"]:
                if not oos_dates or d != oos_dates[-1]:
                    oos_dates.append(d)
                    oos_factors.append(cum_factor * (e / eq0))
            cum_factor *= (r_fixed["equity_curve"][-1][1] / eq0)
        # 拼接（训练最优参数上限）
        if r_opt["equity_curve"]:
            eq0o = r_opt["equity_curve"][0][1]
            opt_dates = [d for d, _ in r_opt["equity_curve"]]
            for k, (d, e) in enumerate(r_opt["equity_curve"]):
                if k == 0 or d != opt_dates[k - 1]:
                    oos_factors_opt.append(cum_factor_opt * (e / eq0o))
            cum_factor_opt *= (r_opt["equity_curve"][-1][1] / eq0o)

        cur = _month_offset(cur, step_months)  # 滑动

    # OOS 全样本指标（固定参数）
    def _agg(factors, dates):
        if not factors:
            return 0.0, 0.0, 0.0
        years = (date.fromisoformat(dates[-1]) - date.fromisoformat(dates[0])).days / 365.25
        cagr = (factors[-1] / factors[0]) ** (1 / years) - 1 if years > 0 else 0.0
        peak, mdd = factors[0], 0.0
        for f in factors:
            peak = max(peak, f)
            mdd = min(mdd, f / peak - 1)
        return round(cagr * 100, 2), round(mdd * 100, 2), round(years, 1)

    oos_cagr, oos_mdd, oos_years = _agg(oos_factors, oos_dates)
    opt_cagr, _, _ = _agg(oos_factors_opt, oos_dates)
    is_r = run_backtest(series, Params(start=overall_start, end=overall_end, **FIXED))

    return dict(
        segments=segments,
        oos_cagr=oos_cagr,
        oos_max_dd=oos_mdd,
        oos_years=oos_years,
        oos_n_segments=len(segments),
        opt_oos_cagr=opt_cagr,          # 每窗用训练最优参数的 OOS 上限
        overfit_gap=round(opt_cagr - oos_cagr, 2),  # 过拟合度量（越小越稳健）
        in_sample_cagr=is_r["cagr"],
        in_sample_max_dd=is_r["max_dd"],
        in_sample_sharpe=is_r["sharpe"],
    )


def format_wf(res: dict) -> str:
    lines = ["── Walk-Forward 样本外验证（V2.1 固定参数，滑动 OOS）──",
             f"  段数: {res['oos_n_segments']}   OOS 覆盖: {res['oos_years']} 年",
             f"  OOS 固定参数 CAGR: {res['oos_cagr']}%    OOS 最大回撤: {res['oos_max_dd']}%",
             f"  OOS 训练最优上限 CAGR: {res['opt_oos_cagr']}%   (过拟合差距: {res['overfit_gap']} pt)",
             f"  IS  全样本 CAGR: {res['in_sample_cagr']}%   最大回撤: {res['in_sample_max_dd']}%   夏普: {res['in_sample_sharpe']}",
             f"  OOS vs IS CAGR 衰减: {round(res['oos_cagr'] - res['in_sample_cagr'], 2)} pt",
             "  逐段 (训练窗→OOS窗 | OOS CAGR | OOS DD | 训练最优参数 | 固定≈最优?)"]
    for s in res["segments"]:
        bp = s.best_params_in_train
        bp_s = f"tma={bp.get('trend_ma_td')},g={bp.get('dd_guard')}" if bp else "n/a"
        lines.append(f"    {s.train_start[:7]}~{s.train_end[:7]} → {s.oos_start[:7]}~{s.oos_end[:7]} | "
                     f"{s.oos_cagr:+.1f}% | {s.oos_max_dd:.1f}% | {bp_s} | {'Y' if s.fixed_param_ok else 'N'}")
    return "\n".join(lines)
