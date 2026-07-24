"""
P3 组合层引擎（跨策略复用）。

职责：
  1. 把若干「袖口」（策略/指数/现金）的日度净值序列，按公共交易日对齐。
  2. 按目标权重做**定期再平衡**（默认每年），期间由漂移自然演化。
  3. 输出组合日度净值、CAGR、最大回撤、夏普、年化波动，以及再平衡统计。

设计要点：
  - 袖口净值一律以 1.0 起点（与策略内部净值解耦）。
  - 现金袖口也表示为一条「恒定日收益」净值序列，统一走同一套再平衡逻辑。
  - 再平衡日：从起点起每 `rebalance_period` 个交易日（默认 252≈年）重置为目标权重。
  - 所有指标由组合日度净值直接计算，避免对袖口收益做二次假设。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional


@dataclass
class Sleeve:
    name: str
    dates: list            # list[date]
    nav: list             # list[float]，日度净值，起点 1.0
    kind: str = "asset"   # 'asset' | 'cash'


@dataclass
class PortfolioResult:
    dates: list
    nav: list
    cagr: float
    max_dd: float
    sharpe: float
    ann_vol: float
    rebalance_dates: list = field(default_factory=list)
    weights: dict = field(default_factory=dict)


def _daily_ratio(nav_i, idx_at_prev):
    """袖口 i 在第 idx 个公共交易日相对上一公共交易日的净值比 (1+日收益)。"""
    if idx_at_prev == 0:
        return 1.0
    prev = nav_i[idx_at_prev - 1]
    cur = nav_i[idx_at_prev]
    if prev is None or prev == 0 or cur is None:
        return 1.0
    return cur / prev


def _as_date(x):
    if x is None or isinstance(x, date):
        return x
    return datetime.strptime(x, "%Y-%m-%d").date()


def align_sleeves(sleeves, start=None, end=None):
    """把若干袖口对齐到公共交易日，返回 (common_dates, {name: nav_list})。

    采用交易日交集（inner join），任一袖口缺数据的日子整体剔除，保证再平衡
    时各袖口都有报价。start/end 为 date 或 None，对公共区间做裁剪。
    """
    sets = {}
    start = _as_date(start)
    end = _as_date(end)
    for s in sleeves:
        m = {}
        for d, v in zip(s.dates, s.nav):
            if start is not None and d < start:
                continue
            if end is not None and d > end:
                continue
            m[d] = v
        sets[s.name] = m
    # 交集
    common = None
    for m in sets.values():
        keys = set(m.keys())
        common = keys if common is None else (common & keys)
    common = sorted(common)
    out = {name: [m[d] for d in common] for name, m in sets.items()}
    return common, out


def _metrics(dates, nav):
    if not nav:
        return 0.0, 0.0, 0.0, 0.0
    init, final = nav[0], nav[-1]
    years = (dates[-1] - dates[0]).days / 365.25
    cagr = (final / init) ** (1 / years) - 1 if (years > 0 and init > 0 and final > 0) else 0.0
    # 最大回撤
    peak = nav[0]
    mdd = 0.0
    for e in nav:
        peak = max(peak, e)
        if peak > 0:
            mdd = max(mdd, (peak - e) / peak)
    # 日收益 → 夏普 / 年化波动
    rets = []
    for i in range(1, len(nav)):
        if nav[i - 1] > 0:
            rets.append(nav[i] / nav[i - 1] - 1.0)
    ann_vol = 0.0
    sharpe = 0.0
    if len(rets) >= 2:
        mean_r = sum(rets) / len(rets)
        var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
        std_r = var ** 0.5
        ann_vol = std_r * (252 ** 0.5)
        if std_r > 0:
            rf_d = 0.025 / 252.0
            sharpe = (mean_r - rf_d) / std_r * (252 ** 0.5)
    return cagr, mdd, sharpe, ann_vol


def run_portfolio(weights: dict, sleeves: list, rebalance_period: int = 252,
                  start=None, end=None, label: str = ""):
    """多袖口定期再平衡回测。

    weights: {sleeve_name: 目标权重}（无需归一，内部归一）。
    sleeves:  List[Sleeve]，可含 'cash' 类袖口（已是恒定收益净值）。
    返回 PortfolioResult。
    """
    total_w = sum(weights.values())
    target = {k: v / total_w for k, v in weights.items()}
    # 仅保留在袖口集合里有数据的权重项
    target = {k: v for k, v in target.items() if k in {s.name for s in sleeves}}
    if not target:
        raise ValueError("无任何袖口与 weights 匹配")

    common, navmap = align_sleeves(sleeves, start=start, end=end)
    if len(common) < 2:
        raise RuntimeError(f"公共交易日不足({len(common)})，无法回测")
    names = list(target.keys())
    navs = {n: navmap[n] for n in names}

    port = [1.0]
    hold_w = dict(target)               # 当前组合权重（漂移演化）
    rebal_dates = [common[0]]
    since_rebal = 0
    for idx in range(1, len(common)):
        # 各袖口当日净值比
        ratios = {n: _daily_ratio(navs[n], idx) for n in names}
        pret = sum(hold_w[n] * ratios[n] for n in names)
        if pret <= 0:
            pret = 1e-9
        new_nav = port[-1] * pret
        port.append(new_nav)
        # 漂移更新权重
        for n in names:
            hold_w[n] = hold_w[n] * ratios[n] / pret
        since_rebal += 1
        if since_rebal >= rebalance_period:
            hold_w = dict(target)
            rebal_dates.append(common[idx])
            since_rebal = 0

    cagr, mdd, sharpe, ann_vol = _metrics(common, port)
    return PortfolioResult(dates=common, nav=port, cagr=cagr, max_dd=mdd,
                           sharpe=sharpe, ann_vol=ann_vol,
                           rebalance_dates=rebal_dates, weights=target)
