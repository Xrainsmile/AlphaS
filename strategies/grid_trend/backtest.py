"""回测引擎：趋势过滤网格（trend-grid）。

核心思想（区别于 SEPA 动量、也区别于股息防御）：
- 用均线判定「趋势」：长期均线(ma_long)斜率 + 均线排列决定 多/空/震荡 三态。
- 只在「多头」状态启动网格：围绕长期均线(或当前价)做中枢，按百分比间距布上下档位。
- 网格做「仓位分层 / 均值回归」：价格跌到下一档 -> 买入 1 份(tranche)；
  涨回上一档 -> 卖出 1 份(落袋)；中枢随均线/价格上移 -> 自然"让利润奔跑"并逐步加仓。
- 「空头」状态 -> 清仓离场（趋势滤网，避免网格在下跌市里不断接飞刀）。
- 硬止损：价格跌破网格下沿(超过 n_lines+1 档) -> 强制清仓（趋势滤网兜底）。

工程约束（与 SEPA 一致）：T+1、涨跌停不成交、停牌冻结、前复权一致、成本(佣金万2.5+印花0.05%卖+滑点)。
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import polars as pl

from . import data as D


@dataclass
class GridParams:
    grid_pct: float = 0.05        # 网格间距（百分比）
    n_lines: int = 6              # 中枢上下各 n_lines 档（带宽 = n_lines*grid_pct）
    sell_cap_lines: int = 6       # 涨过该档才开始"卖在反弹"(均值回归落袋)；设很大=只买不卖(让利润奔跑)
    max_tranches: int = 6         # 单标的网格最大份数
    ma_long: int = 120            # 趋势中枢/滤网用的长期均线
    ma_mid: int = 60
    ma_short: int = 20
    slope_thresh: float = 0.0     # 长期均线斜率阈值（> thresh 多头，< -thresh 空头）
    comm: float = 0.00025         # 佣金 万2.5
    stamp: float = 0.0005         # 印花税 卖 0.05%
    slip: float = 0.001           # 滑点 0.1%
    min_bars: int = 250           # 标的最小样本数
    budget: float = 0.0           # 每标的分配资金（run 时按组合规模设定）


def simulate_symbol(
    dates, op, hi, lo, cl, lu, ld, susp, regime, P: GridParams, budget: float
):
    """对单标的前复权序列做事件驱动回测，返回 (权益曲线, 成交笔数, 已实现盈亏)。"""
    n = cl.shape[0]
    spacing = P.grid_pct
    cash = budget
    qty = 0.0
    avg = 0.0
    center = 0.0
    tq = 0.0          # 每份股数
    active = False
    last_bucket = 0
    held = 0
    pending = 0       # 0无 / 1买 / -1卖 / 2清仓（均于次日均价成交，T+1）
    eq = np.empty(n, dtype=float)
    trades = 0
    realized = 0.0

    for i in range(n):
        o = op[i]
        c = cl[i]
        rg = regime[i]
        if rg != rg:  # NaN -> 视为震荡
            rg = 0

        # ---- 执行上一根收盘产生的挂单（T+1，次日均价）----
        if pending != 0:
            if susp[i]:
                pending = 0  # 停牌：撤销挂单，避免复牌后按陈旧信号成交
            else:
                if pending == 1 and not lu[i] and tq > 0:
                    fill = o * (1 + P.slip)
                    cost = tq * fill * (1 + P.comm)
                    if cost <= cash + 1e-9:
                        qty += tq
                        cash -= cost
                        avg = (avg * (qty - tq) + fill * tq) / qty if (qty - tq) > 1e-12 else fill
                        held += 1
                        trades += 1
                elif pending == -1 and not ld[i] and held > 0:
                    fill = o * (1 - P.slip)
                    proceeds = tq * fill * (1 - P.comm - P.stamp)
                    realized += (fill - avg) * tq
                    qty -= tq
                    cash += proceeds
                    held -= 1
                    trades += 1
                    if qty < 1e-9:
                        qty = 0.0
                elif pending == 2 and not ld[i] and qty > 0:
                    fill = o * (1 - P.slip)
                    proceeds = qty * fill * (1 - P.comm - P.stamp)
                    realized += (fill - avg) * qty
                    cash += proceeds
                    qty = 0.0
                    held = 0
                    active = False
                    avg = 0.0
                    trades += 1
                pending = 0

        # ---- 本根收盘决策下一根挂单 ----
        if not active:
            if rg == 1:  # 多头 -> 启动网格
                center = c
                tq = (budget / P.max_tranches) / center
                active = True
                held = 0
                last_bucket = 0
                pending = 1  # 先建首份底仓
        else:
            if rg == -1:
                pending = 2  # 空头 -> 趋势离场
            else:
                bucket = math.floor((c - center) / spacing)
                if bucket <= -(P.n_lines + 1) and held > 0:
                    pending = 2  # 跌破网格下沿：硬止损
                elif bucket < last_bucket and held < P.max_tranches:
                    pending = 1
                elif bucket > last_bucket and held > 0 and bucket <= P.sell_cap_lines:
                    pending = -1
                last_bucket = bucket

        eq[i] = cash + qty * c

    return eq, trades, realized


def _to_arrays(sub: pl.DataFrame):
    return (
        sub["date"].to_numpy(),
        sub["open"].to_numpy(),
        sub["high"].to_numpy(),
        sub["low"].to_numpy(),
        sub["close"].to_numpy(),
        sub["is_limit_up"].to_numpy(),
        sub["is_limit_down"].to_numpy(),
        sub["is_suspended"].to_numpy(),
        sub["regime"].to_numpy().astype(float),
    )


def run(panel: pl.DataFrame, symbols: list[str], P: GridParams, total_equity: float = 1_000_000.0,
        parts: dict | None = None):
    """对一篮子标的运行趋势网格，组合等权分配资金（每标的总资金/标的数）。

    返回 (master_dates, 组合权益曲线, 每标统计列表)。
    parts 可外部传入以避免重复 partition_by（优化器用）。
    """
    if parts is None:
        parts = panel.partition_by("symbol", as_dict=True, maintain_order=False)
        parts = {k[0] if isinstance(k, tuple) else k: v for k, v in parts.items()}
    used = [s for s in symbols if s in parts and parts[s].height >= P.min_bars]
    if not used:
        raise RuntimeError("无可用标的（样本数不足）")
    budget = total_equity / len(used)
    P.budget = budget

    master = panel["date"].unique().sort().to_numpy()
    midx = np.searchsorted(master, np.array([], dtype=master.dtype))  # placeholder
    eq_total = np.zeros(len(master), dtype=float)
    stats = []

    for s in used:
        sub = parts[s].sort("date")
        dates, op, hi, lo, cl, lu, ld, susp, regime = _to_arrays(sub)
        eq, trades, realized = simulate_symbol(dates, op, hi, lo, cl, lu, ld, susp, regime, P, budget)
        idx = np.searchsorted(master, dates)
        full = np.full(len(master), budget, dtype=float)
        full[idx] = eq
        eq_total += full
        stats.append({"symbol": s, "trades": trades, "realized": realized,
                      "final_equity": eq[-1], "budget": budget})

    return master, eq_total, stats


def metrics(master, eq):
    eq = np.asarray(eq, dtype=float)
    total_ret = eq[-1] / eq[0] - 1.0
    days = (master[-1] - master[0]) / np.timedelta64(1, "D")
    years = days / 365.25
    cagr = (eq[-1] / eq[0]) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    runmax = np.maximum.accumulate(eq)
    dd = (eq - runmax) / runmax
    max_dd = float(dd.min())
    return {"total_return": total_ret, "cagr": cagr, "max_drawdown": max_dd, "years": years}
