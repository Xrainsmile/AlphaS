"""组合回测：每月评分、每季度调仓、持有20-30只、行业权重上限、低换手。

工程约束（同 SEPA）：T+1、涨跌停不成交、停牌冻结、前复权一致、成本(佣金万2.5+印花0.05%卖+滑点0.1%)。
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import polars as pl

from . import score as S


@dataclass
class LVQParams:
    n_hold: int = 25
    industry_cap: float = 0.30     # 单行业最大权重占比 -> 每行业最多 max(1,int(cap*N)) 只
    rebalance_months: tuple = (3, 6, 9, 12)
    comm: float = 0.00025
    stamp: float = 0.0005
    slip: float = 0.001
    total_equity: float = 1_000_000.0


def _pivot(sub: pl.DataFrame, col: str, fill_zero: bool = False) -> tuple[np.ndarray, list[str], list]:
    w = sub.select(["date", "symbol", col]).pivot(values=col, index="date", on="symbol").sort("date")
    dates = w["date"].to_list()
    syms = [c for c in w.columns if c != "date"]
    # 价格类：仅前向填充（保留上市前的 NaN 以便识别未上市）；布尔类：再补 0
    wf = w.drop("date").fill_null(strategy="forward")
    if fill_zero:
        wf = wf.fill_null(0.0)
    arr = wf.to_numpy().astype(float)
    return arr, syms, dates


def run(panel: pl.DataFrame, pit_universe: dict, fund: dict, dps: dict,
        industry_map: dict, P: LVQParams):
    # 候选集的并集（仅对这些标的建矩阵，降低内存与计算）
    all_symbols = sorted({s for v in pit_universe.values() for s in v})
    if not all_symbols:
        raise RuntimeError("point-in-time 宇宙为空，检查 top_n / 样本区间")
    sub = panel.filter(pl.col("symbol").is_in(all_symbols))
    close_a, syms, master = _pivot(sub, "close")
    open_a, _, _ = _pivot(sub, "open")
    lu_a, _, _ = _pivot(sub, "is_limit_up", fill_zero=True)
    ld_a, _, _ = _pivot(sub, "is_limit_down", fill_zero=True)
    susp_a, _, _ = _pivot(sub, "is_suspended", fill_zero=True)
    vol_a, _, _ = _pivot(sub, "vol120")
    mdd_a, _, _ = _pivot(sub, "maxdd250")
    dvol_a, _, _ = _pivot(sub, "dvol250")
    ld_a2, _, _ = _pivot(sub, "ld250")
    sym_idx = {s: j for j, s in enumerate(syms)}
    n = close_a.shape[0]
    T = len(master)
    assert T == n

    # 再平衡日 = 各季末月最后交易日（与 pit_universe 的键对齐）
    rebal_set = set(pit_universe.keys())
    score_idx = [i for i, dt in enumerate(master)
                 if dt in rebal_set and dt.month in P.rebalance_months]

    shares = {s: 0.0 for s in all_symbols}
    cash = P.total_equity
    equity = np.empty(T, dtype=float)

    # 按候选集计算 lv/price（候选集随再平衡日变化 -> point-in-time）
    def lv_at(i, cand):
        return {s: {"vol120": vol_a[i, sym_idx[s]], "maxdd250": mdd_a[i, sym_idx[s]],
                    "dvol250": dvol_a[i, sym_idx[s]], "ld250": ld_a2[i, sym_idx[s]]}
                for s in cand if not np.isnan(close_a[i, sym_idx[s]])}
    def price_at(i, cand):
        return {s: close_a[i, sym_idx[s]] for s in cand if not np.isnan(close_a[i, sym_idx[s]])}

    pending_target = None  # 下一交易日执行的持仓集合
    trades_total = 0
    held_counts = []

    for i in range(T):
        # 执行上一评分日决定的调仓（T+1，在 i 日开盘）
        if pending_target is not None:
            target = pending_target
            pending_target = None
            # 先卖后买
            for s in all_symbols:
                j = sym_idx[s]
                if s not in target and shares[s] > 0:
                    if not ld_a[i, j] and not susp_a[i, j]:
                        fill = open_a[i, j] * (1 - P.slip)
                        proceeds = shares[s] * fill * (1 - P.comm - P.stamp)
                        cash += proceeds; trades_total += 1; shares[s] = 0.0
            # 用当前权益等权确定每只目标市值（仅对持仓股估值，避免未上市股 NaN 污染）
            held_now = [s for s in all_symbols if shares[s] > 1e-9]
            eq_now = cash + sum(shares[s] * close_a[i, sym_idx[s]] for s in held_now)
            per = eq_now / len(target)
            for s in target:
                j = sym_idx[s]
                if np.isnan(open_a[i, j]) or susp_a[i, j] or lu_a[i, j]:
                    continue
                want = per / (open_a[i, j] * (1 + P.slip))
                have = shares[s]
                if want > have:
                    fill = open_a[i, j] * (1 + P.slip)
                    buy = want - have
                    cost = buy * fill * (1 + P.comm)
                    if cost <= cash + 1e-9:
                        shares[s] = want; cash -= cost; trades_total += 1
                elif want < have:
                    fill = open_a[i, j] * (1 - P.slip)
                    sell = have - want
                    proceeds = sell * fill * (1 - P.comm - P.stamp)
                    shares[s] = want; cash += proceeds; trades_total += 1

        # 评分 + 决定是否在下一交易日调仓（仅在该再平衡日的 point-in-time 候选集内选股）
        if i in score_idx:
            dt = master[i]
            cand = pit_universe[dt]
            if cand:
                lv = lv_at(i, cand); price = price_at(i, cand)
                df = S.score_date(cand, lv, fund, dps, industry_map, price, dt)
                df = df.filter(pl.col("total").is_not_null())
                df = df.sort("total", descending=True)
                sel = []
                cnt = {}
                max_per = max(1, int(P.industry_cap * P.n_hold))
                for r in df.iter_rows(named=True):
                    ind = r["industry"]
                    if cnt.get(ind, 0) >= max_per:
                        continue
                    sel.append(r["symbol"]); cnt[ind] = cnt.get(ind, 0) + 1
                    if len(sel) >= P.n_hold:
                        break
                if sel:
                    pending_target = sel
        held = sum(1 for s in all_symbols if shares[s] > 1e-9)
        held_counts.append(held)
        equity[i] = cash + sum(shares[s] * close_a[i, sym_idx[s]] for s in all_symbols if shares[s] > 1e-9)

    stats = {"trades": trades_total, "avg_holdings": float(np.mean(held_counts)),
             "last_holdings": held_counts[-1]}
    return master, equity, stats


def metrics(master, eq):
    eq = np.asarray(eq, float)
    total_ret = eq[-1] / eq[0] - 1.0
    days = (master[-1] - master[0]) / np.timedelta64(1, "D")
    years = days / 365.25
    cagr = (eq[-1] / eq[0]) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    runmax = np.maximum.accumulate(eq)
    max_dd = float(((eq - runmax) / runmax).min())
    return {"total_return": total_ret, "cagr": cagr, "max_drawdown": max_dd, "years": years}
