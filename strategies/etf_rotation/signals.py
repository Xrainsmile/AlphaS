"""
ETF / 指数动量轮动 —— 信号层。

动量分（每月末计算）：
  score = 40% × ret_6m
        + 30% × ret_12m
        + 20% × 距离52周高点得分
        - 10% × 过去60日年化波动率

为降低短期反转影响：
  - ret_6m / ret_12m 均「跳过最近 5 个交易日」（窗口终点取 T-5 交易日）。
  - 排名只在每月末计算，下一交易日成交（由 backtest 执行）。

正趋势定义：过去12个月收益为正 且 收盘价高于趋势均线（默认 5 个月，原为 10 个月，
更快捕捉拐点、降低滞后）。
"""
from __future__ import annotations
import math
import polars as pl

_TD_6M = 126
_TD_12M = 252
_TD_TREND_MA = 105          # 趋势均线：5 个月（原为 10 个月 _TD_10M=210，更快）
_TD_60D = 60
_SKIP = 5  # 跳过最近 5 个交易日


def _hist(df: pl.DataFrame, as_of) -> pl.DataFrame:
    return df.filter(pl.col("date") <= as_of).sort("date")


def _ret_skip(df: pl.DataFrame, as_of, win_td: int):
    """过去 win_td 交易日收益率，窗口终点取 T-5 交易日（跳过短期反转）。"""
    h = _hist(df, as_of)
    n = h.height
    end_idx = n - 1 - _SKIP
    if end_idx < 0:
        return None
    start_idx = end_idx - win_td
    if start_idx < 0:
        return None
    end_p = float(h["close"][end_idx])
    start_p = float(h["close"][start_idx])
    if start_p <= 0:
        return None
    return end_p / start_p - 1.0


def _dist_52w_high(df: pl.DataFrame, as_of):
    """距离52周高点得分 = 当前价 / 52周高点，∈(0,1]，1=创52周新高。"""
    h = _hist(df, as_of)
    n = h.height
    end_idx = n - 1 - _SKIP
    if end_idx < 0:
        return None
    lo = end_idx - _TD_12M
    if lo < 0:
        return None
    window = h["close"][lo:end_idx + 1]
    high = float(window.max())
    cur = float(h["close"][end_idx])
    if high <= 0:
        return None
    return cur / high


def _vol_ann(df: pl.DataFrame, as_of):
    """过去60日年化波动率。"""
    h = _hist(df, as_of)
    n = h.height
    end_idx = n - 1 - _SKIP
    if end_idx < 0:
        return None
    lo = end_idx - (_TD_60D - 1)
    if lo < 0:
        return None
    close = h["close"][lo:end_idx + 1]
    rets = (close / close.shift(1) - 1.0).drop_nulls()
    if rets.len() < 30:
        return None
    return float(rets.std()) * math.sqrt(252)


def _ma_close(df: pl.DataFrame, as_of, win: int):
    h = _hist(df, as_of)
    n = h.height
    if n < win:
        return None
    return float(h["close"][-win:].mean())


def momentum_score(df: pl.DataFrame, as_of):
    """返回 (score|None, components dict)。任一分量缺失则 score=None（不参与排名）。"""
    r6 = _ret_skip(df, as_of, _TD_6M)
    r12 = _ret_skip(df, as_of, _TD_12M)
    d52 = _dist_52w_high(df, as_of)
    v = _vol_ann(df, as_of)
    comp = dict(r6=r6, r12=r12, d52=d52, vol=v)
    if None in (r6, r12, d52, v):
        return None, comp
    score = 0.40 * r6 + 0.30 * r12 + 0.20 * d52 - 0.10 * v
    return score, comp


def trend_positive(df: pl.DataFrame, as_of, ma_td: int = _TD_TREND_MA) -> bool:
    """正趋势：12个月收益>0 且 收盘价>趋势均线（默认 5 个月均线，更快捕捉拐点）。"""
    r12 = _ret_skip(df, as_of, _TD_12M)
    ma = _ma_close(df, as_of, ma_td)
    if r12 is None or ma is None:
        return False
    h = _hist(df, as_of)
    last = float(h["close"][-1])
    return (r12 > 0) and (last > ma)


def rank_assets(scores: dict) -> list:
    """scores: key->score|None。返回降序 asset key 列表（仅含有效 score）。"""
    items = [(k, s) for k, s in scores.items() if s is not None]
    items.sort(key=lambda x: -x[1])
    return [k for k, _ in items]


def allocate(ranked: list, trend_flags: dict) -> dict:
    """按排名与趋势状态输出目标权重（sum=1）。

    排名&趋势状态           配置（去掉 20% 短债地板）
    前两名均正趋势          #1 55% / #2 45%
    仅第一名为正趋势        #1 75% / 短债 25%
    全部为负趋势            短债 80% / 黄金 20%
    """
    if not ranked:
        return {"short_bond": 0.80, "gold": 0.20}
    top1 = ranked[0]
    top2 = ranked[1] if len(ranked) > 1 else None
    t1 = trend_flags.get(top1, False)
    t2 = trend_flags.get(top2, False) if top2 else False
    if t1 and t2:
        return {top1: 0.55, top2: 0.45}
    if t1 and not t2:
        return {top1: 0.75, "short_bond": 0.25}
    return {"short_bond": 0.80, "gold": 0.20}


def select_target(ranked: list, trend_flags: dict, current_holdings: list,
                  max_replace: int):
    """排名缓冲 + 替换上限，决定下一期实际持有的资产集合（≤2 只风险资产）。

    规则：原持仓仍处于前三名时继续持有；跌出前三名才替换；单月最多替换 max_replace 类。
    返回 (holdings: list[<=2], n_replace: int)。
    """
    kept = [h for h in current_holdings if h in ranked[:3]]
    drops = [h for h in current_holdings if h not in kept]
    need = 2 - len(kept)
    picks = []
    if need > 0:
        for k in ranked:
            if k in kept or k in picks:
                continue
            if not trend_flags.get(k, False):
                continue
            picks.append(k)
            if len(picks) >= need:
                break
    new_holdings = kept + picks
    # 替换数 = 离开的 + 新进的
    replace = len(drops) + len(picks)
    if replace > max_replace:
        # 超限：先保住 kept，再按排名补到 max_replace 个
        allowed_new = max(0, max_replace - len(drops))
        picks = picks[:allowed_new]
        new_holdings = kept + picks
        replace = len(drops) + len(picks)
    return new_holdings, replace
