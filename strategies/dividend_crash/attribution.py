"""
行业与因子归因（P1 分析层，配合 backtest.emit_selection=True 使用）。

目标：把 dividend_crash 的超额收益拆成「行业暴露 / 风格因子暴露 / 真正选股 Alpha」，
回应评审中「必须进行行业和因子归因」「Alpha 不能简单算 CAGR 差」的要求。

输入：run_backtest 在 emit_selection=True 时返回的 selection_events
      = [(选股日, [(symbol, yld, qw), ...]), ...]

输出（summary）：
  - 风格因子（篮子层面，时间平均）：
      * 平均股息率（高股息暴露）
      * 平均 PB（价值暴露；越低越 value）
      * 平均 ROE（质量暴露）
      * 平均 FCF 覆盖率（分红质量）
      * 平均个股权重集中度（HHI）
  - 行业暴露（若提供行业映射）：
      * 每期行业权重 vs 基准行业权重（需外部基准权重）
      * 行业集中度 HHI、最大行业权重
  - 选股 Alpha（因子回归）：
      * 给定风格/行业因子日收益序列，对策略日收益做 OLS，
        截距即不可由因子解释的 Alpha（见 factor_regression）。
        因子序列需由调用方提供（如 benchmark 模块的风格指数），
        缺省时仅输出描述性统计。

数据依赖：行业映射需联网（akshare）；缺失时优雅降级为纯风格因子摘要。
"""
from __future__ import annotations

import polars as pl
import numpy as np

from . import signals as S


def load_industry_map() -> dict[str, str] | None:
    """尝试加载 申万一级行业映射（symbol -> industry）。失败返回 None。"""
    try:
        import akshare as ak
        df = ak.stock_industrial_classified_em()  # 东财行业分类（近似申万）
        # 列：代码/名称/行业；统一成 sh/sz 前缀
        m = {}
        for r in df.iter_rows(named=True):
            code = str(r.get("代码") or r.get("symbol") or "")
            ind = r.get("行业") or r.get("industry")
            if not code or not ind:
                continue
            if code.startswith("6"):
                sym = "sh" + code
            elif code.startswith(("0", "3")):
                sym = "sz" + code
            else:
                sym = code
            m[sym] = ind
        return m if m else None
    except Exception:
        return None


def _basket_factors(div_table, fin_fn, industry_map, as_of, basket):
    """计算单个篮子的风格因子与行业权重。"""
    ys, pbs, roes, fcfs = [], [], [], []
    ind_w = {}
    n = max(len(basket), 1)
    for sym, yld, qw in basket:
        w = 1.0 / n  # 等权描述（与策略 weight 模式无关，便于横截面比较）
        ys.append(yld)
        fin = fin_fn(sym) if fin_fn else None
        px = None  # 归因只用财务/分红因子，不依赖价格时间序列
        div_sym = div_table.filter(pl.col("symbol") == sym)
        q = S.quality_diag(div_sym, fin, as_of, None) if fin is not None else None
        if q is not None:
            if q["pb"] is not None:
                pbs.append(q["pb"])
            if q["roe"] is not None:
                roes.append(q["roe"])
            if q["fcf_cov"] is not None:
                fcfs.append(q["fcf_cov"])
        if industry_map and sym in industry_map:
            ind_w[industry_map[sym]] = ind_w.get(industry_map[sym], 0.0) + w
    def _avg(x):
        return sum(x) / len(x) if x else None
    hhi = sum(v * v for v in ind_w.values()) if ind_w else None
    return {
        "avg_yield": _avg(ys),
        "avg_pb": _avg(pbs),
        "avg_roe": _avg(roes),
        "avg_fcf_cov": _avg(fcfs),
        "ind_weights": ind_w,
        "ind_hhi": hhi,
    }


def summarize(selection_events, div_table, fin_fn=None,
              industry_map: dict | None = None) -> dict:
    """对 selection_events 做时间平均的因子/行业归因。"""
    per = []
    for as_of, basket in selection_events:
        if not basket:
            continue
        f = _basket_factors(div_table, fin_fn, industry_map, as_of, basket)
        f["date"] = str(as_of)
        f["n"] = len(basket)
        per.append(f)
    if not per:
        return {"ok": False, "reason": "no selection events"}
    def _tavg(key):
        vals = [p[key] for p in per if p.get(key) is not None]
        return sum(vals) / len(vals) if vals else None
    # 行业权重聚合（跨期平均）
    agg_ind = {}
    for p in per:
        for k, v in p.get("ind_weights", {}).items():
            agg_ind[k] = agg_ind.get(k, 0.0) + v
    n_ev = len(per)
    agg_ind = {k: v / n_ev for k, v in agg_ind.items()} if n_ev else {}
    return {
        "ok": True,
        "n_events": n_ev,
        "avg_yield": _tavg("avg_yield"),
        "avg_pb": _tavg("avg_pb"),
        "avg_roe": _tavg("avg_roe"),
        "avg_fcf_cov": _tavg("avg_fcf_cov"),
        "avg_ind_hhi": _tavg("ind_hhi"),
        "agg_industry_weights": dict(sorted(agg_ind.items(),
                                            key=lambda x: -x[1])),
        "top_industries": [k for k, _ in sorted(agg_ind.items(),
                                                key=lambda x: -x[1])[:8]],
        "per_event": per,
    }


def factor_regression(strat_ret: pl.Series,
                      factor_rets: pl.DataFrame,
                      factor_names: list[str]) -> dict:
    """OLS：strat_ret = alpha + sum(beta_i * factor_i) + eps。

    strat_ret    : 策略日收益 Series（与 factor_rets 同序、已对齐日期）
    factor_rets  : DataFrame，每列为一个因子日收益（高股息/价值/低波/行业等）
    factor_names : 列名列表
    返回 alpha(年化), 各因子 beta, R2。缺因子序列时调用方不应调用本函数。
    """
    X = factor_rets.select(factor_names).to_numpy().astype(float)
    y = np.asarray(strat_ret.to_list(), dtype=float)
    # 去空
    mask = ~(np.isnan(y) | np.any(np.isnan(X), axis=1))
    X, y = X[mask], y[mask]
    Xd = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    alpha_d, betas = coef[0], coef[1:]
    resid = y - Xd @ coef
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "alpha_annual": float(alpha_d * 252),
        "betas": {n: float(b) for n, b in zip(factor_names, betas)},
        "r2": float(r2),
        "n": int(mask.sum()),
    }


def format_report(summary: dict) -> str:
    if not summary.get("ok"):
        return f"  归因不可用：{summary.get('reason')}"
    lines = ["  [归因] 时间平均因子/行业暴露：",
             f"    选股事件数 {summary['n_events']}",
             f"    平均股息率 {summary['avg_yield']}",
             f"    平均 PB    {summary['avg_pb']}（越低越价值）",
             f"    平均 ROE   {summary['avg_roe']}",
             f"    平均FCF覆盖 {summary['avg_fcf_cov']}",
             f"    行业集中度HHI {summary['avg_ind_hhi']}"]
    if summary.get("top_industries"):
        lines.append("    主导行业: " + " / ".join(summary["top_industries"]))
    return "\n".join(lines)
