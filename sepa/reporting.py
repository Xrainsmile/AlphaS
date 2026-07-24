"""
SEPA 回测 · 交易报告与分析层 (reporting.py)
============================================
将 engine.run_portfolio 输出的 (trades, equity_curve, daily_n_pos) 转成可读报告，
定位策略回撤/亏损的来源（哪段时间 / 哪些 reason / 哪些板块在拖累）。

trades 字段（symbol 可选）:
    symbol, entry_date, entry, exit_date, exit, ret, reason, n_adds

equity_curve: list[(date, equity)]
daily_n_pos:   list[int]

输出能力:
    - 资金曲线 / 回撤曲线摘要（peak / trough / 最大回撤区间）
    - 按 reason 分组（各退出原因的笔数 / 胜率 / 平均·累计收益 / 盈亏比）
    - 按 exit 年-月 分组（笔数 / 累计收益）→ 看哪段在拖累
    - 月度权益热力矩阵（year × month 收益%）
    - 可选板块归因（传入 sector_map 即可）
"""
from __future__ import annotations
import datetime as dt
import polars as pl
from config import PARAMS as P

HOLD_SCHEMA = {
    "symbol": pl.Utf8, "entry_date": pl.Date, "entry": pl.Float64,
    "exit_date": pl.Date, "exit": pl.Float64, "ret": pl.Float64,
    "reason": pl.Utf8, "n_adds": pl.Int64,
}

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ---------------- 基础转换 ----------------
def _year(d):
    try:
        return d.year
    except Exception:
        return int(str(d)[:4])


def _month(d):
    try:
        return d.month
    except Exception:
        return int(str(d)[5:7])


def _days(a, b):
    try:
        return (b - a).days
    except Exception:
        return (dt.date.fromisoformat(str(b)) - dt.date.fromisoformat(str(a))).days


def trades_to_frame(trades: list[dict]) -> pl.DataFrame:
    """list[dict] → 带 hold_days / exit_year / exit_month 的 DataFrame。"""
    if not trades:
        return pl.DataFrame(schema=HOLD_SCHEMA)
    df = pl.DataFrame(trades)
    for col, typ in HOLD_SCHEMA.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None).cast(typ).alias(col))
    df = df.with_columns(pl.col("symbol").cast(pl.Utf8))
    df = df.with_columns(
        pl.Series("hold_days", [_days(a, b) for a, b in zip(df["entry_date"], df["exit_date"])]),
        pl.Series("exit_year", [_year(d) for d in df["exit_date"]]),
        pl.Series("exit_month", [_month(d) for d in df["exit_date"]]),
    )
    return df


def equity_frame(equity_curve) -> pl.DataFrame:
    return pl.DataFrame({"date": [d for d, _ in equity_curve],
                         "equity": [e for _, e in equity_curve]})


def drawdown_frame(equity_curve) -> pl.DataFrame:
    eqs = [e for _, e in equity_curve]
    if not eqs:
        return pl.DataFrame({"date": [], "drawdown": []})
    peak = eqs[0]
    rows = []
    for (d, _), e in zip(equity_curve, eqs):
        peak = max(peak, e)
        rows.append((peak - e) / peak if peak > 0 else 0.0)
    return pl.DataFrame({"date": [d for d, _ in equity_curve], "drawdown": rows})


def attach_sector(trades_df: pl.DataFrame, sector_map: dict | None) -> pl.DataFrame:
    """把 symbol → sector 的映射 join 进 trades 表；无映射则填 UNKNOWN。"""
    if sector_map is None:
        return trades_df.with_columns(pl.lit("UNKNOWN").alias("sector"))
    sec = pl.DataFrame({"symbol": list(sector_map.keys()),
                        "sector": list(sector_map.values())})
    return trades_df.join(sec, on="symbol", how="left").with_columns(
        pl.col("sector").fill_null("UNKNOWN"))


# ---------------- 板块标签（离线，按代码前缀映射交易所板块）----------------
def board_of(symbol: str) -> str:
    """按 A 股代码前缀映射到交易所板块（离线/确定性/无需网络）。
    sh60xxxx=沪主板, sh688xxx=科创板; sz000/002/003=深主板, sz30xxxx=创业板,
    bj8xxx/4xxx=北交所; 其余归 UNKNOWN/其他。可作为 reporting 板块归因的 sector_map。
    注：更细的「行业/产业链」标签可由 westock-data `industry-chain <代码>` 补全（见记忆）。"""
    s = (symbol or "").lstrip("shszbj")
    if not s or not s.isdigit():
        return "UNKNOWN"
    if s.startswith("688"):
        return "科创板"
    if s.startswith("60"):
        return "沪主板"
    if s.startswith("8") or s.startswith("4"):
        return "北交所"
    if s.startswith("30"):
        return "创业板"
    if s.startswith(("00", "001", "002", "003")):
        return "深主板"
    if s.startswith(("200", "900")):
        return "B股"
    return "其他"


def build_sector_map(symbols) -> dict:
    """symbol list → {symbol: 板块} 字典，可直接传入 report(sector_map=...)。"""
    return {s: board_of(s) for s in symbols}


# ---------------- 分组统计 ----------------
def group_stats(df: pl.DataFrame, by) -> pl.DataFrame:
    """按 by(列名或列名列表)做交易分组统计。"""
    g = df.group_by(by, maintain_order=True).agg(
        pl.len().alias("n"),
        (pl.col("ret") > 0).mean().alias("win_rate"),
        pl.col("ret").mean().alias("avg_ret"),
        pl.col("ret").sum().alias("sum_ret"),
        pl.col("ret").filter(pl.col("ret") > 0).mean().alias("avg_win"),
        pl.col("ret").filter(pl.col("ret") <= 0).mean().alias("avg_loss"),
    )
    g = g.with_columns(
        pl.when(pl.col("avg_loss") == 0).then(None)
        .otherwise(pl.col("avg_win") / pl.col("avg_loss").abs()).alias("payoff")
    )
    return g.sort("sum_ret")


def monthly_equity(equity_curve) -> pl.DataFrame:
    """月度权益收益矩阵（year × month）。"""
    ef = equity_frame(equity_curve).sort("date")
    if ef.height == 0:
        return ef
    ef = ef.with_columns(
        pl.col("date").dt.year().alias("year"),
        pl.col("date").dt.month().alias("month"),
    )
    m = ef.group_by(["year", "month"], maintain_order=True).agg(
        pl.col("equity").first().alias("start_eq"),
        pl.col("equity").last().alias("end_eq"),
    ).with_columns(((pl.col("end_eq") / pl.col("start_eq")) - 1).alias("ret"))
    return m


# ---------------- 报告 ----------------
def _fmt_pct(x, w=6):
    if x is None:
        return f"{'—':>{w}}"
    return f"{x*100:+{w}.1f}%"


def _fmt_num(x, w=5, d=2):
    if x is None:
        return f"{'—':>{w}}"
    return f"{x:>{w}.{d}f}"


def report(trades, equity_curve, daily_n_pos, init_equity,
           sector_map=None, title="") -> dict:
    """生成完整文本报告并打印，返回 stats dict（供 JSON 存档）。"""
    df = trades_to_frame(trades)
    has_sym = "symbol" in df.columns and df["symbol"].is_not_null().any()
    if sector_map is not None and has_sym:
        df = attach_sector(df, sector_map)

    lines = []
    ap = lines.append

    if title:
        ap(f"╔══ {title} ════════════════════════════════════════════════════")

    # --- 总览 ---
    n = len(trades)
    if n > 0:
        wins = sum(1 for t in trades if t["ret"] > 0)
        wr = wins / n
        avg_ret = sum(t["ret"] for t in trades) / n
        avg_w = sum(t["ret"] for t in trades if t["ret"] > 0) / wins if wins else 0
        losses = [t["ret"] for t in trades if t["ret"] <= 0]
        avg_l = sum(losses) / len(losses) if losses else 0
        payoff = avg_w / abs(avg_l) if avg_l != 0 else float("inf")
    else:
        wr = avg_ret = avg_w = avg_l = payoff = 0.0
    eqs = [e for _, e in equity_curve] if equity_curve else [init_equity]
    total_ret = eqs[-1] / init_equity - 1 if init_equity else 0
    # 最大回撤
    ddf = drawdown_frame(equity_curve)
    max_dd = ddf["drawdown"].max() if ddf.height else 0.0
    dd_trough = ddf["date"][ddf["drawdown"].arg_max()] if ddf.height else None
    peak = max(eqs)
    trough = min(eqs)

    ap(f"  总览: 笔数={n}  胜率={wr*100:.1f}%  盈亏比={_fmt_num(payoff if payoff!=float('inf') else None)}  "
       f"平均ret={_fmt_pct(avg_ret)}")
    ap(f"  资金: 起始={init_equity:,.0f} 终值={eqs[-1]:,.0f} 总收益={_fmt_pct(total_ret)}  "
       f"峰值={peak:,.0f} 谷值={trough:,.0f} 最大回撤={_fmt_pct(max_dd)}")
    if dd_trough:
        ap(f"        最大回撤触底日: {dd_trough}")
    if daily_n_pos:
        util = sum(1 for x in daily_n_pos if x > 0) / len(daily_n_pos)
        avg_conc = sum(daily_n_pos) / len(daily_n_pos)
        ap(f"  仓位: 平均持仓数={avg_conc:.2f} 资金占用日占比={util*100:.1f}%")

    # --- 按 reason 分组 ---
    if n > 0:
        ap("")
        ap("  ── 按退出原因(reason) ───────────────────────────────")
        ap(f"  {'reason':<14}{'n':>5}{'win%':>7}{'avgRet':>9}{'sumRet':>9}{'payoff':>8}")
        for r in group_stats(df, "reason").iter_rows(named=True):
            ap(f"  {str(r['reason']):<14}{r['n']:>5}{r['win_rate']*100:>6.0f}%"
               f"{_fmt_pct(r['avg_ret'],9)}{_fmt_pct(r['sum_ret'],9)}"
               f"{_fmt_num(r['payoff'],8)}")

    # --- 按 exit 年-月 分组 ---
    if n > 0:
        ap("")
        ap("  ── 按退出年月(定位拖累时段) ─────────────────────────")
        ap(f"  {'YYYY-MM':<10}{'n':>5}{'win%':>7}{'sumRet':>9}")
        ym = df.group_by(["exit_year", "exit_month"], maintain_order=True).agg(
            pl.len().alias("n"),
            (pl.col("ret") > 0).mean().alias("win_rate"),
            pl.col("ret").sum().alias("sum_ret"),
        ).sort(["exit_year", "exit_month"])
        for r in ym.iter_rows(named=True):
            ap(f"  {r['exit_year']}-{r['exit_month']:02d}{'':<4}{r['n']:>5}"
               f"{r['win_rate']*100:>6.0f}%{_fmt_pct(r['sum_ret'],9)}")

    # --- 月度权益热力 ---
    if equity_curve:
        ap("")
        ap("  ── 月度权益收益热力 (行=年, 列=月) ──────────────────")
        m = monthly_equity(equity_curve)
        years = sorted(m["year"].unique().to_list())
        ap(f"  {'YEAR':<6}" + "".join(f"{mn:>8}" for mn in _MONTHS))
        for y in years:
            row = ["—"] * 12
            sub = m.filter(pl.col("year") == y)
            for r in sub.iter_rows(named=True):
                row[r["month"] - 1] = f"{r['ret']*100:+6.1f}"
            ap(f"  {y:<6}" + "".join(f"{c:>8}" for c in row))

    # --- 板块归因（可选）---
    if sector_map is not None and has_sym and n > 0:
        ap("")
        ap("  ── 板块归因(需外部 sector_map) ──────────────────────")
        ap(f"  {'sector':<16}{'n':>5}{'win%':>7}{'sumRet':>9}{'payoff':>8}")
        for r in group_stats(df, "sector").iter_rows(named=True):
            ap(f"  {str(r['sector']):<16}{r['n']:>5}{r['win_rate']*100:>6.0f}%"
               f"{_fmt_pct(r['sum_ret'],9)}{_fmt_num(r['payoff'],8)}")

    ap("╚═════════════════════════════════════════════════════════")
    print("\n".join(lines))

    return {
        "title": title,
        "n_trades": n, "win_rate": wr if n else None,
        "avg_ret": avg_ret if n else None, "payoff": payoff if n and payoff != float("inf") else None,
        "total_ret": total_ret, "max_dd": max_dd,
        "by_reason": group_stats(df, "reason").to_dicts() if n else [],
        "by_month_exit": ym.to_dicts() if n else [],
    }
