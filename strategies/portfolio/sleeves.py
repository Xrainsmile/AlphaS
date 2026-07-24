"""
组合袖口数据源（P3）。

每个袖口最终产出 Sleeve(dates, nav, kind)，nav 以 1.0 起点。
数据来源：
  - 指数 ETF 代理：新浪 K 线（离线可用，沪深300/国债等长历史）
  - div_cycle 主动核心：复用 strategies.div_cycle 回测，取日度净值（本地缓存可离线跑）
  - 现金/货基：恒定年化收益
  - 红利低波100：由 l5_panel + 分红表构建因子组合（见 build_dividend_lowvol）
"""
from __future__ import annotations

import os
import json
import urllib.request
from datetime import date, datetime

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SINA_KLINE = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"

from strategies.portfolio.engine import Sleeve  # noqa: E402


# --------------------------------------------------------------------------
# 1) 新浪指数 K 线（ETF 代理）
# --------------------------------------------------------------------------
def _fetch_sina_index(sym: str, datalen: int = 3200):
    url = (f"{SINA_KLINE}?symbol={sym}&scale=240&ma=no&datalen={datalen}")
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"})
    with urllib.request.urlopen(req, timeout=25) as r:
        data = json.loads(r.read().decode())
    if not data:
        raise RuntimeError(f"新浪指数 {sym} 无数据")
    rows = [(datetime.strptime(d["day"], "%Y-%m-%d").date(), float(d["close"]))
            for d in data]
    return rows


def sina_index_sleeve(sym: str, name: str, datalen: int = 3200) -> Sleeve:
    rows = _fetch_sina_index(sym, datalen)
    dates = [r[0] for r in rows]
    base = rows[0][1]
    nav = [r[1] / base for r in rows]
    return Sleeve(name=name, dates=dates, nav=nav, kind="asset")


# --------------------------------------------------------------------------
# 2) div_cycle 主动核心（真实净值，本地缓存可离线）
# --------------------------------------------------------------------------
def div_cycle_sleeve(start: str = "2013-01-01", end: str = "2026-07-22",
                     label: str = "B") -> Sleeve:
    from strategies.dividend_crash import data as D
    from strategies.div_cycle.backtest import Params, run_backtest
    from strategies.common import pit_universe as PIT

    idx = D.fetch_index("sh000300")
    div = D.load_dividend_table()
    try:
        u = PIT.build_default_universe(use_cache=True)
        inv_fn = u.investable_fn
    except Exception:
        inv_fn = None

    BASE = dict(period_years=5, entry_dd=0.55, min_years=2, min_yield=0.025,
                max_decline=0.30, min_price=2.0, rebalance_years=1, reinvest=True,
                weight="equal", leverage=1.0, use_quality=False,
                investable_fn=inv_fn, start_date=start, end_date=end)
    # 配置 B：无杠杆 equal + 软质量门（项目验证的最优无杠杆核心）
    kw = {**BASE, "weight": "equal", "top_n": 30,
          "use_quality": True, "max_pb": 3.0, "min_fcf_cov": 0.5, "min_roe": 0.0}
    res = run_backtest(Params(**kw), div, idx)
    curve = res.get("equity_curve") or []
    if not curve:
        raise RuntimeError("div_cycle 未产生日度净值（离线缓存缺失？）")
    dates = [datetime.strptime(d, "%Y-%m-%d").date() for d, _ in curve]
    vals = [v for _, v in curve]
    base = vals[0]
    nav = [v / base for v in vals]
    return Sleeve(name=f"div_cycle({label})", dates=dates, nav=nav, kind="asset")


# --------------------------------------------------------------------------
# 3) 现金 / 货币基金（恒定年化收益）
# --------------------------------------------------------------------------
def cash_sleeve(annual_yield: float, ref_dates: list) -> Sleeve:
    """在参考交易日序列上生成恒定日复利净值。"""
    nav = []
    acc = 1.0
    for _ in ref_dates:
        nav.append(acc)
        acc *= (1.0 + annual_yield / 252.0)
    return Sleeve(name=f"现金({annual_yield*100:.1f}%)", dates=list(ref_dates),
                  nav=nav, kind="cash")


# --------------------------------------------------------------------------
# 4) 红利低波100 因子代理（由 l5_panel + 分红表构建）
# --------------------------------------------------------------------------
def build_dividend_lowvol(start: str = "2014-01-01", end: str = "2026-07-22",
                          top_n: int = 100, ref_dates: list = None) -> Sleeve:
    """构建「红利低波100」代理组合：

    每月末再平衡；候选 = 过去12个月有分红且价格>0 的全体 A 股；
    评分 = 股息率降序排名 - 过去12个月收益波动率升序排名（红利为主、低波为辅）；
    取前 top_n 只等权持有至下月末。日度净值按持有标的日收益等权合成。

    数据：l5_panel（前复权价，2013+ 可用）+ dividend_table（本地缓存）。
    """
    from strategies.dividend_crash import data as D
    panel = pl.scan_parquet(os.path.join(ROOT, "data_cache", "l5_panel.parquet"))
    # 仅取窗口前一年起的量，减小扫描
    sd = date.fromisoformat(start)
    lo = sd.replace(year=sd.year - 1)
    df = (panel.filter(pl.col("date") >= lo)
              .select("symbol", "date", "close", "is_suspended")
              .collect())
    # 卫生过滤：剔除低价/停牌股与异常月收益（l5_panel 个别股票有脏数据）
    df = df.filter(pl.col("close") > 1.0).filter(pl.col("is_suspended") == 0)
    df = df.with_columns(
        pl.col("date").dt.year().alias("yr"),
        pl.col("date").dt.month().alias("mo"),
    )
    # 月末交易日（每 symbol 每月最后一根）
    month_end = (df.sort(["symbol", "date"])
                   .group_by(["symbol", "yr", "mo"], maintain_order=True)
                   .agg(pl.col("date").last().alias("mdate"),
                        pl.col("close").last().alias("mclose")))
    month_end = month_end.sort(["symbol", "mdate"])
    month_end = month_end.with_columns(
        (pl.col("mclose") / pl.col("mclose").shift(1).over("symbol") - 1.0).alias("mret"))
    # 卫生：剔除异常月收益（数据错误或复牌跳变），避免因子组合被脏值击穿
    month_end = month_end.filter(
        (pl.col("mret").is_null()) | (pl.col("mret").is_between(-0.5, 0.5)))
    # 过去12个月收益波动率（低波筛选用）
    month_end = month_end.with_columns(
        pl.col("mret").rolling_std(12).over("symbol").alias("mvol"))

    # 分红：每只股过去12个月 dps 总和（每月末视角）
    div = D.load_dividend_table()
    div = div.filter(pl.col("ex_div_date").is_not_null()).with_columns(
        pl.col("ex_div_date").cast(pl.Date))
    div_dates = div.select("symbol", "ex_div_date", "dps").filter(pl.col("dps") > 0)
    me = month_end.select("symbol", "mdate").sort(["symbol", "mdate"])
    joined = (me.join(div_dates, on="symbol", how="left")
                .filter((pl.col("ex_div_date") <= pl.col("mdate")) &
                        (pl.col("ex_div_date") > (pl.col("mdate").dt.offset_by("-1y")))))
    ttm = joined.group_by(["symbol", "mdate"]).agg(pl.col("dps").sum().alias("ttm_dps"))
    me = me.join(ttm, on=["symbol", "mdate"], how="left").fill_null(0.0)
    me = me.join(month_end.select("symbol", "mdate", "mclose", "mret", "mvol"),
                 on=["symbol", "mdate"], how="left")
    # 股息率
    me = me.with_columns((pl.col("ttm_dps") / pl.col("mclose")).alias("yield"))
    # 持有期收益 = 选中月之后的「下一月」收益（避免用选中当月收益造成前视）
    me = (me.sort(["symbol", "mdate"])
             .with_columns(pl.col("mret").shift(-1).over("symbol").alias("fwd_ret")))
    # 卫生：股息率合理区间（过高多为一次性特别分红或脏数据）
    me = me.filter((pl.col("yield") > 0.005) & (pl.col("yield") < 0.15))
    me = me.filter(pl.col("mvol").is_not_null())
    # 日历月键（避免不同股票月末日不同导致伪月份碎片化）
    me = me.with_columns(
        (pl.col("mdate").dt.year() * 100 + pl.col("mdate").dt.month()).alias("ym"))
    # 评分：红利为主、低波为辅（yield 降序排名 - mvol 升序排名）
    me = me.with_columns(
        pl.col("yield").rank(descending=True).over("ym").alias("ry"),
        pl.col("mvol").rank(descending=False).over("ym").alias("rv"))
    me = me.with_columns((pl.col("ry") - pl.col("rv")).alias("score"))
    # 每日历月选前 top_n
    sel = (me.sort(["ym", "score"], descending=[False, True])
             .group_by("ym", maintain_order=True)
             .head(top_n))
    # 组合月度收益：等权持有标的的「下一月」收益（持有期 = 选中月末→次月末）
    port_m = (sel.group_by("ym").agg(pl.col("fwd_ret").mean().alias("port_mret")))
    # 用每月代表交易日（当月最后交易日）作为净值时间轴
    ym_date = (me.select("ym", "mdate")
                 .group_by("ym").agg(pl.col("mdate").max().alias("mdate"))
                 .sort("ym"))
    port_m = (port_m.join(ym_date, on="ym", how="left")
                   .sort("mdate").filter(pl.col("mdate") >= sd)
                   .filter(pl.col("port_mret").is_not_null()))
    if port_m.height == 0:
        raise RuntimeError("红利低波组合无持仓（分红/价格数据不足）")
    mdates = port_m["mdate"].to_list()
    mrets = port_m["port_mret"].to_list()
    # 月度净值链
    mnav = [1.0]
    for r in mrets:
        mnav.append(mnav[-1] * (1.0 + (r if r == r else 0.0)))
    mnav = mnav[1:]  # len == len(mdates)

    # 展开为日度：把相邻月末之间的收益按交易日数均匀复利，落到参考日度日历上，
    # 使本袖口与其他日度袖口（沪深300/国债/div_cycle）在公共交易日对齐。
    # 注：此近似使 DLVO 袖口在月内平滑演化，会略微低估其自身日内波动/回撤；
    #     组合层回撤/夏普由真实日度袖口主导，影响可控（已在报告注明）。
    if ref_dates is None:
        return Sleeve(name="红利低波100(代理)", dates=mdates, nav=mnav, kind="asset")

    ref = [d for d in ref_dates if d >= mdates[0]]
    if not ref:
        return Sleeve(name="红利低波100(代理)", dates=mdates, nav=mnav, kind="asset")

    # 分段均匀复利：第 i 段 = ref 中落在 [mdates[i], mdates[i+1]) 的交易日，
    # 净值从 mnav[i] 平滑复利到 mnav[i+1]。
    segs = [[] for _ in range(len(mdates) - 1)]
    cur = 0
    for di, d in enumerate(ref):
        while cur < len(mdates) - 2 and d >= mdates[cur + 1]:
            cur += 1
        segs[cur].append(di)
    out_nav = [0.0] * len(ref)
    for i, day_idxs in enumerate(segs):
        if not day_idxs:
            continue
        n = len(day_idxs)
        start_nav = mnav[i]
        end_nav = mnav[i + 1] if i + 1 < len(mnav) else mnav[i]
        factor = ((end_nav / start_nav) ** (1.0 / n)
                  if (start_nav > 0 and end_nav > 0 and n > 0) else 1.0)
        for j, di in enumerate(day_idxs):
            out_nav[di] = start_nav * factor ** j
    return Sleeve(name="红利低波100(代理)", dates=ref, nav=out_nav, kind="asset")
