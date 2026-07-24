"""数据层：低波质量价值策略。

- 低价波动/风险指标：直接由权威前复权面板 data_cache/l5_panel.parquet 向量化计算。
- 基本面（估值/质量/安全）：akshare 三张年报（资产负债表/利润表/现金流量表）+ 每股指标 + 分红表。
- 行业映射：akshare 行业板块成分（用于行业权重上限）。
- 全部 point-in-time：财报生效日 = 财年末 + 120 天（披露滞后），取 <= 评分日的最新一份。

复权：价格统一前复权(fqt=1)；估值类指标用 价/每股 或 价/每股指标，与前复权一致。
"""
from __future__ import annotations
import datetime as _dt
import os
import socket
import numpy as np
import pandas as pd
import polars as pl

# 防止 akshare 内部 requests 无 timeout 时网络调用永久挂起（曾导致回测卡死）
socket.setdefaulttimeout(15)

PANEL_PATH = "data_cache/l5_panel.parquet"
FIN_DIR = "data_cache/lowvol_quality/fin"
IND_CACHE = "data_cache/lowvol_quality/industry_map.parquet"

try:
    import akshare as ak
except Exception:  # pragma: no cover
    ak = None


def load_panel(start_date=None, end_date=None) -> pl.DataFrame:
    df = pl.read_parquet(PANEL_PATH)
    sd, ed = _as_date(start_date), _as_date(end_date)
    if sd:
        df = df.filter(pl.col("date") >= sd)
    if ed:
        df = df.filter(pl.col("date") <= ed)
    return df.sort(["symbol", "date"])


def _as_date(s):
    if s is None:
        return None
    if isinstance(s, (_dt.date, _dt.datetime)):
        return s
    return _dt.datetime.strptime(s, "%Y-%m-%d").date()


def rebalance_dates(panel: pl.DataFrame, months: tuple = (3, 6, 9, 12)) -> list:
    """返回面板中每个季末月最后一个交易日的 date 列表（用于 point-in-time 选股）。"""
    df = panel.select("date").unique().sort("date")
    df = df.with_columns(pl.col("date").dt.year().alias("y"),
                         pl.col("date").dt.month().alias("m"))
    df = df.filter(pl.col("m").is_in(list(months)))
    last = df.group_by(["y", "m"]).agg(pl.col("date").max().alias("d"))
    return sorted(last["d"].to_list())


def pit_liquid_universe(panel: pl.DataFrame, rebal_dates: list, top_n: int = 120,
                        lookback: int = 250, min_samples: int = 120,
                        liq_col: str = "volume") -> dict:
    """point-in-time 流动性宇宙：每个再平衡日按截至该日的滚动流动性(中位日成交量)排名取 top_n。

    - 滚动窗口仅用该日及之前数据 -> 天然无前视。
    - 仅含该日有交易(有流动性值)的标的 -> 自动排除未上市/已退市。
    - 返回 {date: [symbol,...]}；用这套字典替代固定宇宙即可消除生存偏差。
    """
    liq = panel.with_columns(
        pl.col(liq_col).rolling_median(lookback, min_samples=min_samples)
          .over("symbol").alias("_liq")
    )
    out = {}
    for d in rebal_dates:
        day = liq.filter(pl.col("date") == d)
        day = day.filter(pl.col("_liq").is_not_null())
        if day.height == 0:
            out[d] = []
            continue
        out[d] = day.sort("_liq", descending=True).head(top_n).get_column("symbol").to_list()
    return out


def add_lowvol(panel: pl.DataFrame) -> pl.DataFrame:
    """向量化计算低价波动/风险指标（point-in-time，滚动窗口）。"""
    ret = (pl.col("close") / pl.col("close").shift(1) - 1.0)
    downside = pl.when(ret < 0).then(ret).otherwise(0.0)
    runmax = pl.col("close").rolling_max(250, min_samples=60).over("symbol")
    dd = pl.col("close") / runmax - 1.0
    out = panel.with_columns(
        ret.alias("_ret"),
    )
    out = out.with_columns(
        pl.col("_ret").rolling_std(120, min_samples=120).over("symbol").alias("vol120"),
        dd.rolling_min(250, min_samples=60).over("symbol").alias("maxdd250"),
        downside.rolling_std(250, min_samples=60).over("symbol").alias("dvol250"),
        pl.col("is_limit_down").rolling_sum(250, min_samples=60).over("symbol").alias("ld250"),
    ).drop("_ret")
    return out


# ---------------- 基本面 ----------------
def _ak_code(symbol: str) -> str:
    # panel 用 sh600519；akshare 年报接口用 SH600519
    return symbol.upper()


def _ak_call(func, **kw):
    """带退避重试的 akshare 调用（EM 接口偶发断连）。"""
    import time
    last = None
    for attempt in range(4):
        try:
            return func(**kw)
        except Exception as e:
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise last


def fetch_fundamentals(symbol: str) -> pl.DataFrame:
    """拉取并合并三张年报 + 每股指标，计算估值/质量/安全比率，按生效日排序，缓存。"""
    os.makedirs(FIN_DIR, exist_ok=True)
    cache = os.path.join(FIN_DIR, f"{symbol}.parquet")
    if os.path.exists(cache):
        return pl.read_parquet(cache)

    if ak is None:
        raise RuntimeError("akshare 不可用")
    try:
        code = _ak_code(symbol)
        b = _ak_call(ak.stock_balance_sheet_by_yearly_em, symbol=code)
        p = _ak_call(ak.stock_profit_sheet_by_yearly_em, symbol=code)
        c = _ak_call(ak.stock_cash_flow_sheet_by_yearly_em, symbol=code)
        try:
            a = _ak_call(ak.stock_financial_abstract, symbol=symbol)
        except Exception:
            a = pd.DataFrame()

        for df in (b, p, c, a):
            if "REPORT_DATE" in df.columns:
                df["REPORT_DATE"] = pd.to_datetime(df["REPORT_DATE"]).dt.normalize()

        # 取年报（避免季报重复）
        for df in (b, p, c):
            if "REPORT_TYPE" in df.columns:
                df = df[df["REPORT_TYPE"].astype(str).str.contains("年", na=False)]
        b = b[b["REPORT_DATE"].dt.month == 12] if "REPORT_DATE" in b.columns else b.iloc[0:0]
        p = p[p["REPORT_DATE"].dt.month == 12] if "REPORT_DATE" in p.columns else p.iloc[0:0]
        c = c[c["REPORT_DATE"].dt.month == 12] if "REPORT_DATE" in c.columns else c.iloc[0:0]
        a = a[a["REPORT_DATE"].dt.month == 12] if "REPORT_DATE" in a.columns else a.iloc[0:0]

        if b.empty or p.empty or c.empty:
            # 任一报表缺失 -> 无法计算，缓存空表（该标的退出选股）
            pl.DataFrame({"REPORT_DATE": [], "effective_date": []}).write_parquet(cache)
            return pl.read_parquet(cache)

        m = b[["REPORT_DATE", "ASSET_BALANCE", "LIAB_BALANCE", "PARENT_EQUITY_BALANCE",
               "MONETARYFUNDS", "ACCOUNTS_RECE", "GOODWILL", "BORROW_FUND",
               "BOND_PAYABLE", "SHORT_BOND_PAYABLE", "CURRENT_LIAB_BALANCE"]]
        m = m.merge(p[["REPORT_DATE", "OPERATE_INCOME", "OPERATE_COST", "OPERATE_PROFIT",
                       "INTEREST_EXPENSE", "PARENT_NETPROFIT", "OPERATE_INCOME_YOY"]],
                    on="REPORT_DATE", how="inner")
        m = m.merge(c[["REPORT_DATE", "NETCASH_OPERATE"]], on="REPORT_DATE", how="inner")
        if "BVPS" in a.columns:
            m = m.merge(a[["REPORT_DATE", "BVPS", "EPS", "FCFPS", "ROE"]].rename(
                columns={"BVPS": "bvps", "EPS": "eps", "FCFPS": "fcfps", "ROE": "roe_abs"}),
                on="REPORT_DATE", how="left")
        m = m.dropna(subset=["PARENT_EQUITY_BALANCE", "OPERATE_INCOME", "PARENT_NETPROFIT"])

        rows = []
        prev_rece = prev_rev = None
        gm_series = []
        for _, r in m.sort_values("REPORT_DATE").iterrows():
            asset = r["ASSET_BALANCE"]; liab = r["LIAB_BALANCE"]; eq = r["PARENT_EQUITY_BALANCE"]
            monetary = r["MONETARYFUNDS"]; rece = r["ACCOUNTS_RECE"]; gw = r["GOODWILL"]
            idebt = (r["BORROW_FUND"] or 0) + (r["BOND_PAYABLE"] or 0) + (r["SHORT_BOND_PAYABLE"] or 0)
            net_debt = idebt - monetary
            oprof = r["OPERATE_PROFIT"]; ie = r["INTEREST_EXPENSE"]; npf = r["PARENT_NETPROFIT"]
            rev = r["OPERATE_INCOME"]; cost = r["OPERATE_COST"]; ocf = r["NETCASH_OPERATE"]
            cur_liab = r["CURRENT_LIAB_BALANCE"]
            gm = (rev - cost) / rev if rev else np.nan
            gm_series.append(gm)
            gm_std = float(np.std(gm_series[-4:])) if len(gm_series) >= 2 else np.nan
            rece_g = (rece / prev_rece - 1) if prev_rece else np.nan
            rev_g = r["OPERATE_INCOME_YOY"] / 100.0 if pd.notna(r["OPERATE_INCOME_YOY"]) else np.nan
            rows.append({
                "REPORT_DATE": r["REPORT_DATE"],
                "bvps": r.get("bvps"), "eps": r.get("eps"), "fcfps": r.get("fcfps"),
                "roe": r.get("roe_abs"),
                "net_debt_to_equity": net_debt / eq if eq else np.nan,
                "debt_to_assets": liab / asset if asset else np.nan,
                "goodwill_to_equity": gw / eq if eq else np.nan,
                "short_debt_cover": (monetary + ocf) / cur_liab if cur_liab else np.nan,
                "interest_coverage": oprof / ie if (ie and ie > 0) else np.nan,
                "gross_margin": gm,
                "gross_margin_std": gm_std,
                "ocf_netprofit": ocf / npf if npf and npf > 0 else np.nan,
                "rece_minus_rev_g": (rece_g - rev_g) if (pd.notna(rece_g) and pd.notna(rev_g)) else np.nan,
            })
            prev_rece, prev_rev = rece, rev

        out = pl.from_pandas(pd.DataFrame(rows))
        out = out.with_columns(
            (pl.col("REPORT_DATE") + pl.duration(days=120)).alias("effective_date")
        )
        out.write_parquet(cache)
        return out
    except Exception as e:
        # 抓取/计算失败 -> 缓存空表，避免重复失败抓取
        print(f"[fund] {symbol} 跳过(缓存空表): {e}")
        pl.DataFrame({"REPORT_DATE": [], "effective_date": []}).write_parquet(cache)
        return pl.DataFrame({"REPORT_DATE": [], "effective_date": []})


def build_fundamentals(symbols: list[str], workers: int = 12) -> dict[str, pl.DataFrame]:
    """抓取/加载基本面；workers>1 时并行加速（EM 接口单只约 4 次调用）。"""
    if workers and workers > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        out: dict[str, pl.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fetch_fundamentals, s): s for s in symbols}
            done = 0
            for fut in as_completed(futs):
                s = futs[fut]
                done += 1
                try:
                    out[s] = fut.result()
                except Exception as e:
                    print(f"[fund] {s} 跳过: {e}")
                if done % 50 == 0:
                    print(f"[fund] 进度 {done}/{len(symbols)}")
        return out
    out = {}
    for s in symbols:
        try:
            out[s] = fetch_fundamentals(s)
        except Exception as e:
            print(f"[fund] {s} 跳过: {e}")
    return out


def snapshot(fund: pl.DataFrame | None, d):
    """取 effective_date <= d 的最新一条基本面快照（dict），无则 None。"""
    if fund is None or fund.height == 0:
        return None
    sub = fund.filter(pl.col("effective_date") <= d)
    if sub.height == 0:
        return None
    row = sub.sort("effective_date").tail(1)
    return row.to_dicts()[0]


# ---------------- 行业映射 ----------------
def load_industry_map() -> dict[str, str]:
    if os.path.exists(IND_CACHE):
        df = pl.read_parquet(IND_CACHE)
        return dict(zip(df["symbol"].to_list(), df["industry"].to_list()))
    if ak is None:
        return {}
    try:
        # EM 行业列表当前常断连；用线程超时包裹，避免网络挂起卡死回测。
        # 失败不写缓存（保留"EM 恢复后自动启用行业上限"的能力）。
        import concurrent.futures as _cf
        with _cf.ThreadPoolExecutor(max_workers=1) as _ex:
            _fut = _ex.submit(_ak_call, ak.stock_board_industry_name_em)
            try:
                boards = _fut.result(timeout=20)
            except Exception as _e:
                print(f"[industry] EM 行业列表不可用(超时/失败)，放弃行业上限: {_e}")
                return {}
        name_col = "板块名称" if "板块名称" in boards.columns else boards.columns[0]
        mapping = {}
        for bname in boards[name_col].astype(str).tolist():
            try:
                cons = _ak_call(ak.stock_board_industry_cons_em, symbol=bname)
            except Exception:
                continue
            code_col = "代码" if "代码" in cons.columns else cons.columns[0]
            for c in cons[code_col].astype(str).tolist():
                prefix = "sh" if c.startswith("6") else ("bj" if c.startswith("8") else "sz")
                mapping[prefix + c[2:]] = bname
        if mapping:
            pl.DataFrame({"symbol": list(mapping), "industry": list(mapping.values())}).write_parquet(IND_CACHE)
        return mapping
    except Exception as e:
        print(f"[industry] 获取失败，放弃行业上限: {e}")
        return {}


def load_dividend_dps() -> dict[str, float]:
    """复用 dividend_crash 分红表，返回 symbol -> 最新每股分红(dps)。"""
    try:
        from strategies.dividend_crash.data import load_dividend_table
        dt = load_dividend_table(use_cache=True)
        if dt.height == 0:
            return {}
        latest = dt.sort(["symbol", "ex_div_date"]).group_by("symbol").tail(1)
        return dict(zip(latest["symbol"].to_list(), latest["dps"].to_list()))
    except Exception as e:
        print(f"[div] 复用失败: {e}")
        return {}
