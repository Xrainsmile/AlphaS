"""
SEPA A股回测 · 数据层（L0）
=========================
可插拔数据源：
  - 历史日线【主源】：东方财富 push2his（免 token、不限流、支持任意起止日期 + 前/后复权，
    含 成交额/振幅/涨跌幅/换手率）。实测单次可取全历史（茅台 2001→2026 共 5963 根）。
  - 历史日线【兜底】：Sina（稳定但 datalen 上限≈1023 条≈4年）。
  - 实时快照：腾讯财经 qt.gtimg.cn（preclose / 涨跌停价 / 流通市值 / 换手）。
  - 交易日历：东方财富指数（如上证 sh000001）全历史。
本地缓存：Parquet（data_cache/），避免重复拉取。

A股机制字段在 L3 引擎会被强制使用：T+1、涨跌停、停牌、复权一致。
"""
import os
import json
import urllib.request
from datetime import date

import polars as pl

# ---------------- 端点 ----------------
EM_KLINE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
SINA_KLINE = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
TENCENT_SNAP = "https://qt.gtimg.cn/q="

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache")
os.makedirs(CACHE, exist_ok=True)


# ---------------- 基础 HTTP ----------------
def _get(url: str, encoding: str = "utf-8") -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return r.read().decode(encoding, errors="ignore")


def _cache_path(symbol: str, kind: str) -> str:
    return os.path.join(CACHE, f"{symbol}_{kind}.parquet")


# ---------------- 板块识别 ----------------
def board_of(symbol: str) -> str:
    """10pct=主板(±10%)；20pct=创业板/科创板(±20%)；30pct=北交所(±30%)"""
    s = symbol.lower()
    if s.startswith("sh688") or s.startswith("sz30"):
        return "20pct"
    if s.startswith("bj") or s[2:3] in ("4", "8"):
        return "30pct"
    return "10pct"


# ---------------- 东方财富：代码→secid ----------------
def _secid(symbol: str) -> str:
    """sh600519→1.600519；sz000001→0.000001；bj8xxxxx→0.8xxxxx（北交所归 0）。"""
    s = symbol.lower()
    code = s[2:]
    market = "1" if s.startswith("sh") else "0"
    return f"{market}.{code}"


# ---------------- 历史日线（东方财富，主源）----------------
_EM_FIELDS2 = "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
_EM_SCHEMA = ["date", "open", "close", "high", "low",
              "volume", "amount", "amplitude", "change_pct", "change_amt", "turnover_rate"]


def _fetch_em(symbol: str, beg: str, end: str, fqt: int):
    """东方财富 K 线。返回标准化 DataFrame 或 None（失败/无数据）。
    volume 单位=手；amount 单位=元；amplitude/change_pct/turnover_rate 单位=%。"""
    secid = _secid(symbol)
    url = (f"{EM_KLINE}?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2={_EM_FIELDS2}&klt=101&fqt={fqt}&beg={beg}&end={end}")
    try:
        js = json.loads(_get(url))
    except Exception:
        return None
    if not js.get("data") or not js["data"].get("klines"):
        return None
    rows = [ln.split(",") for ln in js["data"]["klines"]]
    df = pl.DataFrame(rows, schema=_EM_SCHEMA, orient="row")
    df = (
        df.with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"))
        .with_columns([pl.col(c).cast(pl.Float64) for c in
                      ("open", "close", "high", "low", "volume", "amount",
                       "amplitude", "change_pct", "change_amt", "turnover_rate")])
        .sort("date")
        .with_columns(pl.lit(board_of(symbol)).alias("board"))
    )
    return df


def fetch_daily(symbol: str, beg: str = "0", end: str = "20500101",
                fqt: int = 1, use_cache: bool = True) -> pl.DataFrame:
    """拉取日线（东方财富主源，Sina 兜底）。
    beg/end: 起止日期 YYYYMMDD（beg='0' 表示从头）；fqt: 0=不复权 1=前复权 2=后复权。
    返回列：date,open,high,low,close,volume(手),amount(元),amplitude,change_pct,
            change_amt,turnover_rate(%),board。
    """
    path = _cache_path(symbol, "em_daily")  # 标签化，避免命中旧 Sina 缓存
    required = {"date", "open", "high", "low", "close", "volume", "amount",
                "turnover_rate", "board"}
    if use_cache and os.path.exists(path):
        cached = pl.read_parquet(path)
        if required.issubset(set(cached.columns)):
            return cached
    df = _fetch_em(symbol, beg, end, fqt)
    if df is None:  # 兜底：Sina 仅支持最近约 1023 条
        df = _fetch_sina(symbol, datalen=1023)
    if not required.issubset(set(df.columns)):
        df = df.with_columns([pl.lit(None).cast(pl.Float64).alias(c)
                              for c in required - set(df.columns)])
    df.write_parquet(path)
    return df


def fetch_calendar(index_symbol: str = "sh000001", beg: str = "20000101",
                   end: str = "20500101", use_cache: bool = True) -> pl.DataFrame:
    """取指数全历史作为交易日历（市场交易日）。返回单列 date。"""
    path = _cache_path(index_symbol, "calendar")
    if use_cache and os.path.exists(path):
        return pl.read_parquet(path)
    df = _fetch_em(index_symbol, beg, end, fqt=0)
    if df is None:
        raise ValueError(f"无法取得交易日历: {index_symbol}")
    cal = df.select("date")
    cal.write_parquet(path)
    return cal


# ---------------- 历史日线（Sina，兜底）----------------
def _fetch_sina(symbol: str, datalen: int = 1023) -> pl.DataFrame:
    """Sina 日线兜底。volume 单位=股。仅支持 datalen（从最新回溯）。"""
    url = f"{SINA_KLINE}?symbol={symbol}&scale=240&ma=no&datalen={datalen}"
    try:
        rows = json.loads(_get(url, "utf-8"))
    except Exception:
        rows = json.loads(_get(url, "gbk"))
    if not rows:
        raise ValueError(f"无数据: {symbol}")
    df = (
        pl.DataFrame(rows)
        .rename({"day": "date", "open": "open", "high": "high", "low": "low",
                 "close": "close", "volume": "volume"})
        .with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"))
    )
    for c in ("open", "high", "low", "close", "volume"):
        df = df.with_columns(pl.col(c).cast(pl.Float64))
    return df.sort("date").with_columns(pl.lit(board_of(symbol)).alias("board"))


# ---------------- 实时快照（腾讯）----------------
def fetch_snapshot(symbols):
    """腾讯 qt.gtimg.cn 实时快照。返回 {symbol: fields[]}。
    关键字段位：3=现价 4=昨收 5=今开 33=最高 34=最低 37=成交额(万)
    38=换手% 45=流通市值(亿) 47=涨停价 48=跌停价
    """
    if isinstance(symbols, str):
        symbols = [symbols]
    url = TENCENT_SNAP + ",".join(symbols)
    txt = _get(url, "gbk")
    out = {}
    for line in txt.split(";"):
        line = line.strip()
        if not line.startswith("v_"):
            continue
        key, _, val = line.partition("=")
        val = val.strip().strip('"')
        out[key[2:]] = val.split("~")
    return out


# ---------------- 东方财富：主要财务指标（基本面，免费不限流）----------------
# 解锁 P0-2「无基本面数据源」卡点：akshare 限流、Tushare 收费，而价格主源东方财富
# 同时免费提供财报（datacenter API，免 token、实测不限流）。
# 单表 RPT_F10_FINANCE_MAINFINADATA 含 EPS同比/营收同比/ROE/净利率/资产负债率/负债权益，
# 且带 NOTICE_DATE（公告日）→ 可做 point-in-time 防前视（仅用已公告财报）。
EM_FIN = ("https://datacenter.eastmoney.com/securities/api/data/v1/get"
          "?reportName=RPT_F10_FINANCE_MAINFINADATA"
          "&columns=SECURITY_CODE,REPORT_DATE,NOTICE_DATE,EPSJB,EPSJBTZ,"
          "TOTALOPERATEREVE,TOTALOPERATEREVETZ,PARENTNETPROFIT,PARENTNETPROFITTZ,"
          "ROEJQ,XSJLL,XSMLL,ZCFZL,LIABILITY,TOTAL_EQUITY_PK,TOTAL_ASSETS_PK"
          "&filter=(SECURITY_CODE=%22{code}%22)&pageSize=200"
          "&sortColumns=NOTICE_DATE&sortTypes=-1&source=WEB&client=WEB&v=0.1")

_FIN_COLS = {  # API 字段 → 本表字段
    "SECURITY_CODE": "code", "NOTICE_DATE": "notice_date",
    "EPSJBTZ": "eps_yoy", "TOTALOPERATEREVETZ": "sales_yoy",
    "ROEJQ": "roe", "XSJLL": "net_margin", "ZCFZL": "zcfzl",
    "LIABILITY": "liability", "TOTAL_EQUITY_PK": "equity",
}


def fetch_fundamentals(symbol: str, use_cache: bool = True) -> pl.DataFrame:
    """拉取单只标的主要财务指标（东方财富，免费）。返回列：
    symbol, notice_date(Date,公告日), eps_yoy/sales_yoy/roe/net_margin(小数),
    debt_to_equity(比值), zcfzl(资产负债率%), liability, equity。
    缺失字段 → null（quality_data 据此判无数据，避免编造基本面）。"""
    path = _cache_path(symbol, "em_fund2")
    if use_cache and os.path.exists(path):
        return pl.read_parquet(path)
    code = symbol[2:]
    url = EM_FIN.format(code=code)
    try:
        js = json.loads(_get(url))
    except Exception:
        js = {}
    rows = (js.get("result") or {}).get("data") or []
    if not rows:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "notice_date": pl.Date,
                                    "eps_yoy": pl.Float64, "sales_yoy": pl.Float64,
                                    "roe": pl.Float64, "net_margin": pl.Float64,
                                    "debt_to_equity": pl.Float64})
    df = pl.DataFrame([{_FIN_COLS[k]: r.get(k) for k in _FIN_COLS} for r in rows])
    df = (
        df.with_columns(pl.col("notice_date").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S").dt.date())
          .with_columns(pl.lit(symbol).alias("symbol"))
          .with_columns([
              pl.col("eps_yoy").cast(pl.Float64) / 100,
              pl.col("sales_yoy").cast(pl.Float64) / 100,
              pl.col("roe").cast(pl.Float64) / 100,
              pl.col("net_margin").cast(pl.Float64) / 100,
          ])
          .with_columns(
              (pl.col("liability").cast(pl.Float64) / pl.col("equity").cast(pl.Float64))
              .alias("debt_to_equity"))
          .select(["symbol", "notice_date", "eps_yoy", "sales_yoy", "roe",
                   "net_margin", "debt_to_equity"])
          .sort("notice_date")
          .with_columns(pl.col("eps_yoy").diff().alias("eps_accel"))
    )
    df.write_parquet(path)
    return df


def build_fundamentals(syms: list[str]) -> pl.DataFrame:
    """批量拉取并合并宇宙内所有标的基本面，返回可直接 join_asof 的长表。"""
    frames = []
    for s in syms:
        try:
            f = fetch_fundamentals(s)
            if f.height:
                frames.append(f)
        except Exception as e:
            print(f"  ! 基本面 {s} 失败: {e}")
    if not frames:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "notice_date": pl.Date,
                                    "eps_yoy": pl.Float64, "sales_yoy": pl.Float64,
                                    "roe": pl.Float64, "net_margin": pl.Float64,
                                    "debt_to_equity": pl.Float64})
    return pl.concat(frames, how="vertical")


# ---------------- 全市场股票列表（B：扩宇宙，2026-07-19）----------------
# 在交易 ~5879 只：东方财富 push2 clist（免 token）；退市 ~367 只：akshare 名单。
# 历史日线一律东方财富 push2his（退市股 secid 正常，自然截断到退市日）。
EM_CLIST = "https://push2.eastmoney.com/api/qt/clist/get"


def _code_to_symbol(code: str) -> str:
    """纯数字代码→带交易所前缀 symbol。6→sh, 0/3→sz, 4/8/9→bj。"""
    c = str(code).strip().zfill(6)
    if c.startswith("6"):
        return "sh" + c
    if c[0] in ("0", "3"):
        return "sz" + c
    return "bj" + c  # 4/8/9 北交所(含老三板退市)


def fetch_all_symbols(use_cache: bool = True) -> list[str]:
    """全A股在交易股票列表（东方财富 clist）。返回 [sh600519, ...]。
    沪A主板 m:1+t:2 / 科创板 m:1+t:23 / 深A主板 m:0+t:6 / 创业板 m:0+t:80 / 北交所 m:0+t:81+s:2048。
    """
    path = os.path.join(CACHE, "em_all_symbols.parquet")
    if use_cache and os.path.exists(path):
        return pl.read_parquet(path).get_column("symbol").to_list()
    parts = ["m:1+t:2", "m:1+t:23", "m:0+t:6", "m:0+t:80", "m:0+t:81+s:2048"]
    codes = []
    for fs in parts:
        pn = 1
        while True:
            url = (f"{EM_CLIST}?pn={pn}&pz=100&po=1&np=1&fltt=2&invt=2&fid=f3"
                   f"&fs={fs}&fields=f12,f14")
            try:
                js = json.loads(_get(url))
            except Exception:
                break
            diff = (js.get("data") or {}).get("diff") or []
            if not diff:
                break
            for r in diff:
                c = r.get("f12")
                if c and str(c).isdigit():
                    codes.append(_code_to_symbol(c))
            if len(diff) < 100:
                break
            pn += 1
    df = pl.DataFrame({"symbol": sorted(set(codes))})
    df.write_parquet(path)
    return df.get_column("symbol").to_list()


def fetch_delisted_symbols(use_cache: bool = True) -> pl.DataFrame:
    """退市股名单（akshare 抓上交所/深交所官网，轻量）。返回列：
    symbol(带前缀), name, list_date, delist_date。
    历史日线用东方财富拉取（secid 正常，数据自然截断到退市日）。
    """
    path = os.path.join(CACHE, "delisted_symbols.parquet")
    if use_cache and os.path.exists(path):
        return pl.read_parquet(path)
    import akshare as ak
    rows = []
    try:
        sh = ak.stock_info_sh_delist()  # pandas DataFrame
        for r in sh.to_dict("records"):
            rows.append({"symbol": _code_to_symbol(r.get("公司代码")),
                         "name": r.get("公司简称"),
                         "list_date": r.get("上市日期"),
                         "delist_date": r.get("暂停上市日期")})
    except Exception as e:
        print(f"  ! 上交所退市名单失败: {e}")
    try:
        sz = ak.stock_info_sz_delist()  # pandas DataFrame
        for r in sz.to_dict("records"):
            rows.append({"symbol": _code_to_symbol(r.get("证券代码")),
                         "name": r.get("证券简称"),
                         "list_date": r.get("上市日期"),
                         "delist_date": r.get("终止上市日期")})
    except Exception as e:
        print(f"  ! 深交所退市名单失败: {e}")
    df = pl.DataFrame(rows, schema_overrides={"symbol": pl.Utf8, "name": pl.Utf8,
                                              "list_date": pl.Date, "delist_date": pl.Date})
    df = df.filter(pl.col("symbol").is_not_null()).unique("symbol")
    df.write_parquet(path)
    return df


# ---------------- A股机制字段 ----------------
def add_limit_flags(df: pl.DataFrame) -> pl.DataFrame:
    """基于前收判定涨跌停（历史数据用派生前收；与腾讯快照涨停价可交叉校验）。"""
    from config import board_limit_pct
    thr = df.select(pl.col("board")).unique().to_series()[0]
    t = board_limit_pct(thr)
    df = df.sort("date").with_columns(pl.col("close").shift(1).alias("preclose"))
    up = (pl.col("close") >= pl.col("high")) & (
        (pl.col("close") - pl.col("preclose")) / pl.col("preclose") >= t)
    dn = (pl.col("close") <= pl.col("low")) & (
        (pl.col("preclose") - pl.col("close")) / pl.col("preclose") >= t)
    return df.with_columns(up.alias("is_limit_up"), dn.alias("is_limit_down"))


def trading_days(index_df: pl.DataFrame) -> pl.Series:
    return index_df.select("date").to_series()


def add_suspension(df: pl.DataFrame, market_days: pl.Series) -> pl.DataFrame:
    """个股在某市场交易日无行情 → 视为停牌(is_suspended=True)。
    注意：df 仅含实际交易日，故多数行 is_suspended=False；组合回测时跨标的比对才显现。"""
    md = pl.DataFrame({"date": market_days})
    present = df.select("date").join(md, on="date", how="inner").get_column("date")
    return df.with_columns(pl.col("date").is_in(present).not_().alias("is_suspended"))
