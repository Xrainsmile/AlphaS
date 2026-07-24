"""
分红 / 指数(股灾信号) 数据层 —— 独立缓存，绝不触碰 sepa 的 l5_panel 缓存。

关键事实（已实测校准）：
  - 分红接口 RPT_SHAREBONUS_DET：PRETAX_BONUS_RMB = 「10派X元」里的 X，
    即每10股含税分红 → 每股分红 = PRETAX_BONUS_RMB / 10。
  - 一只股票一年有多笔分红事件（中报+年报），trailing 股息率需对近12个月所有
    除息事件求和。
  - 指数用 fqt=0（不复权）算股灾回撤；单独缓存，避免污染 sepa 的前复权缓存。
"""
import os
import json
import time
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, "data_cache", "dividend_crash")
os.makedirs(CACHE, exist_ok=True)
DIV_CACHE = os.path.join(CACHE, "div")
RAW_CACHE = os.path.join(CACHE, "raw")
FIN_CACHE = os.path.join(CACHE, "fin")   # 每股指标/盈利能力（估值+质量）
for p in (DIV_CACHE, RAW_CACHE, FIN_CACHE):
    os.makedirs(p, exist_ok=True)

EM_KLINE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
DIV_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"


# ---------------- 基础 HTTP ----------------
def _get_json(url: str, retries: int = 3, backoff: float = 1.5) -> dict:
    url = urllib.parse.quote(url, safe=":/?&=,%")
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8", errors="ignore"))
        except Exception as e:
            last = e
            if attempt < retries - 1:
                time.sleep(backoff * (attempt + 1))
    raise last if last else RuntimeError("no response")


def _secid(symbol: str) -> str:
    s = symbol.lower()
    code = s[2:]
    market = "1" if s.startswith("sh") else "0"
    return f"{market}.{code}"


# ---------------- 未复权日线（raw，独立缓存）----------------
_EM_FIELDS2 = "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
_EM_SCHEMA = ["date", "open", "close", "high", "low",
              "volume", "amount", "amplitude", "change_pct", "change_amt", "turnover_rate"]


# 统一 raw schema（两源都产出此结构，下游仅用 open/close）
_RAW_COLS = ["date", "open", "close", "high", "low", "volume",
             "amount", "amplitude", "change_pct", "change_amt", "turnover_rate"]
EMPTY_RAW = pl.DataFrame(schema={c: pl.Float64 for c in _RAW_COLS} | {"date": pl.Date})


def fetch_raw(symbol: str, beg: str = "0", end: str = "20500101", use_cache: bool = True,
              prefer: str = "sina") -> pl.DataFrame:
    """未复权(fqt=0)日线，独立缓存到 data_cache/dividend_crash/raw/，绝不碰 sepa 缓存。

    多源分片：prefer="sina" 优先新浪 K 线 JSON（独立 host、全历史不复权、限流相对宽松），
    失败/空时回退东方财富 push2his；prefer="em" 则反之。两源产出统一 schema（回测仅用 open/close）。
    """
    path = os.path.join(RAW_CACHE, f"{symbol}.parquet")
    if use_cache and os.path.exists(path):
        try:
            cached = pl.read_parquet(path)
            if cached.height > 0:       # 空缓存多由限流造成，重新拉取
                return cached
        except Exception:
            pass  # 损坏缓存（如并发写中断）→ 当作未命中，重新拉取
    if prefer == "em":
        df = _fetch_em_raw(symbol, beg, end)   # 东财优先（分片时半数标的走此支）
        if df.height == 0:
            df = _fetch_sina_raw(symbol)
    else:
        df = _fetch_sina_raw(symbol)           # 新浪优先，扛主力
        if df.height == 0:
            df = _fetch_em_raw(symbol, beg, end)   # 新浪失败再回退东财
    if df.height > 0:
        df.write_parquet(path)
    return df


def build_raw_table(symbols: list[str], workers: int = 16, sleep_s: float = 0.03,
                    split_source: bool = True) -> dict:
    """并行分片预抓未复权日线，破解单 IP 限流卡死（回测前一次性填满 raw 缓存）。

    - split_source=True：半数标的 prefer=em、半数 prefer=sina，把请求均摊到两个独立 host
      的限流预算，比单线程顺序抓取快一个数量级且更稳健。
    - 已缓存(raw/<sym>.parquet 非空)自动跳过，可反复运行补齐缺口（断点续跑）。
    """
    out: dict = {}
    done = 0
    total = len(symbols)

    def _work(s: str, prefer: str):
        try:
            return s, fetch_raw(s, prefer=prefer)
        except Exception as e:
            print(f"  ! raw {s} 异常: {e}")
            return s, EMPTY_RAW

    tasks = [(s, ("em" if (split_source and i % 2 == 1) else "sina"))
             for i, s in enumerate(symbols)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_work, s, p): s for s, p in tasks}
        for f in as_completed(futs):
            s, df = f.result()
            out[s] = df
            done += 1
            if done % 200 == 0:
                ok = sum(1 for v in out.values() if v.height > 0)
                print(f"  [raw] {done}/{total}  成功 {ok}")
            time.sleep(sleep_s)
    return out


def _fetch_em_raw(symbol: str, beg: str, end: str) -> pl.DataFrame:
    secid = _secid(symbol)
    url = (f"{EM_KLINE}?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2={_EM_FIELDS2}&klt=101&fqt=0&beg={beg}&end={end}")
    time.sleep(0.15)   # 限速，避免东方财富连接重置
    try:
        js = _get_json(url, retries=5, backoff=2.0)
    except Exception as e:
        print(f"  ! em_raw {symbol} 失败: {e}")
        return EMPTY_RAW
    if not js.get("data") or not js["data"].get("klines"):
        return EMPTY_RAW
    rows = [ln.split(",") for ln in js["data"]["klines"]]
    df = (
        pl.DataFrame(rows, schema=_EM_SCHEMA, orient="row")
        .with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"))
        .with_columns([pl.col(c).cast(pl.Float64) for c in
                       ("open", "close", "high", "low", "volume", "amount",
                        "amplitude", "change_pct", "change_amt", "turnover_rate")])
        .sort("date")
    )
    return df


def _fetch_sina_raw(symbol: str) -> pl.DataFrame:
    """新浪 K 线 JSON（不复权日线，独立 host，作东财限流 fallback）。"""
    url = (f"https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
           f"CN_MarketData.getKLineData?symbol={symbol}&scale=240&ma=no&datalen=8000")
    time.sleep(0.15)
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0",
                          "Referer": "https://finance.sina.com.cn/"})
        with urllib.request.urlopen(req, timeout=25) as r:
            txt = r.read().decode("utf-8", errors="ignore")
    except Exception as e:
        print(f"  ! sina_raw {symbol} 失败: {e}")
        return EMPTY_RAW
    if not txt.strip():
        return EMPTY_RAW
    try:
        rows = json.loads(txt)
    except Exception:
        return EMPTY_RAW
    if not rows:
        return EMPTY_RAW
    recs = [{
        "date": r["day"],
        "open": float(r["open"]), "high": float(r["high"]),
        "low": float(r["low"]), "close": float(r["close"]),
        "volume": float(r["volume"]) if r.get("volume") else 0.0,
    } for r in rows]
    df = (pl.DataFrame(recs)
          .with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"))
          .with_columns([pl.col(c).cast(pl.Float64) for c in
                         ("open", "high", "low", "close", "volume")]))
    for c in ("amount", "amplitude", "change_pct", "change_amt", "turnover_rate"):
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    df = df.select(_RAW_COLS)
    return df.sort("date")


def fetch_index(symbol: str = "sh000300") -> pl.DataFrame:
    """指数日线(fqt=0) 用于股灾回撤信号。缓存到 data_cache/dividend_crash/idx_<sym>.parquet。"""
    path = os.path.join(CACHE, f"idx_{symbol}.parquet")
    if os.path.exists(path):
        return pl.read_parquet(path)
    df = fetch_raw(symbol)
    df.write_parquet(path)
    return df


# ---------------- 分红明细 RPT_SHAREBONUS_DET ----------------
_DIV_COLS = ["SECUCODE", "SECURITY_CODE", "SECURITY_NAME_ABBR", "REPORT_DATE",
             "EX_DIVIDEND_DATE", "PRETAX_BONUS_RMB", "DIVIDENT_RATIO",
             "ASSIGN_PROGRESS", "IMPL_PLAN_PROFILE", "BASIC_EPS"]


def fetch_dividend_one(symbol: str) -> pl.DataFrame:
    """单只标的分红明细，缓存到 data_cache/dividend_crash/div/<sym>.parquet。"""
    path = os.path.join(DIV_CACHE, f"{symbol}.parquet")
    if os.path.exists(path):
        cached = pl.read_parquet(path)
        if cached.height > 0:       # 空缓存多由限流造成，重新拉取
            return cached
    code = symbol[2:]
    url = (f"{DIV_URL}?reportName=RPT_SHAREBONUS_DET&columns=ALL"
           f"&filter=(SECURITY_CODE=%22{code}%22)&pageSize=200"
           f"&sortColumns=REPORT_DATE&sortTypes=-1&source=WEB&client=WEB")
    try:
        d = _get_json(url)
        rows = (d.get("result") or {}).get("data") or []
    except Exception as e:
        print(f"  ! div {symbol} 失败: {e}")
        rows = []
    if not rows:
        df = pl.DataFrame(schema={"symbol": pl.Utf8, "report_date": pl.Date,
                                   "ex_div_date": pl.Date, "dps": pl.Float64,
                                   "progress": pl.Utf8})
        df.write_parquet(path)
        return df
    recs = []
    for r in rows:
        ex = r.get("EX_DIVIDEND_DATE")
        if not ex:
            continue
        recs.append({
            "symbol": symbol,
            "report_date": (r.get("REPORT_DATE") or "")[:10],
            "ex_div_date": ex[:10],
            "dps": (float(r.get("PRETAX_BONUS_RMB") or 0.0) / 10.0),  # 每10股→每股
            "progress": r.get("ASSIGN_PROGRESS"),
        })
    df = pl.DataFrame(recs, schema={"symbol": pl.Utf8, "report_date": pl.Utf8,
                                     "ex_div_date": pl.Utf8, "dps": pl.Float64,
                                     "progress": pl.Utf8})
    # 字符串→日期
    for c in ("report_date", "ex_div_date"):
        df = df.with_columns(pl.col(c).str.strptime(pl.Date, "%Y-%m-%d", strict=False))
    # 仅保留已实施分配，且去重(同日多事件)
    df = df.filter(pl.col("progress") == "实施分配")
    df = df.filter(pl.col("dps") > 0)
    df = df.sort("ex_div_date").unique(subset=["symbol", "ex_div_date"], keep="last")
    df.write_parquet(path)
    return df


# ---------------- 每股指标 / 盈利能力（估值+质量，point-in-time）----------------
_FIN_MAP = {
    "每股净资产_最新股数": "bvps",
    "每股经营现金流": "ocfps",
    "每股股东自由现金流量": "fcfps",
    "净资产收益率_平均": "roe",
    "基本每股收益": "eps",
}


def fetch_financials_one(symbol: str) -> pl.DataFrame:
    """单只每股指标+盈利能力，缓存 fin/<sym>.parquet。

    返回列: report_date(Date), bvps, ocfps, fcfps, roe, eps（按报告期）。
    用于 point-in-time 估值(PB=价/bvps)、质量(FCF覆盖股息、ROE、红利持续性)。
    """
    path = os.path.join(FIN_CACHE, f"{symbol}.parquet")
    if os.path.exists(path):
        cached = pl.read_parquet(path)
        if cached.height > 0:
            return cached
    import akshare as ak
    try:
        df = ak.stock_financial_abstract(symbol=symbol[2:])
    except Exception as e:
        print(f"  ! fin {symbol} 失败: {e}")
        df = None
    if df is None:
        out = pl.DataFrame(schema={"report_date": pl.Date, "bvps": pl.Float64,
                                   "ocfps": pl.Float64, "fcfps": pl.Float64,
                                   "roe": pl.Float64, "eps": pl.Float64})
        out.write_parquet(path)
        return out
    # akshare 返回 pandas → 转 polars 再处理
    pdf = pl.from_pandas(df)
    if pdf.height == 0:
        out = pl.DataFrame(schema={"report_date": pl.Date, "bvps": pl.Float64,
                                   "ocfps": pl.Float64, "fcfps": pl.Float64,
                                   "roe": pl.Float64, "eps": pl.Float64})
        out.write_parquet(path)
        return out
    sub = pdf.filter(pl.col("指标").is_in(list(_FIN_MAP.keys())))
    sub = sub.with_columns(pl.col("指标").map_elements(
        lambda x: _FIN_MAP.get(x, x), return_dtype=pl.Utf8))
    date_cols = [c for c in pdf.columns if len(c) >= 8 and c[:4].isdigit()]
    long = sub.melt(id_vars=["指标"], value_vars=date_cols,
                    variable_name="report_date", value_name="val")
    # 同 (指标, 报告期) 去重（如 基本每股收益 在多个选项重复）
    long = long.unique(subset=["指标", "report_date"], keep="last")
    wide = long.pivot(values="val", index="report_date", on="指标")
    wide = wide.with_columns(pl.col("report_date").str.strptime(pl.Date, "%Y%m%d", strict=False))
    for c in ("bvps", "ocfps", "fcfps", "roe", "eps"):
        if c in wide.columns:
            wide = wide.with_columns(pl.col(c).cast(pl.Float64, strict=False))
        else:
            wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    wide = wide.filter(pl.col("bvps").is_not_null())
    wide = wide.sort("report_date")
    wide.write_parquet(path)
    return wide


def build_financials_table(symbols: list[str], workers: int = 4, sleep_s: float = 0.05) -> dict:
    """批量抓财务并缓存到 fin/。返回 {symbol: DataFrame}。"""
    out = {}
    done = 0
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_financials_one, s): s for s in symbols}
        for f in as_completed(futs):
            try:
                out[futs[f]] = f.result()
            except Exception:
                pass
            done += 1
            if done % 200 == 0:
                print(f"  [fin] {done}/{len(symbols)}")
            time.sleep(sleep_s)
    return out


def build_dividend_table(symbols: list[str], workers: int = 4, sleep_s: float = 0.02) -> pl.DataFrame:
    """批量拉取全市场分红明细并合并。后台跑，缓存到 div/ 与 dividend_table.parquet。"""
    combined_path = os.path.join(CACHE, "dividend_table.parquet")
    frames = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_dividend_one, s): s for s in symbols}
        for f in as_completed(futs):
            try:
                frames.append(f.result())
            except Exception:
                pass
            done += 1
            if done % 500 == 0:
                print(f"  [div] {done}/{len(symbols)}")
            time.sleep(sleep_s)
    if frames:
        out = pl.concat(frames, how="vertical")
    else:
        out = pl.DataFrame(schema={"symbol": pl.Utf8, "report_date": pl.Date,
                                    "ex_div_date": pl.Date, "dps": pl.Float64, "progress": pl.Utf8})
    # 确定性落盘：按 (symbol, ex_div_date) 排序，保证 dividend_table.parquet
    # 行序与构建时的线程完成顺序无关（复现性 P0）。
    out = out.sort(["symbol", "ex_div_date"])
    out.write_parquet(combined_path)
    print(f"  [div] 合并完成: {out.height} 条分红事件, {out['symbol'].n_unique()} 只")
    return out


def load_dividend_table(use_cache: bool = True) -> pl.DataFrame:
    path = os.path.join(CACHE, "dividend_table.parquet")
    if use_cache and os.path.exists(path):
        return pl.read_parquet(path)
    return pl.DataFrame(schema={"symbol": pl.Utf8, "report_date": pl.Date,
                                 "ex_div_date": pl.Date, "dps": pl.Float64, "progress": pl.Utf8})


# ---------------- 主入口（全市场建表 / 并行分片预抓）----------------
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ROOT)
    from sepa.data import fetch_all_symbols, fetch_delisted_symbols
    mode = sys.argv[1] if len(sys.argv) > 1 else "div"
    syms = fetch_all_symbols()
    try:
        delisted = fetch_delisted_symbols()["symbol"].to_list()
    except Exception:
        delisted = []
    all_syms = sorted(set(syms + delisted))
    if mode == "raw":
        # 并行分片预抓未复权日线：优先用全量分红表里的标的（与回测口径一致），
        # 若分红表不存在则退回全市场。
        dt_path = os.path.join(CACHE, "dividend_table.parquet")
        if os.path.exists(dt_path):
            dt = pl.read_parquet(dt_path)
            raw_syms = sorted(dt["symbol"].unique().to_list())
        else:
            raw_syms = all_syms
        print(f"并行分片预抓 {len(raw_syms)} 只未复权日线（双源均摊，已缓存跳过）...")
        build_raw_table(raw_syms, workers=16)
        print("raw 预抓完成。")
    else:
        print(f"全市场 {len(all_syms)} 只，开始拉取分红明细（后台）...")
        build_dividend_table(all_syms)
        print("完成。")
