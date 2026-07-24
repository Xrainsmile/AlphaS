"""
ETF / 指数动量轮动 —— 数据层（AKShare · 新浪源）。

数据源：AKShare（免费、Python 直连、抓公开财经网站，适合研究与原型验证）。
- 指数：ak.stock_zh_index_daily(symbol="sh000510")  —— 新浪源，A500/中证500/科创50 稳定可用。
- ETF ：ak.fund_etf_hist_sina(symbol="sh512890")    —— 新浪源，黄金/短债/红利低波/自由现金流ETF 可用。

为什么不用东财 push2his：
  东财端点（fund_etf_hist_em / index_zh_a_hist）在本机被限流（Connection aborted），
  且需要猜 secid；新浪源用代码符号（sh000300 / sh512890）无需 secid，更稳定。

资产映射说明（2026-07-24 实测可用）：
  a500       指数 sh000510   中证A500（价格指数，新浪源）
  csi500     指数 sh000905   中证500（价格指数，新浪源）
  tech       指数 sh000688   科创50（价格指数，新浪源，2020 起）
  div_lowvol ETF  sh512890   华泰柏瑞红利低波ETF（跟踪 930955，ETF 含分红≈总收益）
  fcf800     ETF  sh563580   自由现金流800ETF万家（跟踪 932368；2025-07-25 上市，历史短）
  gold       ETF  sh518880   黄金ETF（518880）
  short_bond ETF  sh511260   短债/货币ETF（511260，避险仓位，不参与排名）
  sp500     美股 SPY        标普500ETF（ak.stock_us_daily，含分红≈总收益）
  qqq       美股 QQQ        纳指100ETF（ak.stock_us_daily）
  commodity 美股 DBC        大宗商品ETF（Invesco DB Commodity；ak.stock_us_daily）
  semicon   行业ETF sh512480 半导体ETF（第二轮行业轮动，A股）
  military  行业ETF sh512660 军工ETF
  broker    行业ETF sh512880 证券ETF
  pharma    行业ETF sh512010 医药ETF
  consum    行业ETF sz159928 消费ETF
  robot     行业ETF sh562500 机器人ETF
  newenergy 行业ETF sh515030 新能源ETF

⚠️ 口径提示：
  - 指数走新浪「价格指数」未含分红；ETF 序列已含分红（NAV 口径≈总收益）。两者混用对
    动量排名有轻微偏差（高股息类 ETF 略占优）。原型阶段可接受；严谨回测建议统一切到
    聚宽 JQData 的全收益指数 / ETF 复权净值（见手册 §数据来源）。
  - fcf800 上市晚（2025-07），其 6 个月动量信号自 ~2026-01 起才有效；此前不参与排名。

缓存：data_cache/etf_rotation/<key>.parquet（列 date(Date), close(Float64)）。
"""
from __future__ import annotations
import os, time
import polars as pl
import akshare as ak

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, "data_cache", "etf_rotation")
os.makedirs(CACHE, exist_ok=True)

# src: "index" -> stock_zh_index_daily ; "etf" -> fund_etf_hist_sina ; "us" -> stock_us_daily
ASSETS = {
    "a500":       dict(name="中证A500",              src="index", code="sh000510", rankable=True),
    "csi500":     dict(name="中证500",               src="index", code="sh000905", rankable=True),
    "tech":       dict(name="科创50",                src="index", code="sh000688", rankable=True),
    "div_lowvol": dict(name="红利低波ETF(512890)",    src="etf",   code="sh512890", rankable=True),
    "fcf800":     dict(name="自由现金流800ETF(563580)", src="etf",  code="sh563580", rankable=True),
    "gold":       dict(name="黄金ETF(518880)",        src="etf",   code="sh518880", rankable=True),
    "short_bond": dict(name="短债货币ETF(511260)",    src="etf",   code="sh511260", rankable=False),
    "sp500":      dict(name="标普500ETF(SPY)",        src="us",    code="SPY",      rankable=True),
    "qqq":        dict(name="纳指100ETF(QQQ)",        src="us",    code="QQQ",      rankable=True),
    "commodity":  dict(name="大宗商品ETF(DBC)",       src="us",    code="DBC",      rankable=True),
    "semicon":    dict(name="半导体ETF(512480)",      src="etf",   code="sh512480", rankable=True),
    "military":   dict(name="军工ETF(512660)",         src="etf",   code="sh512660", rankable=True),
    "broker":     dict(name="证券ETF(512880)",         src="etf",   code="sh512880", rankable=True),
    "pharma":     dict(name="医药ETF(512010)",         src="etf",   code="sh512010", rankable=True),
    "consum":     dict(name="消费ETF(159928)",         src="etf",   code="sz159928", rankable=True),
    "robot":      dict(name="机器人ETF(562500)",       src="etf",   code="sh562500", rankable=True),
    "newenergy":  dict(name="新能源ETF(515030)",       src="etf",   code="sh515030", rankable=True),
}

_RATE_SLEEP = 0.6  # 新浪源请求间隔，避免被限流


def _get_frame(key: str) -> pl.DataFrame:
    meta = ASSETS[key]
    code = meta["code"]
    if meta["src"] == "index":
        raw = ak.stock_zh_index_daily(symbol=code)
        cols = ["date", "close"]
    elif meta["src"] == "us":
        raw = ak.stock_us_daily(symbol=code, adjust="qfq")
        cols = ["date", "close"]
    else:  # etf
        raw = ak.fund_etf_hist_sina(symbol=code)
        cols = ["date", "close"]
    df = (pl.from_pandas(raw[cols]) if hasattr(raw, "to_pandas") else pl.from_pandas(raw[cols]))
    # 兼容 date 已是 Date/Datetime 或仍为字符串两种情形
    if df["date"].dtype == pl.String:
        df = df.with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"))
    else:
        df = df.with_columns(pl.col("date").cast(pl.Date))
    df = (df.with_columns(pl.col("close").cast(pl.Float64))
            .sort("date"))
    return df


def fetch_series(key: str, beg: str = "20000101", end: str = "20500101",
                 use_cache: bool = True) -> pl.DataFrame:
    """拉取资产日线（新浪源）。返回列: date(Date), close(Float64)。"""
    if key not in ASSETS:
        raise KeyError(f"未知资产 {key}，可选: {list(ASSETS)}")
    path = os.path.join(CACHE, f"{key}.parquet")
    if use_cache and os.path.exists(path):
        return pl.read_parquet(path)
    time.sleep(_RATE_SLEEP)
    df = _get_frame(key)
    df = df.filter((pl.col("date") >= pl.lit(beg).str.strptime(pl.Date, "%Y%m%d")) &
                   (pl.col("date") <= pl.lit(end).str.strptime(pl.Date, "%Y%m%d")))
    df.write_parquet(path)
    return df


def fetch_all(keys=None, **kw) -> None:
    for k in (keys or list(ASSETS)):
        try:
            df = fetch_series(k, **kw)
            print(f"  [fetch] {k:11s} {ASSETS[k]['name']:22s} rows={df.height} "
                  f"{df['date'][0]}~{df['date'][-1]}")
        except Exception as e:
            print(f"  ! {k} 拉取失败: {type(e).__name__}: {e}")


def load_all(keys=None, **kw) -> dict[str, pl.DataFrame]:
    out = {}
    for k in (keys or list(ASSETS)):
        out[k] = fetch_series(k, use_cache=True, **kw)
    return out


def verify_data() -> dict:
    """打印每个资产的行数 / 起止日期 / 首末收盘价，确认数据可用（替代原 secid 校验）。"""
    out = {}
    for k, meta in ASSETS.items():
        try:
            df = fetch_series(k, use_cache=True)
            info = dict(name=meta["name"], src=meta["src"], code=meta["code"],
                        rows=df.height, start=str(df["date"][0]), end=str(df["date"][-1]),
                        first_close=float(df["close"][0]), last_close=float(df["close"][-1]))
        except Exception as e:
            info = dict(name=meta["name"], code=meta["code"], error=f"{type(e).__name__}: {e}")
        out[k] = info
        print(f"  {k:11s} {info.get('name',''):22s} rows={info.get('rows','-')} "
              f"{info.get('start','-')}~{info.get('end','-')}")
    return out


if __name__ == "__main__":
    import pprint
    pprint.pprint(verify_data())
