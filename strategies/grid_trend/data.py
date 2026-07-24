"""数据层：读取权威全历史面板 data_cache/l5_panel.parquet（前复权 fqt=1）。

关于复权（重要）：
- l5_panel.parquet 已是「前复权」行情，所有信号、成交、盈亏都基于同一前复权序列，
  因此内在一致：收益率已含分红/拆分的复权调整。
- 网格间距采用「百分比」定义（相对中枢的百分比带宽），与价格绝对水平无关，
  不会受前复权把历史价格缩放的影响。
- 注意：网格的「绝对价格线」是不复权视角下不存在的"虚拟前复权价"，但本策略只依据
  相对中枢的百分比档位(bucket)触发买卖，因此不影响逻辑正确性。
- 严禁混入不复权/后复权数据，否则信号与成交价不一致。
"""
from __future__ import annotations
import datetime as _dt
import polars as pl

PANEL_PATH = "data_cache/l5_panel.parquet"


def _as_date(s):
    if s is None:
        return None
    if isinstance(s, (_dt.date, _dt.datetime)):
        return s
    return _dt.datetime.strptime(s, "%Y-%m-%d").date()

# 默认计算的均线窗口；趋势中枢默认用 ma_long=120
MA_WINDOWS = (20, 60, 120, 250)
SLOPE_WINDOW = 20


def load_panel(start_date: str | None = None, end_date: str | None = None) -> pl.DataFrame:
    """读取全历史前复权面板。可裁剪日期区间以加速。"""
    df = pl.read_parquet(PANEL_PATH)
    sd, ed = _as_date(start_date), _as_date(end_date)
    if sd:
        df = df.filter(pl.col("date") >= sd)
    if ed:
        df = df.filter(pl.col("date") <= ed)
    return df.sort(["symbol", "date"])


def add_mas(df: pl.DataFrame, windows=MA_WINDOWS, slope_window=SLOPE_WINDOW) -> pl.DataFrame:
    """按标的计算 SMA 与其斜率（滚动 N 日百分比变化）。"""
    out = df
    for w in windows:
        out = out.with_columns(
            pl.col("close").rolling_mean(w, min_samples=w).over("symbol").alias(f"sma{w}")
        )
    for w in windows:
        s = pl.col(f"sma{w}")
        out = out.with_columns(
            ((s - s.shift(slope_window)) / s).over("symbol").alias(f"sma{w}_slope")
        )
    return out


def add_regime(
    df: pl.DataFrame,
    ma_long: int = 120,
    ma_mid: int = 60,
    ma_short: int = 20,
    slope_thresh: float = 0.0,
) -> pl.DataFrame:
    """在已含 SMA 的面板中追加 regime 列：1=多头, -1=空头, 0=震荡。

    多头：价格>长期均线 且 短期>=中期(均线多头排列) 且 长期均线斜率>阈值
    空头：价格<长期均线 且 长期均线斜率< -阈值
    其余：震荡（不参与网格）
    """
    c = pl.col("close")
    sl = pl.col(f"sma{ma_long}_slope")
    bull = (c > pl.col(f"sma{ma_long}")) & (pl.col(f"sma{ma_short}") >= pl.col(f"sma{ma_mid}")) & (sl > slope_thresh)
    bear = (c < pl.col(f"sma{ma_long}")) & (sl < -slope_thresh)
    return df.with_columns(pl.when(bull).then(1).when(bear).then(-1).otherwise(0).alias("regime"))


def liquid_universe(df: pl.DataFrame, top_n: int = 40, min_bars: int = 1200, lookback_years: int = 3) -> list[str]:
    """按近 lookback_years 年流动性(成交额近似=volume*close)排名取前 top_n 只，
    并要求全历史交易日数 >= min_bars（保证有足够样本）。"""
    last = df["date"].max()
    recent = df.filter(pl.col("date") >= last - _dt.timedelta(days=lookback_years * 365))
    liq = recent.group_by("symbol").agg(
        (pl.col("volume") * pl.col("close")).median().alias("liq")
    )
    bars = df.group_by("symbol").agg(pl.len().alias("n_total"))
    liq = liq.join(bars, on="symbol").filter(pl.col("n_total") >= min_bars)
    return liq.sort("liq", descending=True).head(top_n)["symbol"].to_list()
