"""
Point-in-Time（PIT）证券池标准（P0 基础设施，跨策略复用）。

用户评审明确要求：建立包含退市股的 point-in-time 全市场股票池，并完成
全生命周期回测。生存偏差的根因是「用今天存在的代码回测历史」——
某股票在 2005 年尚未上市、或 2015 年已退市、或当时正 ST/停牌/涨跌停，
都不应被当作「当时可买」。

本模块把 PIT 标准编码为可执行的判定函数：

  investable(symbol, as_of) == True  当且仅当在 as_of 这一天该标的：
    1. 已上市（list_date <= as_of）；
    2. 尚未退市（delist_date is None 或 delist_date > as_of）；
    3. 非 ST（若提供 st_fn）；
    4. 未停牌（若提供 suspend_fn，由「当日无成交」推断）；
    5. 非涨跌停锁定（若提供 limit_fn）。

退市股处理原则：退市后以实际退市价/可实现残值计价（由回测层的
价格源决定；本模块只负责「是否可入选」，不负责残值估算）。

数据依赖（均可联网获取，离线时优雅降级并在 manifest 标注）：
  - sepa.data.fetch_delisted_symbols()  -> (symbol, list_date, delist_date)
  - sepa.data.fetch_all_symbols()       -> 当前上市代码（无 list_date 时
                                           视为「自纪元起已上市」）
  - ST / 停牌 / 涨跌停：由调用方注入 st_fn / suspend_fn / limit_fn，
    缺省视为「不约束」（并在报告中标注缺失项）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, "data_cache")
os.makedirs(CACHE, exist_ok=True)

DelistMap = dict[str, tuple[Optional[pl.Date], Optional[pl.Date]]]  # sym -> (list, delist)
InvestableFn = Callable[[str, pl.Date], bool]


def load_delist_map(use_cache: bool = True) -> DelistMap:
    """构建 代码 -> (list_date, delist_date) 映射。

    退市股来自 fetch_delisted_symbols（含日期）；当前上市代码无 list_date，
    标记为 (None, None)（视为自纪元起可交易）。结果缓存到 data_cache。
    """
    cache_path = os.path.join(CACHE, "delist_map.parquet")
    if use_cache and os.path.exists(cache_path):
        df = pl.read_parquet(cache_path)
        return {r["symbol"]: (r["list_date"], r["delist_date"])
                for r in df.iter_rows(named=True)}

    from sepa.data import fetch_delisted_symbols, fetch_all_symbols
    df = fetch_delisted_symbols()
    m: DelistMap = {}
    for r in df.iter_rows(named=True):
        m[r["symbol"]] = (r.get("list_date"), r.get("delist_date"))
    # 当前上市：无 delist_date；list_date 未知 -> None（视为历来可交易）
    for s in fetch_all_symbols():
        m.setdefault(s, (None, None))
    out = pl.DataFrame(
        [(s, v[0], v[1]) for s, v in m.items()],
        schema=["symbol", "list_date", "delist_date"])
    out.write_parquet(cache_path)
    return m


def make_investable_fn(delisted_map: DelistMap,
                       st_fn: Optional[Callable[[str, pl.Date], bool]] = None,
                       suspend_fn: Optional[Callable[[str, pl.Date], bool]] = None,
                       limit_fn: Optional[Callable[[str, pl.Date], bool]] = None,
                       ) -> InvestableFn:
    """返回一个 (symbol, as_of) -> bool 的 PIT 可投资性判定函数。"""
    def investable(symbol: str, as_of: pl.Date) -> bool:
        info = delisted_map.get(symbol)
        if info is not None:
            list_d, delist_d = info
            # 已退市（退市日 <= 当前）
            if delist_d is not None and delist_d <= as_of:
                return False
            # 尚未上市（list_date 已知且晚于当前）
            if list_d is not None and list_d > as_of:
                return False
        if st_fn is not None and st_fn(symbol, as_of):
            return False
        if suspend_fn is not None and suspend_fn(symbol, as_of):
            return False
        if limit_fn is not None and limit_fn(symbol, as_of):
            return False
        return True
    return investable


@dataclass
class PITUniverse:
    """PIT 证券池标准的可执行封装。"""
    delisted_map: DelistMap
    st_fn: Optional[Callable[[str, pl.Date], bool]] = None
    suspend_fn: Optional[Callable[[str, pl.Date], bool]] = None
    limit_fn: Optional[Callable[[str, pl.Date], bool]] = None
    investable_fn: InvestableFn = field(init=False)

    def __post_init__(self):
        self.investable_fn = make_investable_fn(
            self.delisted_map, self.st_fn, self.suspend_fn, self.limit_fn)

    def is_investable(self, symbol: str, as_of: pl.Date) -> bool:
        return self.investable_fn(symbol, as_of)

    def report(self) -> dict:
        """报告 PIT 约束的覆盖范围（写入 manifest，缺项显式标注）。"""
        n_delist = sum(1 for v in self.delisted_map.values()
                       if v[1] is not None)
        return {
            "universe_size": len(self.delisted_map),
            "with_delist_date": n_delist,
            "st_filter": self.st_fn is not None,
            "suspend_filter": self.suspend_fn is not None,
            "limit_filter": self.limit_fn is not None,
            "note": "PIT 标准：已上市/未退市/非ST/未停牌/非涨跌停方可入选；"
                    "退市股以实际退市价计价",
        }


def build_default_universe(use_cache: bool = True,
                           with_status: bool = False) -> PITUniverse:
    """构建默认 PIT 证券池（仅含退市/上市日期约束；ST/停牌需联网另取）。

    with_status=True 时尝试注入 sepa.data 的停牌/涨跌停判定（需联网拉价）；
    默认 False，仅用上市/退市日期，避免离线时报错。
    """
    dm = load_delist_map(use_cache=use_cache)
    st_fn = suspend_fn = limit_fn = None
    if with_status:
        try:
            from sepa.data import mark_suspensions  # 占位：实际由价格源推断
            # 停牌/涨跌停判定依赖逐日价格，放在回测层执行更合适；
            # 此处仅保留钩子，缺省不注入以避免离线失败。
        except Exception:
            pass
    return PITUniverse(delisted_map=dm, st_fn=st_fn,
                       suspend_fn=suspend_fn, limit_fn=limit_fn)
