#!/usr/bin/env python3
"""
build_regime_cache.py — 预拉取指数择时所需的 3 只指数并写入 regime 缓存。

背景: features.add_regime_layer 在首次运行时才拉指数(东方财富 push2his)，
且对蓝筹/指数限流时会降级为「全 1.0 无择时」。预先把
  - 宽基锚:     沪深300 (sh000300)
  - 确认指数:   创业板指 (sz399006) / 中证500 (sh000905)
缓存到 data_cache/regime_index.parquet，可使 l6 --regime 直接命中缓存、
稳定输出 5 档暴露系数(1.0/0.8/0.5/0.3/0.0)，不受运行时限流影响。

用法:
  python3 scripts/build_regime_cache.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import polars as pl
import sepa.features as features

CACHE = os.path.join(ROOT, "data_cache", "regime_index.parquet")
INDICES = ("sh000300", "sz399006", "sh000905")
BEG, END, FQT = "1990-01-01", "2050-01-01", 1

if __name__ == "__main__":
    for secid in INDICES:
        df = features._load_index(secid, BEG, END, CACHE, FQT)
        print(f"  {secid}: {'NONE(拉取失败)' if df is None else df.height} 行")
    if os.path.exists(CACHE):
        cf = pl.read_parquet(CACHE)
        print(f"缓存就绪 -> {CACHE}")
        print(f"  列: {cf.columns}")
        print(f"  日期范围: {cf['date'].min()} .. {cf['date'].max()}")
    else:
        print("缓存未生成(全部指数拉取失败，请检查网络/东方财富接口)")
