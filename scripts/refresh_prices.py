"""增量刷新 div_cycle / dividend_crash 回测所需的最新交易日数据。

为什么需要它：
  data.fetch_raw / fetch_index 读的是本地缓存且**只建一次、从不再拉**；
  缓存最后一天停在 2026-07-20，而今天已收盘（2026-07-23），回测若读缓存会缺 07-21/22/23。
  本脚本按「每只标的现有缓存的最后一天」向数据源补拉新交易日并**追加**，
  不重拉全历史，速度快、可每天收盘后跑一次。

数据源策略（2026-07-23 校准）：
  - 东方财富 push2his 当前被限流（并发易触发连接重置），故**优先新浪 K 线 JSON**
    （独立 host、不复权、限流宽松；与东财 fqt=0 同 schema，下游仅用 open/close，可直接拼接）。
  - 新浪单只拉全量 → 只取 date > 现有最后日 的部分 append（保留东财历史 + 补 07-21/22/23）。
  - 新浪失败再回退东财。

覆盖范围：
  1) raw 价格缓存（data_cache/dividend_crash/raw/）：所有已有缓存股 + 分红表股。
  2) 指数缓存（idx_sh000300）：股灾/回撤信号用。
  分红表本身已含未来除息日（RPT_SHAREBONUS_DET 含预案），无需刷新。

用法：
  python scripts/refresh_prices.py            # 增量补到今天（新浪优先）
  python scripts/refresh_prices.py --date 2026-07-23
  python scripts/refresh_prices.py --no-index  # 只刷价格
"""
import os
import sys
import glob
import time
import argparse
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import polars as pl
from concurrent.futures import ThreadPoolExecutor, as_completed

from strategies.dividend_crash import data as D


def _fmt(d: date) -> str:
    return d.strftime("%Y%m%d")


def _last_date(path: str):
    if os.path.exists(path):
        try:
            c = pl.read_parquet(path)
            if c.height:
                return c.get_column("date").max()
        except Exception:
            pass
    return None


def refresh_one_raw(sym: str, target: date) -> int:
    """增量补拉单只 raw 价格，返回新增行数。已到 target 的股直接跳过（省无效请求）。

    新浪优先（fqt=0 不复权，与东财缓存同 schema），失败回退东财。
    """
    path = os.path.join(D.RAW_CACHE, f"{sym}.parquet")
    last = _last_date(path)
    if last is not None and last >= target:
        return 0  # 已是最新，跳过
    # 新浪拉全量（末尾到今天），再裁掉已缓存部分
    df = D._fetch_sina_raw(sym)
    if df.height == 0:
        df = D._fetch_em_raw(sym, _fmt(last) if last else "0", "20500101")  # 回退东财
        if df.height == 0:
            return 0
    if last is not None:
        df = df.filter(pl.col("date") > last)
    if df.height == 0:
        return 0
    if os.path.exists(path):
        try:
            old = pl.read_parquet(path)
            df = pl.concat([old, df], how="vertical")
        except Exception:
            pass
    df = df.sort("date").unique(subset=["date"], keep="last")
    df.write_parquet(path)
    return df.height


def refresh_index(sym: str = "sh000300") -> int:
    path = os.path.join(D.CACHE, f"idx_{sym}.parquet")
    last = _last_date(path)
    if last is None:
        df = D.fetch_index(sym)
        return df.height if df is not None else 0
    df = D._fetch_sina_raw(sym)
    if df.height == 0:
        df = D._fetch_em_raw(sym, _fmt(last), "20500101")
        if df.height == 0:
            return 0
    df = df.filter(pl.col("date") > last)
    if df.height == 0:
        return 0
    c = pl.read_parquet(path)
    out = pl.concat([c, df], how="vertical").sort("date").unique(subset=["date"], keep="last")
    out.write_parquet(path)
    return df.height


def collect_symbols() -> list[str]:
    raw_syms = {os.path.basename(f)[:-8] for f in glob.glob(os.path.join(D.RAW_CACHE, "*.parquet"))}
    div_syms = set()
    dt_path = os.path.join(D.CACHE, "dividend_table.parquet")
    if os.path.exists(dt_path):
        try:
            div_syms = set(pl.read_parquet(dt_path, columns=["symbol"]).get_column("symbol").to_list())
        except Exception:
            pass
    return sorted(raw_syms | div_syms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=date.today().isoformat(), help="目标日期（仅用于日志）")
    ap.add_argument("--no-index", action="store_true", help="跳过指数刷新")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    syms = collect_symbols()
    target = date.fromisoformat(args.date)
    print(f"[refresh] 目标日期 {args.date}；待刷新 {len(syms)} 只价格缓存", flush=True)
    t0 = time.time()
    done = 0
    added = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(refresh_one_raw, s, target): s for s in syms}
        for f in as_completed(futs):
            try:
                added += f.result()
            except Exception as e:
                print(f"  ! {futs[f]} 异常: {e}", flush=True)
            done += 1
            if done % 500 == 0:
                print(f"  [raw] {done}/{len(syms)}  累计新增 {added} 行 {time.time()-t0:.0f}s", flush=True)
    print(f"[refresh] 价格完成：{done} 只，新增 {added} 行，{time.time()-t0:.0f}s", flush=True)

    if not args.no_index:
        n = refresh_index("sh000300")
        print(f"[refresh] 指数 idx_sh000300 新增 {n} 行", flush=True)

    # 验证
    sample = pl.read_parquet(os.path.join(D.RAW_CACHE, "sh601398.parquet"))
    print(f"[refresh] 校验 工行 raw 最新: {sample.get_column('date').max()}  close={sample.tail(1)['close'][0]}")


if __name__ == "__main__":
    main()
