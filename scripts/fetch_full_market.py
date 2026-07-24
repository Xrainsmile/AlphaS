"""B 批量拉全市场行情(在交易+退市)并缓存。
东方财富不限流，用线程池加速。fetch_daily 已带 parquet 缓存(断点续传)。
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import SAMPLE_START, SAMPLE_END
from sepa.data import fetch_all_symbols, fetch_delisted_symbols, fetch_daily

beg = SAMPLE_START.replace("-", "")
end = SAMPLE_END.replace("-", "")

def pull(sym):
    try:
        df = fetch_daily(sym, beg=beg, end=end, use_cache=True)
        return sym, (df.height if df is not None else 0), None
    except Exception as e:
        return sym, 0, str(e)[:60]

def main():
    active = fetch_all_symbols()
    dl = fetch_delisted_symbols()
    delisted = dl["symbol"].to_list()
    syms = sorted(set(active + delisted))
    print(f"全市场: 在交易 {len(active)} + 退市 {len(delisted)} = {len(syms)} 只")
    # 先看已缓存多少(断点续传)
    from sepa.data import _cache_path
    cached = sum(1 for s in syms if os.path.exists(_cache_path(s, "em_daily")))
    print(f"已缓存 {cached}/{len(syms)}, 拉取 {len(syms)-cached} 只...")
    todo = [s for s in syms if not os.path.exists(_cache_path(s, "em_daily"))]
    t0 = time.time(); ok = 0; fail = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(pull, s): s for s in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            sym, n, err = fut.result()
            if err or n == 0:
                fail += 1
            else:
                ok += 1
            if i % 200 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  ok={ok} fail={fail}  ({time.time()-t0:.0f}s)")
    print(f"完成: ok={ok} fail={fail} 用时 {time.time()-t0:.0f}s")
    print(f"缓存总计: {sum(1 for s in syms if os.path.exists(_cache_path(s,'em_daily')))}/{len(syms)}")

if __name__ == "__main__":
    main()
