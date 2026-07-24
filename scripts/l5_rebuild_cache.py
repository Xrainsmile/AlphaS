import os,sys,time
sys.path.insert(0,".")
import sepa.data as data
from concurrent.futures import ThreadPoolExecutor, as_completed

syms=[s for s in data.fetch_all_symbols() if s.startswith(("sh","sz"))]
print("rebuild",len(syms),flush=True)
def work(s):
    try:
        df=data._fetch_em(s,"0","20500101",1)
        if df is None or df.height<1500:
            return s,"low"
        df.write_parquet(data._cache_path(s,"em_daily"))
        return s,df.height
    except Exception as e:
        return s,f"ERR:{e}"
t0=time.time(); ok=0; bad=0
with ThreadPoolExecutor(max_workers=32) as ex:
    futs=[ex.submit(work,s) for s in syms]
    for i,f in enumerate(as_completed(futs),1):
        s,h=f.result()
        if isinstance(h,int): ok+=1
        else: bad+=1
        if i%500==0: print("  ",i,"ok",ok,"bad",bad,round(time.time()-t0),"s",flush=True)
print("done ok",ok,"bad",bad,"time",round(time.time()-t0),"s",flush=True)
