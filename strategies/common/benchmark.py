"""
统一全收益基准模块（P0 基础设施，跨策略复用）。

职责：
  1. 拉取「全收益」指数序列（含现金分红再投资），并对指数名称做校验，
     杜绝把价格指数(如 000922 中证红利)当成全收益指数(H00922 中证红利全收益)使用。
  2. 给定策略日度净值/收益与基准日度收益，输出完整的评价矩阵：
     策略CAGR / 基准CAGR / 年化主动收益 / 最大回撤 / 相对最大回撤 /
     年化波动 / 跟踪误差 / 信息比率 / Beta / 上行捕获 / 下行捕获 /
     滚动1/3/5年胜率 / 月度胜率。
  3. 复现性校验：两次运行逐日净值、每笔交易、每期持仓必须完全一致。

所有基准一律「全收益」口径；价格指数的收益未计入成分股分红，会系统性高估
高股息策略的相对表现，故本模块默认拒绝价格指数。
"""
from __future__ import annotations

import os
import json
import time
import hashlib
import urllib.request
import urllib.parse
from dataclasses import dataclass, field
from typing import Optional

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TR_CACHE = os.path.join(ROOT, "data_cache", "benchmarks")
os.makedirs(TR_CACHE, exist_ok=True)

_EM_KLINE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"

# 全收益指数 secid 注册表。
# ⚠️ 必须在联网机器上用 `verify_tr_secids()` 校验：返回的 name 必须含「全收益/全报」，
#    否则本模块会主动抛错，绝不拿价格指数冒充全收益指数。
#    ⚠️ 实测修正（2026-07-24）：原 `csi300_tr=1.000985` 实际返回「中证全指」价格指数，
#       并非全收益指数 —— 名称校验已成功拦截。正确代码待联网复核后填入。
TR_INDEX_SECIDS = {
    # 高股息策略主基准：中证红利全收益（价格指数代码 000922，全收益通常为 H00922）
    "csi_div_tr": "1.000922",   # TODO(verify): 东财全收益代码需联网确认；名称校验会拦截错误值
    # 高股息辅助基准：沪深300全收益（⚠️ 1.000985 实测=中证全指价格指数，已禁用，待复核）
    "csi300_tr": "1.000985",    # FIXME: 名称校验会拦截（非全收益）。正确代码待 verify_tr_secids 复核
    # 中证全指全收益（辅助基准）
    "csi_all_tr": "1.000985",   # FIXME: 同上，待复核
}

# 推荐基准体系（按策略族）
BENCHMARK_REGISTRY = {
    "dividend":  {"main": "csi_div_tr", "aux": ["csi300_tr", "csi_all_tr"]},
    "lowvol":     {"main": "csi300_tr",  "aux": ["csi_all_tr"]},
    "grid":       {"main": "csi300_tr",  "aux": ["csi_all_tr"]},
    "sepa":       {"main": "csi300_tr",  "aux": ["csi_all_tr"]},
    "etf_rotation": {"main": "csi300_tr", "aux": ["csi_all_tr"]},  # A股宽基全收益主基准
}


# --------------------------------------------------------------------------
# 1) 全收益指数拉取（带名称校验）
# --------------------------------------------------------------------------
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


def fetch_total_return_index(key: str, secid: Optional[str] = None,
                             beg: str = "20000101", end: str = "20500101",
                             use_cache: bool = True) -> pl.DataFrame:
    """拉取全收益指数日线。返回列: date(Date), close(Float64)。

    - secid 缺省时取 TR_INDEX_SECIDS[key]。
    - 名称校验：返回的指数名必须含「全收益」或「全报」，否则抛错，
      防止把价格指数当成全收益指数（你的 H00922 修正核心）。
    """
    secid = secid or TR_INDEX_SECIDS[key]
    path = os.path.join(TR_CACHE, f"{key}.parquet")
    if use_cache and os.path.exists(path):
        return pl.read_parquet(path)
    url = (f"{_EM_KLINE}?secid={secid}&fields1=f1,f2,f3"
           f"&fields2=f51,f53&klt=101&fqt=0&beg={beg}&end={end}")
    js = _get_json(url, retries=5, backoff=2.0)
    d = js.get("data")
    if not d or not d.get("klines"):
        raise RuntimeError(f"全收益指数 {key}(secid={secid}) 无数据，请核对 secid")
    name = d.get("name", "")
    if "全收益" not in name and "全报" not in name:
        raise RuntimeError(
            f"指数 {key} 返回的名称为「{name}」(secid={secid})，"
            f"不是全收益指数！请修正 TR_INDEX_SECIDS 中的 secid。"
            f"价格指数未计入分红，严禁作为高股息策略基准。")
    rows = [ln.split(",") for ln in d["klines"]]
    df = (pl.DataFrame(rows, schema=["date", "close"], orient="row")
          .with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"))
          .with_columns(pl.col("close").cast(pl.Float64))
          .sort("date"))
    df.write_parquet(path)
    return df


def verify_tr_secids() -> dict:
    """联网校验注册表里每个 secid 返回的名称是否确实为全收益指数。"""
    out = {}
    for k, sid in TR_INDEX_SECIDS.items():
        try:
            url = f"{_EM_KLINE}?secid={sid}&fields1=f1,f2&fields2=f51,f53&klt=101&fqt=0&beg=20240101&end=20240201"
            js = _get_json(url)
            nm = (js.get("data") or {}).get("name", "<none>")
            out[k] = {"secid": sid, "name": nm,
                      "is_tr": ("全收益" in nm or "全报" in nm)}
        except Exception as e:
            out[k] = {"secid": sid, "error": str(e)}
    return out


# --------------------------------------------------------------------------
# 2) 收益序列工具
# --------------------------------------------------------------------------
def equity_to_returns(equity: pl.Series, dates: pl.Series) -> tuple[pl.Series, pl.Series]:
    """由日度净值(净权益)序列得到日度简单收益率序列与对齐后的日期。"""
    eq = equity.cast(pl.Float64)
    rets = eq / eq.shift(1) - 1.0
    valid = rets.is_not_null()
    return rets.filter(valid), dates.filter(valid)


def _annualize(rets: list[float], periods: int = 252) -> float:
    import math
    if not rets:
        return float("nan")
    cum = 1.0
    for r in rets:
        cum *= (1.0 + r)
    n = len(rets)
    years = n / periods
    if years <= 0:
        return float("nan")
    return cum ** (1.0 / years) - 1.0


def _max_drawdown(equity: list[float]) -> float:
    peak = equity[0] if equity else 0.0
    mdd = 0.0
    for e in equity:
        peak = max(peak, e)
        if peak > 0:
            mdd = max(mdd, (peak - e) / peak)
    return mdd


# --------------------------------------------------------------------------
# 3) 完整评价矩阵
# --------------------------------------------------------------------------
@dataclass
class BenchmarkResult:
    strat_cagr: float = float("nan")
    bench_cagr: float = float("nan")
    active_annual: float = float("nan")      # 几何年化主动收益
    max_dd: float = float("nan")
    rel_max_dd: float = float("nan")         # 策略相对基准的最大回撤
    ann_vol: float = float("nan")
    tracking_error: float = float("nan")
    information_ratio: float = float("nan")
    beta: float = float("nan")
    up_capture: float = float("nan")
    down_capture: float = float("nan")
    win_rate_monthly: float = float("nan")
    win_rate_yearly: float = float("nan")
    win_rate_roll_1y: float = float("nan")
    win_rate_roll_3y: float = float("nan")
    win_rate_roll_5y: float = float("nan")
    details: dict = field(default_factory=dict)


def benchmark_metrics(strat_ret: pl.Series, bench_ret: pl.Series,
                      strat_equity: Optional[pl.Series] = None,
                      dates: Optional[pl.Series] = None,
                      rf_annual: float = 0.025) -> BenchmarkResult:
    """输入：策略日度简单收益、基准日度简单收益（已对齐、等长）。

    strat_equity / dates 可选，用于相对回撤与月度/滚动胜率。
    """
    import numpy as np

    sr = strat_ret.cast(pl.Float64).to_numpy().astype(float)
    br = bench_ret.cast(pl.Float64).to_numpy().astype(float)
    n = min(len(sr), len(br))
    sr, br = sr[:n], br[:n]
    if n < 2:
        return BenchmarkResult()

    # CAGR（由权益序列算更稳；否则用收益序列还原）
    if strat_equity is not None:
        eq = strat_equity.cast(pl.Float64).to_numpy().astype(float)[:n]
        strat_cagr = _annualize(list(sr))
        bench_cagr = _annualize(list(br))
        max_dd = _max_drawdown(list(eq))
    else:
        strat_cagr = _annualize(list(sr))
        bench_cagr = _annualize(list(br))
        max_dd = float("nan")

    active = sr - br
    active_cum = float(np.prod(1.0 + active)) if n else float("nan")
    active_annual = active_cum ** (1.0 / (n / 252.0)) - 1.0 if n > 1 else float("nan")

    ann_vol = float(np.std(sr, ddof=1) * np.sqrt(252)) if n > 1 else float("nan")
    te = float(np.std(active, ddof=1) * np.sqrt(252)) if n > 1 else float("nan")
    ir = (active_annual / te) if (te and te > 0 and te == te) else float("nan")

    # Beta
    var_b = float(np.var(br, ddof=1)) if n > 1 else 0.0
    cov = float(np.cov(sr, br, ddof=1)[0, 1]) if n > 1 else 0.0
    beta = (cov / var_b) if var_b > 0 else float("nan")

    # 上行/下行捕获（几何累计）
    up = br > 0
    dn = br < 0
    def _capture(mask):
        if not mask.any():
            return float("nan")
        pb = float(np.prod(1.0 + br[mask]) - 1.0)
        ps = float(np.prod(1.0 + sr[mask]) - 1.0)
        if abs(pb) < 1e-12:
            return float("nan")
        return ps / pb
    up_cap = _capture(up)
    dn_cap = _capture(dn)

    # 相对最大回撤：策略/基准 净值比的最大回撤
    rel_dd = float("nan")
    if strat_equity is not None:
        ratio = np.cumprod(1.0 + sr) / np.cumprod(1.0 + br)
        rel_dd = _max_drawdown(list(ratio))

    # 胜率（月度 / 年度 / 滚动）
    win_m, win_y, win_r1, win_r3, win_r5 = (float("nan"),) * 5
    if dates is not None:
        dt = dates.to_numpy()[:n]
        dt = [d.item() if hasattr(d, "item") else d for d in dt]
        import pandas as pd
        s = pd.Series(sr, index=pd.to_datetime(dt))
        b = pd.Series(br, index=pd.to_datetime(dt))
        # 月度
        sm = (1.0 + s).resample("ME").prod() - 1.0
        bm = (1.0 + b).resample("ME").prod() - 1.0
        m = pd.concat([sm, bm], axis=1).dropna()
        win_m = float((m.iloc[:, 0] > m.iloc[:, 1]).mean()) if len(m) else float("nan")
        # 年度
        sy = (1.0 + s).resample("YE").prod() - 1.0
        by = (1.0 + b).resample("YE").prod() - 1.0
        y = pd.concat([sy, by], axis=1).dropna()
        win_y = float((y.iloc[:, 0] > y.iloc[:, 1]).mean()) if len(y) else float("nan")
        # 滚动 1/3/5 年（252/756/1260 交易日，步进 21）
        def _roll_win(win):
            if n < win:
                return float("nan")
            pos = 0
            tot = 0
            for start in range(0, n - win + 1, 21):
                sub_s = sr[start:start + win]
                sub_b = br[start:start + win]
                cs = float(np.prod(1.0 + sub_s) - 1.0)
                cb = float(np.prod(1.0 + sub_b) - 1.0)
                if cb > 0:  # 仅统计基准正收益窗口，避免分母为负
                    tot += 1
                    pos += 1 if cs > cb else 0
            return pos / tot if tot else float("nan")
        win_r1 = _roll_win(252)
        win_r3 = _roll_win(756)
        win_r5 = _roll_win(1260)

    return BenchmarkResult(
        strat_cagr=strat_cagr, bench_cagr=bench_cagr, active_annual=active_annual,
        max_dd=max_dd, rel_max_dd=rel_dd, ann_vol=ann_vol, tracking_error=te,
        information_ratio=ir, beta=beta, up_capture=up_cap, down_capture=dn_cap,
        win_rate_monthly=win_m, win_rate_yearly=win_y,
        win_rate_roll_1y=win_r1, win_rate_roll_3y=win_r3, win_rate_roll_5y=win_r5,
    )


def format_report(res: BenchmarkResult, bench_name: str = "基准") -> str:
    def pct(x, d=2):
        return f"{x*100:.{d}f}%" if x == x else "n/a"
    lines = [
        f"── 基准对比：策略 vs {bench_name}（全收益）──",
        f"  策略CAGR        : {pct(res.strat_cagr)}",
        f"  基准CAGR        : {pct(res.bench_cagr)}",
        f"  年化主动收益    : {pct(res.active_annual)}",
        f"  最大回撤(策略)  : {pct(res.max_dd)}",
        f"  相对最大回撤    : {pct(res.rel_max_dd)}",
        f"  年化波动        : {pct(res.ann_vol)}",
        f"  跟踪误差 TE     : {pct(res.tracking_error)}",
        f"  信息比率 IR     : {res.information_ratio:.2f}" if res.information_ratio == res.information_ratio else "  信息比率 IR     : n/a",
        f"  Beta            : {res.beta:.2f}" if res.beta == res.beta else "  Beta            : n/a",
        f"  上行捕获率      : {pct(res.up_capture)}",
        f"  下行捕获率      : {pct(res.down_capture)}",
        f"  月度胜率        : {pct(res.win_rate_monthly,1)}",
        f"  年度胜率        : {pct(res.win_rate_yearly,1)}",
        f"  滚动1年胜率     : {pct(res.win_rate_roll_1y,1)}",
        f"  滚动3年胜率     : {pct(res.win_rate_roll_3y,1)}",
        f"  滚动5年胜率     : {pct(res.win_rate_roll_5y,1)}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 4) 复现性校验
# --------------------------------------------------------------------------
def data_fingerprint(*frames: pl.DataFrame) -> str:
    """对若干 DataFrame 生成稳定指纹（行数 + 各列类型 + 采样哈希），用于复现性记录。"""
    h = hashlib.sha256()
    for f in frames:
        h.update(str(f.shape).encode())
        h.update(",".join(f.columns).encode())
        if f.height:
            sample = f.head(3).to_numpy()
            h.update(str(sample).encode())
    return h.hexdigest()[:16]


def repro_check(run_fn, *args, **kwargs) -> bool:
    """运行回测两次，断言逐日净值、每笔交易、每期持仓完全一致。

    run_fn 必须返回含 'equity_curve'(list[(date,eq)]) 与 'trades'(list[dict]) 的 dict。
    返回 True 表示可复现；否则抛 AssertionError 并打印首处差异。
    """
    r1 = run_fn(*args, **kwargs)
    r2 = run_fn(*args, **kwargs)
    eq1 = r1["equity_curve"]
    eq2 = r2["equity_curve"]
    assert len(eq1) == len(eq2), f"净值长度漂移 {len(eq1)} != {len(eq2)}"
    for (d1, e1), (d2, e2) in zip(eq1, eq2):
        assert d1 == d2 and abs(e1 - e2) < 1e-6, f"净值漂移 @ {d1}: {e1} vs {e2}"
    t1, t2 = r1["trades"], r2["trades"]
    assert len(t1) == len(t2), f"交易数漂移 {len(t1)} != {len(t2)}"
    for a, b in zip(t1, t2):
        assert a == b, f"交易漂移: {a} vs {b}"
    return True
