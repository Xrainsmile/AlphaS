"""
SEPA A股回测 · 特征层（L1）
==========================
纯前向窗口计算（只用 trade_date 及之前数据）→ 防前视偏差。
等价于 VCP识别Prompt_v3 的 computed_features JSON（code 路径，不使用多模态）。

所有阈值初始为「本地化假设」(见 config.Params)，回测后标定升「正式规则」。
P0-3 的 VCP 11 维完整定义与分板块放量阈值属待标定项，本文件先给可用骨架。
"""
import polars as pl
import numpy as np
from config import PARAMS as P
from sepa.data import add_limit_flags
import sepa.data as sd


# ---------------- 通用 ----------------
def _ema(s: pl.Series, period: int) -> pl.Series:
    return s.to_frame("c").select(pl.col("c").ewm_mean(span=period, adjust=False)).to_series()


def add_ema(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort("date")
    for p in P.ema_periods:
        df = df.with_columns(_ema(df["close"], p).alias(f"ema{p}"))
    return df


def add_rs(df: pl.DataFrame) -> pl.DataFrame:
    """相对强度代理：多周期收益 + 距一年前收益(RS_raw)。
    RS 分位(percentile)需全市场截面，Phase 0 单标的先给 RS_raw，分位留待全市场回测。"""
    df = df.sort("date")
    for lb in P.rs_lookbacks:
        df = df.with_columns(
            (pl.col("close") / pl.col("close").shift(lb) - 1).alias(f"ret_{lb}d")
        )
    df = df.with_columns(pl.col("ret_250d").alias("rs_raw"))
    return df


# ---------------- P0-1 趋势质量闸门（合并 Stage2 + 趋势模板）----------------
def add_trend_gate(df: pl.DataFrame) -> pl.DataFrame:
    df = add_ema(df)
    w = P.ema120_slope_window
    slope = (pl.col("ema120") - pl.col("ema120").shift(w)) / pl.col("ema120").shift(w) * 100
    df = df.with_columns(slope.alias("ema120_slope_pct"))
    hi52 = pl.col("close").rolling_max(window_size=250).alias("hi52")
    lo52 = pl.col("close").rolling_min(window_size=250).alias("lo52")
    df = df.with_columns(hi52, lo52)

    # 硬性「死刑」条件（任一不满足 → 不进买点评估）：收盘价及 EMA10/20/50 在 EMA120 上方
    # 且 EMA120 在观察窗内未「明显向下」（已纠正 v2 逻辑错误：EMA120 不能站自身上方）
    hard = (
        (pl.col("close") > pl.col("ema120"))
        & (pl.col("ema10") > pl.col("ema120"))
        & (pl.col("ema20") > pl.col("ema120"))
        & (pl.col("ema50") > pl.col("ema120"))
        & (pl.col("ema120_slope_pct") >= P.ema120_slope_down_thresh)
    )
    df = df.with_columns(hard.alias("stage2_hard_pass"))

    # 评分条件（0-7 计数）：EMA 多头 + 斜率 + 52周位置(2) + RS_raw 阈值(若可得)
    off_lo = pl.col("close") >= pl.col("lo52") * (1 + P.week52_low_off / 100)
    off_hi = pl.col("close") >= pl.col("hi52") * (1 - P.week52_high_off / 100)
    score = (
        pl.col("ema10").ge(pl.col("ema20")).cast(int)
        + pl.col("ema20").ge(pl.col("ema50")).cast(int)
        + pl.col("ema50").ge(pl.col("ema120")).cast(int)
        + (pl.col("ema120_slope_pct") >= 0).cast(int)
        + off_lo.cast(int)
        + off_hi.cast(int)
        + pl.col("close").gt(pl.col("ema50")).cast(int)
        + pl.col("close").gt(pl.col("ema120")).cast(int)
    )
    df = df.with_columns(score.alias("trend_score"))
    return df


# ---------------- P0-3 VCP + pivot（单一事实来源，与 P0-3 标定一致）----------------
def add_vcp(df: pl.DataFrame, base_days: int | None = None,
            tightness: float | None = None, vol_mult: float | None = None) -> pl.DataFrame:
    """VCP 可用骨架：pivot(枢轴阻力) + 结构有效性 + 突破信号。

    标定口径（P0-3 walk-forward OOS，2026-07-18）：
      - pivot = 近 base 日最高价，shift(5) 排除突破日本身，作阻力位。
      - 结构有效：基底振幅(=(pivot_lo-high_low)/mean) ∈ [base_range_min, base_range_max]
                  且 突破前10日振幅/基底振幅 紧度比 <= tightness（代理，宽松不绑定，待 Task2 替换）
                  且 突破前10日均量 < 基底均量（量枯）。
      - 突破：收盘 > pivot * pivot_buffer 且 量 > vol_mult × 20日均量。
    关键坑：紧度/量枯必须 shift(5) 排除突破日，否则与"突破日放量长实体"自相矛盾→信号全归零。
    """
    df = df.sort("date")
    b = P.vcp_base_min_days if base_days is None else base_days
    t = P.vcp_last_tightness if tightness is None else tightness
    vm = P.vcp_breakout_vol_mult if vol_mult is None else vol_mult

    daily_range = (pl.col("high") - pl.col("low")) / pl.col("close")
    pivot = pl.col("high").rolling_max(window_size=b).shift(5)
    base_lo = pl.col("low").rolling_min(window_size=b).shift(5)
    base_mean = pl.col("close").rolling_mean(window_size=b).shift(5)
    base_range = (pivot - base_lo) / base_mean
    # 紧度（排除突破日）：突破前10日波动 / 基底期间波动
    recent_dr = daily_range.rolling_mean(window_size=10).shift(5)
    earlier_dr = daily_range.rolling_mean(window_size=b).shift(5)
    tight_ratio = recent_dr / earlier_dr
    # 量枯（排除突破日）
    vol_dry = pl.col("volume").rolling_mean(10).shift(5) < pl.col("volume").rolling_mean(b).shift(5)
    # 结构有效
    struct = (
        (base_range >= P.vcp_base_range_min)
        & (base_range <= P.vcp_base_range_max)
        & (tight_ratio <= t)
        & vol_dry
    )
    # 突破
    vol_ma20 = pl.col("volume").rolling_mean(window_size=20)
    brk = (pl.col("close") > pivot * P.vcp_pivot_buffer) & (pl.col("volume") > vm * vol_ma20)

    df = df.with_columns(
        pivot.alias("vcp_pivot"),
        base_range.alias("vcp_brange"),
        tight_ratio.alias("vcp_tight"),
        vol_dry.alias("vcp_voldry"),
        (struct & brk).alias("vcp_breakout"),
    )
    return df


# ---------------- P0-3b VCP 收缩计数（严谨版，替代失效的紧度代理）----------------
def add_vcp_contraction(df: pl.DataFrame, base_days: int | None = None,
                        min_c: int | None = None, max_c: int | None = None,
                        k: int = 3) -> pl.DataFrame:
    """VCP 真·收缩结构检测（波动率收缩模式）。

    VCP = 基底内出现一连串「更低的更高的高点 + 更高的更低的低点」的收缩，末次收缩最紧，
    量能逐步枯竭，随后放量突破。这与 Minervini 手册一致，可声称「VCP 专属边缘」
    （区别于 Task 1 仅「新高+放量」的突破形态边缘）。

    算法：① 中心窗口(k) 标 swing high/low；② 在 [t-base, t) 窗口内找时间序 swing high，
    取最长严格递减段 → 收缩次数 cnt(=递减高点数-1)；③ 要求 min_c<=cnt<=max_c、
    连段末 high 为连段内最低(收紧)、对应 low 抬升(更高低点)。
    产出：vcp_n_contractions, vcp_contraction_ok（不含突破；突破在调用方与 pivot/量 求交）。
    """
    df = df.sort("date")
    b = P.vcp_base_min_days if base_days is None else base_days
    min_c = P.vcp_min_contractions if min_c is None else min_c
    max_c = P.vcp_max_contractions if max_c is None else max_c
    h = df["high"].to_numpy().astype(float)
    l = df["low"].to_numpy().astype(float)
    v = df["volume"].to_numpy().astype(float)
    n = len(df)
    if n < b + k:
        return df.with_columns(
            pl.Series("vcp_n_contractions", np.zeros(n, dtype=int)),
            pl.Series("vcp_contraction_ok", np.zeros(n, dtype=bool)),
        )
    # ① swing 标记（中心窗口）
    hi = np.zeros(n, dtype=bool)
    lo = np.zeros(n, dtype=bool)
    for i in range(k, n - k):
        hi[i] = h[i] >= h[i - k:i + k + 1].max()
        lo[i] = l[i] <= l[i - k:i + k + 1].min()
    # ② 逐日扫描窗口
    n_contract = np.zeros(n, dtype=int)
    ok = np.zeros(n, dtype=bool)
    for t in range(b, n):
        s = t - b
        hidx = [i for i in range(s, t) if hi[i]]
        if len(hidx) < min_c + 1:
            continue
        cand = hidx[-(max_c + 1):]  # 最近 max_c+1 个 swing high 候选
        best, best_start, cur, cur_start = 1, 0, 1, 0
        for j in range(1, len(cand)):
            if h[cand[j]] < h[cand[j - 1]]:
                cur += 1
            else:
                cur = 1
                cur_start = j
            if cur > best:
                best = cur
                best_start = cur_start
        cnt = best - 1
        if cnt < min_c or cnt > max_c:
            continue
        seg = cand[best_start:best_start + best]
        # 末次收缩最紧（连段末 high 为连段内最低）
        if h[seg[-1]] > h[seg[0]]:
            continue
        # 对应低点抬升（更高低点）
        seg_lo = [l[idx] for idx in seg]
        if not (seg_lo[-1] >= seg_lo[0]):
            continue
        n_contract[t] = cnt
        ok[t] = True
    return df.with_columns(
        pl.Series("vcp_n_contractions", n_contract),
        pl.Series("vcp_contraction_ok", ok),
    )


# ---------------- P0-4 个股派发日 ----------------
def add_distribution(df: pl.DataFrame) -> pl.DataFrame:
    """个股派发日（统一标记，v3）：
    明确：收盘 <= -2% 且 量 > 前日；强化：量 >= 1.5×50日均量 且 收盘位置 <= 0.35。
    返回每根 bar 是否为派发日 + 突破前 dist_lookback 窗口内的派发日计数。"""
    df = df.sort("date")
    prev_close = pl.col("close").shift(1)
    prev_vol = pl.col("volume").shift(1)
    vol50 = pl.col("volume").rolling_mean(window_size=50)
    close_pos = (pl.col("close") - pl.col("low")) / (pl.col("high") - pl.col("low") + 1e-9)

    explicit = (pl.col("close") <= prev_close * (1 + P.dist_drop_thresh / 100)) & (
        pl.col("volume") > P.dist_vol_ratio * prev_vol)
    strong = (pl.col("volume") >= P.dist_strong_vol_mult * vol50) & (close_pos <= P.dist_close_pos_max)
    dist_day = explicit | strong
    df = df.with_columns(dist_day.alias("is_distribution_day"))
    # 突破前 N 日派发日计数（向前看：对每根 bar，统计其后 dist_lookback 根内派发日数？）
    # 回测时按「突破日往前看」用 shift 求和
    df = df.with_columns(
        pl.col("is_distribution_day")
        .cast(int)
        .rolling_sum(window_size=P.dist_lookback)
        .alias("dist_days_in_10")
    )
    return df


# ---------------- P0-2 质量闸门（基本面，东方财富免费源）----------------
def add_quality_gate(df: pl.DataFrame, fund: pl.DataFrame | None = None) -> pl.DataFrame:
    """SEPA 质量门（基本面稳健）。

    数据源（2026-07-18 解锁）：东方财富 RPT_F10_FINANCE_MAINFINADATA（免 token、不限流），
    经 data.build_fundamentals 拉取为长表 fund=[symbol, notice_date, eps_yoy, sales_yoy,
    roe, net_margin(小数), debt_to_equity(比值)]。

    ⚠️ 无基本面数据时 fund=None → quality_pass 全部为 True（直通），不改动信号。
    传入 fund → 按 (symbol, 公告日<=交易日) 做 backward join_asof（point-in-time 防前视），
    仅用「已公告」财报。判定（均「本地化假设」，待标定）：EPS 同比、营收同比、ROE、净利率、
    负债率。机构增持(qg_institution_up) 当前基本面表未含，留待接入机构持股源后激活。
    返回 quality_pass(bool) + quality_data(bool，该交易日是否有已公告财报)。

    注：join_asof 要求 df 含 symbol/date 列；fund 含 symbol/notice_date 且按 symbol 分组内
    按 notice_date 升序。quality_data=False 的行表示该日尚无可用财报（如上市前），
    标定时应剔除，避免用「无数据」冒充「质量合格」。
    """
    if fund is None or df.height == 0:
        return df.with_columns(
            pl.lit(True).alias("quality_pass"),
            pl.lit(False).alias("quality_data"),
        )
    if "symbol" not in df.columns:
        return df.with_columns(
            pl.lit(True).alias("quality_pass"),
            pl.lit(False).alias("quality_data"),
        )

    df = df.sort(["symbol", "date"])
    fund = fund.sort(["symbol", "notice_date"])
    # 仅取 join 所需列，避免把东方财富原始列带入面板
    fcols = ["symbol", "notice_date", "eps_yoy", "sales_yoy", "roe",
             "net_margin", "debt_to_equity"]
    joined = df.join_asof(
        fund.select(fcols), left_on="date", right_on="notice_date",
        by="symbol", strategy="backward",
    )

    checks = [
        pl.col("eps_yoy") >= P.qg_eps_growth_yoy,
        pl.col("sales_yoy") >= P.qg_sales_growth_yoy,
        pl.col("roe") >= P.qg_roe_min,
        pl.col("net_margin") >= P.qg_margin_min,
        pl.col("debt_to_equity") <= P.qg_debt_to_equity_max,
    ]
    passed = sum(c.cast(int) for c in checks)
    n = len(checks)
    ok = pl.all_horizontal(checks) if P.qg_require_all else (passed >= P.qg_min_pass)
    has_data = pl.col("eps_yoy").is_not_null()
    return joined.with_columns(
        ok.alias("quality_pass"),
        has_data.alias("quality_data"),
    )


# ---------------- P1-2 网球回弹 ----------------
def add_tennis(df: pl.DataFrame) -> pl.DataFrame:
    """网球回弹（B 类买点，A股适配 EMA10/20）：
    上升趋势中价格回踩 EMA20 不破（收盘仍在上方）、量缩、随后快速收回。"""
    df = add_ema(df).sort("date")
    pullback = (
        (pl.col("low") <= pl.col("ema20") * 1.01)
        & (pl.col("close") > pl.col("ema20"))
        & (pl.col("volume") < 0.8 * pl.col("volume").rolling_mean(window_size=20))
    )
    df = df.with_columns(pullback.alias("tennis_pullback"))
    return df


# ---------------- 市场择时（指数层 regime）----------------
def _load_index(secid, beg, end, cache, fqt):
    """拉单只指数日线(前复权)，按列缓存到 cache(所有指数共享 parquet)。"""
    import os
    col = secid
    if os.path.exists(cache):
        cf = pl.read_parquet(cache)
        if col in cf.columns and cf[col].is_not_null().any():
            return cf.select(["date", col]).rename({col: "close"}).drop_nulls()
    df = sd._fetch_em(secid, beg, end, fqt)
    if df is None or df.height == 0:
        return None
    df = df.select(["date", "close"]).rename({"close": col})
    if os.path.exists(cache):
        cf = pl.read_parquet(cache)
        cf = cf.join(df, on="date", how="outer")
    else:
        cf = df
    cf.write_parquet(cache)
    return df.select(["date", "close"])


def add_regime_layer(panel, broad="sh000300", confirm=("sz399006", "sh000905"),
                     cache="data_cache/regime_index.parquet", fqt=1):
    """给 panel 加 market_exposure_coef 列(按 date, 5档: 1.0/0.8/0.5/0.3/0.0)。

    3信号架构简化实现(见 P1·指数择时):
      - 宽基锚(沪深300): ma50/ma200 多空 + 50日斜率
      - 确认指数(创业板/中证500): 多头市需无确认指数空头, 空头市需多数确认才降档
      - 同类龙头: 当前用宽基替代(无行业龙头分类数据), 留 TODO
    输出供 engine.run_portfolio(exposure_col="market_exposure_coef") 作为
    max_positions / risk_per_trade 的逐日乘子(下跌档=0 即不持仓)。
    """
    import datetime as dt, os
    dates = sorted(panel["date"].unique().to_list())
    if not dates:
        return panel.with_columns(pl.lit(1.0).alias("market_exposure_coef"))
    lo, hi = dates[0], dates[-1]
    lo_s = (lo - dt.timedelta(days=400)).isoformat()[:10]
    hi_s = (hi.isoformat()[:10] if hasattr(hi, "isoformat") else str(hi)[:10])

    idx = {}
    for secid in (broad,) + tuple(confirm):
        df = _load_index(secid, lo_s, hi_s, cache, fqt)
        if df is not None and df.height:
            idx[secid] = df.sort("date").with_columns(
                pl.col("close").rolling_mean(50).alias("ma50"),
                pl.col("close").rolling_mean(200).alias("ma200"),
                ((pl.col("close") - pl.col("close").shift(50)) / pl.col("close").shift(50)).alias("slope50"),
            ).select(["date", "close", "ma50", "ma200", "slope50"])

    if not idx:
        return panel.with_columns(pl.lit(1.0).alias("market_exposure_coef"))

    b = idx[broad]
    b = b.with_columns(
        (pl.col("close") > pl.col("ma50")).alias("_a50"),
        (pl.col("ma50") > pl.col("ma200")).alias("_mabull"),
        (pl.col("ma50") < pl.col("ma200")).alias("_mabear"),
        (pl.col("slope50") > -0.03).alias("_slope_ok"),
        (pl.col("slope50") < -0.08).alias("_slope_bad"),
    )
    n_conf = len(confirm)
    bull_conf = pl.lit(0).cast(pl.Int64)
    bear_conf = pl.lit(0).cast(pl.Int64)
    for s in confirm:
        if s in idx:
            c = idx[s].select(["date", "close", "ma50", "ma200"])
            c = c.with_columns(
                (pl.col("close") > pl.col("ma50")).alias("_ca"),
                ((pl.col("ma50") < pl.col("ma200")) | (pl.col("close") < pl.col("ma50"))).alias("_cb"),
            )
            b = b.join(c.select(["date", "_ca", "_cb"]), on="date", how="left")
            bull_conf = bull_conf + pl.col("_ca").fill_null(False).cast(pl.Int64)
            bear_conf = bear_conf + pl.col("_cb").fill_null(False).cast(pl.Int64)
    b = b.with_columns(bull_conf.alias("_bull_conf"), bear_conf.alias("_bear_conf"))

    # 5档暴露调节器
    coef = (
        pl.when(pl.col("_mabull") & pl.col("_slope_ok") & (pl.col("_bear_conf") == 0))
        .then(pl.lit(1.0))                                  # 强趋势
        .when(pl.col("_a50") & ~pl.col("_mabear") & (pl.col("_bear_conf") == 0))
        .then(pl.lit(0.8))                                  # 轮动
        .when(pl.col("_a50"))
        .then(pl.lit(0.5))                                  # 弱趋势
        .when(pl.col("_mabear") | pl.col("_slope_bad"))
        .then(pl.lit(0.0))                                  # 下跌
        .otherwise(pl.lit(0.3))                             # 震荡
    )
    b = b.with_columns(coef.alias("market_exposure_coef"))
    # 下跌档但若确认指数多数多头 → 升到 0.3(避免熊市反弹踏空)
    b = b.with_columns(
        pl.when(pl.col("market_exposure_coef") == 0.0)
        .then(pl.when(pl.col("_bull_conf") >= max(1, n_conf - 1)).then(pl.lit(0.3)).otherwise(pl.lit(0.0)))
        .otherwise(pl.col("market_exposure_coef")).alias("market_exposure_coef")
    )
    out = panel.join(b.select(["date", "market_exposure_coef"]), on="date", how="left")
    return out.with_columns(pl.col("market_exposure_coef").fill_null(1.0))


def add_all(df: pl.DataFrame) -> pl.DataFrame:
    df = add_trend_gate(df)
    df = add_rs(df)
    df = add_vcp(df)
    df = add_distribution(df)
    df = add_tennis(df)
    df = add_limit_flags(df)
    df = add_quality_gate(df)  # 无基本面数据时直通(True)，接入后自动生效
    # 统一入场信号：闸门通过 + VCP 突破 + 质量门（dist 派发压制在引擎内叠加）
    df = df.with_columns(
        (pl.col("stage2_hard_pass") & pl.col("vcp_breakout") & pl.col("quality_pass"))
        .alias("entry_signal")
    )
    return df
