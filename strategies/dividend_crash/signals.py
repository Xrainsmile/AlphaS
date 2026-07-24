"""
信号层：股灾信号 + 高股息选股（point-in-time，防前视）。

设计要点：
  - 股灾信号：指数(fqt=0)自 trajling N 日高点回撤 >= entry_dd 即触发「进场」。
  - 高股息选股：在选股日 T，用 T 之前已实施的分红事件(除息日在 [T-365,T]) 求和得
    trailing 每股分红，除以 T 日未复权收盘价得股息率；再叠加质量门
    （连续分红年数、分红不大幅下滑、价格过滤），避免「高股息陷阱」。
"""
from datetime import timedelta
import polars as pl


# ---------------- 股灾信号 ----------------
def crash_signal(index_df: pl.DataFrame, entry_dd: float = 0.25,
                 lookback: int = 252, exit_dd: float = 0.05) -> pl.DataFrame:
    """返回带信号的 index 表：date, close, dd(回撤), in_crash(触发进场), recovered(可退出)。

    dd = close / rolling_max(close, lookback) - 1  （<=0）。
    in_crash  = dd <= -entry_dd
    recovered = dd >= -exit_dd   （曾深跌后恢复到接近前高，可作退出信号）
    """
    df = index_df.select("date", "close").sort("date").with_columns([
        pl.col("close").rolling_max(window_size=lookback).alias("peak")
    ])
    df = df.with_columns((pl.col("close") / pl.col("peak") - 1).alias("dd"))
    df = df.with_columns([
        (pl.col("dd") <= -entry_dd).alias("in_crash"),
        (pl.col("dd") >= -exit_dd).alias("recovered"),
    ])
    return df


# ---------------- 高股息选股 ----------------
def _years_with_dividend(div_sym: pl.DataFrame, as_of: pl.Date, n_years: int = 5) -> int:
    """近 n_years(到 as_of 所在年) 内有分红的年报年数。"""
    yr = as_of.year
    sub = div_sym.filter(pl.col("ex_div_date").dt.year() >= yr - n_years)
    sub = sub.filter(pl.col("ex_div_date").dt.year() <= yr)
    return sub["ex_div_date"].dt.year().n_unique()


def _yearly_dps(div_sym: pl.DataFrame, as_of: pl.Date):
    """返回 [(year, sum_dps)...] 按年汇总每股分红（升序，近若干年）。

    必须按年升序，调用方依赖 yd[-1]/yd[-2] 作为「最近一年/前一年」，
    杜绝 group_by(year) 输出顺序（哈希/并行）漂移导致的错配。
    """
    sub = div_sym.filter(pl.col("ex_div_date") <= as_of)
    if sub.height == 0:
        return []
    g = (sub.group_by(pl.col("ex_div_date").dt.year().alias("yr"))
            .agg(pl.col("dps").sum().round(6).alias("dps")))
    g = g.sort("yr")
    return list(zip(g["yr"].to_list(), g["dps"].to_list()))


def quality_diag(div_sym: pl.DataFrame, fin_sym, as_of: pl.Date, price: float,
                 is_bank: bool = False, bank_fin: dict = None) -> dict:
    """单只标的 point-in-time 质量/估值诊断。

    返回 {pb, fcf_cov, roe, car, pcr, sustain_years, qw}，qw 为 0~正 的质量权重
    （便宜(PB低) + 现金流能覆盖股息(FCF高) + 盈利(ROE高) → qw 大）。
    缺财务数据时 pb/fcf_cov/roe=None，qw=1.0（不偏置）。

    〔#6 金融股分支〕银行/金融股的「自由现金流」无意义（吸存放贷结构），
    故 is_bank=True 时**不计算也不使用 fcf_cov**（质量门豁免 FCF 覆盖）；
    若有 bank_fin（资本充足率 car / 拨备覆盖率 pcr），则改用 CAR/拨备做安全因子，
    并由 select_high_dividend 施加 CAR/拨备硬门（见该函数的 bank 分支）。
    """
    d = {"pb": None, "fcf_cov": None, "roe": None, "car": None, "pcr": None,
         "sustain_years": 0, "qw": 1.0, "has_fin": False}
    if fin_sym is not None and fin_sym.height > 0:
        d["has_fin"] = True
        # 按报告期排序后取最近一期，杜绝并行/哈希导致的 frame 顺序漂移
        fin = fin_sym.filter(pl.col("report_date") <= as_of).sort("report_date")
        if fin.height > 0:
            last = fin.tail(1)
            bvps = last["bvps"][0] if "bvps" in last.columns else None
            ocfps = last["ocfps"][0] if "ocfps" in last.columns else None
            fcfps = last["fcfps"][0] if "fcfps" in last.columns else None
            roe = last["roe"][0] if "roe" in last.columns else None
            if price is not None and bvps and bvps > 0:
                d["pb"] = price / bvps
            if is_bank:
                # 〔#6〕银行 FCF 无意义 → 不计算 fcf_cov（质量门豁免 FCF 覆盖）
                d["fcf_cov"] = None
            else:
                # FCF 覆盖：上一年每股分红 / 每股股东自由现金流(缺则经营现金流)
                yd = _yearly_dps(div_sym, as_of)
                last_dps = yd[-1][1] if yd else 0.0
                fcf = fcfps if (fcfps is not None) else ocfps
                if fcf is not None and last_dps and last_dps > 0:
                    d["fcf_cov"] = fcf / last_dps
            if roe is not None:
                d["roe"] = roe
            # 〔#6〕银行专项指标：资本充足率 / 拨备覆盖率（来自 bank_fin，如已加载）
            if bank_fin:
                if bank_fin.get("car") is not None:
                    d["car"] = float(bank_fin["car"])
                if bank_fin.get("pcr") is not None:
                    d["pcr"] = float(bank_fin["pcr"])
    # 红利持续性：近 10 年有分红年数
    if div_sym is not None and div_sym.height > 0:
        d["sustain_years"] = _years_with_dividend(div_sym, as_of, 10)
    # 质量权重：便宜(1/PB) × 现金流覆盖(或非银安全因子) × 盈利(max(0,ROE))
    pb, fc, roe = d["pb"], d["fcf_cov"], d["roe"]
    pcr = d.get("pcr")
    if pb and pb > 0:
        qw = 1.0 / max(pb, 0.2)
        if is_bank:
            # 银行用「拨备覆盖率 / 150% 监管底线」作安全因子（替代 FCF 覆盖）
            if pcr is not None:
                qw *= min(max(pcr / 1.5, 0.0), 3.0)
        elif fc is not None:
            qw *= min(max(fc, 0.0), 3.0)
        if roe is not None:
            qw *= max(roe, 0.0)
        d["qw"] = qw
    return d


def select_high_dividend(div_table: pl.DataFrame, price_fn, as_of: pl.Date,
                         min_yield: float = 0.03, min_years: int = 3,
                         max_decline: float = 0.3, top_n: int = 30,
                         min_price: float = 2.0, board_allow=None,
                         fin_fn=None,
                         use_quality: bool = False,
                         max_pb: float = 2.0, min_fcf_cov: float = 1.0,
                         min_roe: float = 0.0,
                         strict_quality_missing: bool = False,
                         is_bank_fn=None, bank_fin_fn=None,
                         bank_car_min: float = 0.105,
                         bank_pcr_min: float = 1.50,
                         investable_fn=None) -> list[tuple[str, float, float]]:
    """选股日 as_of 的高股息篮子（point-in-time）。

    返回 [(symbol, yield, qw), ...]，最多 top_n。
     - trailing_dps = 除息日 ∈ [as_of-365, as_of] 的 dps 求和（仅已实施分红）
     - yield = trailing_dps / price(as_of)；price 取未复权收盘价（price_fn 提供）
     - 质量门(原)：近 min_years 年分红年数达标；最新年 dps 下滑不超过 max_decline；价格过滤。
     - 质量/估值门(use_quality)：PB<=max_pb、FCF覆盖>=min_fcf_cov、ROE>=min_roe
       （避免「高股息陷阱」：价虚高/PB畸高、分红靠借钱、盈利为负的伪高息）。
     - 〔#6 金融股分支〕is_bank_fn(symbol)->bool 识别银行/金融股：该类标的
       **豁免 FCF 覆盖门**（其自由现金流无意义）；is_bank_fn 命中且 bank_fin_fn
       提供专项数据(CAR/拨备)时，改用 bank_car_min/bank_pcr_min 硬门替代 FCF 门。
       无 bank_fin 数据时银行仅享 FCF 豁免、CAR/拨备门自动跳过（优雅降级）。
     - qw：质量权重，供 backtest 以 quality / yieldq 模式加权。
     - investable_fn：可选 PIT 判定 (symbol, as_of)->bool；为 False 直接跳过
       （覆盖 未上市/已退市/ST/停牌/涨跌停 等非可投状态，消除生存偏差）。
    """
    lo = as_of - timedelta(days=365)
    # 候选：trailing 12m 内有除息事件的标的。
    # 关键：先按 (symbol, ex_div_date) 排序再 group_by 求和，固定组内浮点加法顺序，
    # 并对求和结果 round(6)，消除「并行聚合/哈希分区」造成的 trailing_dps 漂移。
    win = (div_table.filter(pl.col("ex_div_date") >= lo)
           .filter(pl.col("ex_div_date") <= as_of)
           .sort(["symbol", "ex_div_date"]))
    cand = (win.group_by("symbol", maintain_order=True)
            .agg(pl.col("dps").sum().round(6).alias("trailing_dps")))
    out = []
    for r in cand.iter_rows(named=True):
        sym = r["symbol"]
        if board_allow and not sym.startswith(board_allow):
            continue
        # PIT 可投资性：未上市/已退市/ST/停牌/涨跌停 一律不可入选（生存偏差防护）
        if investable_fn is not None and not investable_fn(sym, as_of):
            continue
        px = price_fn(sym, as_of)
        if px is None or px < min_price:
            continue
        # 股息率固定精度，避免浮点尾差在 top_n 边界引发不稳定排名
        yld = round(r["trailing_dps"] / px, 6)
        if yld < min_yield:
            continue
        # 质量门：连续分红年数
        div_sym = div_table.filter(pl.col("symbol") == sym)
        if _years_with_dividend(div_sym, as_of, min_years) < min_years:
            continue
        yd = _yearly_dps(div_sym, as_of)
        if len(yd) >= 2:
            last = yd[-1][1]
            prev = yd[-2][1]
            if prev > 0 and (last - prev) / prev < -max_decline:
                continue  # 分红大幅下滑，疑似不可持续
        qw = 1.0
        if use_quality:
            fin = fin_fn(sym) if fin_fn else None
            # 〔#6 金融股分支〕识别银行 + 取 point-in-time 银行专项指标
            is_bank = is_bank_fn(sym) if is_bank_fn else False
            bank_fin = bank_fin_fn(sym, as_of) if (is_bank and bank_fin_fn) else None
            q = quality_diag(div_sym, fin, as_of, px, is_bank=is_bank, bank_fin=bank_fin)
            qw = q["qw"]
            # 〔#6 增强〕严格缺失门：财务数据缺失即视为不通过（防「无财报伪高息」放行）。
            # 默认 False（维持旧行为：缺失数据放行，避免候选塌缩）；
            # 设为 True 时，任何缺失 PB/FCF/ROE 的标的直接剔除。
            if strict_quality_missing and not q["has_fin"]:
                continue
            # 估值/质量硬门：剔除高 PB 伪高息、分红无现金支撑、盈利为负
            if q["pb"] is not None and q["pb"] > max_pb:
                continue
            # 〔#6〕金融股豁免 FCF 覆盖门（其自由现金流无意义）；非金融股照常卡 FCF
            if (not is_bank) and q["fcf_cov"] is not None and q["fcf_cov"] < min_fcf_cov:
                continue
            if q["roe"] is not None and q["roe"] < min_roe:
                continue
            # 〔#6〕银行专项硬门：资本充足率 / 拨备覆盖率（仅在有 bank_fin 数据时生效）
            if is_bank and bank_fin is not None:
                if q.get("car") is not None and q["car"] < bank_car_min:
                    continue
                if q.get("pcr") is not None and q["pcr"] < bank_pcr_min:
                    continue
        out.append((sym, yld, qw))
    # 确定性排名：主序按股息率降序；完全并列时以 symbol 升序作最终 tie-breaker，
    # 保证 top_n 边界篮子在任何运行/版本下完全一致（复现性 P0）。
    out.sort(key=lambda x: (-x[1], x[0]))
    return out[:top_n]
