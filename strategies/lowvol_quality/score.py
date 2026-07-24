"""打分：总分 = 30%低波动 + 25%估值 + 25%盈利质量 + 20%财务安全。

每个维度由若干指标横截面排序(rank)后等权平均；指标方向：high=越高越好，low=越低越好。
缺失值用列中位数填充(中性)，无基本面快照的标的 total=NaN(不参与选股)。
"""
from __future__ import annotations
import numpy as np
import polars as pl

# (列名, 方向) —— 与 data.fetch_fundamentals / 价格派生一致
LOVOL = [("vol120", "low"), ("maxdd250", "low"), ("dvol250", "low"), ("ld250", "low")]
VALU = [("fcf_yield", "high"), ("div_yield", "high"), ("pb", "low"), ("pe", "low"), ("ind_pb", "low")]
QUAL = [("roe", "high"), ("ocf_netprofit", "high"), ("gross_margin", "high"),
        ("gross_margin_std", "low"), ("rece_minus_rev_g", "low")]
SAFE = [("net_debt_to_equity", "low"), ("debt_to_assets", "low"), ("goodwill_to_equity", "low"),
        ("short_debt_cover", "high"), ("interest_coverage", "high")]

W = {"lowvol": 0.30, "valuation": 0.25, "quality": 0.25, "safety": 0.20}


def _rank_score(frame: pl.DataFrame, col: str, direction: str) -> pl.Expr:
    # 缺失填中位数后排序，better->高分(0..1)
    med = frame[col].drop_nulls().median()
    if med is None:
        med = 0.0
    filled = pl.col(col).fill_null(med)
    pct = filled.rank("average") / frame.height
    return (1.0 - pct) if direction == "low" else pct


def _f(x):
    """数值统一转 float（None 保持 None），避免 pl.DataFrame 行级建表时 int/float 混排。"""
    return float(x) if x is not None else None


def score_date(symbols, lv: dict, fund: dict, dps: dict, industry_map: dict,
               price: dict, d) -> pl.DataFrame:
    rows = []
    for s in symbols:
        snap = fund.get(s)
        snap = _snap(snap, d) if snap is not None else None
        pr = price.get(s)
        rec = {"symbol": s, "industry": industry_map.get(s, "NA")}
        if snap is None or pr is None or pr <= 0:
            rec.update({c: None for c, _ in LOVOL + VALU + QUAL + SAFE})
            rec["total"] = None
            rows.append(rec); continue
        rec["vol120"] = _f(lv.get(s, {}).get("vol120"))
        rec["maxdd250"] = _f(lv.get(s, {}).get("maxdd250"))
        rec["dvol250"] = _f(lv.get(s, {}).get("dvol250"))
        rec["ld250"] = _f(lv.get(s, {}).get("ld250"))
        fcfps = snap.get("fcfps")
        rec["fcf_yield"] = (float(fcfps) / pr) if fcfps else None
        rec["div_yield"] = float(dps.get(s) or 0) / pr
        bvps = snap.get("bvps")
        rec["pb"] = (pr / float(bvps)) if bvps else None
        eps = snap.get("eps")
        rec["pe"] = (pr / float(eps)) if (eps and eps > 0) else None
        rec["ind_pb"] = rec["pb"]
        rec["roe"] = _f(snap.get("roe"))
        rec["ocf_netprofit"] = _f(snap.get("ocf_netprofit"))
        rec["gross_margin"] = _f(snap.get("gross_margin"))
        rec["gross_margin_std"] = _f(snap.get("gross_margin_std"))
        rec["rece_minus_rev_g"] = _f(snap.get("rece_minus_rev_g"))
        rec["net_debt_to_equity"] = _f(snap.get("net_debt_to_equity"))
        rec["debt_to_assets"] = _f(snap.get("debt_to_assets"))
        rec["goodwill_to_equity"] = _f(snap.get("goodwill_to_equity"))
        rec["short_debt_cover"] = _f(snap.get("short_debt_cover"))
        rec["interest_coverage"] = _f(snap.get("interest_coverage"))
        rows.append(rec)

    df = pl.DataFrame(rows, infer_schema_length=None)
    if df.height == 0:
        return df

    # 行业中性化 PB：减去行业中位数
    if "pb" in df.columns:
        med = df.group_by("industry").agg(pl.col("pb").median().alias("ind_med"))
        df = df.join(med, on="industry", how="left").with_columns(
            (pl.col("pb") - pl.col("ind_med")).alias("ind_pb")
        ).drop("ind_med")

    for name, spec in [("lowvol", LOVOL), ("valuation", VALU), ("quality", QUAL), ("safety", SAFE)]:
        scores = [_rank_score(df, c, d_) for c, d_ in spec]
        dim = sum(scores) / len(scores)
        df = df.with_columns(dim.alias(f"_{name}"))

    df = df.with_columns(
        (W["lowvol"] * pl.col("_lowvol") + W["valuation"] * pl.col("_valuation") +
         W["quality"] * pl.col("_quality") + W["safety"] * pl.col("_safety")).alias("total")
    )
    return df


def _snap(fund, d):
    sub = fund.filter(pl.col("effective_date") <= d)
    if sub.height == 0:
        return None
    return sub.sort("effective_date").tail(1).to_dicts()[0]


def sn_available(snap):
    return snap is not None
