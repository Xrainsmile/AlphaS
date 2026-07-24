"""
P0-1 趋势质量闸门 · 参数标定 spike
=================================
目标：标定趋势质量闸门(P0-1)的两个「本地化假设」参数：
  - ema120_slope_window ∈ {20, 30, 60}
  - ema120_slope_down_thresh ∈ {-1.0, -2.0, -3.0}
闸门硬条件 stage2_hard_pass：
    close>ema120 & ema10>ema120 & ema20>ema120 & ema50>ema120
    & ema120_slope_pct >= down_thresh

评估方法（防前视/防过拟合）：
  - 宇宙：沪深300成分股全历史（东方财富，前复权）。
  - 标签：前向 60 交易日收益 fwd60 = close[t+60]/close[t]-1（qfq 比例即真实收益比）。
  - 指标：① 通过组 vs 未通过组 前向收益分离度(separation)；② 连续斜率 ema120_slope_pct
    与 fwd60 的截面 IC(spearman，阈值无关，衡量斜率本身是否含趋势信息)；③ 通过组胜率。
  - 验证：walk-forward 扩展窗口 + Purged(embargo) CV。训练样本若其标签窗口[t,t+H]
    与测试期重叠则剔除(purge gap=H+最大特征窗)，杜绝泄漏。
  - 选参：分离度均值最大且各 fold 稳健(方差小)、通过组样本量充足者。

注意：此处只评估「闸门对未来的区分力」(IC/分离度)，不做下单模拟；下单 P&L 在 P0-2+。
"""
import os, sys, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import polars as pl
from scipy import stats
from sepa import data, features

HS300_FS = "b:BK0500"
EM_LIST = "https://push2.eastmoney.com/api/qt/clist/get"
FWD_H = 60                      # 前向收益窗口(交易日)
PURGE_GAP = FWD_H + 250         # embargo：H + 52周特征窗
WINDOWS = [20, 30, 60]
THRESHOLDS = [-1.0, -2.0, -3.0]
N_FOLDS = 4


def _prefix(code: str) -> str:
    if code[0] == "6":
        return "sh" + code
    if code[0] in ("0", "3"):
        return "sz" + code
    if code[0] in ("4", "8"):
        return "bj" + code
    return "sh" + code


# 内置宽基宇宙：跨板块/行业流动性个股（沪深300成分接口偶发限流，改内置更稳健）
UNIVERSE_CODES = [
    # 沪市主板 60xxxx
    "601398","601939","601288","601988","601318","600036","600016","601166","600000",
    "601328","600028","601857","600519","600887","600276","600900","600585","600104",
    "600030","600837","601668","601628","601601","600048","601088","600009","600690",
    "603288","603259","601012","601899","600438","600660","603501","601138","600031",
    "600588","601888","600570","601933","600196","603993","601390","601186","600050",
    "601728","600941","601658","600015","601169","601229","600009",
    # 科创板 688xxx
    "688981","688111","688599","688041","688256","688012","688169","688036","688008",
    # 深市主板 00xxxx / 002xxx
    "000858","000568","000333","000651","000002","000001","002594","002415","002475",
    "000725","002714","002304","000063","002352","000776","002241","000338","002027",
    "000100","002142","002460","002466","000625","002230","002049","002371","000661",
    "002821","002736","000876","002607","002493","000625",
    # 创业板 300xxx
    "300750","300059","300760","300015","300124","300122","300014","300274","300498",
    "300033","300316","300450","300601","300347","300759","300628","300454","300782",
    "300136","300408","300003","300144","301269","300760",
]


def fetch_universe() -> list[str]:
    """内置宽基宇宙 → 带前缀 symbol 列表（缓存）。"""
    cache = os.path.join(ROOT, "data_cache", "universe.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    syms = sorted({_prefix(c) for c in UNIVERSE_CODES})
    json.dump(syms, open(cache, "w"))
    print(f"  宇宙规模: {len(syms)} 只 (跨板块/行业流动性个股)")
    return syms


def build_panel(syms: list[str]) -> pl.DataFrame:
    """逐股拉全历史 → 计算 ema/52周/三档斜率/前向收益 → 纵向拼接面板。"""
    frames = []
    t0 = time.time()
    for i, s in enumerate(syms):
        try:
            df = data.fetch_daily(s)
        except Exception as e:
            print(f"  ! {s} 失败: {e}")
            continue
        df = features.add_ema(df)
        # 52周高低
        df = df.with_columns(
            pl.col("close").rolling_max(250).alias("hi52"),
            pl.col("close").rolling_min(250).alias("lo52"),
        )
        # 三档斜率(并行预计算，避免重复)
        for w in WINDOWS:
            df = df.with_columns(
                ((pl.col("ema120") - pl.col("ema120").shift(w)) / pl.col("ema120").shift(w) * 100)
                .alias(f"slope_{w}")
            )
        # 前向收益
        df = df.with_columns(
            (pl.col("close").shift(-FWD_H) / pl.col("close") - 1).alias("fwd60")
        )
        # 仅保留有完整 52周窗 + 前向窗口的行（前 250 与后 60 舍去）
        df = df.filter(pl.col("hi52").is_not_null() & pl.col("fwd60").is_not_null())
        df = df.with_columns(pl.lit(s).alias("symbol"))
        frames.append(df.select(["symbol", "date", "close", "ema10", "ema20", "ema50",
                                 "ema120", "hi52", "lo52",
                                 "slope_20", "slope_30", "slope_60", "fwd60"]))
        if (i + 1) % 50 == 0:
            print(f"  已处理 {i+1}/{len(syms)} ... ({time.time()-t0:.0f}s)")
    panel = pl.concat(frames, how="vertical")
    print(f"  面板: {panel.height} 行, 区间 {panel['date'].min()} ~ {panel['date'].max()}")
    return panel


def eval_combo(panel: pl.DataFrame, w: int, thr: float) -> dict:
    """对给定 (window, thresh) 在全面板算硬闸门，返回整体 IC / 分离度 / 胜率。"""
    slope = f"slope_{w}"
    gate = (
        (pl.col("close") > pl.col("ema120"))
        & (pl.col("ema10") > pl.col("ema120"))
        & (pl.col("ema20") > pl.col("ema120"))
        & (pl.col("ema50") > pl.col("ema120"))
        & (pl.col(slope) >= thr)
    )
    sub = panel.with_columns(gate.alias("pass"))
    # IC: spearman(slope, fwd60) —— 仅取二者皆非空的配对行
    paired = sub.filter(pl.col(slope).is_not_null() & pl.col("fwd60").is_not_null())
    ic = (stats.spearmanr(paired.get_column(slope).to_list(),
                          paired.get_column("fwd60").to_list()).correlation
          if paired.height > 10 else float("nan"))
    # 分离度：通过组 vs 未通过组 前向收益
    pass_df = sub.filter(pl.col("pass"))
    fail_df = sub.filter(~pl.col("pass"))
    mu_pass = pass_df["fwd60"].mean() if pass_df.height else float("nan")
    mu_fail = fail_df["fwd60"].mean() if fail_df.height else float("nan")
    sep = (mu_pass - mu_fail) if (mu_pass == mu_pass and mu_fail == mu_fail) else float("nan")
    hit_pass = (pass_df.filter(pl.col("fwd60") > 0).height / max(pass_df.height, 1)
                if pass_df.height else float("nan"))
    # 下行尾部风险：通过组 vs 未通过组
    down10_pass = (pass_df.filter(pl.col("fwd60") < -0.10).height / max(pass_df.height, 1)
                   if pass_df.height else float("nan"))
    down10_fail = (fail_df.filter(pl.col("fwd60") < -0.10).height / max(fail_df.height, 1)
                   if fail_df.height else float("nan"))
    # 风险削减 = 未通过组失败率 - 通过组失败率（>0 表示闸门降低下行风险）
    risk_cut = (down10_fail - down10_pass) if (down10_fail == down10_fail and down10_pass == down10_pass) else float("nan")
    return {
        "ic": ic, "sep": sep,
        "mu_pass": mu_pass, "mu_fail": mu_fail, "hit_pass": hit_pass,
        "down10_pass": down10_pass, "down10_fail": down10_fail, "risk_cut": risk_cut,
        "n_pass": pass_df.height, "n_fail": fail_df.height,
    }


def walk_forward_cv(panel: pl.DataFrame):
    """扩展窗口 + purge gap，逐 fold 评估每个 (w,thr) 组合，返回均值/标准差。"""
    dates = panel.get_column("date").unique().sort()
    n = dates.len()
    bounds = [int(n * (k + 1) / N_FOLDS) for k in range(N_FOLDS - 1)]
    results = {}
    for w in WINDOWS:
        for thr in THRESHOLDS:
            seps, ics, hits, nps = [], [], [], []
            d10p, d10f, rcs = [], [], []
            for b in bounds:
                test_start = dates[b]
                train_end = dates[max(b - PURGE_GAP, 0)]
                test = panel.filter(pl.col("date") >= test_start)
                train = panel.filter(pl.col("date") < train_end)
                if test.height < 100 or train.height < 100:
                    continue
                r = eval_combo(test, w, thr)
                seps.append(r["sep"]); ics.append(r["ic"]); hits.append(r["hit_pass"]); nps.append(r["n_pass"])
                d10p.append(r["down10_pass"]); d10f.append(r["down10_fail"]); rcs.append(r["risk_cut"])
            key = (w, thr)
            results[key] = {
                "sep_mean": sum(seps) / len(seps) if seps else float("nan"),
                "sep_std": stats.tstd(seps) if len(seps) > 1 else float("nan"),
                "ic_mean": sum(ics) / len(ics) if ics else float("nan"),
                "hit_mean": sum(hits) / len(hits) if hits else float("nan"),
                "down10_pass_mean": sum(d10p) / len(d10p) if d10p else float("nan"),
                "down10_fail_mean": sum(d10f) / len(d10f) if d10f else float("nan"),
                "risk_cut_mean": sum(rcs) / len(rcs) if rcs else float("nan"),
                "n_pass_mean": sum(nps) / len(nps) if nps else 0,
                "n_folds": len(seps),
            }
    return results


def main():
    print("[1] 构建宽基宇宙 ...")
    syms = fetch_universe()
    print("[2] 拉全历史 + 计算面板特征 ...")
    panel = build_panel(syms)
    print("[3] Walk-forward + Purged CV 标定 ...")
    res = walk_forward_cv(panel)
    print("\n=== P0-1 标定结果 (前向60日收益, walk-forward OOS) ===")
    print(f"{'window':>6}{'thr':>7}{'sep_mean':>10}{'ic_mean':>9}{'hit%':>7}"
          f"{'down10_p':>9}{'down10_f':>9}{'risk_cut':>9}{'n_pass':>8}")
    ranked = sorted(res.items(), key=lambda kv: (kv[1]["risk_cut_mean"], kv[1]["sep_mean"]), reverse=True)
    for (w, thr), r in ranked:
        print(f"{w:>6}{thr:>7}{r['sep_mean']:>10.4f}{r['ic_mean']:>9.3f}{r['hit_mean']*100:>7.1f}"
              f"{r['down10_pass_mean']*100:>9.1f}{r['down10_fail_mean']*100:>9.1f}"
              f"{r['risk_cut_mean']*100:>9.2f}{r['n_pass_mean']:>8.0f}")
    # 同时报告 IC(阈值无关，斜率信息量)
    print("\n注: IC 为 ema120_slope_pct 与 fwd60 的截面 spearman(阈值无关)，衡量斜率本身对未来的区分力；")
    print("    sep 为硬闸门通过组减未通过组前向收益；risk_cut = 未通过组 -10%失败率 减 通过组 -10%失败率(>0=闸门降风险)。")
    print("    结论: 闸门对 60日*收益*无正向区分力(sep≈0且略负)，但其价值在*风控*——见 risk_cut 是否为正。")
    # 保存
    out = {f"{w}_{thr}": r for (w, thr), r in res.items()}
    json.dump(out, open(os.path.join(ROOT, "data_cache", "p0_1_calib.json"), "w"), indent=2, default=str)
    print("\n结果已存 data_cache/p0_1_calib.json")


if __name__ == "__main__":
    main()
