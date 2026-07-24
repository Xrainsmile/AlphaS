"""P0-2 质量闸门标定（基本面，东方财富免费源）
================================================
目的：验证「趋势质量闸门(P0-1) + VCP突破(P0-3) 之上叠加基本面质量门(P0-2)」
      是否进一步增 edge（fwd60 提升 / 重度下行下降）。若质量门确为「质量过滤器」
      （类 P0-1），预期：剔除劣质基本面后，突破信号的下行风险下降、命中率提升，
      即便 fwd60 均值未必显著更高（过滤器固有风险/收益权衡）。

数据源：东方财富 RPT_F10_FINANCE_MAINFINADATA（免 token、实测不限流）。
       单表含 EPS同比/营收同比/ROE/净利率/资产负债率/负债权益，带 NOTICE_DATE
       （公告日）→ backward join_asof 实现 point-in-time 防前视。

复用 P0-3 面板（115只宽基流动性宇宙 + 东方财富全历史 + fwd60 标签 + 扩展窗口 OOS）。
"""
import os, sys, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import polars as pl
from config import PARAMS as P
from sepa import data, features
from scripts.p0_3_calibrate import (fetch_universe, build_panel, add_vcp_features,
                                    oos_folds, metrics)

FWD = "fwd60"
b = 40  # P0-3 最优 base_min_days（与 P0-4 一致）


def add_signal(panel: pl.DataFrame) -> pl.DataFrame:
    """计算 base 信号 = 闸门通过 & VCP 结构有效 & 突破（不含质量门）。"""
    vol20 = pl.col("volume").rolling_mean(20)
    gate = pl.col("stage2_hard_pass")
    struct = (
        (pl.col(f"vcp_brange_{b}") >= P.vcp_base_range_min)
        & (pl.col(f"vcp_brange_{b}") <= P.vcp_base_range_max)
    )
    breakout = (
        (pl.col("close") > pl.col(f"vcp_pivot_{b}") * P.vcp_pivot_buffer)
        & (pl.col("volume") > P.vcp_breakout_vol_mult * vol20)
    )
    return panel.with_columns((gate & struct & breakout).alias("entry_signal"))


def main():
    syms = fetch_universe()
    print("[1] 拉全历史 + 特征 (gate/VCP/fwd) ...")
    t0 = time.time()
    panel = build_panel(syms)
    panel = add_vcp_features(panel)
    panel = add_signal(panel)
    print(f"    面板 {panel.height} 行 ({time.time()-t0:.0f}s)")

    print("[2] 拉基本面并 point-in-time 合并 (东方财富免费源) ...")
    fund = data.build_fundamentals(syms)
    print(f"    基本面记录 {fund.height} (覆盖 {fund.get_column('symbol').n_unique()} 只)")
    panel = features.add_quality_gate(panel, fund)  # 加 quality_pass / quality_data
    cov = panel.filter(pl.col("quality_data")).height / panel.height
    print(f"    基本面覆盖率(有数据交易日占比): {cov*100:.1f}%")

    # 公平比较：仅在有已公告财报的交易日上做 base vs full
    sub = panel.filter(pl.col("quality_data")).sort("date")
    base = pl.col("entry_signal")
    full = pl.col("entry_signal") & pl.col("quality_pass")

    folds = oos_folds(sub)
    print(f"    OOS 窗口: {[n for n,_ in folds]}")

    acc = {"edge60": [], "full_f60": [], "base_f60": [], "full_d10": [],
           "base_d10": [], "n_full": [], "n_base": [], "pass_rate": []}
    for _, mask in folds:
        fb = sub.filter(mask & full)
        bb = sub.filter(mask & base)
        mf = metrics(fb, FWD)
        mb = metrics(bb, FWD)
        n_b = mb["n"] or 0
        acc["edge60"].append((mf["mean"] - mb["mean"]) if (mf["mean"] == mf["mean"] and mb["mean"] == mb["mean"]) else float("nan"))
        acc["full_f60"].append(mf["mean"])
        acc["base_f60"].append(mb["mean"])
        acc["full_d10"].append(mf["down10"])
        acc["base_d10"].append(mb["down10"])
        acc["n_full"].append(mf["n"])
        acc["n_base"].append(n_b)
        acc["pass_rate"].append((mf["n"] / n_b) if n_b else float("nan"))

    def mean(xs):
        xs = [x for x in xs if x == x]
        return sum(xs) / len(xs) if xs else float("nan")

    print("\n=== P0-2 质量闸门 标定结果 (前向60日收益, 扩展窗口OOS·3分界点均值) ===")
    print(f"{'指标':>14}{'值':>12}")
    print(f"{'edge60(质量门增量)':>14}{mean(acc['edge60'])*100:>+12.2f}%")
    print(f"{'full_fwd60':>14}{mean(acc['full_f60'])*100:>12.2f}%")
    print(f"{'base_fwd60':>14}{mean(acc['base_f60'])*100:>12.2f}%")
    print(f"{'full_down10%':>14}{mean(acc['full_d10'])*100:>12.2f}%")
    print(f"{'base_down10%':>14}{mean(acc['base_d10'])*100:>12.2f}%")
    print(f"{'质量门通过率':>14}{mean(acc['pass_rate'])*100:>12.1f}%  (突破信号中通过基本面的占比)")
    print(f"{'n_full(均)':>14}{mean([float(x) for x in acc['n_full']]):>12.0f}")
    print(f"{'n_base(均)':>14}{mean([float(x) for x in acc['n_base']]):>12.0f}")

    # 分 fold 明细
    print("\n  fold 明细:")
    print(f"  {'':>6}{'edge60':>9}{'full_f60':>10}{'base_f60':>10}{'full_d10':>9}{'base_d10':>9}{'pass%':>7}{'n_full':>7}")
    for i, (_, _) in enumerate(folds):
        e = acc["edge60"][i]
        print(f"  fold{i+1}{('' if e==e else ' nan'):>9}"
              f"{acc['full_f60'][i]*100:>10.2f}{acc['base_f60'][i]*100:>10.2f}"
              f"{acc['full_d10'][i]*100:>9.1f}{acc['base_d10'][i]*100:>9.1f}"
              f"{acc['pass_rate'][i]*100:>6.1f}%{acc['n_full'][i]:>7.0f}")

    print("\n判读：")
    print("  edge60>0 且 full_fwd60>=base_fwd60 → 质量门在收益上增 edge；")
    print("  full_down10<base_down10 → 质量门削减重度下行（类 P0-1 风控过滤器）；")
    print("  pass_rate 过低(<30%) → 质量门过严、信号被大量剔除，需放宽阈值；")
    print("  pass_rate 过高(>90%) → 质量门形同虚设，未做实质过滤。")

    # 阈值敏感性：require_all(全满足) vs 多数满足
    print("\n[3] 阈值敏感性：全满足 vs 多数满足 ...")
    out = {
        "coverage": cov,
        "oos_mean": {
            "edge60": mean(acc["edge60"]),
            "full_fwd60": mean(acc["full_f60"]),
            "base_fwd60": mean(acc["base_f60"]),
            "full_down10": mean(acc["full_d10"]),
            "base_down10": mean(acc["base_d10"]),
            "pass_rate": mean(acc["pass_rate"]),
            "n_full": mean([float(x) for x in acc["n_full"]]),
            "n_base": mean([float(x) for x in acc["n_base"]]),
        },
        "folds": {f"fold{i+1}": {
            "edge60": acc["edge60"][i], "full_fwd60": acc["full_f60"][i],
            "base_fwd60": acc["base_f60"][i], "full_down10": acc["full_d10"][i],
            "base_down10": acc["base_d10"][i], "pass_rate": acc["pass_rate"][i],
            "n_full": acc["n_full"][i], "n_base": acc["n_base"][i],
        } for i, _ in enumerate(folds)},
    }
    from pathlib import Path
    Path("data_cache/p0_2_calib.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print("已保存 data_cache/p0_2_calib.json")


if __name__ == "__main__":
    main()
