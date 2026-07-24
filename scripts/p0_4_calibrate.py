"""P0-4 · 个股派发日（distribution day）阈值标定
================================================
目的：验证「突破入场时，若近 10 日派发日偏多，则后续收益更差」，并标定最优抑制阈值 k
      （当前引擎硬编码 dist_days_in_10>=4 软性抑制）。若 dist 高 → fwd60 低，则抑制有价；
      选使「低dist组 − 高dist组」增量最大且稳的 k，正式化。

复用 P0-3 面板（115只 + 东方财富全历史 + fwd60 标签 + 扩展窗口 OOS）。
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import polars as pl
from config import PARAMS as P
from sepa import data, features
from scripts.p0_3_calibrate import build_panel, add_vcp_features, fetch_universe, oos_folds, metrics

FWD = "fwd60"
b = 40
KS = [2, 3, 4, 5, 6]


def main():
    syms = fetch_universe()
    panel = build_panel(syms)
    vcp = add_vcp_features(panel)
    vcp = vcp.group_by("symbol", maintain_order=True).map_groups(features.add_distribution)
    print(f"派发日标记 OK 总行: {vcp.filter(pl.col('is_distribution_day')).height}")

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
    sig = gate & struct & breakout
    print(f"突破信号总行: {vcp.filter(sig).height}")

    folds = oos_folds(vcp)
    print(f"OOS 窗口: {[n for n,_ in folds]}")

    # 每个 OOS fold 内，按 dist_days_in_10 阈值 k 分组统计 fwd60
    # 抑制价值 = mean(fwd60 | dist<k) - mean(fwd60 | dist>=k)
    acc = {k: {"lo": [], "hi": [], "n_lo": [], "n_hi": []} for k in KS}
    for _, mask in folds:
        sub = vcp.filter(mask & sig)
        for k in KS:
            lo = sub.filter(pl.col("dist_days_in_10") < k)
            hi = sub.filter(pl.col("dist_days_in_10") >= k)
            ml = metrics(lo, FWD)["mean"]; mh = metrics(hi, FWD)["mean"]
            nl = metrics(lo, FWD)["n"]; nh = metrics(hi, FWD)["n"]
            acc[k]["lo"].append(ml); acc[k]["hi"].append(mh)
            acc[k]["n_lo"].append(nl); acc[k]["n_hi"].append(nh)

    def mean(xs):
        xs = [x for x in xs if x == x]
        return sum(xs) / len(xs) if xs else float("nan")

    print("\n=== P0-4 派发日阈值标定 ===")
    print(f"{'k':>3}{'低dist_fwd60':>14}{'高dist_fwd60':>14}{'抑制价值(+为好)':>16}{'n_lo':>8}{'n_hi':>8}")
    best_k, best_val = None, -1e9
    for k in KS:
        lo = mean(acc[k]["lo"]); hi = mean(acc[k]["hi"])
        val = lo - hi
        nl = mean(acc[k]["n_lo"]); nh = mean(acc[k]["n_hi"])
        print(f"{k:>3}{lo*100:>13.2f}%{hi*100:>13.2f}%{val*100:>+15.2f}%{nl:>8.0f}{nh:>8.0f}")
        if val > best_val and nl >= 20 and nh >= 20:
            best_val, best_k = val, k

    print(f"\n当前引擎硬编码阈值: dist_days_in_10 >= 4 抑制")
    if best_k is not None:
        print(f"标定最优 k = {best_k}（抑制价值 {best_val*100:+.2f}%，且高低组均样本充足）")
        print(f"  → {'与当前一致 ✅' if best_k==4 else f'建议改为 >= {best_k}'}")
    else:
        print("无稳定阈值（高低组样本不足或价值不单调）→ 维持 4 作软性抑制，待更大宇宙复核")

    out = {"current_threshold": 4, "best_k": best_k, "best_suppress_value": best_val,
           "per_k": {k: {"low_fwd60": mean(acc[k]['lo']), "high_fwd60": mean(acc[k]['hi']),
                        "suppress_value": mean(acc[k]['lo']) - mean(acc[k]['hi'])} for k in KS}}
    from pathlib import Path
    Path("data_cache/p0_4_calib.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("已保存 data_cache/p0_4_calib.json")


if __name__ == "__main__":
    main()
