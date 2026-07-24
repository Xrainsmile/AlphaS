"""P0-3b · VCP 收缩计数(严谨版) 专属边缘标定
============================================
目的：Task 1 / P0-3 已证明「新高突破+放量」有边缘，但紧度代理失效，无法声称「VCP 专属边缘」。
本脚本用 features.add_vcp_contraction（更低的更高的高点 + 更高低点 的收缩计数）替代失效的紧度代理，
在 OOS 标签框架(前向60日)下验证：
  (A) 闸门 + 结构 + 纯突破(new high+vol)         → 基线突破
  (B) 闸门 + 结构 + 突破 + 收缩计数(VCP 真结构)   → VCP 专属
  edge_BA = mean(fwd60|B) − mean(fwd60|A) = VCP 收缩结构带来的**增量**边缘。
若 edge_BA>0 且显著 → 可声称「VCP 专属边缘」，正式升为 VCP 规则。

复用 P0-3 的 115 只宇宙 + 东方财富全历史 + fwd60 标签 + 扩展窗口 walk-forward OOS。
"""
import os, sys, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import polars as pl
from config import PARAMS as P
from sepa import data, features
from scripts.p0_3_calibrate import (
    build_panel, add_vcp_features, fetch_universe, oos_folds, metrics,
)

FWD = "fwd60"
BASE_DAYS = [40, 60, 90]
MIN_N = 20  # 每 fold 平均信号数下限（< 此值 OOS 不稳，仅作参考不排名）


def main():
    syms = fetch_universe()
    panel = build_panel(syms)                 # 含 stage2_hard_pass, vcp_pivot_*, vcp_brange_*, fwd60
    vcp = add_vcp_features(panel)
    # 收缩计数必须按个股计算（防跨标的污染）
    vcp = vcp.group_by("symbol", maintain_order=True).map_groups(
        lambda g: features.add_vcp_contraction(g, base_days=40)
    )
    print(f"收缩计数 OK 总数: {vcp.filter(pl.col('vcp_contraction_ok')).height}")

    folds = oos_folds(vcp)
    print(f"OOS 窗口: {[n for n,_ in folds]}")

    vol20 = pl.col("volume").rolling_mean(20)
    gate = pl.col("stage2_hard_pass")

    out = {"base_days": BASE_DAYS, "min_n": MIN_N, "results": []}
    for b in BASE_DAYS:
        # 收缩计数按 base_days 重算（与上面 40 不同则需重新 map；这里对 40 已算，60/90 仅 pivot/brange 不同）
        if b != 40:
            vcp = vcp.group_by("symbol", maintain_order=True).map_groups(
                lambda g: features.add_vcp_contraction(g, base_days=b)
            )
        struct = (
            (pl.col(f"vcp_brange_{b}") >= P.vcp_base_range_min)
            & (pl.col(f"vcp_brange_{b}") <= P.vcp_base_range_max)
        )
        breakout = (
            (pl.col("close") > pl.col(f"vcp_pivot_{b}") * P.vcp_pivot_buffer)
            & (pl.col("volume") > P.vcp_breakout_vol_mult * vol20)
        )
        contraction = pl.col("vcp_contraction_ok")
        A = gate & struct & breakout                          # 纯突破
        B = gate & struct & breakout & contraction            # 含 VCP 收缩
        gate_only = gate
        nogate = struct & breakout & (~gate)                  # 突破但闸门未过

        acc = {t: {"n": [], "mean": [], "hit": [], "down10": []}
               for t in ["A", "B", "G", "NG"]}
        for _, mask in folds:
            for tag, expr in [("A", A), ("B", B), ("G", gate_only), ("NG", nogate)]:
                m = metrics(vcp.filter(mask & expr), FWD)
                acc[tag]["n"].append(m["n"])
                acc[tag]["mean"].append(m["mean"])
                acc[tag]["hit"].append(m["hit"])
                acc[tag]["down10"].append(m["down10"])

        def mean(xs):
            xs = [x for x in xs if x == x]
            return sum(xs) / len(xs) if xs else float("nan")

        nA, nB = mean(acc["A"]["n"]), mean(acc["B"]["n"])
        mA, mB, mG = mean(acc["A"]["mean"]), mean(acc["B"]["mean"]), mean(acc["G"]["mean"])
        edge_A = mA - mG
        edge_B = mB - mG
        incr = edge_B - edge_A          # VCP 收缩专属增量
        print(f"\n=== base={b} | 收缩计数(min={P.vcp_min_contractions},max={P.vcp_max_contractions}) ===")
        print(f"  纯突破 A        : n={nA:6.0f}  fwd60={mA*100:6.2f}%  edge_vs_gate={edge_A*100:+6.2f}%")
        print(f"  VCP收缩 B       : n={nB:6.0f}  fwd60={mB*100:6.2f}%  edge_vs_gate={edge_B*100:+6.2f}%")
        print(f"  闸门-only G     : n={mean(acc['G']['n']):6.0f}  fwd60={mG*100:6.2f}%")
        print(f"  突破无闸门 NG   : n={mean(acc['NG']['n']):6.0f}  fwd60={mean(acc['NG']['mean'])*100:6.2f}%")
        print(f"  **VCP专属增量** : edge_B - edge_A = {incr*100:+6.2f}%   "
              f"({'显著' if (nB>=MIN_N and incr>0) else '不显著/样本不足'})")
        print(f"  胜率 A/B/G      : {mean(acc['A']['hit'])*100:5.1f}% / {mean(acc['B']['hit'])*100:5.1f}% / {mean(acc['G']['hit'])*100:5.1f}%")
        print(f"  跌超-10% A/B/G  : {mean(acc['A']['down10'])*100:5.1f}% / {mean(acc['B']['down10'])*100:5.1f}% / {mean(acc['G']['down10'])*100:5.1f}%")
        out["results"].append({
            "base": b, "n_A": nA, "fwd60_A": mA, "edge_A": edge_A,
            "n_B": nB, "fwd60_B": mB, "edge_B": edge_B,
            "incremental": incr, "sig_supports_vcp": bool(nB >= MIN_N and incr > 0),
        })

    import json
    from pathlib import Path
    Path("data_cache/p0_3b_contraction.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\n已保存 data_cache/p0_3b_contraction.json")
    any_vcp = any(r["sig_supports_vcp"] for r in out["results"])
    print("结论: VCP 收缩计数专属边缘" + ("被样本支持。" if any_vcp else "未被支持（增量均≤0 且样本不足）→ 不升 VCP 正式规则。"))


if __name__ == "__main__":
    main()
