"""P0-2 阈值标定扫描：找 A 股本地化正式规则
================================================
固定 eps>=15% / sales>=10% / margin>=10% / D/E<=1.0，扫描：
  - roe_th ∈ {0.08, 0.10, 0.12, 0.15}
  - min_pass ∈ {3, 4}   (5 项质量检查中至少通过几项)
对每组统计 扩展窗口 OOS(3 分界点) 的：质量门增量 edge60、full/base fwd60、
full/base down10%、通过率、n_full。选「edge>0 且 pass_rate∈[30%,70%] 且 n_full 充足」的最优组。
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import polars as pl
from config import PARAMS as P
from sepa import data, features
from scripts.p0_3_calibrate import fetch_universe, build_panel, add_vcp_features, oos_folds, metrics

FWD = "fwd60"
b = 40


def main():
    syms = fetch_universe()
    panel = build_panel(syms)
    panel = add_vcp_features(panel)
    vol20 = pl.col("volume").rolling_mean(20)
    gate = pl.col("stage2_hard_pass")
    struct = ((pl.col(f"vcp_brange_{b}") >= P.vcp_base_range_min) &
              (pl.col(f"vcp_brange_{b}") <= P.vcp_base_range_max))
    brk = ((pl.col("close") > pl.col(f"vcp_pivot_{b}") * P.vcp_pivot_buffer) &
           (pl.col("volume") > P.vcp_breakout_vol_mult * vol20))
    panel = panel.with_columns((gate & struct & brk).alias("entry_signal"))
    fund = data.build_fundamentals(syms)
    panel = features.add_quality_gate(panel, fund)
    sub = panel.filter(pl.col("quality_data")).sort("date")
    folds = oos_folds(sub)

    def fmean(xs):
        xs = [x for x in xs if x == x]
        return sum(xs) / len(xs) if xs else float("nan")

    print(f"{'roe':>5}{'minpass':>8}{'edge60':>9}{'f60_full':>9}{'f60_base':>9}"
          f"{'d10_full':>9}{'d10_base':>9}{'pass%':>7}{'n_full':>7}  flag")
    best = None
    for roe in [0.08, 0.10, 0.12, 0.15]:
        for mp in [3, 4]:
            P.qg_roe_min = roe
            P.qg_min_pass = mp
            s = features.add_quality_gate(sub, fund)  # 重算 quality_pass
            full = pl.col("entry_signal") & pl.col("quality_pass")
            base = pl.col("entry_signal")
            e, ff, fb, df, db, pr, nf = [], [], [], [], [], [], []
            for _, mask in folds:
                mf = metrics(s.filter(mask & full), FWD)
                mb = metrics(s.filter(mask & base), FWD)
                e.append(mf["mean"] - mb["mean"])
                ff.append(mf["mean"]); fb.append(mb["mean"])
                df.append(mf["down10"]); db.append(mb["down10"])
                nb = mb["n"] or 0
                pr.append((mf["n"] / nb) if nb else float("nan"))
                nf.append(mf["n"])
            E, PR, NF = fmean(e), fmean(pr), fmean([float(x) for x in nf])
            flag = ""
            if E == E and E > 0 and 0.30 <= PR <= 0.70 and NF >= 40:
                flag = "  ✓候选"
                if best is None or E > best[0]:
                    best = (E, roe, mp)
            print(f"{roe*100:>4.0f}%{mp:>8}{E*100:>9.2f}{fmean(ff)*100:>9.2f}"
                  f"{fmean(fb)*100:>9.2f}{fmean(df)*100:>9.1f}{fmean(db)*100:>9.1f}"
                  f"{PR*100:>6.1f}%{NF:>7.0f}{flag}")
    if best:
        print(f"\n候选最优: roe>={best[1]*100:.0f}%, min_pass>={best[2]} "
              f"(edge60={best[0]*100:+.2f}%, OOS 3分界点均值)")
    else:
        print("\n无满足 edge>0 且 30%<=pass<=70% 的组合 → 质量门在 A 股可能非必要，或需换指标。")


if __name__ == "__main__":
    main()
