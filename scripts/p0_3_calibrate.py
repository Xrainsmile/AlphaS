"""
P0-3 入场信号（VCP突破 / 网球回弹）· 标定 spike
================================================
目标：验证「趋势质量闸门(P0-1)通过时触发的入场信号」是否显著优于：
  (A) 闸门通过但无入场时机（gate-only 控制组）
  (B) 入场信号触发但闸门未过（breakout-无闸门控制组）
若存在 edge = mean(fwd | gate&signal) − mean(fwd | gate-only) > 0，
则「闸门 + 入场时机」组合确有 Alpha，闸门作为过滤器 + 入场作为 Alpha 的分工成立。

方法（与 P0-1 同一防偏纪律）：
  - 宇宙：复用 P0-1 的 115 只宽基流动性个股。
  - 数据：东方财富 push2his 全历史前复权（缓存命中，秒级）。
  - 标签：前向 20 / 60 交易日收益 fwd20 / fwd60（qfq 比例即真实收益比，无前视）。
  - VCP 代理（P0-3 待标定项）：基底结构(合理区间) + 末次收缩紧度(tightness) +
    量枯竭(vol dry-up) + 突破(pivot 上方且放量)。网格校准 base_min_days / tightness / vol_mult。
  - 网球回弹(P1-2)：复用 features.add_tennis 默认口径作对照（不单独标参）。
  - 验证：时间轴 4 段**非重叠**OOS 窗口，逐段独立评估，杜绝泄漏与过拟合。

注意：本 spike 仅评估「信号触发后持有 N 日的前向收益」以证伪边缘存在，
      真实下单 P&L（T+1/涨跌停/停牌/成本/止损）在 L3 引擎 P3 阶段做。
"""
import os, sys, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import polars as pl
from scipy import stats
from sepa import data, features

# ---- 复用 P0-1 宇宙 ----
UNIVERSE_CODES = [
    "601398","601939","601288","601988","601318","600036","600016","601166","600000",
    "601328","600028","601857","600519","600887","600276","600900","600585","600104",
    "600030","600837","601668","601628","601601","600048","601088","600009","600690",
    "603288","603259","601012","601899","600438","600660","603501","601138","600031",
    "600588","601888","600570","601933","600196","603993","601390","601186","600050",
    "601728","600941","601658","600015","601169","601229",
    "688981","688111","688599","688041","688256","688012","688169","688036","688008",
    "000858","000568","000333","000651","000002","000001","002594","002415","002475",
    "000725","002714","002304","000063","002352","000776","002241","000338","002027",
    "000100","002142","002460","002466","000625","002230","002049","002371","000661",
    "002821","002736","000876","002607","002493",
    "300750","300059","300760","300015","300124","300122","300014","300274","300498",
    "300033","300316","300450","300601","300347","300759","300628","300454","300782",
    "300136","300408","300003","300144","301269",
]
FWD20 = 20
FWD60 = 60
N_FOLDS = 4

# VCP 校准网格（本地化假设，待 OOS 标定）
BASE_DAYS = [40, 60, 90]
TIGHTNESS = [0.5, 0.7, 0.9]
VOL_MULT = [1.3, 1.8, 2.5]
# 基底结构有效性固定约束（非网格，本地化假设）
BASE_RANGE_MIN = 0.10      # 基底振幅 >= 10%（真调整，非横盘噪音）
BASE_RANGE_MAX = 0.60      # 基底振幅 <= 60%（非失控暴跌）


def _prefix(code: str) -> str:
    if code[0] == "6": return "sh" + code
    if code[0] in ("0", "3"): return "sz" + code
    if code[0] in ("4", "8"): return "bj" + code
    return "sh" + code


def fetch_universe() -> list[str]:
    syms = sorted({_prefix(c) for c in UNIVERSE_CODES})
    print(f"  宇宙规模: {len(syms)} 只 (跨板块/行业流动性个股)")
    return syms


def build_panel(syms: list[str]) -> pl.DataFrame:
    """逐股拉全历史 → EMA + 闸门 + 网球 + 前向收益 → 面板。"""
    frames = []
    t0 = time.time()
    for i, s in enumerate(syms):
        try:
            df = data.fetch_daily(s)
        except Exception as e:
            print(f"  ! {s} 失败: {e}")
            continue
        df = features.add_trend_gate(df)   # ema + 52w + stage2_hard_pass + trend_score
        df = features.add_tennis(df)        # tennis_pullback
        # 前向收益
        df = df.with_columns(
            (pl.col("close").shift(-FWD20) / pl.col("close") - 1).alias("fwd20"),
            (pl.col("close").shift(-FWD60) / pl.col("close") - 1).alias("fwd60"),
        )
        df = df.filter(pl.col("fwd60").is_not_null())  # 舍去尾部无前向窗口
        df = df.with_columns(pl.lit(s).alias("symbol"))
        frames.append(df.select([
            "symbol", "date", "close", "high", "low", "volume",
            "ema10", "ema20", "ema50", "ema120",
            "stage2_hard_pass", "tennis_pullback", "fwd20", "fwd60"]))
        if (i + 1) % 50 == 0:
            print(f"  已处理 {i+1}/{len(syms)} ... ({time.time()-t0:.0f}s)")
    panel = pl.concat(frames, how="vertical")
    print(f"  面板: {panel.height} 行, 区间 {panel['date'].min()} ~ {panel['date'].max()}")
    return panel


def add_vcp_features(panel: pl.DataFrame) -> pl.DataFrame:
    """为每个 base_min_days 预计算 VCP 结构特征（仅计算一次，后续阈值网格快速复用）。"""
    out = panel
    daily_range = (pl.col("high") - pl.col("low")) / pl.col("close")
    for b in BASE_DAYS:
        # pivot = 近 b 日最高价（排除最近 5 日，作为阻力位）
        pivot = pl.col("high").rolling_max(window_size=b).shift(5)
        base_lo = pl.col("low").rolling_min(window_size=b).shift(5)
        base_mean = pl.col("close").rolling_mean(window_size=b).shift(5)
        base_range = (pivot - base_lo) / base_mean
        # 紧度：突破前 10 日波动 / 基底期间波动（shift(5) 剔除突破日本身，
        # 否则突破日放量长实体必使 recent 偏大、紧度条件自相矛盾）
        recent_dr = daily_range.rolling_mean(window_size=10).shift(5)
        earlier_dr = daily_range.rolling_mean(window_size=b).shift(5)
        tight_ratio = recent_dr / earlier_dr
        # 量枯竭：突破前 10 日均量 < 基底期间均量（同样剔除突破日）
        vol_dry = pl.col("volume").rolling_mean(10).shift(5) < pl.col("volume").rolling_mean(b).shift(5)
        out = out.with_columns(
            pivot.alias(f"vcp_pivot_{b}"),
            base_range.alias(f"vcp_brange_{b}"),
            tight_ratio.alias(f"vcp_tight_{b}"),
            vol_dry.alias(f"vcp_voldry_{b}"),
        )
    return out


def vcp_signal_expr(b: int, tightness: float, vol_mult: float) -> pl.Expr:
    """返回 VCP 入场信号布尔 Expr（不含闸门；闸门在 eval 中另行与 gate 求交）。"""
    struct = (
        (pl.col(f"vcp_brange_{b}") >= BASE_RANGE_MIN)
        & (pl.col(f"vcp_brange_{b}") <= BASE_RANGE_MAX)
        & (pl.col(f"vcp_tight_{b}") <= tightness)
        & (pl.col(f"vcp_voldry_{b}"))
    )
    breakout = (
        (pl.col("close") > pl.col(f"vcp_pivot_{b}") * 1.001)
        & (pl.col("volume") > vol_mult * pl.col("volume").rolling_mean(window_size=20))
    )
    return (struct & breakout)


def metrics(sub: pl.DataFrame, fwd: str = "fwd60") -> dict:
    if sub.height == 0:
        return {"n": 0, "mean": float("nan"), "hit": float("nan"),
                "down10": float("nan")}
    n = sub.height
    mean = sub[fwd].mean()
    hit = sub.filter(pl.col(fwd) > 0).height / n
    down10 = sub.filter(pl.col(fwd) < -0.10).height / n
    return {"n": n, "mean": mean, "hit": hit, "down10": down10}


def eval_combo(vcp: pl.DataFrame, test_mask: pl.Series, b: int, tightness: float, vol_mult: float) -> dict:
    """在给定 OOS 测试窗口内，评估 (gate & vcp) vs 控制组。"""
    gate_expr = pl.col("stage2_hard_pass")
    vcp_expr = vcp_signal_expr(b, tightness, vol_mult)
    sig_expr = gate_expr & vcp_expr                       # 闸门 + VCP 突破（主信号）
    sig_nogate_expr = vcp_expr & (~gate_expr)             # 突破但闸门未过（控制）

    m = test_mask
    sig_sub = vcp.filter(m & sig_expr)
    g_sub = vcp.filter(m & gate_expr)
    ng_sub = vcp.filter(m & sig_nogate_expr)

    s60 = metrics(sig_sub, "fwd60")
    g60 = metrics(g_sub, "fwd60")
    ng60 = metrics(ng_sub, "fwd60")
    s20 = metrics(sig_sub, "fwd20")
    return {
        "n_sig": s60["n"], "sig_fwd60": s60["mean"], "sig_hit60": s60["hit"], "sig_down10": s60["down10"],
        "sig_fwd20": s20["mean"],
        "gate_fwd60": g60["mean"], "gate_hit60": g60["hit"], "gate_down10": g60["down10"], "n_gate": g60["n"],
        "nogate_fwd60": ng60["mean"], "nogate_down10": ng60["down10"], "n_nogate": ng60["n"],
        "edge60": (s60["mean"] - g60["mean"]) if (s60["mean"] == s60["mean"] and g60["mean"] == g60["mean"]) else float("nan"),
    }


def oos_folds(vcp: pl.DataFrame):
    """扩展窗口 walk-forward（与 P0-1 同口径）：test_k = 日期 >= 第 k 个分界点。
    因 VCP 突破信号较稀少，扩展窗口保证每个 OOS fold 信号量充足，避免空 fold 致均值 nan。"""
    dates = vcp.get_column("date").unique().sort()
    n = dates.len()
    bounds = [int(n * (k + 1) / N_FOLDS) for k in range(N_FOLDS - 1)]
    masks = []
    for b in bounds:
        dstart = dates[b]
        masks.append((f">={dstart}", vcp["date"] >= dstart))
    return masks


def main():
    print("[1] 构建宽基宇宙 ...")
    syms = fetch_universe()
    print("[2] 拉全历史 + 计算面板特征 (EMA/闸门/网球/前向收益) ...")
    panel = build_panel(syms)
    print("[3] 预计算 VCP 结构特征 ...")
    vcp = add_vcp_features(panel)
    print("[4] 4 段非重叠 OOS 窗口评估 ...")
    folds = oos_folds(vcp)

    results = {}
    for b in BASE_DAYS:
        for tightness in TIGHTNESS:
            for vol_mult in VOL_MULT:
                key = (b, tightness, vol_mult)
                agg = {"edge60": [], "sig_fwd60": [], "gate_fwd60": [], "nogate_fwd60": [],
                       "sig_hit60": [], "gate_hit60": [], "sig_down10": [], "gate_down10": [],
                       "sig_fwd20": [], "n_sig": [], "n_gate": []}
                for fname, mask in folds:
                    r = eval_combo(vcp, mask, b, tightness, vol_mult)
                    for kk in agg:
                        agg[kk].append(r[kk])
                results[key] = {
                    "edge60_mean": sum(agg["edge60"]) / len(agg["edge60"]),
                    "sig_fwd60_mean": sum(agg["sig_fwd60"]) / len(agg["sig_fwd60"]),
                    "gate_fwd60_mean": sum(agg["gate_fwd60"]) / len(agg["gate_fwd60"]),
                    "nogate_fwd60_mean": sum(agg["nogate_fwd60"]) / len(agg["nogate_fwd60"]),
                    "sig_hit60_mean": sum(agg["sig_hit60"]) / len(agg["sig_hit60"]),
                    "gate_hit60_mean": sum(agg["gate_hit60"]) / len(agg["gate_hit60"]),
                    "sig_down10_mean": sum(agg["sig_down10"]) / len(agg["sig_down10"]),
                    "gate_down10_mean": sum(agg["gate_down10"]) / len(agg["gate_down10"]),
                    "sig_fwd20_mean": sum(agg["sig_fwd20"]) / len(agg["sig_fwd20"]),
                    "n_sig_mean": sum(agg["n_sig"]) / len(agg["n_sig"]),
                    "n_gate_mean": sum(agg["n_gate"]) / len(agg["n_gate"]),
                }

    # 网球回弹(P1-2) 对照（固定口径，不标参）
    print("[5] 网球回弹(P1-2) 对照 ...")
    tennis_results = {}
    for fname, mask in folds:
        t_sig = pl.col("stage2_hard_pass") & pl.col("tennis_pullback")
        s = metrics(vcp.filter(mask & t_sig), "fwd60")
        g = metrics(vcp.filter(mask & pl.col("stage2_hard_pass")), "fwd60")
        tennis_results.setdefault("edge60", []).append(s["mean"] - g["mean"])
        tennis_results.setdefault("sig_fwd60", []).append(s["mean"])
        tennis_results.setdefault("gate_fwd60", []).append(g["mean"])
        tennis_results.setdefault("n_sig", []).append(s["n"])
        tennis_results.setdefault("sig_down10", []).append(s["down10"])
        tennis_results.setdefault("gate_down10", []).append(g["down10"])
    tennis_summary = {k: (sum(v) / len(v)) for k, v in tennis_results.items()}

    # ---- 报告 ----
    MIN_N = 20  # 每 fold 平均信号数下限（< 此值 OOS 不稳，仅作参考不排名）
    print("\n=== P0-3 VCP 突破 标定结果 (前向60日收益, 4段非重叠OOS均值) ===")
    print(f"{'base':>5}{'tight':>7}{'volx':>6}{'edge60':>9}{'sig_f60':>9}{'gate_f60':>9}"
          f"{'nogate_f60':>11}{'sig_hit%':>9}{'sig_d10%':>9}{'n_sig':>8}  flag")
    ranked = sorted(results.items(), key=lambda kv: kv[1]["edge60_mean"], reverse=True)
    for (b, tight, vm), r in ranked:
        valid = r["n_sig_mean"] >= MIN_N
        flag = "" if valid else "  (样本不足,不排名)"
        e = r["edge60_mean"]
        es = f"{e*100:>9.2f}" if e == e else f"{'nan':>9}"
        print(f"{b:>5}{tight:>7}{vm:>6}{es}{r['sig_fwd60_mean']*100:>9.2f}"
              f"{r['gate_fwd60_mean']*100:>9.2f}{r['nogate_fwd60_mean']*100:>11.2f}"
              f"{r['sig_hit60_mean']*100:>9.1f}{r['sig_down10_mean']*100:>9.1f}{r['n_sig_mean']:>8.0f}{flag}")
    ranked_valid = [(k, v) for k, v in ranked if v["n_sig_mean"] >= MIN_N]

    print("\n=== 网球回弹(P1-2) 对照 (固定口径) ===")
    print(f"  edge60 = {tennis_summary['edge60']*100:+.2f}%  | "
          f"sig_fwd60 = {tennis_summary['sig_fwd60']*100:.2f}%  vs  gate_fwd60 = {tennis_summary['gate_fwd60']*100:.2f}%  | "
          f"sig_down10 = {tennis_summary['sig_down10']*100:.1f}%  vs  gate_down10 = {tennis_summary['gate_down10']*100:.1f}%  | "
          f"n_sig = {tennis_summary['n_sig']:.0f}")

    print("\n判读：")
    print("  edge60>0 且 sig_fwd60>gate_fwd60 → 入场时机在闸门之上确有 Alpha；")
    print("  sig_fwd60>nogate_fwd60 → 闸门过滤有效（无闸门突破更差）；")
    print("  sig_down10<gate_down10 → 入场信号进一步削减重度下行。")

    out = {
        "vcp": {f"{b}_{tight}_{vm}": r for (b, tight, vm), r in results.items()},
        "tennis": tennis_summary,
    }
    json.dump(out, open(os.path.join(ROOT, "data_cache", "p0_3_calib.json"), "w"), indent=2, default=str)
    print("\n结果已存 data_cache/p0_3_calib.json")


if __name__ == "__main__":
    main()
