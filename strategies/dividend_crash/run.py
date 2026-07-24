"""
编排 + 试点/全量回测。

策略：等股灾(-55% 深度回撤) → 选高股息标的 → 吃股息(含红利税) → 长期持有 + 年度再平衡再投资（不含打新）。

用法：
  python -m strategies.dividend_crash.run            # 自动：有全量分红表跑全量，否则跑试点
  python -m strategies.dividend_crash.run pilot      # 强制试点（已知高股息蓝筹）
  python -m strategies.dividend_crash.run full        # 强制全量（需先 data.py 后台建表完成）

数据复用本项目东方财富源；与 sepa/ 完全解耦（独立缓存目录）。
"""
import os
import sys
import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from strategies.dividend_crash import data as D
from strategies.dividend_crash import signals as S
from strategies.dividend_crash import backtest as B
from strategies.dividend_crash.backtest import Params
from strategies.dividend_crash import attribution as AT
from strategies.common import benchmark as BM
from strategies.common import data_version as DV
from strategies.common import pit_universe as PIT

# 已知高股息蓝筹（试点用，覆盖银行/公用事业/能源/交运/电信/消费）
PILOT_SYMS = [
    "sh601398", "sh601939", "sh601288", "sh601988", "sh601328", "sh600036",
    "sh600900", "sh600941", "sh601088", "sh601225", "sh600028", "sh601006",
    "sh601318", "sh600377", "sz000895", "sh600188", "sz000651", "sz000333",
    "sh600585", "sh601668", "sh601186", "sh601390", "sh600019", "sh600104",
]

# 经参数扫描确定的推荐配置（试点 CAGR≈18.5%, 最大回撤≈48%）
RECOMMENDED = dict(entry_dd=0.55, exit_dd=None, min_years=2, min_yield=0.04,
                   top_n=30, rebalance_years=1, reinvest=True, weight="equal",
                   leverage=1.5)


def _pilot_div_table():
    # 严格限定试点 24 只，避免并发全量构建写入的北交所文件污染选股
    frames = [D.fetch_dividend_one(s) for s in PILOT_SYMS]
    return pl.concat(frames, how="vertical")


def _load_benchmarks():
    """加载全收益基准（主 + 辅助）。离线或 secid 未校验时优雅降级，跳过基准对比。"""
    regs = BM.BENCHMARK_REGISTRY["dividend"]
    main, aux = None, {}
    try:
        main = BM.fetch_total_return_index(regs["main"])
        print(f"  [基准] 主基准(全收益) {regs['main']}: "
              f"{main['date'].min()}~{main['date'].max()} {main.height} 根")
    except Exception as e:
        print(f"  ! 主基准(全收益)拉取失败: {e} —— 跳过基准对比")
        return None, {}
    for k in regs["aux"]:
        try:
            aux[k] = BM.fetch_total_return_index(k)
        except Exception:
            pass
    return main, aux


_fin_cache = {}


def _fin(sym):
    if sym not in _fin_cache:
        _fin_cache[sym] = D.fetch_financials_one(sym)
    return _fin_cache[sym]


def _build_pit():
    """构建 PIT 证券池（含退市股）。离线/不可用时降级为 None。"""
    try:
        u = PIT.build_default_universe(use_cache=True)
        rep = u.report()
        print(f"  [PIT] 证券池 {rep['universe_size']} 只 "
              f"(含退市日期 {rep['with_delist_date']} 只); "
              f"ST/停牌/涨跌停过滤: {rep['st_filter']}/{rep['suspend_filter']}/{rep['limit_filter']}")
        return u
    except Exception as e:
        print(f"  ! PIT 证券池构建失败(离线?): {e} —— 降级为不约束未上市/退市/ST")
        return None


def _load_industry_map():
    try:
        return AT.load_industry_map()
    except Exception:
        return None


def run(mode="auto"):
    print("加载指数(沪深300 fqt=0)...")
    idx = D.fetch_index("sh000300")
    print(f"  指数 {idx['date'].min()} ~ {idx['date'].max()}, {idx.height} 根")

    print("加载全收益基准（统一基准模块）...")
    bench_main, bench_aux = _load_benchmarks()

    full_path = os.path.join(D.CACHE, "dividend_table.parquet")
    if mode == "pilot" or (mode == "auto" and not os.path.exists(full_path)):
        print("[PILOT] 用已知高股息蓝筹验证流水线...")
        div = _pilot_div_table()
        print(f"  分红事件 {div.height} 条, {div['symbol'].n_unique()} 只")
    else:
        print("[FULL] 加载全量分红表...")
        div = D.load_dividend_table()
        print(f"  分红事件 {div.height} 条, {div['symbol'].n_unique()} 只")

    print("加载分红/指数完毕。")

    # ---- P0: PIT 证券池（含退市股，防生存偏差）----
    pit = _build_pit()
    inv_fn = pit.investable_fn if pit else None
    pit_report = (pit.report() if pit else
                  {"note": "PIT 离线降级：未约束未上市/退市/ST/停牌/涨跌停"})

    def mk(**over):
        p = Params(**{**RECOMMENDED, **over})
        if inv_fn is not None:
            p.investable_fn = inv_fn
        return p

    def go(name, emit_sel=False, ind_map=None, **over):
        p = mk(**over)
        if emit_sel:
            p.emit_selection = True
        print(f"\n=== {name} ===")
        res = B.run_backtest(p, div, idx, verbose=False)
        _print(res, bench_main)
        if emit_sel and res.get("selection_events"):
            try:
                summ = AT.summarize(res["selection_events"], div,
                                    fin_fn=_fin if p.use_quality else None,
                                    industry_map=ind_map)
                print(AT.format_report(summ))
            except Exception as e:
                print(f"  ! 归因计算失败: {e}")
        return res, p

    # ============ 主策略 + 对照 ============
    r_main, p_main = go("推荐配置 (entry=0.55, 永久持有, lev=1.5)")
    go("对照A 无杠杆 (lev=1.0)", leverage=1.0)
    go("对照B 纯持有(不reinvest)", reinvest=False)
    go("对照C 浅进场 (entry_dd=0.35)", entry_dd=0.35)
    go("② 质量加权 (PB<=2, FCF>=1, ROE>=8%)", use_quality=True, weight="quality",
       max_pb=2.0, min_fcf_cov=1.0, min_roe=0.08)
    go("②b 仅质量门(等权)", use_quality=True, weight="equal",
       max_pb=2.0, min_fcf_cov=1.0, min_roe=0.08)
    go("③ 质量加权 lev1.8 n50（目标17%）", use_quality=True, weight="quality",
       leverage=1.8, top_n=50, max_pb=2.0, min_fcf_cov=1.0, min_roe=0.08)

    # ============ P1: 分层股灾加仓 ============
    print("\n########## P1-分层股灾加仓 (30/40/50/60% 四档) ##########")
    go("P1-分层加仓 (原质量加权配置 + layered)",
       use_quality=True, weight="quality", leverage=1.8, top_n=50,
       max_pb=2.0, min_fcf_cov=1.0, min_roe=0.08,
       layered=True, exit_dd=None)

    # ============ P1: 四类退出规则对比 ============
    print("\n########## P1-退出规则对比 (recovery/ranking/fundamental/valuation) ##########")
    ind_map = _load_industry_map()
    if ind_map:
        print(f"  [归因] 已加载行业映射 {len(ind_map)} 只，将输出行业/因子暴露")
    else:
        print("  [归因] 行业映射离线不可用，仅输出风格因子摘要")
    # recovery 已在主策略(永久持有)与对照体现；此处对比三种持仓期退出规则
    go("退出-ranking (跌出前50%卖出, 永久持有+年度补买)",
       exit_mode="ranking", exit_dd=None, emit_sel=True, ind_map=ind_map,
       use_quality=True, weight="quality", leverage=1.8, top_n=50,
       max_pb=2.0, min_fcf_cov=1.0, min_roe=0.08)
    go("退出-fundamental (分红削减/ROE/FCF恶化卖出)",
       exit_mode="fundamental", exit_dd=None, emit_sel=True, ind_map=ind_map,
       use_quality=True, weight="quality", leverage=1.8, top_n=50,
       max_pb=2.0, min_fcf_cov=1.0, min_roe=0.08)
    go("退出-valuation (PB>3 卖出)",
       exit_mode="valuation", exit_dd=None, emit_sel=True, ind_map=ind_map,
       use_quality=True, weight="quality", leverage=1.8, top_n=50,
       max_pb=2.0, min_fcf_cov=1.0, min_roe=0.08)

    # ============ P2: 进场阈值扫描（把中型崩盘也当信号） ============
    # 须配 exit_dd=0.05（复苏退出）才能把每次 -30% 当独立交易；
    # 若 exit_dd=None 永久持有，2008 先进场后后续崩盘不再触发。
    print("\n########## P2-进场阈值扫描 (entry_dd=0.30/0.40 + 复苏退出) ##########")
    for ed in (0.30, 0.40):
        go(f"P2-进场阈值 entry_dd={ed:.2f} + 复苏退出 (质量加权 lev1.8 n50)",
           use_quality=True, weight="quality", leverage=1.8, top_n=50,
           max_pb=2.0, min_fcf_cov=1.0, min_roe=0.08,
           entry_dd=ed, exit_dd=0.05)

    # ============ P0: 数据快照 + Git 追溯 manifest ============
    try:
        manifest_path = DV.emit(
            strategy="dividend_crash",
            params={k: getattr(p_main, k) for k in vars(p_main)},
            data_frames={"dividend_table": div, "index": idx},
            results=r_main,
            extras={"pit": pit_report,
                    "benchmarks": "中证红利全收益(主) + 全指/300全收益(辅)"},
        )
        print(f"\n[manifest] 已写入 {manifest_path}")
    except Exception as e:
        print(f"  ! manifest 写入失败: {e}")


def _print(res, bench_df=None):
    print(f"  区间 {res.get('start')} ~ {res.get('end')}")
    print(f"  总收益 {res.get('total_ret')}  CAGR {res.get('cagr')}  "
          f"最大回撤 {res.get('max_dd')}  夏普 {res.get('sharpe')}")
    print(f"  分红入账 {res.get('div_income')}")
    print(f"  交易数 {res.get('n_trades')} (买入 {res.get('n_buys')})")
    if bench_df is not None:
        try:
            ec = res["equity_curve"]
            sdf = pl.DataFrame({"date": [e[0] for e in ec],
                                "eq": [float(e[1]) for e in ec]})
            j = (sdf.join(bench_df.select("date", "close"), on="date", how="inner")
                 .sort("date"))
            if j.height >= 2:
                sret, _ = BM.equity_to_returns(j["eq"], j["date"])
                # 基准需先转收益率序列
                bret, bdates = BM.equity_to_returns(j["close"], j["date"])
                m = BM.benchmark_metrics(sret, bret, strat_equity=j["eq"],
                                         dates=j["date"])
                print(BM.format_report(m, "中证红利全收益"))
        except Exception as e:
            print(f"  ! 基准对比计算失败: {e}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "auto"
    run(mode)
