"""
div_cycle 周期制回测入口：继承「大跌买高股息红利」，5 年一周期。

用法：
  python -m strategies.div_cycle.run full    # 全量回测
  python -m strategies.div_cycle.run pilot   # 试点 24 蓝筹（快）
"""
import os
import sys
import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from strategies.dividend_crash import data as D
from strategies.div_cycle.backtest import Params, run_backtest
from strategies.common import pit_universe as PIT


def _print(res, label):
    print(f"\n=== {label} ===")
    print(f"  区间 {res.get('start')} ~ {res.get('end')}  ({res.get('n_periods')} 个周期)")
    print(f"  总收益 {res.get('total_ret')}  CAGR {res.get('cagr')}  "
          f"最大回撤 {res.get('max_dd')}  夏普 {res.get('sharpe')}")
    print(f"  分红入账 {res.get('div_income')}")
    print(f"  交易数 {res.get('n_trades')} (买入 {res.get('n_buys')})")
    for (ps, pe, ed, nb, kind) in res.get("period_log", []):
        print(f"    周期 {ps}~{pe} | 建仓 {ed} | 方式={kind} | 篮 {nb} 只")


def _load(which):
    idx = D.fetch_index("sh000300")
    div = D.load_dividend_table()
    if which == "pilot":
        pilot = ["sh601398", "sh600519", "sh600036", "sh601318", "sh600276",
                 "sh000002", "sz000001", "sz000002", "sz000651", "sz000333",
                 "sz000858", "sz002415", "sh600028", "sh601857", "sh600900",
                 "sh601988", "sh601628", "sh600030", "sh600837", "sz000063",
                 "sz000538", "sh600104", "sh601166", "sh600000"]
        sub = div.filter(pl.col("symbol").is_in(pilot))
        return idx, sub
    return idx, div


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="?", default="full", choices=["full", "pilot"])
    ap.add_argument("--start", default=None, help="窗口起点 如 2016-02-01")
    ap.add_argument("--end", default=None, help="窗口终点 如 2026-02-01")
    ap.add_argument("--period", type=int, default=None, help="覆盖周期年数（默认5）")
    ap.add_argument("--sweep-start", action="store_true",
                    help="多启动日敏感性扫描（固定 B+，扫 2014~2022 各起点）")
    args = ap.parse_args()

    if args.sweep_start:
        idx, div = _load(args.which)
        try:
            u = PIT.build_default_universe(use_cache=True)
            inv_fn = u.investable_fn
        except Exception:
            inv_fn = None
        _sweep_start_dates(div, idx, inv_fn)
        return

    print(f"加载指数(沪深300) + 分红表 [{args.which}]...")
    idx, div = _load(args.which)
    print(f"  分红 {div.height} 条 / {div['symbol'].n_unique()} 只")
    if args.start or args.end:
        print(f"  ★ 窗口裁剪: {args.start} ~ {args.end}  (周期={args.period or 5}年)")

    # ---- PIT 证券池（含退市股，防生存偏差）----
    try:
        u = PIT.build_default_universe(use_cache=True)
        rep = u.report()
        print(f"  [PIT] 证券池 {rep['universe_size']} 只 "
              f"(含退市日期 {rep['with_delist_date']} 只); "
              f"ST/停牌/涨跌停过滤: {rep['st_filter']}/{rep['suspend_filter']}/{rep['limit_filter']}")
        inv_fn = u.investable_fn
    except Exception as e:
        print(f"  ! PIT 证券池构建失败(离线?): {e} —— 降级为不约束未上市/退市/ST")
        inv_fn = None

    # ---- #6 金融股分支：显式接银行识别 + 银行专项指标（不依赖引擎 auto-build）----
    is_bank_fn = bank_fin_fn = None
    try:
        from strategies.common import industry as _IND
        is_bank_fn = _IND.is_bank_fn_factory()
        bank_fin_fn = _IND.bank_fin_fn_factory()
        print(f"  [银行分支] 已激活: 银行识别 {is_bank_fn is not None}, "
              f"专项指标 {bank_fin_fn is not None}")
    except Exception as e:
        print(f"  ! 银行分支构建失败(离线?): {e} —— 金融股走普通 FCF 门")

    BASE = dict(period_years=5, entry_dd=0.55, min_years=2, min_yield=0.025,
                max_decline=0.30, min_price=2.0, rebalance_years=1, reinvest=True,
                weight="equal", leverage=1.0, use_quality=False,
                investable_fn=inv_fn,
                is_bank_fn=is_bank_fn, bank_fin_fn=bank_fin_fn,
                bank_car_min=0.105, bank_pcr_min=1.50)
    if args.period is not None:
        BASE["period_years"] = args.period
    if args.start:
        BASE["start_date"] = args.start
    if args.end:
        BASE["end_date"] = args.end

    soft = dict(use_quality=True, max_pb=3.0, min_fcf_cov=0.5, min_roe=0.0)
    hard = dict(use_quality=True, max_pb=2.0, min_fcf_cov=1.0, min_roe=0.08)

    # 改进版开关（评审反馈 2026-07-22）：#2 T+1成交 / #5 取消五年清仓 / #7 差额调仓。
    improved = dict(fill_next_open=True, force_period_liquidation=False,
                    differential_rebalance=True)

    configs = [
        ("A 无杠杆 yieldq+soft n30", {**BASE, "weight": "yieldq", "top_n": 30, **soft}),
        ("B 无杠杆 equal+soft n30",  {**BASE, "weight": "equal",  "top_n": 30, **soft}),
        ("B+ 改进版(T+1/无五年清仓/差额调仓)",
            {**BASE, "weight": "equal", "top_n": 30, **soft, **improved}),
        ("C 无杠杆 quality+soft n20",{**BASE, "weight": "quality","top_n": 20, **soft}),
        ("D lev1.5 yieldq+soft n30", {**BASE, "weight": "yieldq", "top_n": 30,
                                       "leverage": 1.5, **soft}),
        ("E lev1.8 质量加权+硬门 n50", {**BASE, "weight": "quality", "top_n": 50,
                                        "leverage": 1.8,
                                        **hard}),
        # 〔#6 质量门增强〕B++：B+ 基础上开启「财务缺失即剔除」+ 收紧 ROE/FCF 门
        ("B++ 严格质量门(缺失剔除+ROE≥8%+FCF≥1)",
            {**BASE, "weight": "equal", "top_n": 30,
             **soft, **improved,
             "strict_quality_missing": True, "min_roe": 0.08, "min_fcf_cov": 1.0}),
        # 〔#8 消融〕B+ 去掉大跌信号（entry_dd=0.99 永不触发），验证「大跌买」贡献
        ("B+ 无大跌信号(消融)",
            {**BASE, "weight": "equal", "top_n": 30, **soft, **improved,
             "entry_dd": 0.99}),
    ]
    for label, kw in configs:
        p = Params(**kw)
        res = run_backtest(p, div, idx)
        _print(res, label)


def _sweep_start_dates(div, idx, inv_fn, n=9):
    """#8 多启动日敏感性：固定 B+ 配置，扫不同建仓起点，看 CAGR 分布。"""
    import statistics as st
    bplus = dict(period_years=5, entry_dd=0.55, min_years=2, min_yield=0.025,
                 max_decline=0.30, min_price=2.0, rebalance_years=1, reinvest=True,
                 weight="equal", leverage=1.0, use_quality=True,
                 max_pb=3.0, min_fcf_cov=0.5, min_roe=0.0,
                 fill_next_open=True, force_period_liquidation=False,
                 differential_rebalance=True, investable_fn=inv_fn)
    starts = [f"20{y:02d}-02-01" for y in range(14, 14 + n)]  # 2014~2022
    rows = []
    for s in starts:
        p = Params(**bplus, start_date=s)
        res = run_backtest(p, div, idx)
        rows.append((s, res.get("cagr"), res.get("max_dd"), res.get("sharpe")))
    print("\n=== 多启动日敏感性 B+ (2014-2022 各起点) ===")
    cagrs = []
    for s, c, dd, sh in rows:
        print(f"  起点 {s}  CAGR {c}  回撤 {dd}  夏普 {sh}")
        if c is not None:
            cagrs.append(float(str(c).replace('%', '')))
    if cagrs:
        print(f"  → CAGR 区间 [{min(cagrs):.2f}%, {max(cagrs):.2f}%]  "
              f"均值 {st.mean(cagrs):.2f}%  中位 {st.median(cagrs):.2f}%")


if __name__ == "__main__":
    main()
