"""
回测引擎：股灾+高股息+吃股息+长期持有（不含打新）。

与 sepa 引擎完全独立：这里是「买入持有 + 现金分红」组合，不做止损动量。
建模要点：
  - 股灾进场：指数回撤触发后，T+1 开盘用【全部组合市值】建仓高股息篮子（等权/股息率加权）。
  - 长期持有：持仓不主动止损。
  - 吃股息：持仓期间逢除息日，按持股时长计红利税（<=30天20% / 30~365天10% / >365天0%）入账。
  - 退出：可选「复苏退出」——指数回撤恢复到 -exit_dd 内时清仓等下次股灾；不启用则永久持有。
  - 再平衡：reinvest=True 时每年全量清算+按新篮子重建（DRIP+换仓）；reinvest=False 时纯持有，
    分红现金累积不再投入（即「吃股息」字面义）。

账本正确性（关键修复）：
  - 每次部署（进场/复苏再进场/再平衡）都先 liquidate 全部持仓，再 deploy 用【当时全部权益现金】重建篮子。
  - positions[sym] 在 deploy 内整体重建（非覆盖累加），杜绝本金被再平衡抹除的记账错误。
"""
from dataclasses import dataclass, field
import polars as pl

from . import data as D
from . import signals as S

_DBG = False  # 临时调试


@dataclass
class Params:
    entry_dd: float = 0.25          # 股灾进场阈值（指数自1年高回撤）
    exit_dd: float = 0.05           # 复苏退出阈值（回撤恢复到此内清仓）；None=永久持有
    lookback: int = 252
    min_yield: float = 0.03
    min_years: int = 3
    max_decline: float = 0.30
    top_n: int = 30
    min_price: float = 2.0
    rebalance_years: int = 1        # 再平衡周期；None=不换仓
    reinvest: bool = True           # True: 每年清算+重建(DRIP)；False: 纯持有现金累积
    weight: str = "equal"           # equal | yield | quality | yieldq
    commission: float = 0.00025
    stamp_duty: float = 0.0005      # 仅卖
    slippage: float = 0.001
    init_equity: float = 1_000_000.0
    leverage: float = 1.0           # 组合名义杠杆（融资买高股息篮子）
    fin_rate: float = 0.045         # 年化融资利率
    rf_annual: float = 0.025        # 年化无风险利率（夏普率分母用，默认2.5%）
    # 质量/估值门（降本提质）
    use_quality: bool = False
    max_pb: float = 2.0             # PB 上限（剔除高 PB 伪高息）
    min_fcf_cov: float = 1.0        # 每股自由现金流/每股分红 下限
    min_roe: float = 0.0            # ROE 下限
    # PIT 可投资性判定（point-in-time 证券池，防生存偏差）；None=不约束
    investable_fn=None

    # ---------------- P1：分层股灾加仓 ----------------
    # 对底部判断误差更宽容：回撤越深、追加越多，而非一次性全仓。
    layered: bool = False
    tranches: list = field(default_factory=lambda: [
        (0.30, 0.20), (0.40, 0.25), (0.50, 0.30), (0.60, 0.25)])

    # ---------------- P1：退出规则对比 ----------------
    # recovery    : 指数回撤恢复至 -exit_dd 内清仓（原逻辑，宏观信号退出）
    # ranking     : 每年重评，跌出前 exit_rank_keep 的持仓卖出（排名退出）
    # fundamental : 分红大幅削减/ROE 恶化/FCF覆盖恶化 即卖（基本面退出）
    # valuation   : 个股 PB 超过 exit_val_pb 即卖（估值退出，按行业分治见归因）
    exit_mode: str = "recovery"
    exit_rank_keep: float = 0.50
    exit_val_pb: float = 3.0

    # 输出每次选股篮子（供行业/因子归因）
    emit_selection: bool = False


class PriceCache:
    """懒加载未复权日线（磁盘缓存），提供 date 之前最新的 (open, close)。"""

    def __init__(self):
        self._c = {}

    def bar(self, sym, date):
        df = self._c.get(sym)
        if df is None:
            df = D.fetch_raw(sym)
            self._c[sym] = df
        if df.height == 0:
            return None
        sub = df.filter(pl.col("date") <= date)
        if sub.height == 0:
            return None
        row = sub.tail(1)
        return (row["open"][0], row["close"][0])


def _div_tax(hold_days: int) -> float:
    if hold_days <= 30:
        return 0.20
    if hold_days <= 365:
        return 0.10
    return 0.0


def run_backtest(params: Params, div_table: pl.DataFrame,
                 index_df: pl.DataFrame, verbose: bool = False):
    pc = PriceCache()
    sig = S.crash_signal(index_df, params.entry_dd, params.lookback, params.exit_dd or 0.05)
    sig_map = {r["date"]: r for r in sig.iter_rows(named=True)}
    dates = sig["date"].to_list()

    # 分红索引：symbol -> [(ex_div_date, dps), ...]（避免每日全表过滤）。
    # 每个标的的事件列表按日期排序，保证后续除息日求和顺序确定（复现性）。
    div_by_sym = {}
    for r in div_table.iter_rows(named=True):
        div_by_sym.setdefault(r["symbol"], []).append((r["ex_div_date"], r["dps"]))
    for s in div_by_sym:
        div_by_sym[s].sort(key=lambda x: x[0])

    # 财务索引（质量/估值，按需懒加载并缓存）
    fin_cache = {}
    def fin_fn(sym):
        if sym not in fin_cache:
            fin_cache[sym] = D.fetch_financials_one(sym)
        return fin_cache[sym]

    cash = params.init_equity
    loan = 0.0                 # 融资负债（杠杆）
    positions = {}          # sym -> {shares, entry_date}
    invested = False
    last_action_date = None
    equity_curve = []
    trades = []
    div_income = 0.0
    # 分层加仓状态
    deployed_frac = 0.0        # 已部署的危机资金比例
    crisis_notional = 0.0      # 危机名义本金（首次进场时锁定 = net*leverage）
    selection_events = []      # 每次选股篮子（emit_selection 时记录）

    def net_equity(d):
        """投资者净权益 = 现金 - 融资负债 + 持仓市值。"""
        return cash - loan + sum(
            (pc.bar(s, d)[1] * st["shares"]) for s, st in positions.items()
            if pc.bar(s, d))

    def liquidate(d, reason):
        nonlocal cash, loan
        for s in list(positions.keys()):
            b = pc.bar(s, d)
            if b:
                px = b[0] * (1 - params.slippage)   # T+1 开盘卖出滑点
                proceeds = positions[s]["shares"] * px * (1 - params.commission - params.stamp_duty)
                cash += proceeds
                trades.append({"date": d, "symbol": s, "action": "sell",
                               "px": round(px, 3), "reason": reason})
            del positions[s]
        # 清算所得先偿还融资负债
        repay = min(cash, loan)
        cash -= repay
        loan -= repay

    def deploy(d, basket):
        """用净权益 * 杠杆 重建篮子（调用前须已 liquidate，loan=0）。"""
        nonlocal cash, loan
        net = cash - loan
        if not basket or net <= 0:
            return
        if _DBG and len(trades) < 6:
            print(f"    [deploy {d}] net={net:,.0f} lev={params.leverage} notional={net*params.leverage:,.0f} loan_before={loan:,.0f} basket={len(basket)}")
        notional = net * params.leverage
        loan = notional - cash          # 借入差额（leverage=1 时为 0）
        def _w(sym, yld, qw):
            if params.weight == "yield":
                return yld
            if params.weight == "quality":
                return qw
            if params.weight == "yieldq":
                return yld * qw
            return 1.0
        total_w = sum(_w(s, y, q) for s, y, q in basket) or 1.0
        new_pos = {}
        for sym, yld, qw in basket:
            w = _w(sym, yld, qw) / total_w
            budget = notional * w
            b = pc.bar(sym, d)
            if not b:
                continue
            fill = b[0] * (1 + params.slippage)   # T+1 开盘买入滑点
            qty = budget / (fill * (1 + params.commission))
            if qty > 0:
                new_pos[sym] = {"shares": qty, "entry_date": d}
                trades.append({"date": d, "symbol": sym, "action": "buy",
                               "px": round(fill, 3), "yield": round(yld, 4)})
        # 整体替换（之前已 liquidate，这里只是写入新篮子）
        positions.clear()
        positions.update(new_pos)
        cash = 0.0

    def select(d):
        return S.select_high_dividend(
            div_table, lambda s, dt: (pc.bar(s, dt)[1] if pc.bar(s, dt) else None),
            d, params.min_yield, params.min_years, params.max_decline,
            params.top_n, params.min_price,
            fin_fn=fin_fn if params.use_quality else None,
            use_quality=params.use_quality,
            max_pb=params.max_pb, min_fcf_cov=params.min_fcf_cov, min_roe=params.min_roe,
            investable_fn=params.investable_fn)

    def _weights(items):
        """按 weight 模式返回每项权重（与 deploy 一致）。"""
        def _w(sym, yld, qw):
            if params.weight == "yield":
                return yld
            if params.weight == "quality":
                return qw
            if params.weight == "yieldq":
                return yld * qw
            return 1.0
        total = sum(_w(s, y, q) for s, y, q in items) or 1.0
        return {s: _w(s, y, q) / total for s, y, q in items}

    def deploy_add(d, budget, basket):
        """分层加仓：在已有持仓上追加预算（不清盘），合并新篮子。

        融资：若现金不足则借入差额，否则消耗现金；保留未部署现金供后续档位。
        """
        nonlocal cash, loan
        if budget <= 0 or not basket:
            return
        wmap = _weights(basket)
        for sym, yld, qw in basket:
            w = wmap[sym]
            amt = budget * w
            if amt <= 0:
                continue
            b = pc.bar(sym, d)
            if not b:
                continue
            fill = b[0] * (1 + params.slippage)
            qty = amt / (fill * (1 + params.commission))
            if qty > 0:
                if sym in positions:
                    positions[sym]["shares"] += qty
                else:
                    positions[sym] = {"shares": qty, "entry_date": d}
                trades.append({"date": d, "symbol": sym, "action": "buy",
                               "px": round(fill, 3), "yield": round(yld, 4),
                               "tranche": True})
        if budget > cash:
            loan += (budget - cash)
            cash = 0.0
        else:
            cash -= budget

    def topup(d, missing):
        """非 recovery 退出模式下，用当前现金把缺失的 top_n 标的补买至满仓。"""
        nonlocal cash
        if not missing or cash <= 0:
            return
        wmap = _weights(missing)
        for sym, yld, qw in missing:
            amt = cash * wmap[sym]
            if amt <= 0:
                continue
            b = pc.bar(sym, d)
            if not b:
                continue
            fill = b[0] * (1 + params.slippage)
            qty = amt / (fill * (1 + params.commission))
            if qty > 0:
                if sym in positions:
                    positions[sym]["shares"] += qty
                else:
                    positions[sym] = {"shares": qty, "entry_date": d}
                trades.append({"date": d, "symbol": sym, "action": "buy",
                               "px": round(fill, 3), "yield": round(yld, 4)})
                cash -= amt

    def liquidate_single(d, sym, reason):
        """单仓卖出（用于排名/基本面/估值退出，不清盘其余持仓）。"""
        nonlocal cash, loan
        b = pc.bar(sym, d)
        if b and sym in positions:
            px = b[0] * (1 - params.slippage)
            proceeds = positions[sym]["shares"] * px * (1 - params.commission - params.stamp_duty)
            cash += proceeds
            trades.append({"date": d, "symbol": sym, "action": "sell",
                           "px": round(px, 3), "reason": reason})
            del positions[sym]
        repay = min(cash, loan)
        cash -= repay
        loan -= repay

    def should_exit_position(sym, d, ranked_top_n):
        """按 exit_mode 判定单只持仓是否应卖出。"""
        if params.exit_mode == "ranking":
            return sym not in ranked_top_n
        if params.exit_mode == "fundamental":
            fin = fin_fn(sym) if fin_fn else None
            div_sym = div_table.filter(pl.col("symbol") == sym)
            px = (pc.bar(sym, d) or (None, None))[1]
            q = S.quality_diag(div_sym, fin, d, px) if px is not None else None
            if q is not None:
                if q["roe"] is not None and q["roe"] < params.min_roe:
                    return True
                if q["fcf_cov"] is not None and q["fcf_cov"] < params.min_fcf_cov:
                    return True
            yd = S._yearly_dps(div_sym, d)
            if len(yd) >= 2 and yd[-2][1] > 0 and (yd[-1][1] - yd[-2][1]) / yd[-2][1] < -params.max_decline:
                return True
            return False
        if params.exit_mode == "valuation":
            fin = fin_fn(sym) if fin_fn else None
            px = (pc.bar(sym, d) or (None, None))[1]
            q = S.quality_diag(div_sym0(sym), fin, d, px) if (fin is not None and px is not None) else None
            if q is not None and q["pb"] is not None:
                return q["pb"] > params.exit_val_pb
            return False
        return False

    def div_sym0(sym):
        return div_table.filter(pl.col("symbol") == sym)

    for d in dates:
        srow = sig_map[d]
        if loan > 0:
            loan *= (1 + params.fin_rate / 252.0)   # 融资按日计息
        eq = net_equity(d)
        equity_curve.append((d, eq))

        # ---- 分红入账（除息日）----
        for s, st in list(positions.items()):
            evs = div_by_sym.get(s)
            if evs:
                dps = sum(dp for ed, dp in evs if ed == d)
                if dps:
                    hold = (d - st["entry_date"]).days
                    inc = st["shares"] * dps * (1 - _div_tax(hold))
                    cash += inc
                    div_income += inc

        # ---- 退出（宏观复苏信号；layered 建仓未满幅时屏蔽，避免建仓期误退出）----
        staging = params.layered and deployed_frac < 1.0 - 1e-9
        if (invested and params.exit_dd is not None and srow["recovered"]
                and not staging):
            liquidate(d, "exit")
            invested = False
            deployed_frac = 0.0
            crisis_notional = 0.0
            last_action_date = d
            if verbose:
                print(f"  [EXIT] {d}  equity={eq:,.0f}")
            continue

        # ---- 分层股灾加仓（对底部判断误差更宽容）----
        if params.layered:
            _dd = srow["dd"]
            dd_mag = -_dd if _dd is not None else 0.0  # 当前回撤幅度（正）；早期无 peak 时为 0
            target = sum(w for thr, w in params.tranches if dd_mag >= thr)
            if not invested and target > 0:
                # 首次触发：锁定危机名义本金，部署首档
                net = cash - loan
                crisis_notional = net * params.leverage
                invested = True
                last_action_date = d
            if invested and target > deployed_frac:
                basket = select(d)
                if params.emit_selection:
                    selection_events.append((d, basket))
                if basket:
                    add = (target - deployed_frac) * crisis_notional
                    deploy_add(d, add, basket)
                    deployed_frac = target
                    if verbose:
                        print(f"  [LAYER] {d}  dd=-{dd_mag:.0%} frac={deployed_frac:.0%} "
                              f"add={add:,.0f} basket={len(basket)}")
                last_action_date = d
            # 分层建仓未满幅：本期只做分批进场，跳过常规再平衡/退出
            if deployed_frac < 1.0 - 1e-9:
                continue
            # 已全幅部署：回落主循环，按常规策略做年度再平衡 / recovery 退出
            # （仅在「进场」阶段改为分批，持仓期行为与主策略一致，公平对比）

        # ---- 股灾进场（非分层：一次性全仓）----
        if not invested and srow["in_crash"]:
            basket = select(d)
            if params.emit_selection:
                selection_events.append((d, basket))
            if basket:
                deploy(d, basket)
                invested = True
                last_action_date = d
                if verbose:
                    print(f"  [ENTER] {d}  basket={len(basket)}  equity={eq:,.0f}")
            continue

        # ---- 年度再平衡 / 退出规则应用 ----
        # reinvest=False 时「纯持有」：不做再平衡/退出规则，分红现金累积不再投入。
        if (invested and params.reinvest and params.rebalance_years
                and last_action_date is not None
                and (d - last_action_date).days >= 365 * params.rebalance_years):
            basket = select(d)
            if params.emit_selection:
                selection_events.append((d, basket))
            top_n_syms = [s for s, _, _ in basket]
            if params.exit_mode == "recovery":
                # 原逻辑：全量清算 + 按新篮子重建（DRIP + 换仓）
                liquidate(d, "rebal_out")
                deploy(d, basket)
            else:
                # ranking / fundamental / valuation：先按规则逐仓卖出，再补买缺失 top_n
                for s in list(positions.keys()):
                    if should_exit_position(s, d, top_n_syms):
                        liquidate_single(d, s, "exit_" + params.exit_mode)
                missing = [b for b in basket if b[0] not in positions]
                topup(d, missing)
            last_action_date = d
            if verbose:
                print(f"  [REBAL/{params.exit_mode}] {d}  basket={len(basket)} "
                      f"hold={len(positions)}")

    # 期末若仍持仓且 reinvest=False，保留；否则清算以计最终权益
    if invested and not params.reinvest:
        pass  # 纯持有：期末市值=现金+持仓，已在 total_mv 体现
    res = _summarize(equity_curve, trades, div_income, params)
    if params.emit_selection:
        res["selection_events"] = selection_events  # list[(date, [(sym,yld,qw)])]
    return res


def portfolio_snapshot(positions, d, pc) -> dict:
    """每期持仓快照（复现性一致性测试用）。"""
    return {s: st["shares"] for s, st in positions.items()
            if pc.bar(s, d)}


def _summarize(equity_curve, trades, div_income, params):
    if not equity_curve:
        return {"total_ret": None, "cagr": None, "max_dd": None, "sharpe": None}
    dates = [e[0] for e in equity_curve]
    eqs = [e[1] for e in equity_curve]
    init = params.init_equity
    final = eqs[-1]
    total_ret = final / init - 1
    years = (dates[-1] - dates[0]).days / 365.25
    cagr = (final / init) ** (1 / years) - 1 if years > 0 else None
    peak = eqs[0]
    mdd = 0.0
    for e in eqs:
        peak = max(peak, e)
        mdd = max(mdd, (peak - e) / peak)
    # 夏普率（年化）：按交易日历的日收益序列，无风险利率用 rf_annual
    sharpe = None
    if len(eqs) >= 2:
        rets = []
        for i in range(1, len(eqs)):
            if eqs[i - 1] > 0:
                rets.append(eqs[i] / eqs[i - 1] - 1.0)
        if len(rets) >= 2:
            mean_r = sum(rets) / len(rets)
            var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
            std_r = var ** 0.5
            if std_r > 0:
                rf_d = params.rf_annual / 252.0
                sharpe = (mean_r - rf_d) / std_r * (252 ** 0.5)
    buys = [t for t in trades if t["action"] == "buy"]
    return {
        "start": str(dates[0]), "end": str(dates[-1]),
        "total_ret": round(total_ret, 4), "cagr": round(cagr, 4) if cagr else None,
        "max_dd": round(mdd, 4), "sharpe": round(sharpe, 3) if sharpe is not None else None,
        "n_trades": len(trades), "n_buys": len(buys),
        "div_income": round(div_income, 2),
        # 复现性一致性测试所需原始序列
        "equity_curve": equity_curve,   # list[(date, net_equity)]
        "trades": trades,               # list[dict]
    }
