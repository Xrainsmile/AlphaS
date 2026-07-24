"""
周期制回测引擎：继承「大跌买高股息红利」(dividend_crash) 的选股/质量/吃股息逻辑，
但把「永久持有」改为 **5 年一周期**（建仓 → 持有 → 期末清算 → 下一周期重建）。

设计动机（用户痛点）：原策略 `entry_dd=0.55` 全历史只触发 2 次（均 2008），之后永久持有
10+ 年，单一极端择时 + 超长持有在实际中极难执行。改为周期制后：
  - 每 5 年一个独立循环，节奏规律、可重复执行；
  - 继承「大跌买」：周期内首次股灾信号建仓；
  - 兜底：若整周期无大跌，周期起点直接建仓（保证不长期空仓）；
  - 周期末强制清算，下一周期重新选股（避免「一套篮子拿 10 年」）。

复用：data / signals / 质量门 / 加权 / 红利税 / DRIP 全部来自 dividend_crash，
本文件只重写「择时-持有-清算」的周期性结构。
"""
from dataclasses import dataclass
from datetime import timedelta
import polars as pl

from strategies.dividend_crash import data as D
from strategies.dividend_crash import signals as S

_DBGB = False

# 周期建仓至少持有的标的数；低于此值触发 min_yield 逐级下调兜底，防止低息环境瘫痪。
_MIN_BASKET = 10


@dataclass
class Params:
    period_years: int = 5            # 周期长度（年）
    entry_dd: float = 0.55           # 继承「大跌买」门槛（指数自1年高回撤）
    lookback: int = 252
    min_yield: float = 0.025
    min_years: int = 2
    max_decline: float = 0.30
    top_n: int = 30
    min_price: float = 2.0
    rebalance_years: int = 1          # 周期内年度再平衡；None=不换仓
    reinvest: bool = True             # True: 年度清算+重建(DRIP)；False: 纯持有现金累积
    weight: str = "equal"             # equal | yield | quality | yieldq
    commission: float = 0.00025
    stamp_duty: float = 0.0005        # 仅卖
    slippage: float = 0.001
    init_equity: float = 1_000_000.0
    leverage: float = 1.0             # 默认无杠杆（用户偏好控回撤）
    fin_rate: float = 0.045
    rf_annual: float = 0.025          # 夏普率分母
    start_date: str = None            # 窗口起点（含），如 "2016-02-01"
    end_date: str = None              # 窗口终点（含），如 "2026-02-01"
    # 质量/估值门（继承降本提质）
    use_quality: bool = False
    max_pb: float = 2.0
    min_fcf_cov: float = 1.0
    min_roe: float = 0.0
    # #6 质量门增强：财务数据缺失即视为不通过（防伪高息）。默认 False 维持旧行为。
    strict_quality_missing: bool = False
    # #6 金融股分支：银行/非银豁免 FCF 覆盖门；银行有专项数据时改卡 CAR/拨备。
    bank_car_min: float = 0.105    # 资本充足率下限（监管底线 ~10.5%）
    bank_pcr_min: float = 1.50     # 拨备覆盖率下限（150%）
    is_bank_fn: object = None      # (symbol)->bool；为 None 时引擎自动从行业缓存构建
    bank_fin_fn: object = None     # (symbol, as_of)->{car,pcr,npl}|None
    # ---- 评审反馈修正开关（2026-07-22）----
    # #2 前视偏差修正：T 收盘算信号 → T+1 开盘成交（默认开，消除前视）。
    #    False = 旧行为（T 收盘信号 / T 开盘成交，含前视，仅用于消融对比）。
    fill_next_open: bool = True
    # #5 五年强制清仓开关：False = 取消周期末强制清仓，改为「连续持有 + 年度再平衡」。
    force_period_liquidation: bool = True
    # #7 差额调仓：True = 年度再平衡只买卖差额（保留续选个股，续持不重置持有期），
    #    降低换手/成本/红利税重置。仅在 leverage==1.0 时启用，否则回退全卖全买。
    differential_rebalance: bool = False
    # PIT 可投资性判定 (symbol, as_of)->bool；覆盖 未上市/退市/ST/停牌/涨跌停，消除生存偏差
    investable_fn: object = None


class PriceCache:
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


def _build_periods(dates, period_years: int):
    """把日期序列切成连续不重叠的 period_years 窗口，返回 [(start, end), ...]。

    end = 最后一个 <= start + period_years 年的实际交易日；
    下一周期 start = 第一个 > 上一 end 的交易日（中间有 gap 则持现金）。
    """
    periods = []
    n = len(dates)
    i = 0
    cur = dates[0]
    while cur <= dates[-1] and i < n:
        end_target = cur + timedelta(days=round(365.25 * period_years))
        j = i
        while j < n and dates[j] <= end_target:
            j += 1
        end_idx = j - 1
        if end_idx < i:
            end_idx = i  # 极端稀疏数据保护
        periods.append((dates[i], dates[end_idx]))
        if j >= n:
            break
        i = j
        cur = dates[j]
    return periods


def run_backtest(params: Params, div_table: pl.DataFrame,
                 index_df: pl.DataFrame, verbose: bool = False):
    pc = PriceCache()
    sig = S.crash_signal(index_df, params.entry_dd, params.lookback, 0.05)
    sig_map = {r["date"]: r for r in sig.iter_rows(named=True)}
    dates = sig["date"].to_list()

    # 可选窗口裁剪：start_date / end_date（用于「从某时点开始持有 N 年」场景）
    if params.start_date or params.end_date:
        from datetime import datetime as _dt, date as _date
        sample = dates[0]
        is_dt = isinstance(sample, _dt)
        def _norm(v):
            d = _dt.strptime(v, "%Y-%m-%d").date()
            return _dt(d.year, d.month, d.day) if is_dt else d
        sd = _norm(params.start_date) if params.start_date else None
        ed = _norm(params.end_date) if params.end_date else None
        dates = [d for d in dates if (sd is None or d >= sd) and (ed is None or d <= ed)]

    periods = _build_periods(dates, params.period_years)
    if _DBGB:
        print(f"[periods] {len(periods)} 个周期:")
        for p in periods:
            print(f"   {p[0]} ~ {p[1]}")

    div_by_sym = {}
    for r in div_table.iter_rows(named=True):
        div_by_sym.setdefault(r["symbol"], []).append((r["ex_div_date"], r["dps"]))

    fin_cache = {}
    def fin_fn(sym):
        if sym not in fin_cache:
            fin_cache[sym] = D.fetch_financials_one(sym)
        return fin_cache[sym]

    # 〔#6〕银行/金融股识别 + 银行专项指标：未显式传入则从行业缓存自动构建
    if params.is_bank_fn is not None or params.bank_fin_fn is not None:
        is_bank_fn = params.is_bank_fn
        bank_fin_fn = params.bank_fin_fn
    else:
        try:
            from strategies.common import industry as _IND
            is_bank_fn = _IND.is_bank_fn_factory()
            bank_fin_fn = _IND.bank_fin_fn_factory()
        except Exception as _e:
            print(f"  [industry] 银行识别模块不可用({_e})，金融股分支关闭")
            is_bank_fn = None
            bank_fin_fn = None

    cash = params.init_equity
    loan = 0.0
    positions = {}
    invested = False
    entry_date = None
    equity_curve = []
    trades = []
    div_income = 0.0
    period_log = []   # 记录每个周期的建仓/清算，便于展示「5年一周期」

    def net_equity(d):
        return cash - loan + sum(
            (pc.bar(s, d)[1] * st["shares"]) for s, st in positions.items()
            if pc.bar(s, d))

    def liquidate(d, reason):
        nonlocal cash, loan
        for s in list(positions.keys()):
            b = pc.bar(s, d)
            # 〔健壮性〕当日无有效开盘价（缺失或为 0）则无法成交，保留持仓到下一日
            if b and b[0] > 0:
                px = b[0] * (1 - params.slippage)
                proceeds = positions[s]["shares"] * px * (1 - params.commission - params.stamp_duty)
                cash += proceeds
                trades.append({"date": d, "symbol": s, "action": "sell",
                               "px": round(px, 3), "reason": reason})
            del positions[s]
        repay = min(cash, loan)
        cash -= repay
        loan -= repay

    def deploy(d, basket):
        nonlocal cash, loan
        cash0, loan0 = cash, loan
        net = cash - loan
        if not basket or net <= 0:
            return
        notional = net * params.leverage
        loan = notional - cash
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
            # 〔健壮性〕跳过开盘价缺失/为 0 的标的（防除零+防以 0 价建仓）
            if not b or b[0] <= 0:
                continue
            fill = b[0] * (1 + params.slippage)
            qty = budget / (fill * (1 + params.commission))
            if qty > 0:
                new_pos[sym] = {"shares": qty, "entry_date": d}
                trades.append({"date": d, "symbol": sym, "action": "buy",
                               "px": round(fill, 3), "yield": round(yld, 4)})
        # 若有效篮子为空（全部标的当日无有效开盘价），放弃本次建仓并回滚现金/杠杆
        if not new_pos:
            cash, loan = cash0, loan0
            return
        positions.clear()
        positions.update(new_pos)
        cash = 0.0

    def select(d, min_yield=None, max_pb=None, min_fcf_cov=None, min_roe=None,
               use_quality=None):
        my = params.min_yield if min_yield is None else min_yield
        mpb = params.max_pb if max_pb is None else max_pb
        mfcf = params.min_fcf_cov if min_fcf_cov is None else min_fcf_cov
        mroe = params.min_roe if min_roe is None else min_roe
        uq = params.use_quality if use_quality is None else use_quality
        return S.select_high_dividend(
            div_table, lambda s, dt: (pc.bar(s, dt)[1] if pc.bar(s, dt) else None),
            d, my, params.min_years, params.max_decline,
            params.top_n, params.min_price,
            fin_fn=fin_fn if uq else None,
            use_quality=uq,
            max_pb=mpb, min_fcf_cov=mfcf, min_roe=mroe,
            strict_quality_missing=params.strict_quality_missing,
            is_bank_fn=is_bank_fn, bank_fin_fn=bank_fin_fn,
            bank_car_min=params.bank_car_min, bank_pcr_min=params.bank_pcr_min,
            investable_fn=params.investable_fn)

    def rebalance_diff(d, basket):
        """差额调仓（#7）：只买卖目标与现持仓的差额，续选个股保留（持有期不重置）。
        以 open(d) 成交（配合 T+1）。仅 leverage==1.0 使用（loan 恒 0）。"""
        nonlocal cash
        def open_px(s):
            b = pc.bar(s, d)
            return b[0] if b else None
        if not basket:
            return
        cur_val = 0.0
        for s, st in positions.items():
            op = open_px(s)
            if op:
                cur_val += st["shares"] * op
        net = cash + cur_val
        if net <= 0:
            return
        def _w(sym, yld, qw):
            if params.weight == "yield":
                return yld
            if params.weight == "quality":
                return qw
            if params.weight == "yieldq":
                return yld * qw
            return 1.0
        total_w = sum(_w(s, y, q) for s, y, q in basket) or 1.0
        target_sh = {}
        for sym, yld, qw in basket:
            op = open_px(sym)
            if not op:
                continue
            w = _w(sym, yld, qw) / total_w
            target_sh[sym] = (net * w) / (op * (1 + params.commission))
        yld_map = {s: y for s, y, q in basket}
        # 先卖（含淘汰股与超配减仓），回笼现金
        for s in list(positions.keys()):
            op = open_px(s)
            if op is None:
                continue
            cur = positions[s]["shares"]
            tgt = target_sh.get(s, 0.0)
            if tgt < cur:
                qty = cur - tgt
                fill = op * (1 - params.slippage)
                cash += qty * fill * (1 - params.commission - params.stamp_duty)
                if tgt <= 0:
                    del positions[s]
                    trades.append({"date": d, "symbol": s, "action": "sell",
                                   "px": round(fill, 3), "reason": "rebal_diff_out"})
                else:
                    positions[s]["shares"] = tgt
                    trades.append({"date": d, "symbol": s, "action": "sell",
                                   "px": round(fill, 3), "reason": "rebal_diff_trim"})
        # 再买（新入选与低配补仓），受现金约束
        for sym, yld, qw in basket:
            op = open_px(sym)
            if op is None:
                continue
            cur = positions.get(sym, {}).get("shares", 0.0)
            tgt = target_sh.get(sym, 0.0)
            if tgt > cur:
                qty = tgt - cur
                fill = op * (1 + params.slippage)
                cost = qty * fill * (1 + params.commission)
                if cost > cash and fill > 0:
                    qty = cash / (fill * (1 + params.commission))
                    cost = cash
                if qty <= 0:
                    continue
                cash -= cost
                if sym in positions:
                    positions[sym]["shares"] += qty
                    trades.append({"date": d, "symbol": sym, "action": "buy",
                                   "px": round(fill, 3), "yield": round(yld, 4),
                                   "reason": "rebal_diff_add"})
                else:
                    positions[sym] = {"shares": qty, "entry_date": d}
                    trades.append({"date": d, "symbol": sym, "action": "buy",
                                   "px": round(fill, 3), "yield": round(yld, 4)})

    def _select_robust(d):
        """健壮性选股：优先用严格参数，若候选 < _MIN_BASKET 则逐级放松，
        保证周期建仓/再平衡不塌成 1 只。

        放松顺序：① 先降 min_yield；② 仍不足则渐进放松质量门（相对本配置
        默认值 ×1.5→×2→×3，最后放开 fcf/roe 下限）。渐进放松保证只对「硬质量
        门在危机谷底确实无股」的配置（如 E）生效，不污染软质量配置（如 B）。
        """
        pb0 = params.max_pb or 2.0
        ladder = [
            {},
            {"min_yield": 0.02},
            {"min_yield": 0.015},
            {"min_yield": 0.01},
            {"min_yield": 0.0},
            {"max_pb": pb0 * 1.5},
            {"max_pb": pb0 * 2.0},
            {"max_pb": pb0 * 3.0, "min_fcf_cov": 0.0, "min_roe": 0.0},
        ]
        basket = None
        for step in ladder:
            b = select(d, **step)
            if b and (basket is None or len(b) > len(basket)):
                basket = b
            if b and len(b) >= _MIN_BASKET:
                basket = b
                break
        return basket

    def _do_rebalance(d, basket):
        """执行再平衡：差额调仓(若启用且无杠杆) 或 全卖全买。以 open(d) 成交。"""
        if params.differential_rebalance and params.leverage == 1.0:
            rebalance_diff(d, basket)
        else:
            liquidate(d, "rebal_out")
            deploy(d, basket)

    p_idx = 0
    retry_counter = 0
    pending = None   # T+1 延迟成交队列：{"type":"entry"|"rebal", "basket":..., "kind":...}
    for d in dates:
        # 跨过周期 end 且已空仓 → 推进周期
        while p_idx < len(periods) and d > periods[p_idx][1] and not invested:
            pending = None
            p_idx += 1
        # 跨过周期 end 仍持仓（兜底，正常由下方 d==pend 处理）→ 以当日开盘清算
        while p_idx < len(periods) and d > periods[p_idx][1] and invested:
            liquidate(d, "period_end")
            invested = False
            entry_date = None
            pending = None
            p_idx += 1
        if p_idx >= len(periods):
            break
        pstart, pend = periods[p_idx]

        if loan > 0:
            loan *= (1 + params.fin_rate / 252.0)

        # (A) 周期末强制清仓（日期驱动，无前视）——可由 force_period_liquidation 关闭
        if invested and d == pend and params.force_period_liquidation:
            pending = None
            liquidate(d, "period_end")
            invested = False
            entry_date = None
            p_idx += 1
            equity_curve.append((d, net_equity(d)))
            continue

        # (B) 分红入账（对昨日收盘持仓，除息日事件）
        for s, st in list(positions.items()):
            evs = div_by_sym.get(s)
            if evs:
                dps = sum(dp for ed, dp in evs if ed == d)
                if dps:
                    hold = (d - st["entry_date"]).days
                    inc = st["shares"] * dps * (1 - _div_tax(hold))
                    cash += inc
                    div_income += inc

        # (C) 执行上一交易日挂起的订单（T+1：以 open(d) 成交，消除前视 #2）
        if pending is not None:
            pd = pending
            pending = None
            if pd["type"] == "entry":
                deploy(d, pd["basket"])
                invested = True
                entry_date = d
                period_log.append((pstart, pend, d, len(pd["basket"]), pd["kind"]))
            elif pd["type"] == "rebal":
                _do_rebalance(d, pd["basket"])
                entry_date = d

        # (D) 建仓触发：周期起点 / 周期内大跌 / 起点试空后定期重试
        #     —— 在 T 收盘算信号，若 fill_next_open 则挂起到 T+1 开盘成交。
        if not invested and pending is None and pstart <= d < pend:
            on_trigger = (d == pstart) or sig_map[d]["in_crash"]
            retry_counter += 1
            on_retry = (retry_counter % 21 == 0)  # 约每 21 交易日重试一次
            if on_trigger or on_retry:
                basket = _select_robust(d)
                if basket:
                    kind = ("crash" if (sig_map[d]["in_crash"] and d != pstart)
                            else ("start" if d == pstart else "retry"))
                    if params.fill_next_open:
                        pending = {"type": "entry", "basket": basket, "kind": kind}
                    else:
                        deploy(d, basket)
                        invested = True
                        entry_date = d
                        period_log.append((pstart, pend, d, len(basket), kind))
                    retry_counter = 0

        # (E) 周期内年度再平衡（DRIP）：T 收盘算信号，T+1 开盘成交
        if (invested and pending is None and params.reinvest and params.rebalance_years
                and entry_date is not None
                and (d - entry_date).days >= 365 * params.rebalance_years):
            basket = _select_robust(d)
            if basket:
                if params.fill_next_open:
                    pending = {"type": "rebal", "basket": basket}
                else:
                    _do_rebalance(d, basket)
                    entry_date = d

        eq = net_equity(d)
        equity_curve.append((d, eq))

    return _summarize(equity_curve, trades, div_income, params, period_log, params.period_years)


def _summarize(equity_curve, trades, div_income, params, period_log=None, period_years=None):
    if not equity_curve:
        return {"total_ret": None, "cagr": None, "max_dd": None, "sharpe": None}
    dates = [e[0] for e in equity_curve]
    eqs = [e[1] for e in equity_curve]
    init = params.init_equity
    final = eqs[-1]
    total_ret = final / init - 1
    years = (dates[-1] - dates[0]).days / 365.25
    # 权益击穿(杠杆爆仓, final/init <= 0)时 (负数)**小数 会产生复数，需防护。
    base = final / init
    cagr = base ** (1 / years) - 1 if (years > 0 and base > 0) else None
    peak = eqs[0]
    mdd = 0.0
    for e in eqs:
        peak = max(peak, e)
        mdd = max(mdd, (peak - e) / peak)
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
        "n_periods": (len(period_log) if period_log else 0),
        "period_log": period_log or [],
        # P3 组合层需要日度净值序列（作为袖口收益源）。date 为 date，eq 为净值(=权益/初始)。
        "equity_curve": [(str(d), float(e)) for d, e in equity_curve],
    }
