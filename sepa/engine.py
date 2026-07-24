"""
SEPA A股回测 · 引擎层（L3）
==========================
事件驱动 / 日频。强制建模 A 股 4 大机制（否则回测严重失真）：
  1. T+1    ：信号在 t 日收盘确认 → 于 t+1 开盘进场；当日不卖。
  2. 涨跌停 ：突破日涨停买不进(顺延跳过)；止损日跌停卖不出(次日缺口了结，计真实滑点)。
  3. 停牌   ：持仓期间停牌 → 冻结，复牌首 bar 按缺口价处理。
  4. 复权一致：信号/RS/Stage 在前复权序列算；成交与止损用真实价；P&L 用复权因子对齐。
             （Phase 0 用 Sina 原始价，未做复权对齐；含权标的需补 adj_factor，见方案文档 §4.4）

成本：佣金(万2.5 双边) + 印花税(0.05% 仅卖) + 滑点(涨跌停按缺口估算)。
仓位：风险预算定仓 = 允许亏损 / (买价-止损价)，上限单笔 20%。
"""
from config import PARAMS as P


def _safe(v, default=0.0):
    return v if v is not None else default


def run_single(df, init_equity=1_000_000.0, params=P, signal_col="entry_signal"):
    """单标的回测。df 需含: date,open,high,low,close,volume,is_limit_up,is_limit_down,
    is_suspended?,ema50,stage2_hard_pass,vcp_breakout,dist_days_in_10,entry_signal。

    signal_col: 入场信号列。默认 entry_signal(=闸门&VCP突破)；基准可用 stage2_hard_pass(仅闸门)。
    成本建模：佣金万2.5(双边)+印花税0.05%(仅卖)+滑点(slippage_base，买卖各计)。
    """
    rows = df.to_dicts()
    slip = params.slippage_base
    cash = init_equity
    eq = init_equity
    pos = 0.0
    entry = 0.0
    stop = 0.0
    entry_idx = -1
    partial_done = False
    want_entry = False
    pending_exit = None  # (reason,) 待跌停解除后了结

    trades = []
    equity_curve = []

    for i, r in enumerate(rows):
        o, h, l, c = _safe(r["open"]), _safe(r["high"]), _safe(r["low"]), _safe(r["close"])
        lu = bool(r.get("is_limit_up") or False)
        ld = bool(r.get("is_limit_down") or False)
        susp = bool(r.get("is_suspended") or False)
        d = r["date"]
        ema50 = _safe(r.get("ema50"))

        # ---- (1) 持仓退出 ----
        if pos > 0:
            exit_price = None
            reason = None
            if pending_exit is not None:
                # 跌停未成交，等待；解除后次日开盘了结
                if not ld:
                    exit_price = o
                    reason = pending_exit
                    pending_exit = None
            else:
                if l <= stop:
                    exit_price, reason = stop, "stop"
                elif ema50 > 0 and c < ema50:
                    exit_price, reason = c, "ema50_break"
                elif (i - entry_idx) >= params.time_stop_days and c < entry * (1 + params.time_stop_min_move):
                    exit_price, reason = c, "time_stop"

            # 盈利 20% 卖半 + 止损移成本
            if pos > 0 and not partial_done and c >= entry * (1 + params.take_profit_partial):
                sell = pos / 2
                cash += sell * c * (1 - params.commission - params.stamp_duty - slip)
                pos -= sell
                partial_done = True
                stop = entry

            if exit_price is not None:
                if ld:
                    pending_exit = reason  # 跌停卖不出，顺延
                else:
                    proceeds = pos * exit_price * (1 - params.commission - params.stamp_duty - slip)
                    cash += proceeds
                    trades.append({
                        "entry_date": rows[entry_idx]["date"], "entry": round(entry, 3),
                        "exit_date": d, "exit": round(exit_price, 3),
                        "ret": round((exit_price - entry) / entry, 4),
                        "reason": reason,
                    })
                    pos = 0.0
                    entry = 0.0
                    stop = 0.0
                    partial_done = False
                    want_entry = False

        # ---- (2) 前一日信号 → 本日开盘进场(T+1) ----
        if want_entry and pos == 0 and not susp:
            if lu:
                want_entry = False  # 涨停买不进，放弃该信号
            else:
                fill = o * (1 + slip)  # 买入滑点
                risk_amt = eq * params.risk_per_trade
                stop = fill * (1 + params.stop_loss)
                qty = risk_amt / (fill - stop) if (fill - stop) > 0 else 0.0
                maxq = (eq * params.max_position) / fill if fill > 0 else 0.0
                qty = min(qty, maxq)
                cost = qty * fill * (1 + params.commission)
                if cost > cash:
                    qty = cash / (fill * (1 + params.commission))
                if qty > 0:
                    cash -= qty * fill * (1 + params.commission)
                    pos = qty
                    entry = fill
                    entry_idx = i
                    partial_done = False
                want_entry = False

        # ---- (3) 生成本日信号(供下一 bar 进场) ----
        if pos == 0 and not susp:
            sig = bool(r.get(signal_col))
            if sig and (_safe(r.get("dist_days_in_10")) >= params.dist_suppress_thresh):
                sig = False  # 派发日过多软性抑制（P0-4 标定阈值）
            want_entry = sig

        eq = cash + pos * c
        equity_curve.append((d, eq))

    return trades, equity_curve


# ---------------- 评估指标 ----------------
def summarize(trades, equity_curve, init_equity=1_000_000.0):
    if not trades:
        return {"n_trades": 0, "win_rate": None, "payoff": None, "total_ret": None,
                "max_dd": None}
    wins = [t for t in trades if t["ret"] > 0]
    losses = [t for t in trades if t["ret"] <= 0]
    wr = len(wins) / len(trades)
    avg_w = sum(t["ret"] for t in wins) / len(wins) if wins else 0
    avg_l = sum(t["ret"] for t in losses) / len(losses) if losses else 0
    payoff = (avg_w / abs(avg_l)) if avg_l != 0 else float("inf")
    # 最大回撤
    eqs = [e for _, e in equity_curve]
    peak = eqs[0]
    mdd = 0.0
    for e in eqs:
        peak = max(peak, e)
        mdd = max(mdd, (peak - e) / peak)
    total_ret = (eqs[-1] / init_equity - 1)
    return {
        "n_trades": len(trades),
        "win_rate": round(wr, 3),
        "payoff": round(payoff, 3) if payoff != float("inf") else None,
        "avg_win": round(avg_w, 4),
        "avg_loss": round(avg_l, 4),
        "total_ret": round(total_ret, 4),
        "max_dd": round(mdd, 4),
    }


def summarize_portfolio(trades, equity_curve, init_equity, daily_n_pos):
    """组合层评估：在 summarize 基础上加资金利用率指标。"""
    s = summarize(trades, equity_curve, init_equity)
    if not daily_n_pos:
        s.update({"avg_concurrent": 0.0, "pct_invested": 0.0})
        return s
    avg_conc = sum(daily_n_pos) / len(daily_n_pos)
    pct_inv = sum(1 for n in daily_n_pos if n > 0) / len(daily_n_pos)
    s.update({"avg_concurrent": round(avg_conc, 2),
              "pct_invested": round(pct_inv, 3)})
    return s


def run_portfolio(panel, init_equity=1_000_000.0, params=P, signal_col="entry_signal",
                  max_positions=10, sizing="risk", use_trail=False,
                  portfolio_dd_limit=None, dd_halt_resume=0.5, dd_halt_scale=0.5,
                  exposure_col=None):
    """共享资金池的组合回测（解决 L3 单账户等权平均导致的「绝对收益≈0」失真）。

    与 run_single 同套 A 股机制（T+1 / 涨跌停 / 停牌 / 成本+滑点），但：
      - 单一资金池：cash + Σ(持仓×收盘) = 组合权益；不再独立子账户平均。
      - 并发建仓：同一日多个标的触发信号可同时入场，受 max_positions 上限约束。
      - 风险定仓：单笔风险 = 组合权益×risk_per_trade，止损位 = 买价×(1+stop_loss)，
        上限 max_position×权益；size 用上一日权益（保守）。
      - 可选移动止损 use_trail：止损上移 = max(止损, 持仓以来最高收×(1-trail_stop_pct))。
    返回 (trades, equity_curve, daily_n_pos)。
    """
    slip = params.slippage_base
    # 按日期索引行；date_rank 用于时间止损的天数计算
    by_date: dict = {}
    for r in panel.to_dicts():
        by_date.setdefault(r["date"], []).append(r)
    dates = sorted(by_date.keys())
    date_rank = {d: i for i, d in enumerate(dates)}

    cash = init_equity
    equity = init_equity
    positions: dict = {}          # sym -> state
    pending_entry = set()         # 昨日信号触发的待建仓标的（T+1 今日开盘进场）
    equity_curve = []
    trades = []
    daily_n_pos = []
    peak_equity = init_equity
    halted = False

    for d in dates:
        rows = by_date[d]
        rowmap = {r["symbol"]: r for r in rows}

        # ---- (0) 组合层风控：回撤熔断 + 指数择时暴露系数 ----
        # 回撤熔断：组合自 peak 回撤超 portfolio_dd_limit 即暂停新仓 + 减半已有仓位，
        # 回落到 peak×(1-limit*dd_halt_resume) 解除。None=禁用。
        dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0
        block_new = False
        if portfolio_dd_limit is not None:
            if not halted and dd > portfolio_dd_limit:
                halted = True
                block_new = True
                # 首次触发: 减半已有仓位(按收盘, 不记 trade 避免统计失真), 并暂停新仓
                for sym, st in list(positions.items()):
                    rc = rowmap.get(sym, {}).get("close")
                    if rc is None:
                        continue
                    c = _safe(rc)
                    sell = st["qty"] * dd_halt_scale
                    if sell <= 0:
                        continue
                    cash += sell * c * (1 - params.commission - params.stamp_duty - slip)
                    st["qty"] -= sell
                    st["stop"] = max(st["stop"], st["entry"])
            elif halted and dd < portfolio_dd_limit * dd_halt_resume:
                halted = False
        # 指数择时暴露系数 → 当日有效 max_positions / risk_per_trade 乘子
        eff_max_positions = max_positions
        eff_risk = params.risk_per_trade
        if exposure_col is not None:
            evals = [r.get(exposure_col) for r in rows if r.get(exposure_col) is not None]
            expo = float(evals[0]) if evals else 1.0
            eff_max_positions = max(0, int(round(max_positions * expo)))
            eff_risk = params.risk_per_trade * expo
            if eff_max_positions == 0:  # 下跌档暴露=0：暂停新仓并逐步减仓
                block_new = True
                for sym, st in list(positions.items()):
                    rc = rowmap.get(sym, {}).get("close")
                    if rc is None:
                        continue
                    c = _safe(rc)
                    sell = st["qty"] * dd_halt_scale
                    if sell <= 0:
                        continue
                    cash += sell * c * (1 - params.commission - params.stamp_duty - slip)
                    st["qty"] -= sell
                    st["stop"] = max(st["stop"], st["entry"])

        # ---- (1) 持仓退出（T+1 当日买入的仓位跳过今日退出）----
        for sym, st in list(positions.items()):
            r = rowmap.get(sym)
            if r is None:
                continue
            if st["entry_date"] == d:
                continue
            o, h, l, c = _safe(r["open"]), _safe(r["high"]), _safe(r["low"]), _safe(r["close"])
            lu = bool(r.get("is_limit_up") or False)
            ld = bool(r.get("is_limit_down") or False)
            ema50 = _safe(r.get("ema50"))

            # 更新持仓以来最高收（移动止损用）
            if c > st["hi"]:
                st["hi"] = c
            if use_trail and params.trail_stop_pct > 0:
                trail_stop = st["hi"] * (1 - params.trail_stop_pct)
                if trail_stop > st["stop"]:
                    st["stop"] = trail_stop
            # 保本止损(Break-even): 价格先涨超 be_activate_pct 即把止损抬到
            # entry×(1+be_stop_buffer)，作为下限(不被 +20% 卖半的 stop=entry 拉低)。
            # 让"冲高回落"的假突破从 -3%~-7% 枢轴止损变成小赚离场 → 提胜率。
            if getattr(params, "use_breakeven", False) and c >= st["entry"] * (1 + params.be_activate_pct):
                be = st["entry"] * (1 + params.be_stop_buffer)
                if be > st["stop"]:
                    st["stop"] = be

            exit_price = None
            reason = None
            if st.get("pending_exit") is not None:
                if not ld:
                    exit_price, reason = o, st["pending_exit"]
                    st["pending_exit"] = None
            else:
                if l <= st["stop"]:
                    exit_price, reason = st["stop"], "stop"
                elif ema50 > 0 and c < ema50 * (1 - getattr(params, "ema50_break_buffer", 0.0)):
                    exit_price, reason = c, "ema50_break"
                else:
                    held = date_rank[d] - date_rank[st["entry_date"]]
                    if held >= params.time_stop_days and c < st["entry"] * (1 + params.time_stop_min_move):
                        exit_price, reason = c, "time_stop"

            # 盈利卖半 + 止损移成本(取 max 保留保本/移动止损更高的位)
            if not st.get("partial_done") and c >= st["entry"] * (1 + params.take_profit_partial):
                sell = st["qty"] / 2
                cash += sell * c * (1 - params.commission - params.stamp_duty - slip)
                st["qty"] -= sell
                st["partial_done"] = True
                st["stop"] = max(st["stop"], st["entry"])

            if exit_price is not None:
                if ld:
                    st["pending_exit"] = reason
                else:
                    proceeds = st["qty"] * exit_price * (1 - params.commission - params.stamp_duty - slip)
                    cash += proceeds
                    trades.append({
                        "symbol": sym, "entry_date": st["entry_date"], "entry": round(st["entry"], 3),
                        "exit_date": d, "exit": round(exit_price, 3),
                        "ret": round((exit_price - st["entry"]) / st["entry"], 4),
                        "reason": reason, "n_adds": st.get("n_adds", 0),
                    })
                    del positions[sym]

        # ---- (1.5) Pyramiding 盈利加仓(Minervini: 趋势确认即加, 放大赢家) ----
        # 跳过: 当日新建仓(T+1未确认)、待平仓、已达加仓上限、涨停加不进、熔断/下跌档。
        if not block_new and getattr(params, "use_pyramid", False):
            for sym, st in list(positions.items()):
                if st.get("n_adds", 0) >= params.pyramid_max_adds:
                    continue
                if st.get("pending_exit") is not None or st["entry_date"] == d:
                    continue
                r = rowmap.get(sym)
                if r is None:
                    continue
                c = _safe(r["close"])
                lu = bool(r.get("is_limit_up") or False)
                if lu or c < st["entry"] * (1 + params.pyramid_trigger):
                    continue
                fill = c * (1 + slip)
                risk_amt = equity * params.risk_per_trade * params.pyramid_size_ratio
                qty_add = risk_amt / (fill - st["stop"]) if (fill - st["stop"]) > 0 else 0.0
                # 整只标的持仓不超 max_position
                cur_notional = st["qty"] * fill
                max_notional = equity * params.max_position
                if cur_notional + qty_add * fill > max_notional:
                    qty_add = max(0.0, (max_notional - cur_notional) / fill)
                cost = qty_add * fill * (1 + params.commission)
                if cost > cash or qty_add <= 0:
                    continue
                cash -= cost
                old_qty = st["qty"]
                st["entry"] = (old_qty * st["entry"] + qty_add * fill) / (old_qty + qty_add)
                st["qty"] = old_qty + qty_add
                # 抬止损到加仓点下方(确认新高位, 保护加仓部分)
                new_stop = fill * (1 - params.pivot_stop_buffer)
                if new_stop > st["stop"]:
                    st["stop"] = new_stop
                st["n_adds"] = st.get("n_adds", 0) + 1

        # ---- (2) 昨日信号 → 今日开盘进场（T+1，受仓位上限约束）----
        for sym in list(pending_entry):
            pending_entry.discard(sym)
            if sym in positions or len(positions) >= eff_max_positions:
                continue
            r = rowmap.get(sym)
            if r is None:
                continue
            lu = bool(r.get("is_limit_up") or False)
            susp = bool(r.get("is_suspended") or False)
            if lu or susp:
                continue  # 涨停买不进 / 停牌 → 错过该信号
            o = _safe(r["open"])
            fill = o * (1 + slip)
            # 止损位：pivot 模式 = pivot 下方缓冲（Minervini：跌破枢轴即失效，更紧）；
            # pct 模式 = 入场价固定 -stop_loss。风险定仓下，紧止损→更大股数→放大盈利。
            pv = r.get("vcp_pivot")
            if params.stop_mode == "pivot" and pv is not None and pv > 0:
                stop = pv * (1 - params.pivot_stop_buffer)
                if stop >= fill:  # 兜底：pivot 已高于买价时退回固定止损
                    stop = fill * (1 + params.stop_loss)
            else:
                stop = fill * (1 + params.stop_loss)
            risk_amt = equity * eff_risk
            qty = risk_amt / (fill - stop) if (fill - stop) > 0 else 0.0
            maxq = (equity * params.max_position) / fill if fill > 0 else 0.0
            qty = min(qty, maxq)
            cost = qty * fill * (1 + params.commission)
            if cost > cash:
                qty = cash / (fill * (1 + params.commission))
            if qty > 0:
                cash -= qty * fill * (1 + params.commission)
                positions[sym] = {
                    "qty": qty, "entry": fill, "stop": stop, "entry_date": d,
                    "partial_done": False, "pending_exit": None, "hi": fill,
                    "n_adds": 0,
                }

        # ---- (3) 生成本日信号（供下一 bar 进场）----
        if not block_new:
            for r in rows:
                sym = r["symbol"]
                if sym in positions:
                    continue
                susp = bool(r.get("is_suspended") or False)
                if susp:
                    continue
                sig = bool(r.get(signal_col))
                if sig and (_safe(r.get("dist_days_in_10")) >= params.dist_suppress_thresh):
                    sig = False
                if sig:
                    pending_entry.add(sym)

        # ---- (4) 组合权益（用今日收盘标记）----
        eq = cash
        for sym, st in positions.items():
            rc = rowmap.get(sym, {}).get("close")
            eq += st["qty"] * (_safe(rc) if rc is not None else st["entry"])
        equity = eq
        peak_equity = max(peak_equity, equity)
        equity_curve.append((d, eq))
        daily_n_pos.append(len(positions))

    return trades, equity_curve, daily_n_pos
