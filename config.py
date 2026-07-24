"""
SEPA A股回测 · 全局配置与「本地化假设」参数
============================================
重要约定（来自知识库三层标注）：凡 A 股适配参数，回测前一律视为
「本地化假设」(LOCAL_HYPOTHESIS)，NOT Minervini 原版铁律。
回测通过并过样本外后才可升为「回测正式规则」(FORMAL_RULE)。

优先级层（来自 sepa-backtest-checklist.md）：P0 → P1 → P2 → P3
"""
from dataclasses import dataclass, field


# ------- 样本区间（Phase 0 验证用近 4 年；真实 P0-1 回测需更长，见方案文档 D5）-------
SAMPLE_START = "2018-01-01"
SAMPLE_END = "2026-07-17"

# 验证用单只标的（当前处于 Stage2，主板 10% 涨跌停，便于与富途截图人工比对）
VALIDATE_SYMBOL = "sh600900"   # 长江电力
VALIDATE_NAME = "长江电力"

# 交易日历参考指数（用于停牌识别：个股缺一个市场交易日即视为停牌）
CALENDAR_INDEX = "sh000001"    # 上证指数


@dataclass
class Params:
    # ===== P0-1 趋势质量闸门（合并 Stage2 + 趋势模板）=====
    ema_periods: tuple = (10, 20, 50, 120)            # A股本地化：EMA组合，原版用 50/150/200 日均线
    # ema120_slope_window: 【已标定/CALIBRATED】原待标定(20/30/60)。
    #   P0-1 walk-forward+Purged CV(115只宽基宇宙, 2004-2026)结论：window=60 在
    #   IC(+0.025, 优于20/30的负值) 与 下行风险削减(+2.9%, 优于20/30的+2.4%) 上均更优；
    #   闸门价值在风控(削减未来60日-10%失败率约2.5pct)，而非预测收益(sep≈-0.7%略负，符合"过滤器"定位)。
    ema120_slope_window: int = 60
    ema120_slope_down_thresh: float = -2.0             # EMA120 斜率% 低于此值判「明显向下」；标定显示阈值不敏感，保留-2.0
    rs_lookbacks: tuple = (20, 60, 120, 250)          # RS 多周期收益
    rs_min: float = 70.0                              # RS 分位阈值(待标定；Minervini 用 RS>=70/80+)
    week52_low_off: float = 25.0                      # 距52周低 >= 25%（脱离底部）
    week52_high_off: float = 25.0                     # 距52周高 <= 25%（接近新高）

    # ===== P0-3 VCP =====
    vcp_min_contractions: int = 2                     # 识别口径 2-4；评分口径 2-3
    vcp_max_contractions: int = 4
    # vcp_last_tightness: 【P0-3 标定+代理失效】简单"末次振幅/基底振幅"紧度代理在 OOS 中
    #   严格(0.5/0.7)反而差于宽松(0.9)→代理没抓到 VCP 真紧度。真实边缘来自"新高突破+放量"。
    #   暂取 0.9（宽松、基本不绑定），仅作结构紧度的弱占位。
    #   **Task 2 结论(2026-07-18)：收缩计数(11维)VCP 已被标定，结果「未增边缘」**
    #     —— 在突破之上再叠加「更低的更高的高点+更高低点」收缩线圈，OOS 增量 edge 均 ≤0
    #     （base40/60/90 增量 -9%/-10%/-12%，且 n=11~17 远低于 MIN_N=20 不稳），
    #     故**不升 VCP 收缩正式规则**。可声称的边缘仅限「突破形态(新高+放量)」，见 P0-3/L3。
    vcp_last_tightness: float = 0.9
    vcp_contraction_adopted: bool = False              # Task 2 标定：收缩计数未增边缘，不采用为 Alpha 过滤器
    vcp_base_min_days: int = 40                       # 基底最小交易日；P0-3 OOS 显示 40 与 90 均优、60 中庸，取 40(信号更多)
    # vcp_breakout_vol_mult: 【P0-3 标定/CALIBRATED-初步】突破放量倍数。OOS 网格 1.3(弱)/1.8(最优)/2.5(过严转负)，
    #   取 1.8。配合"收盘站上 pivot(近 base 日最高价,排除最近5日) *1.001"。L3 回测(2026-07-18)已确认扣成本仍为正。
    vcp_breakout_vol_mult: float = 1.8
    # VCP 基底结构有效性（非网格固定约束，本地化假设）
    vcp_base_range_min: float = 0.10                  # 基底振幅 >= 10%（真调整，非横盘噪音）
    vcp_base_range_max: float = 0.60                  # 基底振幅 <= 60%（非失控暴跌）
    vcp_pivot_buffer: float = 1.001                   # 收盘 > pivot * 1.001 判定突破

    # ===== P0-4 个股派发日（统一标记规则，v3）=====
    dist_drop_thresh: float = -2.0                    # 收盘 <= -2%
    dist_vol_ratio: float = 1.0                       # 量 > 前一日
    dist_strong_vol_mult: float = 1.5                 # 量 >= 1.5 × 50日均量
    dist_close_pos_max: float = 0.35                  # 收盘位置 <= 0.35（强派发）
    dist_lookback: int = 10                           # 突破前观察窗口(交易日)
    # dist_suppress_thresh: 【P0-4 已标定/CALIBRATED】引擎在 dist_days_in_10>=此值时软性抑制入场。
    #   P0-4 walk-forward OOS(2026-07-18)标定：k=4 时 低派发组 fwd60=+3.93% vs 高派发组 +0.12%，
    #   抑制价值 +3.81%，且高低组样本均充足(916/46)；k=5/6 价值更高但高组 n<20 不稳。
    #   结论：k=4 为最优稳定阈值，与引擎原硬编码一致 → 升为正式规则(软性抑制，非硬封顶)。
    dist_suppress_thresh: int = 4

    # ===== P0-2 质量闸门（基本面，东方财富免费源）=====
    # 状态：【数据源已解锁 / 标定未通过 → 不升正式规则】数据源 = 东方财富
    #   RPT_F10_FINANCE_MAINFINADATA（免 token、不限流，2026-07-18 实测覆盖 99% 交易日，
    #   单表含 EPS同比/营收同比/ROE/净利率/负债权益 + 公告日→point-in-time 防前视）。
    # ⚠️ 标定结论（2026-07-18）：这 5 项 MINERVINI 基本面检查在 A 股宇宙【未增 edge】——
    #   宽松门(min_pass=3)质量子集 fwd60 反低于基础信号(edge -1.4%~-1.8% 全档一致，即"优质高价/
    #   成长陷阱"反向)；严格门(min_pass=4)edge 转正(+0.2~0.86%)但砍掉 83% 信号且下行无改善
    #   (29.x% vs 29.4%)。下行全程无改善 → 质量门非风控过滤器。故【不升正式规则】，
    #   核心 entry_signal 维持 quality_pass 直通(True)。若需基本面层，应换 A 股有效指标
    #   （如盈利加速度 QoQ、质量-RS 复合排名），属 P2/P3 研究项。
    #   以下为「A股本地化假设」占位（非正式规则）：eps/sales 放松、roe 大幅下调、评分门≥3。
    qg_eps_growth_yoy: float = 0.15                 # 年度 EPS 同比增长 >= 15%（原 20%，A股本地化放松）
    qg_sales_growth_yoy: float = 0.10                # 营收同比增长 >= 10%（原 15%，A股本地化放松）
    qg_roe_min: float = 0.10                         # ROE >= 10%（原 15%，A股质量股多 8-12% → 标定重点）
    qg_margin_min: float = 0.10                      # 净利润率 >= 10%
    qg_debt_to_equity_max: float = 1.0               # 资产负债率 <= 100%（即 负债/权益 <= 1.0）
    qg_institution_up: bool = True                   # 机构持股环比上升（当前基本面表未含，待接入后激活）
    qg_require_all: bool = False                     # True=全满足才过；False=按 qg_min_pass 评分通过
    qg_min_pass: int = 3                            # 评分门：通过检查数 >= 此值即通过（5项中≥3）

    # ===== P1 风控（手册默认，回测后标定）=====
    stop_loss: float = -0.07                          # 硬止损 -7~8%
    time_stop_days: int = 5                           # 时间止损：N 日未涨
    time_stop_min_move: float = 0.02                  # 时间止损阈值 +2%
    take_profit_partial: float = 0.20                 # 盈利 20% 卖 1/3~1/2
    risk_per_trade: float = 0.015                     # 单笔最大亏损总仓 1.5%
    max_position: float = 0.20                        # 单笔仓位上限 20%
    # —— 离场标定（item②+④，2026-07-19 全样本扫描候选）——
    trail_stop_pct: float = 0.15                     # 移动止损: 止损上移=持仓最高收×(1-pct)（让利奔跑，payoff 1.13→1.65）
    stop_mode: str = "pivot"                         # 止损模式: "pivot"=枢轴下方缓冲(更紧，替代固定-7%，放大盈利股数)
    pivot_stop_buffer: float = 0.02                   # pivot 模式缓冲: 止损=pivot×(1-此值)
    # —— 保本止损(Break-even stop, Minervini 原意) ——
    # 价格先涨到 entry*(1+be_activate_pct) 即把止损抬到 entry*(1+be_stop_buffer)，
    # 让"冲高回落"的假突破从 -3%~-7% 枢轴止损变成小赚/保本离场，直接提胜率。
    # be_stop_buffer 取 +0.5% 以覆盖往返成本(佣金+印花税+滑点≈0.4%)，故归为真实小赢。
    use_breakeven: bool = True                        # 启用保本止损
    be_activate_pct: float = 0.05                     # 涨超 +5% 激活保本(扫描甜点: 0.05 胜率48%/收益+3.81%，早于0.03/0.04会砍赢家致亏)
    be_stop_buffer: float = 0.005                     # 保本止损 = entry×(1+0.5%)，覆盖往返成本≈真实小赢
    # —— C 离场优化(让赢家奔跑, 2026-07-19) ——
    # ema50_break 原为"收盘破EMA50即全平"，过于敏感会切掉大赢家(出现+104%/+28%但avg_win仅+7.6%)。
    # 加缓冲: 收盘破 EMA50×(1-buffer) 才平，让赢家耐受正常回踩。
    ema50_break_buffer: float = 0.0                   # EMA50 破位缓冲(0=原行为; 扫描 0.02/0.05/0.08)
    # —— Pyramiding 盈利加仓(Minervini 核心: 趋势确认即加, 放大赢家) ——
    # 当前引擎一只标的一次建仓, 无加仓。pyramiding 在收盘确认涨超 trigger 即加仓,
    # 混合成本+抬止损到加仓点下方, 受 max_position 上限约束。
    use_pyramid: bool = True
    pyramid_trigger: float = 0.03                     # 涨超 +3% 触发首次加仓
    pyramid_max_adds: int = 2                         # 最多加仓次数
    pyramid_size_ratio: float = 0.5                   # 每次加仓 = 初始风险的 0.5 倍
    # —— P2 基本面层（item③，2026-07-19 标定通过）——
    use_earnings_accel: bool = True                   # 盈利加速度选股层: entry & eps_accel>0（东方财富源，point-in-time）
    #   仅加速度(eps_accel>0) 即把组合从 -5.5%(仅突破) 翻正到 +3.2%、回撤21%→14%、盈亏比 2.06；
    #   叠加「绝对正增长」反而过度过滤致亏 → 取「仅加速度」。

    # ===== 成本（A股）=====
    commission: float = 0.00025                       # 佣金 万2.5（双边）
    stamp_duty: float = 0.0005                        # 印花税 0.05%（仅卖出）
    slippage_base: float = 0.001                      # 基础滑点（非涨跌停）
    slippage_limit: float = 0.0                       # 涨跌停无法成交时的缺口滑点（按次日缺口估算）


PARAMS = Params()


def board_limit_pct(board: str) -> float:
    """涨跌停阈值（用于历史 limit 判定，基于前收）"""
    return {"10pct": 0.095, "20pct": 0.195, "30pct": 0.295}.get(board, 0.095)
