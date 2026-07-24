# SEPA A股回测 · P0-4 派发日正式化 + P0-2 质量闸门推进

> 关联：`SEPA_A股回测_L3回测.md`（P0-4 已在引擎内以 dist_days_in_10>=4 软性抑制）、
> `scripts/p0_4_calibrate.py`、`data_cache/p0_4_calib.json`、`sepa/features.py:add_quality_gate`
> 日期：2026-07-18

## 1. P0-4 个股派发日 —— 正式化 ✅

### 1.1 标定（标签框架，fwd60，扩展窗口 OOS，115只宇宙）
在「闸门 & 结构 & 突破」信号集上，按入场时 `dist_days_in_10`（近 10 日派发日计数）阈值 k 分组：

| k | 低派发组 fwd60 | 高派发组 fwd60 | 抑制价值(低−高) | n_低 | n_高 |
|---|---|---|---|---|---|
| 2 | +3.28% | +4.66% | −1.38% | 637 | 326 |
| 3 | +3.91% | +2.70% | +1.21% | 831 | 131 |
| **4** | **+3.93%** | **+0.12%** | **+3.81%** | **916** | **46** |
| 5 | +3.86% | −2.39% | +6.25% | 945 | 17 |
| 6 | +3.79% | −5.68% | +9.47% | 957 | 5 |

### 1.2 结论
- **k=4 是最优稳定阈值**：低派发组 +3.93% vs 高派发组 +0.12%，抑制价值 +3.81%，且高低组样本均充足（916/46）。k=5/6 名义价值更高但高派发组 n<20 不稳。
- 单调性成立（k 越大，高派发组越差），验证了「派发日密集时入场，后续收益显著更差」的Market Wizard 经验。
- **决策：k=4 升为正式规则（软性抑制，非硬封顶）**。引擎 `run_single` 改用 `params.dist_suppress_thresh`（=4，已与标定一致），`config.dist_suppress_thresh` 标注 CALIBRATED。L3 回测重跑无回归（净 Edge 仍 +2.70%，OOS 3/3）。

## 2. P0-2 质量闸门 —— 推进（脚手架 + 标定计划，BLOCKED 待数据源）

### 2.1 现状
SEPA 质量门 = 基本面稳健（盈利/营收增长、ROE、利润率、低负债、机构增持、高 RS）。当前环境**无基本面数据源**（akshare 限流严重、Tushare 需 token），无法拉取财报，**故标定为 BLOCKED**。

### 2.2 已完成（可运行脚手架）
- `config.Params` 新增 P0-2 七项阈值（均为「本地化假设」占位）：`qg_eps_growth_yoy=20%`、`qg_sales_growth_yoy=15%`、`qg_roe_min=15%`、`qg_margin_min=10%`、`qg_debt_to_equity_max=100%`、`qg_institution_up`、`qg_require_all`(多数通过即可)。
- `features.add_quality_gate(df, fund=None)`：无数据时 `quality_pass=True`（直通，不改动信号）；传入 `fund={symbol:{...}}` 即激活，按阈值判定。
- `add_all` 已将 `& pl.col("quality_pass")` 并入 `entry_signal`，**一旦接入基本面即自动生效**，无需改引擎。

### 2.3 标定计划（数据源就绪后）
1. 取 115 只宇宙近 8 季财报（Tushare `f10`/盈利表/资产负债表）。
2. 计算截面分位，对七项指标做 walk-forward OOS：对比 `gate&vcp&quality` vs `gate&vcp` 的 fwd60/风险，验证质量门是否增量削减下行（SEPA 中质量门主要降失败率，预期类似 P0-1 的「风控滤网」而非收益预测器）。
3. 若 `require_all=False`（多数通过）已足够且不过度删信号，则升正式规则；否则调阈值或改为加权质量分。

### 2.4 风险/备注
- 质量门属「基本面滤网」，其价值在降低踩雷/下行（类似 P0-1 闸门定位），不应期待其贡献收益 Alpha。
- 财报时效性：A 股财报滞后，需用「信号时点可得的最新财报」，严防前视（标记财报发布日，信号仅用已发布数据）。

## 3. 当前 Phase 0 完成度

| 模块 | 状态 | 证据 |
|---|---|---|
| P0-1 趋势质量闸门 | ✅ CALIBRATED（风控滤网） | `SEPA_A股回测_P0-1标定.md` |
| P0-3 入场信号(突破形态) | ✅ CALIBRATED + L3 实盘验证 | `P0-3标定.md` / `L3回测.md`（edge 扣成本 +2.7% OOS 3/3）|
| P0-3b VCP 收缩计数 | ❌ 未增边缘，不升规则 | `P0-3b收缩计数.md` |
| P0-4 派发日 | ✅ CALIBRATED（k=4 软性抑制）| `p0_4_calib.json` |
| P0-2 质量闸门 | 🟡 脚手架就绪，标定 BLOCKED（待数据源）| `features.add_quality_gate` |
| L3 引擎 | ✅ 事件驱动（T+1/涨跌停/停牌/成本）| `sepa/engine.py` |

## 4. 复现
```bash
python scripts/p0_4_calibrate.py     # P0-4 标定 → data_cache/p0_4_calib.json
python scripts/l3_backtest.py        # L3 含 P0-4 正式化重跑 → data_cache/l3_backtest.json
# P0-2 标定待 Tushare/akshare 基本面接入后执行（脚本待补 scripts/p0_2_calibrate.py）
```
