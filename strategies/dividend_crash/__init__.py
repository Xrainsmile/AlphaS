"""股灾+高股息+吃股息+打新股+长期持有 策略模块（独立于 sepa/，不改动 SEPA）。

数据全部复用本项目东方财富源（sepa.data 的 kline/fetch 能力），新增：
  - 分红明细 RPT_SHAREBONUS_DET（每股分红 = PRETAX_BONUS_RMB/10）
  - 新股申购历史 stock_xgsglb_em（中签率/每中一签获利/顶格需配市值）
  - 指数 fqt=0（股灾回撤信号）
"""
