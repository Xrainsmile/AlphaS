"""跨策略复用的基础设施：统一全收益基准、复现性校验。"""
from .benchmark import (
    fetch_total_return_index, verify_tr_secids, benchmark_metrics,
    format_report, BenchmarkResult, repro_check, data_fingerprint,
    equity_to_returns, BENCHMARK_REGISTRY,
)
