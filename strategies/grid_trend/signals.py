"""网格工具：档位计算与可视化。"""
from __future__ import annotations


def grid_levels(center: float, spacing_pct: float, n_lines: int):
    """围绕中枢 center 生成上下各 n_lines 条网格线的价格序列（升序）。"""
    levels = []
    for k in range(-n_lines, n_lines + 1):
        levels.append(center * (1.0 + k * spacing_pct))
    return sorted(levels)


def bucket_of(price: float, center: float, spacing_pct: float) -> int:
    """价格相对中枢落在第几档（向下为负，向上为正，floor 取整）。"""
    import math
    return math.floor((price - center) / spacing_pct)
