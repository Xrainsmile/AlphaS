"""
数据快照与代码版本管理（P0 基础设施，跨策略复用）。

解决「固定数据快照与缓存」+「记录代码 Git commit」两项复现性要求：

  - git_commit()      ：返回当前工作区 Git commit（短哈希 + 分支 + 是否脏），
                        回测结果因此可精确绑定到代码版本。
  - frame_fingerprint()：对 DataFrame 生成稳定内容指纹（parquet 字节哈希），
                        输入数据任一行变化都会改变指纹 → 快照可被审计。
  - run_manifest()    ：汇总 时间 / Git / Python / 库版本 / 参数 / 数据指纹 /
                        结果摘要，写 JSON 到 data_cache/run_manifests/。
                        每次回测落盘一份 manifest，配合 repro_test 形成
                        「数据版本 + 代码版本 + 参数 + 结果」完整追溯链。

所有函数离线可用（无网络依赖）；Git 不可用时优雅降级。
"""
from __future__ import annotations

import os
import io
import json
import hashlib
import subprocess
from datetime import datetime, timezone
from typing import Optional

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST_DIR = os.path.join(ROOT, "data_cache", "run_manifests")
os.makedirs(MANIFEST_DIR, exist_ok=True)


def git_commit() -> dict:
    """返回当前工作区 Git 信息。失败返回 {'available': False}。"""
    try:
        def _run(args):
            return subprocess.run(
                ["git", "-C", ROOT, *args],
                capture_output=True, text=True, timeout=10
            ).stdout.strip()
        commit = _run(["rev-parse", "--short", "HEAD"])
        branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
        dirty = _run(["status", "--porcelain"]) != ""
        return {
            "available": True,
            "commit": commit,
            "branch": branch,
            "dirty": dirty,
        }
    except Exception as e:
        return {"available": False, "error": str(e)}


def frame_fingerprint(df: pl.DataFrame) -> str:
    """对 DataFrame 生成稳定内容指纹（parquet 字节 SHA-256 前 16 位）。

    序列化写入内存再哈希，保证：相同内容 → 相同指纹；任一行/列变化 →
    不同指纹。用于把回测输入数据「快照」下来，写入 manifest 以便回溯。
    """
    buf = io.BytesIO()
    df.write_parquet(buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def lib_versions() -> dict:
    import sys
    out = {"python": sys.version.split()[0]}
    for mod in ("polars", "numpy", "pandas", "akshare", "scipy"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:
            out[mod] = "n/a"
    return out


def run_manifest(*, strategy: str, params: dict,
                 data_frames: dict[str, pl.DataFrame],
                 results: dict, extras: Optional[dict] = None) -> dict:
    """组装一次回测运行的完整追溯 manifest。

    data_frames : {名称: DataFrame}，逐个生成内容指纹（只取 shape/列/指纹，
                  不把整表塞进 JSON）。
    results     : 回测输出的标量摘要（start/end/cagr/...）。
    """
    fps = {}
    for name, df in data_frames.items():
        if isinstance(df, pl.DataFrame):
            fps[name] = {"rows": df.height, "cols": df.width,
                         "fingerprint": frame_fingerprint(df)}
        else:
            fps[name] = {"note": "not-a-frame"}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "strategy": strategy,
        "git": git_commit(),
        "libs": lib_versions(),
        "params": params,
        "data_fingerprints": fps,
        "results": {k: results.get(k) for k in (
            "start", "end", "total_ret", "cagr", "max_dd", "sharpe",
            "n_trades", "n_buys", "div_income")},
        "extras": extras or {},
    }


def write_manifest(manifest: dict, name: Optional[str] = None) -> str:
    """写 manifest 到 MANIFEST_DIR，返回路径。"""
    if name is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        g = manifest.get("git", {}).get("commit", "nogit")
        name = f"{manifest.get('strategy','run')}_{ts}_{g}.json"
    path = os.path.join(MANIFEST_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)
    return path


def emit(strategy: str, params: dict, data_frames: dict[str, pl.DataFrame],
         results: dict, extras: Optional[dict] = None,
         name: Optional[str] = None) -> str:
    """一站式：组装并写盘，返回 manifest 路径。"""
    m = run_manifest(strategy=strategy, params=params, data_frames=data_frames,
                     results=results, extras=extras)
    return write_manifest(m, name)
