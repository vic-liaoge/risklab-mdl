"""项目级调用审计日志（``journal.jsonl``，append-only）。

★ 为什么需要它
----------------
v1 的「拍板全程留痕」（参数快照 + diff + 报告轮次）是合规场景的刚需，
v2 拆层后丢了（manifest 只有阶段 done + runs[]，没有参数级历史）。
agent 会话记录不可控（客户端可能裁剪/轮转），所以审计要落在**项目目录里**，
由服务端自己写。

★ 记录什么、不记录什么
----------------------
- 只记**实质变更类**调用（project_init / dataset_load / preprocess_apply /
  dataset_split / dataset_profile / feature_analyze / feature_prescreen / feature_refine / model_train / model_tune /
  model_evaluate / model_confirm / report_build / model_document / model_score /
  model_scorecard）；
- 只读查询（run_list / run_compare / model_catalog / dataset_columns /
  feature_charts / preprocess_check / server_probe）**不记**——避免噪音；
- 每行：``{ts, tool, args_digest, result, run_id?, artifact_paths?}``；
  ``args_digest`` 是入参的 SHA256 前 16 位（入参可能含数据路径等敏感信息，落盘只留摘要）；
- append-only：只追加、从不重写；写失败不阻断业务（降级为 warnings）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .artifacts.manifest import now_iso
from .platform.fs import file_lock
from .artifacts.layout import resolve_project

__all__ = [
    "JOURNAL_FILENAME",
    "RECORDED_TOOLS",
    "journal_path",
    "record_call",
    "read_journal",
]

#: 日志文件名（项目根下，append-only JSONL）。
JOURNAL_FILENAME = "journal.jsonl"

#: 需要记审计的「实质变更类」工具（其余工具只读，不记）。
RECORDED_TOOLS: frozenset[str] = frozenset(
    {
        "project_init",
        "dataset_load",
        "dataset_profile",
        "feature_analyze",
        "preprocess_apply",
        "dataset_split",
        "feature_prescreen",
        "feature_refine",
        "model_train",
        "model_tune",
        "model_evaluate",
        "model_confirm",
        "report_build",
        "model_document",
        "model_score",
        "model_scorecard",
    }
)


def journal_path(project_dir) -> Path:
    """日志文件路径（``<project_dir>/journal.jsonl``）。"""
    return resolve_project(str(project_dir)).project_dir / JOURNAL_FILENAME


def _args_digest(args: Mapping[str, Any]) -> str:
    """入参摘要（SHA256 前 16 位）：审计要能回答「同一工具用了不同参数」，
    但入参原文（含数据路径）不落盘。"""
    try:
        payload = json.dumps(
            {str(k): v for k, v in args.items()}, sort_keys=True, default=str
        )
    except (TypeError, ValueError):
        payload = repr(args)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def record_call(
    project_dir,
    *,
    tool: str,
    args: Optional[Mapping[str, Any]] = None,
    result: str = "ok",
    run_id: Optional[str] = None,
    artifact_paths: Optional[Iterable[str]] = None,
) -> Optional[Path]:
    """追加一行审计记录；只读工具/未知工具返回 None（不记）。

    写失败（目录不可写等）不抛异常——审计是旁路，不能阻断业务，
    由调用方把降级信息放进自己的 warnings。
    """
    if tool not in RECORDED_TOOLS:
        return None
    try:
        path = journal_path(project_dir)
        entry = {
            "ts": _now_iso(),
            "tool": str(tool),
            "args_digest": _args_digest(dict(args or {})),
            "result": str(result),
            "run_id": run_id,
            "artifact_paths": [str(p) for p in (artifact_paths or [])],
        }
        with file_lock(path.with_suffix(".lock"), timeout=5):
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return path
    except Exception:  # noqa: BLE001 - 审计失败必须可见但不得阻断
        return None


def read_journal(project_dir, *, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """读审计日志（按时间顺序；损坏的行跳过并计数到 warnings 由调用方处理）。"""
    path = journal_path(project_dir)
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(entry, dict):
                    out.append(entry)
        if limit is not None:
            out = out[-int(limit):]
    except OSError:
        return []
    return out


def _now_iso() -> str:
    return now_iso()
