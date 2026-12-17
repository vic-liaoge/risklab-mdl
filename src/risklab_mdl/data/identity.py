"""Byte identity for a source CSV; no source rows or paths are recorded."""
from __future__ import annotations

from hashlib import file_digest
from pathlib import Path
from typing import Any, Mapping

from ..platform.fs import PathNotReadable, PlatformError


class DatasetIdentityError(PlatformError):
    code = "dataset_identity_changed"


def source_sha256(path: str | Path) -> str:
    try:
        with Path(path).open("rb") as handle:
            return file_digest(handle, "sha256").hexdigest()
    except OSError as exc:
        raise PathNotReadable("无法读取 CSV 内容以核对数据身份", hint="请确认原始 CSV 存在并可读取") from exc


def check_source_identity(project: Mapping[str, Any], path: str | Path) -> str:
    current = source_sha256(path)
    expected = project.get("source_sha256")
    if expected is not None and current != expected:
        raise DatasetIdentityError(
            "原路径的 CSV 内容已变化，不能沿用旧模型、划分或结论。"
            "请将新版另存为不同文件名后建立新项目；旧证据不会覆盖。",
            hint="恢复原始 CSV 可继续旧项目；新版 CSV 请使用不同文件名。",
        )
    return current
