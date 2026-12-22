"""离线入口的运行审计元数据：命令、退出码、Git 提交号与产物路径。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    """Return stripped git output, or None when git is unavailable."""
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001 - 审计字段缺失不应中断离线计算
        return None


def _display(path: str | Path) -> str:
    """Return a repository-relative POSIX path when the artifact is inside the repo."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def record(*artifacts: str | Path, exit_code: int = 0) -> dict[str, Any]:
    """Build the audit block embedded in every artifact written by a completed entry."""
    status = _git("status", "--porcelain")
    return {
        "device_free": True,
        "command": " ".join([sys.executable, *sys.argv]),
        "exit_code": int(exit_code),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "artifacts": [_display(path) for path in artifacts],
    }
