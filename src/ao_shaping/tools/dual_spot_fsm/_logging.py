"""日志配置辅助：``DUAL_SPOT_FSM_LOG_LEVEL`` 约定（默认 ``INFO``）。

只应在入口（``__main__``）调用 :func:`configure_logging`：它会 ``logger.remove()``
并重建一个 stderr sink，因此**不得**在库模块导入期或设备总线线程里调用。
库与 GUI 模块只使用 ``from loguru import logger`` 打日志，不修改全局 sink。
"""

from __future__ import annotations

import os
import sys

from loguru import logger

#: 日志级别环境变量名。
ENV_VAR = "DUAL_SPOT_FSM_LOG_LEVEL"

#: 环境变量缺失或非法时使用的级别。
DEFAULT_LEVEL = "INFO"

_KNOWN_LEVELS = ("TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL")


def resolve_level(level: str | None = None) -> str:
    """解析日志级别：``level`` 优先，其次环境变量，非法值回退 ``INFO``。

    Args:
        level: 显式级别（大小写不敏感）；``None`` 时读 :data:`ENV_VAR`。

    Returns:
        合法的 loguru 级别名（大写）。
    """
    raw = level if level is not None else os.environ.get(ENV_VAR, DEFAULT_LEVEL)
    candidate = str(raw).strip().upper()
    if candidate in _KNOWN_LEVELS:
        return candidate
    print(
        f"非法 {ENV_VAR}={raw!r}，回退 {DEFAULT_LEVEL}",
        file=sys.stderr,
    )
    return DEFAULT_LEVEL


def configure_logging(level: str | None = None) -> str:
    """重建 stderr sink（仅入口调用），返回最终生效的级别。

    ``backtrace=True`` 让异常分支的 traceback 展开到 loguru 调用帧之外，
    便于定位「完整异常」；``diagnose=False`` 避免把局部变量值打进日志。
    """
    resolved = resolve_level(level)
    logger.remove()
    logger.add(
        sys.stderr,
        level=resolved,
        backtrace=True,
        diagnose=False,
        enqueue=False,
    )
    logger.debug(
        "dual_spot_fsm 日志级别={}（由 {} 配置）",
        resolved,
        ENV_VAR,
    )
    return resolved
