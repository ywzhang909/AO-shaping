"""持续整形的硬件事务：在「实测闭环动态整形」页的 :class:`HardwareBench` 上补「会话状态读取」。

为什么单独一层
--------------
:class:`~ao_shaping.gui.slm.closed_loop_bench.HardwareBench` 已经覆盖了
「SLM 下发 → 稳定 → 丢过渡帧 → 取新帧」以及打开/关闭的时序契约，该页依赖它，
**不改其源码**。持续整形多出来的一件事是：每路径点、每次保持采样都要记录 SLM
驱动板/选板温度与状态（历史三次采集都没记，见契约 §1）。

这里只加读，不加写：

* 温度走驱动公有 ``temperature`` 属性（``SLM_Ctrl_ReadT`` 的封装）；
* 设备状态没有公有读码接口，按契约用驱动内 ``_check_status()`` 探测，
  **不新增也不修改驱动 API**，只把异常文本记下来；
* 设备未打开时返回 ``{"status": "closed"}``，绝不为了读状态去开设备。

线程约定与 :class:`HardwareBench` 相同：所有方法都在同一个 worker 线程里调用。
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.gui.slm.closed_loop_bench import HardwareBench

__all__ = ["SessionHardwareBench"]


class SessionHardwareBench(HardwareBench):
    """带 SLM 温度/状态读取的 :class:`HardwareBench`。"""

    def read_slm_state(self) -> dict[str, Any]:
        """读一次 SLM 温度与状态，永不抛异常（异常写进 ``error``/``status``）。

        返回 ``{"read_utc", "temperature_c", "status", "error"}``：
        ``status`` 取 ``ok`` / ``error`` / ``closed`` / ``unavailable``；
        ``temperature_c`` 是 ``[驱动板, 选板]`` 摄氏度列表，读不到为 ``None``。
        """
        state: dict[str, Any] = {
            "read_utc": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "temperature_c": None,
            "status": "closed",
            "error": None,
        }
        slm = self._slm
        if slm is None:
            return state

        state["status"] = "unavailable"
        # 驱动的 ``temperature`` 是属性：读失败会在 getattr 处抛，不能在它外面包。
        try:
            temperature = getattr(slm, "temperature", None)
        except Exception as exc:  # 读温失败只记录，不移动设备状态
            state["error"] = f"temperature read failed: {exc}"
            logger.warning(f"SLM 温度读取失败：{exc}")
            temperature = None
        else:
            if temperature is None:
                state["error"] = "driver exposes no temperature property"
            else:
                try:
                    state["temperature_c"] = _as_temperature_list(temperature)
                except (TypeError, ValueError) as exc:
                    state["error"] = f"temperature read failed: {exc}"
                    logger.warning(f"SLM 温度读数不可解析：{exc}")

        probe = getattr(slm, "_check_status", None)
        if not callable(probe):
            # 仿真面板/测试替身没有 SDK 状态探针：如实标 unavailable，不假装 ok。
            state["status"] = "unavailable"
            state["error"] = state["error"] or "driver exposes no _check_status probe"
            return state
        try:
            ok = bool(probe())
        except Exception as exc:  # policy: 厂商 SDK 探针抛错不可枚举，面板标 error 即可
            state["status"] = "error"
            state["error"] = str(exc) or type(exc).__name__
            return state
        if ok:
            state["status"] = "ok"
        else:
            state["status"] = "error"
            state["error"] = state["error"] or "SLM_Ctrl_ReadSU reported a non-ok status"
        return state


def _as_temperature_list(value: Any) -> list[float] | None:
    """把驱动的温度读数（对或单值）收敛成有限浮点列表。"""
    if value is None:
        return None
    if isinstance(value, (int, float, np.floating, np.integer)):
        items: list[Any] = [value]
    elif isinstance(value, (list, tuple, np.ndarray)):
        items = list(value)
    else:
        raise TypeError(f"unsupported temperature payload {type(value)!r}")
    numbers = [float(item) for item in items]
    if not numbers:
        return None
    if not all(np.isfinite(number) for number in numbers):
        raise ValueError(f"non-finite temperature reading {numbers!r}")
    return numbers
