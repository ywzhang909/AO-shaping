"""``Santec.set_trigger_output`` 的离线单元测试 (不依赖硬件)。

用 fake SDK 替换 ``slm._slm``, 经 ``object.__new__`` 构造实例绕过真实 SDK 导入,
因此本文件在没有任何 Santec DLL / 设备的环境下也能运行。
"""

from __future__ import annotations

from typing import Any

import pytest

from ao_shaping.drivers.slm.santec.constants import SLM_OK
from ao_shaping.drivers.slm.santec.driver import Santec, SantecError

_WRITE_TM = "SLM_Ctrl_WriteTM"


class FakeSDK:
    """记录所有 SDK 调用的假 SDK, 仅 ``WriteTM`` 返回可配置状态。"""

    def __init__(self, write_tm_status: int = SLM_OK) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.write_tm_status = write_tm_status

    def SLM_Ctrl_WriteTM(self, slm_number: int, onoff: int) -> int:
        self.calls.append((_WRITE_TM, (slm_number, onoff)))
        return self.write_tm_status

    def __getattr__(self, name: str) -> Any:
        """其余 SDK 调用也记录下来, 用于断言显示/写入路径未被触碰。"""

        def record(*args: Any, **kwargs: Any) -> int:
            self.calls.append((name, args))
            return SLM_OK

        return record


def _make_slm(fake: FakeSDK, *, is_open: bool = True) -> Santec:
    slm = object.__new__(Santec)
    slm._slm = fake
    slm.slm_number = 1
    slm.is_open = is_open
    return slm


def test_set_trigger_output_enabled_writes_one() -> None:
    fake = FakeSDK()
    slm = _make_slm(fake)

    slm.set_trigger_output(True)

    assert fake.calls == [(_WRITE_TM, (1, 1))]


def test_set_trigger_output_disabled_writes_zero() -> None:
    fake = FakeSDK()
    slm = _make_slm(fake)

    slm.set_trigger_output(False)

    assert fake.calls == [(_WRITE_TM, (1, 0))]


def test_set_trigger_output_closed_device_raises_without_sdk_call() -> None:
    fake = FakeSDK()
    slm = _make_slm(fake, is_open=False)

    with pytest.raises(RuntimeError, match="未打开"):
        slm.set_trigger_output(True)

    assert fake.calls == []


def test_set_trigger_output_sdk_error_raises_santec_error() -> None:
    fake = FakeSDK(write_tm_status=-200)
    slm = _make_slm(fake)

    with pytest.raises(SantecError) as excinfo:
        slm.set_trigger_output(True)

    assert excinfo.value.code == -200
    assert fake.calls == [(_WRITE_TM, (1, 1))]


def test_set_trigger_output_does_not_touch_display_path() -> None:
    """只写触发输出, 不触发任何显示/写入时序调用。"""
    fake = FakeSDK()
    slm = _make_slm(fake)

    slm.set_trigger_output(True)

    assert len(fake.calls) == 1
    assert fake.calls[0][0] == _WRITE_TM
