"""硬件测试: ``ExposureAuto`` 状态回读必须反映设备寄存器 (2026-12-04 D 项)。

缺陷: ``enable_auto_exposure(True)`` 返回 True、寄存器读回 ``Continuous``, 但
``get_auto_exposure_state()`` 恒报 ``enabled=False`` —— 原因是旧实现拿符号名与
``"On"`` 比较, 而 ``ExposureAuto`` 的符号只有 ``Off`` / ``Continuous`` / ``Once``
(``On`` 属于二值开关 ``GxSwitchEntry``)。本用例在实验系统上锁定: 开启 → 状态 true
且原语寄存器为 Continuous; 关闭 → 状态 false 且寄存器为 Off; 时间范围是设备回读
的合法区间。

只碰 CCD: 不打开 SLM / DM / 激光 / 串口, 不写相机配置。运行前须确认没有别的
进程占用相机 (见 ``docs/dev/hardware_discipline.md``)。

用法::

    python -m pytest tests/ao_shaping/drivers/ccd/daheng/test_auto_exposure_readback_hardware.py \
        --hardware --import-mode=importlib -q
"""

from __future__ import annotations

import importlib
from typing import Any

import pytest
from loguru import logger

from ao_shaping.drivers.ccd.daheng import discovery

pytestmark = pytest.mark.hardware


def _load_driver() -> Any:
    """拿到 SDK 就绪的大恒驱动模块 (先 bootstrap, 必要时 reload)。"""
    discovery.bootstrap_sdk()
    module = importlib.import_module("ao_shaping.drivers.ccd.daheng.driver")
    if module.gx is None:
        module = importlib.reload(module)
    return module


@pytest.fixture(scope="module")
def cam() -> Any:
    """打开第一台在线相机; 离线/无 SDK 跳过; 退出时归一触发并释放。"""
    driver = _load_driver()
    result = discovery.enumerate_devices()
    if not result.sdk_ready:
        pytest.skip(f"大恒 SDK 不可用: {result.error}")
    if not result.online:
        pytest.skip(f"大恒相机离线: {result.error}")

    camera = driver.DahengCamera(cam_id=0)
    camera.open()
    logger.info("AE 回读硬件用例: sn={}", camera._sn)
    try:
        yield camera
    finally:
        try:
            camera.set_trigger_mode(False)
        except Exception as exc:  # 收尾失败不应掩盖用例结果
            logger.warning("归一 TriggerMode 失败: {}", exc)
        camera.close()


def test_enable_then_disable_is_visible_in_state(cam: Any) -> None:
    assert cam.get_auto_exposure_state()["enabled"] in (True, False)

    assert cam.enable_auto_exposure(enable=True) is True
    raw_on = cam.cam.ExposureAuto.get()
    symbol_on = raw_on[1] if isinstance(raw_on, tuple) and len(raw_on) > 1 else None
    state_on = cam.get_auto_exposure_state()
    logger.info("AE ON: raw={} state={}", raw_on, state_on)
    assert symbol_on == "Continuous"
    assert state_on["enabled"] is True
    assert state_on["mode"] == 1

    assert cam.enable_auto_exposure(enable=False) is True
    raw_off = cam.cam.ExposureAuto.get()
    symbol_off = raw_off[1] if isinstance(raw_off, tuple) and len(raw_off) > 1 else None
    state_off = cam.get_auto_exposure_state()
    logger.info("AE OFF: raw={} state={}", raw_off, state_off)
    assert symbol_off == "Off"
    assert state_off["enabled"] is False
    assert state_off["mode"] == 0

    min_ms, max_ms = cam.get_auto_exposure_range()
    logger.info("AE range readback: {}..{} ms", min_ms, max_ms)
    assert 0.0 <= min_ms < max_ms
