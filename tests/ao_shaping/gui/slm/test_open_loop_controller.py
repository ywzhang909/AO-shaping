"""无 Qt 的 SLM 开环整形控制器离线测试（全部用替身，不碰真硬件）。"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("AO_SKIP_CUBLAS_PRELOAD", "1")

import numpy as np
import pytest

from ao_shaping.drivers.slm.santec import Santec, VideoMode
from ao_shaping.gui.slm import bench_settings
from ao_shaping.gui.slm.open_loop_controller import (
    DeviceInfo,
    OpenLoopSlmController,
    OpenLoopSlmState,
)
from ao_shaping.gui.utils.phase_overlay import OverlaidSantec, PhaseOverlay


class _CorrectionStub:
    """测试用矫正数据对象：有路径即视为有效。"""

    def __init__(self, csv_path: str | Path | None = None) -> None:
        self.csv_path = Path(csv_path) if csv_path else None
        self.correction_map = np.ones((1, 1), dtype=np.float64) if csv_path else None

    @property
    def is_valid(self) -> bool:
        return self.csv_path is not None


class FakeSantec:
    """记录全部驱动调用并允许逐方法注入失败的 Santec 替身（小面板）。"""

    def __init__(self, slm_number: int, events: list[str] | None = None) -> None:
        self.slm_number = int(slm_number)
        self.calls: list[tuple[Any, ...]] = []
        self.events = events
        self.failures: dict[str, BaseException] = {}
        self.is_open = False
        self._serial_number = f"SN-FAKE-{self.slm_number}"
        self.wavelength = 1064
        self.Panel_Res = (6, 4)
        self.Pitch_um = 8.0
        self.Gray_Scale_bits = 10
        self._use_120hz = True
        self._shift_x = 0
        self._shift_y = 0
        self.video_mode = VideoMode.Memory
        self.loaded_config: dict[str, Any] = {}
        self.config: dict[str, Any] = {}
        self._correction: Any = _CorrectionStub()
        self._phase_overlay: Any = None
        self._base_phase: Any = None
        self.displayed_gray: np.ndarray | None = None
        self.displayed_memory: int | None = None
        self.default_display_memory: int | None = None
        self.current_slot_override: int | None = None
        self.preset_displayed_phase: np.ndarray | None = None
        self.displayed_phase_message = "从 SLM 回读的当前显示相位"
        self.create_gray_constant: int | None = None
        self.load_correction_result: bool | None = None

    # ------------------------------------------------------------------
    # 记录 / 失败注入
    # ------------------------------------------------------------------
    def _rec(self, name: str, *args: Any) -> None:
        self.calls.append((name, *args))
        if self.events is not None:
            self.events.append(name)

    def _check(self, name: str) -> None:
        exc = self.failures.get(name)
        if exc is not None:
            raise exc

    def calls_of(self, name: str) -> list[tuple[Any, ...]]:
        return [c for c in self.calls if c[0] == name]

    # ------------------------------------------------------------------
    # 设备属性
    # ------------------------------------------------------------------
    @property
    def shift_x(self) -> int:
        return self._shift_x

    @property
    def shift_y(self) -> int:
        return self._shift_y

    @property
    def correction_enabled(self) -> bool:
        return bool(
            self._correction is not None
            and self._correction.is_valid
            and self._correction.correction_map is not None
        )

    @property
    def correction_csv_path(self) -> Path | None:
        return self._correction.csv_path if self._correction is not None else None

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def open(self) -> None:
        self._rec("open")
        self._check("open")
        self.is_open = True

    def close(self) -> None:
        self._rec("close")
        self._check("close")
        self.is_open = False

    # ------------------------------------------------------------------
    # 基础设置
    # ------------------------------------------------------------------
    def set_wavelength(self, wavelength_nm: int) -> None:
        self._rec("set_wavelength", int(wavelength_nm))
        self._check("set_wavelength")
        self.wavelength = int(wavelength_nm)

    def _set_memory_mode(self, mode: int | VideoMode) -> None:
        self._rec("_set_memory_mode", int(mode))
        self._check("_set_memory_mode")
        self.video_mode = VideoMode(int(mode))

    def set_shift(self, shift_x: int, shift_y: int) -> None:
        self._rec("set_shift", int(shift_x), int(shift_y))
        self._check("set_shift")
        self._shift_x = int(shift_x)
        self._shift_y = int(shift_y)

    def apply_shift(
        self,
        shift_x: int,
        shift_y: int,
        *,
        wait_time_s: float = 0.3,
        save_config: bool = True,
    ) -> np.ndarray | None:
        self._rec(
            "apply_shift",
            int(shift_x),
            int(shift_y),
            float(wait_time_s),
            bool(save_config),
        )
        self._check("apply_shift")
        self._shift_x = int(shift_x)
        self._shift_y = int(shift_y)
        return np.full((self.Panel_Res[1], self.Panel_Res[0]), 7, dtype=np.uint16)

    def load_config(self) -> dict[str, Any]:
        self._rec("load_config")
        self._check("load_config")
        return dict(self.config)

    def save_config(self) -> None:
        self._rec("save_config")
        self._check("save_config")

    # ------------------------------------------------------------------
    # 相位转换 / 下发
    # ------------------------------------------------------------------
    def _resize_to_panel(self, phase_rad: Any) -> np.ndarray:
        arr = np.asarray(phase_rad)
        target = (self.Panel_Res[1], self.Panel_Res[0])
        if arr.shape == target:
            return np.array(arr, copy=True)
        return np.zeros(target, dtype=arr.dtype)

    def create_phase_from_array(
        self, phase_rad: Any, max_grayscale: int | None = None
    ) -> np.ndarray:
        arr = np.asarray(phase_rad)
        self._rec(
            "create_phase_from_array",
            np.array(arr, copy=True),
            max_grayscale,
        )
        self._check("create_phase_from_array")
        if self.create_gray_constant is not None:
            return np.full(
                arr.shape, int(self.create_gray_constant), dtype=np.uint16
            )
        return np.mod(arr, 1024).astype(np.uint16)

    def display_phase(
        self,
        phase_rad: Any,
        wait_time_s: float | None = None,
        memory_number: int | None = None,
        memory_mode: int = 0,
    ) -> int:
        arr = np.asarray(phase_rad)
        self._rec("display_phase", np.array(arr, copy=True), memory_number)
        self._check("display_phase")
        self.displayed_gray = np.mod(arr * 10.0, 1024).astype(np.uint16)
        if memory_number is not None:
            self.displayed_memory = int(memory_number)
        return 0

    def display_data(
        self,
        phase_gray: Any,
        wait_time_s: float | None = None,
        memory_number: int | None = None,
        memory_mode: int = 0,
    ) -> int:
        arr = np.asarray(phase_gray)
        self._rec(
            "display_data",
            np.array(arr, copy=True),
            memory_number,
            wait_time_s,
            memory_mode,
        )
        self._check("display_data")
        self.displayed_gray = np.array(arr, copy=True)
        if memory_number is not None:
            self.displayed_memory = int(memory_number)
        return 0 if memory_number is None else int(memory_number)

    def get_displayed_phase(self) -> tuple[np.ndarray | None, str]:
        self._rec("get_displayed_phase")
        self._check("get_displayed_phase")
        phase = (
            self.displayed_gray
            if self.displayed_gray is not None
            else self.preset_displayed_phase
        )
        if phase is None:
            return None, "未获取到当前显示相位"
        return np.array(phase, copy=True), self.displayed_phase_message

    def get_displayed_memory_number(self) -> int | None:
        self._rec("get_displayed_memory_number")
        self._check("get_displayed_memory_number")
        if self.current_slot_override is not None:
            return self.current_slot_override
        if self.displayed_memory is not None:
            return self.displayed_memory
        return self.default_display_memory

    # ------------------------------------------------------------------
    # CSV / 矫正 / 叠加层槽
    # ------------------------------------------------------------------
    def load_gray_from_csv(self, filepath: str | Path) -> np.ndarray:
        self._rec("load_gray_from_csv", filepath)
        self._check("load_gray_from_csv")
        return np.zeros((self.Panel_Res[1], self.Panel_Res[0]), dtype=np.uint16)

    def load_correction_from_csv(self, csv_path: str | Path | None = None) -> bool:
        self._rec("load_correction_from_csv", csv_path)
        self._check("load_correction_from_csv")
        if self.load_correction_result is not None:
            ok = bool(self.load_correction_result)
        else:
            ok = csv_path is not None and str(csv_path).strip() != ""
        if ok:
            self._correction = _CorrectionStub(csv_path)
        else:
            self._correction = _CorrectionStub()
        return ok

    def _load_correction(self, config: dict[str, Any]) -> None:
        self._rec("_load_correction", dict(config))
        self._check("_load_correction")
        if config.get("correction_enabled"):
            path = config.get("correction_csv_path")
            self._correction = _CorrectionStub(path) if path else _CorrectionStub()
        else:
            self._correction = _CorrectionStub()

    def set_phase_overlay(self, phase_rad: Any) -> None:
        self._phase_overlay = phase_rad
        self._rec("set_phase_overlay", None if phase_rad is None else "array")

    def set_base_phase(self, base_gray: Any) -> None:
        self._base_phase = base_gray
        self._rec("set_base_phase", None if base_gray is None else "array")


def _wait_until(predicate: Any, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def _connected(
    *,
    events: list[str] | None = None,
    event_names: list[str] | None = None,
) -> tuple[OpenLoopSlmController, FakeSantec, list[str]]:
    names = event_names if event_names is not None else (events or [])
    fake = FakeSantec(1, events=names)
    controller = OpenLoopSlmController(handle_factory=lambda _n: fake)
    controller.connect()
    return controller, fake, names


def test_state_defaults_and_device_info() -> None:
    state = OpenLoopSlmState()
    assert state.slm_number == 1
    assert state.handle is None
    assert state.connected is False
    assert state.wavelength == 1064
    assert state.mode == "内存模式"
    assert state.panel_size == (1920, 1200)
    assert (state.shift_x, state.shift_y) == (0, 0)
    assert state.correction_enabled is True
    assert state.defocus_enabled is False
    assert state.defocus_focal_mm == -9999.0
    assert state.defocus_amount == 0.0
    assert state.blaze_enabled is False
    assert state.blaze_period_px == -1
    assert state.blaze_direction == "vertical"
    assert state.pupil_center == "960,690"
    assert state.overlay_base is False
    assert state.base_phase is None
    assert state.phase_a is None
    assert state.phase_b is None
    assert state.toggle_freq_hz == 1.0
    assert state.toggle_active is False

    info = DeviceInfo(number=2, serial="S2", description="在线", occupied=True)
    assert (info.number, info.serial, info.description, info.occupied) == (
        2,
        "S2",
        "在线",
        True,
    )
    assert DeviceInfo(number=3) == DeviceInfo(
        number=3, serial="", description="", occupied=False
    )


def test_connect_syncs_state_wraps_handle_and_reconnect_closes_old() -> None:
    events: list[str] = []
    first = FakeSantec(1, events=events)
    first.wavelength = 532
    first.Panel_Res = (6, 4)
    first._shift_x, first._shift_y = 3, -2
    first.video_mode = VideoMode.Memory
    corr_path = Path("data/debug/fake_correction.csv")
    first._correction = _CorrectionStub(corr_path)
    second = FakeSantec(1, events=events)
    made = iter([first, second])
    controller = OpenLoopSlmController(handle_factory=lambda _n: next(made))

    msg = controller.connect()
    assert "已连接" in msg and "SN-FAKE-1" in msg
    state = controller.state
    assert state.connected is True
    assert isinstance(state.handle, OverlaidSantec)
    assert state.handle.raw is first
    assert first.is_open is True
    assert state.wavelength == 532
    assert state.panel_size == (6, 4)
    assert (state.shift_x, state.shift_y) == (3, -2)
    assert state.mode == "内存模式"
    assert state.correction_enabled is True
    snap = controller.snapshot()
    assert snap["correction_path"] == str(corr_path)

    # 重复连接：先关闭旧句柄，再建新句柄
    second.wavelength = 633
    second.Panel_Res = (8, 5)
    msg2 = controller.connect()
    assert "已连接" in msg2
    assert first.is_open is False
    close_calls = [c for c in events if c == "close"]
    assert len(close_calls) == 1
    assert controller.state.handle is not None
    assert controller.state.handle.raw is second
    assert second.is_open is True
    assert controller.state.wavelength == 633
    assert controller.state.panel_size == (8, 5)


def test_connect_failure_raises_chinese_error_and_clears_state() -> None:
    fake = FakeSantec(1)
    fake.failures["open"] = RuntimeError("USB 设备被占用")
    controller = OpenLoopSlmController(handle_factory=lambda _n: fake)
    with pytest.raises(RuntimeError, match="连接失败") as excinfo:
        controller.connect()
    assert "USB 设备被占用" in str(excinfo.value)
    assert controller.state.handle is None
    assert controller.state.connected is False


def test_disconnect_is_idempotent_and_clears_session_state() -> None:
    controller, fake, _ = _connected()
    controller.state.phase_a = np.ones((4, 6), dtype=np.uint16)
    controller.state.phase_b = np.zeros((4, 6), dtype=np.uint16)
    controller.state.base_phase = np.full((4, 6), 2, dtype=np.uint16)
    controller.state.overlay_base = True
    fake._correction = _CorrectionStub("some/path.csv")

    first = controller.disconnect()
    assert "已断开" in first
    assert fake.is_open is False
    assert fake.calls_of("close")
    state = controller.state
    assert state.handle is None
    assert state.connected is False
    assert state.toggle_active is False
    assert state.phase_a is None
    assert state.phase_b is None
    assert state.base_phase is None
    assert state.overlay_base is False
    assert controller.snapshot()["displayed_memory"] is None
    assert controller.snapshot()["correction_path"] is None

    close_count = len(fake.calls_of("close"))
    second = controller.disconnect()
    assert "已断开" in second
    assert len(fake.calls_of("close")) == close_count


def test_disconnected_operations_raise_runtime_error(tmp_path: Path) -> None:
    controller = OpenLoopSlmController()
    operations: list[tuple[Any, tuple[Any, ...]]] = [
        (controller.set_wavelength, (532,)),
        (controller.set_mode, ("内存模式",)),
        (controller.apply_shift, (1, 2)),
        (controller.load_correction_csv, (tmp_path / "c.csv",)),
        (controller.set_correction, (True,)),
        (controller.apply_overlays, ()),
        (controller.load_csv_phase, (tmp_path / "p.csv",)),
        (controller.read_displayed_phase, ()),
        (controller.save_config, ()),
        (controller.save_phase_csv, (tmp_path / "out.csv",)),
        (controller.send_phase, (np.zeros((4, 6)),)),
        (controller.start_toggle, ()),
    ]
    for fn, args in operations:
        with pytest.raises(RuntimeError, match="未连接"):
            fn(*args)


def test_set_wavelength_updates_state_and_reports_device_failure() -> None:
    controller, fake, _ = _connected()
    fake.calls.clear()

    msg = controller.set_wavelength(532)
    assert "532" in msg
    assert fake.calls_of("set_wavelength") == [("set_wavelength", 532)]
    assert controller.state.wavelength == 532

    fake.failures["set_wavelength"] = RuntimeError("波长超出设备范围")
    with pytest.raises(RuntimeError, match="设置波长失败") as excinfo:
        controller.set_wavelength(633)
    assert "波长超出设备范围" in str(excinfo.value)
    assert controller.state.wavelength == 532


def test_set_mode_maps_allowed_labels_and_rejects_dvi_or_unknown() -> None:
    controller, fake, _ = _connected()
    fake.calls.clear()

    assert "内存模式" in controller.set_mode("内存模式")
    assert fake.calls_of("_set_memory_mode")[-1] == (
        "_set_memory_mode",
        int(VideoMode.Memory),
    )
    assert controller.state.mode == "内存模式"

    count_before = len(fake.calls_of("_set_memory_mode"))
    for bad in ("视频模式", "DVI", "dvi", "DVI 模式", "外接视频", ""):
        with pytest.raises(ValueError, match="不支持的显示模式"):
            controller.set_mode(bad)
    assert len(fake.calls_of("_set_memory_mode")) == count_before

    fake.failures["_set_memory_mode"] = RuntimeError("设备拒绝模式")
    with pytest.raises(RuntimeError, match="设置模式失败"):
        controller.set_mode("内存模式")
    assert controller.state.mode == "内存模式"


def test_apply_shift_uses_driver_wait_and_save_config_and_updates_state() -> None:
    controller, fake, _ = _connected()
    fake.calls.clear()

    msg = controller.apply_shift(12, -7)
    assert "12" in msg and "-7" in msg
    assert fake.calls_of("apply_shift") == [("apply_shift", 12, -7, 0.3, True)]
    assert (controller.state.shift_x, controller.state.shift_y) == (12, -7)

    fake.failures["apply_shift"] = RuntimeError("平移写入失败")
    with pytest.raises(RuntimeError, match="应用平移失败"):
        controller.apply_shift(1, 1)
    assert (controller.state.shift_x, controller.state.shift_y) == (12, -7)


def test_load_correction_csv_updates_state_and_failure_clears_it(tmp_path: Path) -> None:
    controller, fake, _ = _connected()
    fake.calls.clear()
    corr = tmp_path / "corr.csv"

    msg = controller.load_correction_csv(corr)
    assert "矫正已应用" in msg and corr.name in msg
    assert fake.calls_of("load_correction_from_csv")[0] == (
        "load_correction_from_csv",
        corr,
    )
    assert controller.state.correction_enabled is True
    assert controller.snapshot()["correction_path"] == str(corr)

    fake.load_correction_result = False
    with pytest.raises(RuntimeError, match="矫正文件加载失败"):
        controller.load_correction_csv(tmp_path / "bad.csv")
    assert controller.state.correction_enabled is False
    assert controller.snapshot()["correction_path"] is None

    fake.load_correction_result = True
    fake.failures["load_correction_from_csv"] = RuntimeError("CSV 内容无效")
    with pytest.raises(RuntimeError, match="加载矫正 CSV失败") as excinfo:
        controller.load_correction_csv(tmp_path / "broken.csv")
    assert "CSV 内容无效" in str(excinfo.value)

    with pytest.raises(ValueError, match="请先选择矫正 CSV 文件"):
        controller.load_correction_csv("")


def test_set_correction_enable_disable_and_failure(tmp_path: Path) -> None:
    controller, fake, _ = _connected()
    fake.calls.clear()
    corr = tmp_path / "corr.csv"
    fake.config = {"correction_enabled": True, "correction_csv_path": str(corr)}

    msg = controller.set_correction(True)
    assert "矫正已启用" in msg and corr.name in msg
    names = [c[0] for c in fake.calls if c[0] in ("load_config", "_load_correction")]
    assert names == ["load_config", "_load_correction"]
    assert controller.state.correction_enabled is True
    assert fake.correction_enabled is True
    assert controller.snapshot()["correction_path"] == str(corr)

    msg_off = controller.set_correction(False)
    assert "矫正已禁用" in msg_off
    assert controller.state.correction_enabled is False
    assert fake.correction_enabled is False
    assert controller.snapshot()["correction_path"] is None

    fake.config = {"correction_enabled": True, "correction_csv_path": None}
    msg_none = controller.set_correction(True)
    assert "未找到有效矫正文件" in msg_none
    assert controller.state.correction_enabled is True
    assert controller.snapshot()["correction_path"] is None

    fake.failures["load_config"] = RuntimeError("配置文件损坏")
    with pytest.raises(RuntimeError, match="切换波前矫正失败") as excinfo:
        controller.set_correction(True)
    assert "配置文件损坏" in str(excinfo.value)


def test_apply_overlays_calls_build_send_overlay_with_session_shim_and_restores_st(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, fake, _ = _connected()
    state = controller.state
    state.defocus_enabled = True
    state.defocus_focal_mm = -9999.0
    state.defocus_amount = 0.25
    state.blaze_enabled = True
    state.blaze_period_px = 12
    state.blaze_direction = "horizontal"
    state.pupil_center = "3,2"
    state.overlay_base = True
    base = np.arange(24, dtype=np.uint16).reshape(4, 6)
    state.base_phase = base

    original_st = bench_settings.st
    seen: dict[str, Any] = {}

    def fake_build(prefix: str, slm: Any, **kwargs: Any) -> PhaseOverlay:
        seen["prefix"] = prefix
        seen["slm"] = slm
        seen["kwargs"] = kwargs
        seen["st_is_original"] = bench_settings.st is original_st
        shim = bench_settings.st.session_state
        seen["values"] = {
            key: shim.get(key)
            for key in (
                "slm1_defocus_enabled",
                "slm1_defocus_focal",
                "slm1_defocus_amount",
                "slm1_bench_pupil_center",
                "slm1_pupil_center",
                "slm1_base_phase",
                "slm1_overlay_base",
                "slm1_blaze_enabled",
                "bench_blaze_period_px",
                "bench_blaze_direction",
                "slm1_connected",
                "slm1_wavelength",
                "slm1_video_mode",
            )
        }
        seen["in_operator"] = "slm1_defocus_enabled" in shim
        seen["getitem"] = shim["slm1_defocus_enabled"]
        seen["pop_missing_default"] = shim.pop("not_present", "fallback")
        return PhaseOverlay(
            phase_rad=np.full((4, 6), 0.125, dtype=np.float64),
            base_gray=np.full((4, 6), 33, dtype=np.uint16),
        )

    monkeypatch.setattr(bench_settings, "build_send_overlay", fake_build)
    fake.calls.clear()
    msg = controller.apply_overlays()

    assert "应用" in msg
    assert seen["prefix"] == "slm1"
    assert seen["slm"] is state.handle
    assert seen["st_is_original"] is False
    assert bench_settings.st is original_st
    values = seen["values"]
    assert values["slm1_defocus_enabled"] is True
    assert values["slm1_defocus_focal"] == -9999.0
    assert values["slm1_defocus_amount"] == 0.25
    assert values["slm1_bench_pupil_center"] == "3,2"
    assert values["slm1_pupil_center"] == "3,2"
    assert values["slm1_base_phase"] is base
    assert values["slm1_overlay_base"] is True
    assert values["slm1_blaze_enabled"] is True
    assert values["bench_blaze_period_px"] == 12
    assert values["bench_blaze_direction"] == "horizontal"
    assert values["slm1_connected"] is True
    assert values["slm1_wavelength"] == 1064
    assert values["slm1_video_mode"] == "内存模式"
    assert seen["in_operator"] is True
    assert seen["getitem"] is True
    assert seen["pop_missing_default"] == "fallback"

    handle = state.handle
    assert isinstance(handle, OverlaidSantec)
    assert handle.overlay.has_phase is True
    assert handle.overlay.has_base is True
    assert np.allclose(handle.overlay.phase_rad, 0.125)
    assert np.all(handle.overlay.base_gray == 33)
    # 代理路径：驱动槽必须被清空，避免双重叠加
    assert fake.calls_of("set_phase_overlay")[-1] == ("set_phase_overlay", None)
    assert fake.calls_of("set_base_phase")[-1] == ("set_base_phase", None)

    # 构建抛错时仍然恢复原 st，并把异常转成中文失败信息
    def raising_build(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("叠加构建爆炸")

    monkeypatch.setattr(bench_settings, "build_send_overlay", raising_build)
    with pytest.raises(RuntimeError, match="应用叠加失败") as excinfo:
        controller.apply_overlays()
    assert "叠加构建爆炸" in str(excinfo.value)
    assert bench_settings.st is original_st


def test_apply_overlays_without_connection_raises_runtime_error() -> None:
    controller = OpenLoopSlmController()
    with pytest.raises(RuntimeError, match="未连接"):
        controller.apply_overlays()


def test_load_csv_phase_call_order_slot_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    controller, fake, _ = _connected(event_names=events)
    events.clear()
    fake.calls.clear()
    fake.default_display_memory = 7
    phase_rad = np.full((4, 6), 0.25, dtype=np.float64)
    seen: dict[str, Any] = {}

    def fake_csv_to_phase(filepath: Any) -> np.ndarray:
        events.append("csv_to_phase")
        seen["csv_to_phase_path"] = filepath
        return phase_rad

    monkeypatch.setattr(
        Santec, "csv_to_phase", staticmethod(fake_csv_to_phase)
    )
    original_display_phase = OverlaidSantec.display_phase

    def spy_display_phase(self: Any, phase: Any, *args: Any, **kwargs: Any) -> Any:
        events.append("display_phase")
        seen["display_phase_input"] = np.array(phase, copy=True)
        return original_display_phase(self, phase, *args, **kwargs)

    monkeypatch.setattr(OverlaidSantec, "display_phase", spy_display_phase)

    def fake_build(prefix: str, slm: Any, **kwargs: Any) -> None:
        events.append("build_send_overlay")
        return None

    monkeypatch.setattr(bench_settings, "build_send_overlay", fake_build)

    csv_path = tmp_path / "phase.csv"
    msg = controller.load_csv_phase(csv_path)
    assert "内存槽 7" in msg
    assert fake.calls_of("load_gray_from_csv")[0] == (
        "load_gray_from_csv",
        csv_path,
    )
    assert seen["csv_to_phase_path"] == csv_path
    assert np.allclose(seen["display_phase_input"], phase_rad)
    order = [
        events.index("load_gray_from_csv"),
        events.index("csv_to_phase"),
        events.index("display_phase"),
        events.index("get_displayed_memory_number"),
        events.index("build_send_overlay"),
    ]
    assert order == sorted(order)
    assert "display_data" in events  # 代理 display_phase 最终下发到驱动
    assert controller.snapshot()["displayed_memory"] == 7

    with pytest.raises(ValueError, match="请先选择相位 CSV 文件"):
        controller.load_csv_phase("")

    fake.failures["load_gray_from_csv"] = RuntimeError("CSV 行数不对")
    with pytest.raises(RuntimeError, match="加载 CSV 相位失败") as excinfo:
        controller.load_csv_phase(tmp_path / "bad.csv")
    assert "CSV 行数不对" in str(excinfo.value)


def test_read_displayed_phase_returns_copy_and_message() -> None:
    controller, fake, _ = _connected()
    fake.calls.clear()
    fake.default_display_memory = 9
    preset = np.arange(24, dtype=np.uint16).reshape(4, 6)
    fake.preset_displayed_phase = preset

    phase, message = controller.read_displayed_phase()
    assert phase is not None
    assert np.array_equal(phase, preset)
    assert message == fake.displayed_phase_message
    assert phase is not preset
    assert phase is not fake.preset_displayed_phase
    assert controller.snapshot()["displayed_memory"] == 9

    phase[0, 0] = 1234
    assert preset[0, 0] == 0

    fake.preset_displayed_phase = None
    phase_none, message_none = controller.read_displayed_phase()
    assert phase_none is None
    assert "未获取到当前显示相位" in message_none

    fake.failures["get_displayed_phase"] = RuntimeError("回读失败")
    with pytest.raises(RuntimeError, match="读取当前显示相位失败"):
        controller.read_displayed_phase()


def test_save_config_syncs_changed_shift_then_saves() -> None:
    controller, fake, _ = _connected()
    fake.calls.clear()
    controller.state.shift_x = 5
    controller.state.shift_y = -4

    msg = controller.save_config()
    assert "配置已保存" in msg and "SN-FAKE-1" in msg
    relevant = [c[0] for c in fake.calls if c[0] in ("set_shift", "save_config")]
    assert relevant == ["set_shift", "save_config"]
    assert fake.calls_of("set_shift")[0] == ("set_shift", 5, -4)

    fake.failures["save_config"] = RuntimeError("配置目录只读")
    with pytest.raises(RuntimeError, match="保存配置失败") as excinfo:
        controller.save_config()
    assert "配置目录只读" in str(excinfo.value)


def test_save_phase_csv_converts_displayed_gray_to_radians_and_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, fake, _ = _connected()
    fake.calls.clear()
    fake.default_display_memory = 4
    gray = np.array([[0, 511, 1023], [1023, 0, 256]], dtype=np.uint16)
    fake.preset_displayed_phase = gray
    monkeypatch.setattr(
        Santec, "encoding_max_grayscale", classmethod(lambda cls: 1023)
    )
    saved: dict[str, Any] = {}

    def fake_save_phase_to_csv(
        phase_rad: Any, filepath: Any, *args: Any, **kwargs: Any
    ) -> None:
        saved["phase"] = np.array(phase_rad, copy=True)
        saved["filepath"] = filepath

    monkeypatch.setattr(
        Santec, "save_phase_to_csv", staticmethod(fake_save_phase_to_csv)
    )
    out_path = tmp_path / "saved_phase.csv"
    msg = controller.save_phase_csv(out_path)
    assert "相位已保存" in msg and out_path.name in msg
    expected = gray.astype(np.float64) / 1023.0 * 2.0 * np.pi
    assert saved["filepath"] == out_path
    assert saved["phase"].dtype == np.float64
    assert np.allclose(saved["phase"], expected)

    with pytest.raises(ValueError, match="请先选择保存路径"):
        controller.save_phase_csv("")

    fake.preset_displayed_phase = None
    with pytest.raises(RuntimeError, match="保存相位 CSV失败"):
        controller.save_phase_csv(out_path)


def test_set_toggle_phase_zero_fill_copy_and_validation() -> None:
    controller = OpenLoopSlmController()
    controller.state.panel_size = (6, 4)

    msg_a = controller.set_toggle_phase("A", None)
    assert "全0" in msg_a or "全 0" in msg_a
    phase_a = controller.state.phase_a
    assert isinstance(phase_a, np.ndarray)
    assert phase_a.shape == (4, 6)
    assert phase_a.dtype == np.uint16
    assert np.all(phase_a == 0)

    source = np.array([[1, 2], [3, 4]], dtype=np.uint16)
    msg_b = controller.set_toggle_phase("B", source)
    assert "B" in msg_b
    phase_b = controller.state.phase_b
    assert phase_b is not None
    assert np.array_equal(phase_b, source)
    assert phase_b is not source
    source[0, 0] = 99
    assert phase_b[0, 0] == 1

    # 小写也接受，并归一到 A/B
    controller.set_toggle_phase("a", None)
    assert controller.state.phase_a is not None
    assert np.all(controller.state.phase_a == 0)

    with pytest.raises(ValueError, match="'A' 或 'B'"):
        controller.set_toggle_phase("C", None)
    with pytest.raises(ValueError, match="二维"):
        controller.set_toggle_phase("A", np.zeros(4, dtype=np.uint16))


def test_read_displayed_phase_snapshot_has_no_ndarray_references(tmp_path: Path) -> None:
    events: list[str] = []
    fake = FakeSantec(1, events=events)
    fake.Panel_Res = (6, 4)
    corr = tmp_path / "corr.csv"
    fake._correction = _CorrectionStub(corr)
    fake.default_display_memory = 6
    fake.preset_displayed_phase = np.arange(24, dtype=np.uint16).reshape(4, 6)
    controller = OpenLoopSlmController(handle_factory=lambda _n: fake)
    controller.connect()
    controller.read_displayed_phase()
    base = np.zeros((4, 6), dtype=np.uint16)
    phase_a = np.ones((4, 6), dtype=np.uint16)
    phase_b = np.full((4, 6), 2, dtype=np.uint16)
    controller.state.base_phase = base
    controller.state.phase_a = phase_a
    controller.state.phase_b = phase_b
    controller.state.blaze_enabled = True

    snap = controller.snapshot()
    assert snap["slm_number"] == 1
    assert snap["connected"] is True
    assert snap["has_handle"] is True
    assert snap["panel_size"] == (6, 4)
    assert snap["base_phase"] == {"shape": (4, 6), "dtype": "uint16"}
    assert snap["phase_a"] == {"shape": (4, 6), "dtype": "uint16"}
    assert snap["phase_b"] == {"shape": (4, 6), "dtype": "uint16"}
    assert snap["displayed_memory"] == 6
    assert snap["correction_path"] == str(corr)
    assert snap["blaze_enabled"] is True
    assert all(not isinstance(value, np.ndarray) for value in snap.values())
    assert all(
        not isinstance(value, np.ndarray)
        for value in snap.values()
        if isinstance(value, dict)
    )

    snap["wavelength"] = 999
    snap["panel_size"] = (1, 1)
    assert controller.state.wavelength == 1064
    assert controller.state.panel_size == (6, 4)
    assert controller.state.base_phase is base
    assert controller.state.phase_a is phase_a
    assert controller.state.phase_b is phase_b


def test_start_stop_toggle_thread_alternates_phases_and_avoids_current_slot() -> None:
    controller, fake, _ = _connected()
    fake.calls.clear()
    # 当前显示槽固定报 4：B 的目标槽 4 必须另选，且任何写入不得等于当前槽
    fake.current_slot_override = 4
    phase_a = np.full((4, 6), 1, dtype=np.uint16)
    phase_b = np.full((4, 6), 2, dtype=np.uint16)
    controller.state.phase_a = phase_a
    controller.state.phase_b = phase_b
    controller.state.toggle_freq_hz = 50.0

    msg = controller.start_toggle()
    assert "周期切换已开始" in msg
    assert controller.state.toggle_active is True
    saved_thread = controller._toggle_thread
    assert saved_thread is not None

    sent_ok = _wait_until(
        lambda: len(fake.calls_of("display_data")) >= 4, timeout=2.0
    )
    assert sent_ok, "周期切换线程在 2 秒内没有产生足够下发"
    display_calls = list(fake.calls_of("display_data"))
    assert all(call[2] != 4 for call in display_calls), "线程写入了当前显示槽"
    sent_phase_values = {int(call[1][0, 0]) for call in display_calls}
    assert 1 in sent_phase_values and 2 in sent_phase_values
    assert all(call[1].dtype == np.uint16 for call in display_calls)

    stop_msg = controller.stop_toggle()
    assert "已停止" in stop_msg
    assert controller.state.toggle_active is False
    assert not saved_thread.is_alive()
    # 幂等停止
    assert "已停止" in controller.stop_toggle()
    assert controller._toggle_thread is None


def test_toggle_requires_connection_and_both_phases() -> None:
    controller = OpenLoopSlmController()
    with pytest.raises(RuntimeError, match="未连接"):
        controller.start_toggle()

    fake = FakeSantec(1)
    controller = OpenLoopSlmController(handle_factory=lambda _n: fake)
    controller.connect()
    with pytest.raises(RuntimeError, match="相位 A 和相位 B"):
        controller.start_toggle()
    controller.state.phase_a = np.zeros((4, 6), dtype=np.uint16)
    with pytest.raises(RuntimeError, match="相位 A 和相位 B"):
        controller.start_toggle()


def test_toggle_write_failure_stops_without_retry() -> None:
    controller, fake, _ = _connected()
    errors: list[str] = []
    controller.on_toggle_error = errors.append
    fake.failures["display_data"] = RuntimeError("写入被拒绝")
    for slot in ("A", "B"):
        controller.set_toggle_phase(slot, np.zeros((4, 6), dtype=np.uint16))
    controller.start_toggle()
    try:
        assert _wait_until(lambda: bool(errors))
        assert "写入被拒绝" in errors[0]
        assert not controller.snapshot()["toggle_active"]
        assert len(fake.calls_of("display_data")) == 1
    finally:
        controller.disconnect()


def test_disconnect_stops_active_toggle_and_closes_device() -> None:
    controller, fake, _ = _connected()
    fake.calls.clear()
    fake.current_slot_override = 4
    controller.state.phase_a = np.full((4, 6), 1, dtype=np.uint16)
    controller.state.phase_b = np.full((4, 6), 2, dtype=np.uint16)
    controller.state.toggle_freq_hz = 50.0
    controller.start_toggle()
    thread = controller._toggle_thread
    assert thread is not None
    assert _wait_until(lambda: bool(fake.calls_of("display_data")), timeout=2.0)

    msg = controller.disconnect()
    assert "已断开" in msg
    assert not thread.is_alive()
    assert fake.is_open is False
    assert fake.calls_of("close")
    assert controller.state.connected is False
    assert controller.state.handle is None
    assert controller.state.toggle_active is False
    assert controller.state.phase_a is None
    assert controller.state.phase_b is None


def test_scan_devices_uses_probe_fn_skips_failed_slot_and_lists_connected() -> None:
    probed: list[int] = []

    def probe(number: int) -> dict[str, Any] | None:
        probed.append(number)
        if number == 2:
            return {
                "slm_number": 2,
                "serial": "SER-2",
                "in_use": True,
                "status": "使用中",
            }
        if number == 3:
            raise RuntimeError("探测失败")
        return None

    controller = OpenLoopSlmController(probe_fn=probe)
    devices = controller.scan_devices(max_slms=4)
    assert probed == [1, 2, 3, 4]
    assert devices == [
        DeviceInfo(number=2, serial="SER-2", description="使用中", occupied=True)
    ]

    fake = FakeSantec(1)
    controller2 = OpenLoopSlmController(
        handle_factory=lambda _n: fake, probe_fn=lambda _n: (_ for _ in ()).throw(
            AssertionError("已连接槽位不应再探测")
        )
    )
    controller2.connect()
    local = controller2.scan_devices(max_slms=1)
    assert local == [
        DeviceInfo(
            number=1,
            serial="SN-FAKE-1",
            description="已连接",
            occupied=True,
        )
    ]


def test_scan_camera_status_default_injected_and_failure() -> None:
    default = OpenLoopSlmController().scan_camera_status()
    assert default and default[0]["name"] and default[0]["status"] == "未探测"

    rows = [{"name": "大恒相机", "status": "空闲", "ccd_lease": "无租约"}]
    injected = OpenLoopSlmController(camera_scan_fn=lambda: rows).scan_camera_status()
    assert injected == rows
    assert injected is not rows

    def broken() -> list[dict[str, Any]]:
        raise RuntimeError("枚举相机失败")

    controller = OpenLoopSlmController(camera_scan_fn=broken)
    with pytest.raises(RuntimeError, match="刷新相机状态失败") as excinfo:
        controller.scan_camera_status()
    assert "枚举相机失败" in str(excinfo.value)


def test_clear_correction_and_refresh_config_use_driver() -> None:
    controller, fake, _ = _connected()
    fake.config = {"serial": "SN-FAKE-1", "wavelength": 1064}
    controller.state.correction_enabled = True

    assert "矫正已清除" in controller.clear_correction()
    assert controller.state.correction_enabled is False
    assert controller.snapshot()["correction_path"] is None
    assert not fake._correction.is_valid

    config = controller.refresh_config()
    assert config["serial"] == "SN-FAKE-1"
    assert "load_config" in [call[0] for call in fake.calls]

    fake.failures["load_config"] = RuntimeError("读取失败")
    with pytest.raises(RuntimeError, match="刷新配置失败"):
        controller.refresh_config()


def test_recommended_defocus_focal_reads_probe_result() -> None:
    controller, _fake, _ = _connected()
    assert controller.recommended_defocus_focal() == 0.0
    controller.state.focus_probe = {"best_focal_mm": 152.0}
    assert controller.recommended_defocus_focal() == 152.0
    controller.state.focus_probe = {"best_focal_mm": "invalid"}
    assert controller.recommended_defocus_focal() == 0.0


def test_capture_and_clear_base_phase_sync_overlay() -> None:
    controller, fake, _ = _connected()
    fake.preset_displayed_phase = np.full((4, 6), 7, dtype=np.uint16)
    fake.displayed_phase_message = "回读槽 1"
    message = controller.capture_base_phase()
    assert "底相位已保存" in message and "回读槽 1" in message
    assert controller.snapshot()["base_phase"] == {"shape": (4, 6), "dtype": "uint16"}
    controller.state.overlay_base = True
    controller.apply_overlays()
    np.testing.assert_array_equal(controller.state.handle.get_base_phase(), fake.preset_displayed_phase)

    assert "底相位已清除" in controller.clear_base_phase()
    assert controller.state.handle.get_base_phase() is None
    assert controller.snapshot()["base_phase"] is None
    assert controller.state.overlay_base is False


def test_send_phase_applies_overlay_via_proxy_create_and_display_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    controller, fake, _ = _connected(event_names=events)
    events.clear()
    fake.calls.clear()
    state = controller.state
    base = np.full((4, 6), 5, dtype=np.uint16)
    state.base_phase = base
    state.overlay_base = True
    state.defocus_enabled = False
    state.blaze_enabled = False
    fake.create_gray_constant = 10

    from ao_shaping.utils.slm import gray_scale

    monkeypatch.setattr(gray_scale, "resolve_max_grayscale", lambda: 1023)

    original_build = bench_settings.build_send_overlay
    original_st = bench_settings.st
    built: list[tuple[str, Any]] = []

    def spy_build(prefix: str, slm: Any, **kwargs: Any) -> Any:
        events.append("build_send_overlay")
        built.append((prefix, slm))
        assert bench_settings.st is not original_st
        return original_build(prefix, slm, **kwargs)

    monkeypatch.setattr(bench_settings, "build_send_overlay", spy_build)

    phase = np.full((4, 6), 0.5, dtype=np.float64)
    msg = controller.send_phase(phase)
    assert "相位已生成并下发" in msg
    assert built and built[0][0] == "slm1"
    assert built[0][1] is state.handle
    assert bench_settings.st is original_st

    create_calls = fake.calls_of("create_phase_from_array")
    display_calls = fake.calls_of("display_data")
    assert create_calls and display_calls
    assert np.allclose(create_calls[0][1], 0.5)
    assert create_calls[0][2] is not None
    assert events.index("build_send_overlay") < events.index(
        "create_phase_from_array"
    )
    assert events.index("create_phase_from_array") < events.index("display_data")
    # 代理层：create_phase_from_array 先得 10，再叠加底相位 5 → 15，最后才 display_data
    assert np.all(display_calls[0][1] == 15)
    assert display_calls[0][2] is None  # display_data(gray) 直接调用，不指定槽位
    assert np.all(fake.displayed_gray == 15)
    handle = state.handle
    assert isinstance(handle, OverlaidSantec)
    assert handle.overlay.has_base is True
    assert np.all(handle.overlay.base_gray == 5)
    assert fake.calls_of("set_phase_overlay")[-1] == ("set_phase_overlay", None)
    assert fake.calls_of("set_base_phase")[-1] == ("set_base_phase", None)

    # 调用方传错形状/转换失败时转中文异常；未连接时直接报未连接
    with pytest.raises(RuntimeError, match="生成并下发相位失败"):
        controller.send_phase(np.zeros(4, dtype=np.float64))
    fake.failures["create_phase_from_array"] = RuntimeError("转换失败")
    with pytest.raises(RuntimeError, match="生成并下发相位失败") as excinfo:
        controller.send_phase(phase)
    assert "转换失败" in str(excinfo.value)

    disconnected = OpenLoopSlmController()
    with pytest.raises(RuntimeError, match="未连接"):
        disconnected.send_phase(phase)
