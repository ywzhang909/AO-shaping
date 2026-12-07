"""固定曝光锁在采集主循环里的接线 (假设备端到端)。

为什么需要这一层
----------------
``_cap_locked_setting`` 只覆盖「一张成片怎么判」。真正会浪费实验窗口的是**接线**:
``--exposure-lock-ms`` 有没有真的生效、``auto`` 是不是只在首个探针上跑一次阶梯、
每条探针的曝光是否被钉在同一个值、manifest/config 里的出处字段是否落盘。这些
都只有把 ``capture.capture`` 完整跑一遍才看得见。

设备用 ``sys.modules`` 假模块注入 (与
``tests/ao_shaping/scripts/test_capture_s1_mapping_disambiguation_20261124.py`` 同一
做法): ``capture()`` 内部的相机/SLM/曝光阶梯都是函数内惰性导入, 所以在
``sys.modules`` 里放一个同名模块就能整段替掉, 不需要打开任何真设备。
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ao_shaping.tools.slm.transfer import capture as capture_mod
from ao_shaping.tools.slm.transfer.capture import capture

GRID = 32
PROBES = [
    "reference_start",
    "ramp_x_64_-1",
    "ramp_x_64_1",
    "ramp_y_64_-1",
    "ramp_y_64_1",
    "reference_end",
]


class _FakeCam:
    """亮度严格正比于曝光的相机; 光斑 3 px 高斯, 12-bit 量程。"""

    def __init__(self, seed_ms: float = 0.066) -> None:
        self.bit_depth = 12
        self.exposure_ms = float(seed_ms)
        self.exposures: list[float] = []
        self.closed = False

    def open(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def _full_scale(self) -> float:
        return 4095.0

    def reset_exposure_time(self, value: float) -> None:
        self.exposure_ms = float(value)
        self.exposures.append(float(value))

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        yy, xx = np.mgrid[:48, :64]
        r2 = (xx - 32.0) ** 2 + (yy - 24.0) ** 2
        amplitude = min(3.0e4 * self.exposure_ms, 3900.0)
        frame = 60.0 + amplitude * np.exp(-r2 / (2 * 3.0**2))
        return np.clip(frame, 0, 4095).astype(np.uint16)


class _FakeSLM:
    serial_number = "FAKE-SLM"

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def set_phase_overlay(self, value: object) -> None:
        pass

    def create_phase_from_array(self, panel: np.ndarray) -> np.ndarray:
        return np.zeros(np.asarray(panel).shape, dtype=np.uint8)

    def display_data(self, gray: np.ndarray) -> None:
        pass


def _install_fakes(monkeypatch, cam: _FakeCam, *, ladder_ms: float | None) -> list[float]:
    """装假设备; 返回阶梯被调用的次数记录 (``None`` 表示不该被调用)。"""
    ladder_calls: list[float] = []

    ccd = types.ModuleType("ao_shaping.drivers.ccd.common")
    ccd.create_camera = lambda *a, **k: cam
    ccd.get_camera_exposure_ms = lambda device: device.exposure_ms
    ccd.get_camera_exposure_range = lambda device: (0.05, 10.0)
    monkeypatch.setitem(sys.modules, "ao_shaping.drivers.ccd.common", ccd)

    santec = types.ModuleType("ao_shaping.drivers.slm.santec")
    santec.Santec = lambda **kwargs: _FakeSLM()
    monkeypatch.setitem(sys.modules, "ao_shaping.drivers.slm.santec", santec)

    hardware = types.ModuleType("ao_shaping.tools.slm.transfer.hardware")

    class _Opened:
        def __init__(self, device: object) -> None:
            self.device = device

        def __enter__(self):
            opener = getattr(self.device, "open", None)
            if callable(opener):
                opener()
            return self.device

        def __exit__(self, *exc):
            closer = getattr(self.device, "close", None)
            if callable(closer):
                closer()
            return False

    hardware.opened_device = _Opened
    hardware.prepare_camera_sdk = lambda camera: None
    hardware.DeviceOpenError = RuntimeError
    monkeypatch.setitem(sys.modules, "ao_shaping.tools.slm.transfer.hardware", hardware)

    def fake_adapt(setter, reader, **kwargs):
        from ao_shaping.tools.slm.panel.exposure_adapt import ExposureSetting

        ladder_calls.append(float(kwargs.get("start_ms") or 0.0))
        assert ladder_ms is not None, "ladder must not run under an explicit lock"
        setter(float(ladder_ms))
        return ExposureSetting(
            exposure_ms=float(ladder_ms),
            peak=2000.0,
            fraction=2000.0 / 4095.0,
            status="ok",
            reads=1,
        )

    probe = sys.modules["ao_shaping.tools.slm.panel.focus_probe"]
    monkeypatch.setattr(probe, "adapt_exposure", fake_adapt)

    # 光路检查不是本测试的对象 (它自带 0.05/0.4/3.2 ms 三档扫描), 直接放行。
    monkeypatch.setattr(
        capture_mod, "verify_light", lambda *a, **k: {"ok": True, "peak": 1000.0}
    )
    # 曝光策略缓存落在 data/.cache 里 (跨会话共享), 测试不许改它 —— 否则这台机器的
    # 下一次 ``--exposure-ms auto`` 会从测试用的假曝光起步。
    monkeypatch.setattr(capture_mod, "record_effective_exposure", lambda *a, **k: None)
    monkeypatch.setattr(capture_mod.time, "sleep", lambda seconds: None)
    return ladder_calls


def _namespace(out: Path, lock) -> SimpleNamespace:
    return SimpleNamespace(
        out=out,
        execute=True,
        camera="daheng",
        cam_id=0,
        bit_depth=12,
        slm_number=1,
        grid=GRID,
        ramp_periods=(64,),
        count=0,
        frames=3,
        seed=20261201,
        exposure_max_steps=6,
        exposure_ms=0.066,
        exposure_lock_ms=lock,
        save_dataset=True,
        device=None,
        checkpoint=None,
    )


def test_an_explicit_lock_never_runs_the_ladder_and_pins_every_probe(
    monkeypatch, tmp_path
):
    cam = _FakeCam()
    ladder_calls = _install_fakes(monkeypatch, cam, ladder_ms=None)
    out = tmp_path / "run"

    capture(_namespace(out, 0.09))

    assert ladder_calls == []  # 一次阶梯都不跑
    assert cam.exposures == [0.09] * len(PROBES)  # 每条探针都重新钉死在同一值
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [row["label"] for row in manifest] == PROBES
    assert [round(row["exposure_ms"], 6) for row in manifest] == [0.09] * len(PROBES)
    assert [round(row["exposure_locked_ms"], 6) for row in manifest] == [0.09] * len(
        PROBES
    )
    # status 仍是 "ok": 下游 fit.valid 只认这一个可用值。
    assert {row["exposure_setting"]["status"] for row in manifest} == {"ok"}
    # 锁定模式没有阶梯读帧, 不伪造阶梯证据。
    assert all(row["exposure_probe_clocks"] == [] for row in manifest)
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["exposure_lock_ms"] == pytest.approx(0.09)


def test_auto_locks_on_the_first_probe_and_reuses_it(monkeypatch, tmp_path):
    cam = _FakeCam()
    ladder_calls = _install_fakes(monkeypatch, cam, ladder_ms=0.066)
    out = tmp_path / "run"

    capture(_namespace(out, "auto"))

    assert len(ladder_calls) == 1  # 只有 reference_start 走了阶梯
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [row["label"] for row in manifest] == PROBES
    # 参考探针是阶梯选出来的 (没有 exposure_locked_ms), 其余 5 条被钉在 0.066。
    assert "exposure_locked_ms" not in manifest[0]
    assert [round(row["exposure_ms"], 6) for row in manifest] == [0.066] * len(PROBES)
    assert [round(row["exposure_locked_ms"], 6) for row in manifest[1:]] == [
        0.066
    ] * (len(PROBES) - 1)
