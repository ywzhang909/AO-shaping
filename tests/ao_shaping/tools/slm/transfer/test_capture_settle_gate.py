"""采集入口稳定门 (冻结判据 §3.1/§3.3) 的接线与落盘字段。

为什么需要这一层
-----------------
``wait_for_settle`` 只回答「这一次写相位后面板稳没稳」。真正会悄悄坏掉的是**接线**:
写相位后有没有在 ````display_data`` 之后、接受均值帧之前真的跑稳定门; 稳定门读的
帧是否被误当成正式均值帧 (探针帧预算被改); 没稳住时会不会静默接受; manifest/config
能否区分稳定与不稳定行。这些都只有把 ``capture.capture`` 完整跑一遍才看得见。

设备用 ``sys.modules`` 假模块注入 (与 ``test_capture_exposure_lock_loop.py`` 同一
做法): ``capture()`` 内部的相机/SLM/曝光阶梯都是函数内惰性导入, 所以放一个同名
模块进 ``sys.modules`` 就能整段替掉, 不打开任何真设备。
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
from ao_shaping.tools.slm.transfer import fit
from ao_shaping.tools.slm.transfer.capture import (
    SETTLE_DISCARD,
    SETTLE_MAX_WAIT_S,
    SETTLE_N_STABLE,
    SETTLE_TOL,
    capture,
)

GRID = 32
PROBES = [
    "reference_start",
    "ramp_x_64_-1",
    "ramp_x_64_1",
    "ramp_y_64_-1",
    "ramp_y_64_1",
    "reference_end",
]


class _ScriptedCam:
    """每次 ``display_data`` 重置的帧脚本: 前 N 帧乱, 之后稳定。

    乱帧同时改峰值与宽度 (3 个一循环), 任何一项都超出 ``stable_tol`` —— 只改一项
    的脚本会让四读数一致判据的另一个分支漏测。
    """

    _DRIFT = ((300.0, 2.0), (900.0, 3.0), (1500.0, 4.0))
    _STABLE = (1500.0, 3.0)

    def __init__(self, *, seed_ms: float = 0.09) -> None:
        self.bit_depth = 12
        self.exposure_ms = float(seed_ms)
        self.exposures: list[float] = []
        self.closed = False
        self.calls = 0
        self.drift_frames = 0
        #: 每次 ``display_data`` (光路检查一次 + 每条探针一次) 起始的乱帧数;
        #: 空则全部稳定。首项对应光路检查的那次平场显示。
        self.drift_plan: list[int] = []

    def open(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def _full_scale(self) -> float:
        return 4095.0

    def reset_exposure_time(self, value: float) -> None:
        self.exposure_ms = float(value)
        self.exposures.append(float(value))

    def display_written(self) -> None:
        """SLM 刚写完一帧: 帧脚本从头开始, 乱帧数取自计划。"""
        self.calls = 0
        self.drift_frames = self.drift_plan.pop(0) if self.drift_plan else 0

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        index = self.calls
        self.calls += 1
        if index < self.drift_frames:
            peak, sigma = self._DRIFT[index % len(self._DRIFT)]
        else:
            peak, sigma = self._STABLE
        yy, xx = np.mgrid[:48, :64]
        r2 = (xx - 32.0) ** 2 + (yy - 24.0) ** 2
        frame = 60.0 + peak * np.exp(-r2 / (2 * sigma**2))
        return np.clip(frame, 0, 4095).astype(np.uint16)


class _FakeSLM:
    serial_number = "FAKE-SLM"

    def __init__(self, cam: _ScriptedCam) -> None:
        self._cam = cam

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def set_phase_overlay(self, value: object) -> None:
        pass

    def create_phase_from_array(self, panel: np.ndarray) -> np.ndarray:
        return np.zeros(np.asarray(panel).shape, dtype=np.uint8)

    def display_data(self, gray: np.ndarray) -> None:
        self._cam.display_written()


def _install_fakes(monkeypatch, cam: _ScriptedCam) -> None:
    ccd = types.ModuleType("ao_shaping.drivers.ccd.common")
    ccd.create_camera = lambda *a, **k: cam
    ccd.get_camera_exposure_ms = lambda device: device.exposure_ms
    ccd.get_camera_exposure_range = lambda device: (0.05, 10.0)
    monkeypatch.setitem(sys.modules, "ao_shaping.drivers.ccd.common", ccd)

    santec = types.ModuleType("ao_shaping.drivers.slm.santec")
    santec.Santec = lambda **kwargs: _FakeSLM(cam)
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

    # 光路检查自带 0.05/0.4/3.2 ms 三档扫描, 不是本测试的对象。
    monkeypatch.setattr(
        capture_mod, "verify_light", lambda *a, **k: {"ok": True, "peak": 1000.0}
    )
    # 曝光策略缓存跨会话共享, 测试不许改这台机器的下一次 auto 起点。
    monkeypatch.setattr(capture_mod, "record_effective_exposure", lambda *a, **k: None)
    # min_wait 的 0.3 s 地板不改变判据, 只拖慢测试; ``time`` 是共享模块, 稳定门里
    # 的 sleep 同样被跳过。
    monkeypatch.setattr(capture_mod.time, "sleep", lambda seconds: None)


def _namespace(out: Path, *, gate: bool = True, max_wait_s: float = 0.0,
               discard: int = SETTLE_DISCARD,
               n_stable: int = SETTLE_N_STABLE) -> SimpleNamespace:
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
        exposure_ms=0.09,
        exposure_lock_ms=0.09,
        save_dataset=True,
        settle_gate=gate,
        settle_n_stable=n_stable,
        settle_tol=SETTLE_TOL,
        settle_max_wait_s=max_wait_s,
        settle_discard=discard,
        device=None,
        checkpoint=None,
    )


def _manifest(out: Path) -> list[dict]:
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def _config(out: Path) -> dict:
    return json.loads((out / "config.json").read_text(encoding="utf-8"))


def test_no_settle_gate_keeps_the_historical_rows(monkeypatch, tmp_path):
    """``--no-settle-gate`` 退回历史行为: 不跑判据, 行里没有 settle 字段。"""
    cam = _ScriptedCam()
    _install_fakes(monkeypatch, cam)
    out = tmp_path / "no_gate"

    capture(_namespace(out, gate=False))

    manifest = _manifest(out)
    assert [row["label"] for row in manifest] == PROBES
    for row in manifest:
        assert "settle" not in row
        assert "stable" not in row
        assert len(row["frames"]) == 3
    assert _config(out)["settle_gate"]["enabled"] is False


def test_an_unsettled_probe_is_saved_but_marked_unstable(monkeypatch, tmp_path):
    """没稳住不静默接受: 行带 settle.settled=false / stable=false, 正式均值帧不丢。"""
    cam = _ScriptedCam()
    cam.drift_plan = [0, 100]  # 光路检查稳定; 第一条探针全程在漂, 其余稳定
    _install_fakes(monkeypatch, cam)
    out = tmp_path / "timeout"

    capture(_namespace(out, max_wait_s=0.0))

    manifest = _manifest(out)
    row = manifest[0]
    assert row["stable"] is False
    assert row["settle"]["settled"] is False
    assert row["settle"]["reason"] == "timeout"
    assert row["settle"]["n_stable"] == SETTLE_N_STABLE
    # 稳定门读的帧是丢弃探针; 正式均值仍是 args.frames = 3 帧。
    assert len(row["frames"]) == 3
    assert row["frames"][-1]["exposure_ms"] == pytest.approx(0.09)
    # max_wait_s=0 的第一个读数即到期: 这是「判据没等到一致」而不是拿到成片。
    assert row["settle"]["n_probes"] >= 1


def test_a_drifting_then_steady_probe_settles(monkeypatch, tmp_path):
    """前 2 帧乱、3+ 帧稳: 稳定门报 stable, 行里带判据数字。"""
    cam = _ScriptedCam()
    cam.drift_plan = [0, 2]  # 光路检查稳定; 第一条探针前 2 帧乱
    _install_fakes(monkeypatch, cam)
    out = tmp_path / "stable"

    capture(_namespace(out, discard=0, max_wait_s=6.0))

    row = _manifest(out)[0]
    assert row["stable"] is True
    assert row["settle"]["settled"] is True
    assert row["settle"]["reason"] == "stable"
    # 2 帧乱 + 3 帧一致 = 第 5 个读数过门。
    assert row["settle"]["n_probes"] == 5
    assert row["settle"]["n_stable"] == SETTLE_N_STABLE
    assert row["settle"]["fwhm_px"] > 0.0
    assert row["settle"]["centroid_x"] == pytest.approx(32.0, abs=0.5)
    assert len(row["frames"]) == 3


def test_settle_verdict_is_recorded_and_the_row_stays_usable(monkeypatch, tmp_path):
    """config/manifest 字段齐备; 稳定与否都还是 ``fit.valid`` 可用的样片。"""
    cam = _ScriptedCam()
    cam.drift_plan = [0, 100]
    _install_fakes(monkeypatch, cam)
    unstable_out = tmp_path / "unstable"
    capture(_namespace(unstable_out, max_wait_s=0.0))

    gate = _config(unstable_out)["settle_gate"]
    assert gate["enabled"] is True
    assert gate["n_stable"] == SETTLE_N_STABLE == 3
    assert gate["stable_tol"] == SETTLE_TOL == 0.02
    assert gate["max_wait_s"] == 0.0
    assert gate["n_discard"] == SETTLE_DISCARD == 3
    assert gate["min_wait_s"] > 0.0

    unstable = _manifest(unstable_out)[0]
    assert unstable["stable"] is False
    assert set(unstable["settle"]) == {
        "settled",
        "reason",
        "n_probes",
        "n_stable",
        "waited_s",
        "peak",
        "fwhm_px",
        "centroid_x",
        "centroid_y",
    }
    stable_out = tmp_path / "stable"
    capture(_namespace(stable_out, max_wait_s=6.0))
    stable = _manifest(stable_out)[0]
    assert stable["stable"] is True
    # 键名是 settle 而非顶层 settled: fit.valid 不因采集入口的判读把样片推出拟合。
    assert fit.valid(unstable, full_scale=4095.0) is True
    assert fit.valid(stable, full_scale=4095.0) is True


def test_defaults_match_the_frozen_criterion():
    assert (SETTLE_N_STABLE, SETTLE_TOL, SETTLE_MAX_WAIT_S, SETTLE_DISCARD) == (
        3,
        0.02,
        6.0,
        3,
    )


def test_cli_accepts_and_defaults_the_settle_arguments(monkeypatch, tmp_path):
    seen: dict = {}
    monkeypatch.setattr(capture_mod, "capture", lambda args: seen.update(vars(args)))

    monkeypatch.setattr(
        sys,
        "argv",
        ["capture", "--out", str(tmp_path / "defaults"), "--execute"],
    )
    capture_mod.main()
    assert seen["settle_gate"] is True
    assert seen["settle_n_stable"] == 3
    assert seen["settle_tol"] == 0.02
    assert seen["settle_max_wait_s"] == 6.0
    assert seen["settle_discard"] == 3

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "capture",
            "--out",
            str(tmp_path / "overridden"),
            "--execute",
            "--settle-n-stable",
            "5",
            "--settle-tol",
            "0.03",
            "--settle-max-wait-s",
            "2.5",
            "--settle-discard",
            "1",
            "--no-settle-gate",
        ],
    )
    capture_mod.main()
    assert seen["settle_n_stable"] == 5
    assert seen["settle_tol"] == pytest.approx(0.03)
    assert seen["settle_max_wait_s"] == pytest.approx(2.5)
    assert seen["settle_discard"] == 1
    assert seen["settle_gate"] is False
