"""离线自检: locate_zero_center_20261203 (默认只打印清单, 不碰设备)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.slm import locate_zero_center_20261203 as locator


class FakeSLM:
    """鸭子类型 SLM: 只实现 locate 脚本用到的入口."""

    def __init__(self) -> None:
        self.Panel_Res = (1920, 1200)
        self.writes: list[tuple[np.ndarray, int, float]] = []
        self.closed = False

    def __enter__(self) -> "FakeSLM":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.closed = True

    def get_displayed_memory_number(self) -> int:
        return 3

    def display_data(
        self,
        pattern: np.ndarray,
        memory_number: int,
        wait_time_s: float = 0.0,
    ) -> None:
        self.writes.append((pattern.copy(), memory_number, wait_time_s))


class FakeCamera:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = frames
        self.index = 0
        self.closed = False

    def __enter__(self) -> "FakeCamera":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.closed = True

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True) -> np.ndarray:
        frame = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return frame

    def get_exposure_time_ms(self) -> float:
        return 0.05

    def effective_full_scale(self, img: np.ndarray) -> float:
        return 255.0


class _RecordingLock:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.path = Path("fake-bench.lock")

    def acquire(self, timeout: float = 0.0, **_kwargs: Any) -> bool:
        self.events.append("acquire")
        return True

    def release(self) -> None:
        self.events.append("release")

    def holder(self) -> str:
        return "none"


def _frames(center: tuple[int, int], n: int = 3) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for _ in range(n):
        frame = np.full((64, 80), 3.0, dtype=np.float64)
        frame[center] = 200.0
        frames.append(frame)
    return frames


# ── 纯判据 ─────────────────────────────────────────────────────────────────


def test_per_frame_centers_and_consistency() -> None:
    frames = _frames((10, 20))
    centers = locator.per_frame_centers(frames)
    assert centers == [(10, 20), (10, 20), (10, 20)]
    assert locator.centers_consistent(centers, 20.0) is True
    assert locator.consensus_center(centers) == (10, 20)

    # 单帧漂移 25px (>20) → 不一致.
    bad = [(10, 20), (10, 20), (10, 45)]
    assert locator.centers_consistent(bad, 20.0) is False
    assert locator.centers_consistent(bad, 30.0) is True
    assert locator.centers_consistent([(10, 20)], 20.0) is False


def test_per_frame_argmax_returns_row_col() -> None:
    frame = np.zeros((12, 16))
    frame[7, 11] = 99.0
    assert locator.per_frame_centers([frame]) == [(7, 11)]


# ── plan-only 模式不碰设备 ─────────────────────────────────────────────────


def test_main_plan_only_prints_checklist_and_touches_no_device(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """默认调用绝不进入设备工厂 (即便有人注入也会被调用就报错)."""

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("plan-only 不应打开设备")

    monkeypatch.setattr(locator, "locate_zero_center", _boom)
    rc = locator.main([])
    assert rc == 0
    out = capsys.readouterr().out
    assert "实验前检查清单" in out
    assert "--execute" in out
    assert "20 px" in out


# ── 注入设备的执行路径 ────────────────────────────────────────────────────


def test_locate_zero_center_with_injected_devices(tmp_path: Path) -> None:
    slm = FakeSLM()
    cam = FakeCamera(_frames((11, 22)))
    lock = _RecordingLock()
    payload = locator.locate_zero_center(
        out_dir=tmp_path,
        slm_factory=lambda _cfg: slm,
        camera_factory=lambda _cfg: cam,
        lock_factory=lambda: lock,
        max_distance_px=20.0,
    )
    assert payload["row_col"] == [11, 22]
    assert payload["col_row"] == [22, 11]
    assert payload["per_frame"] == [[11, 22]] * 3
    assert payload["consistent"] is True
    assert payload["exposure_ms"] == pytest.approx(0.05)
    assert payload["full_scale"] == pytest.approx(255.0)
    assert payload["saturated"] == []

    # 相机、SLM 关闭, 锁释放.
    assert cam.closed is True
    assert slm.closed is True
    assert lock.events == ["acquire", "release"]

    saved = json.loads((tmp_path / "zero_center.json").read_text(encoding="utf-8"))
    assert saved == payload
    npz = np.load(tmp_path / "zero_center_frames.npz")
    assert npz["frames"].shape == (3, 64, 80)


def test_locate_zero_center_rejects_inconsistent_centers(tmp_path: Path) -> None:
    frames = _frames((11, 22))
    frames[2] = np.full((64, 80), 3.0)
    frames[2][11, 60] = 200.0  # 漂移 38px
    slm = FakeSLM()
    cam = FakeCamera(frames)
    with pytest.raises(RuntimeError, match="不一致"):
        locator.locate_zero_center(
            out_dir=tmp_path,
            slm_factory=lambda _cfg: slm,
            camera_factory=lambda _cfg: cam,
            max_distance_px=20.0,
        )
    assert cam.closed is True  # 失败也保证关设备
    saved = json.loads((tmp_path / "zero_center.json").read_text(encoding="utf-8"))
    assert saved["consistent"] is False
