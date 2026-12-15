from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from scripts.slm import zero_order_suppression_pair_20261215 as probe


@pytest.fixture(scope="module")
def real_design() -> dict:
    return probe.run_design_check(probe.V4_DIR, out_path=None)


def _device_args(out_dir: Path, **overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "v4_dir": probe.V4_DIR,
        "out_dir": out_dir,
        "slm_number": 1,
        "cam_type": "daheng",
        "cam_id": 0,
        "exposure_ms": probe.FROZEN_EXPOSURE_MS,
        "frames": probe.FRAMES_PER_SHAPE_METHOD,
        "wait_until_idle": 900.0,
        "post_acquire_delay_s": 210.0,
        "settle_s": 0.5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeLock:
    def __init__(self) -> None:
        self.released = False
        self.wait_s: float | None = None
        self.acquired_after_sleep_210 = False

    def release(self) -> None:
        self.released = True


class FakeSLM:
    def __init__(self) -> None:
        self.displayed: list[np.ndarray] = []
        self.closed = False

    def display_data(self, gray: np.ndarray) -> None:
        self.displayed.append(np.asarray(gray).copy())

    def close(self) -> None:
        self.closed = True


class FakeCam:
    def __init__(self, exposure_ms: float) -> None:
        self.exposure_ms = float(exposure_ms)
        self.opened = False
        self.closed = False
        self.reset_calls: list[float] = []

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True

    def reset_exposure_time(self, ms: float) -> float:
        self.exposure_ms = float(ms)
        self.reset_calls.append(float(ms))
        return self.exposure_ms

    def get_exposure_time_ms(self) -> float:
        return self.exposure_ms


def _install_fake_device(
    monkeypatch: pytest.MonkeyPatch,
    out_dir: Path,
    *,
    frames_factory: object | None = None,
    metrics_factory: object | None = None,
) -> dict[str, object]:
    seq = probe.planned_sequence()
    lock = FakeLock()
    slm = FakeSLM()
    cam = FakeCam(probe.FROZEN_EXPOSURE_MS)
    sleeps: list[float] = []
    state: dict[str, object] = {
        "lock": lock,
        "slm": slm,
        "cam": cam,
        "sleeps": sleeps,
        "config_before_lock": False,
        "config_before_open": False,
        "open_after_210": False,
    }

    def fake_acquire(wait_s: float) -> FakeLock:
        state["config_before_lock"] = (out_dir / "config.json").is_file()
        lock.wait_s = wait_s
        lock.acquired_after_sleep_210 = 210.0 in sleeps
        return lock

    def fake_open_slm(slm_number: int) -> FakeSLM:
        state["config_before_open"] = (out_dir / "config.json").is_file()
        state["open_after_210"] = 210.0 in sleeps
        return slm

    counter = {"i": 0}

    def default_frames(cam_obj: object) -> np.ndarray:
        idx = counter["i"]
        counter["i"] += 1
        return np.full((8, 8), idx + 1, dtype=np.uint16)

    def default_metrics(
        frame: np.ndarray,
        camera_xy: np.ndarray,
        objective: object,
        frozen: dict,
        shape: str,
    ) -> dict:
        idx = int(np.asarray(frame).max()) - 1
        method = seq[idx]["method"]
        if method == "net_tto":
            return {
                "ee_roi": 0.5,
                "cv": 0.2,
                "target_pearson": 0.5,
                "zero_order_fraction": 0.008,
            }
        return {
            "ee_roi": 0.4,
            "cv": 0.3,
            "target_pearson": 0.4,
            "zero_order_fraction": 0.010,
        }

    monkeypatch.setattr(probe, "run_design_check", lambda *a, **k: real_design_cache[0])
    monkeypatch.setattr(probe, "_acquire_device_lock", fake_acquire)
    monkeypatch.setattr(probe, "_open_slm", fake_open_slm)
    monkeypatch.setattr(
        probe, "_create_camera_driver", lambda cam_type, cam_id, exposure_ms: cam
    )
    monkeypatch.setattr(
        probe,
        "_load_needed_plates",
        lambda design: {
            (shape, method): np.zeros((8, 8), dtype=np.uint16)
            for shape in probe.SHAPES
            for method in probe.METHODS
        },
    )
    monkeypatch.setattr(
        probe,
        "_load_measurement_context",
        lambda design: {
            "camera_xy": np.zeros((2, 2)),
            "frozen_denominators": {},
            "objectives": {shape: None for shape in probe.SHAPES},
            "geometry": {"software_window_bounds": {"x_min": 0, "x_max": 1, "y_min": 0, "y_max": 1}},
        },
    )
    monkeypatch.setattr(probe, "_window_peak", lambda frame, bounds: int(frame.max()))
    monkeypatch.setattr(probe, "_metrics_for_frame", metrics_factory or default_metrics)
    monkeypatch.setattr(probe, "_read_frame", frames_factory or default_frames)
    monkeypatch.setattr(probe.time, "sleep", lambda seconds: sleeps.append(float(seconds)))
    monkeypatch.setattr(
        probe,
        "FROZEN_GEOMETRY",
        {**probe.FROZEN_GEOMETRY, "ccd_shape_hw": [8, 8]},
    )
    return state


real_design_cache: list[dict] = []


@pytest.fixture(autouse=True)
def _fill_design_cache(real_design: dict) -> None:
    real_design_cache[:] = [real_design]


# --------------------------------------------------------------------------- #
# design-check
# --------------------------------------------------------------------------- #
def test_design_check_real_structure_passes_read_only(tmp_path: Path) -> None:
    watched = [
        probe.V4_DIR / "comparison_plan_v4.json",
        probe.V4_DIR / "formal_capture" / "frozen_config.json",
        probe.V4_DIR / "formal_capture" / "analysis_v4.json",
        probe.V4_DIR / "formal_capture" / "capture_manifest.json",
    ]
    before = {str(path): probe.sha256_file(path) for path in watched}
    out_path = tmp_path / "zero_order_design_check.json"
    result = probe.run_design_check(probe.V4_DIR, out_path=out_path)
    assert result["pass"] is True
    assert result["status"] == "DESIGN_CHECK_PASS"
    assert result["checks"]["same_geometry"]["pass"] is True
    assert result["checks"]["same_exposure"]["pass"] is True
    assert result["checks"]["plates_sha"]["pass"] is True
    assert result["checks"]["sources"]["pass"] is True
    assert result["checks"]["no_blaze"]["pass"] is True
    ref = result["reference_v4"]
    assert ref["zero_order_ratio"] == pytest.approx(0.8162998862904356, rel=1e-9)
    assert result["frozen"]["no_blaze"] is True
    assert out_path.is_file()
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["pass"] is True
    assert {str(p): probe.sha256_file(p) for p in watched} == before


def test_design_check_fails_on_plate_sha_mismatch(tmp_path: Path) -> None:
    tmp_v4 = tmp_path / "v4"
    formal = tmp_v4 / "formal_capture"
    formal.mkdir(parents=True)
    for src, dst in (
        (probe.V4_DIR / "comparison_plan_v4.json", tmp_v4 / "comparison_plan_v4.json"),
        (probe.V4_DIR / "formal_capture" / "frozen_config.json", formal / "frozen_config.json"),
        (probe.V4_DIR / "formal_capture" / "analysis_v4.json", formal / "analysis_v4.json"),
        (probe.V4_DIR / "formal_capture" / "capture_manifest.json", formal / "capture_manifest.json"),
    ):
        shutil.copy2(src, dst)
    plan = json.loads((tmp_v4 / "comparison_plan_v4.json").read_text(encoding="utf-8"))
    plan["plates"]["star_net_tto"]["gray_sha256"] = "0" * 64
    (tmp_v4 / "comparison_plan_v4.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_path = tmp_path / "design_fail.json"
    result = probe.run_design_check(tmp_v4, out_path=out_path)
    assert result["pass"] is False
    assert result["status"] == "DESIGN_CHECK_FAIL"
    assert result["checks"]["plates_sha"]["pass"] is False
    assert any("SHA" in error for error in result["errors"])
    assert json.loads(out_path.read_text(encoding="utf-8"))["pass"] is False


# --------------------------------------------------------------------------- #
# dry-run
# --------------------------------------------------------------------------- #
def test_dry_run_has_no_device_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("dry-run 不得调用设备/锁")

    monkeypatch.setattr(probe, "run_design_check", lambda *a, **k: real_design_cache[0])
    monkeypatch.setattr(probe, "_acquire_device_lock", forbidden)
    monkeypatch.setattr(probe, "_open_slm", forbidden)
    monkeypatch.setattr(probe, "_create_camera_driver", forbidden)
    monkeypatch.setattr(probe, "_open_camera", forbidden)
    monkeypatch.setattr(probe, "_read_frame", forbidden)
    out_path = tmp_path / "dryrun.json"
    device_dir = tmp_path / "device_dir"
    payload = probe.run_dry_run(out_path=out_path, out_dir=device_dir)
    assert payload["device_actions_performed"] is False
    assert payload["design_check_pass"] is True
    assert payload["expected_frames"] == 20
    assert len(payload["preflight_checklist"]) >= 7
    command = payload["next_on_site_command"]
    assert "--device" in command
    assert "--wait-until-idle 900" in command
    assert "--post-acquire-delay-s 210" in command
    assert not device_dir.exists()
    assert out_path.is_file()
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["next_on_site_command"] == command
    assert written["device_actions_performed"] is False


# --------------------------------------------------------------------------- #
# 冻结配置与非空目录拒绝
# --------------------------------------------------------------------------- #
def test_config_freezes_exposure_geometry_gates_and_sources(
    tmp_path: Path, real_design: dict
) -> None:
    args = _device_args(tmp_path / "out")
    config = probe._build_config(real_design, args, tmp_path / "out")
    frozen = config["frozen"]
    assert frozen["exposure_ms"] == 1.2
    assert frozen["flat_exposure_ms"] == 0.022
    assert frozen["flat_extrapolation_factor"] == pytest.approx(1.2 / 0.022)
    assert frozen["frames_per_shape_method"] == 5
    assert frozen["shapes"] == ["star", "cross"]
    assert frozen["methods"] == ["net_tto", "transfer"]
    assert frozen["no_blaze"] is True
    assert set(frozen["plates"]) == set(probe.USED_PLATE_KEYS)
    assert config["gates"]["zero_order_ratio_lt"] == 0.90
    assert config["gates"]["saturation_px"] == 0
    assert set(config["sources"]["sha256"]) == {
        "comparison_plan_v4.json",
        "frozen_config.json",
        "analysis_v4.json",
        "capture_manifest.json",
    }
    assert len(config["sequence"]) == 20
    with pytest.raises(legacy.CaptureHardStop, match="曝光"):
        probe._validate_device_args(_device_args(tmp_path / "out", exposure_ms=1.3))
    with pytest.raises(legacy.CaptureHardStop, match="帧数"):
        probe._validate_device_args(_device_args(tmp_path / "out", frames=6))


def test_non_empty_output_dir_is_refused_before_device_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    marker = out_dir / "keep.txt"
    marker.write_text("do not overwrite", encoding="utf-8")

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("非空目录拒绝时不得打开设备/取锁")

    monkeypatch.setattr(probe, "run_design_check", lambda *a, **k: real_design_cache[0])
    monkeypatch.setattr(probe, "_acquire_device_lock", forbidden)
    monkeypatch.setattr(probe, "_open_slm", forbidden)
    monkeypatch.setattr(probe, "_create_camera_driver", forbidden)
    with pytest.raises(FileExistsError, match="非空"):
        probe.run_device(_device_args(out_dir))
    assert marker.read_text(encoding="utf-8") == "do not overwrite"
    assert sorted(p.name for p in out_dir.iterdir()) == ["keep.txt"]


# --------------------------------------------------------------------------- #
# 门比较逻辑
# --------------------------------------------------------------------------- #
def _gate_row(
    *,
    ee: float = 0.5,
    cv: float = 0.2,
    pearson: float = 0.5,
    zero: float = 0.008,
) -> dict[str, float]:
    return {
        "ee_roi": ee,
        "cv": cv,
        "target_pearson": pearson,
        "zero_order_fraction": zero,
    }


def test_gate_ratio_exactly_0_90_fails() -> None:
    net = [_gate_row(zero=0.009)]
    transfer = [_gate_row(zero=0.010)]
    result = probe.evaluate_gate(net, transfer)
    assert result["zero_order_ratio"] == pytest.approx(0.90)
    assert result["checks"]["zero_order_ratio_lt_0_90"] is False
    assert result["pass"] is False


def test_gate_ratio_0_85_passes_when_non_inferior() -> None:
    net = [_gate_row(zero=0.0085)]
    transfer = [_gate_row(zero=0.010)]
    result = probe.evaluate_gate(net, transfer)
    assert result["zero_order_ratio"] == pytest.approx(0.85)
    assert result["pass"] is True


@pytest.mark.parametrize(
    "net_overrides,expected_check",
    [
        ({"ee": 0.3}, "ee_roi_not_worse"),
        ({"pearson": 0.3}, "target_pearson_not_worse"),
        ({"cv": 0.4}, "core_cv_not_worse"),
    ],
)
def test_gate_fails_when_any_non_inferiority_metric_worse(
    net_overrides: dict[str, float], expected_check: str
) -> None:
    net = [_gate_row(zero=0.008, **net_overrides)]
    transfer = [_gate_row(zero=0.010)]
    result = probe.evaluate_gate(net, transfer)
    assert result["checks"][expected_check] is False
    assert result["pass"] is False


def test_gate_fails_on_consistency_or_saturation_violation() -> None:
    net = [_gate_row(zero=0.008)]
    transfer = [_gate_row(zero=0.010)]
    assert probe.evaluate_gate(net, transfer, saturated_px=1)["pass"] is False
    assert probe.evaluate_gate(net, transfer, same_exposure=False)["pass"] is False
    assert probe.evaluate_gate(net, transfer, same_frame_count=False)["pass"] is False
    assert probe.evaluate_gate(net, transfer, same_plates_sha=False)["pass"] is False


# --------------------------------------------------------------------------- #
# 设备路径（fake，无真实设备）
# --------------------------------------------------------------------------- #
def test_open_camera_passes_exposure_to_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, float] = {}

    def make_cam(cam_type: str, cam_id: int, exposure_ms: float) -> FakeCam:
        seen["create_exposure"] = exposure_ms
        return FakeCam(exposure_ms)

    monkeypatch.setattr(probe, "_create_camera_driver", make_cam)
    cam = probe._open_camera("daheng", 0, 1.2)
    assert seen["create_exposure"] == 1.2
    assert cam.opened is True
    assert cam.reset_calls == [1.2]
    assert cam.get_exposure_time_ms() == 1.2


def test_open_camera_readback_mismatch_raises_and_closes(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeCam(1.2)
    monkeypatch.setattr(probe, "_create_camera_driver", lambda *a, **k: fake)
    monkeypatch.setattr(legacy, "_set_exposure", lambda cam, ms: 9.9)
    with pytest.raises(legacy.CaptureHardStop, match="曝光读回不符"):
        probe._open_camera("daheng", 0, 1.2)
    assert fake.closed is True


def test_device_capture_writes_config_manifest_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "capture"
    state = _install_fake_device(monkeypatch, out_dir)
    rc = probe.run_device(_device_args(out_dir))
    assert rc == 0
    lock = state["lock"]
    slm = state["slm"]
    cam = state["cam"]
    sleeps = state["sleeps"]
    assert isinstance(lock, FakeLock)
    assert isinstance(slm, FakeSLM)
    assert isinstance(cam, FakeCam)
    assert lock.wait_s == 900.0
    assert sleeps[0] == 210.0
    assert state["config_before_lock"] is True
    assert state["config_before_open"] is True
    assert state["open_after_210"] is True
    assert sleeps.count(210.0) == 1
    assert 0.5 in sleeps

    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config["frozen"]["exposure_ms"] == 1.2
    assert config["frozen"]["flat_exposure_ms"] == 0.022
    assert config["gates"]["zero_order_ratio_lt"] == 0.90

    manifest = json.loads((out_dir / "capture_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["config_sha256"] == probe.sha256_file(out_dir / "config.json")
    sequence = probe.planned_sequence()
    assert [row["label"] for row in manifest["frames"]] == [item["label"] for item in sequence]
    assert len(manifest["frames"]) == 20
    for row in manifest["frames"]:
        frame_path = Path(row["path"])
        assert frame_path.is_file()
        assert row["sha256"] == probe.sha256_file(frame_path)
        assert row["shape"] == [8, 8]
        assert row["dtype"] == "uint16"
        assert row["exposure_ms"] == 1.2
        assert row["saturated_px"] == 0
    assert manifest["gate"]["pass"] is True

    # 交替配对：每个重复内两法顺序相反。
    labels = [row["label"] for row in manifest["frames"]]
    assert labels[0] == "star_net_tto_000" and labels[1] == "star_transfer_000"
    assert labels[4] == "star_transfer_001" and labels[5] == "star_net_tto_001"

    assert len(slm.displayed) == 21  # 20 帧下发 + finally gray0 复位
    assert int(slm.displayed[-1].max()) == 0
    assert slm.closed is True
    assert cam.opened is True
    assert cam.closed is True
    assert lock.released is True
    assert cam.reset_calls == [1.2]

    release = json.loads((out_dir / "device_release.json").read_text(encoding="utf-8"))
    assert release["slm_closed"] is True
    assert release["camera_closed"] is True
    assert release["lock_released"] is True
    assert release["capture_complete"] is True
    assert release["errors"] == []
    gate = json.loads((out_dir / "gate_verdict.json").read_text(encoding="utf-8"))
    assert gate["pass"] is True


def test_saturated_frame_is_not_saved_and_release_still_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "saturated"

    def saturated_frame(cam: object) -> np.ndarray:
        frame = np.ones((8, 8), dtype=np.uint16)
        frame[0, 0] = 4095
        return frame

    state = _install_fake_device(monkeypatch, out_dir, frames_factory=saturated_frame)
    with pytest.raises(legacy.CaptureHardStop, match="饱和像素"):
        probe.run_device(_device_args(out_dir))
    assert list(out_dir.glob("*.npy")) == []
    manifest = json.loads((out_dir / "capture_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    release = json.loads((out_dir / "device_release.json").read_text(encoding="utf-8"))
    assert release["slm_closed"] is True
    assert release["camera_closed"] is True
    assert release["lock_released"] is True
    assert release["capture_complete"] is False
    assert state["slm"].closed is True  # type: ignore[attr-defined]
    assert state["cam"].closed is True  # type: ignore[attr-defined]
    assert state["lock"].released is True  # type: ignore[attr-defined]
