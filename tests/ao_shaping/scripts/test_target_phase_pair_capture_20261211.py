from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.slm import target_phase_pair_capture_20261211 as probe
from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy

SHAPE = (1944, 2592)
PANEL = (1200, 1920)


# --------------------------------------------------------------------------- #
# 纯判据：暴露种、未扣减对比
# --------------------------------------------------------------------------- #
def test_seed_common_exposure_feasible_intersection_midpoint() -> None:
    # 侧 1 在 0.1 ms 峰值 2500；侧 2 在 0.2 ms 峰值 3000。
    # 单侧可行曝光区间交集非空，取中点。
    seed = probe._seed_common_exposure(0.1, 2500.0, 0.2, 3000.0)
    lo = max(0.1 * 2000 / 2500, 0.2 * 2000 / 3000)
    hi = min(0.1 * 3600 / 2500, 0.2 * 3600 / 3000)
    assert lo <= seed <= hi


def test_seed_common_exposure_infeasible_falls_back_to_geometric_mean() -> None:
    # 侧 1 峰值极高、侧 2 极低：线性可行区间交集为空 → 退回几何均值（不声称可行）。
    seed = probe._seed_common_exposure(0.1, 3900.0, 0.1, 2100.0)
    assert seed == pytest.approx((0.1 * 0.1) ** 0.5)


def test_delta_verdict_uses_unsubtracted_ee_roi() -> None:
    inv = {"ee_roi": 0.6, "cv": 0.4, "target_pearson": 0.8,
           "ee_roi_dark_estimated": 0.0}
    tr = {"ee_roi": 0.4, "cv": 0.7, "target_pearson": 0.5,
          "ee_roi_dark_estimated": 0.9}
    verdict = probe._delta_and_verdict(inv, tr)
    assert verdict["inversion_wins"] is True
    assert verdict["d_ee_roi"] == pytest.approx(0.2)
    assert verdict["d_cv"] == pytest.approx(-0.3)  # inv.cv - tr.cv（低=好）
    assert verdict["d_target_pearson"] == pytest.approx(0.3)


def test_delta_verdict_ignores_dark_estimated_when_unsubtracted_disagrees() -> None:
    # 未扣减 ee_roi 反演更低（0.3<0.5），但暗扣减 ee 反对向；结论必须按未扣减判负。
    inv = {"ee_roi": 0.3, "cv": 0.4, "target_pearson": 0.8,
           "ee_roi_dark_estimated": 0.9}
    tr = {"ee_roi": 0.5, "cv": 0.7, "target_pearson": 0.5,
          "ee_roi_dark_estimated": 0.0}
    verdict = probe._delta_and_verdict(inv, tr)
    assert verdict["inversion_wins"] is False
    assert verdict["d_ee_roi"] == pytest.approx(-0.2)


# --------------------------------------------------------------------------- #
# _gate_plate：整帧落盘 + 比例受限搜索
# --------------------------------------------------------------------------- #
class _UnitCam:
    def __init__(self, scale: float, full_scale: int = 4095) -> None:
        self.scale = float(scale)
        self.full_scale = int(full_scale)
        self._exp = 0.05

    def reset_exposure_time(self, ms: float) -> float:
        self._exp = float(ms)
        return float(ms)

    def get_exposure_time_ms(self) -> float:
        return float(self._exp)

    def effective_full_scale(self, img: np.ndarray) -> float:
        return float(self.full_scale)

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        peak = int(min(self.full_scale, round(self._exp * self.scale)))
        frame = np.full(SHAPE, 5, dtype=np.uint16)
        frame[100:110, 100:110] = peak
        return frame


class _UnitSLM:
    def display_data(self, gray: np.ndarray, wait_time_s: float | None = None) -> None:
        pass


class _SublinearCam:
    """次线性响应：第 8 次(0.527ms)峰~1034，第 11 次(~1.446ms)峰~2698。

    模拟实测外推（0.527ms→~1068、~1.45ms→~2800），用于验证 8 次不够、16 次够。
    """

    def __init__(self, scale: float = 1900.0, alpha: float = 0.95,
                 full_scale: int = 4095) -> None:
        self.scale = float(scale)
        self.alpha = float(alpha)
        self.full_scale = int(full_scale)
        self._exp = 0.05

    def reset_exposure_time(self, ms: float) -> float:
        self._exp = float(ms)
        return float(ms)

    def get_exposure_time_ms(self) -> float:
        return float(self._exp)

    def effective_full_scale(self, img: np.ndarray) -> float:
        return float(self.full_scale)

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        peak = int(min(self.full_scale,
                       round(self.scale * self._exp ** self.alpha)))
        frame = np.full(SHAPE, 5, dtype=np.uint16)
        frame[100:110, 100:110] = peak
        return frame


class _ScriptCam:
    """按尝试顺序返回预设峰值，用于验证「提高曝光后饱和必须下调」。"""

    def __init__(self, peaks: list[int], full_scale: int = 4095) -> None:
        self._peaks = [int(p) for p in peaks]
        self._i = 0
        self.full_scale = int(full_scale)
        self._exp = 0.05

    def reset_exposure_time(self, ms: float) -> float:
        self._exp = float(ms)
        return float(ms)

    def get_exposure_time_ms(self) -> float:
        return float(self._exp)

    def effective_full_scale(self, img: np.ndarray) -> float:
        return float(self.full_scale)

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        peak = self._peaks[min(self._i, len(self._peaks) - 1)]
        self._i += 1
        frame = np.full(SHAPE, 5, dtype=np.uint16)
        frame[100:110, 100:110] = peak
        return frame


def _run_gate(tmp_path, cam: _UnitCam, *, start: float = 0.05,
              exp_range=(0.02, 1000.0), limit_ms: float = 300.0):
    rec = legacy.Recorder(tmp_path, {})
    return probe._gate_plate(
        cam, _UnitSLM(), rec, np.zeros(PANEL, dtype=np.float64), "probe_plate",
        start=start, exp_range=exp_range, limit_ms=limit_ms, bit_depth=12,
        settle=0.0, full_scale=None)


def test_gate_plate_converges_at_start_and_saves_full_frame(tmp_path) -> None:
    cam = _UnitCam(scale=59020.0)  # 0.05 ms -> peak 2951
    result, frame, full_scale = _run_gate(tmp_path, cam)

    assert result["converged"] is True
    assert result["saturated_px"] == 0
    assert result["peak"] == 2951
    assert len(result["attempts"]) == 1
    assert full_scale == pytest.approx(4095.0)
    saved = np.load(tmp_path / "gate/probe_plate/attempt_00_frame.npy")
    assert saved.shape == SHAPE and saved.dtype == np.uint16
    assert int(saved.max()) == 2951
    assert frame is not None


def test_gate_plate_ratio_search_raises_when_under(tmp_path) -> None:
    cam = _UnitCam(scale=20000.0)  # 0.05 -> 1000 (<2000)，逐步 ×1.4
    result, _frame, _fs = _run_gate(tmp_path, cam)

    assert result["converged"] is True
    assert len(result["attempts"]) >= 2
    peaks = [a["peak"] for a in result["attempts"]]
    assert peaks == sorted(peaks)  # 单调上升


def test_gate_plate_reduces_when_saturated(tmp_path) -> None:
    cam = _UnitCam(scale=150000.0)  # 0.05 -> 饱和，逐步 ×0.7
    result, _frame, _fs = _run_gate(tmp_path, cam)

    assert result["converged"] is True
    assert result["saturated_px"] == 0
    assert result["attempts"][0]["saturated_px"] > 0
    assert len(result["attempts"]) >= 2


def test_gate_plate_fails_after_max_attempts(tmp_path) -> None:
    cam = _UnitCam(scale=1.0)  # 永远达不到 2000
    result, _frame, _fs = _run_gate(tmp_path, cam)

    assert result["converged"] is False
    assert len(result["attempts"]) == probe.MAX_ATTEMPTS


def test_gate_plate_8_attempts_insufficient(tmp_path, monkeypatch) -> None:
    # 8 次只到 ~0.527ms / peak~1034（<2000），必须判未收敛。
    monkeypatch.setattr(probe, "MAX_ATTEMPTS", 8)
    cam = _SublinearCam()
    result, _frame, _fs = _run_gate(tmp_path, cam)

    assert result["converged"] is False
    assert len(result["attempts"]) == 8
    assert result["peak"] < probe.PEAK_MIN
    assert result["peak"] == pytest.approx(1034, abs=8)


def test_gate_plate_16_attempts_converges_around_1p4ms(tmp_path) -> None:
    # 16 次预算：第 11 次 ~1.446ms / peak~2698 入窗（~1.4ms/~2800 外推）。
    assert probe.MAX_ATTEMPTS >= 16
    cam = _SublinearCam()
    result, _frame, _fs = _run_gate(tmp_path, cam)

    assert result["converged"] is True
    assert 8 < len(result["attempts"]) <= probe.MAX_ATTEMPTS
    assert result["exposure_ms"] == pytest.approx(0.05 * 1.4 ** 10, rel=1e-9)
    assert result["exposure_ms"] == pytest.approx(1.446, abs=0.02)
    assert result["peak"] == pytest.approx(2698, abs=8)
    assert probe.PEAK_MIN <= result["peak"] <= probe.PEAK_MAX
    assert result["saturated_px"] == 0
    assert result["peak_trend"]["monotonic_ok"] is True


def test_gate_plate_saturation_after_increase_reduces_and_not_accepted(
        tmp_path) -> None:
    # 0.05(1900 欠) -> 0.07(4200 饱和) -> 0.049(1950 欠) -> 0.0686(3000 入窗)
    cam = _ScriptCam(peaks=[1900, 4200, 1950, 3000])
    result, _frame, _fs = _run_gate(tmp_path, cam)

    assert result["converged"] is True
    assert len(result["attempts"]) == 4
    # 提高曝光后饱和：必须下调，且饱和帧不得被接受。
    assert result["attempts"][1]["saturated_px"] > 0
    assert result["attempts"][1]["exposure_ms"] == pytest.approx(0.07)
    assert result["attempts"][2]["exposure_ms"] < result["attempts"][1]["exposure_ms"]
    assert result["saturated_px"] == 0
    assert result["peak"] == 3000
    assert result["exposure_ms"] == pytest.approx(result["attempts"][-1]["exposure_ms"])
    assert result["peak_trend"]["monotonic_ok"] is True


def test_peak_trend_allows_small_noise_but_flags_gross_violation() -> None:
    ok = probe._peak_trend_ok([
        {"attempt": 0, "exposure_ms": 0.05, "peak": 2000},
        {"attempt": 1, "exposure_ms": 0.07, "peak": 1900},   # 5% 抖动，容差内
        {"attempt": 2, "exposure_ms": 0.098, "peak": 2500},
    ])
    assert ok["monotonic_ok"] is True

    up_bad = probe._peak_trend_ok([
        {"attempt": 0, "exposure_ms": 0.05, "peak": 2000},
        {"attempt": 1, "exposure_ms": 0.07, "peak": 1000},   # 曝光升、峰腰斩
    ])
    assert up_bad["monotonic_ok"] is False
    assert "曝光升高" in up_bad["violations"][0]["reason"]

    down_bad = probe._peak_trend_ok([
        {"attempt": 0, "exposure_ms": 0.07, "peak": 2000},
        {"attempt": 1, "exposure_ms": 0.05, "peak": 3000},   # 曝光降、峰反升
    ])
    assert down_bad["monotonic_ok"] is False
    assert "曝光降低" in down_bad["violations"][0]["reason"]


# --------------------------------------------------------------------------- #
# _gate_pair：同曝光两侧同时合规 / 不可行 / 不收敛
# --------------------------------------------------------------------------- #
class _PairCam:
    """同一曝光下按「反演、迁移」交替给不同峰值。"""

    def __init__(self, scale_inv: float, scale_tr: float,
                 full_scale: int = 4095) -> None:
        self.scales = [float(scale_inv), float(scale_tr)]
        self.full_scale = int(full_scale)
        self.i = 0
        self._exp = 0.05

    def reset_exposure_time(self, ms: float) -> float:
        self._exp = float(ms)
        return float(ms)

    def get_exposure_time_ms(self) -> float:
        return float(self._exp)

    def effective_full_scale(self, img: np.ndarray) -> float:
        return float(self.full_scale)

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        scale = self.scales[self.i % 2]
        self.i += 1
        peak = int(min(self.full_scale, round(self._exp * scale)))
        frame = np.full(SHAPE, 5, dtype=np.uint16)
        frame[100:110, 100:110] = peak
        return frame


def _run_pair(tmp_path, cam: _PairCam, *, start: float = 0.05):
    rec = legacy.Recorder(tmp_path, {})
    inv = np.full(PANEL, 1.0)
    tr = np.full(PANEL, 2.0)
    return probe._gate_pair(
        cam, _UnitSLM(), rec, inv, tr, "cross", start=start,
        exp_range=(0.02, 1000.0), limit_ms=300.0, bit_depth=12,
        settle=0.0, full_scale=None)


def test_gate_pair_matched_at_common_exposure(tmp_path) -> None:
    # 0.05 ms：反演 2951、迁移 2500，两侧都在窗内。
    cam = _PairCam(59020.0, 50000.0)
    result, f_inv, f_tr, full_scale = _run_pair(tmp_path, cam)

    assert result["matched"] is True
    assert result["exposure_ms"] == pytest.approx(0.05)
    assert result["peak_trend"]["inversion"]["monotonic_ok"] is True
    assert result["peak_trend"]["transfer"]["monotonic_ok"] is True
    assert f_inv is not None and f_tr is not None
    assert full_scale == pytest.approx(4095.0)
    assert (tmp_path / "shapes/cross/pair_attempt_00_inversion.npy").is_file()
    assert (tmp_path / "shapes/cross/pair_attempt_00_transfer.npy").is_file()


def test_gate_pair_one_over_one_under_is_infeasible(tmp_path) -> None:
    # 0.05 ms：反演饱和（过曝）、迁移 50（欠曝）→ 单侧不可行。
    cam = _PairCam(1_000_000.0, 1000.0)
    result, _fi, _ft, _fs = _run_pair(tmp_path, cam)

    assert result["matched"] is False
    assert "不可行" in result["reason"]
    assert len(result["attempts"]) == 1


def test_gate_pair_not_converge_within_max_attempts(tmp_path) -> None:
    cam = _PairCam(1.0, 1.0)  # 两侧永远欠曝
    result, _fi, _ft, _fs = _run_pair(tmp_path, cam)

    assert result["matched"] is False
    assert len(result["attempts"]) == probe.MAX_ATTEMPTS
    assert "未在" in result["reason"]


# --------------------------------------------------------------------------- #
# _capture_flat_at：同曝光 flat 落盘，记录该曝光
# --------------------------------------------------------------------------- #
def test_capture_flat_at_saves_frame_and_exposure(tmp_path) -> None:
    cam = _UnitCam(scale=40000.0)  # 0.07 ms -> peak 2800（窗内、不饱和）
    rec = legacy.Recorder(tmp_path, {})
    frame, exposure, peak, sat, row = probe._capture_flat_at(
        cam, _UnitSLM(), rec, "cross", 0.07,
        panel_shape=PANEL, full_scale=4095.0, settle=0.0)

    assert exposure == pytest.approx(0.07)
    assert peak == 2800 and sat == 0
    assert row["path"] == "shapes/cross/flat_common.npy"
    saved = np.load(tmp_path / "shapes/cross/flat_common.npy")
    assert saved.shape == SHAPE and saved.dtype == np.uint16
    assert frame is not None


# --------------------------------------------------------------------------- #
# _run_live 全流程（fake：门禁/成对/冻结/指标可替换）
# --------------------------------------------------------------------------- #
_EVENTS: list = []
_SEEN: dict = {}


class _FakeManager:
    def __init__(self, infos: list) -> None:
        self._infos = infos

    def get_device_info(self) -> list:
        return self._infos

    def update_device_list(self, *_a, **_k):
        raise AssertionError("身份核对不得重新枚举设备")


class _Status:
    ok = True
    drive_board_id = probe.tool.EXPECTED_SLM_DRIVE_BOARD
    option_board_id = None
    source = "driveboard"
    detail = "test"


class _FakeCam:
    def __init__(self) -> None:
        self.serial_number = "SN-TEST"
        self.model_name = "test-model"
        self.bit_depth = probe.tool.EXPECTED_CAM_BIT_DEPTH
        self._device_manager = _FakeManager(
            [{"sn": "SN-TEST", "ip": probe.tool.EXPECTED_CAM_IP}])

    def open(self) -> None:
        _EVENTS.append(("cam.open",))

    def close(self) -> None:
        _EVENTS.append(("cam.close",))

    def get_exposure_range(self) -> tuple[float, float]:
        return (0.02, 1000.0)

    def get_window(self):
        return ((2592, 1944), (1296.0, 972.0))


class _FakeSLM:
    def open(self) -> None:
        _EVENTS.append(("slm.open",))

    def close(self) -> None:
        _EVENTS.append(("slm.close",))

    def require_drive_board(self) -> str:
        return probe.tool.EXPECTED_SLM_DRIVE_BOARD

    def get_wavelength_info(self) -> tuple[int, int]:
        return (1064, 993)

    def drive_board_status(self) -> _Status:
        return _Status()

    def display_data(self, gray: np.ndarray,
                     wait_time_s: float | None = None) -> None:
        _EVENTS.append(("slm.display_data", int(np.asarray(gray).max())))


class _FakeLock:
    token = "fake-token"

    def release(self) -> bool:
        _EVENTS.append(("lock.release",))
        return True


class _FakeLockClass:
    @classmethod
    def acquire(cls, path, *, wait_s, poll_s=5.0, note=""):
        _EVENTS.append(("lock.acquire",))
        return _FakeLock()


def _fake_plate_set() -> SimpleNamespace:
    geometry = {"zero_order_radius_px": 40.0,
                "target_centre_xy": [1654.8, 1107.1],
                "target_side_px": 600.0,
                "zero_order_centre_xy": [1234.0, 1106.0]}
    plates = {s: {v: np.zeros(PANEL, dtype=np.float64)
                  for v in ("transfer", "inversion")} for s in ("cross", "star")}
    gray = {s: {v: np.zeros(PANEL, dtype=np.uint16)
                for v in ("transfer", "inversion")} for s in ("cross", "star")}
    return SimpleNamespace(
        panel_shape=PANEL, plates=plates, gray=gray, targets={},
        camera_xy=np.zeros((4, 4, 2), dtype=np.float64),
        manifest={"gray_encoding": "gray993 (0..993)", "geometry": geometry},
        manifest_sha256="fakesha", geometry=geometry)


def _ok_activity(root, *, exclude, **_kwargs) -> dict:
    """默认：无其它采集在写（避免 _run_live 真实遍历 data/debug 或真实 sleep）。"""
    return {
        "root": str(root), "excluded": [str(e) for e in exclude],
        "window_s": probe.ACTIVITY_WINDOW_S,
        "recent_window_s": probe.ACTIVITY_RECENT_S,
        "snapshot_first_utc": "t0", "snapshot_second_utc": "t1",
        "candidate_files": 0, "active": [], "active_dirs": [],
        "blocking": False, "reason": None, "note": "test",
    }


def _blocking_activity(root, *, exclude, **_kwargs) -> dict:
    return {
        "root": str(root), "excluded": [str(e) for e in exclude],
        "window_s": probe.ACTIVITY_WINDOW_S,
        "recent_window_s": probe.ACTIVITY_RECENT_S,
        "snapshot_first_utc": "t0", "snapshot_second_utc": "t1",
        "candidate_files": 3,
        "active": [{"path": "target_phase_other/run/frames/a.npy",
                    "dir": "target_phase_other/run", "reasons": ["持续写入"]}],
        "active_dirs": ["target_phase_other/run"],
        "blocking": True, "reason": "data/debug 检测到其它采集正在写: target_phase_other/run",
        "note": "test",
    }


_GATE_EXP = {"flat_gray0": 0.05, "cross_inversion": 0.06,
             "cross_transfer_final": 0.07, "star_inversion": 0.08,
             "star_transfer_final": 0.09}
_PAIR_EXP = {"cross": 0.065, "star": 0.085}


def _fake_gate_plate(cam, slm, rec, phase_rad, label, *, start, exp_range,
                     limit_ms, bit_depth, settle, full_scale):
    exposure = _GATE_EXP[label]
    frame = np.full(SHAPE, 2500, dtype=np.uint16)
    result = {"label": label, "converged": True, "exposure_ms": exposure,
              "peak": 2500, "saturated_px": 0,
              "attempts": [{"attempt": 0, "exposure_ms": exposure,
                            "peak": 2500, "saturated_px": 0}]}
    return result, frame, (full_scale if full_scale is not None else 4095.0)


def _fake_gate_pair(cam, slm, rec, phase_inv, phase_tr, shape, *, start,
                    exp_range, limit_ms, bit_depth, settle, full_scale):
    exposure = _PAIR_EXP[shape]
    f_inv = np.full(SHAPE, 1, dtype=np.uint16)
    f_tr = np.full(SHAPE, 2, dtype=np.uint16)
    result = {"shape": shape, "matched": True, "reason": "ok",
              "exposure_ms": exposure, "attempts": []}
    return result, f_inv, f_tr, 4095.0


def _fake_capture_flat_at(cam, slm, rec, shape, exposure_ms, *, panel_shape,
                          full_scale, settle):
    marker = 100 if shape == "cross" else 200
    frame = np.full(SHAPE, marker, dtype=np.uint16)
    row = {"path": f"shapes/{shape}/flat_common.npy"}
    if _SEEN.get("flat_noncompliant", False):
        return frame, exposure_ms, 4095, 100, row
    return frame, exposure_ms, 2500, 0, row


def _fake_measure(frame):
    # 第一次是 flat 门禁参照；之后故意给远离质心（漂移测试可开启）。
    _SEEN["measure_calls"] = _SEEN.get("measure_calls", 0) + 1
    if _SEEN.get("force_drift", False) and _SEEN["measure_calls"] > 1:
        return SimpleNamespace(centroid_x=100.0, centroid_y=100.0)
    return SimpleNamespace(centroid_x=0.0, centroid_y=0.0)


def _fake_freeze(flat_frame, camera_xy, spot, args):
    total = float(np.asarray(flat_frame, dtype=np.float64).sum())
    mean = float(np.asarray(flat_frame, dtype=np.float64).mean())
    return {"total_energy": total,
            "flat_core_mean_by_shape": {"cross": mean, "star": mean},
            "zero_order_radius_px": 40.0,
            "flat_centroid_xy": [0.0, 0.0],
            "dark_level_estimated": 0.0}


def _fake_group_metrics(frame, camera_xy, objective, frozen, shape):
    if int(frame[0, 0]) == 1:  # 反演
        return {"ee_roi": 0.6, "cv": 0.5, "target_pearson": 0.7,
                "ee_roi_dark_estimated": 0.1}
    return {"ee_roi": 0.4, "cv": 0.7, "target_pearson": 0.5,
            "ee_roi_dark_estimated": 0.9}


def _setup_run_live(monkeypatch, out: Path, *, force_drift=False,
                    flat_noncompliant=False) -> tuple:
    _EVENTS.clear()
    _SEEN.clear()
    _SEEN["force_drift"] = force_drift
    _SEEN["flat_noncompliant"] = flat_noncompliant
    monkeypatch.setenv(probe.step1.EXPOSURE_LIMIT_ENV, "111")
    monkeypatch.setattr(probe.tool, "_wait_for_camera_idle",
                        lambda deadline, poll_s=5.0: [])
    monkeypatch.setattr(probe.tool, "_camera_occupiers", lambda: [])
    monkeypatch.setattr(probe.tool, "RepoBenchLock", _FakeLockClass)
    monkeypatch.setattr(probe.legacy, "_git_head", lambda: "test-head")
    cam = _FakeCam()
    slm = _FakeSLM()

    def make_cam(ns, exposure_ms):
        _SEEN["env_at_construct"] = os.environ.get(probe.step1.EXPOSURE_LIMIT_ENV)
        return cam

    monkeypatch.setattr(probe, "_create_camera", make_cam)
    monkeypatch.setattr(probe, "_create_slm", lambda ns: slm)
    monkeypatch.setattr(probe, "_scan_debug_activity", _ok_activity)
    monkeypatch.setattr(probe, "_gate_plate", _fake_gate_plate)
    monkeypatch.setattr(probe, "_gate_pair", _fake_gate_pair)
    monkeypatch.setattr(probe, "_capture_flat_at", _fake_capture_flat_at)
    monkeypatch.setattr(probe.legacy, "_measure_spot", _fake_measure)
    monkeypatch.setattr(probe.legacy, "_freeze_denominators", _fake_freeze)
    monkeypatch.setattr(probe.legacy, "_group_metrics", _fake_group_metrics)
    monkeypatch.setattr(probe.legacy, "_load_target_objective",
                        lambda shape, plates_dir=None: object())
    ns = probe._build_parser().parse_args([
        "--out-dir", str(out), "--post-acquire-delay-s", "0"])
    return _fake_plate_set(), ns


def test_run_live_happy_path_env_order_per_shape_frozen(tmp_path, monkeypatch) -> None:
    out = tmp_path / "pair_out"
    plate_set, ns = _setup_run_live(monkeypatch, out)
    code = probe._run_live(plate_set, ns)
    assert code == 0

    # 构造相机前 env=300；结束恢复原值。
    assert _SEEN["env_at_construct"] == probe.step1.EXPOSURE_LIMIT_ENV_VALUE
    assert os.environ.get(probe.step1.EXPOSURE_LIMIT_ENV) == "111"

    # 收尾顺序：gray0 复位 -> SLM close -> 相机 close -> 锁释放。
    names = [e[0] for e in _EVENTS]
    last_display = max(i for i, n in enumerate(names) if n == "slm.display_data")
    assert last_display < names.index("slm.close") < names.index("cam.close")
    assert names.index("cam.close") < names.index("lock.release")
    assert _EVENTS[last_display][1] == 0  # gray0 全零

    manifest = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    assert manifest["capture_complete"] is True
    assert manifest["activity_checks"]["before_lock"]["blocking"] is False
    assert manifest["activity_checks"]["before_camera_open"]["blocking"] is False
    assert set(manifest["exposure_gate"]) == set(_GATE_EXP)
    for shape in ("cross", "star"):
        sr = manifest["shapes"][shape]
        assert sr["matched"] is True
        # 同形状共同曝光与 flat 门禁曝光不同：flat 必须按该 shape 共同曝光重采。
        assert sr["flat_common"]["exposure_ms_readback"] == pytest.approx(
            _PAIR_EXP[shape])
        assert sr["flat_common"]["exposure_ms_readback"] != pytest.approx(0.05)
        assert sr["flat_common"]["in_window"] is True
        # 逐形状分母来自该形状同曝光 flat：cross=100*N，star=200*N。
        denom = sr["frozen_denominators"]["ee_roi_denominator_total_energy"]
        assert denom == pytest.approx((100.0 if shape == "cross" else 200.0)
                                      * SHAPE[0] * SHAPE[1])
        assert sr["joint_verdict"]["comparable"] is True
        assert sr["joint_verdict"]["inversion_wins"] is True
        assert sr["metrics"]["inversion"]["ee_roi"] == pytest.approx(0.6)
        assert sr["metrics"]["transfer_final"]["ee_roi"] == pytest.approx(0.4)

    release = json.loads((out / "device_release.json").read_text(encoding="utf-8"))
    assert release["lock_released"] is True
    assert release["devices"]["slm"]["closed"] is True
    assert release["devices"]["camera"]["closed"] is True
    assert release["capture_complete"] is True


def test_run_live_no_common_exposure_stops_and_saves_individual(
        tmp_path, monkeypatch) -> None:
    out = tmp_path / "pair_out"
    plate_set, ns = _setup_run_live(monkeypatch, out)

    def pair_fail(cam, slm, rec, phase_inv, phase_tr, shape, *, start,
                  exp_range, limit_ms, bit_depth, settle, full_scale):
        f_inv = np.full(SHAPE, 1, dtype=np.uint16)
        f_tr = np.full(SHAPE, 2, dtype=np.uint16)
        result = {"shape": shape, "matched": False,
                  "reason": "一侧过曝另一侧欠曝：单一共同曝光不可行",
                  "exposure_ms": None, "attempts": []}
        return result, f_inv, f_tr, 4095.0

    monkeypatch.setattr(probe, "_gate_pair", pair_fail)
    code = probe._run_live(plate_set, ns)

    assert code == 2
    manifest = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    assert manifest["capture_complete"] is False
    assert manifest["shapes"]["cross"]["matched"] is False
    assert manifest["shapes"]["cross"]["individual_exposures"] == {
        "inversion": _GATE_EXP["cross_inversion"],
        "transfer_final": _GATE_EXP["cross_transfer_final"]}
    assert manifest["shapes"]["cross"]["joint_verdict"]["comparable"] is False
    assert "star" not in manifest["shapes"]  # 停后续
    release = json.loads((out / "device_release.json").read_text(encoding="utf-8"))
    assert release["lock_released"] is True and release["capture_complete"] is False


def test_run_live_flat_same_exposure_noncompliant_stops(tmp_path, monkeypatch) -> None:
    out = tmp_path / "pair_out"
    plate_set, ns = _setup_run_live(monkeypatch, out, flat_noncompliant=True)
    code = probe._run_live(plate_set, ns)

    assert code == 2
    manifest = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    assert manifest["capture_complete"] is False
    assert manifest["shapes"]["cross"]["flat_common"]["in_window"] is False
    assert "flat" in manifest["stop_reason"]


def test_run_live_drift_exceeds_threshold_stops(tmp_path, monkeypatch) -> None:
    out = tmp_path / "pair_out"
    plate_set, ns = _setup_run_live(monkeypatch, out, force_drift=True)
    code = probe._run_live(plate_set, ns)

    assert code == 2
    manifest = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    assert manifest["capture_complete"] is False
    assert "漂移" in manifest["stop_reason"]


# --------------------------------------------------------------------------- #
# 开相机前防撞：物理层停点判定
# --------------------------------------------------------------------------- #
def test_looks_physical_stop_tokens() -> None:
    assert probe._looks_physical_stop("DahengError: [-8] AccessException") is True
    assert probe._looks_physical_stop("status_code=-1005 device offline") is True
    assert probe._looks_physical_stop("RuntimeError: -10002 未找到USB设备") is True
    # 不误伤：小数/无符号数字/日期/被数字夹住的 -8。
    assert probe._looks_physical_stop("exposure 0.8 ms") is False
    assert probe._looks_physical_stop("range 12-8 ok") is False
    assert probe._looks_physical_stop("2026-12-11 capture ok") is False
    assert probe._looks_physical_stop("code -10050 only") is False


# --------------------------------------------------------------------------- #
# _scan_debug_activity：只以持续写入/新文件/活锁写入判阻塞
# --------------------------------------------------------------------------- #
def _write_npy(path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00" * size)


def test_scan_activity_sustained_write_blocks(tmp_path) -> None:
    root = tmp_path / "data/debug"
    target = root / "other_lane/run/frames/a.npy"
    _write_npy(target, 16)

    def writer(_window):
        _write_npy(target, 4096)  # 两快照间继续增长

    rec = probe._scan_debug_activity(root, exclude=[], window_s=0.0,
                                     recent_s=1800.0, sleep=writer)
    assert rec["blocking"] is True
    assert "other_lane/run/frames" in rec["active_dirs"]
    assert any("持续写入" in r for a in rec["active"] for r in a["reasons"])


def test_scan_activity_static_success_dir_allows(tmp_path) -> None:
    root = tmp_path / "data/debug"
    run = root / "finished_lane/run"
    run.mkdir(parents=True)
    (run / "run_success").write_text("ok", encoding="utf-8")
    (run / "capture_manifest.json").write_text('{"done": true}', encoding="utf-8")
    (run / "frame_000.npy").write_bytes(b"\x00" * 32)

    def noop(_window):
        return None

    rec = probe._scan_debug_activity(root, exclude=[], window_s=0.0,
                                     recent_s=1800.0, sleep=noop)
    # 静态成功目录（未在两快照间变化）不算活动。
    assert rec["blocking"] is False
    assert rec["active_dirs"] == []


def test_scan_activity_excludes_own_out_dir(tmp_path) -> None:
    root = tmp_path / "data/debug"
    mine = root / "pair_capture_retry"
    target = mine / "gate/attempt_00_frame.npy"
    _write_npy(target, 16)

    def writer(_window):
        _write_npy(target, 4096)  # 自己在写 -- 必须被排除

    rec = probe._scan_debug_activity(root, exclude=[mine], window_s=0.0,
                                     recent_s=1800.0, sleep=writer)
    assert rec["blocking"] is False
    assert rec["active_dirs"] == []


def test_scan_activity_new_file_between_snapshots_blocks(tmp_path) -> None:
    root = tmp_path / "data/debug"
    new_file = root / "other_lane/run/journal.jsonl"
    root.mkdir(parents=True)

    def creator(_window):
        new_file.parent.mkdir(parents=True, exist_ok=True)
        new_file.write_text("{}\n", encoding="utf-8")

    rec = probe._scan_debug_activity(root, exclude=[], window_s=0.0,
                                     recent_s=1800.0, sleep=creator)
    assert rec["blocking"] is True
    assert any("新出现" in r for a in rec["active"] for r in a["reasons"])


# --------------------------------------------------------------------------- #
# _run_live：防撞门未 open 即停（退出 3），物理层错退出 4
# --------------------------------------------------------------------------- #
def test_run_live_pre_lock_activity_blocks_exit3(tmp_path, monkeypatch) -> None:
    out = tmp_path / "pair_out"
    plate_set, ns = _setup_run_live(monkeypatch, out)
    monkeypatch.setattr(probe, "_scan_debug_activity", _blocking_activity)

    code = probe._run_live(plate_set, ns)

    assert code == 3
    names = [e[0] for e in _EVENTS]
    assert "lock.acquire" not in names      # 取锁前即停
    assert "cam.open" not in names          # 未 open
    assert "env_at_construct" not in _SEEN  # 未构造相机
    pre = json.loads((out / "activity_preflight.json").read_text(encoding="utf-8"))
    assert pre["stage"] == "before_lock"
    assert pre["blocking"] is True
    assert "target_phase_other/run" in pre["active_dirs"]


def test_run_live_before_camera_activity_blocks_exit3_no_open(
        tmp_path, monkeypatch) -> None:
    out = tmp_path / "pair_out"
    plate_set, ns = _setup_run_live(monkeypatch, out)
    calls = {"n": 0}

    def seq(root, *, exclude, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _ok_activity(root, exclude=exclude)
        return _blocking_activity(root, exclude=exclude)

    monkeypatch.setattr(probe, "_scan_debug_activity", seq)

    code = probe._run_live(plate_set, ns)

    assert code == 3
    assert calls["n"] == 2                  # 取锁前 + 开相机前各一次
    assert "env_at_construct" not in _SEEN  # 未构造相机
    assert "cam.open" not in [e[0] for e in _EVENTS]
    assert "lock.release" in [e[0] for e in _EVENTS]

    manifest = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    assert manifest["activity_checks"]["before_lock"]["blocking"] is False
    assert manifest["activity_checks"]["before_camera_open"]["blocking"] is True
    assert manifest["capture_complete"] is False
    release = json.loads((out / "device_release.json").read_text(encoding="utf-8"))
    assert release["lock_released"] is True
    assert release["capture_complete"] is False


def test_run_live_physical_layer_stop_exit4(tmp_path, monkeypatch) -> None:
    out = tmp_path / "pair_out"
    plate_set, ns = _setup_run_live(monkeypatch, out)

    def boom(_ns, _exposure_ms):
        raise RuntimeError("GxIAPI: [-1005] device offline")

    monkeypatch.setattr(probe, "_create_camera", boom)

    code = probe._run_live(plate_set, ns)

    assert code == 4  # 物理层停点，不重试
    manifest = json.loads((out / "capture_manifest.json").read_text(encoding="utf-8"))
    assert "1005" in str(manifest.get("stop_reason"))
    release = json.loads((out / "device_release.json").read_text(encoding="utf-8"))
    assert release["lock_released"] is True
    assert release["capture_complete"] is False
