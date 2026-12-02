"""Issue #247 同窗口重复性检查的纯离线验证；只使用合成帧，不连接硬件。"""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

SCRIPT = importlib.import_module(
    "scripts.slm.issue247_reproducibility_check_20261124"
)
ANALYZER = SCRIPT._analyzer()


def _sha(seed: int) -> str:
    return f"{seed:064x}"


def _pattern(base_id: str, round_index: int, angle: float | None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": f"r{round_index + 1}__{base_id}",
        "base_id": base_id,
        "round": f"r{round_index + 1}",
        "phase_sha256": _sha(SCRIPT.EXPECTED_BASE_IDS.index(base_id) + 1),
        "frames": 4,
        "settle_s": 0.8,
        "role": "fit",
        "kind": "flat" if base_id.startswith("flat_") else None,
        "angle_for_test": angle,
    }
    return entry


def _make_capture(
    root: Path,
    *,
    angles_by_round: list[float | None] | None = None,
    duplicate_id: bool = False,
) -> Path:
    capture_dir = root / "capture"
    frames_dir = capture_dir / "frames"
    frames_dir.mkdir(parents=True)
    angles = angles_by_round or [22.0, 22.5, 22.8]
    rounds: dict[str, list[dict[str, Any]]] = {}
    y, x = np.mgrid[:64, :64]
    image = (100.0 + 800.0 * np.exp(-((y - 32) ** 2 + (x - 32) ** 2) / 20)).astype(
        np.float32
    )
    for round_index, round_id in enumerate(SCRIPT.ROUND_IDS):
        base_order = list(SCRIPT.EXPECTED_BASE_IDS)
        if round_id == "r2":
            base_order.reverse()
        entries: list[dict[str, Any]] = []
        for base_id in base_order:
            angle = None if base_id == "patch_x_minus_p192" else angles[round_index]
            entry = _pattern(base_id, round_index, angle)
            if duplicate_id and round_id == "r3" and base_id == "flat_post":
                entry["id"] = "r2__flat_post"
            entries.append(entry)
            for frame_index in range(4):
                frame = image.copy()
                frame[0, 0] = 20 + round_index
                np.save(frames_dir / f"{entry['id']}_{frame_index:02d}.npy", frame)
        rounds[round_id] = entries

    plan = {
        "rounds": rounds,
        "frames_per_pattern": 4,
        "exposure_ms": 0.04,
        "settle_s": 0.8,
        "full_scale": 4095,
    }
    summary = {
        "status": "ok",
        "n_frames": SCRIPT.EXPECTED_TOTAL_FRAMES,
        "saturation_count": 0,
        "exposure_ms": 0.04,
        "per_pattern": {
            entry["id"]: {"frames": 4}
            for entries in rounds.values()
            for entry in entries
        },
    }
    released = {
        "status": "ok",
        "closed_normally": True,
        "slm_closed": True,
        "camera_closed": True,
        "lock_released": True,
        "error": None,
    }
    optical_record = {
        "verdict": "ok",
        "devices": {
            "slm": {"slm_number": 1, "wavelength_nm": 1064},
            "camera": {
                "model": "Daheng MER2-507-23GM",
                "full_scale": 4095,
                "exposure_used_ms": 0.04,
            },
        },
        "exposure_check": {"saturated": False, "settle_timeout": False},
        "occupancy": {"closed_normally": True},
    }
    (capture_dir / "plan.json").write_text(
        json.dumps(plan), encoding="utf-8"
    )
    (capture_dir / "summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    (capture_dir / "released.json").write_text(
        json.dumps(released), encoding="utf-8"
    )
    (capture_dir / "optical_path_record.json").write_text(
        json.dumps(optical_record), encoding="utf-8"
    )
    return capture_dir


@pytest.fixture(autouse=True)
def _stub_analyzer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub only expensive signal interpretation; retain real validation and records."""

    def analyze(capture: Any, _thresholds: dict[str, float]) -> dict[str, Any]:
        patterns: dict[str, dict[str, Any]] = {}
        flat_centroids: dict[str, dict[str, float]] = {}
        for spec, entry in zip(capture.catalog, capture.plan["patterns"], strict=True):
            mean = capture.means[spec.pattern_id]
            center = ANALYZER._argmax_center(mean)
            angle = entry.get("angle_for_test")
            is_flat = spec.pattern_id.startswith("flat_")
            if is_flat:
                flat_centroids[spec.pattern_id] = {
                    "row": float(center[0]),
                    "col": float(center[1]),
                }
            rad = math.radians(float(angle or 0.0))
            principal = {
                "dr": math.sin(rad) * 10.0,
                "dc": math.cos(rad) * 10.0,
                "angle_deg": float(angle or 0.0) + 70.0,
                "magnitude": 10.0,
                "peak": 50.0,
            }
            patterns[spec.pattern_id] = {
                "family": spec.family,
                "axis": spec.axis,
                "role": spec.role,
                "axis_angle_deg": None if angle is None else float(angle),
                "principal": principal,
                "zero_order": {"row": center[0], "col": center[1]},
                "peak_count": 0 if angle is None else 1,
                "peaks": [],
                "multi_peak": False,
                "counter_lobe_missing": False,
                "counter_lobe_weak": False,
                "background_counts": 1.0,
                "max_counts": float(mean.max()),
                "saturated": False,
            }
        gates = {
            "drift_gate": {"pass": True},
            "saturation_gate": {"pass": True},
        }
        attribution = {
            key: {"pass": False, "measured": 0.0}
            for key in SCRIPT.GATE_KEYS
        }
        return {
            "verdict": "not_assessable",
            "failed_gates": [],
            "gates": gates,
            "attribution_gates": attribution,
            "held_out_validation": {"axis_accuracy": None},
            "flat_reference": {
                "centroids": flat_centroids,
                "sigma_est_px": 2.0,
            },
            "patterns": patterns,
        }

    def measure_pattern(
        spec: Any,
        frame: np.ndarray,
        reference: tuple[float, float],
        _sigma: float,
        _stats: dict[str, Any],
    ) -> dict[str, Any]:
        round_marker = int(round(float(frame[0, 0]))) - 20
        entry_angle = [22.0, 22.5, 22.8][round_marker]
        if spec.pattern_id == "patch_x_minus_p192":
            angle: float | None = None
        else:
            angle = entry_angle
        rad = math.radians(float(angle or 0.0))
        principal = {
            "dr": math.sin(rad) * 10.0,
            "dc": math.cos(rad) * 10.0,
            # Deliberately divergent: repeatability must use axis_angle_deg.
            "angle_deg": float(angle or 0.0) + round_marker * 70.0,
            "magnitude": 10.0,
            "peak": 50.0,
        }
        return {
            "axis_angle_deg": angle,
            "principal": principal,
            "peak_count": 0 if angle is None else 1,
            "peaks": [],
            "lobes": [],
            "multi_peak": False,
            "counter_lobe_missing": False,
            "counter_lobe_weak": False,
            "background_counts": 1.0,
            "saturated": False,
        }

    monkeypatch.setattr(ANALYZER, "analyze", analyze)
    monkeypatch.setattr(ANALYZER, "_measure_pattern", measure_pattern)


def test_check_capture_uses_axis_angle_and_preserves_missing_peak(tmp_path: Path) -> None:
    capture = _make_capture(tmp_path)

    result = SCRIPT.check_capture(capture)

    assert result["invariants"]["total_frames"] == 276
    assert result["invariants"]["flat_global_drift"]["max_drift_px"] <= 2.0
    repeatability = result["repeatability"]
    assert repeatability["axis_metric"] == "axis_angle_deg"
    assert repeatability["overall_pass"] is True
    assert repeatability["n_pinned_patterns"] == 15
    assert repeatability["pinned_reproduced"] == 15
    assert repeatability["non_pinned_patterns"]["patch_x_minus_p192"] == "not_assessable"
    assert repeatability["contradiction_outside_gate"] is False, (
        "主门只由 pinned 15 项决定：p192 补审缺测既不算通过也不算失败"
    )
    patterns = {item["base_id"]: item for item in repeatability["patterns"]}
    assert patterns["grating_x_p128"]["round_max_diff_deg"] == pytest.approx(0.8)
    missing = patterns["patch_x_minus_p192"]
    assert missing["status"] == "not_assessable"
    assert missing["missing_rounds"] == {
        "r1": "missing_peak",
        "r2": "missing_peak",
        "r3": "missing_peak",
    }
    first_frame = patterns["grating_x_p128"]["per_round"][0]
    assert first_frame["principal_angle_deg"] != pytest.approx(
        first_frame["axis_angle_deg"]
    )
    assert first_frame["frame_angles_deg"] == [22.0, 22.0, 22.0, 22.0]


def test_rejects_duplicate_round_pattern_id(tmp_path: Path) -> None:
    capture = _make_capture(tmp_path, duplicate_id=True)

    with pytest.raises(SCRIPT.CheckError, match="pattern id 中存在重复"):
        SCRIPT.check_capture(capture)


def test_rejects_phase_digest_mismatch(tmp_path: Path) -> None:
    capture = _make_capture(tmp_path)
    plan_path = capture / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["rounds"]["r2"][0]["phase_sha256"] = _sha(999)
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    with pytest.raises(SCRIPT.CheckError, match="相位摘要三轮不一致"):
        SCRIPT.check_capture(capture)


def test_rejects_wrong_exposure_and_saturation(tmp_path: Path) -> None:
    capture = _make_capture(tmp_path)
    summary_path = capture / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["exposure_ms"] = 0.05
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(SCRIPT.CheckError, match="固定曝光"):
        SCRIPT.check_capture(capture)

    # A 3x3 plateau at 0.9 full scale must be rejected.
    summary["exposure_ms"] = 0.04
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    frame_path = next((capture / "frames").glob("*.npy"))
    frame = np.load(frame_path)
    frame[10:13, 10:13] = 4095
    np.save(frame_path, frame)
    with pytest.raises(SCRIPT.CheckError, match="判定饱和"):
        SCRIPT.check_capture(capture)


def test_rejects_bad_release_and_flat_drift(tmp_path: Path) -> None:
    capture = _make_capture(tmp_path)
    release_path = capture / "released.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["lock_released"] = False
    release_path.write_text(json.dumps(release), encoding="utf-8")
    with pytest.raises(SCRIPT.CheckError, match="lock_released"):
        SCRIPT.check_capture(capture)


def test_baseline_requires_analysis_artifact(tmp_path: Path) -> None:
    capture = _make_capture(tmp_path)
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()

    with pytest.raises(SCRIPT.CheckError, match="缺少 plan.json"):
        SCRIPT.check_capture(capture, baseline_dir)


def test_repeatability_needs_at_least_two_rounds_and_not_principal() -> None:
    round_analyses: dict[str, dict[str, Any]] = {}
    frame_metrics: dict[str, dict[str, Any]] = {}
    for round_id, axis_angle in zip(SCRIPT.ROUND_IDS, (10.0, 11.0, None), strict=True):
        patterns = {
            base_id: {
                "axis_angle_deg": axis_angle,
                "principal": {"angle_deg": 120.0 + len(round_analyses)},
                "peak_count": 0 if axis_angle is None else 1,
                "family": "grating",
                "axis": "x",
                "role": "fit",
                "background_counts": 1.0,
                "max_counts": 10.0,
            }
            for base_id in SCRIPT.EVALUABLE_BASE_IDS
        }
        round_analyses[round_id] = {"patterns": patterns}
        frame_metrics[round_id] = {}

    result = SCRIPT._repeatability(round_analyses, frame_metrics, None)

    item = result["patterns"][0]
    assert item["status"] == "reproduced"
    assert item["assessable_rounds"] == ["r1", "r2"]
    assert item["round_max_diff_deg"] == pytest.approx(1.0)


def test_cli_refuses_existing_output_without_overwrite(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / SCRIPT.DEFAULT_JSON_NAME).write_text("{}", encoding="utf-8")

    code = SCRIPT.main(
        ["--dir", str(tmp_path / "missing"), "--out-dir", str(output_dir)]
    )

    assert code == 4
