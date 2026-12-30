"""离线门禁测试：同日 2 px、跨日 40 px + 平场形状复核、无平场 5 px。

所有帧均为合成夹具，不访问设备，不代表实测标定。
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

import scripts.slm.offaxis_physics_aware_capture_20261228 as cap

TZ = timezone(timedelta(hours=8))
BASELINE_DT = datetime(2026, 12, 29, 9, 32, 58, tzinfo=TZ)
NEXT_DAY_DT = datetime(2026, 12, 30, 9, 0, 0, tzinfo=TZ)


def blob(
    x0: float = 96.0,
    y0: float = 96.0,
    sx: float = 11.0,
    sy: float = 11.0,
    size: int = 192,
) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    return 1000.0 * np.exp(-0.5 * (((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2)) + 5.0


def reference_frames() -> list[np.ndarray]:
    return [blob() for _ in range(3)]


def test_default_baseline_is_20261229_101547() -> None:
    assert cap.BASE.name == "offaxis_physics_aware_baseline_20261229_101547.json"
    assert "20261228" not in cap.BASE.name
    assert cap.SAME_DAY_TOL_PX == 2.0
    assert cap.CROSS_DAY_MAX_OFFSET_PX == 40.0
    assert cap.CROSS_DAY_MIN_SIMILARITY == 0.9
    assert cap.CROSS_DAY_NO_FLAT_TOL_PX == 5.0


def test_registered_101547_baseline_content_and_history() -> None:
    ref = json.loads(Path(cap.BASE).read_text(encoding="utf8"))
    zero = ref["zero_order"]
    assert zero["mean"] == pytest.approx([1355.0, 922.0])
    assert zero["measurements"] == [[1355.0, 922.0]] * 3
    assert zero["tol_px"] == 2.0
    assert ref["pass_conditions"]["all_pass"] is True
    assert zero["measured_at"] == "2026-12-29T10:15:50.240391+08:00"
    assert "101547" in zero["flat_reference"]["source_dir"]
    assert zero["flat_reference"]["files"] == [
        "pre_flat_0000_0.npy",
        "pre_flat_0000_1.npy",
        "pre_flat_0000_2.npy",
    ]
    prov = ref["provenance"]
    assert prov["geometry_verified"] is False
    assert "101547" in prov["source_dir"]
    assert prov["source_peaks"] == [748, 710, 861]
    assert prov["supersedes_baseline"].endswith(
        "offaxis_physics_aware_baseline_20261229_095518.json"
    )
    assert prov["supersedes_zero_order_mean"] == pytest.approx(
        [1354.6666666666667, 920.0]
    )
    history = {Path(item["path"]).name: item for item in prov["baseline_history"]}
    assert set(history) == {
        "offaxis_physics_aware_baseline_20261228.json",
        "offaxis_physics_aware_baseline_20261229.json",
        "offaxis_physics_aware_baseline_20261229_095518.json",
    }
    assert history["offaxis_physics_aware_baseline_20261228.json"][
        "zero_order_mean"
    ] == pytest.approx([1363.0, 930.0])
    assert history["offaxis_physics_aware_baseline_20261229.json"][
        "zero_order_mean"
    ] == pytest.approx([1348.0, 917.0])
    assert history["offaxis_physics_aware_baseline_20261229_095518.json"][
        "zero_order_mean"
    ] == pytest.approx([1354.6666666666667, 920.0])
    unregistered = prov["historical_unregistered_captures"]
    assert len(unregistered) == 1
    assert "101104" in unregistered[0]["source_dir"]
    assert unregistered[0]["zero_order_mean"] == pytest.approx([1355.0, 922.0])
    assert unregistered[0]["same_day_offset_hypot_px"] > 2.0
    assert ref["cross_day_reuse"]["same_day_tol_px"] == 2.0
    assert ref["cross_day_reuse"]["max_offset_px"] == 40.0
    assert ref["cross_day_reuse"]["min_similarity"] == 0.9
    assert ref["cross_day_reuse"]["no_flat_fallback_tol_px"] == 5.0
    for name in (
        "offaxis_physics_aware_baseline_20261228.json",
        "offaxis_physics_aware_baseline_20261229.json",
        "offaxis_physics_aware_baseline_20261229_095518.json",
    ):
        assert (Path("data/debug") / name).is_file()


def test_same_day_keeps_2px_threshold() -> None:
    accepted = cap.evaluate_zero_gate(
        baseline_zero_xy=[100.0, 100.0],
        baseline_measured_at=BASELINE_DT,
        current_dt=BASELINE_DT,
        current_xy=(101.0, 101.0),
        current_frames=[blob(120.0, 120.0) for _ in range(3)],
        reference_frames=reference_frames(),
    )
    assert accepted["mode"] == "same_day_zero"
    assert accepted["adopted_limit_px"] == 2.0
    assert accepted["shape_check"] is None
    assert accepted["accepted"] is True

    rejected = cap.evaluate_zero_gate(
        baseline_zero_xy=[100.0, 100.0],
        baseline_measured_at=BASELINE_DT,
        current_dt=BASELINE_DT,
        current_xy=(103.0, 100.0),
        current_frames=[blob(120.0, 120.0) for _ in range(3)],
        reference_frames=reference_frames(),
    )
    assert rejected["accepted"] is False
    assert rejected["adopted_limit_px"] == 2.0


def test_same_day_failure_message_uses_hypot_metric() -> None:
    gate = cap.evaluate_zero_gate(
        baseline_zero_xy=[1348.0, 917.0],
        baseline_measured_at=BASELINE_DT,
        current_dt=BASELINE_DT,
        current_xy=(1354.6666666666667, 920.0),
        current_frames=[blob(96.0 + 7.0, 96.0 + 3.0) for _ in range(3)],
        reference_frames=reference_frames(),
    )
    assert gate["mode"] == "same_day_zero"
    assert gate["accepted"] is False
    assert gate["zero_offset_px"]["hypot"] == pytest.approx(7.310570733153838)
    assert gate["zero_offset_px"]["max_abs_axis"] == pytest.approx(6.666666666666743)
    message = cap.zero_gate_failure_message(1354.6666666666667, 920.0, 771, gate)
    assert "metric=hypot offset=7.311" in message
    assert "limit=2.0 accepted=False" in message
    assert "6.667" not in message


def test_cross_day_failure_message_uses_shape_drift_metric() -> None:
    gate = cap.evaluate_zero_gate(
        baseline_zero_xy=[100.0, 100.0],
        baseline_measured_at=BASELINE_DT,
        current_dt=NEXT_DAY_DT,
        current_xy=(150.0, 100.0),
        current_frames=[blob(96.0 + 50.0, 96.0) for _ in range(3)],
        reference_frames=reference_frames(),
    )
    assert gate["mode"] == "cross_day_flat_shape"
    assert gate["accepted"] is False
    message = cap.zero_gate_failure_message(150.0, 100.0, 500, gate)
    drift = gate["shape_check"]["max_abs_drift_px"]
    assert f"metric=shape_drift_max_axis offset={drift:.3f}" in message
    assert "limit=40.0 accepted=False" in message


def test_cross_day_accepts_40px_with_matching_shape() -> None:
    decision = cap.evaluate_zero_gate(
        baseline_zero_xy=[100.0, 100.0],
        baseline_measured_at=BASELINE_DT,
        current_dt=NEXT_DAY_DT,
        current_xy=(115.0, 87.0),
        current_frames=[blob(96.0 + 15.0, 96.0 - 13.0) for _ in range(3)],
        reference_frames=reference_frames(),
    )
    assert decision["mode"] == "cross_day_flat_shape"
    assert decision["adopted_limit_px"] == 40.0
    assert decision["accepted"] is True
    shape = decision["shape_check"]
    assert shape["similarity"] >= 0.9
    assert shape["max_abs_drift_px"] <= 40.0
    assert shape["shape_within_tolerance"] is True
    assert shape["passed"] is True


def test_cross_day_rejects_offset_over_40px() -> None:
    decision = cap.evaluate_zero_gate(
        baseline_zero_xy=[100.0, 100.0],
        baseline_measured_at=BASELINE_DT,
        current_dt=NEXT_DAY_DT,
        current_xy=(150.0, 100.0),
        current_frames=[blob(96.0 + 50.0, 96.0) for _ in range(3)],
        reference_frames=reference_frames(),
    )
    assert decision["mode"] == "cross_day_flat_shape"
    assert decision["adopted_limit_px"] == 40.0
    assert decision["accepted"] is False
    assert decision["shape_check"]["max_abs_drift_px"] > 40.0
    assert decision["shape_check"]["offset_ok"] is False
    assert decision["shape_check"]["shape_ok"] is True


def test_cross_day_rejects_shape_change_within_offset() -> None:
    decision = cap.evaluate_zero_gate(
        baseline_zero_xy=[100.0, 100.0],
        baseline_measured_at=BASELINE_DT,
        current_dt=NEXT_DAY_DT,
        current_xy=(115.0, 100.0),
        current_frames=[blob(96.0 + 15.0, 96.0, sx=16.0, sy=11.0) for _ in range(3)],
        reference_frames=reference_frames(),
    )
    assert decision["mode"] == "cross_day_flat_shape"
    assert decision["accepted"] is False
    assert decision["shape_check"]["shape_ok"] is False
    assert decision["shape_check"]["shape_within_tolerance"] is False


def test_cross_day_without_flat_falls_back_to_5px() -> None:
    accepted = cap.evaluate_zero_gate(
        baseline_zero_xy=[100.0, 100.0],
        baseline_measured_at=BASELINE_DT,
        current_dt=NEXT_DAY_DT,
        current_xy=(105.0, 100.0),
        current_frames=None,
        reference_frames=None,
    )
    assert accepted["mode"] == "cross_day_no_flat_fallback"
    assert accepted["adopted_limit_px"] == 5.0
    assert accepted["shape_check"] is None
    assert accepted["accepted"] is True

    rejected = cap.evaluate_zero_gate(
        baseline_zero_xy=[100.0, 100.0],
        baseline_measured_at=BASELINE_DT,
        current_dt=NEXT_DAY_DT,
        current_xy=(105.5, 100.0),
        current_frames=[],
        reference_frames=[],
    )
    assert rejected["mode"] == "cross_day_no_flat_fallback"
    assert rejected["adopted_limit_px"] == 5.0
    assert rejected["accepted"] is False


def test_baseline_time_source_explicit_and_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    measured_at = "2026-12-29T09:32:58.987736+08:00"
    ref = {
        "zero_order": {
            "measured_at": measured_at,
            "time_source": "fixture frames.jsonl",
        }
    }
    dt, source = cap.baseline_measured_at(ref)
    assert dt.isoformat() == measured_at
    assert source == "fixture frames.jsonl"

    record = tmp_path / "record.json"
    record_bytes = json.dumps({"start": "2026-12-28T22:19:36+08:00"}).encode()
    record.write_bytes(record_bytes)
    legacy = {
        "zero_order": {},
        "provenance": {
            "source_dir": str(tmp_path),
            "record_sha256": hashlib.sha256(record_bytes).hexdigest(),
        },
    }
    legacy_dt, legacy_source = cap.baseline_measured_at(legacy)
    assert legacy_dt.isoformat() == "2026-12-28T22:19:36+08:00"
    assert "record.json:start" in legacy_source


def test_reference_frames_are_hash_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cap, "SHAPE", (8, 8))
    names = [f"pre_flat_0000_{n}.npy" for n in range(3)]
    hashes = {}
    for n, name in enumerate(names):
        frame = np.full((8, 8), n + 1, dtype=np.uint16)
        np.save(tmp_path / name, frame)
        hashes[name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    ref = {
        "zero_order": {
            "flat_reference": {
                "source_dir": str(tmp_path),
                "files": names,
                "sha256": hashes,
            }
        }
    }
    loaded = cap.load_reference_frames(ref)
    assert len(loaded) == 3
    assert all(frame.dtype == np.float64 for frame in loaded)

    np.save(tmp_path / names[0], np.zeros((8, 8), dtype=np.uint16))
    with pytest.raises(RuntimeError, match="flat reference hash mismatch"):
        cap.load_reference_frames(ref)
