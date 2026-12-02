#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W1130 #247 方向判据判读器的合成帧契约测试（不碰设备、不读归档数据）。

全部数据都在 ``tmp_path`` 里用 numpy 合成：高斯 0 级 + 各探针主级，按一个
已知的 2x2 映射落点。覆盖 7 条：全 PASS、B 轴旋转超差、A pitch 缩放超差、
缺 ``--r2``、270° 环绕、输入目录只读、``--out`` 在仓库外。
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts.slm import hw_window_20261130_direction_verdict as verdict

SHAPE = (260, 260)
ZERO_ROW = 130.0
ZERO_COL = 130.0
K_PX = verdict.PITCH_REF_PX_128 * 128.0  # px per (cycle / panel-pixel)
FRAMES_PER_PATTERN = 2


def _gaussian(peak: float, row: float, col: float, sigma: float) -> np.ndarray:
    yy, xx = np.ogrid[: SHAPE[0], : SHAPE[1]]
    return peak * np.exp(-((yy - row) ** 2 + (xx - col) ** 2) / (2.0 * sigma**2))


def _frame(displacement: tuple[float, float] | None) -> np.ndarray:
    image = _gaussian(1500.0, ZERO_ROW, ZERO_COL, 3.0)
    if displacement is not None:
        image = image + _gaussian(
            600.0, ZERO_ROW + displacement[0], ZERO_COL + displacement[1], 2.0
        )
    return image


def _map_matrix() -> np.ndarray:
    """(dr, dc) = A @ (fy, fx) with column separation exactly 88.544 deg."""
    fx_angle = math.radians(90.0 - verdict.AXIS_SEPARATION_EXPECTED_DEG)
    fy_column = np.array([K_PX, 0.0])
    fx_column = np.array([K_PX * math.sin(fx_angle), K_PX * math.cos(fx_angle)])
    return np.column_stack([fy_column, fx_column])


def _displacement(pid: str, scale: float = 1.0) -> tuple[float, float]:
    _, kr, kc = verdict.probe_table()[pid]
    vector = _map_matrix() @ np.array([kr, kc], dtype=np.float64)
    return (float(vector[0] * scale), float(vector[1] * scale))


def _write_frames(
    frames: Path, pid: str, displacement: tuple[float, float] | None
) -> None:
    for index in range(FRAMES_PER_PATTERN):
        np.save(
            frames / f"{len(list(frames.glob('*.npy'))):04d}_{pid}.npy",
            _frame(displacement),
        )


def _make_capture(
    path: Path,
    ids: tuple[str, ...],
    *,
    scale: float = 1.0,
    angle_override: dict[str, float] | None = None,
) -> Path:
    frames = path / "frames"
    frames.mkdir(parents=True)
    _write_frames(frames, "flat", None)
    for pid in ids:
        displacement = _displacement(pid, scale)
        if angle_override and pid in angle_override:
            distance = math.hypot(*displacement)
            angle = math.radians(angle_override[pid])
            displacement = (distance * math.sin(angle), distance * math.cos(angle))
        _write_frames(frames, pid, displacement)
    return path


def _ten_ids() -> tuple[str, ...]:
    return verdict.ten_probe_ids()


def _blaze_ids() -> tuple[str, ...]:
    return tuple(
        pid for pid, kind, _, _ in verdict.solver().PROBES if kind == "blaze2d"
    )


def _full_ids() -> tuple[str, ...]:
    return _ten_ids() + _blaze_ids()


def _read_json(out: Path) -> dict:
    return json.loads((out / "direction_verdict.json").read_text(encoding="utf-8"))


def _snapshot(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _make_capture_convention(
    path: Path, ids: tuple[str, ...], convention: str, *, scale: float = 1.0
) -> Path:
    """Capture whose spots sit exactly on ``convention``'s reference directions."""
    frames = path / "frames"
    frames.mkdir(parents=True)
    _write_frames(frames, "flat", None)
    for pid in ids:
        distance = verdict.expected_pitch_px(verdict.probe_period_px(pid)) * scale
        angle = math.radians(verdict.reference_deg(pid, convention))
        _write_frames(frames, pid, (distance * math.sin(angle), distance * math.cos(angle)))
    return path


def _run(
    tmp_path: Path, *, convention: str | None = None, grating_axis: bool = False, **captures
) -> tuple[int, dict]:
    out = tmp_path / "out"
    argv = ["--out", str(out)]
    if convention is not None:
        argv += ["--convention", convention]
    if grating_axis:
        argv += ["--grating-axis"]
    for label in ("r1", "r2", "full"):
        if label in captures:
            argv += [f"--{label}", str(captures[label])]
    code = verdict.main(argv)
    return code, _read_json(out)


def test_reuses_frozen_solver_pure_functions() -> None:
    assert verdict.SOLVER_PATH.is_file()
    assert verdict.solver().FREEZE_RULES["axis_separation_tol_deg"] == 2.0
    assert verdict.solver().FREEZE_RULES["axis_separation_expected_deg"] == 88.544
    assert verdict.probe_period_px("grating_x_p128") == 128.0
    assert verdict.probe_period_px("tilt_y_plus") == 120.0
    assert verdict.probe_period_px("ladder_x") == 96.0


def test_all_criteria_pass_on_consistent_synthetic_map(tmp_path: Path) -> None:
    r1 = _make_capture(tmp_path / "r1", verdict.SIX_DIRECTION_IDS)
    r2 = _make_capture(tmp_path / "r2", verdict.SIX_DIRECTION_IDS)
    full = _make_capture(tmp_path / "full", _full_ids())

    code, report = _run(tmp_path, r1=r1, r2=r2, full=full)

    assert code == 0
    assert report["direction_freeze_pass"] is True
    assert report["six_direction_2of2"]["value"] is True
    assert report["ten_direction_alpha_beta"]["value"] is True
    assert report["blaze2d_frozen"]["value"] is True
    assert report["not_assessable"] == []
    assert (
        abs(report["ten_direction_alpha_beta"]["column_separation_deg"] - 88.544) < 0.05
    )
    assert report["blaze2d_frozen"]["value"] is True
    # 复用 solve 的列向角约定：fx ≈ 1.456°, fy ≈ 90°
    columns = report["ten_direction_alpha_beta"]["column_angles_deg"]
    assert abs(columns["fy"]["angle_deg"] - 90.0) < 0.05
    assert abs(columns["fx"]["angle_deg"] - (90.0 - 88.544)) < 0.05
    # 两遍同 id 位移差信息项应接近 0
    for row in report["six_direction_2of2"]["same_id_shift_between_rounds"]:
        assert row["euclid_px"] < 0.05


def test_rotated_grating_y_fails_ten_direction(tmp_path: Path) -> None:
    r1 = _make_capture(tmp_path / "r1", verdict.SIX_DIRECTION_IDS)
    r2 = _make_capture(tmp_path / "r2", verdict.SIX_DIRECTION_IDS)
    full = _make_capture(
        tmp_path / "full", _full_ids(), angle_override={"grating_y_p128": 45.0}
    )

    code, report = _run(tmp_path, r1=r1, r2=r2, full=full)

    ten = report["ten_direction_alpha_beta"]
    assert code == 1
    assert ten["value"] is False
    assert ten["separation_pass"] is False
    assert report["direction_freeze_pass"] is False


def test_scaled_pitch_fails_six_direction(tmp_path: Path) -> None:
    r1 = _make_capture(tmp_path / "r1", verdict.SIX_DIRECTION_IDS, scale=1.2)
    r2 = _make_capture(tmp_path / "r2", verdict.SIX_DIRECTION_IDS, scale=1.2)
    full = _make_capture(tmp_path / "full", _full_ids())

    code, report = _run(tmp_path, r1=r1, r2=r2, full=full)

    six = report["six_direction_2of2"]
    assert code == 1
    assert six["value"] is False
    assert six["rounds"]["r1"]["passed"] is False
    assert all(not row["pitch_ratio_pass"] for row in six["rounds"]["r1"]["per_probe"])
    assert report["ten_direction_alpha_beta"]["value"] is True
    assert report["blaze2d_frozen"]["value"] is True


def test_missing_r2_marks_not_assessable_and_exits_one(tmp_path: Path) -> None:
    r1 = _make_capture(tmp_path / "r1", verdict.SIX_DIRECTION_IDS)
    full = _make_capture(tmp_path / "full", _full_ids())

    code, report = _run(tmp_path, r1=r1, full=full)

    six = report["six_direction_2of2"]
    assert code == 1
    assert six["value"] is None
    assert six["status"] == "not_assessable"
    assert report["direction_freeze_pass"] is False
    assert any("r2: capture not provided" in item for item in report["not_assessable"])


def test_tilt_y_minus_270deg_wraparound_is_not_misjudged(tmp_path: Path) -> None:
    override = {"tilt_y_minus": 268.0}
    r1 = _make_capture(
        tmp_path / "r1", verdict.SIX_DIRECTION_IDS, angle_override=override
    )
    r2 = _make_capture(
        tmp_path / "r2", verdict.SIX_DIRECTION_IDS, angle_override=override
    )
    full = _make_capture(tmp_path / "full", _full_ids())

    code, report = _run(tmp_path, r1=r1, r2=r2, full=full)

    row = next(
        item
        for item in report["six_direction_2of2"]["rounds"]["r1"]["per_probe"]
        if item["id"] == "tilt_y_minus"
    )
    assert code == 0
    assert row["status"] == "ok"
    assert abs(row["angle_deg"] - 268.0) < 0.1
    assert row["angle_gap_deg"] <= verdict.DEG_TOL_DEG
    assert row["pass"] is True


def test_input_directories_are_not_written(tmp_path: Path) -> None:
    r1 = _make_capture(tmp_path / "r1", verdict.SIX_DIRECTION_IDS)
    r2 = _make_capture(tmp_path / "r2", verdict.SIX_DIRECTION_IDS)
    full = _make_capture(tmp_path / "full", _full_ids())
    before = {root.name: _snapshot(root) for root in (r1, r2, full)}

    code, _ = _run(tmp_path, r1=r1, r2=r2, full=full)

    after = {root.name: _snapshot(root) for root in (r1, r2, full)}
    assert code == 0
    assert before == after


def test_out_directory_outside_repo_is_created(tmp_path: Path) -> None:
    r1 = _make_capture(tmp_path / "r1", verdict.SIX_DIRECTION_IDS)
    r2 = _make_capture(tmp_path / "r2", verdict.SIX_DIRECTION_IDS)
    full = _make_capture(tmp_path / "full", _full_ids())
    out = tmp_path / "nested" / "verdict-out"
    assert not out.exists()
    assert not out.resolve().is_relative_to(verdict.ROOT)

    code = verdict.main(
        [
            "--r1",
            str(r1),
            "--r2",
            str(r2),
            "--full",
            str(full),
            "--out",
            str(out),
        ]
    )

    assert code == 0
    assert (out / "direction_verdict.json").is_file()
    assert (out / "direction_verdict.md").is_file()
    assert "direction_freeze_pass" in (out / "direction_verdict.md").read_text(
        encoding="utf-8"
    )


def test_unreadable_input_returns_two(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    out = tmp_path / "out"
    code = verdict.main(["--r1", str(missing), "--out", str(out)])
    assert code == 2
    assert not out.exists()


def test_p0b_row_convention_reproduces_axis_transposed_map(tmp_path: Path) -> None:
    """预注册缺陷 #2：panel-x → CCD row 时，只有 p0b_row 口径判 A=PASS。"""
    assert verdict.reference_deg("tilt_x_plus", "p0b_row") == 270.0
    assert verdict.reference_deg("tilt_x_minus", "p0b_row") == 90.0
    assert verdict.reference_deg("tilt_y_plus", "p0b_row") == 0.0
    assert verdict.reference_deg("tilt_y_minus", "p0b_row") == 180.0
    r1 = _make_capture_convention(
        tmp_path / "r1", verdict.SIX_DIRECTION_IDS, "p0b_row"
    )
    r2 = _make_capture_convention(
        tmp_path / "r2", verdict.SIX_DIRECTION_IDS, "p0b_row"
    )
    full = _make_capture(tmp_path / "full", _full_ids())

    default_code, default_report = _run(tmp_path / "default", r1=r1, r2=r2, full=full)
    fixed_code, fixed_report = _run(
        tmp_path / "fixed", convention="p0b_row", r1=r1, r2=r2, full=full
    )

    assert default_code == 1
    assert default_report["six_direction_2of2"]["value"] is False
    assert default_report["criteria_revision"]["default_is_prereg"] is True
    assert fixed_code == 0
    assert fixed_report["six_direction_2of2"]["value"] is True
    for round_data in fixed_report["six_direction_2of2"]["rounds"].values():
        assert round_data["reference_convention"] == "p0b_row"
        assert all(row["angle_gap_deg"] <= verdict.DEG_TOL_DEG for row in round_data["per_probe"])
    assert fixed_report["direction_freeze_pass"] is True


def test_grating_axis_mode_neutralises_opposite_lobe_only(tmp_path: Path) -> None:
    """±1 简并：grating 落点翻 180° 时按轴判通过，tilt 仍严格判。"""
    override = {
        "grating_x_p128": 180.0,
        "grating_y_p128": 270.0,
    }
    r1 = _make_capture(
        tmp_path / "r1", verdict.SIX_DIRECTION_IDS, angle_override=override
    )
    r2 = _make_capture(
        tmp_path / "r2", verdict.SIX_DIRECTION_IDS, angle_override=override
    )
    full = _make_capture(tmp_path / "full", _full_ids())

    strict_code, strict = _run(tmp_path / "strict", r1=r1, r2=r2, full=full)
    axis_code, axis = _run(
        tmp_path / "axis", grating_axis=True, r1=r1, r2=r2, full=full
    )

    assert strict_code == 1
    assert strict["six_direction_2of2"]["value"] is False
    assert axis_code == 0
    assert axis["criteria_revision"]["grating_axis_mode"] is True
    rows = {row["id"]: row for row in axis["six_direction_2of2"]["rounds"]["r1"]["per_probe"]}
    assert rows["grating_x_p128"]["pass"] is True
    assert rows["grating_x_p128"]["axis_gap_deg"] <= verdict.DEG_TOL_DEG
    assert rows["tilt_x_plus"]["pass"] is True

    # tilt 不享受按轴放宽：人为把 tilt 翻 180° 仍应 FAIL。
    bad_override = {"tilt_x_plus": 180.0}
    r1_bad = _make_capture(
        tmp_path / "r1_bad", verdict.SIX_DIRECTION_IDS, angle_override=bad_override
    )
    r2_bad = _make_capture(
        tmp_path / "r2_bad", verdict.SIX_DIRECTION_IDS, angle_override=bad_override
    )
    bad_code, bad = _run(
        tmp_path / "bad", grating_axis=True, r1=r1_bad, r2=r2_bad, full=full
    )
    assert bad_code == 1
    assert bad["six_direction_2of2"]["value"] is False
