"""``diffraction_efficiency.movable_light``：合成采集目录 + 真数据 golden 测试。

合成用例在 ``tmp_path`` 里造 ``config.json`` / ``journal.jsonl`` / 小尺寸
``*.npy`` 帧与同曝光暗帧，帧值是「几个已知亮点 + 一块半径 7 的常数圆盘」，
所以 ``F0 / G0 / S / M0`` 与两圆交叠的通量都能用朴素双循环手算核对；真数据
用例只在登记采集存在的机器上跑，断言 8 项对账全 ok 且聚合值等于登记值。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ao_shaping.tools.slm.calibration.diffraction_efficiency.movable_light import (
    SCHEMA,
    analyze_movable_light,
    disk_mask,
    square_mask,
    write_report_json,
)
from ao_shaping.tools.slm.calibration.diffraction_efficiency.capture import (
    read_capture,
)

SHAPE = (200, 200)
ZERO_CENTER = (100, 100)
PLUS_CENTER = (100, 115)
TARGET_CENTER = (85, 100)
R0, R1, SIDE = 12.0, 10.0, 6.0
SEP, TOL, EXCLUDE = 15.0, 4.0, 8.0
FLAT_AMP = 1000
SHAPE_ZERO_AMP = 700
SHAPE_TARGET_AMP = 300
BLAZE_PLUS_AMP = 1000
DISC_VALUE = 100
DISC_RADIUS = 7


def _disc_pixels(center: tuple[int, int], radius: int) -> list[tuple[int, int]]:
    """朴素双循环数格子：圆盘内全部像素索引（测试用的独立实现）。"""
    return [
        (row, col)
        for row in range(SHAPE[0])
        for col in range(SHAPE[1])
        if (row - center[0]) ** 2 + (col - center[1]) ** 2 <= radius * radius
    ]


def _frame(role: str) -> np.ndarray:
    """按角色造一帧：flat / shaping / blaze 各自的已知亮斑布局。"""
    image = np.zeros(SHAPE, dtype=np.uint16)
    if role.startswith("flat"):
        image[ZERO_CENTER] = FLAT_AMP
    elif role == "shaping":
        image[ZERO_CENTER] = SHAPE_ZERO_AMP
        image[TARGET_CENTER] = SHAPE_TARGET_AMP
    elif role == "blaze":
        for row, col in _disc_pixels(ZERO_CENTER, DISC_RADIUS):
            image[row, col] = DISC_VALUE
        image[PLUS_CENTER] = BLAZE_PLUS_AMP
    return image


def _plus_flux() -> tuple[float, float]:
    """闪耀帧的 ``(g1, g1_inside_zero_disk)``，按定义手算。"""
    zero_pixels = _disc_pixels(ZERO_CENTER, DISC_RADIUS)
    inside = [
        (row, col)
        for row, col in zero_pixels
        if (row - PLUS_CENTER[0]) ** 2 + (col - PLUS_CENTER[1]) ** 2 <= R1 * R1
    ]
    return BLAZE_PLUS_AMP + DISC_VALUE * len(inside), DISC_VALUE * float(len(inside))


SECTIONS = [
    ("flat_pre", "flat_pre"),
    ("blaze_grating", "blaze"),
    ("shaping_target", "shaping"),
    ("dark", "dark"),
    ("flat_mid", "flat_mid"),
    ("blaze_grating", "blaze"),
    ("shaping_target", "shaping"),
    ("flat_post", "flat_post"),
]


def _write_capture(root: Path) -> tuple[Path, Path]:
    """写一个两遍、每遍 8 槽的合成采集目录，返回 (采集目录, 分析 JSON)。"""
    raw = root / "raw"
    raw.mkdir(parents=True)
    entries: list[dict[str, object]] = []
    for index in range(16):
        base_id, role = SECTIONS[index % 8]
        frame_id = base_id if index < 8 else f"{base_id}_r2"
        entries.append(
            {
                "schema": "efficiency-match-capture-journal/v1",
                "id": frame_id,
                "frame_index": index,
                "timestamp_utc": f"2026-01-01T00:00:{index:02d}+00:00",
                "exposure_ms": 0.04,
                "saturated_pixels": 0,
            }
        )
        path = raw / f"{index:04d}_{frame_id}.npy"
        if role == "dark":
            np.save(path, np.zeros(SHAPE, dtype=np.uint16))
        else:
            np.save(path, _frame(role))
    journal_lines = "\n".join(json.dumps(e, ensure_ascii=False) for e in entries)
    (root / "journal.jsonl").write_text(journal_lines + "\n", encoding="utf-8")
    config = {
        "schema": "efficiency-match-capture-config/v1",
        "exposure": {"requested_ms": 0.04, "readback_ms": 0.04},
        "dark_source": "capture",
        "roi_frozen": {
            "r0_px": R0,
            "r1_px": R1,
            "side_px": SIDE,
            "separation_seed_px": SEP,
            "separation_search_px": TOL,
            "zero_order_exclusion_px": EXCLUDE,
        },
    }
    (root / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    g1, _g1_in = _plus_flux()
    analysis = {
        "delta_rc": [TARGET_CENTER[0] - ZERO_CENTER[0], 0.0],
        "photometry": {
            "f0_mean": float(FLAT_AMP),
            "s0_offaxis_mean": 0.0,
            "f0_pass": {"1": float(FLAT_AMP), "2": float(FLAT_AMP)},
        },
        "frames": [
            {
                "role": "shaping",
                "b_zero": float(SHAPE_ZERO_AMP),
                "s": float(SHAPE_TARGET_AMP),
            }
            for _ in range(4)
        ],
        "passes": [
            {
                "pass": pass_index,
                "c_pass": [float(ZERO_CENTER[0]), float(ZERO_CENTER[1])],
                "eta_d": [g1 / FLAT_AMP, g1 / FLAT_AMP],
            }
            for pass_index in (1, 2)
        ],
    }
    analysis_path = root / "analysis.json"
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return root, analysis_path


def test_read_capture_roles_and_windows(tmp_path: Path) -> None:
    """帧数 / 角色 / 两遍切分 / 冻结窗口尺寸都来自采集目录。"""
    capture_dir, _analysis = _write_capture(tmp_path / "capture")
    capture = read_capture(capture_dir)

    assert len(capture.frames) == 16
    roles = [f.role for f in capture.frames]
    assert (
        roles.count("flat_pre") + roles.count("flat_mid") + roles.count("flat_post")
        == 6
    )
    assert roles.count("shaping") == 4
    assert roles.count("blaze") == 4
    assert roles.count("dark") == 2
    assert [f.pass_index for f in capture.frames].count(2) == 8
    assert capture.dark is not None
    assert capture.dark.shape == SHAPE
    assert (capture.r0_px, capture.r1_px, capture.side_px) == (R0, R1, SIDE)
    assert all(f.exposure_ms == pytest.approx(0.04) for f in capture.frames)
    assert not any(f.saturated for f in capture.frames)


def test_read_capture_missing_dark_stays_none(tmp_path: Path) -> None:
    """暗帧缺失时 ``dark=None``（不得静默当成 0）。"""
    capture_dir, _analysis = _write_capture(tmp_path / "capture")
    for path in (capture_dir / "raw").glob("*dark*.npy"):
        path.unlink()
    capture = read_capture(capture_dir)
    assert capture.dark is None


def test_analyze_movable_light_arithmetic_and_overlap(tmp_path: Path) -> None:
    """聚合算术恒等式、8 项对账与两圆交叠的手算值。"""
    capture_dir, analysis_path = _write_capture(tmp_path / "capture")
    report = analyze_movable_light(capture_dir, analysis_path)

    g1, g1_inside = _plus_flux()
    moved = float(FLAT_AMP - SHAPE_ZERO_AMP)
    delta_s = float(SHAPE_TARGET_AMP - 0.0)

    assert report.f0 == pytest.approx(FLAT_AMP)
    assert report.g0 == pytest.approx(SHAPE_ZERO_AMP)
    assert report.s0 == pytest.approx(0.0)
    assert report.s == pytest.approx(SHAPE_TARGET_AMP)
    assert report.moved == pytest.approx(moved)
    assert report.delta_s == pytest.approx(delta_s)
    assert report.m0 == pytest.approx(g1)
    assert report.r_over_f0 == pytest.approx(moved / FLAT_AMP)
    assert report.ds_over_m0 == pytest.approx(delta_s / g1)

    # 两圆交叠：圆心距 15 < r0 + r1 = 22，交叠区通量 = 100 × 落在 +1 盘内的圆盘格子数
    overlap = report.overlap
    assert overlap.sep_px_min == pytest.approx(SEP)
    assert overlap.sep_px_max == pytest.approx(SEP)
    assert overlap.r0_plus_r1_px == pytest.approx(R0 + R1)
    assert overlap.g1_inside_zero_disk_mean == pytest.approx(g1_inside)
    assert overlap.g1_inside_zero_disk_frac_mean == pytest.approx(g1_inside / g1)
    assert overlap.m0_clean_upper_bound == pytest.approx(g1 - g1_inside)
    assert overlap.m0_clean_upper_bound == pytest.approx(float(BLAZE_PLUS_AMP))
    assert overlap.r_over_m0_clean == pytest.approx(moved / (g1 - g1_inside))
    assert overlap.movable_light_upper_bound_valid is True

    assert len(report.checks) == 8
    assert report.all_checks_ok is True
    assert report.frames[0].role == "flat_pre"
    assert report.frames[0].center_rc == pytest.approx(ZERO_CENTER)
    assert [f for f in report.frames if f.role == "blaze"][0].plus1_rc == pytest.approx(
        PLUS_CENTER
    )


def test_report_json_schema_and_key_order(tmp_path: Path) -> None:
    """JSON schema、顶层键顺序与相对路径。"""
    capture_dir, analysis_path = _write_capture(tmp_path / "capture")
    report = analyze_movable_light(capture_dir, analysis_path)
    out = write_report_json(report, tmp_path / "out" / "movable_light.json")
    payload = json.loads(out.read_text(encoding="utf-8"))

    assert payload["schema"] == SCHEMA
    assert list(payload) == [
        "schema",
        "capture_dir",
        "analysis_json",
        "windows",
        "aggregates",
        "window_overlap",
        "frames",
        "checks",
        "verdict",
    ]
    assert list(payload["aggregates"]) == [
        "f0",
        "g0",
        "moved",
        "s0",
        "s",
        "delta_s",
        "m0",
        "r_over_f0",
        "ds_over_f0",
        "m0_over_f0",
        "r_over_m0",
        "ds_over_m0",
    ]
    assert payload["verdict"]["all_checks_ok"] is True
    assert payload["frames"][0]["role"] == "flat_pre"
    assert "\\" not in payload["capture_dir"]


def test_masks_cover_expected_pixels() -> None:
    """掩膜原语自检：圆盘/方框的像素覆盖与朴素实现一致。"""
    assert disk_mask(SHAPE, ZERO_CENTER, DISC_RADIUS).sum() == len(
        _disc_pixels(ZERO_CENTER, DISC_RADIUS)
    )
    square = square_mask(SHAPE, TARGET_CENTER, SIDE)
    assert int(square.sum()) == int(SIDE + 1) * int(SIDE + 1)


REGISTERED_CAPTURE = Path("data/debug/efficiency_match/offaxis_20261128_capture_P32")
REGISTERED_ANALYSIS = Path(
    "data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json"
)


@pytest.mark.skipif(not REGISTERED_CAPTURE.exists(), reason="登记采集不在本机")
def test_registered_capture_golden() -> None:
    """真数据：8 项对账全 ok，聚合与交叠诊断等于登记值（rel=1e-6）。"""
    report = analyze_movable_light(REGISTERED_CAPTURE, REGISTERED_ANALYSIS)

    assert report.all_checks_ok is True
    for check in report.checks:
        assert check.ok, check
    assert report.f0 == pytest.approx(336358.8645833333, rel=1e-6)
    assert report.g0 == pytest.approx(167488.96875, rel=1e-6)
    assert report.moved == pytest.approx(168869.8958333333, rel=1e-6)
    assert report.s0 == pytest.approx(2542.5416666666665, rel=1e-6)
    assert report.s == pytest.approx(105741.53125, rel=1e-6)
    assert report.delta_s == pytest.approx(103198.98958333333, rel=1e-6)
    assert report.m0 == pytest.approx(213265.0625, rel=1e-6)

    overlap = report.overlap
    assert overlap.sep_px_min == pytest.approx(58.74925169834154, rel=1e-6)
    assert overlap.sep_px_max == pytest.approx(60.94869364258539, rel=1e-6)
    assert overlap.r0_plus_r1_px == pytest.approx(108.0)
    assert overlap.g1_inside_zero_disk_mean == pytest.approx(91423.203125, rel=1e-6)
    assert overlap.g1_inside_zero_disk_frac_mean == pytest.approx(
        0.4289475372269007, rel=1e-6
    )
    assert overlap.blaze_zero_disk_over_f0_mean == pytest.approx(
        0.5124492841552446, rel=1e-6
    )
    assert overlap.m0_clean_upper_bound == pytest.approx(121841.859375, rel=1e-6)
    assert overlap.m0_clean_over_f0 == pytest.approx(0.36223769373800324, rel=1e-6)
    assert overlap.r_over_m0_clean == pytest.approx(1.3859760241641774, rel=1e-6)
    assert overlap.movable_light_upper_bound_valid is False
