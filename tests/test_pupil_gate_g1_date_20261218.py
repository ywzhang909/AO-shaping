"""光瞳门控段 G1 当日日期校验的定向测试。

只测纯函数 ``_check_g1_record_date``：不打开设备、不取锁、不跑采集。
覆盖三种现场形态：当日记录（通过）、过期记录（拒绝）、模板/占位符（拒绝）。
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "slm"))

import pupil_gate_capture_20261211 as seg  # noqa: E402

TODAY = date(2026, 12, 18)


def _write(tmp_path: Path, payload: dict[str, object], name: str = "rec.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_g1_accepts_same_day_record(tmp_path: Path) -> None:
    path = _write(
        tmp_path, {"schema": "ao-optical-path-record/v1", "date": "2026-12-18"}
    )
    passed, detail = seg._check_g1_record_date(path, TODAY)
    assert passed is True
    assert "2026-12-18" in detail


def test_g1_rejects_stale_record(tmp_path: Path) -> None:
    path = _write(tmp_path, {"date": "2026-12-16"}, "stale.json")
    passed, detail = seg._check_g1_record_date(path, TODAY)
    assert passed is False
    assert "2026-12-16" in detail and "2026-12-18" in detail


def test_g1_rejects_template_placeholder(tmp_path: Path) -> None:
    """模板的占位符日期不是合法日期，G1 必须判 FAIL。"""
    path = _write(tmp_path, {"template": True, "date": "__FILL_ME__"}, "tpl.json")
    passed, detail = seg._check_g1_record_date(path, TODAY)
    assert passed is False
    assert "date" in detail


def test_g1_rejects_record_without_date(tmp_path: Path) -> None:
    path = _write(tmp_path, {"run_id": "x"}, "nodate.json")
    passed, _ = seg._check_g1_record_date(path, TODAY)
    assert passed is False


def test_g1_rejects_missing_file(tmp_path: Path) -> None:
    passed, detail = seg._check_g1_record_date(tmp_path / "absent.json", TODAY)
    assert passed is False
    assert "缺失" in detail


def test_g1_rejects_none() -> None:
    passed, _ = seg._check_g1_record_date(None, TODAY)
    assert passed is False


def test_g1_rejects_broken_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    passed, _ = seg._check_g1_record_date(path, TODAY)
    assert passed is False


def test_gate_report_marks_g1_failed_for_stale_record(tmp_path: Path) -> None:
    """门禁汇总里 G1 必须是 FAIL，其余门禁判据不受影响。"""
    path = _write(tmp_path, {"date": "2026-12-16"}, "stale.json")
    report = seg._check_gates(
        optical_path_record=path,
        pupil_remeasure={
            "center_x": seg.SHAPE_CENTER_PANEL[0],
            "center_y": seg.SHAPE_CENTER_PANEL[1],
            "radius_x_px": seg.PUPIL_RADIUS_X_PX,
            "radius_y_px": seg.PUPIL_RADIUS_Y_PX,
        },
        dark_frame_count=20,
        reference_drift_px=0.5,
        has_per_shape_flats=True,
        today=TODAY,
    )
    g1 = next(g for g in report.gates if g.name == "G1")
    assert g1.passed is False
    assert report.all_passed is False
    assert all(g.passed for g in report.gates if g.name != "G1")


@pytest.mark.parametrize("value", ["2026-12-18", "2026-12-18T00:00:00Z"])
def test_g1_accepts_date_prefix_and_iso_datetime(tmp_path: Path, value: str) -> None:
    path = _write(tmp_path, {"date": value}, "iso.json")
    passed, _ = seg._check_g1_record_date(path, TODAY)
    assert passed is True
