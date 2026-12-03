"""光路指纹的传感器布局字段 (F02)：位深 / CCD 裁剪原点 / 暗场 / 窗口单位 (免设备)。

只在两侧都有记录且不一致时硬拒绝；历史数据缺字段时保持中立 0.5，不得当成不兼容。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ao_shaping.tools.slm.transfer.optical_session import (
    AUTO_APPLY_THRESHOLD,
    compatibility_score,
    compute_optical_fingerprint,
    recommend_load,
)


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _session(tmp_path: Path, *, sensor: dict | None = None) -> Path:
    """最小会话：plan + 相机格式；``sensor`` 非空时写入配置级传感器布局。"""
    root = tmp_path / "session"
    _write(root / "journal.json", [
        {"stage": "plan", "status": "complete",
         "timestamp_utc": "2026-01-01T00:00:00+00:00",
         "plan": {"window_span": 820.0, "window_step": 4.0, "period": 128.0,
                  "control_grid": [640, 640], "fft_size": 1024}},
        {"stage": "geometry", "status": "complete", "zero_xy": [101.5, 208.25]},
    ])
    _write(root / "camera_probe" / "formats.json",
           {"observations": [{"format": "Mono12", "exposure_ms": 0.6, "pixel_size_um": 3.45}]})
    if sensor:
        _write(root / "shape" / "square" / "capture" / "config.json", sensor)
    return root


def test_bit_depth_comes_from_the_format_name(tmp_path):
    fingerprint = compute_optical_fingerprint(_session(tmp_path))
    assert fingerprint["bit_depth"] == 12


def test_window_units_default_to_px_when_the_value_exists(tmp_path):
    fingerprint = compute_optical_fingerprint(_session(tmp_path))
    assert fingerprint["window_span_unit"] == "px"
    assert fingerprint["window_step_unit"] == "px"


def test_absent_sensor_layout_stays_none_not_invented(tmp_path):
    fingerprint = compute_optical_fingerprint(tmp_path / "never_written")
    for key in ("ccd_crop_origin_xy", "bit_depth", "dark_field_sha256", "dark_field_ref",
                "window_span_unit", "window_step_unit"):
        assert key in fingerprint and fingerprint[key] is None, key


def test_crop_origin_and_dark_sha_are_read_from_explicit_keys(tmp_path):
    root = _session(tmp_path, sensor={"ccd_crop_origin_xy": [12, 34],
                                      "dark_field_sha256": "ab" * 32})
    fingerprint = compute_optical_fingerprint(root)
    assert fingerprint["ccd_crop_origin_xy"] == [12, 34]
    assert fingerprint["dark_field_sha256"] == "ab" * 32


def test_dark_field_sidecar_hashes_the_referenced_file(tmp_path):
    root = _session(tmp_path)
    dark = root / "darks" / "mean.npy"
    dark.parent.mkdir(parents=True)
    dark.write_bytes(b"dark-frame-bytes")
    _write(root / "dark_field.json", {"file": str(dark)})
    fingerprint = compute_optical_fingerprint(root)
    assert len(fingerprint["dark_field_sha256"]) == 64
    assert fingerprint["dark_field_ref"]["file"] == str(dark)


@pytest.mark.parametrize("changed", [
    {"dark_field_sha256": "cd" * 32},
    {"bit_depth": 8},
    {"ccd_crop_origin_xy": [5, 5]},
])
def test_a_sensor_layout_mismatch_is_a_hard_rejection(tmp_path, changed):
    base = dict(compute_optical_fingerprint(_session(tmp_path)),
                dark_field_sha256="ab" * 32, ccd_crop_origin_xy=[0, 0])
    candidate = dict(base, **changed)
    result = recommend_load(base, [{"file": "other", "fingerprint": candidate}])
    row = result["ranked"][0]
    assert row["rejected"] is True
    assert result["recommended"] is None
    assert row["score"] <= AUTO_APPLY_THRESHOLD or row["reasons"]


def test_sensor_mismatch_is_not_auto_applied_even_when_otherwise_identical(tmp_path):
    base = dict(compute_optical_fingerprint(_session(tmp_path)), bit_depth=12)
    result = recommend_load(base, [
        {"file": "eight_bit", "fingerprint": dict(base, bit_depth=8)},
        {"file": "same", "fingerprint": dict(base)},
    ])
    rejected = {row["candidate"]["file"]: row for row in result["ranked"] if row["rejected"]}
    assert set(rejected) == {"eight_bit"}
    assert any("位深" in reason for reason in rejected["eight_bit"]["reasons"])
    assert result["recommended"]["candidate"]["file"] == "same"


def test_missing_sensor_fields_on_either_side_are_neutral(tmp_path):
    # 历史指纹没有任何布局字段：不得因为「没记」而拒绝或扣分。
    legacy = {"window_span": 820.0, "zero_xy": [101.5, 208.25]}
    current = compute_optical_fingerprint(_session(tmp_path))
    result = recommend_load(current, [{"file": "legacy", "fingerprint": legacy}])
    row = result["ranked"][0]
    assert row["rejected"] is False
    assert not any("位深" in r or "裁剪" in r or "暗场" in r or "单位" in r
                   for r in row["reasons"])
    score, dimensions = compatibility_score(current, legacy)
    assert all(item["reason"] for item in dimensions)


def test_one_sided_dark_field_does_not_reject(tmp_path):
    base = dict(compute_optical_fingerprint(_session(tmp_path)), dark_field_sha256=None)
    with_dark = dict(base, dark_field_sha256="ef" * 32)
    result = recommend_load(base, [{"file": "dark", "fingerprint": with_dark}])
    assert result["ranked"][0]["rejected"] is False
