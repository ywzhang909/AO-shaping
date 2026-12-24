"""A1/A4/A5/A6 纯函数测试: 单帧饱和追踪 / 暗帧与标尺 / 结果导出 / 径向剖线。

全部离线运行, 不需要硬件与显示环境; 只测数值层, UI 接线见
``test_beam_quality_offline_export.py``。
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from ao_shaping.gui.ccd.beam_quality.analyzer import (
    SaturationEventTracker,
    analyze_frame,
    saturation_ratio,
)
from ao_shaping.gui.ccd.beam_quality.measurement import (
    MeasurementConfig,
    apply_dark_frame,
    background_source_label,
    format_scale_text,
    load_measurement_config,
    prepare_measurement_frame,
)
from ao_shaping.gui.ccd.beam_quality.profiles import azimuthal_profile, radial_profile
from ao_shaping.gui.ccd.beam_quality.result_export import (
    RESULT_CSV_HEADER,
    build_result_record,
    export_result_csv,
    export_result_json,
)


def _gaussian(
    size: int = 128,
    center: tuple[float, float] = (64.0, 64.0),
    sigma: float = 8.0,
    amplitude: float = 1000.0,
) -> np.ndarray:
    """无背景各向同性高斯帧 (float64)。"""
    yy, xx = np.mgrid[0:size, 0:size]
    r2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
    return amplitude * np.exp(-r2 / (2.0 * sigma**2))


# ------------------------------------------------------------------ A1 单帧饱和
def test_saturation_event_tracker_window_and_reset() -> None:
    """最近窗口保留单帧最大占比与事件计数; 旧帧滑出即作废, reset 后 NaN。"""
    tracker = SaturationEventTracker(window_frames=2)
    saturated = np.full((32, 32), 255, dtype=np.uint8)
    clean = np.zeros((32, 32), dtype=np.uint8)

    max_ratio, events = tracker.update(saturated)
    assert max_ratio == pytest.approx(1.0)
    assert events == 1
    max_ratio, events = tracker.update(clean)
    assert max_ratio == pytest.approx(1.0), "饱和帧仍在窗口内"
    assert events == 1

    tracker.update(clean)
    max_ratio, events = tracker.update(clean)
    assert max_ratio == pytest.approx(0.0), "饱和帧已滑出窗口"
    assert events == 0

    tracker.reset()
    assert math.isnan(tracker.max_ratio)
    assert tracker.event_count == 0


def test_single_frame_saturation_survives_averaging() -> None:
    """两帧平均后 sat_ratio 被稀释, 单帧统计仍报饱和事件。"""
    tracker = SaturationEventTracker(window_frames=4)
    saturated = np.full((32, 32), 255, dtype=np.uint8)
    clean = np.zeros((32, 32), dtype=np.uint8)
    tracker.update(saturated)
    tracker.update(clean)

    averaged = analyze_frame((saturated + clean) / 2.0)
    assert averaged.sat_ratio < 1.0, "平均把满量程帧稀释了"
    assert tracker.max_ratio == pytest.approx(1.0)
    assert tracker.event_count == 1
    assert saturation_ratio(saturated) == pytest.approx(1.0)
    assert saturation_ratio(clean) == pytest.approx(0.0)


# ------------------------------------------------------------------ A4 暗帧/标尺
def test_apply_dark_frame_does_not_clip_negatives() -> None:
    """暗帧减除保持解析等价, 不做负值裁剪。"""
    frame = np.full((4, 4), 5.0)
    dark = np.full((4, 4), 10.0)
    assert apply_dark_frame(frame, dark) == pytest.approx(np.full((4, 4), -5.0))
    with pytest.raises(ValueError, match="尺寸"):
        apply_dark_frame(frame, np.full((2, 2), 1.0))


def test_prepared_dark_frame_matches_explicit_background() -> None:
    """先减暗帧再 background=0.0 与已知背景口径的分析结果一致。"""
    img = _gaussian()
    dark = np.full_like(img, 7.0)
    config = MeasurementConfig(use_dark=True, dark_frame=dark, dark_source="合成暗场")
    prepared = prepare_measurement_frame(img + dark, config)
    assert prepared.background == 0.0
    assert "暗帧减除" in prepared.background_source
    assert "帧内中值估算" in prepared.background_source, "两种背景来源并列显示"

    direct = analyze_frame(img + dark - dark, background=0.0)
    measured = analyze_frame(prepared.frame, background=prepared.background)
    assert measured.cx == pytest.approx(direct.cx, abs=1e-6)
    assert measured.cy == pytest.approx(direct.cy, abs=1e-6)
    assert measured.ellipse is not None and direct.ellipse is not None
    assert measured.ellipse.semi_major == pytest.approx(
        direct.ellipse.semi_major, abs=1e-6
    )
    reference = analyze_frame(img, background=0.0)
    assert measured.cx == pytest.approx(reference.cx, abs=1e-6)


def test_default_measurement_config_changes_nothing() -> None:
    """默认配置: 不减暗帧、background=None 走既有帧内中值估算。"""
    img = _gaussian()
    prepared = prepare_measurement_frame(img, MeasurementConfig())
    assert prepared.background is None
    assert prepared.frame == pytest.approx(img)
    default_metrics = analyze_frame(img)
    prepared_metrics = analyze_frame(prepared.frame, background=prepared.background)
    assert prepared_metrics.cx == pytest.approx(default_metrics.cx, abs=1e-9)


def test_format_scale_text_px_and_optional_um() -> None:
    """尺度以 px 为主; 有节距时并列 μm, 空椭圆给占位符。"""
    metrics = analyze_frame(_gaussian())
    text_px = format_scale_text(metrics)
    assert "px" in text_px and "μm" not in text_px
    text_um = format_scale_text(metrics, pixel_pitch_um=2.2)
    assert "px" in text_um and "μm" in text_um
    assert metrics.ellipse is not None
    expected = metrics.ellipse.semi_major * 2.2
    assert f"{expected:.1f} μm" in text_um
    empty = dataclasses.replace(metrics, ellipse=None)
    assert "—" in format_scale_text(empty)


def test_load_measurement_config_from_json(tmp_path) -> None:
    """只读 JSON 配置: 节距/暗场开关/暗帧来源; 缺暗帧或文件缺失报错。"""
    dark_path = tmp_path / "dark.npy"
    np.save(dark_path, np.full((8, 8), 3.0))
    config_path = tmp_path / "measurement.json"
    config_path.write_text(
        json.dumps({"pixel_pitch_um": 2.2, "use_dark": True, "dark_frame": "dark.npy"}),
        encoding="utf-8",
    )
    config = load_measurement_config(config_path)
    assert config.pixel_pitch_um == pytest.approx(2.2)
    assert config.use_dark is True
    assert config.dark_frame is not None
    assert config.dark_frame == pytest.approx(np.full((8, 8), 3.0))
    assert "dark.npy" in (config.dark_source or "")
    assert "启用: 暗帧减除" in background_source_label(config)

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"use_dark": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="dark_frame"):
        load_measurement_config(bad)
    with pytest.raises(ValueError, match="不存在"):
        load_measurement_config(tmp_path / "missing.json")


# ------------------------------------------------------------------ A6 径向剖线
def test_radial_profile_matches_analytic_gaussian() -> None:
    """高斯合成图: 径向峰值在中心, 半高半径 ≈ σ·sqrt(2 ln2)。"""
    sigma = 8.0
    profile = radial_profile(_gaussian(sigma=sigma), center=(64.0, 64.0), step_px=0.5)
    assert profile is not None
    assert profile.peak_radius_px < 1.0
    analytic = sigma * math.sqrt(2.0 * math.log(2.0))
    assert profile.half_max_radius_px == pytest.approx(analytic, abs=0.35)
    assert profile.peak_intensity == pytest.approx(1000.0, rel=0.05)
    assert profile.energy.shape == profile.radii_px.shape
    assert np.all(np.diff(profile.radii_px) > 0.0)


def test_radial_and_azimuthal_reject_invalid_frames() -> None:
    """空白 / 非有限 / 空帧 / 非法参数一律返回 None 而不是异常。"""
    assert radial_profile(np.zeros((16, 16))) is None
    bad = np.zeros((16, 16))
    bad[0, 0] = np.nan
    assert radial_profile(bad) is None
    assert radial_profile(np.empty((0, 0))) is None
    assert radial_profile(_gaussian(), step_px=0.0) is None
    assert azimuthal_profile(np.zeros((16, 16))) is None
    assert azimuthal_profile(bad) is None
    assert azimuthal_profile(_gaussian(), radius_px=-1.0) is None


def test_azimuthal_profile_is_flat_for_isotropic_gaussian() -> None:
    """各向同性高斯的圆环方位角强度近似常数, 角度覆盖 [0, 360)。"""
    result = azimuthal_profile(
        _gaussian(), center=(64.0, 64.0), radius_px=10.0, bins=180
    )
    assert result is not None
    assert len(result.angles_deg) == 180
    assert float(result.angles_deg.min()) >= 0.0
    assert float(result.angles_deg.max()) < 360.0
    assert float(result.mean_intensity.std() / result.mean_intensity.mean()) < 0.05
    assert result.radius_px == pytest.approx(10.0)


# ------------------------------------------------------------------ A5 结果导出
def _record(**overrides):
    metrics = analyze_frame(_gaussian())
    kwargs = {
        "exposure_ms": 2.0,
        "source": "合成测试",
        "background_source": "帧内中值估算",
        "pixel_pitch_um": 2.2,
    }
    kwargs.update(overrides)
    return metrics, build_result_record(metrics, **kwargs)


def test_export_result_json_roundtrip(tmp_path) -> None:
    """JSON 含口径说明与 px/μm 并列椭圆字段, 可读回且数值一致。"""
    metrics, record = _record()
    target = export_result_json(record, tmp_path / "result.json")
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert "半高" in payload["conventions"]["ellipse"]
    assert "D4σ" in payload["conventions"]["ellipse"]
    assert payload["exposure_ms"] == pytest.approx(2.0)
    assert payload["source"] == "合成测试"
    assert payload["timestamp_iso"]
    ellipse_px = payload["ellipse_px"]["semi_major_px"]
    assert payload["ellipse_um"]["semi_major_um"] == pytest.approx(ellipse_px * 2.2)
    assert metrics.ellipse is not None
    assert ellipse_px == pytest.approx(metrics.ellipse.semi_major)
    assert payload["gaussian_fit_px"]["x"]["sigma_px"] is not None


def test_export_result_csv_header_and_single_row(tmp_path) -> None:
    """CSV 表头即约定列序, 单行数据, 关键列可解析。"""
    _metrics, record = _record()
    target = export_result_csv(record, tmp_path / "result.csv")
    with target.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert tuple(rows[0].keys()) == RESULT_CSV_HEADER
    assert float(rows[0]["semi_major_px"]) > 0.0
    assert float(rows[0]["semi_major_um"]) == pytest.approx(
        float(rows[0]["semi_major_px"]) * 2.2
    )
    assert "半高" in rows[0]["ellipse_convention"]


def test_export_result_nan_becomes_null_or_empty(tmp_path) -> None:
    """无椭圆/无拟合时 JSON 写 null (无 NaN 字面量), CSV 写空单元格。"""
    metrics = analyze_frame(_gaussian())
    empty = dataclasses.replace(metrics, ellipse=None, x_fit=None, y_fit=None)
    record = build_result_record(empty, pixel_pitch_um=2.2)
    json_target = export_result_json(record, tmp_path / "empty.json")
    text = json_target.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    payload = json.loads(text)
    assert payload["ellipse_px"]["semi_major_px"] is None
    assert payload["gaussian_fit_px"]["x"]["sigma_px"] is None

    csv_target = export_result_csv(record, tmp_path / "empty.csv")
    with csv_target.open(newline="", encoding="utf-8") as fh:
        row = list(csv.DictReader(fh))[0]
    assert row["semi_major_px"] == ""
    assert row["x_sigma_px"] == ""
    assert row["semi_major_um"] == ""


def test_export_result_failure_raises_for_ui_to_handle(tmp_path) -> None:
    """目标是已存在目录时抛 OSError, 由 UI 层兜底 (不静默吞掉)。"""
    _metrics, record = _record()
    blocked = tmp_path / "blocked.json"
    blocked.mkdir()
    with pytest.raises(OSError):
        export_result_json(record, blocked)
    blocked_csv = tmp_path / "blocked.csv"
    blocked_csv.mkdir()
    with pytest.raises(OSError):
        export_result_csv(record, blocked_csv)
