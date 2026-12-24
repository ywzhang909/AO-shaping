"""多曝光暗场的拟合、预测、扣暗与持久化契约（纯离线测试）。"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from ao_shaping.gui.mosquito_tracker import darkframe as darkframe_module
from ao_shaping.gui.mosquito_tracker.darkframe import (
    DARK_LEVELS_MIN,
    MultiExpDarkCalibration,
    dark_calibration_dir,
    fit_dark_vs_exposure,
    load_multi_exposure_dark,
    predict_dark_frame,
    save_multi_exposure_dark,
    subtract_dark,
)

if TYPE_CHECKING:
    from pathlib import Path


def _calibration() -> MultiExpDarkCalibration:
    """构造各数值均可被 float32 精确表示的两档标定，便于严格验证往返。"""
    exposures = (1.0, 3.0)
    means = (
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        np.array([[3.0, 4.0], [7.0, 8.0]], dtype=np.float64),
    )
    sigmas = (
        np.full((2, 2), 0.25, dtype=np.float64),
        np.full((2, 2), 0.5, dtype=np.float64),
    )
    fit = fit_dark_vs_exposure(
        exposures, [float(frame.mean()) for frame in means]
    )
    return MultiExpDarkCalibration(
        levels=tuple(zip(exposures, means, sigmas)),
        n_frames_per_level=4,
        fit=fit,
        timestamp="2026-12-18T01:02:03+00:00",
        cam_type="miicam",
        cam_id=7,
        serial="SN-dark-001",
        shape=(2, 2),
    )


def test_fit_recovers_exact_linear_relation() -> None:
    exposures = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
    offset = 3.25
    rate = 0.4
    means = [offset + rate * exposure for exposure in exposures]

    fit = fit_dark_vs_exposure(exposures, means)

    assert fit.offset == pytest.approx(offset)
    assert fit.rate == pytest.approx(rate)
    # 精确直线没有拟合残差；容差只容纳浮点最小二乘的舍入。
    assert fit.residual_rms == pytest.approx(0.0, abs=1e-12)
    assert fit.level_errors == pytest.approx((0.0,) * len(exposures), abs=1e-12)
    assert fit.exposures_ms == exposures
    assert fit.measured_means == pytest.approx(means)
    assert fit.predict_mean(7.0) == pytest.approx(offset + rate * 7.0)


def test_fit_reports_residual_and_per_level_errors() -> None:
    # 最小二乘直线为 1+t，预测值 (2,3,4,5)，四档均留 1 count 绝对误差。
    fit = fit_dark_vs_exposure((1.0, 2.0, 3.0, 4.0), (3.0, 2.0, 3.0, 6.0))

    assert fit.offset == pytest.approx(1.0)
    assert fit.rate == pytest.approx(1.0)
    assert fit.level_errors == pytest.approx((1.0, 1.0, 1.0, 1.0))
    assert fit.residual_rms == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("exposures", "means"),
    [
        ((1.0,), (2.0,)),  # 单档无法分别确定截距和斜率。
        ((0.0, 1.0), (2.0, 3.0)),  # 曝光必须为正，不能送入拟合器。
    ],
)
def test_fit_rejects_degenerate_input_with_value_error(
    exposures: tuple[float, ...], means: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError):
        fit_dark_vs_exposure(exposures, means)


def test_predict_interpolates_spatial_frames() -> None:
    dark = _calibration()

    predicted = predict_dark_frame(dark, 2.0)

    # 2 ms 位于 1/3 ms 中点；逐像素插值必须保留空间底纹而非只预测整幅均值。
    np.testing.assert_allclose(predicted, [[2.0, 3.0], [5.0, 6.0]])
    assert predicted.shape == dark.shape_check


@pytest.mark.parametrize(
    ("exposure_ms", "level_index"),
    [(0.1, 0), (10.0, 1)],
)
def test_predict_clamps_outside_calibrated_exposures(
    exposure_ms: float, level_index: int
) -> None:
    dark = _calibration()

    predicted = predict_dark_frame(dark, exposure_ms)

    # 档外不做可能产生非物理暗场的逐像素外推，而是使用最近端档。
    np.testing.assert_array_equal(predicted, dark.levels[level_index][1])


def test_subtract_dark_clips_negatives_applies_threshold_and_preserves_input() -> None:
    dark = _calibration()
    frame = np.array([[1, 4], [7, 16]], dtype=np.uint16)
    original = frame.copy()

    result, signal_fraction = subtract_dark(frame, dark, 2.0, threshold=1.0)

    # 中点预测暗场为 [[2,3],[5,6]]；扣暗后再减去 1 count 门限并截断负值。
    np.testing.assert_allclose(result, [[0.0, 0.0], [1.0, 9.0]])
    assert result.dtype == np.float64
    assert result.shape == frame.shape
    assert signal_fraction == pytest.approx(0.5)
    np.testing.assert_array_equal(frame, original)


def test_subtract_dark_rejects_shape_mismatch() -> None:
    dark = _calibration()

    # 尺寸不符不得依赖广播或静默裁剪，否则暗场会扣到错误像素上。
    with pytest.raises(ValueError, match="尺寸"):
        subtract_dark(np.zeros((4, 4), dtype=np.uint16), dark, 2.0)


def test_save_load_round_trip_preserves_public_fields_and_npz_contract(
    tmp_path: Path,
) -> None:
    dark = _calibration()
    path = tmp_path / "nested" / "dark_multiexp.npz"

    saved_path = save_multi_exposure_dark(dark, path)

    assert saved_path == path
    assert path.is_file()
    with np.load(path) as payload:
        # 这些键是持久化兼容边界；level_errors/measured_means 由已存数据重建。
        assert set(payload.files) == {
            "exposures_ms",
            "means",
            "sigmas",
            "n_frames_per_level",
            "fit_offset",
            "fit_rate",
            "fit_residual_rms",
            "timestamp",
            "cam_type",
            "cam_id",
            "serial",
        }

    loaded = load_multi_exposure_dark(path)
    assert loaded is not None
    assert loaded.exposure_ms == dark.exposure_ms
    assert loaded.n_frames_per_level == dark.n_frames_per_level
    assert loaded.timestamp == dark.timestamp
    assert loaded.cam_type == dark.cam_type
    assert loaded.cam_id == dark.cam_id
    assert loaded.serial == dark.serial
    assert loaded.shape == dark.shape_check
    assert len(loaded.levels) == len(dark.levels)
    for original_level, loaded_level in zip(dark.levels, loaded.levels):
        assert loaded_level[0] == original_level[0]
        np.testing.assert_array_equal(loaded_level[1], original_level[1])
        np.testing.assert_array_equal(loaded_level[2], original_level[2])

    assert loaded.fit.offset == pytest.approx(dark.fit.offset)
    assert loaded.fit.rate == pytest.approx(dark.fit.rate)
    assert loaded.fit.residual_rms == pytest.approx(dark.fit.residual_rms)
    # 回归锁定：读回时必须用 fit_offset/fit_rate 重建逐档绝对误差。
    assert loaded.fit.level_errors == pytest.approx(dark.fit.level_errors)
    assert loaded.fit.exposures_ms == dark.fit.exposures_ms
    assert loaded.fit.measured_means == pytest.approx(dark.fit.measured_means)

    meta_path = path.parent / "dark_multiexp_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["n_levels"] == len(dark.levels)
    assert meta["fit"]["level_errors"] == pytest.approx(dark.fit.level_errors)


def test_load_missing_file_returns_none(tmp_path: Path) -> None:
    assert load_multi_exposure_dark(tmp_path / "absent.npz") is None


@pytest.mark.parametrize("missing_key", ["means", "fit_offset", "fit_rate"])
def test_load_missing_required_field_returns_none(
    tmp_path: Path, missing_key: str
) -> None:
    path = save_multi_exposure_dark(
        _calibration(), tmp_path / "dark_multiexp.npz"
    )
    with np.load(path) as payload:
        arrays = {key: payload[key] for key in payload.files}
    arrays.pop(missing_key)
    incomplete_path = tmp_path / f"missing_{missing_key}.npz"
    np.savez_compressed(incomplete_path, **arrays)

    # HUD 启动时按「无可用标定」处理缺字段文件，不应让持久化数据阻断界面。
    assert load_multi_exposure_dark(incomplete_path) is None


def test_load_corrupt_file_returns_none(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.npz"
    path.write_bytes(b"not a numpy archive")

    assert load_multi_exposure_dark(path) is None


def test_dark_calibration_dir_includes_camera_identity() -> None:
    """回归：目录名必须带 cam_type 与 cam_id（同日不同相机不得互相覆盖）。"""
    miicam0 = dark_calibration_dir("miicam", 0, "20261219")
    miicam1 = dark_calibration_dir("miicam", 1, "20261219")
    daheng0 = dark_calibration_dir("daheng", 0, "20261219")
    assert miicam0.name == "darkframe_multiexp_miicam_0_20261219"
    assert miicam1.name == "darkframe_multiexp_miicam_1_20261219"
    assert daheng0.name == "darkframe_multiexp_daheng_0_20261219"
    assert len({miicam0, miicam1, daheng0}) == 3
    # 物理设备产物仍然落在 data/debug 下
    assert miicam0.parent.name == "debug"
    assert miicam1.parent == miicam0.parent
    assert daheng0.parent == miicam0.parent


def test_dark_calibration_dir_sanitizes_camera_type() -> None:
    base = dark_calibration_dir("miicam", 0, "20261219")
    dirty = dark_calibration_dir("../evil cam", 3, "20261219")
    assert dirty.parent == base.parent
    assert dirty.name == "darkframe_multiexp_evil-cam_3_20261219"
    empty = dark_calibration_dir("", 9, "20261219")
    assert empty.name == "darkframe_multiexp_unknown_9_20261219"


def test_dark_fit_min_levels_constant_is_live_not_dead_constant() -> None:
    """回归：拟合档数下限是生效常量，旧的死常量 _ROBUST_SCALE 已删除。"""
    assert "DARK_LEVELS_MIN" in darkframe_module.__all__
    assert DARK_LEVELS_MIN == 2
    assert not hasattr(darkframe_module, "_ROBUST_SCALE")
    with pytest.raises(ValueError, match="线性拟合至少需要 2 个曝光档"):
        fit_dark_vs_exposure([1.0], [2.5])
