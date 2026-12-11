"""载波方向几何（``carrier.py``）的单元测试（免设备、无 torch）。

钉住三个性质：
* 位移**幅度**恒为 ``|ramp_matrix[:, 0]| / period``（``period`` 的
  「位移 ∝ 1/period」刻度不变），只有方向由角度参数决定；
* ``angle_deg=None``（自动）把位移拉回 CCD 长边；
* 显式角度是 CCD 像素坐标系下自 ``+x`` 逆时针的度数。
"""
from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.tools.slm.transfer.carrier import (
    auto_tilt_angle_deg,
    carrier_shift_vec,
)


def _m(ramp: np.ndarray) -> float:
    return float(np.hypot(ramp[0, 0], ramp[1, 0]))


class TestCarrierShiftVec:
    def test_auto_long_edge_x_with_x_calibrated_ramp(self):
        """x 轴标定斜坡 + 自动 + 长边 x：位移严格沿 CCD 长边，幅度=幅度/period。"""
        ramp = np.array([[5.0, 1.0], [0.0, 1.0]])
        vec = carrier_shift_vec(ramp, period=128.0, angle_deg=None, long_edge="x")
        assert np.allclose(vec, [5.0 / 128.0, 0.0])

    def test_auto_long_edge_y_rotates_shift_onto_long_edge(self):
        """即使斜坡本身沿 x，自动长边 y 时位移仍严格沿 CCD 长边 y。"""
        ramp = np.array([[5.0, 1.0], [0.0, 1.0]])
        vec = carrier_shift_vec(ramp, period=128.0, angle_deg=None, long_edge="y")
        assert np.allclose(vec, [0.0, 5.0 / 128.0])

    def test_explicit_angle_is_ccd_pixel_ccw_from_plus_x(self):
        ramp = np.array([[4.0, 1.0], [3.0, 1.0]])  # 幅度 5.0
        vec = carrier_shift_vec(ramp, period=64.0, angle_deg=90.0)
        assert np.allclose(vec, [0.0, 5.0 / 64.0])

    def test_explicit_45_degrees_splits_components(self):
        ramp = np.array([[4.0, 1.0], [3.0, 1.0]])  # 幅度 5.0
        vec = carrier_shift_vec(ramp, period=128.0, angle_deg=45.0)
        expect = 5.0 / 128.0 / np.sqrt(2.0)
        assert np.allclose(vec, [expect, expect])

    def test_magnitude_scales_inversely_with_period(self):
        ramp = np.array([[2.0, 1.0], [0.0, 1.0]])
        v64 = carrier_shift_vec(ramp, period=64.0, angle_deg=0.0)
        v128 = carrier_shift_vec(ramp, period=128.0, angle_deg=0.0)
        assert np.allclose(v64, 2.0 * v128)
        assert float(np.linalg.norm(v64)) == pytest.approx(2.0 / 64.0)

    def test_magnitude_uses_hypot_of_first_column(self):
        ramp = np.array([[3.0, 1.0], [4.0, 1.0]])  # 幅度 5.0
        vec = carrier_shift_vec(ramp, period=100.0, angle_deg=0.0)
        assert np.allclose(vec, [5.0 / 100.0, 0.0])

    @pytest.mark.parametrize(
        "bad",
        [
            np.array([1.0, 2.0]),          # 1-D
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),  # 行数 ≠ 2
            np.empty((2, 0)),              # 无列
        ],
    )
    def test_invalid_ramp_matrix_raises(self, bad):
        with pytest.raises(ValueError):
            carrier_shift_vec(bad, period=128.0)

    def test_invalid_long_edge_raises(self):
        with pytest.raises(ValueError):
            carrier_shift_vec(np.array([[1.0], [0.0]]), period=128.0, long_edge="z")


class TestAutoTiltAngleDeg:
    def test_zero_rotation_reports_zero(self):
        assert auto_tilt_angle_deg(np.array([[5.0, 1.0], [0.0, 1.0]])) == 0.0

    def test_45_degree_rotation_reports_45(self):
        assert auto_tilt_angle_deg(np.array([[1.0, 1.0], [1.0, 1.0]])) == pytest.approx(45.0)

    def test_negative_angle(self):
        assert auto_tilt_angle_deg(np.array([[1.0, 1.0], [-1.0, 1.0]])) == pytest.approx(-45.0)

    def test_invalid_ramp_matrix_raises(self):
        with pytest.raises(ValueError):
            auto_tilt_angle_deg(np.array([1.0, 2.0]))
