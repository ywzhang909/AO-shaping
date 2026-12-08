"""闭环门禁质心的背景/半高口径离线测试（纯 numpy，不接设备）。"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.gui.slm.closed_loop_shaping import _centroid


def _spot_frame(
    *,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    pedestal: float = 14.0,
) -> np.ndarray:
    """64x64 帧：常值暗偏置 + 位于 (40, 20) 的高斯光斑。"""
    yy, xx = np.mgrid[0:64, 0:64]
    dx = xx - (40.0 + shift_x)
    dy = yy - (20.0 + shift_y)
    return pedestal + 900.0 * np.exp(-(dx * dx + dy * dy) / (2.0 * 7.0**2))


def test_centroid_ignores_pedestal_and_locates_spot() -> None:
    """全幅加权会落在取景框中心；扣背景取半高后应落在真实光斑上。"""
    frame = _spot_frame()
    raw_total = float(frame.sum())
    raw_cx = float((frame.sum(axis=0) * np.arange(64)).sum() / raw_total)
    assert abs(raw_cx - 40.0) > 0.5  # 旧口径被背景拖偏

    cx, cy = _centroid(frame)
    assert cx == pytest.approx(40.0, abs=0.05)
    assert cy == pytest.approx(20.0, abs=0.05)


def test_centroid_responds_to_one_pixel_move() -> None:
    """真实 1 px 平移在旧口径只读出 ~0.01 px，修正后应接近 1 px。"""
    base = np.asarray(_centroid(_spot_frame()), dtype=np.float64)
    moved = np.asarray(_centroid(_spot_frame(shift_x=1.0, shift_y=1.0)))
    np.testing.assert_allclose(moved - base, np.array([1.0, 1.0]), atol=0.05)


def test_centroid_preserves_zero_pedestal_behavior() -> None:
    """G1 的 8-bit 帧中值 0，扣背景是 no-op，半高质心仍落在光斑上。"""
    cx, cy = _centroid(_spot_frame(pedestal=0.0))
    assert cx == pytest.approx(40.0, abs=0.05)
    assert cy == pytest.approx(20.0, abs=0.05)


def test_centroid_returns_none_for_flat_frame() -> None:
    """均匀背景没有可判据的光斑，应返回 None 而不是画面中心。"""
    assert _centroid(np.full((8, 8), 7.0)) is None
    assert _centroid(np.zeros((0, 0))) is None
