"""``ao_shaping.gui.common.video_processing`` 的纯 numpy 离屏测试（不碰 Qt、不碰硬件）。

覆盖点：

- ``to_uint8``：3D 取首通道、越界裁剪、返回连续 uint8；
- ``grayscale``：2D 原样透传；3D 按 Rec.601 亮度取灰度，纯红像素 ≈ 76；
- ``equalize_global``：ramp 拉伸到 0/255 且保持单调，常量图不变；
- ``equalize_clahe``：输出 shape/dtype 不变、结果确定、窄动态范围 tile 被局部拉开、
  与全局均衡结果不同。

实现由另一车道按约定提供；本文件只按 API 契约断言，不依赖具体像素色值。
"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.gui.common.video_processing import (
    equalize_clahe,
    equalize_global,
    grayscale,
    to_uint8,
)


def test_to_uint8_takes_first_channel_of_3d() -> None:
    """3D 输入取第 0 个通道（旧行为），与手工切片一致。"""
    img = np.zeros((6, 7, 3), dtype=np.uint8)
    img[..., 0] = 40
    img[..., 1] = 200
    img[..., 2] = 250

    out = to_uint8(img)

    assert out.shape == (6, 7)
    np.testing.assert_array_equal(out, np.full((6, 7), 40, dtype=np.uint8))


def test_to_uint8_clips_and_casts_to_uint8() -> None:
    """浮点/整型输入按 0..255 裁剪后转 uint8，不环绕。"""
    img = np.array([[-50.0, -1.0, 0.0, 127.6, 255.0, 300.0]], dtype=np.float64)

    out = to_uint8(img)

    assert out.dtype == np.uint8
    np.testing.assert_array_equal(
        out, np.array([[0, 0, 0, 127, 255, 255]], dtype=np.uint8)
    )


def test_to_uint8_returns_contiguous_uint8() -> None:
    """输出必须是 C 连续的 uint8 —— QImage 会直接引用其缓冲区。"""
    img = np.arange(64, dtype=np.int32).reshape(8, 8)[:, ::2]  # 非连续视图

    out = to_uint8(img)

    assert out.dtype == np.uint8
    assert out.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(
        out, np.arange(64, dtype=np.int32).reshape(8, 8)[:, ::2]
    )


def test_grayscale_passthrough_for_2d() -> None:
    """2D 输入原样返回，dtype 与内容都不变。"""
    img = np.arange(20, dtype=np.uint8).reshape(4, 5)

    out = grayscale(img)

    assert out.shape == img.shape
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, img)


def test_grayscale_uses_rec601_luminance() -> None:
    """纯红按 Rec.601（0.299/0.587/0.114）折算，uint8 结果近似 76。"""
    img = np.zeros((1, 1, 3), dtype=np.uint8)
    img[0, 0] = (255, 0, 0)

    out = grayscale(img)

    assert out.shape == (1, 1)
    # 0.299 * 255 = 76.245：四舍五入或截断都应落在 76 附近。
    assert abs(int(out[0, 0]) - 76) <= 1


def test_grayscale_white_is_full_scale() -> None:
    """白色三通道等权时亮度仍为 255。"""
    img = np.full((2, 3, 3), 255, dtype=np.uint8)

    out = grayscale(img)

    assert out.shape == (2, 3)
    np.testing.assert_array_equal(out, np.full((2, 3), 255, dtype=np.uint8))


def test_grayscale_rejects_illegal_ndim() -> None:
    """1D / 4D 输入不是图像，必须抛 ValueError。"""
    with pytest.raises(ValueError):
        grayscale(np.zeros(10, dtype=np.uint8))
    with pytest.raises(ValueError):
        grayscale(np.zeros((2, 3, 4, 5), dtype=np.uint8))


def test_equalize_global_stretches_ramp_and_stays_monotonic() -> None:
    """窄动态范围 ramp 经全局均衡后拉到 0/255，且顺序保持单调。"""
    ramp = np.arange(100, 156, dtype=np.uint8).reshape(8, 7)  # 100..155，从未触及 0/255

    out = equalize_global(ramp)

    assert out.shape == ramp.shape
    assert out.dtype == np.uint8
    assert int(out.min()) == 0
    assert int(out.max()) == 255
    flat_in = ramp.ravel().astype(np.int32)
    flat_out = out.ravel().astype(np.int32)
    assert np.all(np.diff(flat_out[np.argsort(flat_in, kind="stable")]) >= 0)


def test_equalize_global_keeps_constant_image() -> None:
    """常量图直方图只有一个桶，均衡后必须不变。"""
    img = np.full((16, 16), 42, dtype=np.uint8)

    out = equalize_global(img)

    np.testing.assert_array_equal(out, img)


def _narrow_tiles(size: int = 128, tiles: int = 8) -> np.ndarray:
    """左右两段亮度不同的窄斜坡：每 tile 极差 15，但整图跨 100..115 与 200..215。

    每 16x16 邻域只看得到窄动态范围；全局直方图均衡因整图跨度大，会把每段
    压到较窄子范围；CLAHE 则能在每段内部显著拉开。
    """
    yy, xx = np.mgrid[0:size, 0:size]
    del yy
    half = size // 2
    ramp = (xx % (size // tiles)).astype(np.uint8)
    img = np.where(xx < half, 100 + ramp, 200 + ramp)
    return np.ascontiguousarray(img.astype(np.uint8))


def test_equalize_clahe_shape_dtype_and_determinism() -> None:
    """CLAHE 输出同 shape 的 uint8，且同输入两次调用结果逐像素一致。"""
    img = _narrow_tiles()

    first = equalize_clahe(img)
    second = equalize_clahe(img)

    assert first.shape == img.shape
    assert first.dtype == np.uint8
    np.testing.assert_array_equal(first, second)


def test_equalize_clahe_stretches_narrow_local_range() -> None:
    """局部窄动态范围必须被显著拉开，全局均衡因整图跨度大而压得较窄。

    输入每段 16x16 邻域极差是 15；CLAHE 会把该段拉到接近满量程，全局
    直方图均衡因整图跨 100..215 只把该段压到约 120 级。阈值取「相对输入
    至少 +50%」，为裁剪/摊回细节留足余量。
    """
    img = _narrow_tiles()
    window = (slice(32, 48), slice(0, 16))  # 落在某个 tile 内部

    local_in = img[window]
    stretched = equalize_clahe(img)[window]
    global_in = img[window]
    global_out = equalize_global(img)[window]

    in_range = int(local_in.max()) - int(local_in.min())
    stretched_range = int(stretched.max()) - int(stretched.min())
    global_range = int(global_out.max()) - int(global_out.min())

    assert in_range == 15
    assert stretched_range >= 1.5 * in_range
    assert global_range < stretched_range
    # 同时允许用标准差口径核对：局部对比度必须上升。
    assert float(stretched.std()) > float(global_in.std())


def test_equalize_clahe_differs_from_global() -> None:
    """CLAHE 是逐 tile 的，结果不可能与全局直方图均衡逐像素相同。"""
    img = _narrow_tiles()

    clahe = equalize_clahe(img)
    global_eq = equalize_global(img)

    assert not np.array_equal(clahe, global_eq)
