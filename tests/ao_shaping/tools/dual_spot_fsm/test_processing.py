"""processing 与 C++ 逐像素参考实现的逐位一致性测试（无 Qt）。"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from ao_shaping.tools.dual_spot_fsm import _backends
from ao_shaping.tools.dual_spot_fsm import processing as processing_module
from ao_shaping.tools.dual_spot_fsm.processing import Processor, process_frame
from ao_shaping.tools.dual_spot_fsm.types import CameraFrame


def _reference_threshold(threshold: int, dtype: np.dtype) -> int:
    """与移植版一致：0..255 标度阈值按位深线性放大。"""
    full_scale = 255 if np.dtype(dtype) == np.uint8 else 65535
    value = int(threshold)
    if value == 0:
        return 0
    return (value * full_scale) // 255


def reference_process(image: np.ndarray, dark, threshold: int) -> dict:
    """processor.cpp 逐像素 C++ 循环的直接翻译（uint16 仅阈值标度不同）。"""
    h, w = image.shape
    limit = _reference_threshold(threshold, image.dtype)
    lo = 1 << 30
    hi = 0
    mass = 0.0
    sum_x = 0.0
    sum_y = 0.0
    dst = np.empty_like(image)
    for y in range(h):
        for x in range(w):
            raw = max(
                0,
                int(image[y, x]) - (int(dark[y, x]) if dark is not None else 0),
            )
            v = max(0, raw - limit)
            dst[y, x] = v & 0xFF  # uchar 回绕
            lo = min(lo, v)
            hi = max(hi, v)
            mass += v
            sum_x += float(x) * v
            sum_y += float(y) * v
    valid = mass > 0 and hi > 0
    return {
        "image": dst,
        "minimum": lo,
        "maximum": hi,
        "valid": valid,
        "centroid": (sum_x / mass, sum_y / mass) if valid else (0.0, 0.0),
    }


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((7, 9), np.uint8),
        ((1, 1), np.uint8),
        ((64, 64), np.uint8),
        ((400, 400), np.uint8),
        ((7, 9), np.uint16),
        ((1, 1), np.uint16),
        ((64, 64), np.uint16),
        ((400, 400), np.uint16),
    ],
)
def test_process_matches_reference(shape, dtype):
    rng = np.random.default_rng(42)
    if np.dtype(dtype) == np.uint8:
        image = rng.integers(0, 256, size=shape, dtype=dtype)
        dark = rng.integers(0, 256, size=shape, dtype=dtype)
    else:
        image = rng.integers(0, 65536, size=shape, dtype=dtype)
        dark = rng.integers(0, 65536, size=shape, dtype=dtype)
    for threshold in (0, 1, 40, 200, 255):
        ref = reference_process(image, dark, threshold)
        got = process_frame(image, dark, threshold)
        assert got.minimum == ref["minimum"]
        assert got.maximum == ref["maximum"]
        assert got.valid == ref["valid"]
        assert np.array_equal(got.image, ref["image"])
        assert got.centroid[0] == pytest.approx(ref["centroid"][0], abs=1e-9)
        assert got.centroid[1] == pytest.approx(ref["centroid"][1], abs=1e-9)


def test_process_without_dark_matches_reference():
    image = np.array(
        [[0, 10, 20], [30, 40, 50], [60, 70, 80]], dtype=np.uint8
    )
    ref = reference_process(image, None, 15)
    got = process_frame(image, None, 15)
    assert np.array_equal(got.image, ref["image"])
    assert got.minimum == ref["minimum"]
    assert got.maximum == ref["maximum"]
    assert got.valid == ref["valid"]
    assert got.centroid == pytest.approx(ref["centroid"], abs=1e-9)


def test_single_pixel_centroid_is_exact():
    """单像素热点的质心就是该像素坐标（期望值直接写死，不依赖实现）。"""
    image = np.zeros((3, 3), dtype=np.uint8)
    dark = np.full((3, 3), 5, dtype=np.uint8)
    image[1, 2] = 100
    got = process_frame(image, dark, 10)
    assert got.valid
    assert got.minimum == 0
    assert got.maximum == 85
    assert got.centroid == pytest.approx((2.0, 1.0), abs=1e-12)
    assert int(got.image[1, 2]) == 85
    assert np.array_equal(
        got.image,
        np.array([[0, 0, 0], [0, 0, 85], [0, 0, 0]], dtype=np.uint8),
    )


def test_two_pixel_centroid_is_midpoint():
    image = np.zeros((2, 2), dtype=np.uint8)
    image[0, 0] = 50
    image[1, 1] = 50
    got = process_frame(image, None, 0)
    assert got.valid
    assert got.minimum == 0
    assert got.maximum == 50
    assert got.centroid == pytest.approx((0.5, 0.5), abs=1e-12)


def test_all_zero_frame_is_invalid():
    image = np.zeros((4, 4), dtype=np.uint8)
    got = process_frame(image, None, 0)
    assert not got.valid
    assert got.minimum == 0
    assert got.maximum == 0
    assert got.centroid == (0.0, 0.0)


def test_threshold_removes_everything():
    image = np.full((4, 4), 10, dtype=np.uint8)
    got = process_frame(image, None, 10)
    assert not got.valid
    assert got.minimum == 0
    assert got.maximum == 0
    assert got.centroid == (0.0, 0.0)


def test_uint16_and_uint8_scale_equivalently():
    """uint16 图等于 uint8 图逐像素 ×257 时，阈值放大后质心一致。"""
    base = np.array([[0, 40, 90], [120, 200, 255]], dtype=np.uint8)
    image_u8 = base
    image_u16 = (base.astype(np.uint16) * 257).astype(np.uint16)
    got8 = process_frame(image_u8, None, 30)
    got16 = process_frame(image_u16, None, 30)
    assert got8.valid == got16.valid
    assert got8.centroid == pytest.approx(got16.centroid, abs=1e-9)
    assert got8.maximum * 257 == got16.maximum


def test_uint16_display_image_wraps_like_uchar():
    image = np.zeros((1, 2), dtype=np.uint16)
    image[0, 0] = 300
    image[0, 1] = 65535
    got = process_frame(image, None, 0)
    # 300 & 0xFF == 44，65535 & 0xFF == 255
    assert [int(v) for v in got.image[0]] == [44, 255]
    assert got.maximum == 65535
    # 没有像素被阈值压到 0，最小值就是原图最小值 300（lo/hi 取自阈值后 int）。
    assert got.minimum == 300


def test_rejects_non_2d_image():
    with pytest.raises(ValueError):
        process_frame(np.zeros((3, 3, 1), dtype=np.uint8), None, 0)


def test_rejects_unsupported_dtype():
    with pytest.raises(ValueError):
        process_frame(np.zeros((3, 3), dtype=np.float32), None, 0)
    with pytest.raises(ValueError):
        process_frame(np.zeros((3, 3), dtype=np.int16), None, 0)


def test_rejects_dark_size_mismatch():
    with pytest.raises(ValueError):
        process_frame(
            np.zeros((3, 3), dtype=np.uint8),
            np.zeros((2, 3), dtype=np.uint8),
            0,
        )


def test_processor_delivers_callbacks_without_qt():
    frame_a = CameraFrame(camera=0, group=7, image=np.zeros((4, 4), dtype=np.uint8))
    frame_a.image[2, 1] = 100
    frame_b = CameraFrame(camera=1, group=7, image=np.zeros((4, 4), dtype=np.uint8))
    frame_b.image[1, 2] = 100

    done = threading.Event()
    results = []
    samples = []

    def on_result(result):
        results.append(result)
        done.set()

    processor = Processor(
        on_result=on_result, on_control_sample=samples.append
    )
    try:
        processor.enqueue(frame_a, frame_b)
        assert done.wait(5.0), "处理器未在超时内产出结果"
    finally:
        processor.shutdown()

    assert results[0].group == 7
    assert results[0].a.centroid == pytest.approx((1.0, 2.0), abs=1e-12)
    assert results[0].b.centroid == pytest.approx((2.0, 1.0), abs=1e-12)
    assert samples[0].group == 7
    assert not processor.is_running


# ---- 全幅常量单一来源 ---------------------------------------------------
def test_full_scale_constants_defined_once() -> None:
    """全幅常量只在 ``_backends`` 定义一次，``processing`` 直接导入（数值不变）。"""
    assert processing_module._UINT8_FULL_SCALE is _backends._UINT8_FULL_SCALE
    # processing 不再自带定义：uint16 全幅存量只存在于 _backends。
    assert "_UINT16_FULL_SCALE" not in vars(processing_module)
    assert _backends._UINT8_FULL_SCALE == 255
    assert _backends._UINT16_FULL_SCALE == 65535
    # 阈值标度语义不变：uint8 恒等，uint16 ×257。
    assert processing_module._scaled_threshold(128, _backends._UINT8_FULL_SCALE) == 128
    assert (
        processing_module._scaled_threshold(128, _backends._UINT16_FULL_SCALE)
        == 128 * 257
    )
