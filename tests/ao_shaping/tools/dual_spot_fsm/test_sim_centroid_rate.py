"""质心算法离线仿真测试：合成帧、五种算法精度/一致性、后端交叉与速率冒烟。

全部离线：不访问相机、不打开真实串口，也不标记 ``hardware``。后端强制切换
一律在 autouse fixture 收尾恢复为 ``set_backend(None)``，避免全局状态泄漏。
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pytest
from loguru import logger

from ao_shaping.drivers.tm.serial_port_fsm import SerialPortFSM
from ao_shaping.tools.dual_spot_fsm._backends import (
    available_backends,
    set_backend,
)
from ao_shaping.tools.dual_spot_fsm.centroid_algorithms import (
    ALGORITHMS,
    SpotSpec,
    compute_centroid,
    spot_centroid,
    synthesize_frame,
    time_centroid,
)
from ao_shaping.tools.dual_spot_fsm.control import ControlWorker
from ao_shaping.tools.dual_spot_fsm.fsm import FakeSink, Fsm
from ao_shaping.tools.dual_spot_fsm.processing import process_frame
from ao_shaping.tools.dual_spot_fsm.types import POSITION_LIMIT, ControlSample

_WIDTH = 256
_HEIGHT = 256


@pytest.fixture(autouse=True)
def _restore_backend() -> Iterator[None]:
    """每个用例结束后恢复自动后端选择，防止强制后端泄漏到其他测试。"""
    try:
        yield
    finally:
        set_backend(None)
        logger.debug("测试收尾: set_backend(None) 已恢复自动后端")


def _single_frame(
    cx: float,
    cy: float,
    sigma_px: float = 10.0,
    peak: float = 180.0,
    *,
    noise_std: float = 0.0,
    dark_bias: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """合成单高斯光斑帧（默认中心可放在整数像素上）。"""
    return synthesize_frame(
        _WIDTH,
        _HEIGHT,
        [SpotSpec(cx, cy, sigma_px, peak)],
        noise_std=noise_std,
        dark_bias=dark_bias,
        seed=seed,
    )


def _dual_frame(
    *,
    noise_std: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """合成关于 ``(128.0, 127.5)`` 中心对称的双光斑帧（等峰值）。"""
    spots = [
        SpotSpec(110.0, 120.0, 10.0, 180.0),
        SpotSpec(146.0, 135.0, 10.0, 180.0),
    ]
    return synthesize_frame(
        _WIDTH,
        _HEIGHT,
        spots,
        noise_std=noise_std,
        seed=seed,
    )


def test_synthesize_frame_basic() -> None:
    """合成帧形状/类型/范围正确，空光斑与非法尺寸抛 ValueError。"""
    spot = SpotSpec(32.0, 24.0, 3.0, 120.0)
    frame = synthesize_frame(64, 48, [spot])

    assert isinstance(frame, np.ndarray)
    assert frame.shape == (48, 64)
    assert frame.dtype == np.uint8
    assert int(frame.min()) >= 0
    assert int(frame.max()) <= 255
    assert int(frame.max()) == pytest.approx(120, abs=2)

    with pytest.raises(ValueError):
        synthesize_frame(64, 48, [])
    with pytest.raises(ValueError):
        synthesize_frame(0, 48, [spot])
    with pytest.raises(ValueError):
        synthesize_frame(64, -1, [spot])


def test_full_frame_centroid_truth() -> None:
    """无噪声单光斑帧上 full_frame 质心精确等于光斑中心。"""
    frame = _single_frame(128.0, 128.0)
    centroid = compute_centroid("full_frame", frame)

    assert centroid == pytest.approx((128.0, 128.0), abs=1e-3)


def test_spot_centroid_analytic() -> None:
    """无噪声对称双光斑帧上解析质心与 full_frame 数值质心一致。"""
    spots = [
        SpotSpec(110.0, 120.0, 10.0, 180.0),
        SpotSpec(146.0, 135.0, 10.0, 180.0),
    ]
    frame = synthesize_frame(_WIDTH, _HEIGHT, spots)

    analytic = spot_centroid(spots)
    numeric = compute_centroid("full_frame", frame)

    assert analytic == pytest.approx((128.0, 127.5), abs=1e-6)
    assert numeric == pytest.approx(analytic, abs=1e-3)


def test_algorithms_finite_and_consistent() -> None:
    """含噪声（5）双光斑帧上五种算法均有限，且与真值差 < 2 px。"""
    truth = spot_centroid(
        [
            SpotSpec(110.0, 120.0, 10.0, 180.0),
            SpotSpec(146.0, 135.0, 10.0, 180.0),
        ]
    )
    frame = _dual_frame(noise_std=5.0, seed=3)

    for algorithm in ALGORITHMS:
        kwargs: dict[str, object] = {"threshold": 20.0}
        if algorithm == "roi":
            kwargs["roi"] = (70, 80, 190, 180)
        if algorithm == "moment":
            kwargs["threshold"] = 60.0
        cx, cy = compute_centroid(algorithm, frame, **kwargs)  # type: ignore[arg-type]

        assert math.isfinite(cx)
        assert math.isfinite(cy)
        assert math.hypot(cx - truth[0], cy - truth[1]) < 2.0


def test_roi_matches_full_frame() -> None:
    """ROI 窗口足够大时 roi 质心与 full_frame 一致（< 1e-2 px）。"""
    frame = _dual_frame()
    full = compute_centroid("full_frame", frame)
    roi = compute_centroid("roi", frame, roi=(60, 60, 196, 196))

    assert roi == pytest.approx(full, abs=1e-2)


def test_precision_vs_snr() -> None:
    """阈值质心 RMS 误差随噪声标准差增大：0 与 2 均显著低于 20。"""
    spot = SpotSpec(128.0, 128.0, 10.0, 200.0)
    rms_by_noise: dict[float, float] = {}

    for noise_std in (0.0, 2.0, 8.0, 20.0):
        errors: list[float] = []
        for seed in range(1, 21):
            frame = synthesize_frame(
                _WIDTH,
                _HEIGHT,
                [spot],
                noise_std=noise_std,
                seed=seed,
            )
            cx, cy = compute_centroid("threshold", frame, threshold=20.0)
            errors.append(math.hypot(cx - spot.cx, cy - spot.cy))
        rms_by_noise[noise_std] = math.sqrt(
            sum(err * err for err in errors) / len(errors)
        )

    assert all(math.isfinite(value) for value in rms_by_noise.values())
    assert rms_by_noise[0.0] == pytest.approx(0.0, abs=1e-6)
    assert rms_by_noise[2.0] < rms_by_noise[20.0]
    assert rms_by_noise[0.0] < rms_by_noise[20.0]
    # 噪声越大误差越大（允许小幅抖动）：8 与 20 的排序也要成立。
    assert rms_by_noise[8.0] <= rms_by_noise[20.0]


def test_precision_vs_threshold() -> None:
    """阈值 0/10/40/90 下质心均有限且误差 < 2 px；阈值超过峰值即无效帧。"""
    frame = _single_frame(128.0, 128.0)

    for threshold in (0.0, 10.0, 40.0, 90.0):
        cx, cy = compute_centroid("threshold", frame, threshold=threshold)
        assert math.isfinite(cx)
        assert math.isfinite(cy)
        assert math.hypot(cx - 128.0, cy - 128.0) < 2.0

    low_peak = _single_frame(128.0, 128.0, peak=50.0)
    result = process_frame(low_peak, None, 90)
    assert result.valid is False
    assert result.centroid == pytest.approx((0.0, 0.0), abs=1e-9)


def test_precision_vs_dark_residual() -> None:
    """暗场残差偏置 0/3/10 在阈值 20 下仍可测，质心误差 < 2 px。"""
    for dark_bias in (0.0, 3.0, 10.0):
        frame = _single_frame(128.0, 128.0, dark_bias=dark_bias)
        cx, cy = compute_centroid("threshold", frame, threshold=20.0)
        assert math.isfinite(cx)
        assert math.isfinite(cy)
        assert math.hypot(cx - 128.0, cy - 128.0) < 2.0


def test_backend_equivalence_threshold() -> None:
    """threshold 算法在 numpy/numba/cython 三后端下结果两两差 < 1e-6。"""
    frame = _dual_frame(noise_std=5.0, seed=3)
    backends = [
        name for name in ("numpy", "numba", "cython") if name in available_backends()
    ]
    assert "numpy" in backends

    results: dict[str, tuple[float, float]] = {}
    try:
        for backend in backends:
            set_backend(backend)
            results[backend] = compute_centroid(
                "threshold", frame, threshold=20.0
            )
    finally:
        set_backend(None)

    for first in backends:
        for second in backends:
            if first == second:
                continue
            assert results[first][0] == pytest.approx(
                results[second][0], abs=1e-6
            )
            assert results[first][1] == pytest.approx(
                results[second][1], abs=1e-6
            )


def test_numba_matches_numpy() -> None:
    """full_frame/roi/moment/downsample 的 numba 快路径与 NumPy 参考一致。"""
    if "numba" not in available_backends():
        pytest.skip("本机无 numba，跳过快路径等价性检查")

    frame = _dual_frame(noise_std=5.0, seed=11)
    cases: dict[str, dict[str, object]] = {
        "full_frame": {},
        "roi": {"roi": (70, 80, 190, 180)},
        "moment": {"threshold": 40.0},
        "downsample": {"downsample_factor": 2},
    }

    for algorithm, kwargs in cases.items():
        reference = compute_centroid(algorithm, frame, **kwargs)  # type: ignore[arg-type]
        accelerated = compute_centroid(
            algorithm, frame, backend="numba", **kwargs  # type: ignore[arg-type]
        )
        assert accelerated == pytest.approx(reference, abs=1e-6)


def test_time_centroid_records() -> None:
    """time_centroid 返回字段合理：耗时为正、runs==repeats、ok=True。"""
    frame = _single_frame(128.0, 128.0)
    result = time_centroid("full_frame", frame, repeats=5, warmup=1)

    assert result.algorithm == "full_frame"
    assert result.backend == "numpy"
    assert result.width == _WIDTH
    assert result.height == _HEIGHT
    assert result.runs == 5
    assert result.ok is True
    assert result.mean_ms > 0.0
    assert result.min_ms <= result.median_ms <= result.max_ms


def test_rate_sweep_closed_loop_smoke() -> None:
    """30/100 Hz 两档离线闭环冒烟：有限质心驱动 PID，产生有限且限幅的命令。"""
    frame = _dual_frame(noise_std=3.0, seed=7)
    cx, cy = compute_centroid("threshold", frame, threshold=20.0)
    assert math.isfinite(cx)
    assert math.isfinite(cy)

    sink = FakeSink()
    transport = SerialPortFSM(port="FAKE")
    transport.ser = sink
    fsm = Fsm(transport)

    commands: list[tuple[float, float]] = []
    worker = ControlWorker(fsm=fsm, cameras=2)
    worker.on_command_sent = commands.append
    worker.manual_send((0.0, 0.0))

    reference_a = (110.0, 120.0)
    reference_b = (146.0, 135.0)
    frames_per_rate = 8
    group = 0

    for hz in (30.0, 100.0):
        worker.start_loop(reference_a, reference_b, p=0.5, i=0.1, d=0.05)
        for _ in range(frames_per_rate):
            group += 1
            sample = ControlSample(
                group=group,
                a=(cx + 0.4, cy - 0.2),
                b=(cx + 1.1, cy - 0.5),
                valid_a=True,
                valid_b=True,
                processing_fps=hz,
            )
            worker.process_sample(sample)
        worker.stop_loop()

    worker.close_port()

    assert len(commands) >= 1 + 2 * frames_per_rate
    for position in commands:
        assert math.isfinite(position[0])
        assert math.isfinite(position[1])
        assert abs(position[0]) <= POSITION_LIMIT
        assert abs(position[1]) <= POSITION_LIMIT
