"""gated_uniformity_objective 的离线单元测试（无设备、无 checkpoint）。"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing.gated_uniformity_objective import (
    GatedUniformityObjective,
    gated_accept,
)

BOX = (20, 20, 44, 44)
CORE = (26, 26, 38, 38)
SIDE_PX = 24.0
SPOT_XY = (32, 32)
BASE_PEAK = 100.0


def _mask(box: tuple[int, int, int, int], shape: tuple[int, int] = (64, 64)) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[box[1]:box[3], box[0]:box[2]] = True
    return mask


def _dark_frame() -> np.ndarray:
    """暗解：框内均值贴近框外背景（光摊到背景），核心峰极低。

    框外取 9/11 棋盘（中位数恰为 10，摊到框外的光仍计入全帧能量），
    框内 10.5，则去背景后核心峰 0.5、框内能量占比约 0.14。
    """
    frame = np.full((64, 64), 9.0, dtype=np.float64)
    frame[::2, ::2] = 11.0
    frame[1::2, 1::2] = 11.0
    frame[BOX[1]:BOX[3], BOX[0]:BOX[2]] = 10.5
    return frame


def _bright_frame() -> np.ndarray:
    """亮且均匀的框：框内均匀高功率，框外是低背景。"""
    frame = np.full((64, 64), 0.5, dtype=np.float64)
    frame[BOX[1]:BOX[3], BOX[0]:BOX[2]] = 100.0
    return frame


def test_dark_solution_fails_gates() -> None:
    dark = gated_accept(_dark_frame(), side=SIDE_PX, spot_xy=SPOT_XY, base_peak=BASE_PEAK, box=BOX)
    assert dark["accepted"] is False
    # 至少两道门失败：核心均值不足、能量摊到框外、核心峰远低于基准。
    assert sum(1 for ok in dark["gates"].values() if not ok) >= 2
    assert dark["gates"]["mean"] is False
    assert dark["gates"]["energy"] is False
    assert dark["gates"]["peak"] is False
    assert dark["energy_fraction"] < 0.5
    assert dark["bgsub_core_peak"] < 0.6 * BASE_PEAK
    # 旧口径 CV 对暗解很小（这正是它被「求暗解」利用的原因）。
    assert dark["cv_core"] < 0.05


def test_bright_frame_accepted() -> None:
    bright = gated_accept(_bright_frame(), side=SIDE_PX, spot_xy=SPOT_XY, base_peak=BASE_PEAK, box=BOX)
    assert bright["accepted"] is True
    assert all(bright["gates"].values())
    assert bright["cv_core"] < 0.05
    assert bright["energy_fraction"] > 0.9
    assert bright["bgsub_core_peak"] >= 0.6 * BASE_PEAK


def test_window_from_side_and_spot() -> None:
    naive = gated_accept(_bright_frame(), side=SIDE_PX, spot_xy=SPOT_XY, base_peak=BASE_PEAK)
    # half = int(round(24)) // 2 = 12，half-open 框 ⇒ (20, 20, 45, 45)。
    assert naive["box"] == (20, 20, 45, 45)
    assert naive["accepted"] is True


def test_zero_background_and_edge_no_division() -> None:
    zeros = np.zeros((64, 64), dtype=np.float64)
    out = gated_accept(zeros, side=SIDE_PX, spot_xy=SPOT_XY, base_peak=0.0, box=BOX)
    assert np.isfinite(out["snr"])
    assert np.isfinite(out["cv_core"])
    assert out["energy_fraction"] == 0.0
    # base_peak <= 0 时禁用峰值门，避免除零。
    assert out["gates"]["peak"] is True
    assert out["accepted"] is False


def test_box_at_frame_edge_is_clipped() -> None:
    out = gated_accept(_bright_frame(), side=SIDE_PX, spot_xy=(1, 1), base_peak=BASE_PEAK)
    assert out["box"] == (0, 0, 14, 14)
    assert np.isfinite(out["energy_fraction"])


def test_bad_inputs_raise() -> None:
    with pytest.raises(ValueError):
        gated_accept(np.zeros((8, 8, 3), dtype=np.float64), side=SIDE_PX, spot_xy=SPOT_XY, base_peak=0.0)
    with pytest.raises(ValueError):
        gated_accept(np.zeros((8, 8), dtype=np.float64), side=1000.0, spot_xy=(1000, 1000), base_peak=0.0)


def _objective(base_peak: float = BASE_PEAK) -> GatedUniformityObjective:
    return GatedUniformityObjective(
        mask_box=_mask(BOX),
        mask_core=_mask(CORE),
        w_shape=0.0,
        w_phase=0.0,
        base_peak=base_peak,
        w_energy=1.0,
        w_peak=1.0,
    )


def test_objective_penalises_dark_solution() -> None:
    torch = pytest.importorskip("torch")
    objective = _objective()
    delta = torch.zeros((8, 8), dtype=torch.float64)
    dark_total, dark_parts = objective.evaluate(torch.tensor(_dark_frame(), dtype=torch.float64), delta)
    bright_total, bright_parts = objective.evaluate(torch.tensor(_bright_frame(), dtype=torch.float64), delta)

    assert set(dark_parts) >= {"l_cv", "l_phase", "l_shape", "l_energy", "l_peak", "energy_fraction", "peak"}
    assert float(dark_total) > float(bright_total)
    assert dark_parts["l_energy"] > bright_parts["l_energy"]
    assert dark_parts["l_peak"] > bright_parts["l_peak"]
    assert dark_parts["energy_fraction"] < 0.5
    assert bright_parts["energy_fraction"] > 0.9


def test_objective_gradients_finite_and_nonzero() -> None:
    torch = pytest.importorskip("torch")
    objective = _objective()
    image = torch.tensor(_dark_frame(), dtype=torch.float64, requires_grad=True)
    delta = torch.zeros((8, 8), dtype=torch.float64, requires_grad=True)
    total, _parts = objective.evaluate(image, delta)
    total.backward()
    assert image.grad is not None and delta.grad is not None
    for grad in (image.grad, delta.grad):
        assert bool(torch.isfinite(grad).all())
    assert float(image.grad.abs().sum()) > 0.0
    box_grad = image.grad[BOX[1]:BOX[3], BOX[0]:BOX[2]]
    assert float(box_grad.abs().sum()) > 0.0
    assert bool(torch.isfinite(total))


def test_objective_peak_gate_disabled_without_base_peak() -> None:
    torch = pytest.importorskip("torch")
    objective = _objective(base_peak=0.0)
    total, parts = objective.evaluate(torch.tensor(_dark_frame(), dtype=torch.float64), torch.zeros((8, 8)))
    assert parts["l_peak"] == pytest.approx(0.0)
    assert parts["peak"] > 0.0
    assert float(total) == pytest.approx(parts["l_energy"])
    assert parts["l_energy"] > 0.0
