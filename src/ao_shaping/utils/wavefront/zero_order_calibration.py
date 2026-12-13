"""未调制 0 级光斑的复场标定容器 (默认关闭, 接入可微前向的复场层)。

物理背景
--------
SLM 是相位调制器件, 但它只调制**面板有效面积**内的光。面板之外的入射光
(光瞳外) 与被调制后留在 0 阶的光一起, 在远场形成一个**未调制 0 级光斑**,
它不随 ``phase_slm`` 里的 panel tilt / panel 相位变化 —— 这正是
issue #247 里「tilt sweep 下零级位置稳定、目标级按标定方向/尺度移动」的
物理来源: 那批 tilt 是**面板线性相位斜坡**, 它移动的是衍射级 (目标级),
不移动 0 级 (未调制光)。

本容器描述这个 0 级复场在**理想无离焦/无光路倾斜**时的样子 (能量归一化的
远场复场模板 + 绝对复振幅)。接入可微前向时, 它在 ``interpolated_pupil_field``
之后、:func:`~ao_shaping.algorithm.signal_processing.zernike_coefficient_optimizer.\
apply_model_error_terms` **之前**叠加到调制场复场上, 于是相机离焦与光路倾斜
会**正确地作用于 0 级** (离焦让它弥散、光路倾斜平移它), 与调制场在复场层
**相干叠加**。

⚠️ **不要在强度图上直接相减**: 0 级与调制场同波长、相干, 重叠区有干涉项。
只有复场叠加 (本模块 + :func:`apply_zero_order_overlay`) 才物理正确; 强度相减
只在 0 级与目标级**空间可分离**时作为近似成立 (见 ``reject_reason`` 的
``"coherent_overlap"``)。

语义约束 (issue #247 验收口径, 不得重解释)
------------------------------------------
- ``w_zero_order`` (在 :mod:`ao_shaping.algorithm.signal_processing.\
differentiable_objective`) 是**中心窗惩罚**, 不是本标定的"标定扣除"。二者
  独立: 一个约束优化方向, 一个给前向模型加物理项。
- 本标定的**默认值是关闭**: ``ZeroOrderCalibration()`` 的
  ``absolute_amplitude == 0`` 与 ``None`` 标定都会让
  :func:`apply_zero_order_overlay` 原样返回 (逐位不变)。
- 一个被拒绝的标定 (``reject_reason is not None``) 也是恒等 (禁用), 以免
  「拒绝后仍被悄悄使用」。

本模块**不含 torch** (``utils`` 是零 torch 叶子包), 也不 import 任何驱动。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "ZeroOrderCalibration",
    "load_zero_order_calibration",
    "save_zero_order_calibration",
]


def _is_valid_template(template: npt.NDArray[np.floating]) -> bool:
    """模板须是有限值、2 维、非空。"""
    arr = np.asarray(template)
    return arr.ndim == 2 and arr.size > 0 and bool(np.all(np.isfinite(arr)))


@dataclass(frozen=True)
class ZeroOrderCalibration:
    """未调制 0 级复场标定。

    Attributes:
        template_real: 0 级复场模板的**实部** (远场网格, 能量归一化到 1)。
        template_imag: 0 级复场模板的**虚部** (同形)。``template_complex =
            template_real + 1j·template_imag`` 且 ``Σ|template_complex|² = 1``。
        center_xy: 0 级光斑中心 (远场像素坐标, ``(x, y)``)。用作判读/报告,
            不参与叠加 (叠加用模板本身)。
        absolute_amplitude: 0 级复场的**绝对复振幅** (标量, 与调制场远场复场
            同单位)。``0.0`` = 无 0 级 (恒等)。
        uncertainty_px: 0 级中心拟合不确定度 (像素), 用于验收
            「零级位置稳定在拟合不确定度内」。
        reject_reason: 标定被拒绝的原因。``None`` = 有效; 非 ``None`` 时本标定
            被当作恒等 (禁用), 拒绝原因取值见 :attr:`REJECT_REASONS`。
    """

    template_real: npt.NDArray[np.float64]
    template_imag: npt.NDArray[np.float64]
    center_xy: tuple[float, float]
    absolute_amplitude: float
    uncertainty_px: float
    reject_reason: str | None = None

    #: 已知的拒绝原因 (验收口径): 0 级过曝 (饱和) / 与目标级相干不可分离 /
    #: 中心漂移超限 / 形状不支持。
    REJECT_REASONS: frozenset[str] = frozenset(
        {"saturation", "coherent_overlap", "drift", "unsupported_shape"}
    )

    def __post_init__(self) -> None:
        if not _is_valid_template(self.template_real) or not _is_valid_template(
            self.template_imag
        ):
            raise ValueError(
                "template must be a finite 2-D array of nonzero size"
            )
        if self.template_real.shape != self.template_imag.shape:
            raise ValueError(
                "template_real and template_imag must share shape, got "
                f"{self.template_real.shape} vs {self.template_imag.shape}"
            )
        if not (len(self.center_xy) == 2 and all(np.isfinite(self.center_xy))):
            raise ValueError(f"center_xy must be two finite floats, got {self.center_xy!r}")
        if not (np.isfinite(self.absolute_amplitude) and self.absolute_amplitude >= 0.0):
            raise ValueError(
                "absolute_amplitude must be a finite non-negative float, got "
                f"{self.absolute_amplitude!r}"
            )
        if not (np.isfinite(self.uncertainty_px) and self.uncertainty_px >= 0.0):
            raise ValueError(
                f"uncertainty_px must be finite and >= 0, got {self.uncertainty_px!r}"
            )
        if self.reject_reason is not None and self.reject_reason not in self.REJECT_REASONS:
            raise ValueError(
                f"unknown reject_reason {self.reject_reason!r}; known: "
                f"{sorted(self.REJECT_REASONS)}"
            )
        energy = float(
            np.sum(self.template_real**2 + self.template_imag**2)
        )
        if not np.isclose(energy, 1.0, rtol=1e-6, atol=1e-9):
            raise ValueError(
                "template must be energy-normalized to 1, got "
                f"Σ|template|² = {energy:.6g}"
            )

    @property
    def template_complex(self) -> npt.NDArray[np.complex128]:
        """能量归一化复场模板 ``template_real + 1j·template_imag``。"""
        return self.template_real + 1j * self.template_imag

    @property
    def is_identity(self) -> bool:
        """本标定是否恒等 (无 0 级 / 被拒绝) —— 叠加时逐位不变。"""
        if self.reject_reason is not None:
            return True
        return self.absolute_amplitude == 0.0

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 可承载的字典 (模板按 npz 约定另存为数组)。"""
        return {
            "center_xy": [float(self.center_xy[0]), float(self.center_xy[1])],
            "absolute_amplitude": float(self.absolute_amplitude),
            "uncertainty_px": float(self.uncertainty_px),
            "reject_reason": self.reject_reason,
        }

    def save(self, path: str | Path) -> Path:
        """保存标定为 ``.npz`` (模板 + 标量 + 拒绝原因)。"""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        np.savez_compressed(
            path,
            template_real=self.template_real,
            template_imag=self.template_imag,
            center_x=float(self.center_xy[0]),
            center_y=float(self.center_xy[1]),
            absolute_amplitude=float(self.absolute_amplitude),
            uncertainty_px=float(self.uncertainty_px),
            reject_reason=(
                "none" if self.reject_reason is None else self.reject_reason
            ),
        )
        return path


def load_zero_order_calibration(path: str | Path) -> ZeroOrderCalibration:
    """从 :meth:`ZeroOrderCalibration.save` 写出的 ``.npz`` 装载标定。"""
    path = Path(path)
    data = np.load(path)
    reject = str(data["reject_reason"])
    return ZeroOrderCalibration(
        template_real=np.asarray(data["template_real"], dtype=np.float64),
        template_imag=np.asarray(data["template_imag"], dtype=np.float64),
        center_xy=(float(data["center_x"]), float(data["center_y"])),
        absolute_amplitude=float(data["absolute_amplitude"]),
        uncertainty_px=float(data["uncertainty_px"]),
        reject_reason=None if reject == "none" else reject,
    )


def save_zero_order_calibration(
    calibration: ZeroOrderCalibration, path: str | Path
) -> Path:
    """模块级便捷保存 (等价于 :meth:`ZeroOrderCalibration.save`)。"""
    return calibration.save(path)
