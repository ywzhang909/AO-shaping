"""暗场扣减: 用同一序列号、同一曝光档的暗帧逐像素扣除本底。

纯数学部分 (:func:`subtract_dark`) 不依赖任何驱动或 GUI, 便于离线测试。
与驱动的衔接只在 :meth:`DarkFieldSubtractor.from_camera` 一处, 且必须显式调用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # 仅类型标注; 运行时不导入驱动层, 避免 tools <-> drivers 循环
    from ao_shaping.drivers.ccd.dark_frames import DarkFrame

#: 判定 "同一曝光" 的相对容差, 与 dark_frames.match 的默认 rel_tol 一致
SAME_EXPOSURE_REL_TOL = 0.02


def subtract_dark(
    frame: np.ndarray,
    mean: np.ndarray,
    *,
    dtype: type = np.float32,
) -> np.ndarray:
    """``clip(frame - mean, 0)`` (float), 形状不一致直接报错, 不静默截断。

    负值钳到 0: 扣除后小于零的部分只是读出噪声, 下游的半高、质心等口径要求非负。
    """
    arr = np.asarray(frame)
    ref = np.asarray(mean)
    if arr.shape != ref.shape:
        raise ValueError(
            f"暗帧形状 {ref.shape} 与画面 {arr.shape} 不一致; "
            "换过 ROI 的暗帧不能跨 ROI 复用"
        )
    out = arr.astype(dtype, copy=False) - ref.astype(dtype, copy=False)
    return np.clip(out, 0.0, None)


def same_exposure(a_ms: float, b_ms: float, *, rel_tol: float = SAME_EXPOSURE_REL_TOL) -> bool:
    """两个曝光是否在相对容差内视为同一档。"""
    return abs(float(a_ms) - float(b_ms)) <= rel_tol * abs(float(b_ms))


def resolve_analysis_input(
    frame: np.ndarray,
    subtractor: DarkFieldSubtractor | None,
) -> tuple[np.ndarray, float | None]:
    """给出「待分析阵列」与「应当传入 :func:`analyze_frame` 的背景口径」。

    有暗场 (同序列号、同曝光档) 时逐像素扣减, 并把背景钉为 ``0.0`` —— 本底已经
    被真实暗帧取走, 若再让 ``analyze_frame`` 估一次全图中值, 等于把本底扣**两遍**,
    半高与质心口径会跟着偏移。没有暗场则原样返回, 背景给 ``None`` 由
    ``analyze_frame`` 走全图中值自估, 保持无暗场时的旧口径。

    形状不一致在此处报错 (见 :func:`subtract_dark`), 不静默截断或裁剪。
    """
    if subtractor is None:
        return np.asarray(frame), None
    return subtractor.subtract(np.asarray(frame)), 0.0


@dataclass(frozen=True)
class DarkFieldSubtractor:
    """持有一条已加载暗帧并负责扣减与出具 provenance。

    ``extrapolated=True`` 表示所用暗帧曝光与请求曝光不同 (仅在显式 ``allow_nearest`` 时出现)。
    """

    dark: DarkFrame
    serial: str | None
    requested_exposure_ms: float
    extrapolated: bool = False

    @property
    def exposure_ms(self) -> float:
        """所用暗帧自身的曝光 (ms)。"""
        return float(self.dark.exposure_ms)

    def subtract(self, frame: np.ndarray) -> np.ndarray:
        """逐像素扣暗场并钳到非负。"""
        return subtract_dark(frame, self.dark.mean)

    def provenance(self) -> dict[str, Any]:
        """可写入 meta.json 的暗场来源信息。"""
        entry = self.dark.entry
        return {
            "serial": self.serial,
            "exposure_ms": self.exposure_ms,
            "extrapolated": bool(self.extrapolated),
            "frames": int(self.dark.frames),
            "captured_at": getattr(entry, "captured_at", None),
            "bit_depth": getattr(entry, "bit_depth", None),
            "full_scale": self.dark.full_scale,
        }

    @classmethod
    def from_camera(
        cls,
        cam: Any,
        exposure_ms: float,
        *,
        allow_nearest: bool = False,
    ) -> DarkFieldSubtractor | None:
        """从相机取同序列号暗帧; 无可用暗帧返回 ``None`` (调用方回退中值背景)。

        默认只接受同曝光 (精确 match); ``allow_nearest=True`` 才允许外推到最近一档,
        此时 provenance 会标 ``extrapolated``。
        """
        exposure = float(exposure_ms)
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError(f"exposure_ms 必须是正有限值: {exposure_ms!r}")
        dark = cam.get_dark_frame(exposure, allow_nearest=allow_nearest)
        if dark is None:
            return None
        return cls(
            dark=dark,
            serial=getattr(cam, "serial_number", None),
            requested_exposure_ms=exposure,
            extrapolated=not same_exposure(dark.exposure_ms, exposure),
        )
