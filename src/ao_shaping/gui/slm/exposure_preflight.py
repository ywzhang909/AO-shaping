"""闭环前的曝光前处理：把 CCD 工作点定到"不过曝、也不欠曝"的区间。

为什么需要它（2026-11-30 实测）：`mil_transfer_rounds_20261130.py` 按清单的
``--exposure-ms 0.2`` 上机，起点相位的第一帧峰值 255/255、饱和 140 px，门禁按
`_GATE_TEXT["saturated"]` 直接 FAULT，10 轮闭环一轮都没跑。0.2 ms 这个值来自
别的光路/别的检查点，不是当前工作点；历史 2026-11-16 的实跑曝光在
0.08–0.18 ms、峰值 136–210（8 bit），本来就是"按光路重定"的量。

设计约束：

* **只改曝光，不改相位**：整个探测过程只下发一次相位，避免把 SLM 过渡帧
  混进曝光判据；
* **判据与门禁同口径**：饱和阈值、最低峰值都取自 :class:`GateThresholds`，
  不另立一套阈值，否则前处理通过而门禁仍会拒帧；
* **可以失败**：最小曝光下仍饱和时返回 ``ok=False`` 并给出原因，由调用方
  FAULT，**绝不**"过曝着继续跑"。

``bias_counts`` 为 0 的检查点（当前在位检查点即是）对曝光不敏感；
``bias_counts`` 非 0 时本模块只负责给出曝光，不让闭环用错曝光去算 bias ——
那由 ``ClosedLoopRunner`` 用生效曝光调用 ``forward_bias`` 保证。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)


class ExposureBench(Protocol):
    """本模块对 ``HardwareBench`` 的最小要求（测试用替身只需实现这些）。"""

    @property
    def exposure_ms(self) -> float: ...

    def apply_phase(self, phase: np.ndarray) -> str: ...

    def capture(self) -> Any: ...

    def set_exposure(self, exposure_ms: float) -> float: ...


@dataclass(frozen=True)
class AutoExposurePolicy:
    """曝光前处理的参数。

    ``target_peak_fraction`` 是"期望峰值占满量程的比例"：0.6 对应 8 bit 下的
    153 counts，离 255 有余量，又比 0.3 以下信噪比好。``band`` 是判稳带宽，
    峰值落在 ``target * (1 ± band)`` 内即停止探测。
    """

    target_peak_fraction: float = 0.6
    #: 与 ``GateThresholds.saturation_fraction`` 同源（250/255）。
    saturating_fraction: float = 250.0 / 255.0
    #: 与 ``GateThresholds.min_peak_fraction`` 同源。
    min_peak_fraction: float = 0.02
    #: 与 ``GateThresholds.min_peak_counts`` 同源。
    min_peak_counts: float = 32.0
    max_steps: int = 6
    min_exposure_ms: float = 0.02
    max_exposure_ms: float = 1000.0
    band: float = 0.2

    def __post_init__(self) -> None:
        if not 0.0 < self.target_peak_fraction < 1.0:
            raise ValueError("target_peak_fraction must be in (0, 1)")
        if not 0.5 < self.saturating_fraction <= 1.0:
            raise ValueError("saturating_fraction must be in (0.5, 1]")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.min_exposure_ms <= 0 or self.max_exposure_ms <= self.min_exposure_ms:
            raise ValueError("require 0 < min_exposure_ms < max_exposure_ms")
        if not 0.0 <= self.band < 1.0:
            raise ValueError("band must be in [0, 1)")

    @classmethod
    def from_thresholds(cls, gate: Any, **overrides: Any) -> AutoExposurePolicy:
        """按门禁阈值构造，保证前处理与门禁同口径。"""
        kwargs: dict[str, Any] = {
            "saturating_fraction": float(getattr(gate, "saturation_fraction", 250.0 / 255.0)),
            "min_peak_fraction": float(getattr(gate, "min_peak_fraction", 0.02)),
            "min_peak_counts": float(getattr(gate, "min_peak_counts", 32.0)),
        }
        kwargs.update(overrides)
        return cls(**kwargs)


@dataclass(frozen=True)
class ExposureStep:
    """一次曝光探测的结果（落盘用，可逐轮审计）。"""

    exposure_ms: float
    peak: float
    full_scale: float
    saturation_pixels: int

    def as_dict(self) -> dict[str, float]:
        return {
            "exposure_ms": round(float(self.exposure_ms), 6),
            "peak": float(self.peak),
            "full_scale": float(self.full_scale),
            "saturation_pixels": int(self.saturation_pixels),
        }


@dataclass(frozen=True)
class ExposureProbe:
    """曝光前处理的完整结论。"""

    ok: bool
    reason: str
    exposure_ms: float
    peak: float
    full_scale: float
    saturation_pixels: int
    steps: tuple[ExposureStep, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "reason": self.reason,
            "exposure_ms": round(float(self.exposure_ms), 6),
            "peak": float(self.peak),
            "full_scale": float(self.full_scale),
            "saturation_pixels": int(self.saturation_pixels),
            "steps": [step.as_dict() for step in self.steps],
        }


def frame_peak_and_saturation(
    frame: np.ndarray, *, full_scale: float, saturating_fraction: float
) -> tuple[float, int]:
    """帧的峰值与"触顶像素数"，与 ``check_frame`` 的饱和判据一致。"""
    data = np.asarray(frame)
    if data.size == 0:
        return 0.0, 0
    peak = float(np.max(data))
    threshold = float(saturating_fraction) * float(full_scale)
    return peak, int(np.count_nonzero(data >= threshold))


def next_exposure_ms(
    *,
    peak: float,
    full_scale: float,
    current_ms: float,
    policy: AutoExposurePolicy,
) -> float | None:
    """给出下一次该用的曝光；``None`` 表示已在目标带内（或无法再动）。

    纯函数，便于离线测试：8 bit 下峰值 255、目标 0.6 → 期望 153，比例 0.6，
    再乘 0.9 的收敛因子 → 曝光降到 0.54 倍。峰值过低则按比例放大，但单步
    放大不超过 4 倍，避免一步冲进饱和。
    """
    current = float(current_ms)
    if not np.isfinite(current) or current <= 0 or full_scale <= 0:
        return None
    target = float(policy.target_peak_fraction) * float(full_scale)
    sat_threshold = float(policy.saturating_fraction) * float(full_scale)

    if peak >= sat_threshold:
        # 过曝：必须往下降，单步最多降一半，避免在 8 bit 量化下反复越过工作点。
        ratio = target / peak if peak > 0 else 0.5
        candidate = current * max(0.3, min(0.9, ratio * 0.9))
    elif peak > target * (1.0 + policy.band):
        ratio = target / peak
        candidate = current * max(0.5, min(0.95, ratio))
    elif peak < target * (1.0 - policy.band):
        if peak <= 0:
            candidate = current * 4.0
        else:
            candidate = current * min(4.0, max(1.05, target / peak))
    else:  # 落在目标带内
        return None

    lo = float(policy.min_exposure_ms)
    hi = float(policy.max_exposure_ms)
    clamped = min(hi, max(lo, candidate))
    if abs(clamped - current) <= 1e-9:
        # 已经到边界：再探测也不会移动，交给调用方按当前帧判定。
        return None
    return clamped


def auto_expose(
    bench: ExposureBench,
    phase: np.ndarray,
    *,
    policy: AutoExposurePolicy,
) -> ExposureProbe:
    """在给定相位下定曝光：先下发一次相位，再迭代收放曝光。

    返回的 ``exposure_ms`` 是**最后一次探测实际生效**的曝光（回读值），调用方
    必须用它，而不是请求值 —— Daheng 会把曝光量化到微秒级步长。
    """
    bench.apply_phase(np.asarray(phase, dtype=np.float64))
    exposure = float(bench.exposure_ms)
    steps: list[ExposureStep] = []
    ok = False
    reason = "未采集到任何帧"

    for _ in range(int(policy.max_steps)):
        frame = bench.capture()
        full_scale = float(getattr(frame, "full_scale", 255.0))
        exposure = float(getattr(frame, "exposure_ms", exposure))
        peak, sat_pixels = frame_peak_and_saturation(
            frame.frame,
            full_scale=full_scale,
            saturating_fraction=policy.saturating_fraction,
        )
        steps.append(
            ExposureStep(
                exposure_ms=exposure,
                peak=peak,
                full_scale=full_scale,
                saturation_pixels=sat_pixels,
            )
        )
        floor = max(
            float(policy.min_peak_counts),
            float(policy.min_peak_fraction) * full_scale,
            float(policy.target_peak_fraction) * full_scale * (1.0 - float(policy.band)),
        )
        ceiling = float(policy.target_peak_fraction) * full_scale * (
            1.0 + float(policy.band)
        )
        ok = sat_pixels == 0 and floor <= peak <= ceiling
        if ok:
            reason = (
                f"曝光 {exposure:.3f} ms 下峰值 {peak:.0f}/{full_scale:.0f}，饱和 0 px"
            )
            logger.info("曝光前处理通过：%s", reason)
            break
        if sat_pixels > 0:
            reason = (
                f"曝光 {exposure:.3f} ms 下仍有 {sat_pixels} px 触顶"
                f"（峰值 {peak:.0f}/{full_scale:.0f}）"
            )
        elif peak < floor:
            reason = (
                f"曝光 {exposure:.3f} ms 下峰值 {peak:.0f} 低于目标工作带下限 {floor:.0f}"
            )
        else:
            reason = (
                f"曝光 {exposure:.3f} ms 下峰值 {peak:.0f} 高于目标工作带上限 {ceiling:.0f}"
            )
        candidate = next_exposure_ms(
            peak=peak,
            full_scale=full_scale,
            current_ms=exposure,
            policy=policy,
        )
        if candidate is None:
            break
        exposure = float(bench.set_exposure(candidate))
        logger.info(
            "曝光前处理：峰值 %.0f/%.0f → 改到 %.3f ms 再试",
            peak,
            full_scale,
            exposure,
        )

    return ExposureProbe(
        ok=bool(ok),
        reason=reason,
        exposure_ms=float(exposure),
        peak=float(steps[-1].peak) if steps else 0.0,
        full_scale=float(steps[-1].full_scale) if steps else 0.0,
        saturation_pixels=int(steps[-1].saturation_pixels) if steps else 0,
        steps=tuple(steps),
    )
