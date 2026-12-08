"""闭环整形的热启动：把上一次最优整形相位当作起点，并当场判它是否还成立。

为什么需要它
============
闭环默认从**全零相位**起步。零相位把全部能量留在 0 级，梯度下降在焦斑盆地里
找不到整形所需的相位结构（已知失败模式："零相位起步困在焦斑盆地"），于是每
一次上机都要用前几轮先跳出焦斑盆地，再开始真正的整形。上一次会话已经优化出
的相位本来就在手边（``BEST_PHASE_FILE`` 侧车，见
:mod:`ao_shaping.tools.slm.transfer.optical_probe`），没有理由每个会话都把它丢掉。

本模块只做两件事：

* :func:`load_warm_start` —— 读侧车、把相位重采样到本次闭环的控制网格；
* :func:`judge_warm_start` —— 用闭环自己的第一帧判"这条光路还是不是上次那条"。

判据与 transfer 的复用判比**同一条**（:func:`~ao_shaping.tools.slm.transfer.
optical_probe.assess_best_phase` + :func:`~ao_shaping.tools.slm.transfer.
optical_probe.best_phase_ok`：NCC 低门槛 + 零点漂移硬上限；参照也是实测帧时
额外启用二阶矩门），只是参照物换成了侧车里存的模型预测图/上一次实测帧。
为什么不新写一套：光路复用的判据已经在真机上线（2026-12-08），再造一条
阈值口径只会让两处结论互相打架。阈值为 2026-12-08 真机 24 帧标定值
（正样本 NCC 0.746-0.943 / 漂移 0.5-5.1 px），不再用早期的 0.85/40 px。

失败关闭（fail-closed）
=======================
侧车缺失、参照缺失、尺寸无法对齐、判比退化——任一情形都返回"不可判"，
调用方据此**回落到零相位**重新取基准帧，绝不"按旧相位继续跑"。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: 侧车文件名（与 transfer 采集约定同一个文件，不另存一份）。
BEST_PHASE_FILE = "_optical_probe_best.npz"

#: 与 :mod:`ao_shaping.tools.slm.transfer.optical_probe` 保持同一默认阈值：
#: 两处判据必须同一口径，否则"transfer 说没变、闭环说变了"。
#: 2026-12-08 真机标定：正样本 NCC 0.746-0.943（取 0.70 做粗筛），
#: 漂移 0.5-5.1 px（取 12 px，16 px 整体平移已到 12.45 px）。
DEFAULT_MIN_SIMILARITY = 0.70
DEFAULT_MAX_DRIFT_PX = 12.0


@dataclass(frozen=True)
class WarmStart:
    """一次可用的热启动起点：相位 + 判比参照 + 判据阈值。"""

    #: 控制网格相位 (rad)，已重采样到本次闭环的 ``grid_size``。
    phase: np.ndarray
    #: 侧车里的模型预测图（同相位的预测画面）；缺失为 None。
    reference_prediction: np.ndarray | None = None
    #: 侧车里上一次该相位的 CCD 实测帧；缺失为 None。
    reference_frame: np.ndarray | None = None
    #: 侧车记录的曝光 (ms)，可缺。
    exposure_ms: float | None = None
    #: 侧车记录的零点 ``(x, y)``，可缺。
    zero_xy: tuple[float, float] | None = None
    #: 侧车所在目录（只用于记录，不参与判比）。
    source_dir: str = ""
    min_similarity: float = DEFAULT_MIN_SIMILARITY
    max_drift_px: float = DEFAULT_MAX_DRIFT_PX

    @property
    def grid_size(self) -> int:
        return int(self.phase.shape[0])

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_dir": self.source_dir,
            "grid_size": self.grid_size,
            "has_prediction": self.reference_prediction is not None,
            "has_frame": self.reference_frame is not None,
            "exposure_ms": self.exposure_ms,
            "min_similarity": float(self.min_similarity),
            "max_drift_px": float(self.max_drift_px),
        }


@dataclass(frozen=True)
class WarmStartLoad:
    """读侧车的结论：要么拿到 :class:`WarmStart`，要么拿到一条中文原因。"""

    warm_start: WarmStart | None
    reason: str

    @property
    def ok(self) -> bool:
        return self.warm_start is not None


@dataclass(frozen=True)
class WarmStartVerdict:
    """当场判比的结论。``ok`` 为假时调用方必须回落到零相位。"""

    ok: bool
    reason: str
    reference_kind: str = ""
    similarity: float | None = None
    drift_px: tuple[float, float] | None = None
    window_px: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "reference_kind": self.reference_kind,
            "similarity": self.similarity,
            "drift_px": self.drift_px,
            "window_px": self.window_px,
        }


def resample_phase_grid(phase: Any, size: int) -> np.ndarray:
    """把控制网格相位重采样到 ``size x size``（已对齐时逐位返回副本）。

    相位是环绕量（0 与 2π 是同一点），直接对相位值插值会把 0/2π 接缝抹成一条
    假斜坡。这里对 ``exp(i*phase)`` 的实部/虚部做双线性插值再取辐角，接缝因此
    是连续的。相位只在面板的控制网格上定义，重采样不改变物理相位场，只改变
    优化器工作的分辨率。
    """
    array = np.asarray(phase, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"phase must be a 2-D control grid, got shape={array.shape}")
    if array.size == 0:
        raise ValueError("phase grid is empty")
    target = int(size)
    if target <= 0:
        raise ValueError(f"size must be positive, got {size!r}")
    if array.shape == (target, target):
        return np.array(array, copy=True)

    from scipy.ndimage import map_coordinates

    rows = np.linspace(0.0, array.shape[0] - 1.0, target)
    cols = np.linspace(0.0, array.shape[1] - 1.0, target)
    yy, xx = np.meshgrid(rows, cols, indexing="ij")
    field = np.exp(1j * array)
    real = map_coordinates(field.real, [yy, xx], order=1, mode="nearest")
    imag = map_coordinates(field.imag, [yy, xx], order=1, mode="nearest")
    wrapped = np.angle(real + 1j * imag)
    return np.mod(wrapped, 2.0 * np.pi)


def load_warm_start(
    directory: Path | str,
    *,
    grid_size: int | None = None,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    max_drift_px: float = DEFAULT_MAX_DRIFT_PX,
) -> WarmStartLoad:
    """读 ``directory`` 下的最优相位侧车，返回可直接当起点的 :class:`WarmStart`。

    Args:
        directory: 侧车所在目录（会话 ``fit`` 输出目录或 ``latest``）。
        grid_size: 本次闭环的控制网格边长；给出时把相位重采样到该尺寸。
        min_similarity: 判比相似度下限（与 transfer 同口径）。
        max_drift_px: 零点漂移硬上限 (px)。

    Returns:
        :class:`WarmStartLoad`；任何一环不可用都返回 ``warm_start=None`` 与中文原因。
    """
    from ao_shaping.tools.slm.transfer import optical_probe

    path = Path(directory)
    if not (path / BEST_PHASE_FILE).is_file():
        return WarmStartLoad(None, f"没有最优相位侧车：{path / BEST_PHASE_FILE}")
    payload = optical_probe.load_best_phase_frame(path)
    if payload is None:
        return WarmStartLoad(None, f"最优相位侧车读不出：{path / BEST_PHASE_FILE}")

    phase = np.asarray(payload.get("phase_grid"), dtype=np.float64)
    if phase.ndim != 2 or phase.size == 0 or not np.isfinite(phase).any():
        return WarmStartLoad(None, "侧车里的相位网格为空或全非有限值")
    if grid_size is not None:
        target = int(grid_size)
        if phase.shape != (target, target):
            phase = resample_phase_grid(phase, target)
    elif phase.shape[0] != phase.shape[1]:
        return WarmStartLoad(None, f"侧车相位网格不是方阵：{phase.shape}")

    prediction = _usable_reference(payload.get("prediction"))
    frame = _usable_reference(payload.get("frame"))
    if prediction is None and frame is None:
        return WarmStartLoad(None, "侧车没有可用参照：预测图与实测帧都缺失")

    exposure = payload.get("exposure_ms")
    exposure_ms = (
        float(exposure) if exposure is not None and np.isfinite(exposure) else None
    )
    zero = payload.get("zero_xy")
    zero_xy = None
    if zero is not None:
        pair = tuple(float(v) for v in tuple(zero)[:2])
        if len(pair) == 2 and all(np.isfinite(v) for v in pair):
            zero_xy = pair

    return WarmStartLoad(
        WarmStart(
            phase=phase,
            reference_prediction=prediction,
            reference_frame=frame,
            exposure_ms=exposure_ms,
            zero_xy=zero_xy,
            source_dir=str(path),
            min_similarity=float(min_similarity),
            max_drift_px=float(max_drift_px),
        ),
        "侧车可用",
    )


def _usable_reference(value: Any) -> np.ndarray | None:
    """侧车里的参照图：NaN 占位（1x1）与全非有限值一律当"没有"。"""
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.size <= 1 or not np.isfinite(array).any():
        return None
    return array


def _align_to_reference(frame: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, bool]:
    """把当前帧对齐到参照图尺寸；已同尺寸时原样返回。"""
    if frame.shape == reference.shape:
        return frame, False
    from scipy.ndimage import map_coordinates

    rows = np.linspace(0.0, frame.shape[0] - 1.0, reference.shape[0])
    cols = np.linspace(0.0, frame.shape[1] - 1.0, reference.shape[1])
    yy, xx = np.meshgrid(rows, cols, indexing="ij")
    return map_coordinates(frame, [yy, xx], order=1, mode="nearest"), True


def judge_warm_start(
    frame: Any,
    warm_start: WarmStart,
) -> WarmStartVerdict:
    """用闭环自己的第一帧判"上次的最优相位在这条光路上还成立吗"。

    参照优先级：模型预测图（同相位、同网格）优先，其次上一次实测帧。判据走
    :func:`~ao_shaping.tools.slm.transfer.optical_probe.assess_best_phase` +
    :func:`~ao_shaping.tools.slm.transfer.optical_probe.best_phase_ok`，
    与 transfer 复用判比同一套（NCC 低门槛 + 漂移上限；实测帧参照再加二阶矩门）。

    Args:
        frame: 本次在复用相位下取到的 CCD 帧。
        warm_start: :func:`load_warm_start` 给出的起点。

    Returns:
        :class:`WarmStartVerdict`。判比不可算（参照缺失/退化/尺寸对不上且
        重采样失败）一律 ``ok=False``，调用方回落零相位。
    """
    from ao_shaping.tools.slm.transfer import optical_probe

    current = np.asarray(frame, dtype=np.float64)
    if current.ndim != 2 or current.size <= 1 or not np.isfinite(current).any():
        return WarmStartVerdict(False, "热启动判比不可算：本次帧为空或非有限值")

    candidates: tuple[tuple[str, np.ndarray | None], ...] = (
        ("prediction", warm_start.reference_prediction),
        ("frame", warm_start.reference_frame),
    )
    failures: list[str] = []
    for kind, reference in candidates:
        if reference is None:
            continue
        try:
            aligned, rescaled = _align_to_reference(current, reference)
        except (ValueError, TypeError) as exc:
            failures.append(f"{kind} 参照尺寸无法对齐：{exc}")
            continue
        try:
            if kind == "prediction":
                comparison = optical_probe.assess_best_phase(
                    aligned,
                    reference,
                    min_similarity=warm_start.min_similarity,
                    max_zero_drift_px=warm_start.max_drift_px,
                )
            else:
                comparison = optical_probe.compare_flat_frames(aligned, reference)
        except ValueError as exc:
            failures.append(f"{kind} 参照判比失败：{exc}")
            continue
        if comparison is None:
            failures.append(f"{kind} 参照退化（不可判）")
            continue
        # 参照为模型预测时不确定斑宽（2026-12-08 标定正样本 size_ratio 0.42-1.91），
        # 二阶矩门会把正样本全部判死；参照为上一次实测帧时才启用形状门。
        ok = optical_probe.best_phase_ok(
            comparison,
            min_similarity=warm_start.min_similarity,
            max_zero_drift_px=warm_start.max_drift_px,
            use_shape_gate=(kind != "prediction"),
        )
        reason = (
            f"相似度 {comparison.similarity:.3f}"
            f"（下限 {warm_start.min_similarity:.2f}），"
            f"漂移 {comparison.drift_px[0]:+.1f}/{comparison.drift_px[1]:+.1f} px"
            f"（上限 {warm_start.max_drift_px:.1f}）"
        )
        if kind != "prediction":
            reason += "；实测帧参照另验二阶矩形状门"
        if rescaled:
            reason += f"；参照尺寸 {reference.shape} 与本次帧 {current.shape} 不同，已重采样"
        if not ok:
            reason = "复用起点与上次不一致：" + reason
        return WarmStartVerdict(
            ok=bool(ok),
            reason=("复用起点成立：" if ok else "") + reason,
            reference_kind=kind,
            similarity=float(comparison.similarity),
            drift_px=(
                float(comparison.drift_px[0]),
                float(comparison.drift_px[1]),
            ),
            window_px=int(comparison.window_px),
        )

    detail = "；".join(failures) if failures else "侧车没有可用参照"
    return WarmStartVerdict(False, f"热启动判比不可算：{detail}")


def describe_verdict(verdict: WarmStartVerdict) -> str:
    """一行中文说明，写进闭环日志。"""
    head = "热启动成立" if verdict.ok else "热启动回落零相位"
    return f"{head}：{verdict.reason}"
