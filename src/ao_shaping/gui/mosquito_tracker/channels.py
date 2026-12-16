"""通道加权：把彩色帧按 BGR 权重线性合成 8-bit 灰度，支持自动/手动与持久化。

物理约定：真实相机交付的 3 通道帧沿 OpenCV 约定为 **BGR**（2026-12-16
icspring 原始片段逐帧核验：640×480×3 uint8 MJPG、CAP_DSHOW BGR）。2 通道或
单通道帧（硬件只输出灰度）一律回退原始灰度换算，不臆造彩色信息。

- ``gray``：保持既有 ``BGR2GRAY`` 原灰度路径，逐字节回退。
- ``manual``：显式 BGR 权重；非有限、负数、全零或通道数不符一律回退原灰度。
- ``auto``：从原始彩色采样帧上按目标/背景 CNR 最大选权重；无移动目标证据或
  增益不足 ``AUTO_MIN_CNR_GAIN`` 时保留原灰度。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from loguru import logger

#: OpenCV BGR2GRAY 的理论系数（B, G, R），也是原灰度回退的参照基线。
GRAY_WEIGHTS_BGR: tuple[float, float, float] = (0.114, 0.587, 0.299)

#: 自动通道权重相对原灰度 CNR 的最小增益；低于此值保留原灰度，避免为噪声换权重。
AUTO_MIN_CNR_GAIN = 0.02

#: 自动选择时用于估计 CNR 的候选（名称, BGR 权重）。动态 CNR 比例候选另行追加。
_AUTO_FIXED_CANDIDATES: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("gray", GRAY_WEIGHTS_BGR),
    ("b", (1.0, 0.0, 0.0)),
    ("g", (0.0, 1.0, 0.0)),
    ("r", (0.0, 0.0, 1.0)),
    ("equal", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
    ("warm_red", (0.15, 0.35, 0.50)),
    ("cool_blue", (0.50, 0.35, 0.15)),
)

#: 自动 CNR 估计的空间采样上限（单边像素）；大分辨率相机避免整栈内存膨胀。
AUTO_SAMPLE_MAX_SIDE = 320
#: 自动 CNR 估计的采样帧上限。
AUTO_SAMPLE_MAX_FRAMES = 24


@dataclass(frozen=True)
class ChannelWeightConfig:
    """通道加权配置：``mode`` ∈ ``gray | auto | manual``，``weights`` 为 BGR。"""

    mode: str = "gray"
    weights: tuple[float, float, float] = GRAY_WEIGHTS_BGR

    def normalized_mode(self) -> str:
        mode = self.mode.strip().lower()
        if mode not in {"gray", "auto", "manual"}:
            raise ValueError(f"未知通道模式: {self.mode!r}（支持 gray / auto / manual）")
        return mode

    def normalized_weights(self) -> tuple[float, float, float] | None:
        """manual 权重归一化；非法返回 ``None``（调用方回退原灰度）。"""
        return normalize_channel_weights(self.weights)

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "weights_bgr": [float(v) for v in self.weights],
        }

    @classmethod
    def from_dict(cls, raw: object) -> "ChannelWeightConfig":
        if not isinstance(raw, dict):
            raise ValueError("通道配置必须是对象")
        mode = str(raw.get("mode", "gray"))
        values = raw.get("weights_bgr", raw.get("weights", GRAY_WEIGHTS_BGR))
        weights = _parse_weights(values)
        if weights is None:
            weights = GRAY_WEIGHTS_BGR
        config = cls(mode=mode, weights=weights)
        config.normalized_mode()
        return config


DEFAULT_CHANNEL_CONFIG = ChannelWeightConfig()


def _parse_weights(values: object) -> tuple[float, float, float] | None:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        return None
    try:
        parsed = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in parsed):
        return None
    return parsed  # type: ignore[return-value]


def normalize_channel_weights(
    weights: Sequence[float] | object,
) -> tuple[float, float, float] | None:
    """校验并归一化 BGR 权重；非有限、负数、全零或长度不符返回 ``None``。"""
    parsed = _parse_weights(weights)
    if parsed is None:
        return None
    if any(v < 0.0 for v in parsed):
        return None
    total = sum(parsed)
    if not math.isfinite(total) or total <= 1e-12:
        return None
    return tuple(v / total for v in parsed)  # type: ignore[return-value]


def weight_config_label(weights: tuple[float, float, float] | None) -> str:
    if weights is None:
        return "原始灰度"
    return (
        f"B{weights[0]:.2f}/G{weights[1]:.2f}/R{weights[2]:.2f}"
    )


def _to_float_uint8_image(image: np.ndarray, full_scale: float | None = None) -> np.ndarray:
    """任意位深图像 → 0..255 float32（按满量程线性折算）。"""
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32)
    scale = float(full_scale) if full_scale and math.isfinite(full_scale) and full_scale > 0 else (
        float(np.iinfo(arr.dtype).max)
    )
    return np.clip(arr.astype(np.float32) * (255.0 / scale), 0.0, 255.0)


def apply_channel_weights_uint8(
    frame: np.ndarray,
    weights: tuple[float, float, float] | None,
    *,
    full_scale: float | None = None,
) -> np.ndarray | None:
    """对 3/4 通道 BGR(A) 帧按权重合成 uint8 灰度；不可加权返回 ``None``。

    ``weights=None`` 返回 ``None``，由调用方走原始灰度路径，保证回退逐字节一致。
    单通道/灰度帧（``ndim < 3`` 或通道数 < 3）、通道数异常或非法权重都拒绝。
    """
    if weights is None:
        return None
    normalized = normalize_channel_weights(weights)
    if normalized is None:
        return None
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    channels = image.shape[2]
    if channels not in (3, 4):
        return None
    scaled = _to_float_uint8_image(image, full_scale)
    b = scaled[..., 0]
    g = scaled[..., 1]
    r = scaled[..., 2]
    wb, wg, wr = normalized
    out = b * wb + g * wg + r * wr
    return np.ascontiguousarray(np.clip(out, 0.0, 255.0).astype(np.uint8))


def frame_channel_layout(frame: np.ndarray) -> tuple[int, str]:
    """返回 ``(通道数, 顺序标签)``：3/4 通道标 ``BGR``/``BGRA``，其余 ``gray``。"""
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        return int(arr.shape[2]), "BGRA" if arr.shape[2] == 4 else "BGR"
    if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
        return 1, "gray"
    return int(arr.shape[-1]) if arr.ndim >= 1 else 0, "unknown"


def _downsample_samples(frames: Sequence[np.ndarray]) -> list[np.ndarray]:
    """统一采样帧为 uint8 BGR，并限制单边尺寸，控制自动估计开销。"""
    out: list[np.ndarray] = []
    for raw in frames:
        arr = np.asarray(raw)
        if arr.ndim != 3 or arr.shape[2] < 3:
            continue
        if arr.shape[2] > 3:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8) if arr.dtype.kind in "iu" else np.clip(
                arr * 255.0, 0, 255
            ).astype(np.uint8)
        h, w = arr.shape[:2]
        longest = max(h, w)
        if longest > AUTO_SAMPLE_MAX_SIDE:
            step = int(math.ceil(longest / AUTO_SAMPLE_MAX_SIDE))
            arr = arr[::step, ::step]
        out.append(np.ascontiguousarray(arr))
    return out


@dataclass(frozen=True)
class ChannelCandidateMetric:
    name: str
    weights_bgr: tuple[float, float, float]
    cnr: float
    signal: float
    noise: float

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "weights_bgr": list(self.weights_bgr),
            "cnr": self.cnr,
            "signal": self.signal,
            "noise": self.noise,
        }


@dataclass(frozen=True)
class ChannelAutoSelection:
    """自动选择结果：``weights_bgr`` 为 ``None`` 表示保留原灰度。"""

    selected: str
    weights_bgr: tuple[float, float, float] | None
    cnr_gray: float | None
    cnr_selected: float | None
    reason: str
    target_pixels: int
    candidates: tuple[ChannelCandidateMetric, ...] = ()
    target_bbox: tuple[int, int, int, int] | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "selected": self.selected,
            "weights_bgr": None if self.weights_bgr is None else list(self.weights_bgr),
            "cnr_gray": self.cnr_gray,
            "cnr_selected": self.cnr_selected,
            "reason": self.reason,
            "target_pixels": self.target_pixels,
            "target_bbox": None if self.target_bbox is None else list(self.target_bbox),
            "candidates": [c.as_dict() for c in self.candidates],
        }


def _auto_candidate_cnr(
    stack: np.ndarray,
    weights: tuple[float, float, float],
    mask: np.ndarray,
    bg_mask: np.ndarray,
) -> tuple[float, float, float]:
    """在已有采样栈上计算某组 BGR 权重的目标/背景 CNR。

    ``stack`` 形状 ``(N, h, w, 3)`` float32；目标信号 = 目标掩膜上时间均值
    相对时间中值背景的正残差，背景噪声 = 非目标区域时间残差的 RMS。
    用 RMS 而非时间标准差中位数，避免暗场大量量化静止像素使噪声退化为 0。
    """
    wb, wg, wr = weights
    comp = stack[..., 0] * wb + stack[..., 1] * wg + stack[..., 2] * wr
    bg = np.median(comp, axis=0)
    deviation = comp - bg[None, :, :]
    signal = float(np.clip(deviation[:, mask], 0.0, None).mean()) if mask.any() else 0.0
    if bg_mask.any():
        noise = float(np.sqrt(np.mean(np.square(deviation[:, bg_mask]))))
    else:
        noise = 0.0
    cnr = signal / (noise + 1e-6)
    return cnr, signal, noise


def select_auto_channel_weights(
    frames: Sequence[np.ndarray],
    *,
    min_gain: float = AUTO_MIN_CNR_GAIN,
    min_frames: int = 3,
) -> ChannelAutoSelection:
    """从原始彩色采样帧按目标/背景 CNR 最大选择通道权重。

    - 少于 ``min_frames`` 帧、帧尺寸不一致或无 3 通道彩色帧 → 回退原灰度。
    - 目标区域由跨通道时间活动度（相对中值背景的平均绝对残差）自动定位；
      无显著活动或活动区域过大（>15%）视为无可靠移动目标 → 回退原灰度。
    - 候选包含原灰度、B/G/R 单通道、等权、暖红、冷蓝，以及按单通道 CNR²
      比例合成的动态候选；只有相对原灰度 CNR 提升至少 ``min_gain`` 才换权重。
    """
    samples = _downsample_samples(frames)
    if len(samples) < min_frames:
        return ChannelAutoSelection(
            selected="gray",
            weights_bgr=None,
            cnr_gray=None,
            cnr_selected=None,
            reason="no_color_frames",
            target_pixels=0,
        )
    shape = samples[0].shape[:2]
    if any(s.shape[:2] != shape for s in samples):
        return ChannelAutoSelection(
            selected="gray",
            weights_bgr=None,
            cnr_gray=None,
            cnr_selected=None,
            reason="inconsistent_frame_shape",
            target_pixels=0,
        )
    if len(samples) > AUTO_SAMPLE_MAX_FRAMES:
        idx = np.linspace(0, len(samples) - 1, AUTO_SAMPLE_MAX_FRAMES).round().astype(int)
        samples = [samples[i] for i in idx]

    stack = np.stack(samples, axis=0).astype(np.float32)
    per_channel_bg = np.median(stack, axis=0)
    abs_res = np.abs(stack - per_channel_bg[None, :, :, :])
    # 单像素活动度：跨通道取最大时间平均正残差，避免某通道高噪声喧宾夺主。
    activity = abs_res.mean(axis=0).max(axis=-1)
    if not np.isfinite(activity).all():
        return ChannelAutoSelection(
            selected="gray",
            weights_bgr=None,
            cnr_gray=None,
            cnr_selected=None,
            reason="non_finite_samples",
            target_pixels=0,
        )
    median_act = float(np.median(activity))
    # 高活动像素的稳健上界（99.9 分位）的 20% 作为阈值：目标通常在 0.2×上界
    # 以上，背景噪声远低于此。按阈值取全部活动像素，避免固定 top-N 截断把
    # 较大目标切成一半、剩余目标像素污染背景噪声。
    p_hi = float(np.percentile(activity, 99.9))
    threshold = max(3.0 * median_act, 0.2 * p_hi, 1e-3)
    mask = activity >= threshold
    # 安全上限：活动区超过整幅 25% 视为无可靠局部目标，截断到最高的 25%。
    max_pixels = max(16, int(activity.size * 0.25))
    if int(mask.sum()) > max_pixels:
        flat = activity.ravel()
        idx = np.argpartition(flat, -max_pixels)[-max_pixels:]
        mask = np.zeros(flat.size, dtype=bool)
        mask[idx] = True
        mask = mask.reshape(activity.shape)
    target_pixels = int(mask.sum())
    if target_pixels < 8:
        return ChannelAutoSelection(
            selected="gray",
            weights_bgr=None,
            cnr_gray=None,
            cnr_selected=None,
            reason="no_moving_target",
            target_pixels=target_pixels,
        )
    bg_mask = ~mask

    # 单通道 CNR 用于合成 CNR² 比例候选（更偏好高对比通道）。
    per_channel: list[ChannelCandidateMetric] = []
    for channel, name in enumerate(("b", "g", "r")):
        w = tuple(1.0 if i == channel else 0.0 for i in range(3))
        cnr, signal, noise = _auto_candidate_cnr(stack, w, mask, bg_mask)  # type: ignore[arg-type]
        per_channel.append(ChannelCandidateMetric(name, w, cnr, signal, noise))  # type: ignore[arg-type]

    candidates: list[tuple[str, tuple[float, float, float]]] = list(_AUTO_FIXED_CANDIDATES)
    squares = [max(0.0, c.cnr) ** 2 for c in per_channel]
    total = sum(squares)
    if total > 0:
        prop = tuple(v / total for v in squares)
        candidates.append(("cnr_proportional", prop))  # type: ignore[arg-type]

    metrics: list[ChannelCandidateMetric] = []
    gray_metric: ChannelCandidateMetric | None = None
    for name, weights in candidates:
        cnr, signal, noise = _auto_candidate_cnr(stack, weights, mask, bg_mask)
        metric = ChannelCandidateMetric(name, weights, cnr, signal, noise)
        metrics.append(metric)
        if name == "gray":
            gray_metric = metric
    best = max(metrics, key=lambda m: m.cnr)
    gray_cnr = None if gray_metric is None else gray_metric.cnr
    ys, xs = np.where(mask)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    if best.name == "gray" or gray_cnr is None:
        return ChannelAutoSelection(
            selected="gray",
            weights_bgr=None,
            cnr_gray=gray_cnr,
            cnr_selected=gray_cnr,
            reason="keep_gray",
            target_pixels=target_pixels,
            candidates=tuple(metrics),
            target_bbox=bbox,
        )
    if gray_cnr > 0:
        gain = (best.cnr - gray_cnr) / gray_cnr
    else:
        gain = 1.0 if best.cnr > 0 else 0.0
    if gain < min_gain:
        return ChannelAutoSelection(
            selected="gray",
            weights_bgr=None,
            cnr_gray=gray_cnr,
            cnr_selected=gray_cnr,
            reason="gain_below_threshold",
            target_pixels=target_pixels,
            candidates=tuple(metrics),
            target_bbox=bbox,
        )
    return ChannelAutoSelection(
        selected=best.name,
        weights_bgr=normalize_channel_weights(best.weights_bgr),
        cnr_gray=gray_cnr,
        cnr_selected=best.cnr,
        reason="selected",
        target_pixels=target_pixels,
        candidates=tuple(metrics),
        target_bbox=bbox,
    )


# ---------------------------------------------------------------- 持久化
def default_channel_config_path() -> Path:
    """通道配置路径：优先 ``MOSQUITO_TRACKER_CONFIG_DIR``，否则用户配置目录。"""
    env_dir = os.environ.get("MOSQUITO_TRACKER_CONFIG_DIR", "").strip()
    if env_dir:
        base = Path(env_dir).expanduser()
    else:
        base = Path.home() / ".config" / "ao_shaping" / "mosquito_tracker"
    return base / "channel_weights.json"


def load_channel_config(path: Path | str | None = None) -> ChannelWeightConfig:
    """读取手动/自动通道配置；缺失或损坏时记录 warning 并回退默认原灰度。"""
    target = Path(path) if path is not None else default_channel_config_path()
    if not target.exists():
        return DEFAULT_CHANNEL_CONFIG
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return ChannelWeightConfig.from_dict(raw)
    except Exception as exc:  # 宽捕获：坏配置不阻断界面启动
        logger.warning("通道配置读取失败，回退原灰度: {} ({})", target, exc)
        return DEFAULT_CHANNEL_CONFIG


def save_channel_config(
    config: ChannelWeightConfig,
    path: Path | str | None = None,
) -> Path:
    """规范化后保存通道配置（manual 权重归一化）；返回实际写入路径。"""
    mode = config.normalized_mode()
    weights = config.weights
    if mode == "manual":
        normalized = normalize_channel_weights(weights)
        if normalized is not None:
            weights = normalized
    target = Path(path) if path is not None else default_channel_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = replace(config, mode=mode, weights=weights).to_dict()
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return target


def effective_source_weights(
    config: ChannelWeightConfig,
) -> tuple[tuple[float, float, float] | None, str | None, bool]:
    """解析请求配置对来源的实际作用。

    返回 ``(weights_bgr, fallback_reason, auto_pending)``：
    - ``weights_bgr=None`` 表示走原灰度路径（回退或 gray 模式）；
    - ``fallback_reason`` 非空时说明回退原因；
    - ``auto_pending=True`` 表示自动模式仍需采样选择。
    """
    mode = config.normalized_mode()
    if mode == "gray":
        return None, None, False
    if mode == "auto":
        return None, None, True
    normalized = config.normalized_weights()
    if normalized is None:
        return None, "invalid_weights", False
    return normalized, None, False


__all__ = [
    "AUTO_MIN_CNR_GAIN",
    "AUTO_SAMPLE_MAX_FRAMES",
    "AUTO_SAMPLE_MAX_SIDE",
    "ChannelAutoSelection",
    "ChannelCandidateMetric",
    "ChannelWeightConfig",
    "DEFAULT_CHANNEL_CONFIG",
    "GRAY_WEIGHTS_BGR",
    "apply_channel_weights_uint8",
    "default_channel_config_path",
    "effective_source_weights",
    "frame_channel_layout",
    "load_channel_config",
    "normalize_channel_weights",
    "save_channel_config",
    "select_auto_channel_weights",
    "weight_config_label",
]
