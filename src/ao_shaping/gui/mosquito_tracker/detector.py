"""蚊虫运动目标识别算法（实时在线版，与离线权威实现同口径）。

算法来源：``laser-mosquito-kill/scripts/mosquito_tracking/detection.py``
（本机 ``D:\\Projects\\laser-mosquito-kill``），默认参数与判据逐项照录：

1. **冻结中值背景**：检测窗口之前 ``bg_frames=360`` 帧的逐像素中值，生成后全程冻结，
   不随帧更新（避免慢速目标被自己吸收）；预卷帧不足 ``bg_min_frames=20`` 报错。
2. **归一化残差**：``D = max(I - B, 0)``（float32，无 uint8 回绕），
   ``headroom = 255 - B``，``R = clip(D / (headroom + 1e-6), 0, 1)``
   （仅 ``headroom > headroom_min=8`` 的像素参与），``G = R ** gamma``（0.55）。
3. **双门限**：``mask = (G >= thr=0.20) & (D >= raw_floor=4)``，8 连通域，
   ``area >= min_area=1``、``bbox_w/h <= max_dim=64``，
   bbox 内背景最大值或中值 ``>= bg_bright_max=240`` 的连通块丢弃（静态灯/灯晕）。
4. **曝光突变保护**：抽样 ``mean|I - B| > exposure_guard_mean_abs=6`` 判该帧无效：
   不产生检测、背景不重置。
5. **双帧确认**：tentative 只在**紧邻的下一绝对帧**（``f2 == f1 + 1``）且距离
   ``<= seed_gate_px=12`` 时确认，确认后不保留未确认种子。
6. **速度预测一对一关联**：``gate = gate_px=12 + gate_speed_px=0.5 · dt · |v|``，
   预测点只用于门限判定、永不写成观测；全局贪心按距离升序，已确认轨迹优先于 tentative；
   速度平滑 ``v <- 0.5·v_inst + 0.5·v_prev``；连续漏检 ``> max_misses=8`` 终止轨迹。
7. 每个观测点的 ``score`` 取连通块内 ``G`` 峰值，``cx/cy`` 取以 ``G`` 为权的加权质心。

在线版只做一件事：把「当前帧」的已确认最近目标交给界面，绝不把预测点当检测。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Sequence

import cv2
import numpy as np
from loguru import logger

#: 曝光突变判定的抽样步长（权威实现同值）。
EXPOSURE_SAMPLE_STRIDE = 4


@dataclass(frozen=True)
class DetectionConfig:
    """冻结背景检测与跟踪参数；默认值即权威实现文档记录的默认值。"""

    # 背景
    bg_frames: int = 360  # 60 fps 下 6 s 预卷
    bg_min_frames: int = 20

    # 残差 / 双门限
    gamma: float = 0.55
    thr: float = 0.20
    raw_floor: float = 4.0
    headroom_min: int = 8

    # 连通域过滤
    min_area: int = 1
    max_dim: int = 64
    bg_bright_max: int = 240

    # 曝光突变保护
    exposure_guard_mean_abs: float = 6.0

    # 跟踪
    seed_gate_px: float = 12.0
    gate_px: float = 12.0
    gate_speed_px: float = 0.5
    velocity_alpha: float = 0.5
    max_misses: int = 8

    def validate(self) -> None:
        if self.bg_frames < self.bg_min_frames:
            raise ValueError("bg_frames 不能小于 bg_min_frames")
        if self.bg_min_frames < 1:
            raise ValueError("bg_min_frames 必须 >= 1")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma 必须在 (0, 1] 内（<1 放大弱残差）")
        if not 0.0 < self.thr <= 1.0:
            raise ValueError("thr 必须在 (0, 1] 内")
        if self.raw_floor < 0:
            raise ValueError("raw_floor 必须 >= 0")
        if self.headroom_min < 0:
            raise ValueError("headroom_min 必须 >= 0")
        if self.min_area < 1:
            raise ValueError("min_area 必须 >= 1")
        if self.max_dim < 1:
            raise ValueError("max_dim 必须 >= 1")
        if not 0 <= self.bg_bright_max <= 255:
            raise ValueError("bg_bright_max 必须在 [0, 255]")
        if self.exposure_guard_mean_abs <= 0:
            raise ValueError("exposure_guard_mean_abs 必须 > 0")
        if self.seed_gate_px <= 0 or self.gate_px <= 0:
            raise ValueError("门限必须 > 0")
        if self.gate_speed_px < 0:
            raise ValueError("gate_speed_px 必须 >= 0")
        if not 0.0 <= self.velocity_alpha <= 1.0:
            raise ValueError("velocity_alpha 必须在 [0, 1]")
        if self.max_misses < 0:
            raise ValueError("max_misses 必须 >= 0")


DEFAULT_CONFIG = DetectionConfig()


@dataclass(frozen=True)
class Background:
    """冻结中值背景及其派生常量（每帧复用，避免重复算 headroom）。"""

    image: np.ndarray  # uint8 (H, W)
    as_float: np.ndarray  # float32
    inv_headroom: np.ndarray  # float32；unsupported 像素为 0
    supported: np.ndarray  # bool
    n_frames: int
    stats_p1_p50_p99: tuple[int, int, int]

    def info(self) -> dict[str, object]:
        return {
            "n_frames": self.n_frames,
            "stats_p1_p50_p99": list(self.stats_p1_p50_p99),
            "shape": list(self.image.shape),
        }


def build_background(
    frames: Sequence[np.ndarray],
    cfg: DetectionConfig = DEFAULT_CONFIG,
    *,
    row_band: int = 16,
) -> Background:
    """由预卷帧的逐像素中值生成冻结背景。

    ``frames`` 必须是同尺寸 ``uint8`` 灰度帧。按行带分块求中值，控制峰值内存：
    整栈保持 ``uint8``，中值只在 ``row_band`` 行上展开为 ``uint16``。
    """
    if len(frames) < cfg.bg_min_frames:
        raise ValueError(
            f"预卷帧不足：需要 >= {cfg.bg_min_frames} 帧，实际 {len(frames)} 帧"
        )
    first = frames[0]
    if first.ndim != 2 or first.dtype != np.uint8:
        raise ValueError(f"背景帧必须是 uint8 灰度，收到 {first.dtype} {first.shape}")
    shape = first.shape
    if any(frame.shape != shape for frame in frames):
        raise ValueError("背景帧尺寸不一致，无法求逐像素中值")

    acc = BackgroundAccumulator(shape, len(frames))
    for frame in frames:
        acc.add(frame)
    return acc.build(cfg, row_band=row_band)


def _median_contiguous(hwn: np.ndarray, *, row_band: int = 16) -> np.ndarray:
    """``(H, W, N)`` C 连续 uint8 栈的逐像素中值，与 ``np.median(...).astype(np.uint8)`` 逐像素一致。

    分区沿**连续末轴**推进，内存访问局部性最优（``np.partition`` 的整行
    拷贝与选择都落在连续缓冲上）。偶数 N 时取 ``(lo + hi) // 2``，与
    ``np.median`` 的 float64 均值截断在整数上等价。``row_band`` 按行分块，
    把分区工作区限制在约 ``2 * row_band * W * N`` 字节。
    """
    height, width, n = hwn.shape
    hi_k = n // 2
    lo_k = hi_k if n % 2 else hi_k - 1
    kth = [hi_k] if lo_k == hi_k else [lo_k, hi_k]
    image = np.empty((height, width), dtype=np.uint8)
    for y0 in range(0, height, row_band):
        y1 = min(height, y0 + row_band)
        part = np.partition(hwn[y0:y1], kth, axis=-1)
        if lo_k == hi_k:
            image[y0:y1] = part[..., hi_k]
        else:
            total = part[..., lo_k].astype(np.uint16)
            total += part[..., hi_k]
            total >>= 1
            image[y0:y1] = total
    return image


def median_uint8(stack: np.ndarray, *, row_band: int = 16) -> np.ndarray:
    """``(N, H, W)`` uint8 栈的逐像素中值，与 ``np.median(...).astype(np.uint8)`` 逐像素一致。

    偶数 N 时 ``np.median`` 取两中间值的 float64 均值再截断，等价于整数
    ``(lo + hi) // 2``；这里用 uint8 ``np.partition`` + uint16 求和，不产生 float64 栈。
    ``transpose`` 为零拷贝视图；后续按 ``row_band`` 行分块在末轴上分区。
    预卷热路径请直接用连续 ``(H, W, N)`` 布局（``BackgroundAccumulator``）。
    """
    n, height, width = stack.shape
    if n < 1:
        raise ValueError("栈为空，无法求中值")
    return _median_contiguous(stack.transpose(1, 2, 0), row_band=row_band)


class BackgroundAccumulator:
    """预分配 ``(H, W, N)`` C 连续 uint8 栈，逐帧写入；避免“帧列表 + 栈拷贝”双份缓冲。

    帧平面按 ``stack[..., i]`` 写入（沿末轴 strided，单帧 2 MiB 拷贝），中值
    构建沿同一末轴分区，所需工作区约为 ``row_band`` 行，把构建峰值压到约
    ``2 * row_band * W * N`` 字节。默认 ``row_band=16`` 在 1920×1080×360 口径下
    构建峰值约 23 MiB。
    """

    def __init__(self, shape: tuple[int, int], capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity 必须 > 0")
        self._shape = (int(shape[0]), int(shape[1]))
        self._stack = np.empty(self._shape + (int(capacity),), dtype=np.uint8)
        self._count = 0

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def count(self) -> int:
        return self._count

    @property
    def capacity(self) -> int:
        return int(self._stack.shape[-1])

    def add(self, frame: np.ndarray) -> None:
        if frame.ndim != 2 or frame.dtype != np.uint8:
            raise ValueError(f"背景帧必须是 uint8 灰度，收到 {frame.dtype} {frame.shape}")
        if frame.shape != self._shape:
            raise ValueError("背景帧尺寸不一致，无法求逐像素中值")
        if self._count >= self.capacity:
            raise ValueError("背景帧已满")
        self._stack[..., self._count] = frame
        self._count += 1

    def build(self, cfg: DetectionConfig = DEFAULT_CONFIG, *, row_band: int = 16) -> Background:
        if self._count < cfg.bg_min_frames:
            raise ValueError(
                f"预卷帧不足：需要 >= {cfg.bg_min_frames} 帧，实际 {self._count} 帧"
            )
        image = _median_contiguous(self._stack[..., : self._count], row_band=row_band)
        background = _make_background(image, cfg, n_frames=self._count)
        logger.debug(
            "冻结背景就绪: n={} {} p50={}",
            self._count,
            self._shape,
            background.stats_p1_p50_p99[1],
        )
        return background


def _make_background(image: np.ndarray, cfg: DetectionConfig, *, n_frames: int) -> Background:
    image = np.ascontiguousarray(image, dtype=np.uint8)
    bg_f = image.astype(np.float32)
    headroom = 255.0 - bg_f
    supported = headroom > float(cfg.headroom_min)
    inv_headroom = np.where(supported, 1.0 / (headroom + 1e-6), 0.0).astype(np.float32)
    stats = (
        int(np.percentile(image, 1)),
        int(np.median(image)),
        int(np.percentile(image, 99)),
    )
    return Background(
        image=image,
        as_float=bg_f,
        inv_headroom=inv_headroom,
        supported=supported,
        n_frames=n_frames,
        stats_p1_p50_p99=stats,
    )


@dataclass(frozen=True)
class Detection:
    """单个候选斑点（坐标为源帧像素坐标，y 向下）。"""

    cx: float
    cy: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    area: int
    score: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "cx": self.cx,
            "cy": self.cy,
            "bbox_x": self.bbox_x,
            "bbox_y": self.bbox_y,
            "bbox_w": self.bbox_w,
            "bbox_h": self.bbox_h,
            "area": self.area,
            "score": self.score,
        }


@dataclass(frozen=True)
class Observation:
    """轨迹上的一个观测点（只记录真实检测，不含预测点）。"""

    track_id: int
    frame_index: int
    cx: float
    cy: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    area: int
    score: float

    @classmethod
    def from_detection(cls, track_id: int, frame_index: int, det: Detection) -> "Observation":
        return cls(
            track_id=track_id,
            frame_index=frame_index,
            cx=det.cx,
            cy=det.cy,
            bbox_x=det.bbox_x,
            bbox_y=det.bbox_y,
            bbox_w=det.bbox_w,
            bbox_h=det.bbox_h,
            area=det.area,
            score=det.score,
        )

    def as_dict(self) -> dict[str, float | int]:
        return {
            "track_id": self.track_id,
            "frame_index": self.frame_index,
            "cx": self.cx,
            "cy": self.cy,
            "bbox_x": self.bbox_x,
            "bbox_y": self.bbox_y,
            "bbox_w": self.bbox_w,
            "bbox_h": self.bbox_h,
            "area": self.area,
            "score": self.score,
        }


def residual_maps(frame: np.ndarray, bg: Background, cfg: DetectionConfig) -> tuple[np.ndarray, np.ndarray]:
    """返回 ``(D, G)``：原始残差（0..255 浮点）与归一化 Gamma 增强残差（0..1）。"""
    diff = np.subtract(frame, bg.as_float, dtype=np.float32)
    np.maximum(diff, 0.0, out=diff)
    ratio = diff * bg.inv_headroom
    np.clip(ratio, 0.0, 1.0, out=ratio)
    enhanced = np.power(ratio, cfg.gamma)
    return diff, enhanced


def exposure_mean_abs(
    frame: np.ndarray, bg: Background, stride: int = EXPOSURE_SAMPLE_STRIDE
) -> float:
    """抽样 ``mean|I - B|``，用于全局曝光突变判定。"""
    diff = frame[::stride, ::stride].astype(np.int16) - bg.image[::stride, ::stride]
    np.abs(diff, out=diff)
    return float(diff.mean())


def detect(
    frame: np.ndarray,
    bg: Background,
    cfg: DetectionConfig = DEFAULT_CONFIG,
) -> list[Detection]:
    """单帧双门限分割 + 8 连通域 + 面积/尺寸/亮背景过滤。"""
    raw, enhanced = residual_maps(frame, bg, cfg)
    mask = (enhanced >= cfg.thr) & (raw >= cfg.raw_floor)
    if not bool(mask.any()):
        return []
    n_labels, labels, cc_stats, _centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
    )
    detections: list[Detection] = []
    for label in range(1, n_labels):
        x, y, w, h, area = (int(v) for v in cc_stats[label])
        if area < cfg.min_area or w > cfg.max_dim or h > cfg.max_dim:
            continue
        bg_patch = bg.image[y : y + h, x : x + w]
        if int(bg_patch.max()) >= cfg.bg_bright_max:
            continue
        if int(np.median(bg_patch)) >= cfg.bg_bright_max:
            continue
        comp = labels[y : y + h, x : x + w] == label
        ys, xs = np.nonzero(comp)
        weights = enhanced[y : y + h, x : x + w][comp]
        weight_sum = float(weights.sum())
        if weight_sum <= 0.0:
            continue
        cx = x + float((xs * weights).sum() / weight_sum)
        cy = y + float((ys * weights).sum() / weight_sum)
        detections.append(
            Detection(
                cx=round(cx, 3),
                cy=round(cy, 3),
                bbox_x=x,
                bbox_y=y,
                bbox_w=w,
                bbox_h=h,
                area=area,
                score=round(float(weights.max()), 4),
            )
        )
    return detections


@dataclass
class _Tentative:
    """未确认的种子：等绝对帧号紧邻的下一帧检测。"""

    first_frame: int
    det: Detection


@dataclass
class _TrackState:
    track_id: int
    last_frame: int
    last_cx: float
    last_cy: float
    vx: float
    vy: float
    misses: int = 0
    last_observation: Observation | None = None


class Tracker:
    """观测级多目标跟踪：双帧确认 + 速度预测一对一贪心关联。

    - 确认硬性要求 ``f2 == f1 + 1``；帧号断开的两个检测永远不能组成轨迹。
    - tentatives 只在下一帧存活一次，帧末无条件丢弃未确认者。
    - 已确认轨迹按速度外推用于门限判定；预测点永不写入观测。
    """

    def __init__(self, cfg: DetectionConfig = DEFAULT_CONFIG) -> None:
        self._cfg = cfg
        self._active: list[_TrackState] = []
        self._tentatives: list[_Tentative] = []
        self._next_id = 1
        self._finished_ids = 0

    @property
    def active_track_count(self) -> int:
        return len(self._active)

    def reset(self) -> None:
        self._active.clear()
        self._tentatives.clear()
        self._next_id = 1
        self._finished_ids = 0

    def step(self, frame_index: int, detections: Sequence[Detection]) -> list[Observation]:
        """推进一帧，返回本帧由**真实检测**产生的观测（已确认轨迹 + 新确认）。"""
        cfg = self._cfg
        emitted: list[Observation] = []
        matched_tracks: set[int] = set()
        matched_tentatives: list[tuple[int, int]] = []
        used_det: set[int] = set()

        candidates: list[tuple[float, int, int, int]] = []  # (dist, kind, target_idx, det_idx)
        # kind 语义对齐权威 detection.py：1=已确认轨迹，0=tentative。
        for ti, track in enumerate(self._active):
            dt = frame_index - track.last_frame
            if dt <= 0:
                continue
            speed = math.hypot(track.vx, track.vy)
            gate = cfg.gate_px + cfg.gate_speed_px * dt * speed
            pred_x = track.last_cx + track.vx * dt
            pred_y = track.last_cy + track.vy * dt
            for di, det in enumerate(detections):
                dist = math.hypot(det.cx - pred_x, det.cy - pred_y)
                if dist <= gate:
                    candidates.append((dist, 1, ti, di))
        for ti, tent in enumerate(self._tentatives):
            if tent.first_frame != frame_index - 1:
                continue
            for di, det in enumerate(detections):
                dist = math.hypot(det.cx - tent.det.cx, det.cy - tent.det.cy)
                if dist <= cfg.seed_gate_px:
                    candidates.append((dist, 0, ti, di))

        # 排序（对齐权威 detection.py:758-760）：已确认轨迹（kind=1）先于 tentative
        # （kind=0），同类内按距离升序。一个检测不会同时“延续轨迹”和“确认 tentative”，
        # 所以已确认轨迹即使在更远处也会先拿到检测，不会被更近的 tentative 拆断。
        candidates.sort(key=lambda item: (0 if item[1] == 1 else 1, item[0], item[2], item[3]))
        used_target: set[tuple[int, int]] = set()
        for _dist, kind, ti, di in candidates:
            if di in used_det or (kind, ti) in used_target:
                continue
            used_det.add(di)
            used_target.add((kind, ti))
            if kind == 1:
                matched_tracks.add(ti)
                self._advance(self._active[ti], frame_index, detections[di], emitted)
            else:
                matched_tentatives.append((ti, di))

        for ti, di in matched_tentatives:
            self._confirm(self._tentatives[ti], frame_index, detections[di], emitted)

        # 未确认的 tentative 一律过期：只允许在紧邻下一帧确认一次。
        self._tentatives = []
        for di, det in enumerate(detections):
            if di not in used_det:
                self._tentatives.append(_Tentative(first_frame=frame_index, det=det))

        alive: list[_TrackState] = []
        for ti, track in enumerate(self._active):
            if ti not in matched_tracks and frame_index > track.last_frame:
                track.misses += 1
            if track.misses > cfg.max_misses:
                self._finished_ids += 1
            else:
                alive.append(track)
        self._active = alive
        return emitted

    def _advance(
        self,
        track: _TrackState,
        frame_index: int,
        det: Detection,
        emitted: list[Observation],
    ) -> None:
        cfg = self._cfg
        dt = frame_index - track.last_frame
        vx_inst = (det.cx - track.last_cx) / dt
        vy_inst = (det.cy - track.last_cy) / dt
        track.vx = cfg.velocity_alpha * vx_inst + (1.0 - cfg.velocity_alpha) * track.vx
        track.vy = cfg.velocity_alpha * vy_inst + (1.0 - cfg.velocity_alpha) * track.vy
        track.last_frame = frame_index
        track.last_cx = det.cx
        track.last_cy = det.cy
        track.misses = 0
        observation = Observation.from_detection(track.track_id, frame_index, det)
        track.last_observation = observation
        emitted.append(observation)

    def _confirm(
        self,
        tentative: _Tentative,
        frame_index: int,
        det: Detection,
        emitted: list[Observation],
    ) -> None:
        track_id = self._next_id
        self._next_id += 1
        dt = frame_index - tentative.first_frame
        velocity_x = (det.cx - tentative.det.cx) / dt
        velocity_y = (det.cy - tentative.det.cy) / dt
        # 对齐权威 detection.py:797-813：确认时同时发出**种子观测**（tentative.first_frame
        # 处，seed_obs）与**本帧观测**（current_obs）。种子观测进入 emitted 供离线导出/计数，
        # 但其 frame_index 是上一帧，渲染层（FrameAnalysis.current_confirmations）会把它过滤掉，
        # 避免在当帧画出上一帧的框；右侧 target/Δ 也只取本帧确认（见 analyze）。
        seed_observation = Observation.from_detection(
            track_id, tentative.first_frame, tentative.det
        )
        observation = Observation.from_detection(track_id, frame_index, det)
        self._active.append(
            _TrackState(
                track_id=track_id,
                last_frame=frame_index,
                last_cx=det.cx,
                last_cy=det.cy,
                vx=velocity_x,
                vy=velocity_y,
                misses=0,
                last_observation=observation,
            )
        )
        emitted.extend((seed_observation, observation))


@dataclass(frozen=True)
class FrameAnalysis:
    """一帧的完整判定结果（界面只消费本对象，不重新跑算法）。"""

    frame_index: int
    valid: bool
    invalid_reason: str
    detections: tuple[Detection, ...]
    confirmed: tuple[Observation, ...]
    target: Observation | None
    center: tuple[float, float]
    delta: tuple[float, float] | None

    @property
    def current_confirmations(self) -> tuple[Observation, ...]:
        """本帧真实发生的观测（``frame_index == 当前绝对帧号``）。

        ``confirmed`` 与权威实现一致，确认帧会同时含上一帧的种子观测；
        渲染/录像画框必须只取本属性，避免在当帧画出上一帧的框。
        """
        return tuple(obs for obs in self.confirmed if obs.frame_index == self.frame_index)

    def target_as_dict(self) -> dict[str, float | int] | None:
        return None if self.target is None else self.target.as_dict()


class DetectorPipeline:
    """冻结背景 → 单帧检测 → 双帧确认跟踪 → 选最近确认目标。

    界面语义：``target`` 永远来自本帧已确认轨迹的真实观测；没有检测就是 ``None``，
    绝不以预测点代替。
    """

    def __init__(self, cfg: DetectionConfig = DEFAULT_CONFIG) -> None:
        cfg.validate()
        self._cfg = cfg
        self._background: Background | None = None
        self._tracker = Tracker(cfg)

    @property
    def config(self) -> DetectionConfig:
        return self._cfg

    @property
    def background(self) -> Background | None:
        return self._background

    @property
    def center(self) -> tuple[float, float] | None:
        if self._background is None:
            return None
        height, width = self._background.image.shape
        return ((width - 1) / 2.0, (height - 1) / 2.0)

    def set_background(self, frames: Sequence[np.ndarray]) -> Background:
        """生成并冻结背景；同时清空跟踪状态（几何/曝光变化后必须重建）。"""
        return self.adopt_background(build_background(frames, self._cfg))

    def adopt_background(self, background: Background) -> Background:
        """冻结已建好的背景（如 :class:`BackgroundAccumulator` 产物），并清空跟踪状态。"""
        self._background = background
        self._tracker.reset()
        return self._background

    def reset_tracking(self) -> None:
        self._tracker.reset()

    def analyze(self, frame: np.ndarray, frame_index: int) -> FrameAnalysis:
        bg = self._background
        if bg is None:
            raise RuntimeError("背景尚未建立")
        if frame.shape != bg.image.shape:
            raise ValueError(
                f"帧尺寸 {frame.shape} 与背景 {bg.image.shape} 不一致，必须先重建背景"
            )
        cfg = self._cfg
        height, width = frame.shape
        center = ((width - 1) / 2.0, (height - 1) / 2.0)

        mean_abs = exposure_mean_abs(frame, bg)
        if mean_abs > cfg.exposure_guard_mean_abs:
            # 无效帧不产生任何检测，也不重置背景；跟踪状态按漏检推进。
            self._tracker.step(frame_index, [])
            return FrameAnalysis(
                frame_index=frame_index,
                valid=False,
                invalid_reason=f"曝光突变（mean|I-B|={mean_abs:.2f} > {cfg.exposure_guard_mean_abs}）",
                detections=(),
                confirmed=(),
                target=None,
                center=center,
                delta=None,
            )

        detections = detect(frame, bg, cfg)
        observations = self._tracker.step(frame_index, detections)
        # target/Δ 只取**本帧确认**的观测：确认帧的 emitted 还含上一帧种子观测，
        # 不能把它当成本帧目标（否则右侧读数与画面不同步）。
        current = tuple(obs for obs in observations if obs.frame_index == frame_index)
        target = select_nearest(current, center)
        delta = None if target is None else (target.cx - center[0], target.cy - center[1])
        return FrameAnalysis(
            frame_index=frame_index,
            valid=True,
            invalid_reason="",
            detections=tuple(detections),
            confirmed=tuple(observations),
            target=target,
            center=center,
            delta=delta,
        )

    def apply_config(self, cfg: DetectionConfig, frames: Sequence[np.ndarray] | None = None) -> None:
        """换参数；已建立的背景按同一批预卷帧重建（参数影响 headroom/gamma）。"""
        cfg.validate()
        self._cfg = cfg
        self._tracker = Tracker(cfg)
        if frames is not None:
            self.set_background(frames)


def select_nearest(
    observations: Sequence[Observation], center: tuple[float, float]
) -> Observation | None:
    """多个已确认目标时选与画面中心欧氏距离最近的一个。"""
    if not observations:
        return None
    cx, cy = center
    return min(observations, key=lambda obs: math.hypot(obs.cx - cx, obs.cy - cy))


def with_bg_frames(cfg: DetectionConfig, bg_frames: int) -> DetectionConfig:
    """返回只改预卷帧数的配置副本（界面「重建背景帧数」用）。

    预卷数低于默认最少帧数时，把 ``bg_min_frames`` 一并下调到该值：
    用户显式要求 N 帧预卷时，不应被默认 20 帧下限挡住（默认仍是 360/20）。
    """
    frames = max(1, int(bg_frames))
    return replace(cfg, bg_frames=frames, bg_min_frames=min(cfg.bg_min_frames, frames))


__all__ = [
    "DEFAULT_CONFIG",
    "Detection",
    "DetectionConfig",
    "Background",
    "BackgroundAccumulator",
    "DetectorPipeline",
    "FrameAnalysis",
    "Observation",
    "Tracker",
    "build_background",
    "detect",
    "exposure_mean_abs",
    "median_uint8",
    "residual_maps",
    "select_nearest",
    "with_bg_frames",
]
