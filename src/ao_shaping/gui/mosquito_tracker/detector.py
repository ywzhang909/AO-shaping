"""蚊虫运动目标识别算法（实时在线版，与离线权威实现同口径）。

算法来源：``laser-mosquito-kill/scripts/mosquito_tracking/detection.py``
（本机 ``D:\\Projects\\laser-mosquito-kill``），默认参数与判据逐项照录：

1. **冻结中值背景**：检测窗口之前 ``bg_frames=360`` 帧的逐像素中值，生成后全程冻结，
   不随帧更新（避免慢速目标被自己吸收）；预卷帧不足 ``bg_min_frames=20`` 报错。
2. **归一化残差**：``D = max(I - B, 0)``（float32，无 uint8 回绕），
   ``headroom = 255 - B``，``R = clip(D / (headroom + 1e-6), 0, 1)``
   （仅 ``headroom > headroom_min=8`` 的像素参与），``G = R ** gamma``（0.55）。
3. **双门限**：``mask = (G >= thr=0.30) & (D >= raw_floor_eff)``，8 连通域，
   ``raw_floor_eff = max(raw_floor=4, noise_floor_k=6 × 背景时间σ)``；时间σ由预卷
   背景栈逐像素 ``mean|frame - median|`` 的空间中位估计（高斯换算），权威 AVI
   背景σ≈0 时自动退化为原门限，MiiCam 30ms 实测σ≈3 时等效门限≈18，抑制噪声误检。
   ``thr=0.30`` 依据 2026-12-15 MiiCam 正例 + USB 静态空场负例联合实测：USB 5 分钟
   128 个误检框 score 上限 0.2744；MiiCam 短采确认命中 score 下限 0.327、长采
   下限 0.521。0.30 落在两者之间，保留全部已确认命中并压掉静态误检。
   ``area >= max(min_area=1, ceil(noise_area_k=6 × σ²))``、``bbox_w/h <= max_dim=64``，
   bbox 内背景最大值或中值 ``>= bg_bright_max=240`` 的连通块丢弃（静态灯/灯晕）。
4. **曝光突变保护与恢复**：抽样 ``mean|I - B| > exposure_guard_mean_abs=6`` 判该帧无效：
   不产生检测、背景不重置。连续跳变帧只在画面重新稳定后才重建冻结背景：
   以抽样平均亮度的相邻帧变化 ``|mean_t - mean_{t-1}| <= exposure_stable_mean_abs``
   判定稳帧，连续达到 ``exposure_stable_seconds``（fps 已知）或
   ``exposure_stable_frames``（fps 未知）后由采集线程重建背景并清空跟踪状态继续识别；
   若曝光暂时跳变又回到旧背景（``mean|I-B| <= guard``），直接恢复正常检测不重建。
5. **双帧确认**：tentative 只在**紧邻的下一绝对帧**（``f2 == f1 + 1``）且距离
   ``<= seed_gate_px=12`` 时确认，确认后不保留未确认种子。
6. **速度预测一对一关联**：``gate = gate_px=12 + gate_speed_px=0.5 · dt · |v|``，
   预测点只用于门限判定、永不写成观测；全局贪心按距离升序，已确认轨迹优先于 tentative；
   速度平滑 ``v <- 0.5·v_inst + 0.5·v_prev``；连续漏检 ``> max_misses=8`` 终止轨迹。
7. 每个观测点的 ``score`` 取连通块内 ``G`` 峰值，``cx/cy`` 取以 ``G`` 为权的加权质心。
8. **帧间位移速度门控**：关联配对在确认/续轨前过滤，每帧平均位移须落在
   ``speed_gate_limits(cfg, fps)`` 闭区间内：``fps`` 已知按 px/s 口径换算
   （默认 ``min_speed_px_s=0``、``max_speed_px_s=240``，60 fps 即 0–4 px/帧），
   未知时回退 px/帧口径（``min_displacement_px=0``、``max_displacement_px=4``）。
   下限取 0：真实视频中 165/267 对相邻观测质心位移恰为 0，任何正下限都会删掉
   大量真实观测；「不过慢」由紧邻帧双帧确认与 tentative 过期保证。高于上限的
   跳变配对拒绝确认/续轨，被拒检测不成为 tentative。

9. **多帧持续静止判定**：已确认轨迹若连续多帧位移始终低于
   ``static_displacement_px=0.5``，达到 ``static_frames_required(cfg, fps)``
   后判定为静态亮点/噪声，拒绝该帧观测并结束轨迹、累计拒绝数。
   ``fps`` 已知按 ``static_seconds=0.25`` 换算（60 fps 即 15 帧），未知回退
   ``static_frames=15``。依据：权威轨迹静止段最长 7 帧（0.117 s @60 fps），
   默认阈值留出约 2 倍余量，不误伤真实蚊虫的短暂停顿。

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
    # 2026-12-15 联合标定：USB 静态空场误检 score ≤ 0.2744，MiiCam 已确认命中
    # score ≥ 0.327（短采）/ 0.521（长采）；0.30 是两者之间的可分门限。
    thr: float = 0.30
    raw_floor: float = 4.0
    headroom_min: int = 8
    # 背景噪声自适应底噪：帧间残差还须 >= noise_floor_k × 背景帧估计的时间噪声σ。
    # 依据（MiiCam 30 ms 实测，2688×1520）：时间σ≈2.6–2.9 灰度；thr=0.30 在背景
    # ≈50 时等效 raw≈23，6σ≈16–17 进一步压低低背景区域的 1 px 连通域。
    # 权威 AVI 窗口时间σ很小，6σ 低于其原始等效门限，271 观测保持一致。0 表示关闭。
    noise_floor_k: float = 6.0
    # 高噪声场景的面积下限：连通域面积还须 >= noise_area_k × σ²（取整向上）。
    # MiiCam 实测 σ≈3 → 下限≈54 px，覆盖约 95% 的 1–4 px 颗粒误检；真实亮斑
    # 面积数百至数千 px 不受影响；权威 AVI σ≈0 时退化为原 min_area=1。0 表示关闭。
    noise_area_k: float = 6.0

    # 连通域过滤
    min_area: int = 1
    max_dim: int = 64
    bg_bright_max: int = 240
    # 头部核心重定位：1.0 = 关闭（超尺寸连通域照旧丢弃）；<1.0 时对超过 max_dim
    # 的连通域以「峰值增强残差 × core_frac」为核门限在域内重新取最大核，
    # 避免细长反光杆/拖尾把框撑大后被过滤。
    core_frac: float = 1.0

    # 曝光突变保护
    exposure_guard_mean_abs: float = 6.0
    # 曝光突变后自动恢复：相邻帧平均亮度变化不超过该值视为稳帧（灰度）
    exposure_stable_mean_abs: float = 1.0
    # fps 已知时的连续稳帧时长；fps 未知回退帧数
    exposure_stable_seconds: float = 1.0
    exposure_stable_frames: int = 20

    # 跟踪
    seed_gate_px: float = 12.0
    gate_px: float = 12.0
    gate_speed_px: float = 0.5
    velocity_alpha: float = 0.5
    max_misses: int = 8
    # 目标锁定：界面目标持续取上一帧同一轨迹的观测，只有该轨迹本帧无观测时才
    # 回到「离画面中心最近」。避免多个已确认目标并存时目标框在亮核/细线间跳动。
    target_lock: bool = True

    # 帧间位移速度门控（两种口径；fps 未知时只用 px/帧口径）。
    # 依据：真实 AVI 事件 7 的 267 对相邻观测中 165 对质心位移恰为 0、最大 2.86 px/帧，
    # 故下限取 0（不删真实静止/亚像素观测），上限取 4 px/帧；60 fps 折算 240 px/s。
    min_displacement_px: float = 0.0
    max_displacement_px: float = 4.0
    min_speed_px_s: float = 0.0
    max_speed_px_s: float = 240.0

    # 多帧持续静止判定。fps 已知用 static_seconds 换算帧数，未知回退 static_frames。
    # 依据：权威轨迹相邻观测位移 <0.5 px 的最长连续静止段 7 帧（60 fps 下 0.117 s），
    # 默认 0.25 s / 15 帧留约 2 倍余量；真实蚊虫短暂停顿不会被误判。
    static_enabled: bool = True
    static_displacement_px: float = 0.5
    static_seconds: float = 0.25
    static_frames: int = 15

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
        if self.noise_floor_k < 0:
            raise ValueError("noise_floor_k 必须 >= 0")
        if self.noise_area_k < 0:
            raise ValueError("noise_area_k 必须 >= 0")
        if self.headroom_min < 0:
            raise ValueError("headroom_min 必须 >= 0")
        if self.min_area < 1:
            raise ValueError("min_area 必须 >= 1")
        if self.max_dim < 1:
            raise ValueError("max_dim 必须 >= 1")
        if not 0 <= self.bg_bright_max <= 255:
            raise ValueError("bg_bright_max 必须在 [0, 255]")
        if not 0.0 < self.core_frac <= 1.0:
            raise ValueError("core_frac 必须在 (0, 1] 内")
        if self.exposure_guard_mean_abs <= 0:
            raise ValueError("exposure_guard_mean_abs 必须 > 0")
        if self.exposure_stable_mean_abs <= 0:
            raise ValueError("exposure_stable_mean_abs 必须 > 0")
        if not math.isfinite(self.exposure_stable_seconds) or self.exposure_stable_seconds <= 0:
            raise ValueError("exposure_stable_seconds 必须为正有限数")
        if self.exposure_stable_frames < 1:
            raise ValueError("exposure_stable_frames 必须 >= 1")
        if self.seed_gate_px <= 0 or self.gate_px <= 0:
            raise ValueError("门限必须 > 0")
        if self.gate_speed_px < 0:
            raise ValueError("gate_speed_px 必须 >= 0")
        if not 0.0 <= self.velocity_alpha <= 1.0:
            raise ValueError("velocity_alpha 必须在 [0, 1]")
        if self.max_misses < 0:
            raise ValueError("max_misses 必须 >= 0")
        if self.min_displacement_px < 0:
            raise ValueError("min_displacement_px 必须 >= 0")
        if self.max_displacement_px < self.min_displacement_px:
            raise ValueError("max_displacement_px 必须 >= min_displacement_px")
        if self.min_speed_px_s < 0:
            raise ValueError("min_speed_px_s 必须 >= 0")
        if self.max_speed_px_s < self.min_speed_px_s:
            raise ValueError("max_speed_px_s 必须 >= min_speed_px_s")
        if self.static_displacement_px < 0:
            raise ValueError("static_displacement_px 必须 >= 0")
        if not math.isfinite(self.static_seconds) or self.static_seconds <= 0:
            raise ValueError("static_seconds 必须为正有限数")
        if self.static_frames < 2:
            raise ValueError("static_frames 必须 >= 2（多帧判定）")


DEFAULT_CONFIG = DetectionConfig()

#: 快速抖动小目标预设（icspring 螺丝钉等「一直在、周期性快速位移」目标）。
#: 只作为可显式选择的运行时预设，不改写全局默认：权威 AVI 与 MiiCam 仍按默认口径。
JITTER_CONFIG = replace(
    DEFAULT_CONFIG,
    thr=0.35,
    min_area=4,
    max_dim=20,
    gate_px=60.0,
    gate_speed_px=1.0,
    seed_gate_px=70.0,
    max_displacement_px=120.0,
    max_speed_px_s=1400.0,
    max_misses=16,
    target_lock=True,
)
JITTER_CONFIG.validate()

#: 抖动·优先连续预设（困在杆状/细长反光结构上的目标）：
#: 以头部核心重定位（core_frac=0.5）剥离细长拖尾、最小面积 8 px 滤掉零碎噪点、
#: 最长丢跟帧数放宽到 24。仅显式选择生效，不改写全局默认与快速抖动预设。
CONTINUITY_CONFIG = replace(
    DEFAULT_CONFIG,
    core_frac=0.5,
    min_area=8,
    max_misses=24,
)
CONTINUITY_CONFIG.validate()


def speed_gate_limits(
    cfg: DetectionConfig, fps: float | None = None
) -> tuple[float, float]:
    """返回当前口径的每帧位移门限 ``(min_px_per_frame, max_px_per_frame)``。

    - ``fps`` 已知且 > 0：按 px/s 口径换算，``1 帧 = 1/fps 秒``，
      即 ``(min_speed_px_s / fps, max_speed_px_s / fps)``。
    - ``fps`` 未知（None 或 <= 0）：回退到 px/帧口径
      ``(min_displacement_px, max_displacement_px)``。
    """
    if fps is not None and fps > 0:
        return (cfg.min_speed_px_s / fps, cfg.max_speed_px_s / fps)
    return (cfg.min_displacement_px, cfg.max_displacement_px)


def static_frames_required(cfg: DetectionConfig, fps: float | None = None) -> int:
    """持续静止判定的连续帧阈值；关闭时返回 0。

    ``fps`` 已知且为正：按秒换算并向上取整（帧率变化自动等效）；未知/非法：
    回退显式帧数 ``static_frames``。两者都不低于 2，保证「多帧」语义。
    """
    if not cfg.static_enabled:
        return 0
    if fps is not None and fps > 0:
        return max(2, math.ceil(cfg.static_seconds * fps))
    return max(2, cfg.static_frames)


def displacement_gate(
    cfg: DetectionConfig,
    dx: float,
    dy: float,
    *,
    fps: float | None = None,
    dt_frames: int = 1,
) -> bool:
    """判断一次位移是否通过速度门控（闭区间，含边界）。

    位移按 ``dt_frames`` 归一为每帧平均位移 ``hypot(dx, dy) / dt_frames``，
    再与 :func:`speed_gate_limits` 比较；低于下限（静止/噪声）或高于上限（跳变）
    返回 ``False``。
    """
    if dt_frames < 1:
        raise ValueError("dt_frames 必须 >= 1")
    step_px = math.hypot(dx, dy) / dt_frames
    lo, hi = speed_gate_limits(cfg, fps)
    return lo <= step_px <= hi


@dataclass(frozen=True)
class Background:
    """冻结中值背景及其派生常量（每帧复用，避免重复算 headroom）。"""

    image: np.ndarray  # uint8 (H, W)
    as_float: np.ndarray  # float32
    inv_headroom: np.ndarray  # float32；unsupported 像素为 0
    supported: np.ndarray  # bool
    n_frames: int
    stats_p1_p50_p99: tuple[int, int, int]
    # 背景帧时间噪声的空间中位 σ（灰度）；0 表示未估计（如旧调用方直接构造）
    noise_sigma: float = 0.0

    def info(self) -> dict[str, object]:
        return {
            "n_frames": self.n_frames,
            "stats_p1_p50_p99": list(self.stats_p1_p50_p99),
            "shape": list(self.image.shape),
            "noise_sigma": round(float(self.noise_sigma), 3),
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
        noise_sigma = _estimate_noise_sigma(
            self._stack[..., : self._count], image, row_band=row_band
        )
        background = _make_background(
            image, cfg, n_frames=self._count, noise_sigma=noise_sigma
        )
        logger.debug(
            "冻结背景就绪: n={} {} p50={} noise_sigma={:.2f}",
            self._count,
            self._shape,
            background.stats_p1_p50_p99[1],
            background.noise_sigma,
        )
        return background


def _estimate_noise_sigma(
    hwn: np.ndarray, image: np.ndarray, *, row_band: int = 16
) -> float:
    """由背景栈估计逐帧时间噪声 σ（灰度）。

    每个像素取 ``mean|frame - median|``，对全画面取中位（避免运动目标/局部亮区
    抬高估计），再按高斯关系 ``σ = sqrt(pi/2) * E|X - μ|`` 换算。
    """
    height, width, _n = hwn.shape
    image16 = image.astype(np.int16)
    dev = np.empty((height, width), dtype=np.float32)
    for y0 in range(0, height, row_band):
        y1 = min(height, y0 + row_band)
        band = hwn[y0:y1].astype(np.int16)
        band -= image16[y0:y1, :, None]
        np.abs(band, out=band)
        dev[y0:y1] = band.mean(axis=-1, dtype=np.float32)
    return float(np.median(dev)) * 1.2533141373155


def _make_background(
    image: np.ndarray,
    cfg: DetectionConfig,
    *,
    n_frames: int,
    noise_sigma: float = 0.0,
) -> Background:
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
        noise_sigma=noise_sigma,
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


def sampled_mean_brightness(frame: np.ndarray, stride: int = EXPOSURE_SAMPLE_STRIDE) -> float:
    """抽样整帧平均亮度（用于曝光突变后的稳帧判定）。"""
    return float(frame[::stride, ::stride].mean(dtype=np.float64))


def detect(
    frame: np.ndarray,
    bg: Background,
    cfg: DetectionConfig = DEFAULT_CONFIG,
) -> list[Detection]:
    """单帧双门限分割 + 8 连通域 + 面积/尺寸/亮背景过滤。"""
    raw, enhanced = residual_maps(frame, bg, cfg)
    raw_floor = float(cfg.raw_floor)
    if cfg.noise_floor_k > 0 and bg.noise_sigma > 0:
        raw_floor = max(raw_floor, float(cfg.noise_floor_k) * bg.noise_sigma)
    mask = (enhanced >= cfg.thr) & (raw >= raw_floor)
    if not bool(mask.any()):
        return []
    n_labels, labels, cc_stats, _centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
    )
    min_area = int(cfg.min_area)
    if cfg.noise_area_k > 0 and bg.noise_sigma > 0:
        min_area = max(
            min_area, math.ceil(float(cfg.noise_area_k) * bg.noise_sigma**2)
        )
    detections: list[Detection] = []
    for label in range(1, n_labels):
        x, y, w, h, area = (int(v) for v in cc_stats[label])
        if area < min_area:
            continue
        if w > cfg.max_dim or h > cfg.max_dim:
            if cfg.core_frac >= 1.0:
                continue
            core = _relocate_core(
                labels, enhanced, label, (x, y, w, h), bg, cfg, min_area
            )
            if core is not None:
                detections.append(core)
            continue
        detection = _component_detection(
            labels, enhanced, label, (x, y, w, h), area, bg, cfg
        )
        if detection is not None:
            detections.append(detection)
    return detections


def _component_detection(
    labels: np.ndarray,
    enhanced: np.ndarray,
    label: int,
    bbox: tuple[int, int, int, int],
    area: int,
    bg: Background,
    cfg: DetectionConfig,
) -> Detection | None:
    """按原口径（亮背景过滤 + Gamma 增强加权质心）把一个连通域转成检测。"""
    x, y, w, h = bbox
    bg_patch = bg.image[y : y + h, x : x + w]
    if int(bg_patch.max()) >= cfg.bg_bright_max:
        return None
    if int(np.median(bg_patch)) >= cfg.bg_bright_max:
        return None
    comp = labels[y : y + h, x : x + w] == label
    ys, xs = np.nonzero(comp)
    weights = enhanced[y : y + h, x : x + w][comp]
    weight_sum = float(weights.sum())
    if weight_sum <= 0.0:
        return None
    cx = x + float((xs * weights).sum() / weight_sum)
    cy = y + float((ys * weights).sum() / weight_sum)
    return Detection(
        cx=round(cx, 3),
        cy=round(cy, 3),
        bbox_x=x,
        bbox_y=y,
        bbox_w=w,
        bbox_h=h,
        area=area,
        score=round(float(weights.max()), 4),
    )


def _relocate_core(
    labels: np.ndarray,
    enhanced: np.ndarray,
    label: int,
    bbox: tuple[int, int, int, int],
    bg: Background,
    cfg: DetectionConfig,
    min_area: int,
) -> Detection | None:
    """超尺寸连通域的头部核心重定位（``core_frac < 1`` 时启用）。

    在该连通域内部以「该域增强峰值 × core_frac」为核门限取 8 连通核，
    过滤面积/边长/亮背景后返回面积最大的核；无可接受核时返回 ``None``。
    """
    x, y, w, h = bbox
    region_enh = enhanced[y : y + h, x : x + w]
    comp = labels[y : y + h, x : x + w] == label
    comp_weights = region_enh[comp]
    if comp_weights.size == 0:
        return None
    peak = float(comp_weights.max())
    core_mask = np.zeros_like(comp)
    core_mask[comp] = comp_weights >= cfg.core_frac * peak
    if not bool(core_mask.any()):
        return None
    n_cores, core_labels, core_stats, _ = cv2.connectedComponentsWithStats(
        core_mask.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
    )
    best: Detection | None = None
    for core_label in range(1, n_cores):
        cx0, cy0, cw, ch, ca = (int(v) for v in core_stats[core_label])
        if ca < min_area or cw > cfg.max_dim or ch > cfg.max_dim:
            continue
        gx, gy = x + cx0, y + cy0
        bg_patch = bg.image[gy : gy + ch, gx : gx + cw]
        if int(bg_patch.max()) >= cfg.bg_bright_max:
            continue
        if int(np.median(bg_patch)) >= cfg.bg_bright_max:
            continue
        sub = core_labels[cy0 : cy0 + ch, cx0 : cx0 + cw] == core_label
        sub_enh = region_enh[cy0 : cy0 + ch, cx0 : cx0 + cw]
        ys, xs = np.nonzero(sub)
        weights = sub_enh[sub]
        weight_sum = float(weights.sum())
        if weight_sum <= 0.0:
            continue
        cx = gx + float((xs * weights).sum() / weight_sum)
        cy = gy + float((ys * weights).sum() / weight_sum)
        detection = Detection(
            cx=round(cx, 3),
            cy=round(cy, 3),
            bbox_x=gx,
            bbox_y=gy,
            bbox_w=cw,
            bbox_h=ch,
            area=ca,
            score=round(float(weights.max()), 4),
        )
        if best is None or detection.area > best.area:
            best = detection
    return best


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
    static_run_frames: int = 0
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
        self._gate_rejections = 0
        self._static_rejections = 0
        self._static_track_ends = 0

    @property
    def gate_rejections(self) -> int:
        """因帧间位移超出速度门限被拒绝的配对数（累计，reset 清零）。"""
        return self._gate_rejections

    @property
    def active_track_count(self) -> int:
        return len(self._active)

    @property
    def static_rejections(self) -> int:
        """因持续静止被拒绝的观测帧数（累计，reset 清零）。"""
        return self._static_rejections

    @property
    def static_track_ends(self) -> int:
        """因持续静止被结束的轨迹数（累计，reset 清零）。"""
        return self._static_track_ends

    def reset(self) -> None:
        self._active.clear()
        self._tentatives.clear()
        self._next_id = 1
        self._finished_ids = 0
        self._gate_rejections = 0
        self._static_rejections = 0
        self._static_track_ends = 0

    def step(
        self,
        frame_index: int,
        detections: Sequence[Detection],
        fps: float | None = None,
    ) -> list[Observation]:
        """推进一帧，返回本帧由**真实检测**产生的观测（已确认轨迹 + 新确认）。

        ``fps`` 给定时帧间位移门控按 px/s 口径换算成 px/帧；未知时回退 px/帧口径。
        """
        cfg = self._cfg
        required_static = static_frames_required(cfg, fps)
        emitted: list[Observation] = []
        matched_tracks: set[int] = set()
        static_ended: set[int] = set()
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
        matched: list[tuple[int, int, int]] = []  # (kind, target_idx, det_idx)
        for _dist, kind, ti, di in candidates:
            if di in used_det or (kind, ti) in used_target:
                continue
            used_det.add(di)
            used_target.add((kind, ti))
            matched.append((kind, ti, di))

        # 帧间位移门控：贪心配对之后、确认/续轨之前过滤。被拒绝的配对不归还检测
        # （di 已记入 used_det），因此既不会确认/续轨，也不会重新生成 tentative。
        for kind, ti, di in matched:
            det = detections[di]
            if kind == 1:
                track = self._active[ti]
                dt = frame_index - track.last_frame
                dx = det.cx - track.last_cx
                dy = det.cy - track.last_cy
            else:
                tent = self._tentatives[ti]
                dt = frame_index - tent.first_frame
                dx = det.cx - tent.det.cx
                dy = det.cy - tent.det.cy
            if dt < 1 or not displacement_gate(cfg, dx, dy, fps=fps, dt_frames=dt):
                self._gate_rejections += 1
                continue
            if kind == 1:
                if required_static and math.hypot(dx, dy) < cfg.static_displacement_px:
                    # 缺帧打断连续性：只在当前帧重新起算，避免把不确定间隔算作静止。
                    run = track.static_run_frames + 1 if dt == 1 else 1
                    if run >= required_static:
                        self._static_rejections += 1
                        static_ended.add(ti)
                        continue
                    track.static_run_frames = run
                else:
                    track.static_run_frames = 0
                matched_tracks.add(ti)
                self._advance(track, frame_index, det, emitted)
            else:
                matched_tentatives.append((ti, di))

        for ti, di in matched_tentatives:
            tent = self._tentatives[ti]
            det = detections[di]
            seed_run = (
                1
                if required_static
                and math.hypot(det.cx - tent.det.cx, det.cy - tent.det.cy)
                < cfg.static_displacement_px
                else 0
            )
            self._confirm(tent, frame_index, det, emitted, static_run=seed_run)

        # 未确认的 tentative 一律过期：只允许在紧邻下一帧确认一次。
        self._tentatives = []
        for di, det in enumerate(detections):
            if di not in used_det:
                self._tentatives.append(_Tentative(first_frame=frame_index, det=det))

        alive: list[_TrackState] = []
        for ti, track in enumerate(self._active):
            if ti in static_ended:
                self._static_track_ends += 1
                self._finished_ids += 1
                continue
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
        *,
        static_run: int = 0,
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
                static_run_frames=static_run,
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
        self._exposure_guard_frames = 0
        self._exposure_stable_frames = 0
        self._exposure_recovery_ready = False
        self._exposure_last_mean: float | None = None
        self._last_target_id: int | None = None

    @property
    def exposure_guard_active(self) -> bool:
        return self._exposure_guard_frames > 0

    @property
    def exposure_stable_frames(self) -> int:
        return self._exposure_stable_frames

    @property
    def exposure_recovery_ready(self) -> bool:
        """曝光突变后连续稳帧已达阈值，调用方应重建冻结背景并继续检测。"""
        return self._exposure_recovery_ready

    def _select_target(
        self, current: Sequence[Observation], center: tuple[float, float]
    ) -> Observation | None:
        """选目标：默认锁定上一帧轨迹；该轨迹缺席时回退最近中心。"""
        chosen = select_sticky(
            current, center, self._last_target_id, self._cfg.target_lock
        )
        self._last_target_id = None if chosen is None else chosen.track_id
        return chosen

    def _exposure_stable_required(self, fps: float | None) -> int:
        if fps is not None and math.isfinite(fps) and fps > 0:
            return max(1, int(round(self._cfg.exposure_stable_seconds * fps)))
        return max(1, int(self._cfg.exposure_stable_frames))

    @property
    def config(self) -> DetectionConfig:
        return self._cfg

    @property
    def background(self) -> Background | None:
        return self._background

    @property
    def gate_rejections(self) -> int:
        return self._tracker.gate_rejections

    @property
    def static_rejections(self) -> int:
        return self._tracker.static_rejections

    @property
    def static_track_ends(self) -> int:
        return self._tracker.static_track_ends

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
        self._exposure_guard_frames = 0
        self._exposure_stable_frames = 0
        self._exposure_recovery_ready = False
        self._exposure_last_mean = None
        self._last_target_id = None
        return self._background

    def reset_tracking(self) -> None:
        self._tracker.reset()

    def analyze(
        self, frame: np.ndarray, frame_index: int, fps: float | None = None
    ) -> FrameAnalysis:
        """分析一帧；``fps`` 可选，传给跟踪器的帧间位移速度门控。

        帧率未知时回退 px/帧门限，行为与旧调用兼容。
        """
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

        mean_now = sampled_mean_brightness(frame)
        previous_mean = self._exposure_last_mean
        self._exposure_last_mean = mean_now
        mean_step = (
            abs(mean_now - previous_mean) if previous_mean is not None else float("inf")
        )
        mean_abs = exposure_mean_abs(frame, bg)
        if mean_abs > cfg.exposure_guard_mean_abs:
            # 跳变帧产生任何检测前先判无效；连续稳帧达到阈值后通知宿主重建背景。
            self._exposure_guard_frames += 1
            if mean_step <= cfg.exposure_stable_mean_abs:
                self._exposure_stable_frames += 1
            else:
                self._exposure_stable_frames = 0
            required = self._exposure_stable_required(fps)
            if self._exposure_stable_frames >= required:
                self._exposure_recovery_ready = True
            self._tracker.step(frame_index, [], fps=fps)
            reason = (
                f"曝光突变（mean|I-B|={mean_abs:.2f} > {cfg.exposure_guard_mean_abs}）"
            )
            if self._exposure_recovery_ready:
                reason += (
                    f"·画面已稳定 {self._exposure_stable_frames}/{required} 帧，重建背景"
                )
            else:
                reason += f"·稳帧 {self._exposure_stable_frames}/{required}（Δ均值={mean_step:.2f}）"
            return FrameAnalysis(
                frame_index=frame_index,
                valid=False,
                invalid_reason=reason,
                detections=(),
                confirmed=(),
                target=None,
                center=center,
                delta=None,
            )

        # 曝光跳变若自行回到旧背景，直接恢复检测，不留存稳帧恢复状态。
        self._exposure_guard_frames = 0
        self._exposure_stable_frames = 0
        self._exposure_recovery_ready = False

        detections = detect(frame, bg, cfg)
        observations = self._tracker.step(frame_index, detections, fps=fps)
        # target/Δ 只取**本帧确认**的观测：确认帧的 emitted 还含上一帧种子观测，
        # 不能把它当成本帧目标（否则右侧读数与画面不同步）。
        current = tuple(obs for obs in observations if obs.frame_index == frame_index)
        target = self._select_target(current, center)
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
        self._last_target_id = None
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


def select_sticky(
    observations: Sequence[Observation],
    center: tuple[float, float],
    preferred_id: int | None,
    enabled: bool = True,
) -> Observation | None:
    """优先沿用 ``preferred_id`` 对应的观测，缺席时回退离中心最近的目标。

    仅改变界面选目标口径，不改变检测/确认与轨迹生命周期，因此不影响离线权威口径。
    """
    if enabled and preferred_id is not None:
        for obs in observations:
            if obs.track_id == preferred_id:
                return obs
    return select_nearest(observations, center)


def with_bg_frames(cfg: DetectionConfig, bg_frames: int) -> DetectionConfig:
    """返回只改预卷帧数的配置副本（界面「重建背景帧数」用）。

    预卷数低于默认最少帧数时，把 ``bg_min_frames`` 一并下调到该值：
    用户显式要求 N 帧预卷时，不应被默认 20 帧下限挡住（默认仍是 360/20）。
    """
    frames = max(1, int(bg_frames))
    return replace(cfg, bg_frames=frames, bg_min_frames=min(cfg.bg_min_frames, frames))


__all__ = [
    "DEFAULT_CONFIG",
    "JITTER_CONFIG",
    "CONTINUITY_CONFIG",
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
    "displacement_gate",
    "exposure_mean_abs",
    "median_uint8",
    "residual_maps",
    "select_nearest",
    "select_sticky",
    "speed_gate_limits",
    "with_bg_frames",
]
