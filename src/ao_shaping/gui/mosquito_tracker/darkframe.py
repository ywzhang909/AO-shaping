"""多曝光静默背景暗场标定（mosquito_tracker 专用）。

与 beam quality 那条链的 ``DarkFrame``（``gui/slm/ccd_live.py``，单一曝光档的中值帧 +
时间 σ）**保持同一数据结构与落盘口径**，但扩展为**多曝光档**：静默背景采集阶段顺带在
N 个曝光下各采若干帧，据此同时拿到

* 每档的逐像素中值暗场帧与帧间时间 σ（固定噪声底）；
* 暗电流随曝光增长的**线性趋势** ``dark(exposure) = offset + rate × t``，
  使任意工作曝光下的暗场可以**预测**，而不是只能在标定曝光上扣。

为什么单独一个模块而不并进 beam quality 的暗场
-----------------------------------------------
* 那边是 streamlit 页面（``st.*`` 交互），本模块要在 Qt 采集线程里同步跑，不能依赖
  ``streamlit``；
* 本模块只面向 :class:`FrameSource`（``read()`` / ``set_exposure_ms()`` /
  ``exposure_ms()`` 三件套），不需要相机句柄。

纯计算部分（拟合、预测、扣暗、存取）与采集分离，测试用假来源驱动，不碰真相机。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from loguru import logger

from ao_shaping.utils.io import paths

__all__ = [
    "DARK_DEFAULT_FRAMES",
    "DARK_DEFAULT_K",
    "DARK_LEVELS_MIN",
    "DEFAULT_DARK_EXPOSURES_MS",
    "ChunkedDarkAcquirer",
    "DarkFit",
    "MultiExpDarkCalibration",
    "acquire_multi_exposure_dark",
    "dark_calibration_dir",
    "fit_dark_vs_exposure",
    "load_multi_exposure_dark",
    "multi_exposure_dark_path",
    "predict_dark_frame",
    "save_multi_exposure_dark",
    "subtract_dark",
]

#: 每个曝光档默认采集的帧数（中值抗热像素；与 beam quality 的 16 帧同量级但取更小值，
#: 因为这里要跑 N 个档，总时长必须控制在背景采集可接受的范围内）。
DARK_DEFAULT_FRAMES = 8
#: 固定噪声门限的默认倍数：门限 = ``k × σ_median``（与 beam quality 的口径一致）。
DARK_DEFAULT_K = 5.0
#: 默认曝光档（ms）。短到长覆盖读出噪声底到暗电流可见的区间；
#: 实际采集会按设备量程夹取（见 :func:`acquire_multi_exposure_dark`）。
DEFAULT_DARK_EXPOSURES_MS: tuple[float, ...] = (0.5, 1.0, 5.0, 20.0)

#: 拟合暗电流线性趋势 ``dark(t) = offset + rate × t`` 所需的最少曝光档数：
#: 单档无法同时分辨 offset 与 rate，:func:`fit_dark_vs_exposure` 当场抛错。
DARK_LEVELS_MIN = 2


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DarkFit:
    """暗场随曝光线性拟合结果 ``dark(t) = offset + rate × t``（t 单位 ms）。

    ``residual_rms`` 是整幅像素空间上的均方根残差（counts）；``level_errors`` 是
    每档整幅均值相对拟合值的绝对误差（counts），供界面逐档核对。
    """

    offset: float
    rate: float
    residual_rms: float
    level_errors: tuple[float, ...]
    exposures_ms: tuple[float, ...]
    measured_means: tuple[float, ...]

    def predict_mean(self, exposure_ms: float) -> float:
        """该曝光下的整幅暗场均值预测（counts）。"""
        return float(self.offset) + float(self.rate) * float(exposure_ms)

    def as_dict(self) -> dict[str, object]:
        return {
            "offset": float(self.offset),
            "rate": float(self.rate),
            "residual_rms": float(self.residual_rms),
            "level_errors": [float(x) for x in self.level_errors],
            "exposures_ms": [float(x) for x in self.exposures_ms],
            "measured_means": [float(x) for x in self.measured_means],
        }


class ChunkedDarkAcquirer:
    """可分段推进的多曝光暗场采集（每步只占采集线程一个短窗口）。

    :func:`acquire_multi_exposure_dark` 会一次性采完全部档位，占住调用线程
    整个采集期。GUI 采集线程里必须把这段时间切成短步，否则预览投递被阻塞。
    本类把同一套采集 / 拟合 / 恢复曝光逻辑拆成 :meth:`step`：

    - 进入时记录原曝光，切到第一档；
    - 每次 :meth:`step` 最多读 ``chunk_frames`` 帧（可少），把本档有效帧攒进栈；
    - 本档攒够 ``frames_per_level`` 帧即算均值 / 标准差并切下一档；
    - 所有档采完后 :meth:`finish` 复用 :func:`fit_dark_vs_exposure` 拟合并
      恢复原曝光，返回 :class:`MultiExpDarkCalibration`。

    与一次性版本共享同一套档位顺序、settle 丢帧、尺寸一致性与拟合口径，
    不引入第二套判定。
    """

    def __init__(
        self,
        source: object,
        exposures_ms: Sequence[float] = DEFAULT_DARK_EXPOSURES_MS,
        frames_per_level: int = DARK_DEFAULT_FRAMES,
        *,
        settle_frames: int = 2,
        chunk_frames: int = 2,
        progress: Callable[[int, int], None] | None = None,
        on_level: Callable[[int, int, float], None] | None = None,
    ) -> None:
        if frames_per_level < 2:
            raise ValueError(f"每档暗场至少 2 帧，收到 {frames_per_level}")
        if not exposures_ms:
            raise ValueError("至少需要一个曝光档")
        setter = getattr(source, "set_exposure_ms", None)
        if not callable(setter):
            raise ValueError(
                f"来源 {type(source).__name__} 不支持运行时改曝光，无法做多曝光暗场标定"
            )
        self._source = source
        self._setter = setter
        self._exposures = tuple(float(x) for x in exposures_ms)
        self._frames_per_level = int(frames_per_level)
        self._settle_frames = max(0, int(settle_frames))
        self._chunk = max(1, int(chunk_frames))
        self._progress = progress
        self._on_level = on_level
        self._previous = getattr(source, "exposure_ms", lambda: None)()
        self._level_ms: list[float] = []
        self._means: list[np.ndarray] = []
        self._sigmas: list[np.ndarray] = []
        self._stack: list[np.ndarray] = []
        self._index = 0
        self._settle_left = 0
        self._done = 0
        self._total = len(self._exposures) * self._frames_per_level
        self._finished = False
        self._enter_level()

    def _enter_level(self) -> None:
        requested = self._exposures[self._index]
        applied = float(self._setter(float(requested)))
        exposure_now = getattr(self._source, "exposure_ms", lambda: None)()
        self._applied = applied
        self._effective = float(exposure_now if exposure_now is not None else applied)
        self._settle_left = self._settle_frames
        self._stack = []
        if self._on_level is not None:
            self._on_level(self._index + 1, len(self._exposures), self._effective)

    @property
    def exposure_ms(self) -> float:
        """当前档的生效曝光（设备回读优先）。"""
        return self._effective

    @property
    def done(self) -> int:
        return self._done

    @property
    def total(self) -> int:
        return self._total

    @property
    def finished(self) -> bool:
        return self._finished

    def step(self) -> bool:
        """推进一小步；返回是否已采完全部档位（仍需 :meth:`finish` 收尾）。"""
        if self._finished:
            return True
        budget = self._chunk
        read = self._source.read
        while budget > 0 and self._index < len(self._exposures):
            if self._settle_left > 0:
                self._settle_left -= 1
                budget -= 1
                read()
                continue
            frame = read()
            budget -= 1
            if frame is None:
                continue
            self._stack.append(_as_gray_float(frame))
            self._done += 1
            if self._progress is not None:
                self._progress(self._done, self._total)
            if len(self._stack) >= self._frames_per_level:
                self._close_level()
        return self._index >= len(self._exposures)

    def _close_level(self) -> None:
        if len(self._stack) < 2:
            raise RuntimeError(
                f"曝光 {self._applied:g} ms 档采到的有效帧不足（{len(self._stack)}），"
                "无法建暗场 —— 检查镜头盖住与曝光是否过大"
            )
        arrs = np.stack(self._stack)
        shape = arrs.shape[1:]
        if self._means and tuple(shape) != tuple(self._means[0].shape):
            raise ValueError(
                f"暗场尺寸变化 {tuple(self._means[0].shape)} -> {tuple(shape)}，"
                "暗场不能跨尺寸使用"
            )
        mean_frame = np.median(arrs, axis=0)
        sigma = arrs.std(axis=0, ddof=1)
        self._level_ms.append(self._effective)
        self._means.append(mean_frame)
        self._sigmas.append(sigma)
        logger.info(
            "暗场档 {} ms: 请求 {} ms 生效 {} ms，{} 帧，整幅均值 {:.4g} counts",
            self._level_ms[-1],
            self._exposures[self._index],
            self._applied,
            arrs.shape[0],
            float(mean_frame.mean()),
        )
        self._index += 1
        self._stack = []
        if self._index < len(self._exposures):
            self._enter_level()

    def finish(self) -> MultiExpDarkCalibration:
        """拟合暗场-曝光关系并恢复进入前的曝光，返回标定产物。"""
        if self._index < len(self._exposures):
            raise RuntimeError("暗场各档未采满，不能收尾")
        self._finished = True
        if self._previous is not None:
            try:
                float(self._setter(float(self._previous)))
            except Exception as exc:  # 宽捕获：恢复失败只记日志
                logger.warning(
                    "暗场标定后恢复原曝光 {} ms 失败: {}", self._previous, exc
                )
        return self._build()

    def close(self) -> None:
        """放弃采集（异常路径）：仍恢复原曝光，不产出标定。"""
        if self._finished:
            return
        self._finished = True
        if self._previous is not None:
            try:
                float(self._setter(float(self._previous)))
            except Exception as exc:  # 宽捕获：恢复失败只记日志
                logger.warning("暗场标定中断后恢复原曝光 {} ms 失败: {}", self._previous, exc)

    def _build(self) -> MultiExpDarkCalibration:
        means = [float(frame.mean()) for frame in self._means]
        fit = fit_dark_vs_exposure(self._level_ms, means)
        levels = tuple(zip(self._level_ms, self._means, self._sigmas))
        serial = ""
        camera = getattr(self._source, "_camera", None)  # 只用于标注序列号
        if camera is not None:
            serial = str(getattr(camera, "serial_number", "") or "")
        return MultiExpDarkCalibration(
            levels=levels,
            n_frames_per_level=self._frames_per_level,
            fit=fit,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            serial=serial,
            shape=tuple(int(x) for x in self._means[0].shape),
        )


@dataclass(frozen=True)
class MultiExpDarkCalibration:
    """一次多曝光暗场标定的结果与参数（纯数据，可序列化）。

    ``levels`` 按曝光升序排列，每项为 ``(曝光真值 ms, 中值暗场帧, 时间 σ 图)``；
    帧与图尺寸必须全档一致（尺寸变化时 :func:`acquire_multi_exposure_dark` 直接抛错，
    与 beam quality 一致 —— 暗场不能跨尺寸使用）。
    """

    levels: tuple[tuple[float, np.ndarray, np.ndarray], ...]
    n_frames_per_level: int
    fit: DarkFit
    timestamp: str
    cam_type: str = ""
    cam_id: int = 0
    serial: str = ""
    shape: tuple[int, int] | None = None

    @property
    def exposure_ms(self) -> tuple[float, ...]:
        return tuple(level[0] for level in self.levels)

    @property
    def shape_check(self) -> tuple[int, int]:
        if self.shape:
            return tuple(int(x) for x in self.shape)  # type: ignore[return-value]
        return tuple(int(x) for x in self.levels[0][1].shape)

    def predict_frame(self, exposure_ms: float) -> np.ndarray:
        """预测该曝光下的整幅暗场帧（相邻两档中值帧线性插值，端点外夹取）。"""
        return predict_dark_frame(self, exposure_ms)

    def predict_mean(self, exposure_ms: float) -> float:
        """该曝光下的整幅暗场均值预测（counts），走线性拟合而不是逐像素插值。"""
        return self.fit.predict_mean(exposure_ms)

    def noise_threshold(self, exposure_ms: float, k: float = DARK_DEFAULT_K) -> float:
        """该曝光下的固定噪声门限 ``k × σ_median``（取就近档的 σ 图）。"""
        sigma = self.nearest_sigma(exposure_ms)
        return float(k * float(np.median(np.asarray(sigma))))

    def nearest_sigma(self, exposure_ms: float) -> np.ndarray:
        return self.nearest_level(exposure_ms)[2]

    def nearest_level(self, exposure_ms: float) -> tuple[float, np.ndarray, np.ndarray]:
        """取曝光最接近的一档 ``(曝光, 中值帧, σ 图)``。"""
        target = float(exposure_ms)
        return min(self.levels, key=lambda level: abs(float(level[0]) - target))

    def as_dict(self) -> dict[str, object]:
        return {
            "n_levels": len(self.levels),
            "exposures_ms": list(self.exposure_ms),
            "n_frames_per_level": int(self.n_frames_per_level),
            "fit": self.fit.as_dict(),
            "shape": list(self.shape_check),
            "timestamp": self.timestamp,
            "cam_type": self.cam_type,
            "cam_id": int(self.cam_id),
            "serial": self.serial,
            "default_k": DARK_DEFAULT_K,
            "level_means": [
                float(np.mean(level[1])) for level in self.levels
            ],
            "level_sigma_median": [
                float(np.median(level[2])) for level in self.levels
            ],
        }


# ---------------------------------------------------------------------------
# 拟合 / 预测 / 扣暗（纯计算，离线可测）
# ---------------------------------------------------------------------------


def fit_dark_vs_exposure(
    exposures_ms: Sequence[float],
    means: Sequence[float],
) -> DarkFit:
    """把每档整幅暗场均值拟合成 ``dark(t) = offset + rate × t``。

    至少 2 个曝光档（单档无法分辨 offset 与 rate，抛 ``ValueError``）。
    ``rate`` 允许为负（例如传感器在长曝光下的读出噪声饱和/压缩），但不做符号钳制——
    实测趋势由数据决定。
    """
    if len(exposures_ms) != len(means):
        raise ValueError(f"曝光档与均值个数不一致: {len(exposures_ms)} vs {len(means)}")
    if len(exposures_ms) < DARK_LEVELS_MIN:
        raise ValueError(
            f"线性拟合至少需要 {DARK_LEVELS_MIN} 个曝光档，收到 {len(exposures_ms)}"
        )
    xs = np.asarray(exposures_ms, dtype=np.float64)
    ys = np.asarray(means, dtype=np.float64)
    if not np.all(np.isfinite(xs)) or not np.all(np.isfinite(ys)):
        raise ValueError("曝光与暗场均值必须全部有限")
    if np.any(xs <= 0):
        raise ValueError(f"曝光必须为正: {list(xs)}")
    coefficients = np.polyfit(xs, ys, 1)
    rate = float(coefficients[0])
    offset = float(coefficients[1])
    predicted = offset + rate * xs
    errors = tuple(float(abs(p - y)) for p, y in zip(predicted, ys))
    residual_rms = float(np.sqrt(np.mean((predicted - ys) ** 2)))
    return DarkFit(
        offset=offset,
        rate=rate,
        residual_rms=residual_rms,
        level_errors=errors,
        exposures_ms=tuple(float(x) for x in xs),
        measured_means=tuple(float(y) for y in ys),
    )


def predict_dark_frame(dark: MultiExpDarkCalibration, exposure_ms: float) -> np.ndarray:
    """按曝光线性插值相邻两档的中值暗场帧；落在档位区间外时夹到最近端档。

    不直接用线性拟合去「放大」某一档的帧 —— 暗场帧含固定的空间底纹（hot pixel、
    传感器暗噪声版图），逐像素插值才保留结构；线性拟合只用于整幅均值的预测与
    跨曝光的单调性核对。
    """
    if not dark.levels:
        raise ValueError("暗场标定没有档位")
    target = float(exposure_ms)
    levels = sorted(dark.levels, key=lambda level: float(level[0]))
    if target <= float(levels[0][0]):
        return levels[0][1].copy()
    if target >= float(levels[-1][0]):
        return levels[-1][1].copy()
    for lo, hi in zip(levels, levels[1:]):
        lo_ms, hi_ms = float(lo[0]), float(hi[0])
        if lo_ms <= target <= hi_ms:
            span = hi_ms - lo_ms
            weight = 0.0 if span <= 0 else (target - lo_ms) / span
            return (1.0 - weight) * np.asarray(lo[1], dtype=np.float64) + weight * np.asarray(
                hi[1], dtype=np.float64
            )
    return levels[-1][1].copy()  # pragma: no cover - 上面已穷尽分支


def subtract_dark(
    frame: np.ndarray,
    dark: MultiExpDarkCalibration,
    exposure_ms: float,
    *,
    threshold: float = 0.0,
) -> tuple[np.ndarray, float]:
    """当前帧扣掉该曝光下的预测暗场，并按固定噪声门限置零。

    返回 ``(处理后帧 float64, 信号像素占比)`` —— 与 beam quality 的
    ``apply_threshold`` 同口径，占比供界面标注「本帧有多少像素真的带信号」。
    尺寸与暗场不一致直接抛 ``ValueError``（不静默裁剪或广播）。
    """
    arr = np.asarray(frame)
    if arr.ndim == 3:
        arr = arr[..., 0]
    shape = dark.shape_check
    if tuple(arr.shape) != shape:
        raise ValueError(
            f"当前帧尺寸 {tuple(arr.shape)} 与暗场 {shape} 不一致，请重新标定暗场"
        )
    work = np.array(arr, dtype=np.float64, copy=True)
    work -= predict_dark_frame(dark, exposure_ms)
    np.maximum(work - float(threshold), 0.0, out=work)
    total = int(work.size) or 1
    return work, float(np.count_nonzero(work)) / float(total)


# ---------------------------------------------------------------------------
# 采集
# ---------------------------------------------------------------------------


def _as_gray_float(frame: np.ndarray) -> np.ndarray:
    """任意一帧压缩成 2D 浮点（多通道取首通道），与 beam quality 的口径一致。"""
    arr = np.asarray(frame)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.float64, copy=False)


def acquire_multi_exposure_dark(
    source: object,
    exposures_ms: Sequence[float] = DEFAULT_DARK_EXPOSURES_MS,
    frames_per_level: int = DARK_DEFAULT_FRAMES,
    *,
    settle_frames: int = 2,
    progress: Callable[[int, int], None] | None = None,
    on_level: Callable[[int, int, float], None] | None = None,
) -> MultiExpDarkCalibration:
    """盖住镜头（静默背景）时，在 ``exposures_ms`` 各档连采若干帧建暗场。

    ``source`` 需实现 :class:`ao_shaping.gui.mosquito_tracker.sources.FrameSource` 的
    ``read()`` / ``exposure_ms()`` 与运行时改曝光的 ``set_exposure_ms()``（真实相机来源
    才有后者；仿真来源没有暗电流，不应标定）。改曝光前后各丢 ``settle_frames`` 帧 ——
    大恒 / 通用 UVC 的曝光写在取流进行中会残留 1~2 帧旧曝光画面（见 ccd 已知坑），
    MiiCam 走 Stop→设置→重启拉流虽无此问题，但统一丢弃无害。

    返回时恢复进入前的曝光，调用方的工作点不变。进度回调每采一帧 ``(已采, 总数)``；
    ``on_level`` 每进入一个曝光档回调 ``(档序从 1 起, 档总数, 生效曝光 ms)``，
    供上层把「第几档/共几档」写进进度文案（逐帧回调只给帧计数）。
    """
    if frames_per_level < 2:
        raise ValueError(f"每档暗场至少 2 帧，收到 {frames_per_level}")
    if not exposures_ms:
        raise ValueError("至少需要一个曝光档")
    setter = getattr(source, "set_exposure_ms", None)
    if not callable(setter):
        raise ValueError(
            f"来源 {type(source).__name__} 不支持运行时改曝光，无法做多曝光暗场标定"
        )
    acquirer = ChunkedDarkAcquirer(
        source,
        exposures_ms,
        frames_per_level,
        settle_frames=settle_frames,
        chunk_frames=max(1, len(exposures_ms) * frames_per_level),
        progress=progress,
        on_level=on_level,
    )
    try:
        while not acquirer.step():
            pass
    except Exception:
        acquirer.close()
        raise
    return acquirer.finish()


# ---------------------------------------------------------------------------
# 落盘 / 读回（与 beam quality 的 ``save_dark_frame`` 同口径：npz + 可读 meta json）
# ---------------------------------------------------------------------------


def _camera_tag(cam_type: str, cam_id: int) -> str:
    """目录名里的相机标识：``<cam_type>_<cam_id>``，与 ``ccd_live.dark_frame_path`` 同口径。

    只做最小净化（空白折叠成 ``-``、路径分隔符与 ``..`` 去掉），相机类型本就是
    短标识符；返回空标识时退化为 ``unknown``，避免目录名出现连续下划线。
    """
    raw = str(cam_type or "").strip()
    cleaned = "".join(
        "-" if ch.isspace() else ch for ch in raw if ch not in '/\\:'
    ).replace("..", "")
    return f"{cleaned or 'unknown'}_{int(cam_id)}"


def dark_calibration_dir(cam_type: str = "miicam", cam_id: int = 0, stamp: str | None = None) -> Path:
    """多曝光暗场标定产物目录：``<数据目录>/debug/darkframe_multiexp_<cam>_<id>_<YYYYMMDD>/``。

    物理设备产物必须落 ``data/debug``；同类同号相机同日重复标定就地覆盖，历史按天保留。
    ``cam_type``/``cam_id`` 必须进目录名：同日不同相机（或同型号不同编号）若共用
    目录会互相覆盖，后一次标定会把前一台的暗场静默换成另一台的。
    """
    date = stamp or datetime.now().strftime("%Y%m%d")
    tag = _camera_tag(cam_type, cam_id)
    return paths.data_subdir(
        "debug", f"darkframe_multiexp_{tag}_{date}"
    )


def multi_exposure_dark_path(cam_type: str = "miicam", cam_id: int = 0, stamp: str | None = None) -> Path:
    return dark_calibration_dir(cam_type, cam_id, stamp) / "dark_multiexp.npz"


def save_multi_exposure_dark(dark: MultiExpDarkCalibration, path: Path) -> Path:
    """写单个 ``.npz``（每档曝光/中值帧/σ + 拟合系数）并附人类可读 meta json。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exposures = np.asarray(dark.exposure_ms, dtype=np.float64)
    means = np.stack([level[1] for level in dark.levels]).astype(np.float32, copy=False)
    sigmas = np.stack([level[2] for level in dark.levels]).astype(np.float32, copy=False)
    np.savez_compressed(
        path,
        exposures_ms=exposures,
        means=means,
        sigmas=sigmas,
        n_frames_per_level=np.int64(dark.n_frames_per_level),
        fit_offset=np.float64(dark.fit.offset),
        fit_rate=np.float64(dark.fit.rate),
        fit_residual_rms=np.float64(dark.fit.residual_rms),
        timestamp=np.str_(dark.timestamp),
        cam_type=np.str_(dark.cam_type),
        cam_id=np.int64(dark.cam_id),
        serial=np.str_(dark.serial),
    )
    meta = dark.as_dict()
    meta["default_threshold_at_max_exposure"] = dark.noise_threshold(
        dark.exposure_ms[-1]
    )
    (path.parent / "dark_multiexp_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("多曝光暗场标定已保存到 {}", path)
    return path


def load_multi_exposure_dark(path: Path) -> MultiExpDarkCalibration | None:
    """读回 :func:`save_multi_exposure_dark` 的产物；文件缺失/损坏/字段不全返回 ``None``。"""
    try:
        with np.load(Path(path)) as data:
            exposures = np.asarray(data["exposures_ms"], dtype=np.float64)
            means = np.asarray(data["means"], dtype=np.float64)
            sigmas = np.asarray(data["sigmas"], dtype=np.float64)
            levels = tuple(
                (float(exposures[i]), means[i], sigmas[i]) for i in range(exposures.size)
            )
            fit_offset = float(data["fit_offset"])
            fit_rate = float(data["fit_rate"])
            fit = DarkFit(
                offset=fit_offset,
                rate=fit_rate,
                residual_rms=float(data["fit_residual_rms"]),
                level_errors=tuple(
                    abs(
                        fit_offset + fit_rate * float(exposures[i]) - float(means[i].mean())
                    )
                    for i in range(exposures.size)
                ),
                exposures_ms=tuple(float(x) for x in exposures),
                measured_means=tuple(float(m.mean()) for m in means),
            )
            return MultiExpDarkCalibration(
                levels=levels,
                n_frames_per_level=int(data["n_frames_per_level"]),
                fit=fit,
                timestamp=str(data["timestamp"]),
                cam_type=str(data["cam_type"]),
                cam_id=int(data["cam_id"]),
                serial=str(data["serial"]),
                shape=tuple(int(x) for x in means.shape[1:]),
            )
    except (OSError, KeyError, ValueError):
        logger.warning("load_multi_exposure_dark: 读取失败，按无标定处理 {}", path)
        return None
    except Exception:  # 宽捕获：npz 结构不符等
        logger.exception("load_multi_exposure_dark: 结构异常 {}", path)
        return None