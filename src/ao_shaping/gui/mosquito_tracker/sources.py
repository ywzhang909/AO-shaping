"""相机来源抽象：大恒 / USB(UVC) / RTSP / MiiCam / 仿真视频，统一取 8-bit 灰度帧。

真实后端一律经 :func:`ao_shaping.drivers.ccd.common.create_camera` 构造：
``daheng`` → ``DahengCamera``，``usb`` → ``UvcCamera``，``rtsp`` → ``FFmpegCamera``
（传流地址），``miicam`` → ``MIICamera``。构造不打开设备；:class:`RealCameraSource.open`
才打开，并优先 ``open_existing_configuration()``（不写曝光/ROI），后端不支持时回退
普通 ``open()``。曝光回读与帧满量程都走 BaseCamera 契约，不用请求值冒充生效值。

``sim`` 走 :class:`SimVideoSource`：本地视频循环逐帧播放 + 整幅亮度增益，不碰任何设备。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Protocol, Sequence

import cv2
import numpy as np
from loguru import logger

from ao_shaping.gui.mosquito_tracker.channels import (
    DEFAULT_CHANNEL_CONFIG,
    ChannelAutoSelection,
    ChannelWeightConfig,
    apply_channel_weights_uint8,
    effective_source_weights,
    select_auto_channel_weights,
    weight_config_label,
)


#: 界面展示名 → 驱动注册表类型名。仿真来源不进驱动注册表，值仅作占位。
CAMERA_KIND_TO_BACKEND: dict[str, str] = {
    "daheng": "daheng",
    "usb": "uvc",
    "uvc": "uvc",
    "rtsp": "ffmpeg",
    "ffmpeg": "ffmpeg",
    "miicam": "miicam",
    "sim": "sim",
}

CAMERA_KIND_LABELS: dict[str, str] = {
    "daheng": "大恒 GigE / daheng",
    "usb": "USB 摄像头 / usb (UVC)",
    "rtsp": "RTSP / 视频流 / rtsp",
    "miicam": "MiiCam / miicam",
    "sim": "仿真 CCD / 本地视频 / sim",
}

#: 仿真来源的曝光基准（ms）。增益 1.0 对应此值；仿真没有真实曝光，只用于
#: 让工作线程的「曝光变化 → 重建背景」语义与真实相机一致。
SIM_BASE_EXPOSURE_MS = 20.0

#: 仿真亮度增益的上下界（界面滑条用同一取值范围）。
SIM_GAIN_MIN = 0.05
SIM_GAIN_MAX = 100.0


@dataclass(frozen=True)
class CameraSourceSpec:
    """一个相机来源：``kind`` 是界面类型，``target`` 是索引或 URL。"""

    kind: str
    target: str
    #: UVC 分辨率档位 ``(width, height)``；``None`` = 设备声明的最高分辨率。
    resolution: tuple[int, int] | None = None

    def normalized_kind(self) -> str:
        kind = self.kind.strip().lower()
        if kind not in CAMERA_KIND_TO_BACKEND:
            raise ValueError(
                f"未知相机类型: {self.kind!r}（可选 daheng/usb/rtsp/miicam/sim）"
            )
        return kind

    def describe(self) -> str:
        return f"{self.kind}:{self.target}"


class FrameSource(Protocol):
    """相机来源协议（测试用假来源实现同一接口）。"""

    def open(self) -> None: ...

    def close(self) -> None: ...

    def read(self) -> np.ndarray | None:
        """返回 uint8 灰度帧（H, W），无帧返回 ``None``。"""
        ...

    def exposure_ms(self) -> float | None: ...

    def describe(self) -> str: ...

    #: 可选：运行时改曝光，返回**设备回读的生效值**（ms）。真实相机来源实现它；
    #: 仿真来源用同名方法改亮度增益。没有该方法的来源不接受改曝光请求。
    def set_exposure_ms(self, exposure_ms: float) -> float | None: ...


def _to_gray_uint8(
    frame: np.ndarray,
    camera: object | None,
    *,
    weights: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """任意位深/通道帧 → ``uint8`` 灰度，按相机**生效满量程**线性折算。

    ``weights`` 非空时先按 BGR 权重在原始彩色帧上线性合成灰度，再走同一条
    满量程折算路径；权重非法或帧非 3/4 通道时逐字节回退本函数原有逻辑，
    保证原灰度路径逐字节一致。
    """
    image = np.asarray(frame)
    if weights is not None:
        full_scale = _effective_full_scale(frame, camera)
        composed = apply_channel_weights_uint8(
            image, weights, full_scale=full_scale
        )
        # 可加权时才替换（不得改变原灰度回退语义）；composed 已是 uint8 合成。
        if composed is not None:
            return composed
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"无法转为灰度的通道数: {image.shape}")
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image)
    full_scale = _effective_full_scale(frame, camera)
    scaled = np.clip(image.astype(np.float32) * (255.0 / full_scale), 0.0, 255.0)
    return np.ascontiguousarray(scaled.astype(np.uint8))


def _effective_full_scale(frame: np.ndarray, camera: object | None) -> float:
    """相机生效满量程；不可用回退 dtype 上限。"""
    full_scale = 255.0
    if camera is not None:
        try:
            full_scale = float(camera.effective_full_scale(frame))
        except Exception:  # 宽捕获：回退到 dtype 上限即可
            logger.debug("effective_full_scale 不可用，按 dtype 上限折算")
    if full_scale <= 0:
        full_scale = float(np.iinfo(np.asarray(frame).dtype).max)
    return full_scale


class _ChannelRuntime:
    """来源内通道加权运行时：配置解析、auto 采样与一次选择。

    - ``gray``：逐字节原灰度回退（``weights=None``）。
    - ``manual``：显式 BGR 权重；非法权重回退原灰度并记录原因。
    - ``auto``：先按原灰度出帧并采样原始彩色帧，采样足量后一次性选择
      （目标/背景 CNR 最大），把结果固定下来；不足或无增益一律回到原灰度。
    """

    AUTO_MIN_SAMPLES = 3

    def __init__(
        self, config: ChannelWeightConfig = DEFAULT_CHANNEL_CONFIG
    ) -> None:
        self._config = config
        self._weights: tuple[float, float, float] | None = None
        self._fallback_reason: str | None = None
        self._auto_pending = False
        self._auto_samples: list[np.ndarray] = []
        self._selection: ChannelAutoSelection | None = None
        self._revision = 0
        self._apply()

    # ------------------------------------------------------------ 只读接口
    @property
    def config(self) -> ChannelWeightConfig:
        return self._config

    @property
    def weights(self) -> tuple[float, float, float] | None:
        return self._weights

    @property
    def fallback_reason(self) -> str | None:
        return self._fallback_reason

    @property
    def auto_pending(self) -> bool:
        return self._auto_pending

    @property
    def selection(self) -> ChannelAutoSelection | None:
        return self._selection

    @property
    def revision(self) -> int:
        """配置/选择版本号：``set_config`` 与 ``resolve_auto`` 后递增。"""
        return self._revision

    def to_label(self) -> str:
        """界面/状态回显：实际生效的权重或回退原因。"""
        if self._weights is not None:
            return weight_config_label(self._weights)
        if self._fallback_reason is not None:
            return f"原始灰度({self._fallback_reason})"
        return "原始灰度"

    # ------------------------------------------------------------ 变更接口
    def set_config(self, config: ChannelWeightConfig) -> None:
        """替换配置并复位采样/选择；切换模式或权重都从这里走。"""
        config.normalized_mode()  # 非法模式当场抛错，不让坏配置进取帧链路
        self._config = config
        self._auto_samples = []
        self._selection = None
        self._revision += 1
        self._apply()

    def _apply(self) -> None:
        weights, reason, pending = effective_source_weights(self._config)
        self._auto_pending = bool(pending)
        if pending:
            self._weights = None
            self._fallback_reason = None
            return
        self._weights = weights
        self._fallback_reason = reason

    def offer_auto_sample(self, raw: np.ndarray) -> None:
        """auto 模式下收下原始彩色帧做候选采样（非彩色不采样）。"""
        if not self._auto_pending:
            return
        arr = np.asarray(raw)
        if arr.ndim == 3 and arr.shape[2] in (3, 4):
            self._auto_samples.append(arr)

    def auto_ready(self) -> bool:
        return self._auto_pending and len(self._auto_samples) >= self.AUTO_MIN_SAMPLES

    def resolve_auto(self) -> ChannelAutoSelection | None:
        """采样足量时一次性选择权重并固定；无自动任务返回 ``None``。"""
        if not self._auto_pending:
            return None
        selection = select_auto_channel_weights(self._auto_samples)
        self._selection = selection
        self._auto_pending = False
        self._weights = selection.weights_bgr
        self._fallback_reason = (
            None if selection.weights_bgr is not None else selection.reason
        )
        self._revision += 1
        return selection


#: MiiCam 默认曝光（ms）：2026-12-15 短采与覆盖整段循环的长采均以 5 ms 的
#: 真实目标检出/确认帧最多，且帧率最高；30 ms 等其它值仍可显式传入。
MIICAM_DEFAULT_EXPOSURE_MS = 5.0


class RealCameraSource:
    """真实相机包装：open/read/close 与曝光回读。"""

    def __init__(
        self,
        spec: CameraSourceSpec,
        *,
        exposure_time_ms: float | None = None,
        channel_config: ChannelWeightConfig = DEFAULT_CHANNEL_CONFIG,
    ) -> None:
        self._spec = spec
        if exposure_time_ms is None:
            exposure_time_ms = (
                MIICAM_DEFAULT_EXPOSURE_MS
                if spec.kind.strip().lower() == "miicam"
                else 20.0
            )
        self._exposure_time_ms = exposure_time_ms
        self._camera: object | None = None
        self._opened = False
        #: 采集线程处理不过来时置位：``read`` 直接返回 ``None``，整条链路
        #: （驱动→PIL/数组转换→通道加权）都不再为积压中的旧帧付出代价。
        #: 相机回调仍在驱动侧覆盖最新槽位，因此放开后立刻拿到当前前沿帧。
        self._acquire_paused = False
        #: 最近一帧在驱动最新帧槽位里的等待时长（秒）；无该读数时为 ``None``。
        self._last_lag_s: float | None = None
        self._channels = _ChannelRuntime(channel_config)

    def _camera_type(self) -> str:
        return CAMERA_KIND_TO_BACKEND[self._spec.normalized_kind()]

    def _cam_id(self) -> int | str:
        kind = self._spec.normalized_kind()
        text = self._spec.target.strip()
        if kind in {"rtsp", "ffmpeg"}:
            if not text:
                raise ValueError("RTSP 来源需要填写流地址（rtsp://...）")
            return text
        if not text:
            return 0
        try:
            return int(text)
        except ValueError as exc:
            raise ValueError(f"相机索引必须是整数: {text!r}") from exc

    def open(self) -> None:
        from ao_shaping.drivers.ccd.common import create_camera

        camera = create_camera(
            self._camera_type(),
            cam_id=self._cam_id(),
            exposure_time_ms=self._exposure_time_ms,
        )
        self._camera = camera
        try:
            self._open_camera(camera)
        except BaseException:
            # 句柄已建立但打开/配置失败：立即关闭并置空，避免设备被占住
            # 且调用方在异常路径上再也拿不到句柄。
            self.close()
            raise

    def _open_camera(self, camera: object) -> None:
        """打开并配置已创建的相机；失败时由 :meth:`open` 统一关闭句柄。"""
        opened_readonly = False
        opener = getattr(camera, "open_existing_configuration", None)
        # 注意：open_existing_configuration 并非严格只读。部分后端在保留配置打开时
        # 仍可能改写曝光 / ROI（例如 UVC 曝光按 log2(秒) 截断为整数档，窗口只接受整幅 640×480）。
        # 因此这里不假定配置被原样保留；有效曝光必须以 exposure_ms() 回读值为准（见下方日志）。
        if callable(opener):
            try:
                opener()
                opened_readonly = True
                logger.info("已用 open_existing_configuration 打开（保留现有配置，但曝光 / ROI 可能被后端改写）")
            except Exception as exc:  # 宽捕获：后端不支持保留打开时回退
                logger.debug("open_existing_configuration 不可用，回退 open(): {}", exc)
        if not opened_readonly:
            camera.open()
        if self._spec.normalized_kind() == "miicam":
            # 保留配置打开时 MiiCam 曝光真值未知；显式下发默认曝光，
            # 才能获得可回读的生效曝光（daheng / usb 不在此列，保持原行为）。
            setter = getattr(camera, "set_exposure_ms", None)
            if callable(setter):
                try:
                    applied = setter(self._exposure_time_ms)
                    logger.info(
                        "MiiCam 曝光设置请求={} ms 生效={} ms",
                        self._exposure_time_ms,
                        applied,
                    )
                except Exception as exc:  # 宽捕获：曝光下发失败保留原配置并让回读给出 None
                    logger.warning("MiiCam 曝光设置失败: {}", exc)
        if self._spec.normalized_kind() in {"usb", "uvc"}:
            try:
                apply_resolution(camera, int(self._cam_id()), self._spec.resolution)
            except Exception as exc:  # 宽捕获：切模式失败保留默认分辨率继续
                logger.warning("切换分辨率失败，沿用默认: {}", exc)
        self._opened = True
        self._start_latest_stream(camera)
        logger.info(
            "相机已打开: {} 曝光回读={} ms",
            self._spec.describe(),
            self.exposure_ms(),
        )

    @staticmethod
    def _start_latest_stream(camera: object) -> None:
        """后端有空闲的最新帧路径时启动其推流, 让实时链路不经过 SDK 队列。

        MiiCam 的 ``read_latest`` 依赖 SDK 回调持续送达帧, 而旧的实时链路
        从未启动回调流 (只靠 ``WaitImageV3`` 拉流), 槽位永远为空。这里显式
        ``start_stream()`` —— begin streaming 只在 ``open()`` 做, 因此同一
        相机被外部改曝光 (改曝光会重启拉流但不改回调模式) 时不会被重复启动。

        启动失败不致命: 不抛给调用方, ``read`` 会回退到 ``get_numpy_image``。
        """
        if not callable(getattr(camera, "read_latest", None)):
            return
        # 只对 SDK 内部推帧的后端启流: 其余后端的 start_stream 会起一个轮询
        # 取帧线程, 与 read() 争抢同一个相机句柄, 反而制造延迟。
        if not getattr(camera, "supports_callback_stream", False):
            return
        starter = getattr(camera, "start_stream", None)
        if not callable(starter):
            return
        try:
            starter()
        except Exception as exc:  # 宽捕获: 推流不可用时回退拉流, 采集仍可用
            logger.warning("启动最新帧推流失败，回退拉流取帧: {}", exc)

    def close(self) -> None:
        camera = self._camera
        self._camera = None
        self._opened = False
        if camera is None:
            return
        try:
            camera.close()
        except Exception as exc:  # 宽捕获：关闭失败不应掩盖原错误
            logger.warning("相机关闭失败: {}", exc)

    def read(self) -> np.ndarray | None:
        self._last_lag_s = None
        if self._acquire_paused:
            return None
        camera = self._camera
        if camera is None or not self._opened:
            return None
        raw = self._read_raw(camera)
        if raw is None:
            return None
        # auto 模式采样原始彩色帧；采样足量后一次性选择并固定权重。
        if self._channels.auto_pending:
            self._channels.offer_auto_sample(raw)
            if self._channels.auto_ready():
                self._channels.resolve_auto()
        return _to_gray_uint8(
            raw,
            camera,
            weights=self._channels.weights,
        )

    def _read_raw(self, camera: object) -> np.ndarray | None:
        """实时链路取一帧**不积压**的原始帧。

        优先走后端的最新帧路径 (``read_latest``): 驱动侧回调覆盖单一槽位,
        消费慢时丢掉的是中间旧帧, 画面始终跟到采集前沿。后端没有该路径
        (或还没出过帧) 时回退 ``get_numpy_image`` —— 那种后端没有可排空的
        积压队列, 行为与改动前逐字节一致。
        """
        read_latest = getattr(camera, "read_latest", None)
        if callable(read_latest):
            latest = read_latest()
            if latest is not None:
                frame, _sequence = latest
                # 驱动侧记录的「解码完成 → 现在」时长即这一帧在槽位里等了多久，
                # 是端到端延迟中「取帧之前」那一段的直接读数；拿不到就留 None。
                age = getattr(camera, "latest_frame_age", None)
                if callable(age):
                    try:
                        self._last_lag_s = age()
                    except Exception:  # 宽捕获：诊断读数失败不影响取帧
                        self._last_lag_s = None
                return frame
        return camera.get_numpy_image(1, skip_first=False)

    @property
    def last_frame_lag_s(self) -> float | None:
        """最近一次 ``read`` 拿到的帧在驱动槽位里等待的时长（秒）。"""
        return self._last_lag_s

    def set_acquire_paused(self, paused: bool) -> None:
        """暂停/恢复取帧（由采集线程按自身进度调用，非线程安全，勿跨线程用）。

        暂停期间 ``read`` 返回 ``None``，但相机与驱动推流保持不变：驱动的最新帧
        槽位继续被覆盖，恢复后第一帧就是当前前沿，不需要先排空积压。
        """
        self._acquire_paused = bool(paused)

    @property
    def acquire_paused(self) -> bool:
        return self._acquire_paused

    def set_channel_config(self, config: ChannelWeightConfig) -> None:
        """运行中替换通道配置；切换模式/权重由 worker 触发背景重建。"""
        self._channels.set_config(config)

    @property
    def channel_revision(self) -> int:
        """通道配置版本号：每次 set/auto 解析后递增，供 worker 判定重建。"""
        return self._channels.revision

    def channel_status(self) -> dict[str, object]:
        """通道运行状态回显：生效权重 / 回退原因 / 自动采样进度与选择。"""
        selection = self._channels.selection
        return {
            "label": self._channels.to_label(),
            "weights_bgr": self._channels.weights,
            "fallback_reason": self._channels.fallback_reason,
            "auto_pending": self._channels.auto_pending,
            "auto_samples": len(self._channels._auto_samples),
            "auto_selection": None if selection is None else selection.as_dict(),
            "revision": self._channels.revision,
        }

    def exposure_ms(self) -> float | None:
        camera = self._camera
        if camera is None:
            return None
        method = getattr(camera, "get_exposure_time_ms", None)
        if callable(method):
            try:
                value = float(method())
                if math.isfinite(value) and value >= 0:
                    return value
            except Exception as exc:  # 契约：getter 存在但抛错 → 无法确认真实曝光
                # 返回 None，绝不回退到可能只是“请求值”的属性（设备真值契约）。
                logger.debug("曝光回读失败: {}", exc)
                return None
        # 仅当后端确实没有 getter 方法时才尝试属性（真值/请求值由后端契约决定）。
        for attr in ("exposure_time_ms", "exposure_time"):
            value = getattr(camera, attr, None)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
        return None

    def set_exposure_ms(self, exposure_ms: float) -> float | None:
        """运行中改曝光：下发到驱动并返回**设备回读的生效值**（ms）。

        这是 A（「曝光时间没法调整」）的根因所在 —— 本类此前没有该方法，采集线程
        的 :func:`worker._set_source_exposure` 只能 ``getattr`` 到 ``None``，于是真实
        相机的改曝光请求被静默丢弃，界面改了值设备却不变。

        走驱动 :meth:`BaseCamera.set_exposure_ms`（MiiCam 为其回调模式单次
        Stop→put_ExpoTime→Start 快速通道；无该入口的后端如实报错，不假装成功）。
        设备会把请求钳到量程并量化到整数微秒，因此**返回值不是请求值**：界面必须回显
        它，才能让「请求 0.3 ms / 设备 0.301 ms」这类差异可见，而不是静默截断。
        下发前先缓存请求值，使 ``exposure_ms()`` 在驱动回读不可用时仍有最近真值。
        """
        value = float(exposure_ms)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"曝光必须是正数: {exposure_ms!r}")
        camera = self._camera
        if camera is None:
            raise RuntimeError("相机未打开，无法设置曝光")
        setter = getattr(camera, "set_exposure_ms", None)
        if not callable(setter):
            setter = getattr(camera, "reset_exposure_time", None)
        if not callable(setter):
            raise RuntimeError(
                f"{type(camera).__name__} 不支持运行时改曝光"
            )
        self._exposure_time_ms = value
        applied = setter(value)
        if applied is None:
            return self.exposure_ms()
        applied_value = float(applied)
        # 驱动量化后的真值回写缓存：保留配置打开后再回读也拿到设备真值。
        self._exposure_time_ms = applied_value
        logger.info(
            "{} 曝光下发：请求 {} ms → 设备生效 {} ms",
            type(camera).__name__,
            value,
            applied_value,
        )
        return applied_value

    def describe(self) -> str:
        return self._spec.describe()


class SimVideoSource:
    """仿真来源：本地视频逐帧推进、读到末尾回绕，并按增益缩放整幅亮度。

    仿真没有真实曝光，``exposure_ms()`` 返回「基准曝光 × 增益」，使得工作线程
    原有的「曝光变化 >5% → 重建冻结背景」语义在仿真下同样成立（一次改增益只
    重建一次）。``read()`` 读不到帧时把播放位重置到 0，逐帧推进，不返回同一帧；
    单帧视频 seek 后不再重放，则退回上一帧以保证循环继续。
    """

    def __init__(
        self,
        spec: CameraSourceSpec,
        *,
        base_exposure_ms: float = SIM_BASE_EXPOSURE_MS,
        channel_config: ChannelWeightConfig = DEFAULT_CHANNEL_CONFIG,
    ) -> None:
        self._spec = spec
        self._base_exposure_ms = float(base_exposure_ms)
        self._gain = 1.0
        self._capture: cv2.VideoCapture | None = None
        self._opened = False
        # 上一次解出的灰度帧：单帧视频的 seek 回绕失效时作为兜底，保证仍能循环。
        self._last_gray: np.ndarray | None = None
        self._channels = _ChannelRuntime(channel_config)

    @property
    def video_path(self) -> str:
        """视频文件路径（``CameraSourceSpec.target``）。"""
        return self._spec.target.strip()

    def open(self) -> None:
        path = self.video_path
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            if not path:
                raise ValueError("仿真来源需要填写视频文件路径（.avi / .mp4 / …）")
            if not Path(path).is_file():
                raise FileNotFoundError(f"视频文件不存在: {path}")
            raise RuntimeError(f"无法打开视频: {path}（需本机 opencv 支持的容器与编码）")
        self._gain = 1.0
        self._last_gray = None
        self._capture = capture
        self._opened = True
        logger.info(
            "仿真来源已打开: {} {}×{} fps={}",
            self.describe(),
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            capture.get(cv2.CAP_PROP_FPS),
        )

    def close(self) -> None:
        """释放捕获句柄；可重复调用。"""
        capture, self._capture = self._capture, None
        self._opened = False
        self._last_gray = None
        if capture is None:
            return
        try:
            capture.release()
        except Exception as exc:  # 宽捕获：关闭失败不应掩盖原错误
            logger.warning("仿真来源关闭失败: {}", exc)

    def read(self) -> np.ndarray | None:
        """读下一帧（uint8 灰度），末尾回绕到第一帧。"""
        capture = self._capture
        if capture is None or not self._opened:
            return None
        image = self._next_gray(capture)
        if image is None:
            return None
        return np.ascontiguousarray(self._apply_gain(image))

    def _next_gray(self, capture: cv2.VideoCapture) -> np.ndarray | None:
        """推进一帧：解码失败则回绕到首帧重试；单帧视频 seek 后不再重放，
        退回上一帧以保证循环可继续。从未解出过帧才返回 ``None``。"""
        raw = capture.read()
        if raw[0]:
            self._last_gray = self._to_gray(raw[1])
            return self._last_gray
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        raw = capture.read()
        if raw[0]:
            self._last_gray = self._to_gray(raw[1])
        return self._last_gray

    def _to_gray(self, raw: np.ndarray) -> np.ndarray:
        """原始视频帧 → uint8 灰度；auto 模式顺便采样彩色帧，足量即锁定权重。"""
        image = np.asarray(raw)
        if self._channels.auto_pending:
            self._channels.offer_auto_sample(image)
            if self._channels.auto_ready():
                self._channels.resolve_auto()
        return _to_gray_uint8(image, None, weights=self._channels.weights)

    def exposure_ms(self) -> float | None:
        """当前曝光读数（ms）：未打开返回 ``None``，打开后为基准 × 增益。"""
        if not self._opened:
            return None
        return self._base_exposure_ms * self._gain

    def set_exposure_ms(self, value: float) -> float:
        """按曝光（ms）设置亮度增益；增益 ≤1 变暗，>1 变亮，超过满量程自然过曝。"""
        self._set_gain_from_exposure(float(value))
        return self._base_exposure_ms * self._gain

    def set_gain(self, gain: float) -> None:
        """直接设置亮度增益倍率（1.0 = 视频原样亮度）。"""
        self._set_gain_from_exposure(self._base_exposure_ms * float(gain))

    def _set_gain_from_exposure(self, exposure_ms: float) -> None:
        if not math.isfinite(exposure_ms) or exposure_ms <= 0:
            raise ValueError(f"曝光必须是正数: {exposure_ms!r}")
        gain = exposure_ms / self._base_exposure_ms
        if gain < SIM_GAIN_MIN or gain > SIM_GAIN_MAX:
            raise ValueError(
                f"亮度增益超出 [{SIM_GAIN_MIN}, {SIM_GAIN_MAX}]: {gain:.4g}"
            )
        self._gain = gain

    def _apply_gain(self, image: np.ndarray) -> np.ndarray:
        """整幅乘以增益并饱和到 ``uint8`` 满量程（过曝）。"""
        if self._gain == 1.0:
            return image
        scaled = image.astype(np.float32) * self._gain
        return np.ascontiguousarray(np.clip(scaled, 0.0, 255.0).astype(np.uint8))

    def describe(self) -> str:
        """来源描述，带当前曝光读数（ms）。"""
        exposure = self.exposure_ms()
        if exposure is None:
            return self._spec.describe()
        return f"{self._spec.describe()} 曝光={exposure:.4g} ms"

    def set_channel_config(self, config: ChannelWeightConfig) -> None:
        """运行中替换通道配置；切换模式/权重由 worker 触发背景重建。"""
        self._channels.set_config(config)

    @property
    def channel_revision(self) -> int:
        """通道配置版本号：每次 set/auto 解析后递增，供 worker 判定重建。"""
        return self._channels.revision

    def channel_status(self) -> dict[str, object]:
        """通道运行状态回显：生效权重 / 回退原因 / 自动采样进度与选择。"""
        selection = self._channels.selection
        return {
            "label": self._channels.to_label(),
            "weights_bgr": self._channels.weights,
            "fallback_reason": self._channels.fallback_reason,
            "auto_pending": self._channels.auto_pending,
            "auto_samples": len(self._channels._auto_samples),
            "auto_selection": None if selection is None else selection.as_dict(),
            "revision": self._channels.revision,
        }


@dataclass(frozen=True)
class CameraEntry:
    """枚举到的一台相机：``uid`` 是唯一标识，``kind``/``target`` 可直接构造来源。"""

    uid: str
    kind: str
    target: str

    @property
    def type_label(self) -> str:
        return CAMERA_KIND_LABELS.get(self.kind, self.kind)

    def spec(self) -> CameraSourceSpec:
        return CameraSourceSpec(kind=self.kind, target=self.target)


def _daheng_uid(info: object, list_index: int) -> tuple[str, str]:
    """大恒设备信息 → (唯一标识, 打开用索引)。

    打开用索引是 ``DahengCamera.get_cam_list()`` 里的 **0 基列表位次**，驱动
    据此取 ``dev_info_list[cam_id]``。SDK 自带的 ``index`` 字段从 1 开始，
    不是驱动的 ``cam_id``：误用它会在只接一台相机时生成 ``daheng:1``，
    打开即报 ``Camera ID 1 not found. Available cameras: ['0']``。
    展示用 uid 仍可用 SDK index（或 SN/IP）以对齐设备面板编号。
    """
    get = info.get if isinstance(info, dict) else (lambda k, d=None: getattr(info, k, d))
    sdk_index = get("index", list_index + 1)
    sn = get("sn", None) or get("serial_number", None)
    ip = get("ip", None)
    uid = str(sn or ip or f"daheng#{sdk_index}")
    return uid, str(list_index)


def normalize_daheng_target(text: str, available_ids: Sequence[int]) -> str:
    """把界面 / 保存配置的 ``daheng:<id>`` 归一化到驱动认可的 0 基索引。

    - ``available_ids`` 是 :func:`_daheng_available_ids` 或枚举结果给出的合法
      ``cam_id`` 集合；为空时无法校验，原样返回交由驱动报错。
    - 直接命中合法索引 → 原样返回。
    - 历史保存的 SDK 1 基编号（如单相机时的 ``daheng:1``）若 ``id-1`` 合法且
      ``id`` 本身非法，则自动减 1 并记日志，避免旧配置打开即失败。
    - 两者都不合法 → 抛出带可用索引清单的 ValueError，在连接前给出明确提示。
    """
    try:
        cam_id = int(str(text).strip())
    except ValueError as exc:
        raise ValueError(f"大恒相机索引必须是整数: {text!r}") from exc
    ids = {int(i) for i in available_ids}
    if not ids or cam_id in ids:
        return str(cam_id)
    legacy = cam_id - 1
    if legacy in ids:
        logger.info(
            "大恒索引 {} 不在可用列表 {}，按历史 SDK 1 基编号归一化为 {}",
            cam_id,
            sorted(ids),
            legacy,
        )
        return str(legacy)
    raise ValueError(
        f"大恒相机索引 {cam_id} 不存在；可用索引：{sorted(ids)}（从 0 开始）"
    )


def _daheng_available_ids() -> list[int]:
    """当前大恒设备可用的 ``cam_id`` 列表（0 基连续索引），SDK 不可用时为空。

    用于校验手工输入 / 保存配置里的 ``daheng:<id>``：拿到的 id 必须落在这个
    列表里，否则在打开前就给出明确错误，而不是等驱动抛 "Camera ID N not found"。
    """
    try:
        from ao_shaping.drivers.ccd.daheng.driver import DahengCamera

        return list(range(len(DahengCamera.get_cam_list() or [])))
    except Exception as exc:  # 宽捕获：未装 SDK 时无法校验，交由驱动报错
        logger.debug("大恒可用索引查询失败: {}", exc)
        return []


def dshow_video_devices() -> list[tuple[str, str]]:
    """按 DirectShow 枚举顺序返回 ``(友好名, PnP 设备路径)``；无 ffmpeg 时返回空表。

    ffmpeg ``-list_devices`` 与 OpenCV CAP_DSHOW 使用同一个
    ``CLSID_VideoInputDeviceCategory`` 枚举器，位置即 OpenCV 索引。
    """
    return parse_dshow_devices(
        _run_ffmpeg_dshow(["-list_devices", "true", "-f", "dshow", "-i", "dummy"])
    )


def _run_ffmpeg_dshow(args: list[str]) -> str:
    import shutil
    import subprocess

    exe = shutil.which("ffmpeg")
    if exe is None:
        return ""
    try:
        proc = subprocess.run(
            [exe, "-hide_banner", *args],
            capture_output=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("ffmpeg dshow 查询失败: {}", exc)
        return ""
    return proc.stderr.decode("utf-8", errors="replace")


def parse_dshow_modes(text: str) -> list[tuple[int, int, str, float]]:
    """解析 ``-list_options`` 输出 → ``[(w, h, 格式, fps)]``（去重）。"""
    import re

    modes: list[tuple[int, int, str, float]] = []
    pat = re.compile(r"(?:pixel_format|vcodec)=(\S+)\s+min s=\S+ fps=\S+ max s=(\d+)x(\d+) fps=([\d.]+)")
    for line in text.splitlines():
        m = pat.search(line)
        if m:
            mode = (int(m.group(2)), int(m.group(3)), m.group(1), float(m.group(4)))
            if mode not in modes:
                modes.append(mode)
    return modes


def best_dshow_mode(modes: list[tuple[int, int, str, float]]) -> tuple[int, int, str, float] | None:
    """最大像素面积优先；同面积取帧率高者，再偏好 mjpeg（USB 带宽下能跑满帧率）。"""
    if not modes:
        return None
    return max(modes, key=lambda m: (m[0] * m[1], m[3], m[2] == "mjpeg"))


def dshow_max_mode(name: str) -> tuple[int, int, str, float] | None:
    text = _run_ffmpeg_dshow(["-f", "dshow", "-list_options", "true", "-i", f"video={name}"])
    return best_dshow_mode(parse_dshow_modes(text))


def dshow_video_modes(name: str) -> list[tuple[int, int]]:
    """设备声明的分辨率档位，面积从大到小、去重。"""
    text = _run_ffmpeg_dshow(["-f", "dshow", "-list_options", "true", "-i", f"video={name}"])
    sizes = {(w, h) for w, h, _fmt, _fps in parse_dshow_modes(text)}
    return sorted(sizes, key=lambda s: s[0] * s[1], reverse=True)


def apply_resolution(
    camera: object, index: int, requested: tuple[int, int] | None = None
) -> tuple[int, int] | None:
    """把已打开的 UVC 相机切到指定档位（``None`` = 最高），返回**实测帧尺寸**。

    只接受设备自己声明的档位，不请求未声明尺寸、不做放大；实测尺寸与请求不符时
    记 warning，以实测为准，不冒充生效。
    """
    cap = getattr(camera, "_cap", None)
    names = dshow_video_devices()
    if cap is None or not (0 <= index < len(names)):
        return None
    text = _run_ffmpeg_dshow(
        ["-f", "dshow", "-list_options", "true", "-i", f"video={names[index][0]}"]
    )
    modes = parse_dshow_modes(text)
    if requested is None:
        mode = best_dshow_mode(modes)
    else:
        declared = {(w, h) for w, h, _f, _r in modes}
        if requested not in declared:
            logger.warning("UVC #{} 未声明档位 {}，改用最高分辨率", index, requested)
            requested = None
            mode = best_dshow_mode(modes)
        else:
            mode = max(
                (m for m in modes if (m[0], m[1]) == requested),
                key=lambda m: (m[3], m[2] == "mjpeg"),
            )
    if mode is None:
        return None
    w, h, fmt, _fps = mode
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    if fmt == "mjpeg":
        # DirectShow 在改分辨率/帧率后会把像素格式重置为 YUY2，故 FOURCC 必须
        # 最后设置并回读确认；否则 1080p 会落回 6fps 而非设备声明的 MJPG 30fps。
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        got_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)) & 0xFFFFFFFF
        if got_fourcc != mjpg:
            logger.warning("UVC #{} 请求 MJPG，实测 FOURCC=0x{:08X}", index, got_fourcc)
    # 换模式后的前几帧仍是旧几何（与改曝光同源的流水线滞后），先排空再取几何。
    discard = getattr(camera, "_discard_frames", None)
    if callable(discard):
        discard(3)
    probe = getattr(camera, "_probe_geometry", None)
    if callable(probe):
        probe()  # 刷新驱动的全帧几何（换模式后旧帧已不可信）
    got = (int(getattr(camera, "cam_width", 0)), int(getattr(camera, "cam_height", 0)))
    if got != (w, h):
        logger.warning("UVC #{} 请求 {}x{}，实测 {}x{}", index, w, h, *got)
    else:
        logger.info("UVC #{} 实测 {}x{}，请求格式 {}", index, w, h, fmt)
    return got


def parse_dshow_devices(text: str) -> list[tuple[str, str]]:
    """解析 ``-list_devices`` 输出 → 按枚举顺序的 ``[(友好名, PnP 路径)]``（仅视频）。"""
    import re

    devices: list[tuple[str, str]] = []
    pending: str | None = None
    for line in text.splitlines():
        m = re.search(r'"(.+)" \(video\)', line)
        if m:
            pending = m.group(1)
            devices.append((pending, ""))
            continue
        m = re.search(r'Alternative name "(.+)"', line)
        if m and pending is not None:
            devices[-1] = (pending, m.group(1))
            pending = None
        elif "(audio)" in line:
            pending = None
    return devices


def _pnp_short_id(path: str) -> str:
    """``@device_pnp_\\\\?\\usb#vid_0408&pid_50d1&mi_00#6&4826c9b&0&0000#{...}`` → ``VID_0408&PID_50D1 #6&4826c9b&0&0000``。"""
    parts = path.split("#")
    if len(parts) >= 3:
        vidpid = "&".join(p for p in parts[1].split("&") if not p.lower().startswith("mi_"))
        return f"{vidpid.upper()} #{parts[2]}"
    return path


def _miicam_uid(info: object, list_index: int) -> str:
    """MiiCam SDK 设备信息 → 界面唯一标识。

    打开仍用 ``list_index``（0 基列表位次，与驱动 ``cam_id`` 一致）；SDK 的
    ``id`` 是 PnP 路径，只用于展示，不能当目标传给 :meth:`RealCameraSource._cam_id`。
    """
    get = info.get if isinstance(info, dict) else (lambda k, d=None: getattr(info, k, d))
    name = str(get("displayname", None) or get("model", None) or "MiiCam").strip()
    pnp = str(get("id", None) or "")
    suffix = _pnp_short_id(pnp) if pnp else f"#{list_index + 1}"
    return f"{name} · {suffix}"


def enumerate_cameras() -> list[CameraEntry]:
    """枚举本机可用相机（UVC 逐索引试开再释放；大恒 / MiiCam 走 SDK 枚举）。

    MiiCam 的 ``EnumV2()`` 只读列举，不打开设备。UVC 会短暂占用设备，
    **不得在已连接相机时调用**。任一后端失败只记日志。
    """
    entries: list[CameraEntry] = []
    try:
        from ao_shaping.drivers.ccd.uvc.driver import UvcCamera

        names = dshow_video_devices()
        for index in UvcCamera.get_cam_list():
            if index < len(names):
                name, path = names[index]
                uid = f"{name} · {_pnp_short_id(path)}" if path else name
            else:
                uid = f"DirectShow #{index}"
            entries.append(CameraEntry(uid, "usb", str(index)))
    except Exception as exc:  # 宽捕获：缺 cv2/驱动时只跳过该后端
        logger.warning("UVC 枚举失败: {}", exc)
    try:
        from ao_shaping.drivers.ccd.daheng.driver import DahengCamera

        for i, info in enumerate(DahengCamera.get_cam_list() or []):
            uid, target = _daheng_uid(info, i)
            entries.append(CameraEntry(uid, "daheng", target))
    except Exception as exc:  # 宽捕获：未装 SDK 时跳过
        logger.warning("大恒枚举失败: {}", exc)
    try:
        from ao_shaping.drivers.ccd.miicam.driver import MIICamera

        for i, info in enumerate(MIICamera.get_cam_list() or []):
            entries.append(CameraEntry(_miicam_uid(info, i), "miicam", str(i)))
    except Exception as exc:  # 宽捕获：未装 SDK 时跳过
        logger.warning("MiiCam 枚举失败: {}", exc)
    return entries


def open_source(
    spec: CameraSourceSpec,
    *,
    channel_config: ChannelWeightConfig = DEFAULT_CHANNEL_CONFIG,
) -> FrameSource:
    """按来源类型构造（未打开）的来源。"""
    spec.normalized_kind()
    if spec.normalized_kind() == "sim":
        return SimVideoSource(spec, channel_config=channel_config)
    return RealCameraSource(spec, channel_config=channel_config)


__all__ = [
    "CAMERA_KIND_LABELS",
    "CameraEntry",
    "enumerate_cameras",
    "normalize_daheng_target",
    "dshow_video_modes",
    "apply_resolution",
    "CAMERA_KIND_TO_BACKEND",
    "CameraSourceSpec",
    "FrameSource",
    "RealCameraSource",
    "SIM_BASE_EXPOSURE_MS",
    "SIM_GAIN_MAX",
    "SIM_GAIN_MIN",
    "SimVideoSource",
    "open_source",
]
