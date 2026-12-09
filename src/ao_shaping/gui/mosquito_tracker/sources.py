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
from typing import Protocol

import cv2
import numpy as np
from loguru import logger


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


def _to_gray_uint8(frame: np.ndarray, camera: object | None) -> np.ndarray:
    """任意位深/通道帧 → ``uint8`` 灰度，按相机**生效满量程**线性折算。"""
    image = np.asarray(frame)
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"无法转为灰度的通道数: {image.shape}")
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image)
    full_scale = 255.0
    if camera is not None:
        try:
            full_scale = float(camera.effective_full_scale(frame))
        except Exception:  # 宽捕获：回退到 dtype 上限即可
            logger.debug("effective_full_scale 不可用，按 dtype 上限折算")
    if full_scale <= 0:
        full_scale = float(np.iinfo(image.dtype).max)
    scaled = np.clip(image.astype(np.float32) * (255.0 / full_scale), 0.0, 255.0)
    return np.ascontiguousarray(scaled.astype(np.uint8))


class RealCameraSource:
    """真实相机包装：open/read/close 与曝光回读。"""

    def __init__(self, spec: CameraSourceSpec, *, exposure_time_ms: float = 20.0) -> None:
        self._spec = spec
        self._exposure_time_ms = exposure_time_ms
        self._camera: object | None = None
        self._opened = False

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
        opened_readonly = False
        opener = getattr(camera, "open_existing_configuration", None)
        if callable(opener):
            try:
                opener()
                opened_readonly = True
            except Exception as exc:  # 宽捕获：后端不支持保留打开时回退
                logger.debug("open_existing_configuration 不可用，回退 open(): {}", exc)
        if not opened_readonly:
            camera.open()
        self._opened = True
        logger.info(
            "相机已打开: {} 曝光回读={} ms",
            self._spec.describe(),
            self.exposure_ms(),
        )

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
        camera = self._camera
        if camera is None or not self._opened:
            return None
        frame = camera.get_numpy_image(1, skip_first=False)
        if frame is None:
            return None
        return _to_gray_uint8(np.asarray(frame), camera)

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
        self, spec: CameraSourceSpec, *, base_exposure_ms: float = SIM_BASE_EXPOSURE_MS
    ) -> None:
        self._spec = spec
        self._base_exposure_ms = float(base_exposure_ms)
        self._gain = 1.0
        self._capture: cv2.VideoCapture | None = None
        self._opened = False
        # 上一次解出的灰度帧：单帧视频的 seek 回绕失效时作为兜底，保证仍能循环。
        self._last_gray: np.ndarray | None = None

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
            self._last_gray = _to_gray_uint8(raw[1], None)
            return self._last_gray
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        raw = capture.read()
        if raw[0]:
            self._last_gray = _to_gray_uint8(raw[1], None)
        return self._last_gray

    def exposure_ms(self) -> float | None:
        """当前曝光读数（ms）：未打开返回 ``None``，打开后为基准 × 增益。"""
        if not self._opened:
            return None
        return self._base_exposure_ms * self._gain

    def set_exposure_ms(self, value: float) -> None:
        """按曝光（ms）设置亮度增益；增益 ≤1 变暗，>1 变亮，超过满量程自然过曝。"""
        self._set_gain_from_exposure(float(value))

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


def open_source(spec: CameraSourceSpec) -> FrameSource:
    """按来源类型构造（未打开）的来源。"""
    spec.normalized_kind()
    if spec.normalized_kind() == "sim":
        return SimVideoSource(spec)
    return RealCameraSource(spec)


__all__ = [
    "CAMERA_KIND_LABELS",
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
