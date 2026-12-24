"""CINOGY RayCi XML-RPC 相机驱动。

本驱动面向 CINOGY CinCam 系列光束质量分析仪在 **RayCi 软件内**的采集路径:
RayCi 启动时可开启 XML-RPC 服务 (默认 ``http://localhost:8080/``), 外部程序经
标准库 :mod:`xmlrpc.client` 调用 ``RayCi.LiveMode.*`` 命名空间控制相机与取帧。

与随仓 SDK 的关系
---------------------
本模块是**自研协议适配层**, 不含 CINOGY 的 SDK 安装器、二进制或文档副本:

* 官方 RayCi Demo 包 (``https://cinogy.com/html/downloads___.html`` → HiDrive
  ``https://my.hidrive.com/lnk/PrucZgHZK``) 内含 ``RayCi_SDK_Python.msi`` 等示例,
  但文档明示禁止未经 CINOGY 书面许可复制或转交第三方, XML-RPC 功能随付费
  RayCi Standard/Professional 提供 (Lite 不含)。因此厂商 SDK 不入库。
* XML-RPC 方法名与参数取自官方公开示例 ``example01.py`` 与方法清单
  ``RayCiDemo_XmlRpc.xlsx`` (Demo 包内), 客户端实现只用标准库, 无需厂商二进制。

采集口径与限制
---------------------
* 曝光单位与 RayCi 一致为 **ms**, 直接读写
  ``RayCi.LiveMode.Camera.ExposureTime.*``; 写入后回读生效值, 不把请求值当真值。
* 图像取 ``RayCi.LiveMode.Data.getPreview`` (8 bit 灰度预览, 0–255) 或
  ``getPreviewRect`` (软件 ROI), 不是相机原始高位深 ADC 数据; 需要完整动态范围
  时仍应使用 RayCi 的 ``exportRaw`` / ``getFloatField``。
* ``reset_window`` 是**软件 ROI** (限制 ``getPreviewRect`` 的读取矩形), 不改变
  相机传感器 AOI; ``skip_sampling`` 仅兼容注册表签名, 本后端不启用 binning。
* 相机像元尺寸随 CinCam 型号变化, 本后端不猜测, :attr:`pixel_size_um` 保持 0。
"""

from __future__ import annotations

import http.client
import xmlrpc.client
from typing import Any, ClassVar

import numpy as np
from loguru import logger

from ao_shaping.drivers.ccd.base import AveragedFrame, BaseCamera, CameraError

DEFAULT_RAYCI_URL: str = "http://localhost:8080/"
"""RayCi XML-RPC 服务的默认地址。"""

_EXPOSURE_RPC = "RayCi.LiveMode.Camera.ExposureTime"
_DATA_RPC = "RayCi.LiveMode.Data"
_CAMERA_RPC = "RayCi.LiveMode.Camera"


class RayCiCameraError(CameraError):
    """RayCi XML-RPC 相机错误。"""


def _rpc_call(proxy: Any, dotted_method: str, *args: Any) -> Any:
    """按点分命名空间调用 XML-RPC 方法并归一化通信/服务异常。"""
    fn: Any = proxy
    try:
        for part in dotted_method.split("."):
            fn = getattr(fn, part)
        return fn(*args)
    except xmlrpc.client.Fault as exc:
        raise RayCiCameraError(
            f"RayCi XML-RPC fault {exc.faultCode}: {exc.faultString}"
        ) from exc
    except (OSError, xmlrpc.client.Error, http.client.HTTPException) as exc:
        raise RayCiCameraError(
            f"无法调用 RayCi XML-RPC 方法 {dotted_method}: {exc}。"
            "请确认 RayCi 已运行、XML-RPC 已启用且地址/端口正确。"
        ) from exc


def _list_cameras(proxy: Any) -> list[dict[str, Any]]:
    """枚举 RayCi 当前识别的相机 (按列表索引寻址)。"""
    count = int(_rpc_call(proxy, f"{_CAMERA_RPC}.getIdCamListSize", -1))
    cameras: list[dict[str, Any]] = []
    for index in range(max(count, 0)):
        item = _rpc_call(proxy, f"{_CAMERA_RPC}.getIdCamListItem", -1, index)
        if (
            not isinstance(item, dict)
            or "nIdCamHigh" not in item
            or "nIdCamLow" not in item
        ):
            raise RayCiCameraError(f"RayCi 相机列表项 {index} 结构无效: {item!r}")
        cameras.append({"index": index, **item})
    return cameras


def _select_camera_item(proxy: Any, cam_id: int) -> dict[str, Any]:
    """按索引取相机标识; 未找到时抛 :class:`ConnectionAbortedError`。"""
    cameras = _list_cameras(proxy)
    if cam_id < 0 or cam_id >= len(cameras):
        raise ConnectionAbortedError(
            f"RayCi 未找到索引 {cam_id} 的相机 (当前共 {len(cameras)} 台)"
        )
    return cameras[cam_id]


def _open_live_mode(proxy: Any, camera_item: dict[str, Any]) -> tuple[int, bool]:
    """复用已连接该相机的 LiveMode, 或新开一个; 返回 ``(doc_id, owns_doc)``。"""
    high, low = camera_item["nIdCamHigh"], camera_item["nIdCamLow"]
    for live in _rpc_call(proxy, "RayCi.LiveMode.list"):
        if not isinstance(live, dict) or "nIdDoc" not in live:
            continue
        if live.get("sName") == "not connected":
            continue
        doc_id = live["nIdDoc"]
        current = _rpc_call(proxy, f"{_CAMERA_RPC}.getIdCurrentCam", doc_id)
        if (
            isinstance(current, dict)
            and current.get("nIdCamHigh") == high
            and current.get("nIdCamLow") == low
            and current.get("sName") not in ("Video Stream", "not connected", None)
        ):
            return int(doc_id), False
    doc_id = _rpc_call(proxy, "RayCi.LiveMode.open", high, low)
    return int(doc_id), True


class RayCiCamera(BaseCamera):
    """经 RayCi XML-RPC 服务采集的 CinCam 相机后端。"""

    bit_depth: ClassVar[int | None] = 8
    pixel_size_um: ClassVar[float] = 0.0
    supports_callback_stream: ClassVar[bool] = False

    def __init__(
        self,
        cam_id: int = 0,
        exposure_time_ms: float = 20.0,
        skip_sampling: bool = False,
        *,
        url: str = DEFAULT_RAYCI_URL,
        timeout: float = 10.0,
    ) -> None:
        """配置 RayCi 连接参数 (构造期不发起网络 I/O)。

        参数:
            cam_id: 相机在 ``getIdCamListItem`` 列表中的索引。
            exposure_time_ms: 初始曝光时间 (ms)。
            skip_sampling: 兼容注册表签名; 本后端不启用 binning。
            url: RayCi XML-RPC 服务地址, 默认 ``http://localhost:8080/``。
            timeout: 单次 XML-RPC 调用的超时 (秒)。
        """
        super().__init__(
            cam_id=cam_id,
            exposure_time_ms=exposure_time_ms,
            skip_sampling=skip_sampling,
        )
        self.url = str(url)
        self.timeout = float(timeout)
        self._proxy: Any = None
        self._doc_id: int | None = None
        self._owns_live_mode: bool = False
        self._camera_name: str = ""
        self._roi: tuple[int, int, int, int] | None = None

    def _call(self, dotted_method: str, *args: Any) -> Any:
        """调用已连接 RayCi 服务的方法, 自动带上当前 ``nIdDoc``。"""
        if self._proxy is None or self._doc_id is None:
            raise RayCiCameraError("RayCi 相机未初始化, 请先调用 open()/initialize()")
        return _rpc_call(self._proxy, dotted_method, self._doc_id, *args)

    @staticmethod
    def get_cam_list(
        url: str = DEFAULT_RAYCI_URL,
        timeout: float = 10.0,
    ) -> list[dict[str, Any]]:
        """查询 RayCi 识别到的相机列表 (每项含 ``index`` / ``nIdCamHigh`` / ``nIdCamLow`` / ``sName``)。"""
        proxy = xmlrpc.client.ServerProxy(url, allow_none=True, timeout=timeout)
        return _list_cameras(proxy)

    def initialize(self) -> None:
        """连接 RayCi 服务、打开 LiveMode 并应用初始曝光。"""
        proxy = xmlrpc.client.ServerProxy(
            self.url, allow_none=True, timeout=self.timeout
        )
        try:
            camera_item = _select_camera_item(proxy, self.cam_id)
            doc_id, owns = _open_live_mode(proxy, camera_item)
            self._proxy = proxy
            self._doc_id = doc_id
            self._owns_live_mode = owns
            self._camera_name = str(camera_item.get("sName", ""))
            self.cam = proxy
            self.cam_width = int(_rpc_call(proxy, f"{_DATA_RPC}.getSizeX", doc_id))
            self.cam_height = int(_rpc_call(proxy, f"{_DATA_RPC}.getSizeY", doc_id))
            self._roi = None
            if not self._preserve_device_config and self._exposure_available():
                self._call(f"{_EXPOSURE_RPC}.setAutomatic", False)
                self.reset_exposure_time(self.exposure_time_ms)
        except Exception:
            self.cam = None
            self._proxy = None
            self._doc_id = None
            self._owns_live_mode = False
            raise

    def open(self) -> None:
        """打开相机 (:meth:`initialize` 的别名)。"""
        self.initialize()

    def open_existing_configuration(self) -> None:
        """沿用 RayCi 现有配置打开 (不写曝光 / 自动曝光 / 软件 ROI)。"""
        self._preserve_device_config = True
        try:
            self.initialize()
        finally:
            self._preserve_device_config = False

    def close(self) -> None:
        """释放本地连接; 仅关闭本实例创建的 LiveMode。"""
        if (
            self._doc_id is not None
            and self._owns_live_mode
            and self._proxy is not None
        ):
            try:
                _rpc_call(self._proxy, "RayCi.LiveMode.close", self._doc_id, True)
            except RayCiCameraError as exc:
                logger.warning("关闭 RayCi LiveMode {} 失败: {}", self._doc_id, exc)
        self.cam = None
        self._proxy = None
        self._doc_id = None
        self._owns_live_mode = False
        self._roi = None

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def _exposure_available(self) -> bool:
        """查询当前相机是否允许手动曝光。"""
        try:
            return bool(self._call(f"{_EXPOSURE_RPC}.isAvailable"))
        except RayCiCameraError:
            return False

    def get_exposure_range(self) -> tuple[float, float]:
        """回读 RayCi 曝光量程 ``(min_ms, max_ms)``。"""
        lo = float(self._call(f"{_EXPOSURE_RPC}.getMinimum"))
        hi = float(self._call(f"{_EXPOSURE_RPC}.getMaximum"))
        return lo, hi

    def get_exposure_time_ms(self) -> float:
        """回读 RayCi 生效曝光 (ms)。"""
        return float(self._call(f"{_EXPOSURE_RPC}.getExposureTime"))

    def reset_exposure_time(self, time_ms: float) -> float:
        """关闭自动曝光、写入并回读生效曝光 (ms)。"""
        self._ensure_open()
        if not self._exposure_available():
            raise RayCiCameraError("RayCi 当前相机不支持曝光控制")
        lo, hi = self.get_exposure_range()
        requested = float(time_ms)
        clamped = min(max(requested, lo), hi)
        if clamped != requested:
            logger.warning(
                "RayCi 曝光 {:.6g} ms 超出设备量程 [{:.6g}, {:.6g}], 钳制为 {:.6g} ms",
                requested,
                lo,
                hi,
                clamped,
            )
        self._call(f"{_EXPOSURE_RPC}.setAutomatic", False)
        self._call(f"{_EXPOSURE_RPC}.setExposureTime", clamped)
        effective = self.get_exposure_time_ms()
        if abs(effective - clamped) > max(1e-3, 0.01 * clamped):
            raise RayCiCameraError(
                f"RayCi 曝光写入未生效: 请求 {clamped:.6g} ms, 回读 {effective:.6g} ms"
            )
        self.exposure_time_ms = effective
        return effective

    def enable_auto_exposure(self, enable: bool = True, mode: int = 1) -> bool:
        """切换 RayCi 自动曝光; 设备不支持时返回 False。"""
        self._ensure_open()
        if not self._exposure_available():
            return False
        self._call(f"{_EXPOSURE_RPC}.setAutomatic", bool(enable))
        return True

    def get_auto_exposure_state(self) -> dict[str, Any]:
        """回读自动曝光状态; ``target`` 为本地记录值 (RayCi 无目标亮度接口)。"""
        self._ensure_open()
        return {
            "enabled": bool(self._call(f"{_EXPOSURE_RPC}.isAutomatic")),
            "mode": 1,
            "target": int(self._auto_exposure_target),
        }

    def set_auto_exposure_range(
        self,
        max_time_ms: int = 350,
        min_time_ms: int = 0,
        max_gain: int = 300,
        min_gain: int = 100,
    ) -> bool:
        """RayCi XML-RPC 无自动曝光范围写入接口, 明确返回不支持。"""
        return False

    def _full_frame_size(self) -> tuple[int, int]:
        """回读当前 LiveMode 图像尺寸 ``(width, height)``。"""
        width = int(self._call(f"{_DATA_RPC}.getSizeX"))
        height = int(self._call(f"{_DATA_RPC}.getSizeY"))
        self.cam_width, self.cam_height = width, height
        return width, height

    def get_window(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """回读当前软件 ROI ``((width, height), (center_x, center_y))``。"""
        self._ensure_open()
        width, height = self._full_frame_size()
        if self._roi is None:
            return (width, height), (width // 2, height // 2)
        x, y, rw, rh = self._roi
        return (rw, rh), (x + rw // 2, y + rh // 2)

    def reset_window(
        self,
        center: tuple[int, int] | tuple[np.intp, ...],
        size: tuple[int, int],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """设置软件 ROI (经 ``getPreviewRect`` 读取子矩形, 不改传感器 AOI)。"""
        self._ensure_open()
        width, height = self._full_frame_size()
        sw, sh = int(size[0]), int(size[1])
        if sw == 0 and sh == 0:
            self._roi = None
            return (width, height), (width // 2, height // 2)
        if sw <= 0 or sh <= 0:
            raise ValueError(f"RayCi ROI 尺寸必须为正或 (0, 0), 收到 {size!r}")
        cx, cy = int(center[0]), int(center[1])
        x = min(max(cx - sw // 2, 0), max(width - sw, 0))
        y = min(max(cy - sh // 2, 0), max(height - sh, 0))
        self._roi = (x, y, sw, sh)
        return (sw, sh), (x + sw // 2, y + sh // 2)

    def _grab_preview(self) -> np.ndarray:
        """取一帧 8-bit 灰度预览 (或软件 ROI 子矩形)。"""
        if self._roi is None:
            payload = self._call(f"{_DATA_RPC}.getPreview")
            width, height = self._full_frame_size()
        else:
            x, y, rw, rh = self._roi
            payload = self._call(f"{_DATA_RPC}.getPreviewRect", x, y, rw, rh)
            width, height = rw, rh
        raw = (
            bytes(payload.data)
            if isinstance(payload, xmlrpc.client.Binary)
            else bytes(payload)
        )
        expected = width * height
        if len(raw) != expected:
            raise RayCiCameraError(
                f"RayCi 图像字节数不符: {width}x{height} 期望 {expected}, 实际 {len(raw)}"
            )
        return np.frombuffer(raw, dtype=np.uint8).reshape((height, width)).copy()

    def get_numpy_image(
        self,
        n_sample: int = 1,
        skip_first: bool = True,
    ) -> np.ndarray:
        """采集 8-bit 预览帧, 可选跳帧与多帧平均。"""
        self._ensure_open()
        if n_sample <= 0:
            raise ValueError(f"n_sample 必须 > 0, 收到 {n_sample}")
        if skip_first:
            self._grab_preview()
        frames = [self._grab_preview() for _ in range(n_sample)]
        if n_sample == 1:
            return frames[0]
        stacked = np.stack(frames)
        return AveragedFrame(
            stacked.mean(axis=0),
            np.dtype(np.uint8),
            full_scale=self._full_scale(frames[0].dtype),
        )
