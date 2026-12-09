"""通用 USB (UVC) 相机驱动 —— OpenCV DirectShow 后端。

本驱动面向没有厂商 SDK 的 UVC 摄像头 (实测设备 ``USB2.0 PC CAMERA``,
VID_1908 / PID_2310), 经 ``cv2.VideoCapture(idx, cv2.CAP_DSHOW)`` 采集:

- **只能用索引寻址**: DirectShow 的 ``CAP_DSHOW`` 后端不接受设备显示名
  (实测按 moniker 名称打开两台相机均失败), 且索引在不同设备插拔后会漂移。
  枚举因此是「逐个索引试探」, 见 :meth:`UvcCamera.get_cam_list`。
- **曝光单位是 log2(秒)**: ``CAP_PROP_EXPOSURE = -6`` ⇒ 15.6 ms, ``0`` ⇒ 1 s。
  实测设备把请求**截断到整数档**并把越界值钳在 ``[-8, 0]`` (3.906 ms – 1000 ms):
  请求 ``-7.25`` 回读 ``-7.0``, 请求 ``-14`` / ``-12`` 都回读 ``-8.0``。
  因此「生效曝光」**必须回读设备**, 请求值不是真值 (同 issue #32 的缺陷形态)。
- **改曝光后流水线里仍有旧曝光的帧**: 实测写完后第 1~2 帧仍是上一档,
  :attr:`UvcCamera.EXPOSURE_CHANGE_DISCARD_FRAMES` (=3, 与大恒同口径) 把它排空,
  让「改曝光后的第一帧就是新曝光」成为驱动层不变量。
- **自动曝光不可读回**: ``CAP_PROP_AUTO_EXPOSURE`` 写 ``1.0`` 与写 ``0.0`` /
  ``0.25`` 确实改变了出图亮度 (实测均值 ~100 vs ~7), 但**回读恒为 -1.0**,
  无法分辨设备当前处于哪个档位。既然无法回读确认, 驱动就不声称已切换:
  :meth:`UvcCamera.enable_auto_exposure` 明确报错, 调用方改用手动曝光。
- **开窗不可靠**: 请求 352×288 / 320×240 等尺寸后, 帧被静默改成 640×360
  (属性回读同样报 640×360); 只有全帧 640×480 是真实可达的。因此
  :meth:`UvcCamera.reset_window` 只接受「全帧」请求, 其余明确报错。
- **位深恒为 8 bit**: DirectShow 交付 YUY2 / 8 bit 分量, 没有可切换档位
  (``supported_bit_depths`` 沿用基类的空元组, ``set_bit_depth`` 报错)。

OpenCV 是**可选运行时依赖**: 模块作用域不 import cv2, 缺失时
:meth:`UvcCamera.initialize` 抛带安装提示的 ``ImportError``。
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
from loguru import logger

from ao_shaping.drivers.ccd.base import AveragedFrame, BaseCamera, CameraError


class UvcCameraError(CameraError):
    """UVC 相机错误异常。"""


def _require_cv2() -> Any:
    """惰性导入 OpenCV; 缺失时给出明确的安装提示 (可选运行时依赖)。"""
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "UVC 相机后端需要 OpenCV (可选运行时依赖): "
            "pip install opencv-python-headless"
        ) from exc
    return cv2


class UvcCamera(BaseCamera):
    """经 OpenCV DirectShow 采集的通用 UVC 相机。

    示例:
        >>> with UvcCamera(cam_id=0, exposure_time_ms=20.0) as cam:
        ...     img = cam.get_numpy_image()          # uint8 (480, 640) 灰度
        ...     print(cam.get_exposure_time_ms())    # 设备回读的生效曝光 (ms)
    """

    #: DirectShow 的 ``CAP_PROP_EXPOSURE`` 单位是 log2(秒)。实测本机设备把请求
    #: 钳到 ``[-8, 0]``; DirectShow 不暴露量程特征, 这两个值是**观测到的设备
    #: 钳制边界**, 不是查询所得。
    EXPOSURE_LOG2_MIN: ClassVar[float] = -8.0
    EXPOSURE_LOG2_MAX: ClassVar[float] = 0.0

    #: 改曝光后必须排空的旧曝光帧数。实测滞后 1~2 帧 (读取一帧 ~120 ms),
    #: 取 3 与大恒 ``EXPOSURE_CHANGE_DISCARD_FRAMES`` 同口径。
    EXPOSURE_CHANGE_DISCARD_FRAMES: ClassVar[int] = 3

    #: 枚举索引的探测上限 (DirectShow 只用索引寻址, 无法按设备名枚举)。
    CAM_INDEX_PROBE_LIMIT: ClassVar[int] = 10

    def __init__(
        self,
        cam_id: int = 0,
        exposure_time_ms: float = 20.0,
        skip_sampling: bool = False,
    ):
        """初始化 UVC 相机配置 (不打开设备, 不加载 OpenCV)。

        参数:
            cam_id: DirectShow 设备索引 (不是设备名 —— 按名打开会失败)。
            exposure_time_ms: 初始曝光时间 (ms); 打开时按 log2(秒) 下发给设备,
                实际生效值以设备回读为准。
            skip_sampling: 本后端不支持 binning/skipping, 传 True 只记录警告。
        """
        super().__init__(cam_id, exposure_time_ms, skip_sampling)
        self._cap: Any = None
        self._full_frame: tuple[int, int] = (0, 0)
        if skip_sampling:
            logger.warning("UvcCamera 不支持 binning/skipping, 忽略 skip_sampling=True")

    # ------------------------------------------------------------ 生命周期
    def __enter__(self) -> UvcCamera:
        """上下文管理器入口 —— 初始化相机。"""
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """上下文管理器出口 —— 释放采集句柄。"""
        self.close()

    def initialize(self) -> None:
        """打开设备、下发初始曝光并确认帧几何。

        顺序: 打开采集 → 写曝光 (排空旧曝光帧) → 取一帧确定全帧尺寸。
        任一步失败都释放句柄并抛出, 不留下半打开的相机。

        异常:
            ImportError: 未安装 OpenCV。
            UvcCameraError: 设备打不开 / 曝光写入未生效 / 取不到帧。
        """
        cv2 = _require_cv2()
        self.close()

        backend = getattr(cv2, "CAP_DSHOW", None)
        cap = (
            cv2.VideoCapture(self.cam_id)
            if backend is None
            else cv2.VideoCapture(self.cam_id, backend)
        )
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise UvcCameraError(
                f"打不开 DirectShow 索引 {self.cam_id} 处的相机。"
                "索引在不同设备插拔后会漂移, 先用 UvcCamera.get_cam_list() "
                "确认可用索引。"
            )

        self._cap = cap
        self.cam = cap
        #: DirectShow 交付 8 bit 分量 (YUV 4:2:2 / 8 bit), 设备无位深档位可切。
        self.bit_depth = 8
        try:
            self.reset_exposure_time(self.exposure_time_ms)
            self._probe_geometry()
        except Exception:
            self.close()
            raise
        logger.info(
            "Open UVC camera {} success. width={}, height={}, exposure={}ms",
            self.cam_id,
            self.cam_width,
            self.cam_height,
            self.exposure_time_ms,
        )

    def open(self) -> None:
        """打开相机设备 (:meth:`initialize` 的别名)。"""
        self.initialize()

    def close(self) -> None:
        """释放采集句柄 (幂等)。"""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.cam = None
        self.cam_width = 0
        self.cam_height = 0
        self._full_frame = (0, 0)
        self.bit_depth = None

    def _device_open(self) -> bool:
        return self._cap is not None and bool(self._cap.isOpened())

    # ------------------------------------------------------------ 曝光
    def reset_exposure_time(self, time_ms: float) -> float:
        """写入曝光并返回**设备回读**的生效曝光 (ms)。

        ``CAP_PROP_EXPOSURE`` 是 log2(秒), 设备把请求截断到整数档并钳到
        ``[EXPOSURE_LOG2_MIN, EXPOSURE_LOG2_MAX]``。写入后回读:
        **无法确认写入生效**(回读与请求相差超过一档) 时抛错, 绝不拿请求值
        冒充设备真值 —— 那正是 issue #32 的缺陷形态。

        参数:
            time_ms: 期望曝光时间 (ms), 必须 > 0; 越界会被钳制并记录警告。

        返回:
            float: 设备回读的生效曝光 (ms)。

        异常:
            ValueError: ``time_ms`` 非正或非有限值。
            UvcCameraError: 相机未初始化 / 设备拒绝写入 / 写入未生效。
        """
        self._ensure_open()
        cv2 = _require_cv2()

        requested = float(time_ms)
        if not math.isfinite(requested) or requested <= 0.0:
            raise ValueError(f"exposure time must be > 0 ms, got {time_ms!r}")

        lo, hi = self.get_exposure_range()
        clamped = min(max(requested, lo), hi)
        if clamped != requested:
            logger.warning(
                "UVC exposure {:.6g} ms out of range, clamped to {:.6g} ms",
                requested,
                clamped,
            )

        log2_value = math.log2(clamped / 1000.0)
        if not self._cap.set(cv2.CAP_PROP_EXPOSURE, log2_value):
            raise UvcCameraError(f"设备拒绝写入曝光 (requested {log2_value:g} log2-s)")

        effective = self._read_exposure_ms()
        # 设备截断到整数档最多造成 1 档偏差; 超过 1 档说明写入根本没生效
        # (例如驱动忽略该属性、回读恒为某个常数) —— 此时报错, 不虚报真值。
        if abs(math.log2(effective / clamped)) > 1.0:
            raise UvcCameraError(
                "曝光写入未生效: 请求 "
                f"{clamped:.6g} ms ({log2_value:g} log2-s), 设备回读 "
                f"{effective:.6g} ms。该设备/驱动可能不支持 CAP_PROP_EXPOSURE。"
            )

        previous = self.exposure_time_ms
        self.exposure_time_ms = effective
        if effective != previous:
            self._discard_frames(self.EXPOSURE_CHANGE_DISCARD_FRAMES)
        return effective

    def get_exposure_time_ms(self) -> float:
        """设备回读的生效曝光 (ms) —— 曝光读取的唯一入口。"""
        self._ensure_open()
        return self._read_exposure_ms()

    def get_exposure_range(self) -> tuple[float, float]:
        """设备观测到的曝光量程 ``(min_ms, max_ms)``。

        DirectShow 不暴露量程特征, 这两个值由 :attr:`EXPOSURE_LOG2_MIN` /
        :attr:`EXPOSURE_LOG2_MAX` 的**实测钳制边界**换算而来, 不是查询结果。
        """
        return (
            1000.0 * 2.0**self.EXPOSURE_LOG2_MIN,
            1000.0 * 2.0**self.EXPOSURE_LOG2_MAX,
        )

    def _read_exposure_ms(self) -> float:
        """读 ``CAP_PROP_EXPOSURE`` (log2 秒) 并换算成 ms。"""
        cv2 = _require_cv2()
        value = float(self._cap.get(cv2.CAP_PROP_EXPOSURE))
        if not math.isfinite(value):
            raise UvcCameraError(f"曝光回读非有限值 ({value!r}), 无法确认设备状态")
        if not (self.EXPOSURE_LOG2_MIN <= value <= self.EXPOSURE_LOG2_MAX):
            raise UvcCameraError(
                f"曝光回读 {value:g} log2-s 落在观测量程 "
                f"[{self.EXPOSURE_LOG2_MIN:g}, {self.EXPOSURE_LOG2_MAX:g}] 之外, "
                "不按该值冒充生效曝光"
            )
        return 1000.0 * 2.0**value

    def _discard_frames(self, count: int) -> None:
        """排空 ``count`` 帧旧画面 (改曝光/换模式后的陈旧帧)。"""
        for _ in range(count):
            self._read_frame()

    # ------------------------------------------------------------ 取流
    def _read_frame(self) -> np.ndarray:
        """读一帧并转成灰度 ``uint8`` (保持设备交付的整数 dtype)。"""
        cv2 = _require_cv2()
        ret, frame = self._cap.read()
        if not ret or frame is None:
            raise UvcCameraError(
                f"从 DirectShow 索引 {self.cam_id} 采集帧失败 (设备掉线或流已结束)"
            )
        if frame.ndim == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif frame.ndim == 3 and frame.shape[2] == 1:
            frame = frame[:, :, 0]
        if frame.ndim != 2:
            raise UvcCameraError(
                f"不支持的帧形状 {frame.shape}; 本驱动只处理单通道或 BGR 帧"
            )
        return np.ascontiguousarray(frame)

    def _probe_geometry(self) -> None:
        """取一帧确定全帧尺寸 (DirectShow 只有全帧是可靠开窗)。"""
        frame = self._read_frame()
        self.cam_height, self.cam_width = int(frame.shape[0]), int(frame.shape[1])
        self._full_frame = (self.cam_width, self.cam_height)

    def get_numpy_image(
        self,
        n_sample: int = 1,
        skip_first: bool = True,
    ) -> np.ndarray:
        """采集灰度图像, 可选做平均。

        参数:
            n_sample: 平均的采样数, 必须 > 0。
            skip_first: 是否先丢一帧 (改曝光/开窗后的陈旧帧; 改曝光本身已由
                :meth:`reset_exposure_time` 排空 3 帧, 这里只是通用兜底)。

        返回:
            np.ndarray: 单帧为设备原始整数 dtype (``uint8``, H×W);
            多帧平均为 ``float32`` 的 :class:`AveragedFrame`, 带生效满量程。

        异常:
            ValueError: ``n_sample`` 不是正数。
            UvcCameraError: 相机未初始化或取帧失败。
        """
        self._ensure_open()
        if n_sample <= 0:
            raise ValueError("Sample count must be > 0")

        if skip_first:
            self._read_frame()

        frames = [self._read_frame() for _ in range(int(n_sample))]
        first = frames[0]
        self.cam_height, self.cam_width = int(first.shape[0]), int(first.shape[1])
        if n_sample == 1:
            return first
        return AveragedFrame(
            np.mean(frames, axis=0),
            first.dtype,
            full_scale=self._full_scale(first.dtype),
        )

    # ------------------------------------------------------------ 开窗
    def get_window(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """回读当前帧几何 ``((w, h), (cx, cy))``。

        DirectShow 不暴露 ROI 偏移量, 本后端也只支持全帧开窗, 因此中心就是
        帧中心 ``(w//2, h//2)`` —— 这是**帧的实际几何**, 不是驱动默认值。
        尚未取过帧时会先读一帧确认。

        异常:
            UvcCameraError: 相机未初始化或取帧失败。
        """
        self._ensure_open()
        if self.cam_width <= 0 or self.cam_height <= 0:
            self._probe_geometry()
        return (
            (self.cam_width, self.cam_height),
            (self.cam_width // 2, self.cam_height // 2),
        )

    def reset_window(
        self,
        center: tuple[int, int] | tuple[np.intp, ...],
        size: tuple[int, int],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """只接受「全帧」开窗请求。

        实测本机设备请求 352×288 / 320×240 / 400×300 都得到 640×360 的帧,
        请求 1920×1080 得到被放大的 1920×1080 —— DirectShow 静默改写尺寸,
        调用方无从知晓。因此这里只接受 ``size=(0, 0)`` 或打开时实测的全帧尺寸,
        其余明确报错, 不返回一个「看起来生效」的窗口。

        参数:
            center: 期望窗口中心 (x, y); 必须等于全帧中心。
            size: ``(0, 0)`` 表示全帧, 或全帧尺寸本身。

        返回:
            实际生效的 ``((width, height), (center_x, center_y))``。

        异常:
            CameraError: 相机未初始化, 或请求不是全帧 (本后端不可达)。
        """
        self._ensure_open()
        if self._full_frame == (0, 0):
            self._probe_geometry()

        width, height = self._full_frame
        requested = (int(size[0]), int(size[1]))
        target = (width, height) if requested == (0, 0) else requested
        if target != self._full_frame:
            raise CameraError(
                f"{type(self).__name__} 只支持全帧开窗: 设备可靠尺寸为 "
                f"{width}x{height}; 请求 {requested[0]}x{requested[1]} 会被 "
                "DirectShow 静默改成别的尺寸 (实测 352x288 → 640x360), "
                "故拒绝而非假装生效"
            )

        requested_center = (int(center[0]), int(center[1]))
        frame_center = (width // 2, height // 2)
        if requested_center != frame_center:
            raise CameraError(
                f"{type(self).__name__} 只支持全帧开窗, 中心必须是 "
                f"{frame_center}, 收到 {requested_center}"
            )
        return self.get_window()

    # ------------------------------------------------------------ 不支持的设备能力
    def enable_auto_exposure(self, enable: bool = True, mode: int = 1) -> bool:
        """本设备无法确认自动曝光档位 —— 明确报错。

        实测 ``CAP_PROP_AUTO_EXPOSURE`` 写 ``0.0`` / ``0.25`` / ``0.75`` / ``1.0``
        全部 ok=True 且确实改变了出图亮度 (1.0 自动 ~100 灰度, 0.0/0.25 手动 ~7),
        但**回读恒为 -1.0**, 无法分辨设备当前档位。既然无法回读确认, 就不能声称
        已切换到自动曝光的某个档位 —— 报错而不是返回一个编造的布尔值。

        异常:
            CameraError: 始终抛出 (设备不支持可验证的自动曝光控制)。
        """
        raise CameraError(
            f"{type(self).__name__} 不支持可验证的自动曝光控制: "
            "DirectShow 的 CAP_PROP_AUTO_EXPOSURE 写入后恒回读 -1.0, 无法确认档位。"
            " 用 set_exposure_ms() 手动定曝光, 或自行采集后按亮度调整。"
        )

    def get_auto_exposure_state(self) -> dict:
        """本设备无法回读自动曝光状态 —— 明确报错。"""
        raise CameraError(
            f"{type(self).__name__} 无法回读自动曝光状态: "
            "CAP_PROP_AUTO_EXPOSURE 恒回读 -1.0, 返回一个固定 dict 等于编造设备状态"
        )

    def set_auto_exposure_range(
        self,
        max_time_ms: int = 350,
        min_time_ms: int = 0,
        max_gain: int = 300,
        min_gain: int = 100,
    ) -> bool:
        """本设备不支持自动曝光范围 —— 明确报错。"""
        raise CameraError(
            f"{type(self).__name__} 不支持自动曝光范围: "
            "设备没有可写/可回读的自动曝光档位"
        )

    def set_auto_exposure_target(self, target: int) -> int:
        """本设备没有 SDK 侧目标亮度特征。

        异常:
            NotImplementedError: 始终抛出 (与 ffmpeg / image_folder 同口径:
                能力缺失, 不是「设了没生效」)。
        """
        raise NotImplementedError(
            f"{type(self).__name__} 没有 SDK 侧自动曝光目标亮度特征"
        )

    # ------------------------------------------------------------ 枚举
    @staticmethod
    def get_cam_list() -> list[int]:
        """逐个索引探测可用的 DirectShow 相机。

        DirectShow 后端只能按索引打开 (按设备名打开实测均失败), 索引在不同设备
        插拔后会漂移, 所以「列表」就是「当前可用索引」。

        返回:
            可用的设备索引列表 (每个索引都会真实打开一次再释放)。
        """
        cv2 = _require_cv2()
        backend = getattr(cv2, "CAP_DSHOW", None)
        devices: list[int] = []
        for index in range(UvcCamera.CAM_INDEX_PROBE_LIMIT):
            cap = None
            try:
                cap = (
                    cv2.VideoCapture(index)
                    if backend is None
                    else cv2.VideoCapture(index, backend)
                )
                if cap is not None and cap.isOpened():
                    devices.append(index)
            # policy: 枚举要试探每个索引; 打开失败 = 该索引没有设备, 异常类型由
            # 第三方 cv2 决定, 不可枚举, 因此保留宽泛捕获。
            except Exception:
                logger.debug("DirectShow 索引 {} 探测异常, 视为无设备", index)
            finally:
                if cap is not None:
                    cap.release()
        return devices
