"""相机驱动基类接口。"""

from __future__ import annotations
from abc import ABC, abstractmethod
import threading
from typing import Any, Callable, ClassVar, Sequence

import numpy as np
from loguru import logger


class AveragedFrame(np.ndarray):
    """Float camera counts with the source pixel format's saturation level."""

    full_scale: float

    def __new__(
        cls,
        values: np.ndarray,
        source_dtype: np.dtype,
        full_scale: float | None = None,
    ) -> "AveragedFrame":
        frame = np.asarray(values, dtype=np.float32).view(cls)
        #: 默认按源 dtype 推导满量程; 但**某些后端 dtype 与位深不符**
        #: (大恒 MONO12 帧 dtype 是 uint16, 真实满量程 4095 而非 65535),
        #: 此时必须由后端显式传入生效位深的满量程, 否则一切按满量程折算的
        #: 判据 (自动曝光峰值、饱和保护) 都错量纲。
        frame.full_scale = float(full_scale) if full_scale is not None else float(
            np.iinfo(source_dtype).max
        )
        return frame

    def __array_finalize__(self, obj: object) -> None:
        self.full_scale = getattr(obj, "full_scale", 255.0)


class CameraError(Exception):
    """相机错误异常的基类。"""

    pass


class BaseCamera(ABC):
    """相机驱动的抽象基类。

    所有相机驱动都应继承本类并实现其中的抽象方法。本类提供上下文管理器支持,
    以便自动清理资源。

    单位与约定
    ---------------------
    * 曝光时间: Python 层统一用**毫秒 (ms)**。
      部分 SDK (大恒 gxipy、MIICAM) 内部用**微秒 (µs)**;
      各实现必须在 SDK 边界换算 (写入时 `ms * 1000 -> µs`,
      读取时 `µs / 1000 -> ms`)。
    * 曝光契约 (基类提供默认实现, 后端按需覆写):
      :meth:`get_exposure_time_ms` 读**生效**曝光 (有设备回读的后端必须覆写,
      否则静默退回缓存 = issue #32); :meth:`get_exposure_range` 给量程
      ``(min_ms, max_ms)``; :meth:`set_auto_exposure_target` 设 SDK 目标亮度;
      :meth:`auto_exposure` 是统一的自动曝光入口, ``target_max`` / ``tolerance``
      一律 **0-255 灰度**。调用方一律走这四个入口, 不要再读
      ``exposure_time_ms`` 缓存、也不要按后端分支。
    * 亮度: 原始像素值; dtype 取决于位深
      (通常是 ``uint8`` 或 ``uint16``)。
    * ROI 窗口: ``(width, height)`` 与 ``(center_x, center_y)``, 单位像素。
    * 像元尺寸: :attr:`pixel_size_um`, 单位**微米 (µm)**, 是**类属性** ——
      它由型号决定, 与实例状态无关。``0`` 表示该后端不提供或尚未登记。
    """

    #: 传感器像元边长 (µm)。0 = 未知或不适用。
    #:
    #: 子类按型号给出: 大恒从型号配置/已知型号表解析 (见
    #: :mod:`ao_shaping.drivers.ccd.pixel_size`), MiiCam 写死 2.9, 仿真后端给出
    #: 孪生口径。**调用方不得再硬编码数值**, 需要像元尺寸时读本属性 (或走
    #: :meth:`require_pixel_size_um` 拿到带根因的报错)。
    pixel_size_um: float = 0.0

    #: 后端是否提供原生推流回调 (MiiCam)。``False`` 时 :meth:`start_stream` 用
    #: 后台线程轮询 :meth:`get_numpy_image` 产帧 (Daheng / ffmpeg / 仿真等)。
    supports_callback_stream: bool = False

    #: 轮询取流两次抓帧之间的额外间隔 (秒); 0 表示由 ``get_numpy_image`` 自身的
    #: 阻塞/曝光时间限速。后端若一次性返回缓存帧, 可调大以避免空转。
    stream_poll_interval_s: float = 0.0

    #: 后端可选的位深集合 (bit); 空元组 = 该后端**不提供**位深选择。
    #:
    #: 位深决定帧的 dtype 与满量程 (12 bit 是 ``uint16`` 只填低 12 位), 所以它是
    #: **采集契约的一部分** 而不是驱动内部细节: 饱和判据、线性度、峰值统计都按
    #: 满量程折算, 拿到错位深就等于拿错量纲。实现方在这里登记设备真能切出的档位。
    supported_bit_depths: ClassVar[tuple[int, ...]] = ()

    #: 当前**生效**位深 (bit); ``None`` = 后端不提供位深选择, 或设备尚未打开。
    #:
    #: 类级默认 ``None``, 实例由后端在 ``open()`` / :meth:`set_bit_depth` 里写入
    #: **设备回读真值** (不是请求值 —— SDK 对 ``PixelFormat`` 的写入可能被静默保留
    #: 旧值, 同 ``IntFeature.set`` 的坑)。调用方一律读本属性, 不要读驱动私有缓存。
    #: 位深是**满量程的唯一来源** (issue #246): 一切满量程折算取值经
    #: :meth:`_full_scale` / :meth:`effective_full_scale`, 不按帧 dtype 推导。
    bit_depth: int | None = None

    # 取流线程状态 (惰性初始化; 未覆写 __init__ 的后端也能直接用 start_stream)
    _stream_thread: threading.Thread | None = None
    _stream_stop: threading.Event | None = None

    #: 是否正在以「沿用设备现有配置」的方式打开。由
    #: :meth:`open_existing_configuration` 临时置真, 硬件后端在 ``initialize`` 内
    #: 据此跳过曝光 / 自动曝光 / ROI / 增益等配置写入。默认假 = 旧 ``open()`` 行为。
    _preserve_device_config: bool = False

    def __init__(
        self,
        cam_id: int = 0,
        exposure_time_ms: float = 20.0,
        skip_sampling: bool = False,
    ):
        """初始化相机配置。

        参数:
            cam_id: 相机设备索引。
            exposure_time_ms: 初始曝光时间, 单位毫秒。
                各驱动共同的合法范围: ``0.011 ms`` 到
                ``10000 ms``。硬件支持时也允许亚毫秒值。
            skip_sampling: 是否启用 binning/skipping 以加快采集。
        """
        self.cam_id = int(cam_id)
        self.exposure_time_ms = float(exposure_time_ms)
        self.skip_sampling = skip_sampling

        self.cam = None
        self._sn: str | None = None
        self.cam_width: int = 0
        self.cam_height: int = 0
        self._stream_thread: threading.Thread | None = None
        self._stream_stop: threading.Event | None = None

    def __enter__(self):
        """上下文管理器入口 —— 初始化相机。"""
        self.initialize()
        return self

    def _ensure_open(self, detail: str = "camera not initialized") -> None:
        """设备未初始化 ⇒ 抛 :class:`CameraError`。

        取代此前散在三个驱动里的 ``assert self.cam, "camera not initialized"``:
        它校验的是**外部设备状态** (``initialize()`` 是否真的成功), 而 `assert` 在
        ``python -O`` 下被整条移除 —— 之后就是拿空句柄去调 SDK。SLM 侧早已有同一
        范式 (``Santec._ensure_open``), 这里是相机侧的对应入口。
        """
        if not self._device_open():
            raise CameraError(detail)

    def _device_open(self) -> bool:
        """设备是否已初始化。用 ``cv2`` 视频流 / 图像序列回放等后端时覆写本方法。"""
        return self.cam is not None

    # ------------------------------------------------------------ 取流 (GUI 用)
    def start_stream(self, on_frame: Callable[[np.ndarray], None] | None = None) -> None:
        """启动后台取流, 每来一帧调用 ``on_frame(img)``。

        默认实现用**轮询线程**: 反复调用 :meth:`get_numpy_image` (单帧, 不丢首帧),
        因此任何实现了抽象 ``get_numpy_image`` 的后端都零改动可用。原生支持回调
        推流的后端 (``supports_callback_stream=True``, 目前是 MiiCam) 应覆写本方法,
        避免多一层线程与抓帧延迟。

        回调运行在取流线程里, 必须保持轻量: 只入信箱, 不做分析, 不回头调 SDK。

        参数:
            on_frame: 帧回调, 签名 ``(img)``。``None`` 表示只启动流。
        """
        if self._stream_thread is not None and self._stream_thread.is_alive():
            return
        self._ensure_open()
        stop = threading.Event()
        thread = threading.Thread(
            target=self._stream_loop,
            args=(on_frame, stop),
            name=f"{type(self).__name__}-stream",
            daemon=True,
        )
        self._stream_stop = stop
        self._stream_thread = thread
        thread.start()

    def stop_stream(self) -> None:
        """停止 :meth:`start_stream` 启动的取流线程 (幂等)。"""
        stop = getattr(self, "_stream_stop", None)
        thread = getattr(self, "_stream_thread", None)
        self._stream_stop = None
        self._stream_thread = None
        if stop is not None:
            stop.set()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5.0)

    def _stream_loop(
        self,
        on_frame: Callable[[np.ndarray], None] | None,
        stop: threading.Event,
    ) -> None:
        """轮询取流循环 (基类默认实现)。"""
        interval = max(0.0, float(getattr(self, "stream_poll_interval_s", 0.0) or 0.0))
        while not stop.is_set():
            try:
                img = self.get_numpy_image(1, skip_first=False)
            # policy: 单帧抓取失败不能让取流线程退出 (否则界面永久停帧), 限流后继续
            except Exception:  # policy: 后端 SDK 异常类型不可枚举
                logger.exception("{} 轮询取流失败, 200ms 后重试", type(self).__name__)
                stop.wait(0.2)
                continue
            if on_frame is not None:
                try:
                    on_frame(img)
                # policy: 用户回调异常绝不能打死取流线程
                except Exception:  # policy: 同上
                    logger.exception("帧回调 (on_frame) 抛出异常, 已忽略")
            if interval > 0.0:
                stop.wait(interval)

    def set_exposure_ms(self, time_ms: float) -> float:
        """设置曝光 (ms) 并返回生效值 —— 采集中改曝光的安全入口。

        默认委托 :meth:`reset_exposure_time`。MiiCam 覆写为「回调流存续期间单次
        Stop→put→Start」的快速通道; Daheng 等支持运行中写曝光的后端用默认实现
        即可 (其 ``reset_exposure_time`` 会自行消费陈旧帧)。
        """
        return self.reset_exposure_time(time_ms)

    # ------------------------------------------------------------ 曝光契约
    #: 跨后端通用的曝光量程回落 (后端既不暴露 SDK 量程, 也没有 min/max 属性时)。
    DEFAULT_EXPOSURE_RANGE_MS: ClassVar[tuple[float, float]] = (0.011, 10_000.0)

    #: 自动曝光统一契约的默认档位 (0-255 灰度), 见 :meth:`auto_exposure`。
    AUTO_EXPOSURE_TARGET_MAX: ClassVar[float] = 40.0
    AUTO_EXPOSURE_TOLERANCE: ClassVar[float] = 5.0
    AUTO_EXPOSURE_MAX_ITERATIONS: ClassVar[int] = 20
    AUTO_EXPOSURE_N_SAMPLE: ClassVar[int] = 1

    #: 比例环单步放大上限 —— 三个实现 (基类 / 大恒 / MiiCam) 必须一致, 否则
    #: 「同一个 target 在不同后端上收敛到不同曝光」无法解释。
    AUTO_EXPOSURE_MAX_RATIO: ClassVar[float] = 3.0

    #: SDK 自动曝光目标亮度的记录值 (0-255 灰度)。**类属性**: 没调用过
    #: ``super().__init__`` 的后端 (大恒) 也能安全读写。
    _auto_exposure_target: int = 0

    def get_exposure_time_ms(self) -> float:
        """当前**生效**的曝光时间 (ms) —— 曝光契约的唯一读取入口。

        🔴 返回值必须是**设备真正在用**的曝光, 不是原始请求。两个硬件后端都
        把请求钳制并量化到整数微秒后才下发 SDK (大恒 ``ExposureTime.set(int(ms*1000))``、
        MiiCam ``put_ExpoTime(int(ms*1000))``), 拿未经量化的缓存当回读, 就是在虚报
        一个设备并未使用的曝光 (issue #32)。

        基类只能读驱动侧缓存 —— **有设备回读能力的后端必须覆写本方法**:

        * ``DahengCamera``: 读 GenICam ``ExposureTime`` 特征 (设备真值);
        * ``MIICamera``: SDK 无可靠 getter, 返回**已钳制 + 量化**的缓存。

        没实现本方法的后端会静默退回缓存, 那正是 issue #32 的缺陷形态。

        返回:
            float: 生效曝光, 单位毫秒。

        异常:
            CameraError: 后端连 ``exposure_time_ms`` / ``exposure_time`` 缓存都没有。
        """
        for attr in ("exposure_time_ms", "exposure_time"):
            value = getattr(self, attr, None)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        raise CameraError(
            f"{type(self).__name__} 没有可读的曝光时间: 既未实现 "
            "get_exposure_time_ms(), 也没有 exposure_time_ms / exposure_time 缓存。"
        )

    def get_exposure_range(self) -> tuple[float, float]:
        """设备支持的曝光范围 ``(min_ms, max_ms)``。

        基类读后端的 ``min_exposure_ms`` / ``max_exposure_ms`` (MiiCam / SimPibCCD
        提供), 都没有时回落到 :attr:`DEFAULT_EXPOSURE_RANGE_MS`。
        有 SDK 量程特征的后端 (大恒) 覆写本方法返回**设备真值**。
        """
        lo = getattr(self, "min_exposure_ms", None)
        hi = getattr(self, "max_exposure_ms", None)
        if (
            isinstance(lo, (int, float))
            and isinstance(hi, (int, float))
            and not isinstance(lo, bool)
            and not isinstance(hi, bool)
            and float(hi) > float(lo) > 0.0
        ):
            return float(lo), float(hi)
        return self.DEFAULT_EXPOSURE_RANGE_MS

    def set_auto_exposure_target(self, target: int) -> int:
        """设置 SDK 自动曝光的目标亮度 (0-255 灰度), 返回**生效**值。

        基类没有可写的 SDK 特征, 只做驱动侧记录 (``get_auto_exposure_state`` 会
        把它报出去)。后端有对应特征时必须覆写: 大恒写 ``ExpectedGrayValue``,
        MiiCam 写 ``put_AutoExpoTarget`` 并钳到该 SDK 的 16-220。
        不支持自动曝光的回放型后端 (ffmpeg / image_folder) 覆写为抛
        :class:`NotImplementedError` —— 那是能力缺失, 不是「设了没生效」。

        参数:
            target: 目标亮度 (0-255 灰度), 越界会被钳制。

        返回:
            int: 实际生效的目标值。
        """
        value = int(round(float(target)))
        clamped = int(max(0, min(255, value)))
        if clamped != value:
            logger.warning(
                "auto exposure target {} 越界, 钳制到 {}", value, clamped
            )
        self._auto_exposure_target = clamped
        return clamped

    def _full_scale(self, source_dtype: np.dtype | type | None = None) -> float:
        """当前**生效位深**对应的满量程 (8/12/16 bit → 255/4095/65535)。

        优先级: bit_depth (设备回读真值) > source_dtype 的整数上限 > 255.0。

        位深是满量程的唯一来源 (issue #246): 部分后端的帧 dtype 与生效位深不符
        (大恒 MONO12 帧 dtype 是 ``uint16``, 真实满量程 4095 而非 65535), 按
        dtype 推导会得到错量纲, 因此设备回读的位深永远优先。
        """
        if self.bit_depth is not None:
            return float((1 << int(self.bit_depth)) - 1)
        if source_dtype is not None:
            try:
                # 非整数 dtype (float32 多帧均值等) 没有整数上限, 落入兜底。
                return float(np.iinfo(source_dtype).max)
            except ValueError:
                pass
        # ``DETECTOR_FULL_SCALE`` 在 common.py, 而 common 会 import base ——
        # 只能函数体内局部 import, 与本文件其它局部 import 的风格一致。
        from ao_shaping.drivers.ccd.common import DETECTOR_FULL_SCALE

        return float(DETECTOR_FULL_SCALE)

    def effective_full_scale(self, img: np.ndarray) -> float:
        """一帧的生效满量程: 帧上的显式标注 (AveragedFrame.full_scale) 优先,
        否则按本相机生效位深解析 (绝不按 img.dtype, 多帧均值恒为 float32)。

        帧标注优先于位深是刻意的: 标注是采集时刻写下的**实测**饱和值 (融合图
        在换位深/多档混合时无法用单一位深表达), 比位深推算更可信。
        """
        explicit = getattr(img, "full_scale", None)
        if explicit is not None:
            return float(explicit)
        return self._full_scale(getattr(img, "dtype", None))

    def _auto_exposure_peak(self, img: np.ndarray) -> float:
        """把一帧的峰值折算到 **0-255 灰度** —— 自动曝光契约的量纲。

        ``target_max`` / ``tolerance`` 按定义是 0-255 灰度, 但 8/12/16-bit 后端的
        原始帧峰值分别封顶在 255/4095/65535, 直接拿来和目标比会让高位深后端
        「peak 恒大于 high」而把曝光一路压到下限。满量程从
        :class:`AveragedFrame` 的 ``full_scale`` (或多帧均值推断) 取得 ——
        绝不用 ``img.dtype``, 因为多帧平均后 dtype 恒为 ``float32``。

        三个自动曝光实现 (基类通用环 / 大恒 / MiiCam) 必须走同一个折算入口,
        否则「同一个 target 在不同后端上收敛到不同曝光」无法解释。
        位深未知的后端仍退回帧标注/dtype (见 :meth:`_full_scale`)。

        参数:
            img: 采集到的帧 (uint8 / uint16 / 多帧均值 ``AveragedFrame`` 皆可)。

        返回:
            float: 折算到 0-255 灰度的峰值。
        """
        from ao_shaping.drivers.ccd.common import normalize_peak_to_gray

        return normalize_peak_to_gray(img, full_scale=self.effective_full_scale(img))

    def auto_exposure(
        self,
        target_max: float = AUTO_EXPOSURE_TARGET_MAX,
        tolerance: float = AUTO_EXPOSURE_TOLERANCE,
        twice_valid: bool = True,
        max_iterations: int = AUTO_EXPOSURE_MAX_ITERATIONS,
        n_sample: int = AUTO_EXPOSURE_N_SAMPLE,
    ) -> np.ndarray:
        """统一自动曝光契约的**通用**实现 (比例迭代)。

        两个硬件后端 (:meth:`DahengCamera.auto_exposure` /
        :meth:`MIICamera.auto_exposure`) 覆写本方法以加入各自 SDK 的行为
        (大恒的 ``ExposureAuto="Once"`` 快路径、MiiCam 的 Stop→set→Start 节奏),
        但**参数与语义完全一致**, 调用方不需要按后端分支:

        * ``target_max`` / ``tolerance`` 一律是 **0-255 灰度** (与 SDK
          ``ExpectedGrayValue`` 及历史 ``autoset_exposure_time_ms`` 一致, **不是 0-1**);
          16-bit 帧按其满量程折算到同一量纲, 因此 ``target_max=40`` 在 uint8 与
          uint16 后端上代表同一个亮度;
        * ``twice_valid=True`` 需要**连续两次**落入 ``target±tolerance`` 才收敛;
        * 返回**调整后采集到的那一帧** (不重拍)。

        单步调整 ``new = exp * target / peak``, 放大上限
        :attr:`AUTO_EXPOSURE_MAX_RATIO`; 到量程边界仍不达标时记 warning 并以边界
        曝光退出 (不空转到 ``max_iterations``)。

        本方法**绝不调用** ``common.auto_exposure`` —— 那个 helper 的职责是「有原生
        实现就委托给后端」, 反向调用会构成无限递归。

        参数:
            target_max: 目标峰值亮度 (0-255 灰度)。
            tolerance: 峰值容差 (0-255, 绝对值), 必须 > 0。
            twice_valid: 是否要求连续两次命中才收敛。
            max_iterations: 最大迭代次数 (至少 1 次测量)。
            n_sample: 每次估计峰值的采样帧数。

        返回:
            np.ndarray: 收敛 (或退出) 时采集到的图像。

        异常:
            ValueError: ``tolerance <= 0``。
            CameraError: 相机未初始化。
        """
        self._ensure_open()
        if tolerance <= 0:
            raise ValueError("tolerance must be > 0")

        target_val = float(target_max)
        low = int(max(target_val - tolerance, 10))
        high = int(min(target_val + tolerance, 254))
        min_exp, max_exp = self.get_exposure_range()
        min_exp, max_exp = float(min_exp), float(max_exp)

        logger.info(
            "Auto exposure start: target={:.0f}±{:.0f} (range=[{}, {}]ms, max_iter={})",
            target_val,
            tolerance,
            min_exp,
            max_exp,
            max_iterations,
        )

        img = self.get_numpy_image(n_sample, skip_first=True)
        twice_ok = False
        for i in range(max(1, int(max_iterations))):
            peak = self._auto_exposure_peak(img)

            if low <= peak <= high:
                if twice_ok or not twice_valid:
                    logger.info(
                        "Auto exposure converged at iter {}: exp={:.4f}ms, max={:.1f}",
                        i + 1,
                        self.get_exposure_time_ms(),
                        peak,
                    )
                    return img
                twice_ok = True
            else:
                twice_ok = False
                current = self.get_exposure_time_ms()
                if current <= 0:
                    break
                ratio = min(target_val / max(peak, 1.0), self.AUTO_EXPOSURE_MAX_RATIO)
                requested = float(np.clip(current * ratio, min_exp, max_exp))
                if abs(requested - current) < 1e-9:
                    break
                # 用**生效值**判边界: 后端会把请求钳到设备量程, 拿请求值比较会
                # 在「请求 = min 但设备钳到 > min」时永不退出。
                applied = float(self.set_exposure_ms(requested))
                if applied <= min_exp and peak > high:
                    logger.warning(
                        "target brightness {:.0f} unreachable (peak {:.1f}); "
                        "exposure forced to min",
                        target_val,
                        peak,
                    )
                    break
                if applied >= max_exp and peak < low:
                    logger.warning(
                        "target brightness {:.0f} unreachable (peak {:.1f}); "
                        "exposure forced to max",
                        target_val,
                        peak,
                    )
                    break

            img = self.get_numpy_image(n_sample, skip_first=True)

        logger.info(
            "Auto exposure finished: exp={:.3f}ms, max={:.1f}",
            self.get_exposure_time_ms(),
            # 与循环内判据同量纲 (0-255 灰度): 直接打印原始峰值会让 uint16 /
            # AveragedFrame 后端的日志比 target_max 大约 257 倍, 无法核对收敛。
            self._auto_exposure_peak(img),
        )
        return img

    def require_pixel_size_um(self) -> float:
        """返回像元边长 (µm); 未提供时抛 :class:`CameraError`。

        返回 ``0`` 比抛异常危险得多: 调用方会拿它去乘像素坐标, 得到 0 的物理尺寸,
        然后在几何校验里报一个与根因无关的错 (或静默算出 0 焦距)。这里直接把根因
        和补救办法说出来。
        """
        value = float(getattr(self, "pixel_size_um", 0.0) or 0.0)
        if not (value > 0.0):
            raise CameraError(
                f"{type(self).__name__} 没有可用的像元尺寸 (pixel_size_um={value:g})。"
                "大恒相机请登记型号像元尺寸: "
                "python -m ao_shaping.drivers.ccd.pixel_size --prompt; "
                "其它后端请显式设置 pixel_size_um。"
            )
        return value

    @property
    def serial_number(self) -> str | None:
        """设备序列号 (驱动回读真值); 未知 / 未打开时为 ``None``。

        暗帧、像元尺寸之外的按序列号存档数据 (见 :mod:`ao_shaping.drivers.ccd.dark_frames`)
        一律以本属性为匹配键。基类读后端在 ``open()`` 时写入的 ``_sn``; 有更可靠
        序列号来源的后端可以覆写本属性。
        """
        return getattr(self, "_sn", None)

    def load_dark_frames(self, *, rel_tol: float = 0.02):
        """载入本相机序列号对应的暗帧配置集。

        按 :attr:`serial_number` 从 ``<CCD_CONFIG_DIR>/ccd/<serial>/darks`` 读取;
        目录/清单不存在时返回**空集** (可经 ``bool(set)`` 判断), 格式错误则报错。
        ``rel_tol`` 保留给曝光匹配约定 (:meth:`get_dark_frame`), 加载本身不过滤曝光。

        Raises:
            CameraError: 相机没有序列号, 无法确定该用哪一档暗帧配置。
        """
        serial = self.serial_number
        if not serial:
            raise CameraError(
                f"{type(self).__name__} 没有可用的序列号 (serial_number={serial!r}), "
                "无法按序列号匹配暗帧; 请先 open() 让驱动回读序列号, "
                "或在采集端用 --serial 显式指定。"
            )
        from ao_shaping.drivers.ccd.dark_frames import load_dark_frames as _load

        return _load(serial)

    def get_dark_frame(
        self,
        exposure_ms: float,
        *,
        rel_tol: float = 0.02,
        allow_nearest: bool = False,
    ):
        """按当前曝光取本相机的暗帧 (默认只接受同曝光, 不隐式跨曝光套用)。

        ``allow_nearest=True`` 时退到最接近的一档, 调用方需自行承担跨曝光偏置风险。
        返回 ``None`` 表示没有可用暗帧 (空集或曝光不匹配)。
        """
        serial = self.serial_number
        if not serial:
            return None
        from ao_shaping.drivers.ccd.dark_frames import load_dark_frame as _load_one

        return _load_one(
            serial,
            exposure_ms,
            rel_tol=rel_tol,
            allow_nearest=allow_nearest,
        )

    def dark_subtractor(
        self,
        exposure_ms: float,
        *,
        allow_nearest: bool = False,
    ):
        """取本相机当前曝光档的暗场扣减器 (见 :mod:`ao_shaping.tools.ccd.dark_subtract`)。

        无可用暗帧 (无序列号 / 无同曝光档 / 未允许外推) 返回 ``None``, 调用方应回退中值背景。
        函数体内惰性导入 tools 层, 避免 drivers <-> tools 循环导入。
        """
        from ao_shaping.tools.ccd.dark_subtract import DarkFieldSubtractor

        return DarkFieldSubtractor.from_camera(
            self,
            exposure_ms,
            allow_nearest=allow_nearest,
        )

    def set_bit_depth(self, bits: int) -> int:
        """切换输出位深 (bit), 返回**设备生效**的位深。

        基类默认**不提供**该能力: 没有登记 :attr:`supported_bit_depths` 的后端
        (ffmpeg / image_folder / 通用仿真) 在这里抛 :class:`CameraError`, 而不是把
        请求值当成生效值静默返回 —— 位深错了, 满量程与饱和判据就全错了。
        位深是**满量程的唯一来源** (issue #246): 生效值写入 :attr:`bit_depth` 后,
        一切满量程折算经 :meth:`_full_scale` / :meth:`effective_full_scale` 取值,
        不按帧 dtype 推导 (高位置深帧常被塞进 ``uint16`` 容器, dtype 并不可信)。

        覆写方的契约 (与曝光契约同源: 请求值不等于生效值):

        1. 只接受 :attr:`supported_bit_depths` 里的档位, 其余**报错**而不是回落;
        2. 写入设备后必须**回读真值** (SDK 可能静默保留旧 ``PixelFormat``, 同
           ``IntFeature.set`` 的坑);
        3. 把回读到的真值写进 :attr:`bit_depth` 并返回;
        4. 档位真的变了之后消费掉流水线里残留的旧格式帧 (同改曝光的
           ``EXPOSURE_CHANGE_DISCARD_FRAMES`` 纪律), 使「换位深后的第一帧就是新格式」。

        参数:
            bits: 请求位深 (bit)。

        返回:
            int: 设备实际生效的位深。

        抛出:
            CameraError: 该后端不支持位深选择。
        """
        raise CameraError(
            f"{type(self).__name__} does not support bit depth selection "
            f"(supported_bit_depths={tuple(self.supported_bit_depths)})"
        )

    # --- 触发接口 (后端能力; 基类只定契约, 默认不支持) -------------------
    # 触发开启后不再连续曝光: 每一帧都由外部信号或 trigger_software() 发起。
    # 基类一律抛 CameraError 而不是静默 no-op: 调用方不能把「设了没生效」误当成
    # 已经进入同步采集。支持的后端 (大恒) 覆写并回读设备真值校验。

    def set_trigger_mode(self, enabled: bool) -> None:
        """启用 (True) 或关闭 (False) 触发采集。

        开启后 :meth:`get_numpy_image` 只在收到触发时拿到一帧; 关闭则恢复
        连续采集。建议先设好曝光/位深再开触发: 改曝光后的丢帧不变量仍需
        取到帧才能完成, 在触发模式下会等待下一次触发。

        抛出:
            CameraError: 后端不支持触发。
        """
        raise CameraError(f"{type(self).__name__} does not support trigger mode")

    def set_trigger_source(self, source: str) -> None:
        """选择触发源, 如 ``"software"`` / ``"line0"`` / ``"line2"`` / ``"line3"``。

        抛出:
            CameraError: 后端不支持触发, 或触发源不在设备支持列表内。
        """
        raise CameraError(f"{type(self).__name__} does not support trigger source")

    def set_trigger_activation(self, rising: bool) -> None:
        """选择硬件触发的有效边沿: True=上升沿, False=下降沿。

        抛出:
            CameraError: 后端不支持触发边沿选择。
        """
        raise CameraError(f"{type(self).__name__} does not support trigger activation")

    def trigger_software(self) -> None:
        """发一次软件触发 (须先开启触发且触发源设为 software)。

        抛出:
            CameraError: 后端不支持软件触发。
        """
        raise CameraError(f"{type(self).__name__} does not support software trigger")

    @abstractmethod
    def __exit__(self, exc_type, exc_value, traceback):
        """上下文管理器出口 —— 清理相机资源。

        各实现应关闭相机并释放资源。
        """
        pass

    @abstractmethod
    def initialize(self) -> None:
        """初始化相机设备。

        本方法应当:
        1. 关闭此前已打开的相机设备。
        2. 按 cam_id 查找并打开指定相机。
        3. 设置初始曝光时间、增益与像素格式。
        4. 若 skip_sampling 为 True, 配置分辨率与 binning。
        5. 启动数据流。

        异常:
            ConnectionAbortedError: 未找到相机设备。
            CameraError: 相机初始化失败。
        """
        pass

    @abstractmethod
    def open(self) -> None:
        """打开相机设备 (initialize 的别名)。

        这是给不使用上下文管理器的调用方准备的显式方法。

        契约: 成功返回 ``None``; 失败抛异常并携带具体信息
        (``ConnectionAbortedError`` 未找到设备 / ``CameraError`` 初始化失败)。
        """
        pass

    def open_existing_configuration(self) -> None:
        """打开相机并**沿用设备现有配置** (不写曝光 / 自动曝光 / ROI / 增益)。

        基类默认**明确报不支持**, 而不是委托 :meth:`open`: 大多数真实后端的
        ``open()`` 自身就会写曝光/开窗/自动曝光, 若默认实现调 ``open()`` 再声称
        「保留配置」, 调用方会被骗 —— 设备配置实际已被驱动改写。因此只有**真的
        不写采集配置**的后端才覆写本方法, 并且必须以测试证明其 ``open()`` 路径
        不触发曝光/ROI 写入 (例如 Daheng / MIICam 用临时 ``_preserve_device_config``
        标记在 ``initialize`` 内跳过配置写入, 只保留必要触发复位、开流与属性回读,
        ``try/finally`` 保证标记在失败路径也复位)。

        契约: 覆写实现成功返回 ``None``; 失败抛与 :meth:`open` 相同的异常。打开后
        曝光等参数应经 :meth:`get_exposure_time_ms` / :meth:`get_window` 读取设备
        真值, 而不是驱动构造参数。

        异常:
            CameraError: 本后端未实现「保留现有配置打开」。
        """
        raise CameraError(
            f"{type(self).__name__} does not support opening with the existing "
            "device configuration (open() would rewrite exposure/ROI); "
            "override open_existing_configuration() with a real preserve path"
        )

    def get_window(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """回读设备当前 ROI 窗口, 返回 ``((width, height), (cx, cy))``。

        这是 :meth:`reset_window` 的读取侧: 应用打开相机后需要显示设备现有开窗,
        不能拿驱动默认值冒充。默认实现抛 :class:`CameraError` —— 后端若没有可信的
        窗口回读能力 (例如只有 ``put_Size`` 而没有偏移量回读), 必须明确报不支持。

        异常:
            CameraError: 后端不支持窗口回读, 或相机未初始化。
        """
        raise CameraError(
            f"{type(self).__name__} does not support reading the ROI window "
            "from the device"
        )

    @abstractmethod
    def close(self) -> None:
        """关闭相机设备并释放资源。"""
        pass

    @abstractmethod
    def reset_exposure_time(self, time_ms: float) -> float:
        """设置相机曝光时间。

        曝光时间在 Python 层用**毫秒 (ms)** 表示。写入硬件时, 各实现可能需要先
        换算成 SDK 的原生单位 (通常是微秒)。

        部分相机 (如 MIICAM) 在拉流期间改曝光需要走 ``Stop -> set -> Start``
        循环; 改动后的第一帧可能是陈旧帧, 因此调用方应丢弃它
        (``skip_first=True``)。

        参数:
            time_ms: 新的曝光时间, 单位毫秒。
                典型合法范围: ``0.011 ms`` 到 ``10000 ms``。
                超出硬件范围的值应被钳制。

        返回:
            float: 实际设定的曝光时间, 单位毫秒。

        异常:
            CameraError: 相机未初始化。
        """
        pass

    @abstractmethod
    def reset_window(
        self,
        center: tuple[int, int] | tuple[np.intp, ...],
        size: tuple[int, int],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """重设相机 ROI 窗口的大小与位置。

        参数:
            center: 期望的窗口中心位置 (x, y)。
            size: 期望的窗口大小 (width, height)。
                用 (0, 0) 表示最大分辨率。

        返回:
            实际设定的 ((width, height), (center_x, center_y))。

        异常:
            CameraError: 相机未初始化。
            AssertionError: center 非法。
        """
        pass

    @abstractmethod
    def get_numpy_image(
        self,
        n_sample: int = 1,
        skip_first: bool = True,
    ) -> np.ndarray:
        """采集相机图像, 可选做平均。

        参数:
            n_sample: 平均的采样数。必须 > 0。
            skip_first: 是否跳过第一帧。这在改曝光或改 ROI 之后尤其有用,
                因为返回的第一帧可能是陈旧或不稳定的。

        返回:
            np.ndarray: 单帧保留相机原始类型；多帧平均保留小数灰度值
            (``float32``)，不提前量化为整数。

        异常:
            AssertionError: n_sample 不是正数。
        """
        pass

    @abstractmethod
    def enable_auto_exposure(self, enable: bool = True, mode: int = 1) -> bool:
        """启用或关闭自动曝光。

        参数:
            enable: True 启用, False 关闭。
            mode: 自动曝光模式 (各实现自定义)。

        返回:
            bool: 成功返回 True, 不支持返回 False。
        """
        pass

    @abstractmethod
    def get_auto_exposure_state(self) -> dict:
        """获取当前自动曝光状态。

        返回:
            含以下内容的字典:
                - enabled: bool —— 自动曝光是否已启用
                - mode: int —— 当前模式
                - target: int —— 当前目标亮度
        """
        pass

    @abstractmethod
    def set_auto_exposure_range(
        self,
        max_time_ms: int = 350,
        min_time_ms: int = 0,
        max_gain: int = 300,
        min_gain: int = 100,
    ) -> bool:
        """设置自动曝光的时间与增益范围。

        参数:
            max_time_ms: 最大曝光时间, 单位 ms。
            min_time_ms: 最小曝光时间, 单位 ms。
            max_gain: 最大增益值。
            min_gain: 最小增益值。

        返回:
            bool: 成功返回 True, 不支持返回 False。
        """
        pass

    @staticmethod
    @abstractmethod
    def get_cam_list() -> list[Any]:
        """获取可用相机设备列表。

        返回:
            可用相机设备列表 (格式各实现自定义: SDK 设备信息对象、设备索引、
            目录名或型号名)。
        """
        pass

    def _get_grid(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """为图像生成坐标网格。

        参数:
            width: 图像宽度。
            height: 图像高度。

        返回:
            (xv, yv) meshgrid 数组构成的 tuple。
        """
        x = np.arange(0, width)
        y = np.arange(0, height)
        xv, yv = np.meshgrid(x, y)
        return xv, yv

    def _validated_ladder(self, exposures_ms: Sequence[float], n_sample: int) -> tuple[list[float], int]:
        """校验曝光阶梯与每档采样数，返回 (曝光列表, 采样数)。"""
        exposures = [float(value) for value in exposures_ms]
        if len(exposures) < 2:
            raise ValueError(f"exposure ladder needs at least two exposures, got {exposures!r}")
        for index, value in enumerate(exposures):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"exposures_ms[{index}] must be a finite positive float, got {value!r}")
        samples = int(n_sample)
        if samples < 1:
            raise ValueError(f"n_sample must be >= 1, got {n_sample!r}")
        return exposures, samples

    def _acquire_exposure_ladder(self, exposures: Sequence[float], samples: int, *,
                                 restore_exposure: bool = True) -> tuple[list[np.ndarray], list[float], float | None]:
        """按曝光阶梯采集：返回 (每档帧, **实际生效**的曝光, 进入时的曝光)。

        只依赖基类的 ``reset_exposure_time`` / ``get_numpy_image``，因此所有后端
        （daheng / miicam / sim / ffmpeg / image_folder）零改动可用。约定：

        * 每档固定 ``skip_first=True`` —— 改曝光后的首帧可能是陈旧帧；
        * 记录**实际生效**的曝光（后端会把越界值钳到设备范围），融合必须吃实际值；
        * ``restore_exposure`` 时在 ``finally`` 里写回进入时的曝光（异常路径同样恢复）。
        """
        from ao_shaping.drivers.ccd import common

        original: float | None = None
        try:
            original = common.get_camera_exposure_ms(self)
        except (AttributeError, CameraError):
            logger.warning(
                "{} exposes no readable exposure time; leaving the camera at the "
                "last ladder exposure {:.4f} ms", type(self).__name__, float(exposures[-1]))
        frames: list[np.ndarray] = []
        applied: list[float] = []
        try:
            for ms in exposures:
                common.set_camera_exposure_ms(self, ms)
                if original is None:
                    applied.append(float(ms))
                else:
                    effective = float(common.get_camera_exposure_ms(self))
                    applied.append(effective)
                    if abs(effective - float(ms)) > 1e-9:
                        logger.warning(
                            "exposure {} ms was clamped to {} ms; the fusion normalises "
                            "this frame by the value actually used", ms, effective)
                frames.append(self.get_numpy_image(samples, skip_first=True))
        finally:
            if restore_exposure and original is not None:
                common.set_camera_exposure_ms(self, original)
        return frames, applied, original

    def capture_hdr(
        self,
        exposures_ms: Sequence[float],
        *,
        n_sample: int = 1,
        restore_exposure: bool = True,
        dark: float = 0.0,
        read_noise_counts: float = 0.0,
        min_snr: float = 0.0,
        reference_exposure_ms: float | None = None,
    ):
        """多曝光阶梯采集并融合成**辐射度** HDR 图（counts/ms），与显示融合分开。

        与 :meth:`capture_fused` 共用同一套采集契约（每档丢首帧、读回实际曝光、
        退出恢复曝光），区别只在融合语义：

        * :meth:`capture_fused` 走 ``utils.image.exposure_fusion`` 的拉普拉斯金字塔，
          输出**显示参考**的 0–255 图 —— 观感好，但幅度被权重混合改写，不能用来
          判"目标区均值是否超过噪声地板"。
        * 本方法走 ``utils.image.hdr.hdr_fuse``，输出**线性 radiance**（每毫秒计数）
          + ``valid`` / ``source_index`` / ``coverage``，可直接喂
          ``utils.image.hdr.box_metrics`` 做 CV / EE / 填充率 / 可测性判定。

        参数:
            exposures_ms: 曝光阶梯（ms，至少两档）。**阶梯要够到暗区**：最暗的目标区
                在最长一档下需要 ≳10 counts，否则该区域只会得到噪声整流值。
            n_sample: 每档采样帧数（``>1`` 时驱动内部平均）。
            restore_exposure: 退出时是否恢复进入时的曝光。
            dark: 暗电平（counts），从每帧减去。
            read_noise_counts: 读出噪声（counts），用于扣除噪声整流偏置 σ·√(2/π)。
            min_snr: 只接受 ``原始计数 >= min_snr×σ`` 的像素；不满足的标无效。
            reference_exposure_ms: 融合图 ``fused`` 使用的参考曝光；缺省取最短一档。

        返回:
            ``HdrResult``（``radiance`` / ``fused`` / ``valid`` / ``source_index`` /
            ``coverage`` / ``saturated_pixels`` / ``invalid_pixels``），并带上本次采集
            的 ``full_scale`` 与 ``applied_exposures_ms`` 便于事后核对。

        异常:
            ValueError: 阶梯少于两档、含非有限/非正曝光，或 ``n_sample < 1``。
        """
        from dataclasses import replace

        from ao_shaping.utils.image.hdr import hdr_fuse

        exposures, samples = self._validated_ladder(exposures_ms, n_sample)
        frames, applied, _ = self._acquire_exposure_ladder(exposures, samples,
                                                           restore_exposure=restore_exposure)
        detector_full_scale = float(self.effective_full_scale(frames[0]))
        result = hdr_fuse(frames, applied, dark=dark, full_scale=detector_full_scale,
                          read_noise_counts=read_noise_counts, min_snr=min_snr,
                          reference_exposure_ms=reference_exposure_ms)
        return replace(result, full_scale=detector_full_scale,
                       applied_exposures_ms=tuple(applied))

    def capture_fused(
        self,
        exposures_ms: Sequence[float],
        *,
        n_sample: int = 1,
        restore_exposure: bool = True,
    ) -> AveragedFrame:
        """多曝光阶梯采集, 并融合成一张高动态范围合成图。

        依次把相机切到 ``exposures_ms`` 的每一档曝光、每档采一帧, 再交给
        ``ao_shaping.utils.image.exposure_fusion.exposure_fusion`` 的
        ``"laplacian_pyramid"`` 输出融合: 短曝光保住长曝光里被削平的层次, 长曝光
        补回短曝光的信噪比。本方法只用基类已有的抽象接口, 所以 daheng / miicam /
        ffmpeg / image_folder / sim 各后端**零改动**即可调用。

        约定与不变量
        ---------------------
        * **单位**: ``exposures_ms`` 与相机当前曝光同为**毫秒 (ms)**。写曝光统一
          走 ``common.set_camera_exposure_ms``, 它优先调用 ``reset_exposure_time``
          (MIICAM 的 Stop→设置→重启拉流必需)。
        * **每档丢弃第一帧**: 改曝光后的第一帧可能是**陈旧帧**
          (``reset_exposure_time`` 的文档即记录了 MIICAM 的这种情况), 所以每一档
          都固定 ``skip_first=True``, 不交给调用方决定。
        * **退出时恢复调用方的曝光**: 无论采集还是融合抛异常, ``finally`` 都会把
          曝光写回进入本方法时的值。``restore_exposure=False`` 时相机停在阶梯的
          **最后一档**。若后端压根没有可读的曝光属性, 跳过恢复并记一条 warning。
        * **输出量纲**: 与输入帧完全相同的 0-255 探测器计数 (**不是** ``[0, 1]``),
          dtype 为 ``float32``, 取值落在 ``[0, full_scale]`` 内。
        * **曝光按实际生效值归一化**: 后端可能把越界的曝光钳到设备范围, 所以每档
          都读回硬件**实际**的值再交给融合, 而不是用请求值 (否则被钳的那一档权重
          会整体偏掉)。发生钳位时会记一条 warning。

        参数:
            exposures_ms: 曝光阶梯, 单位毫秒, 至少两档, 全部为有限正数。真实值会
                原样传给融合算法 —— 少了它, 良曝光项会让长曝光帧以十倍以上的平均
                权重独自胜出, 融合退化成单帧。
            n_sample: 每档的采样帧数, 必须 ``>= 1``。``> 1`` 时
                :meth:`get_numpy_image` 返回 ``AveragedFrame`` (float32), 融合
                照常进行。
            restore_exposure: 退出时是否把曝光恢复成进入本方法前的值。

        返回:
            AveragedFrame: 融合结果。``full_scale`` 是**实测**的探测器饱和值
            (uint8 后端 255, uint16 后端 65535), 取自采集到的第一帧, 与
            :meth:`effective_full_scale` 同源。

        异常:
            ValueError: ``exposures_ms`` 少于两档, 或含非有限 / 非正的曝光,
                或 ``n_sample < 1``。
        """
        # ``utils/`` 从不 import ``drivers/``, 因此这里放模块作用域是合法的 ——
        # 但本模块刻意只 import abc / numpy / loguru, 保持导入面最小; 同理延后。
        from ao_shaping.utils.image.exposure_fusion import exposure_fusion

        exposures, samples = self._validated_ladder(exposures_ms, n_sample)
        frames, applied, _ = self._acquire_exposure_ladder(exposures, samples,
                                                           restore_exposure=restore_exposure)

        #: 同 capture_hdr_ladder: 12-bit 后端的原始单帧没有 AveragedFrame 标注,
        #: 按 dtype (uint16) 会得到 65535, 满量程须按本相机**生效位深**解析 (issue #246)。
        detector_full_scale = float(self.effective_full_scale(frames[0]))
        fused = exposure_fusion(
            frames,
            exposures_ms=applied,
            full_scale=detector_full_scale,
        )["laplacian_pyramid"]

        # ``AveragedFrame.__new__`` 要读 ``np.iinfo(source_dtype).max``, 所以只能传
        # **整数** dtype: ``n_sample > 1`` 时 ``get_numpy_image`` 返回的是 float32 的
        # ``AveragedFrame``, 而 ``np.iinfo(np.float32)`` 会抛 ValueError。
        source_dtype = np.dtype(np.uint8 if detector_full_scale <= 255.0 else np.uint16)
        result = AveragedFrame(fused, source_dtype)
        # iinfo 的猜测只对两种标准位深恰好等于真实饱和值; 14 bit 之类 (16383) 没有
        # 对应的标准 dtype, 因此把实测值显式带上。
        result.full_scale = detector_full_scale
        return result
