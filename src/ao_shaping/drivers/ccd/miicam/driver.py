from __future__ import annotations

import ctypes
import threading
import time
from typing import Any, Callable, Self

import numpy as np
from loguru import logger

from ao_shaping.drivers.ccd.base import AveragedFrame, BaseCamera, CameraError
from ao_shaping.drivers.ccd.miicam._sdk_setup import _setup_miicam_sdk

# 导入前先设置好 MIICAM SDK
_MIICAM_AVAILABLE = _setup_miicam_sdk()

if _MIICAM_AVAILABLE:
    import miicam
else:
    miicam = None


class MIICAMError(CameraError):
    """MIICAM 相机错误异常。"""

    pass


# ===== 内部辅助类 =====


class _CallbackSession:
    """管理单次采集或连续拉流的回调模式生命周期。

    跟踪回调模式此前是否已激活, 以免干扰由 ``start_callback_mode`` 启动的
    既有回调流。
    """

    def __init__(self, owner: "MIICamera") -> None:
        self._owner = owner
        self._was_active: bool = False

    def start(self, callback: Callable | None = None) -> None:
        """进入回调模式, 或复用已激活的会话。"""
        self._was_active = self._owner._callback_mode_active
        if not self._was_active:
            self._owner._stop_streaming()
            self._owner._callback_user = callback
            self._owner._callback_buffer_lock = threading.Lock()
            self._owner._callback_buffer = None
            self._owner._callback_frame_info = None
            self._owner._callback_new_frame = threading.Event()
            self._owner._callback_error_count = 0
            self._owner.cam.StartPullModeWithCallback(
                self._owner._frame_callback, self._owner
            )
        self._owner._callback_mode_active = True

    def stop(self) -> None:
        """若回调模式是本会话启动的, 则退出它。"""
        if not self._was_active:
            self._owner._stop_streaming()
            time.sleep(0.3)
            self._owner.cam.StartPullModeWithCallback(None, None)
            self._owner._callback_mode_active = False
        self._owner._callback_user = None


class _FramePuller:
    """带重试地从相机拉取帧。"""

    def __init__(self, owner: "MIICamera") -> None:
        self._owner = owner

    def wait_image(self, timeout_ms: int | None = None) -> np.ndarray:
        """WaitImageV3, 超时后重试。

        超时值是自适应的: 若未给定, 取 ``max(300, exposure_ms * 5)``。
        """
        if timeout_ms is None:
            timeout_ms = max(300, int(self._owner.exposure_time_ms * 5))

        bufsize, bits, dtype = self._owner._get_buffer_params()
        buffer = (ctypes.c_char * bufsize)()
        frame_info = miicam.MiicamFrameInfoV3()

        # 回调流正在运行时 **不能** 再 StartPullModeWithCallback(None, None):
        # 那会用「无回调」覆盖当前拉流, 把正在送帧的 SDK 回调静默断掉
        # (read_latest 从此永远陈旧)。回调模式下直接读最新槽位, 语义同样是
        # 「取一帧」, 且不排队。
        if getattr(self._owner, "_callback_mode_active", False):
            latest = self._owner.read_latest()
            if latest is not None:
                img, _sequence = latest
                return np.array(img, copy=True)
            raise MIICAMError(
                "回调模式已激活但尚无帧可读: 请确认 start_stream()/"
                "start_callback_mode() 已启动且相机出帧"
            )

        max_retries = 2
        for attempt in range(max_retries):
            try:
                self._owner.cam.WaitImageV3(timeout_ms, buffer, 0, bits, 0, frame_info)
                break
            except miicam.HRESULTException as e:
                hr = getattr(e, "hr", getattr(e, "winerror", 0))
                if hr in (0x8000000A, 0x8001011F):
                    if attempt < max_retries - 1:
                        time.sleep(0.02)
                        continue
                    raise MIICAMError(
                        f"WaitImageV3 timeout after {max_retries} retries"
                    ) from e
                if attempt < max_retries - 1:
                    time.sleep(0.02)
                    continue
                raise MIICAMError(
                    f"WaitImageV3 failed: hr=0x{hr & 0xFFFFFFFF:08x}"
                ) from e

        img_data = np.frombuffer(buffer, dtype=dtype)
        return self._owner._decode_image(img_data)

    #: MiicamFrameInfoV3 的字段 (V4 的 ``v3`` 子结构同名字段需逐个拷回)
    _V3_FIELDS: tuple[str, ...] = (
        "width",
        "height",
        "flag",
        "seq",
        "timestamp",
        "shutterseq",
        "expotime",
        "expogain",
        "blacklevel",
    )

    def pull_image_v4(self, buffer, bits, frame_info) -> None:
        """PullImageV4。

        ⚠️ SDK 的 ``PullImageV4`` 只接受 ``MiicamFrameInfoV4`` (其帧信息在
        ``v3`` 子结构里)。驱动内部一律持有 ``MiicamFrameInfoV3``, 直接传进去会
        在 SDK 绑定层 ``pInfo.v3`` 处抛 ``AttributeError`` —— 回调模式因此每帧
        都失败 (实验系统 2026-10-31 实测)。这里按需构造 V4 再把 ``v3`` 字段拷回。
        """
        if frame_info is None:
            self._owner.cam.PullImageV4(buffer, 0, bits, 0, None)
            return
        info_v4 = miicam.MiicamFrameInfoV4()
        self._owner.cam.PullImageV4(buffer, 0, bits, 0, info_v4)
        for name in self._V3_FIELDS:
            setattr(frame_info, name, getattr(info_v4.v3, name))

    def pull_still_image(self, buffer, bits, frame_info) -> None:
        """PullStillImageV2."""
        self._owner.cam.PullStillImageV2(buffer, bits, frame_info)


# ===== 相机主类 =====


class MIICamera(BaseCamera):
    """MIICAM 相机拉流管理器。

    支持两种采集模式:
    - **wait** (默认): 阻塞式 ``WaitImageV3`` 拉取。
    - **callback**: ``StartPullModeWithCallback`` + 软件 ``Trigger`` +
      ``PullImageV4`` (参考 C++ ``demosofttrigger``)。
    """

    MIN_EXPOSURE_MS = 0.011
    MAX_EXPOSURE_MS = 10000.0

    #: 传感器像元边长 (µm)。MiiCam 后端目前只支持一款相机, 故写死; 换型号改这一处, 调用方一律读 ``cam.pixel_size_um``。
    pixel_size_um: float = 2.9

    #: MiiCam 由 SDK 在内部线程推帧, 不走基类的轮询取流线程。
    supports_callback_stream: bool = True

    def get_exposure_range(self) -> tuple[float, float]:
        """获取相机支持的曝光时间范围 (ms), 返回 (min, max)。

        实例方法覆写: 与 :meth:`BaseCamera.get_exposure_range` 的契约一致,
        调用方统一写 ``cam.get_exposure_range()``, 不按后端分支。
        """
        return self.MIN_EXPOSURE_MS, self.MAX_EXPOSURE_MS

    @classmethod
    def from_params(cls, params: Any, **overrides: Any) -> Self:
        """由驱动参数对象构造一个 MiiCam 相机。"""
        kwargs = {
            "cam_id": getattr(params, "cam_id", 0),
            "exposure_time_ms": getattr(params, "exposure_time_ms", 20.0),
            "skip_sampling": getattr(params, "skip_sampling", False),
            "bit_depth": getattr(params, "bit_depth", 8),
            "capture_mode": getattr(params, "capture_mode", "wait"),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def __init__(
        self,
        cam_id: int = 0,
        exposure_time_ms: float = 20.0,
        skip_sampling: bool = False,
        bit_depth: int = 8,
        capture_mode: str = "wait",
    ):
        """初始化 MIICAM 相机。

        参数:
            cam_id: 相机索引。
            exposure_time_ms: 曝光时间, 单位毫秒。
            skip_sampling: 启用 2x2 binning。
            bit_depth: 输出位深 (8 或 16)。
            capture_mode: "wait" 用 WaitImageV3 (阻塞拉取),
                "callback" 用基于回调的 PullImageV4 (软件触发模式)。
        """
        if capture_mode not in ("wait", "callback"):
            raise ValueError(
                f"capture_mode must be 'wait' or 'callback', got '{capture_mode}'"
            )
        super().__init__(cam_id, exposure_time_ms, skip_sampling)
        self._bit_depth = bit_depth
        self._pixel_format = "MONO8" if bit_depth == 8 else "MONO16"
        self._max_bit_depth = 8  # 稍后从相机更新
        self._capture_mode = capture_mode
        self._callback_mode_active: bool = False
        self._callback_error_count: int = 0
        #: start_stream 期间持有 SDK 回调闭包的引用 (防止被 GC)
        self._stream_frame_callback: Callable | None = None

        #: 最近一帧 (只保留最新): SDK 回调线程每来一帧就覆盖, 供实时链路
        #: :meth:`read_latest` 取用。与 ``_callback_buffer`` (等待新帧的信箱)
        #: 不同, 这里无条件覆盖, 因此消费慢时丢的是**旧帧**而不是积压。
        self._latest_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_sequence: int = 0
        self._latest_frame_time: float = 0.0
        self._latest_delivered_sequence: int = 0
        #: 实时链路累计取帧次数与真正拿到新帧的次数 (差 = 丢掉的旧帧数)。
        self._latest_fetch_count: int = 0
        self._latest_stale_count: int = 0
        #: 多帧平均路径已消费到的 sequence, 保证每次取到的是新帧。
        self._averaged_sequence: int = 0

        # 曝光上下限 (ms) —— SDK 的硬件约束
        self._min_exposure_ms = MIICamera.MIN_EXPOSURE_MS
        self._max_exposure_ms = MIICamera.MAX_EXPOSURE_MS

        #: 驱动缓存 ``exposure_time_ms`` 是否是**设备真值**。
        #: 旧 ``open()`` 会下发曝光, 缓存即设备值 (True); 保留配置打开
        #: (:meth:`open_existing_configuration`) 不写曝光, 此时缓存只是构造参数,
        #: 置 False —— 在显式写曝光之前 ``get_exposure_time_ms`` 必须报错,
        #: 不能把构造默认值当成设备值返回。
        self._exposure_value_known: bool = True

        # 辅助对象 (在 cam 打开之后初始化)
        self._callback_session: _CallbackSession | None = None
        self._frame_puller: _FramePuller | None = None

    @property
    def min_exposure_ms(self) -> float:
        """最小曝光时间, 单位毫秒。"""
        return MIICamera.MIN_EXPOSURE_MS

    @property
    def max_exposure_ms(self) -> float:
        """最大曝光时间, 单位毫秒。"""
        return MIICamera.MAX_EXPOSURE_MS

    # =========================================================================
    # 上下文管理器 / 生命周期
    # =========================================================================

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def open(self) -> None:
        """打开相机设备 (initialize 的别名)。

        契约 (与 :class:`~ao_shaping.drivers.ccd.base.BaseCamera` 一致):
        成功返回 ``None``; 失败抛异常并携带具体信息
        (``ConnectionAbortedError`` 未找到设备 / ``MIICAMError`` 初始化失败)。
        """
        self.initialize()

    def open_existing_configuration(self) -> None:
        """打开相机并**沿用设备当前配置** (不写曝光 / AE / 增益 / 位深 / ROI)。

        MiiCam SDK 没有可靠的曝光 getter, 驱动缓存必须是「下发给 SDK 的那个整数微秒」。
        保留配置打开时驱动没有下发任何曝光, 因此缓存**不是**设备值: 在
        :meth:`reset_exposure_time` / :meth:`set_exposure_ms` 显式写入之前,
        :meth:`get_exposure_time_ms` 抛 :class:`CameraError`, 不把构造默认值当真值。

        ``_preserve_device_config`` 用 ``try/finally`` 复位, 旧 ``open()`` 行为不变。
        """
        self._preserve_device_config = True
        try:
            self.open()
        finally:
            self._preserve_device_config = False

    def close(self) -> None:
        """关闭相机设备并释放资源。"""
        if self.cam:
            # 带重试地停止拉流 —— 回调线程可能需要一点时间退出
            for _ in range(5):
                try:
                    self.cam.Stop()
                    break
                except miicam.HRESULTException:
                    time.sleep(0.1)
                except OSError:
                    break

            # 清空待处理帧
            try:
                self.cam.put_Option(miicam.MIICAM_OPTION_FLUSH, 3)
            # policy: best-effort flush while the device is already being taken down
            except OSError:
                pass

            # 留一点时间让回调线程结束
            time.sleep(0.3)

            try:
                self.cam.Close()
            # policy: last-effort close; a refusal here must not mask whatever already happened
            except OSError:
                pass

            self.cam_width = 0
            self.cam_height = 0
            self.cam = None

            # 重新打开前给相机硬件一点时间稳定
            time.sleep(0.5)

    # =========================================================================
    # 初始化
    # =========================================================================

    def _require_sdk(self) -> None:
        """SDK 不可用时给出可行动的错误, 而不是对 ``None`` 取属性。"""
        if miicam is None:
            raise CameraError(
                "miicam SDK 不可用; 需要 _setup_miicam_sdk() 成功 "
                f"(当前 _MIICAM_AVAILABLE={_MIICAM_AVAILABLE})"
            )

    def initialize(self) -> None:
        """初始化相机设备。"""
        self._require_sdk()
        # 关闭此前已打开的相机设备 (若有)
        self.__exit__(None, None, None)

        # 预防性处理: 尝试停掉上一次会话遗留的拉流
        try:
            dev_list = miicam.Miicam.EnumV2()
            if dev_list and len(dev_list) > self.cam_id:
                temp_cam = miicam.Miicam.Open(dev_list[self.cam_id].id)
                if temp_cam:
                    try:
                        temp_cam.Stop()
                    except OSError:
                        pass
                    try:
                        temp_cam.put_Option(miicam.MIICAM_OPTION_FLUSH, 3)
                    except OSError:
                        pass
                    time.sleep(0.5)
                    try:
                        temp_cam.Close()
                    except OSError:
                        pass
                    time.sleep(1.0)
        except OSError:
            pass

        # 更新设备列表并取得设备信息列表
        dev_list = miicam.Miicam.EnumV2()
        if not dev_list or len(dev_list) <= self.cam_id:
            error_info = f"Camera ID {self.cam_id} not found. "
            if dev_list:
                error_info += f" Available cameras: {[_.id for _ in dev_list]}."
            logger.error(error_info)
            raise ConnectionAbortedError(error_info)

        # 按索引打开相机
        self.cam = miicam.Miicam.Open(dev_list[self.cam_id].id)
        if not self.cam:
            raise MIICAMError("Failed to open camera")

        # 保留配置打开: 未写曝光 ⇒ 缓存不是设备值, 读之前必须显式设置;
        # 旧 open() 会在 _init_exposure 下发曝光 ⇒ 缓存即设备值。
        self._exposure_value_known = not self._preserve_device_config
        self._init_hardware()
        self._init_streaming()
        self.__update_properties()

        # 相机就绪后再初始化辅助对象
        self._callback_session = _CallbackSession(self)
        self._frame_puller = _FramePuller(self)

    def _init_hardware(self) -> None:
        """设置曝光、增益、位深、像素格式与分辨率。"""
        if self._preserve_device_config:
            # 保留配置打开: 只做**只读**属性回读 (见 _read_back_device_state),
            # 曝光/增益/像素格式/binning/分辨率全部沿用设备当前配置。
            self._read_back_device_state()
            self._detect_raw_format()
            self._init_serial_number()
            return
        self._init_exposure()
        self._init_bit_depth()
        self._init_pixel_format()
        self._init_binning()
        self._init_resolution()
        self._detect_raw_format()
        self._init_serial_number()

    def _read_back_device_state(self) -> None:
        """保留配置打开时**只读**回读设备现状: 曝光未知标记 + 位深 + 能力上限。

        曝光**不回读、不缓存设备值**: 本后端的曝光契约是「驱动下发的整数微秒」,
        保留打开时驱动没有下发, 构造参数不是设备值 (issue #32 的缺陷形态), 因此
        :meth:`get_exposure_time_ms` 在显式写曝光前明确报错。SDK 封装虽暴露
        ``get_ExpoTime()``, 但本契约不依赖它 —— 见报告中的偏差说明。

        位深走只读 ``get_Option(MIICAM_OPTION_BITDEPTH)``: 它是设备当前**输出模式**,
        与 :meth:`get_auto_exposure_state` 已在用的 ``get_AutoExpoEnable()`` 同类,
        读它不改变设备状态。回读失败**不猜**: 只支持 8-bit 的设备仍为 8, 其余留
        ``None`` (= 未知), 绝不拿构造参数或能力上限冒充生效位深。
        """
        self._max_bit_depth = int(self.cam.MaxBitDepth())
        self._exposure_value_known = False
        logger.info(
            "Preserve mode: device exposure not written; get_exposure_time_ms() "
            "raises until reset_exposure_time()/set_exposure_ms() is called"
        )

        # ── 输出位深 (get_Option(BITDEPTH): 0 = 8-bit, 1 = 高位深) ──
        try:
            high_bit_mode = int(self.cam.get_Option(miicam.MIICAM_OPTION_BITDEPTH))
        # policy: 同上, 只读探测失败 ⇒ 位深未知, 不按能力上限冒充生效档位
        except Exception as exc:
            logger.warning(
                "Preserve mode: 无法回读输出位深模式 ({}: {}); 位深按未知处理",
                type(exc).__name__,
                exc,
            )
            high_bit_mode = None

        if high_bit_mode == 0:
            self._bit_depth = 8
            self.bit_depth = 8
        elif high_bit_mode == 1 and 9 <= self._max_bit_depth <= 16:
            # 与 _init_bit_depth 的高位深分支同一口径: 生效位深取 MaxBitDepth 回读值,
            # 同时把容器宽度 (_bit_depth, 决定 uint8/uint16 缓冲) 对齐到 >8。
            self._bit_depth = int(self._max_bit_depth)
            self.bit_depth = self._bit_depth
            self._pixel_format = "MONO16"
        else:
            # 只支持 8-bit 的设备 ⇒ 8 是事实; 其余回读不出 ⇒ 未知 (None), 不冒充 8。
            self.bit_depth = 8 if self._max_bit_depth <= 8 else None
            if self.bit_depth is None:
                logger.warning(
                    "Preserve mode: 位深回读不可用, 按未知处理 (满量程走 dtype 兜底); "
                    "如需确定的满量程请显式调用 set_bit_depth()"
                )

    def _init_exposure(self) -> None:
        """关闭自动曝光并设置曝光时间与增益。

        初始化路径同样先钳制 + 量化到整数微秒, 再下发 SDK: 缓存必须是设备
        真正在用的那一个, 否则「打开相机后读到的曝光」从第一眼就是虚的。
        """
        try:
            self.cam.put_AutoExpoEnable(0)
        except miicam.HRESULTException:
            logger.warning("Could not disable auto exposure during init")

        applied = self._clamp_exposure_ms(self.exposure_time_ms)
        try:
            self.cam.put_ExpoTime(self._quantize_exposure_us(applied))
        except miicam.HRESULTException:
            logger.warning(f"Could not set exposure time to {applied}ms")

        try:
            self.cam.put_ExpoAGain(100)
        except miicam.HRESULTException:
            logger.warning("Could not set exposure gain")

    def _init_bit_depth(self) -> None:
        """查询最大位深并配置输出位深。

        契约属性 ``bit_depth`` 按**设备回读**写在这里: 位深是满量程的唯一来源
        (issue #246), 调用方读 ``cam.bit_depth`` 定满量程; 不写契约属性的话,
        满量程只能退回 dtype 兜底, 高位置深模式下 ``uint16`` 容器一律按
        65535 折算, 与真实位深不符。
        """
        self._max_bit_depth = self.cam.MaxBitDepth()

        if self._bit_depth == 8:
            output_bitdepth = 0
            self.bit_depth = 8
        elif self._max_bit_depth > 8:
            output_bitdepth = 1
        else:
            output_bitdepth = 0
            logger.warning(
                f"Camera max bit depth is {self._max_bit_depth}, "
                f"requested {self._bit_depth}-bit. Falling back to 8-bit."
            )
            self._bit_depth = 8
            self.bit_depth = 8

        try:
            self.cam.put_Option(miicam.MIICAM_OPTION_BITDEPTH, output_bitdepth)
        except miicam.HRESULTException:
            logger.warning(f"Could not set bit depth to {self._bit_depth}, using 8-bit")
            self._bit_depth = 8
            self.bit_depth = 8
        else:
            if output_bitdepth == 1:
                #: 高位深输出已启用: 生效位深取 ``MaxBitDepth()`` 的**回读真值**;
                #: 回读值不在 9..16 则退回请求值, 不留虚报档位。
                reported = int(self._max_bit_depth)
                self.bit_depth = reported if 9 <= reported <= 16 else int(self._bit_depth)
            else:
                self.bit_depth = 8

    def _init_pixel_format(self) -> None:
        """按位深设置像素格式。"""
        if self._bit_depth == 8:
            self._pixel_format = "MONO8"
            self._set_mono8_format()
            return

        self._pixel_format = "MONO16"
        if not self._try_set_option(miicam.MIICAM_OPTION_RAW, 1):
            if not self._try_set_option(miicam.MIICAM_OPTION_RGB, 4):
                logger.warning(
                    "Could not set high bit depth mode (RAW or 16-bit Grey), "
                    "falling back to 8-bit"
                )
                self._pixel_format = "MONO8"
                self._bit_depth = 8
                # 契约属性同步回落到 8: 像素格式退回 8-bit, 满量程随之是 255。
                self.bit_depth = 8
                self._set_mono8_format()

    def _set_mono8_format(self) -> None:
        """强制 MONO8 格式并关闭 RAW 模式。"""
        self._try_set_option(miicam.MIICAM_OPTION_RGB, 3)
        self._try_set_option(miicam.MIICAM_OPTION_RAW, 0)

    def _try_set_option(self, option: int, value: int) -> bool:
        """尝试设置某个 SDK 选项, 成功返回 True。"""
        try:
            self.cam.put_Option(option, value)
            return True
        except miicam.HRESULTException:
            return False

    def _init_binning(self) -> None:
        """skip_sampling 为 True 时启用 2x2 binning。"""
        if not self.skip_sampling:
            return
        if not self._try_set_option(miicam.MIICAM_OPTION_BINNING, 0x80 | 2):
            logger.warning(
                "MIICAM_OPTION_BINNING not supported, continuing without binning"
            )

    def _init_resolution(self) -> None:
        """把相机设为最大分辨率并更新尺寸属性。"""
        max_width, max_height = self.cam.get_Resolution(0)
        self.cam.put_Size(max_width, max_height)
        self.cam_width, self.cam_height = self.cam.get_Size()

    def _detect_raw_format(self) -> None:
        """检测实际 raw 格式, 必要时调整像素格式。

        SDK ``get_RawFormat()`` 返回的 fourcc 是 32 位整数 (``MAKEFOURCC``
        拼装, 小端), 必须先解出 4 个 ASCII 字符再与格式名比较, 否则整数
        永远匹配不上字符串, 所有分支都是死路。
        """
        raw_fmt, _ = self.cam.get_RawFormat()
        if isinstance(raw_fmt, int):
            raw_fmt_str = (
                (raw_fmt & 0xFFFFFFFF).to_bytes(4, "little").decode("ascii", errors="replace")
            )
        elif isinstance(raw_fmt, bytes):
            raw_fmt_str = raw_fmt.decode("ascii", errors="replace")
        else:
            raw_fmt_str = raw_fmt

        if raw_fmt_str in ("YUYV", "VUYY", "UYVY"):
            self._pixel_format = "YUV422"
            logger.info(f"Camera using YUV422 format (raw: {raw_fmt_str})")
        elif raw_fmt_str in ("YMono", "YYYY", "YMon"):
            logger.info(
                f"Camera using MONO{self._bit_depth} format (raw: {raw_fmt_str})"
            )
        elif raw_fmt_str in ("BGGR", "RGGB", "GRBG", "GBRG"):
            logger.info(
                f"Camera using Bayer {raw_fmt_str} format, treating as MONO{self._bit_depth}"
            )
        else:
            logger.info(
                f"Camera using format: {raw_fmt_str}, treating as MONO{self._bit_depth}"
            )

    def _init_serial_number(self) -> None:
        """查询相机序列号。"""
        try:
            self._sn = self.cam.SerialNumber()
        # policy: a device without a queryable serial falls back to a synthetic id and still works
        except OSError:
            self._sn = f"MIICAM_{self.cam_id}"

    def _init_streaming(self) -> None:
        """启动视频流 (不带回调的拉流模式)。"""
        # 预防性地尝试停掉上一次会话遗留的拉流
        try:
            self.cam.Stop()
        # policy: Stop() against a stream that is not running is an SDK error, not a caller failure
        except OSError:
            pass
        time.sleep(0.5)

        max_retries = 10
        for attempt in range(max_retries):
            try:
                self.cam.StartPullModeWithCallback(None, None)
                break
            except miicam.HRESULTException:
                if attempt < max_retries - 1:
                    try:
                        self.cam.Stop()
                    # policy: Stop() against a stream that is not running is an SDK error, not a caller failure
                    except OSError:
                        pass
                    time.sleep(0.5 + 0.5 * attempt)
                else:
                    raise

        self._log_stream_deque_state()

    #: 与积压有关的 SDK 选项: (选项名, 驱动侧说明)。``FRAME_DEQUE_LENGTH`` 与
    #: ``FRONTEND_DEQUE_LENGTH`` 在 SDK 头文件里同值 (49), 此处按值去重只报一次。
    _DEQUE_OPTIONS: tuple[tuple[str, str], ...] = (
        ("MIICAM_OPTION_FRAME_DEQUE_LENGTH", "SDK 取帧队列深度"),
        ("MIICAM_OPTION_BACKEND_DEQUE_LENGTH", "后端队列深度"),
        ("MIICAM_OPTION_BACKEND_DEQUE_CURRENT", "后端队列当前占用"),
        ("MIICAM_OPTION_FRONTEND_DEQUE_CURRENT", "前端队列当前占用"),
        ("MIICAM_OPTION_NUMBER_DROP_FRAME", "SDK 已丢帧计数"),
    )

    def _log_stream_deque_state(self) -> dict[str, int]:
        """回读并记录 SDK 队列深度相关选项的**生效值**。

        这些选项决定 SDK 在消费端跟不上时能积压多少帧 —— 正是实时画面
        越拖越远的物理位置。驱动不对它们做写入 (默认值由设备决定, 本项目
        未实测调整收益), 但把生效值记进日志, 使「积压」有据可查;
        读不到的选项跳过, 不猜一个数冒充设备值。返回成功读到的键值。
        """
        state: dict[str, int] = {}
        seen_values: dict[int, str] = {}
        for name, role in self._DEQUE_OPTIONS:
            option = getattr(miicam, name, None)
            if option is None:
                continue
            if option in seen_values:
                logger.debug(
                    "SDK 队列选项 {} 与 {} 同值 ({})，跳过重复回读",
                    name,
                    seen_values[option],
                    option,
                )
                continue
            seen_values[option] = name
            try:
                value = int(self.cam.get_Option(option))
            # policy: 个别型号不实现某些选项; 回读失败即视为未知, 不记猜测值
            except Exception as exc:  # 宽捕获: 选项跨 SDK 版本/型号差异
                logger.debug("SDK 队列选项 {} 回读失败: {}", name, exc)
                continue
            state[name] = value
            logger.info("SDK 队列选项 {} ({}): {}", name, role, value)
        return state

    # =========================================================================
    # 曝光控制
    # =========================================================================

    @classmethod
    def _quantize_exposure_us(cls, time_ms: float) -> int:
        """请求曝光 (ms) -> 设备真正使用的**整数微秒**。

        SDK 只接受整数 µs (``put_ExpoTime(int)``), 而帧信息里**不回读**曝光
        (``MiicamFrameInfoV3.expotime`` 恒 0, flag 无 ``EXPOTIME`` 位), 所以这个整数
        就是设备侧的真值 —— 缓存必须与它一致。留下未量化的原始请求就是虚报一个
        设备并未使用的曝光 (issue #32: 请求 0.0117ms、设备用 11µs, 偏差 ~6%)。

        用 ``round`` 而非 ``int`` 截断: 截断对「已量化值」不闭合
        (``int(1.001 * 1000) == 1000``), 会让回读值每读一次再掉 1µs。
        """
        lo = int(round(MIICamera.MIN_EXPOSURE_MS * 1000))
        hi = int(round(MIICamera.MAX_EXPOSURE_MS * 1000))
        return max(lo, min(hi, int(round(float(time_ms) * 1000))))

    def _clamp_exposure_ms(self, time_ms: float) -> float:
        """钳制 + 量化曝光, 写入 ``exposure_time_ms`` 并返回生效值 (ms)。

        写入缓存的是**量化到整数微秒后**的值 (``µs / 1000``), 即
        :meth:`_quantize_exposure_us` 下发给 SDK 的那一个; 对已量化的值重复调用
        是恒等的 (幂等), 所以 ``get_exposure_time_ms()`` 不会逐次漂移。
        """
        applied = self._quantize_exposure_us(time_ms) / 1000.0
        if time_ms < MIICamera.MIN_EXPOSURE_MS:
            logger.warning(
                "exposure time must >= {:.4f}ms. clamped to {:.4f}ms.",
                MIICamera.MIN_EXPOSURE_MS,
                applied,
            )
        elif time_ms > MIICamera.MAX_EXPOSURE_MS:
            logger.warning(
                "exposure time must <= {:.1f}ms. clamped to {:.1f}ms.",
                MIICamera.MAX_EXPOSURE_MS,
                applied,
            )
        self.exposure_time_ms = applied
        return applied

    def set_exposure_ms(self, time_ms: float) -> float:
        """回调流存续期间改曝光的快速通道 (单次 Stop → put_ExpoTime → Start)。

        ``reset_exposure_time`` 走通用契约, 重启拉流时回调置空
        (``StartPullModeWithCallback(None, None)``); 调用方若要保住用户回调,
        只能先 ``stop_callback_mode`` 再 ``start_callback_mode`` 重挂 ——
        一次改曝光付出 3×Stop + 2×Start (实验系统 ~20-25s, UI 全程冻结)。
        本方法在回调模式激活时只做一次 Stop/Start (实验系统 ~10s),
        ``_callback_user`` 与缓冲区保持不动, 流恢复后帧回调继续送达。

        非回调模式直接委托 :meth:`reset_exposure_time`。

        参数/返回: 同 :meth:`reset_exposure_time`。
        """
        if not self._callback_mode_active:
            return self.reset_exposure_time(time_ms)

        self._ensure_open()
        applied = self._clamp_exposure_ms(time_ms)

        # 改曝光 = 重启拉流: 重启前到达的帧出的是旧曝光画面, 全部作废。
        # 不清空的话, read_latest 会把停机瞬间的旧帧当作「最新」继续显示。
        with self._latest_lock:
            self._latest_frame = None
            self._latest_frame_time = 0.0

        try:
            self.cam.Stop()
        # policy: Stop() against a stream that is not running is an SDK error, not a caller failure
        except OSError:
            pass
        time.sleep(0.1)

        self.cam.put_ExpoTime(self._quantize_exposure_us(applied))

        # 保持自动曝光关闭 (防止 AGC 覆盖手动曝光)
        try:
            self.cam.put_AutoExpoEnable(0)
        except miicam.HRESULTException:
            pass

        # 重启拉流并保留帧回调 (带短暂重试, 仿 reset_exposure_time)
        for attempt in range(3):
            try:
                self.cam.StartPullModeWithCallback(self._frame_callback, self)
                break
            except miicam.HRESULTException:
                if attempt < 2:
                    try:
                        self.cam.Stop()
                    # policy: 同上
                    except OSError:
                        pass
                    time.sleep(0.3 * (attempt + 1))
                else:
                    raise
        # 曝光已真实下发 ⇒ 缓存重新成为设备值
        self._exposure_value_known = True
        # 丢弃切换后的前几帧 (可能仍为旧曝光残留)
        time.sleep(0.15)
        return applied

    def reset_exposure_time(self, time_ms: float) -> float:
        """Set the camera exposure time.

        实验确认 (2026-09): 在视频流运行期间直接调用 ``put_ExpoTime`` **不会生效**——
        抓到的图像仍是旧曝光的停滞/残帧（表现为 max 恒定、图像与历史帧雷同）。
        修改曝光必须按 SDK 要求 **先 Stop 再设置再重启拉流**，并丢弃前 1-2 帧。
        实现与 ``reset_window`` 一致（Stop → put_* → StartPullModeWithCallback）。

        曝光量程经验（MiiCam + 1064nm 激光）:
          - 曝光 <0.1ms 时信号淹没在传感器噪声中（max≤10，无光斑特征），不可用；
          - 建议从 ≥0.2ms 起调节；亮区宽度/均值正确响应曝光，而峰值 (max) 可能被
            锁在 ~85 —— 做质量指标时应优先 mean / 亮区包围盒而非 max。

        参数:
            time_ms: 新的曝光时间, 单位毫秒。
                合法范围: 0.011ms 到 10000ms。超出该范围的值会被钳制。

        返回:
            实际设定的曝光时间, 单位毫秒。
        """
        self._ensure_open()
        self._clamp_exposure_ms(time_ms)

        # 关键: 流运行中 put_ExpoTime 不生效, 必须先 Stop
        try:
            self.cam.Stop()
        # policy: Stop() against a stream that is not running is an SDK error, not a caller failure
        except OSError:
            pass
        time.sleep(0.1)

        self.cam.put_ExpoTime(self._quantize_exposure_us(self.exposure_time_ms))

        # 保持自动曝光关闭 (防止 AGC 覆盖手动曝光)
        try:
            self.cam.put_AutoExpoEnable(0)
        except miicam.HRESULTException:
            pass

        # 重启拉流 (带短暂重试, 仿 _init_streaming)
        for attempt in range(3):
            try:
                self.cam.StartPullModeWithCallback(None, None)
                break
            except miicam.HRESULTException:
                if attempt < 2:
                    try:
                        self.cam.Stop()
                    # policy: Stop() against a stream that is not running is an SDK error, not a caller failure
                    except OSError:
                        pass
                    time.sleep(0.3 * (attempt + 1))
                else:
                    raise
        # 曝光已真实下发 ⇒ 缓存重新成为设备值
        self._exposure_value_known = True
        # 丢弃切换后的前几帧 (可能仍为旧曝光残留)
        time.sleep(0.15)
        return self.exposure_time_ms

    def auto_exposure(
        self,
        target_max: float = BaseCamera.AUTO_EXPOSURE_TARGET_MAX,
        tolerance: float = BaseCamera.AUTO_EXPOSURE_TOLERANCE,
        twice_valid: bool = True,
        max_iterations: int = BaseCamera.AUTO_EXPOSURE_MAX_ITERATIONS,
        n_sample: int = BaseCamera.AUTO_EXPOSURE_N_SAMPLE,
    ) -> np.ndarray:
        """自动曝光调整 (比例迭代)。

        契约与 :meth:`DahengCamera.auto_exposure` 对齐: ``target_max`` /
        ``tolerance`` 均为 **0-255 灰度**单位, 返回调整后采集到的图像。

        MiiCam 没有可靠的 SDK 自动曝光闭环 (``put_AutoExpoEnable`` 与手动曝光
        相互干扰), 因此这里只做比例迭代: 每次按 ``exp * target / peak`` 调整
        (单步放大上限 3×), 且改曝光必须走 :meth:`reset_exposure_time`
        (Stop → put_ExpoTime → 重启拉流), 故慢于 Daheng。

        经验约束 (见模块文档): 曝光 <0.1ms 时信号淹没在噪声中; 峰值可能被锁在
        ~85, 因此高目标 (如 220) 常常不可达, 此时会以边界曝光退出。

        参数:
            target_max: 目标最大亮度 (0-255, 默认40)。
            tolerance: 峰值容差 (0-255, 默认5)。
            twice_valid: True 时要求连续两次落入容差范围才收敛 (默认True)。
            max_iterations: 最大迭代次数 (默认20)。
            n_sample: 每次估计峰值时的采样帧数 (默认1)。

        返回:
            np.ndarray: 调整后采集到的图像 (uint8/uint16, 取决于位深)。
        """
        self._ensure_open()
        if tolerance <= 0:
            raise ValueError("tolerance must be > 0")

        target_val = float(target_max)
        low = int(max(target_val - tolerance, 10))
        high = int(min(target_val + tolerance, 254))
        min_exp, max_exp = self.get_exposure_range()

        logger.info(
            "Auto exposure start: target={:.0f}±{:.0f} (range=[{}, {}]ms, max_iter={})",
            target_val,
            tolerance,
            min_exp,
            max_exp,
            max_iterations,
        )

        twice_ok = False
        img = self.get_numpy_image(n_sample, skip_first=True)

        for i in range(max(1, int(max_iterations))):
            # 0-255 灰度量纲 (与基类同一入口): 16-bit 帧满量程不是 255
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
                new_exp = float(np.clip(current * ratio, min_exp, max_exp))
                if abs(new_exp - current) < 1e-9:
                    break
                # reset_exposure_time 返回**已钳制 + 量化**的生效值; 边界判断必须用
                # 它, 用请求值会在「设备把请求钳到量程内」时永不退出。
                applied = float(self.reset_exposure_time(new_exp))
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
            "Auto exposure finished: exp={:.4f}ms, max={:.1f}",
            self.get_exposure_time_ms(),
            # 与循环内判据同量纲 (0-255 灰度): 直接打印原始满量程峰值会让
            # 16-bit / AveragedFrame 后端的日志比 target_max 大一个量级, 无法核对收敛。
            self._auto_exposure_peak(img),
        )
        return img

    def get_exposure_time_ms(self) -> float:
        """当前生效的曝光时间 (ms) —— 与 :meth:`DahengCamera.get_exposure_time_ms` 对称。

        以驱动侧缓存 ``exposure_time_ms`` 为权威: 它在 :meth:`reset_exposure_time`
        里已经过**钳制 + 量化到整数微秒** (``put_ExpoTime(int(ms*1000))``), 与设备
        实际使用的值一致。绝不可返回未经量化的原始请求 (那会虚报一个设备并未使用的
        曝光, issue #32)。

        但缓存只有在**驱动真的下发过曝光**之后才代表设备值。经
        :meth:`open_existing_configuration` 打开时驱动没有写曝光, 缓存只是构造参数,
        此时抛 :class:`CameraError` 而不是把旧缓存当成设备真值; 先显式调用
        :meth:`reset_exposure_time` / :meth:`set_exposure_ms` 后恢复可读。
        """
        if not self._exposure_value_known:
            raise CameraError(
                "MIICamera 曝光真值未知: 相机以保留现有配置方式打开, 未写入曝光; "
                "请先显式调用 reset_exposure_time() 或 set_exposure_ms()"
            )
        return float(self.exposure_time_ms)

    def _read_device_roi(self) -> tuple[int, int, int, int] | None:
        """读设备硬件 ROI ``(xOffset, yOffset, width, height)``; 读不到返回 ``None``。

        只读探测: 老封装/不支持硬件 ROI 的型号可能没有 ``get_Roi`` 或返回错误码,
        此时返回 ``None`` 由调用方明确报能力限制 —— 绝不返回猜测的 ``(0, 0)``。
        """
        try:
            x0, y0, width, height = self.cam.get_Roi()
        # policy: 能力探测, 失败不等于「零偏移」, 必须让调用方看到「不知道」
        except Exception as exc:
            logger.debug("MIICamera get_Roi() 不可用: {}: {}", type(exc).__name__, exc)
            return None
        return int(x0), int(y0), int(width), int(height)

    def get_window(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """从设备回读当前 ROI: ``((width, height), (cx, cy))``。

        与 :meth:`reset_window` 的中心约定互逆: ``cx = xOffset + width // 2``。
        四个值都来自 SDK ``get_Roi()`` 的设备回读, 因此打开相机后显示的是设备现有
        开窗与位置, 不是驱动构造参数。

        异常:
            CameraError: 该封装/型号没有可信的 ROI 回读 (``get_Roi()`` 不可用),
                或回读值无效 (宽/高 <= 0)。此时明确报错, 不用 ``((w, h), (w//2, h//2))``
                冒充设备窗口 —— 那等于猜一个 (0, 0) 偏移。
        """
        self._ensure_open()
        raw = self._read_device_roi()
        if raw is None:
            raise CameraError(
                "MIICamera 无法回读 ROI 窗口: 该 SDK 封装/型号没有 get_Roi() "
                "硬件 ROI 回读; 不返回猜测的 (0, 0) 中心"
            )
        x0, y0, width, height = raw
        if width <= 0 or height <= 0:
            raise CameraError(
                "MIICamera ROI 回读值无效: get_Roi() = "
                f"{(x0, y0, width, height)!r}; 该型号可能不支持硬件 ROI, "
                "请用 reset_window() 显式设定窗口"
            )
        return ((width, height), (x0 + width // 2, y0 + height // 2))

    def enable_auto_exposure(self, enable: bool = True, mode: int = 1) -> bool:
        """启用或关闭自动曝光。

        参数:
            enable: True 启用, False 关闭。
            mode: 自动曝光模式 (0=禁用, 1=连续, 2=单次)。

        返回:
            成功返回 True。
        """
        self._ensure_open()
        mode_value = 1 if enable else 0
        if enable and mode > 0:
            mode_value = mode
        self.cam.put_AutoExpoEnable(mode_value)
        return True

    def set_auto_exposure_target(self, target: int) -> int:
        """设置自动曝光的目标亮度。

        参数:
            target: 目标亮度值。范围 16-220, 默认 120。

        返回:
            实际设定的目标值。
        """
        self._ensure_open()
        target = max(16, min(220, target))
        try:
            self.cam.put_AutoExpoTarget(target)
        except miicam.HRESULTException:
            logger.warning("Auto exposure target not supported")
        return target

    def get_auto_exposure_state(self) -> dict:
        """获取当前自动曝光状态。

        返回:
            含 enabled、mode 与 target 的字典。
        """
        self._ensure_open()
        state = {"enabled": False, "mode": 0, "target": 120}
        try:
            state["mode"] = self.cam.get_AutoExpoEnable()
            state["enabled"] = state["mode"] > 0
            state["target"] = self.cam.get_AutoExpoTarget()
        except miicam.HRESULTException:
            logger.warning("Auto exposure not supported")
        return state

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
            成功返回 True, 不支持返回 False。
        """
        self._ensure_open()
        try:
            self.cam.put_AutoExpoRange(
                max_time_ms * 1000,
                min_time_ms * 1000,
                max_gain,
                min_gain,
            )
        except miicam.HRESULTException:
            logger.warning("Auto exposure range not supported")
            return False
        return True

    # =========================================================================
    # 窗口 / ROI
    # =========================================================================

    def reset_window(
        self,
        center: tuple[int, int] | tuple[np.intp, ...] = (0, 0),
        size: tuple[int, int] = (0, 0),
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """重设相机窗口的大小与位置。

        参数:
            center: 期望的窗口中心位置 (x, y)。
            size: 期望的窗口大小 (width, height)。用 (0, 0) 表示最大。

        返回:
            **设备回读**的生效 ``((width, height), (center_x, center_y))``; 回读不可用
            (型号无硬件 ROI) 时为请求值, 并记 warning —— 调用方不要假设请求值即生效值。
        """
        self._ensure_open()
        center = tuple(int(c) for c in center)

        try:
            self.cam.Stop()
        # policy: Stop() against a stream that is not running is an SDK error, not a caller failure
        except OSError:
            pass

        if size == (0, 0):
            width, height = self.cam.get_Resolution(0)
            x_offset = 0
            y_offset = 0
        else:
            width, height = int(size[0]), int(size[1])
            x_offset = max(0, center[0] - (width // 2))
            y_offset = max(0, center[1] - (height // 2))

        if x_offset < 0 or y_offset < 0:
            raise ValueError(
                f"Window center position: {center} must be within image, window size: {size}"
            )

        # 🔴 ``Miicam_put_Size`` **只接受设备枚举的分辨率档**, 任意尺寸一律
        # ``HRESULTException: 参数错误`` (IUA4100KPA 只认 2688×1520, 2026-12-18 实测:
        # 1344×760 / 672×380 均被拒)。旧实现拿它当"任意开窗尺寸"入口, 于是每次开窗
        # 都会落进 except 分支被静默拉回全帧 —— 2026-12-18 复测: 请求 128×128 时
        # ``get_window()`` 回读仍是 2688×1520, 即历史 SLM 脚本的 ROI 开窗从未生效。
        # 真正的硬件开窗入口是 ``put_Roi``, 尺寸在下面与位置一起下发。
        try:
            self.cam.put_Size(width, height)
        # policy: put_Size 只认档位, 拒绝任意尺寸是常态而非错误 —— 开窗交给 put_Roi
        except miicam.HRESULTException:
            logger.debug(
                "MIICamera put_Size({}, {}) 不是设备分辨率档, 改由 put_Roi 开窗",
                width,
                height,
            )

        # 窗口**位置**: 旧实现算完 offset 就丢掉了, 只下发尺寸, 于是「中心位置」
        # 从未真正生效。SDK 的硬件 ROI 入口是 put_Roi(x, y, w, h) (offset 必须是
        # 偶数), 这里补齐下发; 不支持硬件 ROI 的型号/封装会抛错 ⇒ 退化为只设尺寸
        # (与旧行为一致), 不让整个开窗失败。
        x_offset -= x_offset % 2
        y_offset -= y_offset % 2
        try:
            self.cam.put_Roi(x_offset, y_offset, width, height)
        # policy: 硬件 ROI 是可选能力 (MIICAM_FLAG_ROI_HARDWARE); 不支持时只丢位置
        except Exception as exc:
            logger.warning(
                "MIICamera 无法下发 ROI 位置 ({}, {}): {}: {}; 仅设置尺寸 {}x{}",
                x_offset,
                y_offset,
                type(exc).__name__,
                exc,
                width,
                height,
            )

        self.__update_properties()
        self.cam.StartPullModeWithCallback(None, None)

        # 返回**设备回读**的生效窗口; 回读不可用时退回请求值并明确标注未校验。
        raw = self._read_device_roi()
        if raw is not None:
            dev_x, dev_y, dev_w, dev_h = raw
            if dev_w > 0 and dev_h > 0:
                return (
                    (dev_w, dev_h),
                    (dev_x + dev_w // 2, dev_y + dev_h // 2),
                )
        logger.warning(
            "MIICamera 无法回读 ROI 以校验窗口; 返回请求值 {}x{} @ ({}, {})",
            width,
            height,
            x_offset,
            y_offset,
        )
        return (width, height), (x_offset + width // 2, y_offset + height // 2)

    # =========================================================================
    # 图像采集
    # =========================================================================

    def __take_one_shot(self) -> np.ndarray:
        """按配置的采集模式拍摄单张相机图像。"""
        if self._capture_mode == "callback":
            return self.__take_one_shot_callback()
        return self.__take_one_shot_wait()

    def __take_one_shot_wait(self) -> np.ndarray:
        """基于 WaitImageV3 的采集 (阻塞拉取)。"""
        return self._frame_puller.wait_image()

    def __take_one_shot_callback(self) -> np.ndarray:
        """基于回调的采集, 用 PullImageV4 (软件触发模式)。"""
        with self._callback_session:
            self.cam.Trigger(1)
            result = self.get_callback_frame(timeout=5.0)
            if result is None:
                raise MIICAMError("Timeout waiting for callback frame after trigger")
            img, _ = result
            return img

    def __take_newest(self, timeout: float = 5.0) -> np.ndarray:
        """等一帧**比上次交付更新**的帧 (回调流路径), 返回独立副本。

        只用 ``read_latest`` 会在同一帧上重复取 (间隔小于帧周期时), 多帧平均
        与 ``skip_first`` 都会失去语义; 这里按 sequence 严格递增, 帧率再高也
        不会拿到重复帧。超过 ``timeout`` 仍无新帧则报错, 与拉流路径超时同口径。
        """
        deadline = time.perf_counter() + timeout
        while True:
            latest = self.read_latest()
            if latest is not None and latest[1] > self._averaged_sequence:
                img, sequence = latest
                self._averaged_sequence = sequence
                return np.array(img, copy=True)
            if time.perf_counter() >= deadline:
                raise MIICAMError(
                    f"回调流 {timeout}s 内没有新帧: 相机可能已停流或掉线"
                )
            time.sleep(0.001)

    def get_numpy_image(
        self,
        n_sample: int = 1,
        skip_first: bool = True,
    ) -> np.ndarray:
        """获取相机图像数据并做平均。

        参数:
            n_sample: 平均的采样数。必须 > 0。
            skip_first: 是否跳过第一帧 (常常不稳定)。

        返回:
            处理后的平均图像。
        """
        if n_sample <= 0:
            raise ValueError("Sample count must be > 0")

        # 回调流在跑时, 每次取帧必须是**新**的一帧: 直接重复取最新槽位会拿到
        # 同一帧, 平均失去意义。skip_first 的语义 (丢掉第一张) 与拉流路径一致。
        if getattr(self, "_callback_mode_active", False):
            take = self.__take_newest
        else:
            take = self.__take_one_shot
        first_img = take()
        if skip_first and getattr(self, "_callback_mode_active", False):
            first_img = take()

        if n_sample == 1:
            return first_img

        total = np.zeros(first_img.shape, dtype=np.float64) if skip_first else first_img.astype(np.float64)
        for _ in range(n_sample if skip_first else n_sample - 1):
            total += take()
        #: 满量程按**生效位深**标注, 不按 dtype: MONO12/14 帧装进 uint16 容器时,
        #: 按 dtype 会得到 65535, 而真实满量程是 4095/16383 (issue #246)。
        return AveragedFrame(total / n_sample, first_img.dtype, full_scale=self._full_scale(first_img.dtype))

    # =========================================================================
    # 回调模式 (连续拉流)
    # =========================================================================

    def start_stream(
        self,
        on_frame: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        """覆写基类: 直接进入 SDK 回调模式 (不额外开轮询线程)。

        ``on_frame`` 只收图像 (基类契约); SDK 回调的 ``frame_info`` 仍可从
        :meth:`get_callback_frame` 路径取, 本方法不转交。
        """
        if on_frame is None:
            self.start_callback_mode(None)
            return

        def _adapter(image: np.ndarray, _frame_info: object = None) -> None:
            on_frame(image)

        # 持有引用, 防止回调闭包被 GC (SDK 侧只保存函数对象)
        self._stream_frame_callback = _adapter
        self.start_callback_mode(_adapter)

    def stop_stream(self) -> None:
        """覆写基类: 退出 SDK 回调模式。"""
        self._stream_frame_callback = None
        self.stop_callback_mode()

    def start_callback_mode(
        self,
        callback: Callable | None = None,
    ) -> None:
        """启动带帧通知回调函数的拉流模式。

        回调运行在 SDK 内部线程里。务必保持轻量 —— 不要在其中做重处理, 也不要
        回头调用 SDK。

        参数:
            callback: 每来一帧新图像就被调用的函数, 签名为 (image, frame_info)。
                      为 None 时使用内部缓冲回调。
        """
        self._ensure_open()
        self._callback_session.start(callback)
        logger.info("Callback mode started")

    def stop_callback_mode(self) -> None:
        """停止回调模式并释放回调相关资源。"""
        self._callback_session.stop()
        logger.info("Callback mode stopped")

    # ===================================
    # 最新帧路径 (实时显示用)
    # ===================================

    def read_latest(self) -> tuple[np.ndarray, int] | None:
        """取**当前最新**一帧, 从不排队; 相机未出过帧时返回 ``None``。

        与 :meth:`get_numpy_image` 的区别: 后者走 ``WaitImageV3`` / 回调信箱,
        SDK 侧按到达顺序交付, 消费速度跟不上采集速度时**积压**的旧帧会逐帧
        送达, 实时画面因此落后越来越多。本方法只读回调线程写入的最新槽位,
        消费慢时丢掉的是中间旧帧, 画面始终跟到采集前沿。

        返回 ``(image, sequence)``: ``sequence`` 每次新帧 +1, 调用方可据此
        统计「这一帧是不是新的」。**图像为只读视图**, 与回调线程共享同一
        缓冲; 需要改写或用完继续持有 (如送记录器) 时调用方必须 ``copy()``。

        只有回调模式 (:meth:`start_callback_mode`) 下才持续更新; 未开回调
        模式时返回 ``None``, 调用方应回退 :meth:`get_numpy_image`。
        """
        with self._latest_lock:
            self._latest_fetch_count += 1
            frame = self._latest_frame
            sequence = self._latest_sequence
        if frame is None:
            return None
        if sequence == self._latest_delivered_sequence:
            # 没有新帧: 返回的是上一帧, 如实记一次「陈旧」, 不伪装成新帧。
            self._latest_stale_count += 1
        else:
            self._latest_delivered_sequence = sequence
        return frame, sequence

    def latest_frame_age(self) -> float | None:
        """最近一帧从解码完成到现在的时长 (秒); 从未出帧返回 ``None``。

        它衡量的是「调用方拿到一帧时, 这帧在槽位里已经等了多久」—— 即实时
        链路追上采集前沿之前残留的等待量, 是积压型延迟的直接读数。
        """
        with self._latest_lock:
            stamp = self._latest_frame_time
        if stamp <= 0.0:
            return None
        return time.perf_counter() - stamp

    def latest_frame_stats(self) -> dict[str, int]:
        """最新帧路径的计数: 取帧次数 / 陈旧次数 / 回调累计出新帧数。"""
        with self._latest_lock:
            return {
                "fetches": self._latest_fetch_count,
                "stale": self._latest_stale_count,
                "frames": self._latest_sequence,
            }

    def _note_frame_loss(self, n_event: int, exc: BaseException) -> None:
        """记录一次 SDK 回调取帧失败 (计数 + 限流日志), 不向外抛。

        这个 handler 原先是 `except Exception: pass`。在回调线程里抛出会毁掉厂商
        SDK 的线程, 但静默吞掉会把「这一帧被丢了」变成只有 ``get_callback_frame``
        超时时才看得见、且完全无从归因的现象 —— 与本项目多次踩过的「指标静默读出
        0/空」同一类。计数同时让上层能区分「没有帧」与「帧到了但解不出来」。

        限流是必需的: 回调按帧率触发, 若每帧失败都记 warning, 30 fps 就是每分钟
        1800 条。首帧失败与其后每 100 次记 warning, 其余记 debug。
        """
        self._callback_error_count += 1
        count = self._callback_error_count
        message = (
            f"MIICAM 回调取帧失败 (nEvent={n_event}, 累计第 {count} 次): "
            f"{type(exc).__name__}: {exc}"
        )
        if count == 1 or count % 100 == 0:
            logger.warning(message)
        else:
            logger.debug(message)

    def _frame_callback(
        self,
        nEvent: int,
        ctx: object,
        user_callback: Callable[[np.ndarray, miicam.MiicamFrameInfoV3], None]
        | None = None,
    ) -> None:
        """SDK 内部回调: 有新帧可用时被调用。"""
        if nEvent == miicam.MIICAM_EVENT_IMAGE:
            try:
                bufsize, bits, dtype = self._get_buffer_params()
                buffer = (ctypes.c_char * bufsize)()
                frame_info = miicam.MiicamFrameInfoV3()
                self._frame_puller.pull_image_v4(buffer, bits, frame_info)
                img_data = np.frombuffer(buffer, dtype=dtype)
                img = self._decode_image(img_data)

                # 最新一帧槽位: 无条件覆盖 —— 消费端慢时丢旧帧, 不积压。
                # 时间戳在解码后立刻取, 使队列等待时长可测 (见 latest_frame_age)。
                with self._latest_lock:
                    self._latest_frame = img
                    self._latest_sequence += 1
                    self._latest_frame_time = time.perf_counter()

                # SDK 仅传两个位置参数, 用户回调来自会话层 ``self._callback_user``;
                # 显式传入 (测试/直接调用) 优先。
                active_callback = user_callback
                if active_callback is None:
                    active_callback = getattr(self, "_callback_user", None)

                if active_callback is not None:
                    active_callback(img, frame_info)
                else:
                    with self._callback_buffer_lock:
                        self._callback_buffer = img
                        self._callback_frame_info = frame_info
                        self._callback_new_frame.set()
            # policy: an SDK callback thread must not raise into vendor code; the loss is recorded and the frame reader sees it
            except Exception as exc:  # 保留宽泛捕获: 采集回调横跨 SDK/ctypes/numpy/用户回调, 异常类型不可枚举
                self._note_frame_loss(nEvent, exc)
        elif nEvent == miicam.MIICAM_EVENT_STILLIMAGE:
            try:
                bufsize, bits, dtype = self._get_buffer_params()
                buffer = (ctypes.c_char * bufsize)()
                frame_info = miicam.MiicamFrameInfoV3()
                self._frame_puller.pull_still_image(buffer, bits, frame_info)
                img_data = np.frombuffer(buffer, dtype=dtype)
                img = self._decode_image(img_data)

                # SDK 仅传两个位置参数, 用户回调来自会话层 ``self._callback_user``;
                # 显式传入 (测试/直接调用) 优先。
                active_callback = user_callback
                if active_callback is None:
                    active_callback = getattr(self, "_callback_user", None)

                if active_callback is not None:
                    active_callback(img, frame_info)
                else:
                    with self._callback_buffer_lock:
                        self._callback_buffer = img
                        self._callback_frame_info = frame_info
                        self._callback_new_frame.set()
            # policy: an SDK callback thread must not raise into vendor code; the loss is recorded and the frame reader sees it
            except Exception as exc:  # 保留宽泛捕获: 采集回调横跨 SDK/ctypes/numpy/用户回调, 异常类型不可枚举
                self._note_frame_loss(nEvent, exc)

    def get_callback_frame(
        self, timeout: float = 1.0
    ) -> tuple[np.ndarray, miicam.MiicamFrameInfoV3] | None:
        """从回调模式取最新一帧。

        参数:
            timeout: 等待新帧的最长时间, 单位秒。

        返回:
            (image, frame_info) 的 tuple; 超时时返回 None。
        """
        if self._callback_new_frame.wait(timeout=timeout):
            with self._callback_buffer_lock:
                self._callback_new_frame.clear()
                return (self._callback_buffer, self._callback_frame_info)
        return None

    # =========================================================================
    # 触发模式 (软件触发)
    # =========================================================================

    def set_trigger_mode(self, mode: int) -> None:
        """设置相机触发模式。

        参数:
            mode: 0 = 视频模式 (默认)
                  1 = 软件 / 仿真触发
                  2 = 外部触发 (上升沿)
                  3 = 外部 + 软件触发
        """
        self._ensure_open()
        self._stop_streaming()
        self.cam.put_Option(miicam.MIICAM_OPTION_TRIGGER, mode)
        logger.info("Trigger mode set to {}", mode)

    def get_trigger_mode(self) -> int:
        """获取当前触发模式。

        返回:
            当前触发模式 (0=视频, 1=软件, 2=外部, 3=两者)。
        """
        self._ensure_open()
        return self.cam.get_Option(miicam.MIICAM_OPTION_TRIGGER)

    def trigger(self, n_images: int = 1) -> None:
        """发送一次软件触发。

        调用本方法前, 相机必须处于触发模式 (set_trigger_mode(1)) 且正在拉流
        (StartPullModeWithCallback)。

        参数:
            n_images: 要采集的图像张数。
                      0 = 取消触发, 0xFFFF = 连续。
        """
        self._ensure_open()
        self.cam.Trigger(n_images)

    def trigger_sync(
        self,
        n_images: int = 1,
        timeout_ms: int = 0,
    ) -> np.ndarray:
        """软件触发并同步等待图像。

        把 Trigger 与 WaitImageV3 合在一次调用里。相机必须处于触发模式且正在拉流。

        参数:
            n_images: 要采集的图像张数 (单次触发填 1)。
            timeout_ms: 超时, 单位 ms。0 = 自适应 (曝光 × 5, 最小 300ms)。

        返回:
            采集到的图像, 为 numpy 数组。
        """
        self._ensure_open()

        self.cam.Trigger(n_images)

        if timeout_ms == 0:
            timeout_ms = max(300, int(self.exposure_time_ms * 5))

        bufsize, bits, dtype = self._get_buffer_params()
        buffer = (ctypes.c_char * bufsize)()
        frame_info = miicam.MiicamFrameInfoV3()

        max_retries = 2
        for attempt in range(max_retries):
            try:
                self.cam.WaitImageV3(timeout_ms, buffer, 0, bits, 0, frame_info)
                break
            except miicam.HRESULTException as e:
                hr = getattr(e, "hr", 0)
                if hr in (0x8000000A, 0x8001011F) and attempt < max_retries - 1:
                    time.sleep(0.02)
                    continue
                raise MIICAMError(
                    f"trigger_sync timeout: hr=0x{hr & 0xFFFFFFFF:08x}"
                ) from e

        img_data = np.frombuffer(buffer, dtype=dtype)
        return self._decode_image(img_data)

    # =========================================================================
    # 静态图像 (Snap) —— 高分辨率采集
    # =========================================================================

    def snap(self, resolution_index: int = 0xFFFFFFFF) -> None:
        """触发一次静态图像采集 (Snap)。

        相机临时切到指定分辨率, 采集一帧, 再切回预览分辨率。

        参数:
            resolution_index: Snap 使用的分辨率索引。0xFFFFFFFF = 当前
                            预览分辨率。
        """
        self._ensure_open()
        self.cam.Snap(resolution_index)

    def pull_still_image(self) -> tuple[np.ndarray, miicam.MiicamFrameInfoV3]:
        """在 Snap 事件之后拉取静态图像。

        返回:
            (image, frame_info) 的 tuple。
        """
        self._ensure_open()

        bufsize, bits, dtype = self._get_buffer_params()
        buffer = (ctypes.c_char * bufsize)()
        frame_info = miicam.MiicamFrameInfoV3()

        self._frame_puller.pull_still_image(buffer, bits, frame_info)

        img_data = np.frombuffer(buffer, dtype=dtype)
        img = self._decode_image(img_data)
        return img, frame_info

    def get_still_resolution_count(self) -> int:
        """获取可用静态图像分辨率的数量。"""
        self._ensure_open()
        return self.cam.StillResolutionNumber()

    def get_still_resolution(self, index: int) -> tuple[int, int]:
        """获取某个静态图像分辨率的尺寸。"""
        self._ensure_open()
        return self.cam.get_StillResolution(index)

    # =========================================================================
    # 拉流控制
    # =========================================================================

    def pause(self, b_pause: bool = True) -> None:
        """暂停或恢复视频流。"""
        self._ensure_open()
        self.cam.Pause(1 if b_pause else 0)

    def _stop_streaming(self) -> None:
        """停止拉流 (内部辅助)。"""
        if self.cam:
            try:
                self.cam.Stop()
            # policy: Stop() against a stream that is not running is an SDK error, not a caller failure
            except OSError:
                pass
            time.sleep(0.3)
        self._callback_mode_active = False

    # =========================================================================
    # 内部辅助
    # =========================================================================

    def _get_buffer_params(self) -> tuple[int, int, type]:
        """按当前格式取缓冲区大小、位数与 numpy dtype。"""
        if getattr(self, "_pixel_format", None) == "YUV422":
            return (self.cam_width * self.cam_height * 2, 8, np.uint8)
        elif self._bit_depth == 8:
            return (self.cam_width * self.cam_height, 8, np.uint8)
        else:
            return (self.cam_width * self.cam_height * 2, 16, np.uint16)

    def _decode_image(self, img_data: np.ndarray) -> np.ndarray:
        """按像素格式解码原始图像数据。"""
        if getattr(self, "_pixel_format", None) == "YUV422":
            img_yuv = img_data.reshape((self.cam_height, self.cam_width * 2))
            return img_yuv[:, ::2]
        return img_data.reshape((self.cam_height, self.cam_width))

    def __update_properties(self):
        self._ensure_open()
        # 出帧尺寸以 ``get_FinalSize`` 为准 (ROI + rotate + binning 之后的**实际**尺寸);
        # ``get_Size`` 返还的是设备分辨率档, put_Roi 开窗后它不变 (2026-12-18 实测:
        # 672×380 的 ROI 下 get_Size 仍报 2688×1520), 用它 reshape 会直接崩。
        self.cam_width, self.cam_height = self.cam.get_FinalSize()
        if self.cam_width <= 0 or self.cam_height <= 0:
            self.cam_width, self.cam_height = self.cam.get_Size()
        logger.info(
            f"Open cam {self._sn} success. width={self.cam_width}, height={self.cam_height}"
        )
        self.xv, self.yv = self.__get_grid(self.cam_width, self.cam_height)

    @staticmethod
    def __get_grid(width: int, height: int):
        x = np.arange(0, width)
        y = np.arange(0, height)
        xv, yv = np.meshgrid(x, y)
        return xv, yv

    @staticmethod
    def get_cam_list():
        """获取可用相机列表。"""
        return miicam.Miicam.EnumV2()
