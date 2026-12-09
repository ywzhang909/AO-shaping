from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Self

import numpy as np
import numpy.typing as npt

from ao_shaping.drivers.ccd import BaseCamera
from ao_shaping.drivers.ccd.base import AveragedFrame, CameraError
from ao_shaping.drivers.ccd.common import ExposureTime
from ao_shaping.drivers.ccd.daheng import _bit_depth, constants, discovery
from ao_shaping.drivers.ccd.pixel_size import (
    ensure_model_pixel_size_um,
    resolve_model_pixel_size_um,
    store_model_pixel_size_um,
)
from ao_shaping.utils.io import paths
from ao_shaping.utils.io.device_config import ConfigHandler, DeviceParam, param
from ao_shaping.utils.io.file import ROOT_DIR as PROJECT_ROOT
from ao_shaping.utils.io.file import logger

_SDK_IMPORT_ERROR: str | None = None
try:
    import gxipy as gx  # type: ignore[import-untyped]
except (ImportError, OSError) as e:
    gx = None  # type: ignore[assignment]
    _SDK_IMPORT_ERROR = f"{type(e).__name__}: {e}"
    logger.error(f"Daheng SDK import failed: {e}")

# ── CCD 配置参数 ─────────────────────────────────────────


_CCD_CONFIG_DIR = PROJECT_ROOT / "data" / "ccd_configs"
_DEFAULT_CCD_CONFIG_DIR = _CCD_CONFIG_DIR


def _config_dir() -> Path:
    """CCD 配置目录: 模块常量 (测试可覆盖) 优先, 否则走统一解析器。

    解析器优先级: 环境变量 ``CCD_CONFIG_DIR`` → 配置文件 ``[paths] ccd_config_dir``
    → 默认 ``<锚定目录>/data/ccd_configs``。import 期不读盘, 调用时才解析。
    """
    if _CCD_CONFIG_DIR is not _DEFAULT_CCD_CONFIG_DIR:
        return _CCD_CONFIG_DIR
    return paths.device_config_dir("ccd")


@dataclass
class CCDParams(DeviceParam):
    """Daheng 相机配置参数。"""

    cam_id: int = param(default=0, cast=int)
    exposure_time_ms: float = param(default=0.0, cast=float)
    skip_sampling: bool = param(default=False, cast=bool)
    bit_depth: int = param(default=8, cast=int)


# 模块级单例，所有 DahengCamera 实例共用
CCD_CONFIG = ConfigHandler(_config_dir, "ccd", CCDParams)


class DahengCamera(BaseCamera):
    #: 位深 → GenICam ``PixelFormat`` 名。单一来源在 ``_bit_depth`` 叶子 (见该文件
    #: docstring: 12 bit 必须落到 MONO12, 不允许静默回落成 MONO8)。
    _BIT_DEPTH_PIXEL_FORMATS: ClassVar[dict[int, str]] = (
        _bit_depth._BIT_DEPTH_PIXEL_FORMATS
    )

    #: 大恒可切换的档位 = 上面真的映射到 PixelFormat 的那些 (单一来源, 别再抄一遍)。
    supported_bit_depths: ClassVar[tuple[int, ...]] = tuple(_BIT_DEPTH_PIXEL_FORMATS)

    #: 开流前预分配的 SDK 缓冲数 (2026-12-08 真机矩阵实测: NewestOnly 下
    #: 1 帧时帧虽完成 (StreamDeliveredFrameCount 递增) 但 get_image 永远返回 None,
    #: 2 帧为该模式下可取帧的最小值)。本项目 CCD 多用于闭环, 取最新帧优先:
    #: StreamBufferHandlingMode=NewestOnly 缓冲队列满时丢弃最旧帧、只保留最新帧,
    #: 缓冲数 2 使队列最多滞留一帧, get_image() 拿到的是最新可用帧而非滞留旧帧。
    #: SDK 手册只给出 [1, 0xffffffff] 的合法范围, 未规定 3~6; 2 帧是闭环取最新帧的口径。
    STREAM_BUFFER_COUNT: ClassVar[int] = 2

    @classmethod
    def from_params(cls, params: Any, **overrides: Any) -> Self:
        """由驱动参数对象构造一个大恒相机。"""
        kwargs = {
            "cam_id": getattr(params, "cam_id", 0),
            "exposure_time_ms": getattr(params, "exposure_time_ms", 0.0),
            "skip_sampling": getattr(params, "skip_sampling", False),
            "bit_depth": getattr(params, "bit_depth", 8),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def __init__(
        self,
        cam_id: int = 0,
        exposure_time_ms: float = 0.0,
        skip_sampling: bool = False,
        bit_depth: int = 8,
    ):
        self._init_values = {
            "cam_id": cam_id,
            "exposure_time_ms": exposure_time_ms,
            "skip_sampling": skip_sampling,
            "bit_depth": bit_depth,
        }
        # 使用 defaults + __init__ 参数解析（尚未连接，无序列号）
        params = CCD_CONFIG.resolve_from_config({}, init_values=self._init_values)

        # device_manager 延迟到连接路径 (initialize) 才创建,
        # 使无 SDK 环境 (Linux 离线) 下构造实例不抛 NameError。
        self._device_manager = None
        self.cam_id = params.cam_id
        self.__exposure_time_ms = ExposureTime(params.exposure_time_ms)
        self.skip_sampling = params.skip_sampling
        # 位深只有一处存储: 公开的 `bit_depth` (契约见 BaseCamera)。这里先记**请求值**,
        # open() 经 set_bit_depth 用设备回读真值覆盖它 —— 不再另设私有缓存。
        self.bit_depth = params.bit_depth

        self.cam = None
        self._sn: str | None = None
        self.cam_width, self.cam_height = 0, 0
        #: 相机型号 (SDK 的 DeviceModelName), initialize() 时确定。
        self._model: str | None = None
        #: 像元尺寸显式覆盖 (µm); None = 按型号解析。
        self._pixel_size_um: float | None = None
        #: SDK 取流是否在跑。唯一置真点: ``stream_on()`` **成功返回之后**
        #: (``initialize`` 末尾、``reset_window`` 的 finally 复流); 置假点: 任何
        #: ``stream_off()`` 之后 (``close``、``reset_window`` 停流)。
        #: 它是「未开流不许取帧」的唯一把关: 停流状态下 ``data_stream[0].get_image()``
        #: **永不返回** (阻塞等一帧不会来的数据), 故 ``__take_one_shot`` 以本标记为准
        #: 直接抛 ``CameraError``, 不裸等 SDK。失败路径保持为假 = 不取帧 (失败即安全)。
        self._acquisition_on = False
        #: 驱动侧触发状态 (软件标记, 每次 set_trigger_mode 后由设备回读确认)。
        #: 只影响取帧等待策略: 触发模式下 __take_one_shot 用有限超时, 避免无触发
        #: 时 SDK 的 get_image() 无限阻塞。close() 后归零。
        self._trigger_enabled = False
        #: 触发模式下等待一帧的超时 (秒); 可在实例上直接改, 0/负数按 0 处理。
        self.trigger_frame_timeout_s = float(self.TRIGGER_FRAME_TIMEOUT_S)
        #: 连续模式下等待一帧的超时 (秒)。SDK 的 get_image() 在无帧到达时会一直
        #: 阻塞, 不设上限会让 __take_one_shot 的 while True 变成无声死循环。
        #: 可在实例上直接改; 长曝光 (>5 s) 需相应调大。0/负数按 0 处理。
        self.continuous_frame_timeout_s = float(self.CONTINUOUS_FRAME_TIMEOUT_S)

    @property
    def device_manager(self):
        """惰性创建并缓存 gxipy DeviceManager (仅连接路径使用, 无 SDK 时 ``gx`` 未定义)。"""
        if self._device_manager is None:
            self._device_manager = gx.DeviceManager()  # type: ignore[name-defined]
        return self._device_manager

    @device_manager.setter
    def device_manager(self, value) -> None:
        self._device_manager = value

    @property
    def cam_type(self) -> str:
        return "daheng"

    def open(self) -> None:
        """打开相机设备 (initialize 的别名)。

        契约 (与 :class:`~ao_shaping.drivers.ccd.base.BaseCamera` 一致):
        成功返回 ``None``; 失败抛异常并携带具体信息
        (``ConnectionAbortedError`` 未找到设备 / ``CameraError`` 初始化失败)。
        """
        self.initialize()

    def open_existing_configuration(self) -> None:
        """打开相机并**沿用设备当前配置** (不写曝光 / AE / ROI / 增益 / 位深)。

        应用默认走这条路径: 相机在别的软件里配好的曝光与开窗就是用户要显示的值,
        驱动只回读 (:meth:`get_exposure_time_ms` / :meth:`get_window` / ``bit_depth``),
        不主动改写。必要的触发复位 (设备持久寄存器, 见 ``initialize`` 的实测记录) 与
        开流仍然执行, 否则连续拉流会因残留 ``TriggerMode=On`` 永不出帧。

        ``_preserve_device_config`` 用 ``try/finally`` 复位: ``open()`` 失败也不让
        标记泄漏到下一次调用, 旧 ``open()`` 行为因此保持不变。
        """
        self._preserve_device_config = True
        try:
            self.open()
        finally:
            self._preserve_device_config = False

    def close(self) -> None:
        """关闭相机设备并释放资源 (分层兜底: 任一步失败都继续释放, 幂等)。

        ``stream_off`` 抛错**不能**跳过 ``close_device`` —— 否则设备句柄泄漏, 下一次
        ``open_device_by_sn`` 直接撞 ``REPEAT_OPENED``。无论成败都清空
        ``cam`` / ``_sn`` / ``_acquisition_on``: 失败后若留下一个「看似已打开」的对象,
        下一次取帧就会拿死句柄去调 SDK。先 ``stop_stream()`` 让后台取流线程退出,
        再动设备。未打开时是 no-op。
        """
        if self.cam:
            self.cam_width, self.cam_height = 0, 0
            self.stop_stream()
            #: 先落标记再停流: 万一 stream_off 抛错, 也不会留下「标记说在取流、
            #: 设备其实已停」的状态 —— 那正是 __take_one_shot 死等的入口。
            self._acquisition_on = False
            try:
                self.cam.stream_off()
            except Exception as e:  # SDK 抛出的类型不可枚举 (gxiapi 无稳定基类)
                logger.warning(f"close: stream_off 失败 ({type(e).__name__}: {e}), 仍继续释放设备")
            self._release_device_quietly("close 失败")

    def _release_device_quietly(self, context: str) -> None:
        """还设备句柄并清空状态; 自身**绝不抛异常**。

        释放路径上的二次异常会盖掉真正的原始错误 (``close()`` 的 ``stream_off`` 失败、
        ``initialize()`` 的配置失败), 排查时就只剩一个看不懂的 SDK 报错。故这里一律
        降级成 warning, 但 ``cam`` / ``_sn`` / ``_acquisition_on`` 必须清空 ——
        留着一个死句柄比报不出二次异常危险得多。
        """
        cam, self.cam = self.cam, None
        self._sn = None
        self._acquisition_on = False
        #: 驱动侧触发标记归零。⚠️ 设备侧 TriggerMode/TriggerSource 是**持久寄存器**,
        #: 关闭/重开设备**不会**清掉它 (2026-12-04 跨进程残留实测); open() 必须在
        #: ``_configure_opened_device`` 里显式 ``set_trigger_mode(False)`` 复位设备态。
        self._trigger_enabled = False
        if cam is None:
            return
        try:
            cam.close_device()
        except Exception as e:  # 同上: SDK 抛出的类型不可枚举
            logger.warning(f"{context}: close_device 也失败 ({type(e).__name__}: {e}); 句柄可能已泄漏")

    @property
    def sn(self) -> str | None:
        """获取相机序列号。"""
        return self._sn

    @property
    def model_name(self) -> str | None:
        """相机型号 (SDK ``DeviceModelName``), 未打开时为 ``None``。"""
        return self._model

    @property
    def pixel_size_um(self) -> float:
        """像元边长 (µm): 型号配置 → 已知型号表 → 抛 :class:`CameraError`。

        大恒可接入不同型号, 像元尺寸因此**不写死在驱动里**: 按型号从
        ``<CCD_CONFIG_DIR>/ccd/models.json`` 载入 (见 :mod:`ao_shaping.drivers.ccd.pixel_size`)。
        型号未登记在这里报错, 不回落"差不多"的数 —— 它决定全部远场物理标度。

        Raises:
            CameraError: 相机未打开 (型号未知), 或该型号未登记像元尺寸。
        """
        if self._pixel_size_um is not None:
            return float(self._pixel_size_um)
        if not self._model:
            raise CameraError(
                "相机尚未打开, 型号未知 ⇒ 像元尺寸无法确定; "
                "请先 initialize()/open() 再读取 pixel_size_um"
            )
        return resolve_model_pixel_size_um(self._model)

    def ensure_pixel_size_um(self, *, prompt=None) -> float:
        """确保当前型号的像元尺寸已登记; 未登记则询问用户并写入配置。

        脚本侧入口 (驱动本身不交互); 录入一次后同型号后续运行直接命中 ``models.json``。

        Args:
            prompt: 提问函数, 默认 ``input``。
        """
        if not self._model:
            raise CameraError("相机尚未打开, 型号未知 ⇒ 无法登记像元尺寸")
        value = ensure_model_pixel_size_um(self._model, prompt=prompt)
        self._pixel_size_um = value
        return value

    def store_pixel_size_um(self, pixel_size_um: float) -> None:
        """把当前型号的像元尺寸写入型号配置, 并作为本实例的显式值。"""
        if not self._model:
            raise CameraError("相机尚未打开, 型号未知 ⇒ 无法登记像元尺寸")
        store_model_pixel_size_um(self._model, pixel_size_um)
        self._pixel_size_um = float(pixel_size_um)

    def is_connected(self) -> bool:
        """检查相机是否已连接且就绪。"""
        return self.cam is not None and self._sn is not None

    def _resolve_model(self, dev_info: dict) -> str | None:
        """确定相机型号名: 设备列表项 → GenICam ``DeviceModelName``。

        像元尺寸按型号登记, 所以型号必须在 ``initialize`` 时就定下来; 拿不到就留
        ``None``, 之后读 ``pixel_size_um`` 会明确报错, 而不是猜。
        """
        raw: Any = dev_info.get("model_name", "") or ""
        if isinstance(raw, tuple):
            raw = raw[0] if raw else ""
        name = str(raw).strip()
        if name:
            return name
        feature = getattr(self.cam, "DeviceModelName", None)
        if feature is None:
            return None
        raw = feature.get()
        return str(raw).strip() or None

    def load_config(self) -> dict:
        """加载当前设备的配置文件。

        Returns:
            配置字典；无序列号或文件不存在时返回空字典。
        """
        if not self._sn:
            return {}
        return CCD_CONFIG._manager.load_config(self._sn)

    def save_config(self) -> None:
        """将当前参数保存到 JSON 配置文件。"""
        if not self._sn:
            logger.warning("未获取到序列号，跳过配置保存")
            return
        config = CCD_CONFIG.collect(self)
        CCD_CONFIG._manager.save_config(self._sn, config)
        config_file = CCD_CONFIG._manager._get_config_file(self._sn)
        logger.info(f"相机配置已保存: {config_file}")

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _require_sdk(self) -> None:
        """SDK 不可用 (``gx is None``) 时报可行动的错误, 而不是 ``NameError``。"""
        if gx is None:
            raise CameraError(
                f"gxipy SDK 不可用 ({_SDK_IMPORT_ERROR or 'import failed'}); "
                "大恒相机需要 libs/gxipy 在 PYTHONPATH 上"
            )

    def initialize(self):
        """初始化相机设备。

        依次执行: 关闭旧设备 → 更新设备列表 → 打开设备 (处理 REPEAT_OPENED) →
        读曝光范围并钳制请求曝光 → 关 SDK 自动曝光 → 设增益/位深/合并/偏移/宽高 →
        记序列号与型号 → 加载并应用配置 → 更新属性 → 设流缓冲 4 帧 + NewestOnly → 开流。
        找不到设备记错误并抛 ConnectionAbortedError。
        """
        self._require_sdk()
        # 关闭之前打开的相机设备（如果有）
        self.__exit__(None, None, None)

        # 更新设备列表并获取设备信息列表
        _, dev_info_list = self.device_manager.update_device_list()
        # 检查设备列表长度是否小于等于指定的相机ID
        if not dev_info_list or len(dev_info_list) <= self.cam_id:
            error_info = f"Camera ID {self.cam_id} not found. "
            if dev_info_list:
                error_info += (
                    f" Available cameras: {[_.get('sn') for _ in dev_info_list]}."
                )
            logger.error(error_info)
            raise ConnectionAbortedError(error_info)

        sn = dev_info_list[self.cam_id].get("sn")
        try:
            self.cam = self.device_manager.open_device_by_sn(sn)
        except gx.gxiapi.InvalidAccess as e:  # type: ignore[attr-defined]
            if "REPEAT_OPENED" in str(e) or "device has been open" in str(e):
                logger.warning(
                    f"Device {sn} already opened, attempting to reinitialize..."
                )
                self.device_manager = gx.DeviceManager()
                self.cam = self.device_manager.open_device_by_sn(sn)
            else:
                raise
        self._ensure_open("camera not found")
        #: 设备句柄已拿到 ⇒ 从这里到 ``stream_on`` 之间任何一步失败都必须**主动还句柄**。
        #: 半开状态 (cam 非空、配置没做完) 是最坏的一种: ``_ensure_open`` 会放行,
        #: 调用方拿着一个曝光/位深/窗口都没配好的设备继续跑, 且句柄泄漏到下次 open。
        try:
            self._configure_opened_device(sn, dev_info_list[self.cam_id])
        except BaseException:
            self._release_device_quietly(f"initialize 失败 (sn={sn})")
            raise

    def _configure_opened_device(self, sn: str, dev_info: dict) -> None:
        """打开设备之后、``stream_on`` 之前的全部配置 (``initialize`` 的后半段)。

        抽成方法只为让 :meth:`initialize` 能用 try/except 兜住「已打开但未配好」的
        中间态: 失败路径统一走 :meth:`_release_device_quietly`, 不留半开设备。
        配置顺序即 ``initialize`` docstring 里那条链, 不要在没看清依赖的情况下重排
        (曝光范围 → 钳制请求曝光 → 关 SDK 自动曝光 → 增益/位深/合并/偏移/宽高)。

        参数:
            sn: 设备序列号 (``initialize`` 从 ``update_device_list`` 取到的那一个)。
            dev_info: 同一台设备的 SDK 设备信息字典, 供 :meth:`_resolve_model` 解析型号。
        """
        preserve = self._preserve_device_config
        # 曝光范围是**只读**查询, 保留配置模式下也要刷新本地 min/max ——
        # reset_exposure_time 用它做钳制边界, 让它与设备同步, 但不写设备。
        # 设置相机的曝光时间
        float_range = self.cam.ExposureTime.get_range()
        if float_range:
            # gxipy SDK 的 ExposureTime 单位是微秒 (μs)，
            # 转换为毫秒 (ms) 存入内部 ExposureTime，保证全驱动统一用 ms。
            self.__exposure_time_ms.min = float_range["min"] / 1000.0
            self.__exposure_time_ms.max = float_range["max"] / 1000.0
            logger.info(
                "Exposure time range: {:.1f}~{:.1f} µs ({:.3f}~{:.3f} ms)",
                float_range["min"],
                float_range["max"],
                self.__exposure_time_ms.min,
                self.__exposure_time_ms.max,
            )
        else:
            logger.warning(
                f"Exposure time range not found for camera {sn}. Using default value."
            )
        if preserve:
            # 🔴 沿用设备现有曝光: 不写 ExposureTime, 也不关设备的 ExposureAuto。
            # 驱动缓存__exposure_time_ms 此时**不代表设备**; 调用方要真值请走
            # get_exposure_time_ms() (它读 GenICam ExposureTime, 不读缓存)。
            logger.info(
                "Preserve mode: keeping device exposure {:.3f}ms (no write)",
                (self.cam.ExposureTime.get() or 0) / 1000.0,
            )
        else:
            # 写入前把请求的曝光钳到设备范围内。
            # 越界的值 (尤其是 0 ms, 即约定俗成的"自动"哨兵值) 会让 SDK 的 `set`
            # 越界失败, 相机则静默沿用它上一次/默认的 (往往很长的) 曝光 → 饱和帧。
            _req = self.__exposure_time_ms.ms
            _lo, _hi = self.__exposure_time_ms.min, self.__exposure_time_ms.max
            if not (_lo <= _req <= _hi):
                _clamped = min(max(_req, _lo), _hi)
                logger.warning(
                    "Exposure {:.3f}ms out of range [{:.3f}, {:.3f}]ms; clamped to {:.3f}ms",
                    _req,
                    _lo,
                    _hi,
                    _clamped,
                )
                self.__exposure_time_ms.ms = _clamped
            # 写入 SDK 时再转回 µs
            self.cam.ExposureTime.set(int(self.__exposure_time_ms.ms * 1000))
            # 关闭 SDK 原生自动曝光，确保手动曝光控制
            self.cam.ExposureAuto.set(constants.GxAutoEntry.OFF.value)

        # 🔴 显式复位触发模式到连续自由运行 (2026-12-04 实测, 相机 FJB24112232):
        # 设备侧 TriggerMode/TriggerSource 是**持久寄存器**, 跨进程残留 —— 此前某次被强杀的
        # 采集进程走了 set_trigger_mode(True)+Software 却没清理, 之后所有进程 open() 都继承到
        # TriggerMode=On, 连续拉流永不自动出帧 (软件触发需逐帧 TriggerSoftware), 表现为
        # "连续模式无帧到达"超时且三计数器全 0, 复流/改曝光/重开进程都救不回。
        # open() 必须把设备触发态与驱动标记 _trigger_enabled=False 对齐, 否则驱动以为在连续
        # 模式而设备实际在等触发, __take_one_shot 的连续分支会一直空等到超时。
        self.set_trigger_mode(False)

        # 设置相机的增益 / 位深 / 合并 / 偏移 / 宽高 —— 全部是采集配置, 保留模式一律跳过
        if not preserve:
            # 设置相机的增益
            self.cam.Gain.set(0.0)
            # 位深走公共入口 set_bit_depth (写 → 回读 → 不符即报错); 此刻 stream_on
            # 未及, 故只写格式不消费帧 —— 未开流时取帧会死等。
            if self.bit_depth is not None:
                self.set_bit_depth(self.bit_depth)
            if self.skip_sampling:
                # 设置相机的合并因子为2
                self.cam.BinningHorizontal.set(2)
                self.cam.BinningVertical.set(2)
            else:
                # 显式复位合并因子为1 (2026-12-09 实测): binning 也是设备持久寄存器,
                # 上次进程若以 skip_sampling=True 打开会残留 2, 使 WidthMax 读到
                # 1296/972, 本进程 skip_sampling=False 又不复位 → 全帧请求被静默
                # 缩半, 冻结的 camera_xy (pilot 全帧坐标) 越界崩溃 (capture 20261209)。
                self.cam.BinningHorizontal.set(1)
                self.cam.BinningVertical.set(1)

            # 设置相机的水平偏移量为0
            self.cam.OffsetX.set(0)
            self.cam.OffsetY.set(0)
            # 设置相机的宽度为最大宽度
            self.cam.Width.set(self.cam.WidthMax.get())
            self.cam.Height.set(self.cam.HeightMax.get())

        self._sn = sn
        self._model = self._resolve_model(dev_info)

        if preserve:
            # 位深是满量程唯一来源, 必须回读; 但只读 PixelFormat, 不写。
            raw_format = self.cam.PixelFormat.get()
            self.bit_depth = self._bit_depth_of_format(raw_format)
            logger.info(
                "Preserve mode: device PixelFormat {} -> bit_depth {}",
                raw_format,
                self.bit_depth,
            )
        else:
            # 按序列号加载并应用配置文件（不覆盖 __init__ 显式参数）
            config = self.load_config()
            CCD_CONFIG.apply_from_config(self, config, init_values=self._init_values)
            # 重新应用曝光时间（配置可能覆盖了 exposure_time_ms）
            self.cam.ExposureTime.set(int(self.__exposure_time_ms.ms * 1000))

        self.__update_properties()
        stream = self.cam.data_stream[0]
        # 预分配缓冲必须在 stream_on 之前设; 设备上的 StreamAnnouncedBufferCount
        # 要到 stream_on 才生效 (2026-12-07 实验系统实测: 设 4 前后均为 0, 开流后为 4)。
        stream.set_acquisition_buffer_number(self.STREAM_BUFFER_COUNT)
        stream_mode = stream.StreamBufferHandlingMode
        stream_mode.set(constants.GxDSStreamBufferHandlingModeEntry.NEWEST_ONLY.value)
        if stream_mode.get()[0] != constants.GxDSStreamBufferHandlingModeEntry.NEWEST_ONLY.value:
            raise RuntimeError("Daheng stream buffer mode did not switch to NewestOnly")
        self.cam.stream_on()
        announced = stream.StreamAnnouncedBufferCount.get()
        if isinstance(announced, int) and announced != self.STREAM_BUFFER_COUNT:
            raise RuntimeError(
                f"Daheng stream buffer count did not switch to {self.STREAM_BUFFER_COUNT}: "
                f"device announced {announced}"
            )
        self._acquisition_on = True

    #: 改曝光后必须消费掉的帧数 (2026-10-21 实测, 见 ``reset_exposure_time``)。
    EXPOSURE_CHANGE_DISCARD_FRAMES: int = 3
    """改曝光后主动丢掉的帧数 (大恒 SDK 改曝光后 1~2 帧仍在上次曝光, 留 1 帧余量;
    设 0 退回「不消费」的旧行为)。"""

    #: 触发模式下 ``__take_one_shot`` 等待一帧的上限 (秒), 可在实例上改小做测试。
    #: 无外部触发/软件触发时 SDK 会一直阻塞, 这里必须有界并抛 CameraError。
    TRIGGER_FRAME_TIMEOUT_S: float = 5.0

    #: 连续模式下 ``__take_one_shot`` 等待一帧的上限 (秒)。取流已开但没有帧到达时
    #: (相机掉线/网线断开/SDK 静默), ``get_image()`` 会一直阻塞, 裸 ``while True``
    #: 就是无声死循环 (2026-12-03 flip_gray sweep 实测挂死 16 分钟)。这里必须有界
    #: 并抛 CameraError; 长曝光 (>5 s) 需在实例上调大 ``continuous_frame_timeout_s``。
    CONTINUOUS_FRAME_TIMEOUT_S: float = 5.0

    def reset_exposure_time(self, time_ms: float) -> float:
        """重设曝光时间, 并让**改曝光后的第一帧就是新曝光**。

        大恒 SDK 在取流进行中直接写 ``ExposureTime``, 改动前已开积分的 1~2 帧仍留在
        SDK 流水线, 仍是上一档曝光的画面 (2026-10-21 实测 FJB24112232)。
        ``get_numpy_image`` 的 ``skip_first`` 只丢 1 帧**不够**, 故这里在曝光真的
        改变后主动消费 ``EXPOSURE_CHANGE_DISCARD_FRAMES`` 帧, 把「第一帧即新曝光」
        变成**驱动层不变量** (代价 3 帧采集时间, 100ms 曝光约 300ms)。

        参数:
            time_ms: 新的曝光时间, 单位毫秒。

        返回:
            float: 实际设定的曝光时间, 单位毫秒。
        """
        self._ensure_open()
        time_ms = float(time_ms)
        lo, hi = self.__exposure_time_ms.min, self.__exposure_time_ms.max
        if not (lo <= time_ms <= hi):
            v = float(np.clip(time_ms, lo, hi))
            logger.warning(
                "exposure time must be in [{}, {}]ms; request {}ms clamped to {}ms",
                lo,
                hi,
                time_ms,
                v,
            )
        else:
            v = time_ms
        #: 排空判定必须用**设备回读的前后差**, 不能用本地缓存 ``__exposure_time_ms``:
        #: SDK 原生自动曝光 (``auto_exposure`` 阶段 1 的 Once) 或上一次失败的写入都会
        #: 让设备真值与缓存脱节, 此时「缓存看着没变」会跳过排空, 把上一档曝光的帧
        #: 直接交给调用方 —— 正是本方法 docstring 里那个测光阶梯配错档位的事故。
        #: 阈值 0.5 µs = 设备整数 µs 网格的一半, 即「回读值真的动过」。
        device_previous = self.get_exposure_time_ms()
        self.cam.ExposureTime.set(int(v * 1000))
        effective = self.exposure_time
        self.__exposure_time_ms.ms = effective
        if abs(effective - device_previous) > 0.5e-3:
            self._consume_stale_exposure_frames()

        return effective

    def _consume_stale_exposure_frames(self) -> int:
        """消费掉改曝光之前就在 SDK 流水线里的那些帧; 返回实际消费的帧数。"""
        for _ in range(self.EXPOSURE_CHANGE_DISCARD_FRAMES):
            self.__take_one_shot()
        return self.EXPOSURE_CHANGE_DISCARD_FRAMES

    @classmethod
    def _bit_depth_of_format(cls, value: Any) -> int | None:
        """把设备回读的 ``PixelFormat`` 归一化成位深; 认不出来返回 ``None``。

        归一化逻辑 (串 / PFNC 代码 / 枚举成员 / (代码, 名称) 元组 四种形态容错)
        在零导入叶子 ``_bit_depth`` 里, 离线可测。
        """
        return _bit_depth.bit_depth_of_format(value)

    def set_bit_depth(self, bits: int) -> int:
        """切换输出位深 (8 / 12 / 16 bit), 返回**设备回读**的生效位深。

        落实 :meth:`BaseCamera.set_bit_depth` 的四条契约 (权威口径见基类
        docstring, 不在此重复): 不支持的档位抛 ``ValueError`` 不回落; 写完回读
        ``PixelFormat``, 不符抛 ``CameraError`` 但 ``bit_depth`` 先记设备真值;
        位深真的变了且 SDK 正在拉流则消费 ``EXPOSURE_CHANGE_DISCARD_FRAMES`` 帧;
        未开流 (``_acquisition_on`` 为假) 绝不取帧 —— ``initialize()`` 在
        ``stream_on`` 之前调用本方法, 因此那里只写格式不消费帧。

        🔴 **拉流中 ``PixelFormat`` 不可写** (2026-11-17 实验系统实测, 相机
        FJB24112232): GenICam 的 ``PixelFormat`` 在取流进行时 ``set``
        **不生效** —— SDK 只 print ``PixelFormat.set: is not writeable`` 并**保留
        旧格式**, 回读仍是 ``Mono8`` (与 :attr:`reset_window` 的越界静默坑同源)。
        因此写格式前必须先 ``stream_off()``, 写完回读校验、再 ``stream_on()``
        复流; 复流本身已把旧格式帧清出流水线, 随后的丢弃帧是双保险。

        参数:
            bits: 请求位深 (bit)。

        返回:
            int: 设备实际生效的位深。

        抛出:
            ValueError: 请求档位不被支持。
            CameraError: 设备未打开, 或回读位深与请求不符。
        """
        bits = int(bits)
        if bits not in self._BIT_DEPTH_PIXEL_FORMATS:
            raise ValueError("Daheng bit_depth must be 8, 12 or 16")
        self._ensure_open("camera not open")

        requested_format = self._BIT_DEPTH_PIXEL_FORMATS[bits]
        previous = self.bit_depth
        # 🔴 拉流中 PixelFormat 不可写 (2026-11-17 实验系统实测): SDK 只 print
        # "PixelFormat.set: is not writeable" 并保留旧格式, 回读仍是 Mono8。先停流再写
        # (与 reset_window 同口径); finally 里复流, 抛错也不许把相机留在停流状态。
        if self._acquisition_on:
            self.cam.stream_off()
        try:
            self.cam.PixelFormat.set(getattr(gx.GxPixelFormatEntry, requested_format))
            raw = self.cam.PixelFormat.get()
            effective = self._bit_depth_of_format(raw)
            #: 设备真值优先: 即使下面判为不符要抛错, 缓存也不能留一个设备并未使用的档位
            self.bit_depth = effective
            if effective != bits:
                raise CameraError(
                    f"Daheng PixelFormat readback mismatch: requested {bits}-bit "
                    f"({requested_format}), device reports {raw!r} "
                    f"(parsed bit_depth={effective})"
                )
        finally:
            if self._acquisition_on:
                self.cam.stream_on()
        if previous != effective and self._acquisition_on:
            for _ in range(self.EXPOSURE_CHANGE_DISCARD_FRAMES):
                self.get_numpy_image(1, skip_first=False)
        return effective

    # =========================================================================
    # 触发 (TriggerMode / TriggerSource / TriggerActivation / TriggerSoftware)
    # =========================================================================
    # 手册 V1.0.28: Line0 是光耦隔离输入 (逻辑 1 需 5-24 V); TriggerSource 可用
    # Line0 / Line2 / Line3 / Software; TriggerSelector 只有 FrameStart /
    # FrameBurstStart (没有 EXPOSURE_START); 切触发模式**不需要 AcquisitionStop**。
    # 因此下面只写 GenICam 特征, 不碰停流/复流, 也不动 reset_window 的既有逻辑。

    @staticmethod
    def _read_enum_value(raw: Any) -> int:
        """把 gxipy ``EnumFeature.get()`` 的 ``(value, symbolic)`` 归一成整数值。"""
        if isinstance(raw, tuple):
            if not raw:
                raise CameraError("Daheng 枚举特征回读为空 tuple")
            raw = raw[0]
        if raw is None:
            raise CameraError("Daheng 枚举特征回读为 None (特征不可读/设备未打开?)")
        try:
            return int(raw)
        except (TypeError, ValueError) as exc:
            raise CameraError(f"Daheng 枚举特征回读无法解析: {raw!r}") from exc

    def _set_enum_readback(self, feature: Any, name: str, value: int) -> int:
        """写枚举特征并回读校验, 返回设备生效值。

        gxipy 的 ``EnumFeature.set`` 对不可写/不支持的值**不抛异常**, 只 print 噪声后
        保留旧值 —— 与 ``IntFeature.set`` 越界的坑同源, 必须写前查可写性 + 写后回读。
        """
        is_writable = getattr(feature, "is_writable", None)
        if callable(is_writable) and not is_writable():
            raise CameraError(f"Daheng {name} 不可写, 无法设置 {value}")
        try:
            feature.set(int(value))
        except Exception as exc:  # SDK 异常类型不稳定 (gxiapi 无统一基类)
            raise CameraError(
                f"Daheng {name} 写入失败 ({type(exc).__name__}: {exc})"
            ) from exc
        effective = self._read_enum_value(feature.get())
        if effective != int(value):
            raise CameraError(
                f"Daheng {name} 回读不符: 请求 {int(value)}, 设备仍为 {effective}; "
                "请查设备 get_range() 的支持值"
            )
        return effective

    def set_trigger_mode(self, enabled: bool) -> None:
        """开启/关闭触发采集 (Selector 固定为 FrameStart)。

        开启后每一帧都须由外部触发或 :meth:`trigger_software` 发起;
        ``__take_one_shot`` 会按 :attr:`trigger_frame_timeout_s` 限时等待。
        切换本身**不停流** (手册确认无需 AcquisitionStop), 也不重设曝光。

        参数:
            enabled: True = 触发模式, False = 连续采集 (默认)。
        """
        self._ensure_open()
        self._set_enum_readback(
            self.cam.TriggerSelector,
            "TriggerSelector",
            constants.GxTriggerSelectorEntry.FRAME_START.value,
        )
        value = (
            constants.GxTriggerModeEntry.ON.value
            if bool(enabled)
            else constants.GxTriggerModeEntry.OFF.value
        )
        self._set_enum_readback(self.cam.TriggerMode, "TriggerMode", value)
        self._trigger_enabled = bool(enabled)
        logger.info("Daheng TriggerMode set to {}, selector=FrameStart", "On" if enabled else "Off")

    def set_trigger_source(self, source: str) -> None:
        """选择触发源 (``"software"`` / ``"line0"`` / ``"line2"`` / ``"line3"``)。

        硬件 Line0 为光耦隔离输入, 逻辑 1 需 5–24 V (手册 V1.0.28)。
        """
        self._ensure_open()
        entry = constants.resolve_trigger_source(source)
        self._set_enum_readback(self.cam.TriggerSource, "TriggerSource", entry.value)
        logger.info("Daheng TriggerSource set to {}", entry.name)

    def set_trigger_activation(self, rising: bool) -> None:
        """选择硬件触发的有效边沿 (True=上升沿, False=下降沿)。"""
        self._ensure_open()
        value = (
            constants.GxTriggerActivationEntry.RISING_EDGE.value
            if bool(rising)
            else constants.GxTriggerActivationEntry.FALLING_EDGE.value
        )
        self._set_enum_readback(self.cam.TriggerActivation, "TriggerActivation", value)
        logger.info("Daheng TriggerActivation set to {}", "RisingEdge" if rising else "FallingEdge")

    def trigger_software(self) -> None:
        """发一次软件触发 (需先开启触发模式并把触发源设为 ``software``)。"""
        self._ensure_open()
        if not self._trigger_enabled:
            raise CameraError(
                "Daheng 软件触发前须先调用 set_trigger_mode(True) 并设 "
                "set_trigger_source('software')"
            )
        try:
            self.cam.TriggerSoftware.send_command()
        except Exception as exc:  # SDK 异常类型不稳定
            raise CameraError(
                f"Daheng TriggerSoftware 发送失败 ({type(exc).__name__}: {exc})"
            ) from exc

    @staticmethod
    def _clamp_int(value: int, int_range: dict | None) -> int:
        """把整数值钳制/对齐到 GenICam int 特征的 [min, max, inc] 网格。

        gxipy ``IntFeature.set`` 对越界值**不抛异常**——只 print 噪声后**静默保留旧值**
        (窗口不生效, 调用方无从知晓), 故必须在 set 前对齐到合法网格。

        Args:
            value: 请求值。
            int_range: ``feature.get_range()`` 的 {"min","max","inc"} (None 原样返回)。

        Returns:
            int: 对齐后的值, 满足 ``min <= v <= max`` 且 ``(v - min) % inc == 0``。
        """
        if int_range is None:
            return int(value)
        lo = int(int_range["min"])
        hi = int(int_range["max"])
        inc = max(int(int_range["inc"]), 1)
        if value < lo:
            return lo
        if value > hi:
            return hi
        # 向下对齐到增量网格：lo + (value - lo) // inc * inc
        return lo + (int(value) - lo) // inc * inc

    def reset_window(
        self,
        center: tuple[int, int] | tuple[np.intp, ...] = (0, 0),
        size: tuple[int, int] = (0, 0),
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """重置相机窗口大小与位置, 使图像中心位于指定位置。

        参数:
        size (Tuple[int]): 期望窗口大小 (宽, 高)。
        center (Tuple[int]): 期望窗口中心 (x, y)。

        返回:
        ((实际生效宽高), (实际生效中心坐标))。请求值越出相机 GenICam [min,max,inc]
        网格时会被钳制并记 warning (SDK 对越界 set 只 print 噪声并静默保留旧窗口);
        返回 set 后 readback 校验的真实值。
        🔴 **整段窗口配置都在停流状态下进行** (GenICam 的 ``Width``/``Height``/
        ``OffsetX``/``OffsetY`` 拉流中不可写, 与 :meth:`set_bit_depth` 的
        ``PixelFormat`` 同源)。停流期间 ``data_stream[0].get_image()`` **永不返回**,
        所以这里必须落 ``_acquisition_on = False`` 让 ``__take_one_shot`` 直接抛错,
        并在 ``finally`` 里复流: 配置中途抛错也不许把相机留在停流状态 —— 留在停流
        状态又标记为「在取流」就是无声死等。复流点是**唯一**的 (``_configure_window``
        内部不再自己 ``stream_on``), 否则成功路径会对已开流的设备再发一次
        ``ACQUISITION_START``, SDK 直接报错。

        返回:
        ((实际生效宽高), (实际生效中心坐标))。
        """
        self._ensure_open()
        # 中心坐标大于0
        center = int(center[0]), int(center[1])
        self.cam.stream_off()
        self._acquisition_on = False
        try:
            return self._configure_window(center, size)
        finally:
            self.cam.stream_on()
            self._acquisition_on = True

    def get_window(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """从设备回读当前 ROI: ``((width, height), (cx, cy))``。

        与 :meth:`reset_window` 的中心约定互逆: ``cx = OffsetX + width // 2``。
        四个值全部来自 GenICam 特征回读, 因此应用打开相机后显示的是设备现有开窗,
        而不是驱动构造参数或"全幅"假设。相机未初始化抛 :class:`CameraError`。
        """
        self._ensure_open()
        width = int(self.cam.Width.get())
        height = int(self.cam.Height.get())
        offset_x = int(self.cam.OffsetX.get())
        offset_y = int(self.cam.OffsetY.get())
        return (
            (width, height),
            (offset_x + width // 2, offset_y + height // 2),
        )

    def _configure_window(
        self, center: tuple[int, int], size: tuple[int, int]
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """在**停流状态**下写窗口几何并回读生效值 (``reset_window`` 的实现体)。

        调用方 (:meth:`reset_window`) 负责 ``stream_off`` / ``stream_on`` 与
        ``_acquisition_on`` 标记; 本方法只碰 GenICam 特征, 因此中途抛错也不会把相机
        留在停流状态。返回 readback 校验过的真实生效值, 不返回请求值。
        """
        # 如果未指定窗口大小，则使用相机的最大宽度和高度
        if size == (0, 0):
            width, height = (self.cam.WidthMax.get(), self.cam.HeightMax.get())
            if not (width and height):
                raise ValueError("camera width and height must be greater than 0")
            x_offset, y_offset = 0, 0
        else:
            width, height = int(size[0]), int(size[1])
            # GenICam 的 Width.range **随当前 OffsetX 收缩** (max = WidthMax - OffsetX,
            # Height 同理)。上次 ROI 若留下非零偏移, 直接读范围会把 "请求全幅" 误钳成
            # 小窗口 (实测残留 OffsetX=568 时 2592 被钳到 2024) 且 readback 看起来
            # 完全合法, 故先把偏移归零, 让 range 反映传感器全幅。
            self.cam.OffsetX.set(0)
            self.cam.OffsetY.set(0)
            range_w, range_h = self.cam.Width.get_range(), self.cam.Height.get_range()
            if not (range_w and range_h):
                raise ValueError("camera width and height range not found")
            # gxipy IntFeature.set 对越界值不抛异常, 而是 print 噪声 + 静默
            # 保留旧窗口 —— 先钳制到相机 [min, max, inc] 网格, set 永不越界。
            width = self._clamp_int(width, range_w)
            height = self._clamp_int(height, range_h)
            if (width, height) != (int(size[0]), int(size[1])):
                logger.warning(
                    "Window size ({}, {}) out of camera grid, clamped to ({}, {}) "
                    "(Width.range=[{}, {}, {}], Height.range=[{}, {}, {}])",
                    *size, width, height, *(range_w[k] for k in ("min", "max", "inc")),
                    *(range_h[k] for k in ("min", "max", "inc")),
                )
            # 先设置尺寸再算偏移 —— OffsetX/OffsetY 的有效范围依赖当前
            # 已设置的 Width/Height（例如 OffsetX.max = WidthMax - Width）。
            self.cam.Width.set(width)
            self.cam.Height.set(height)
            # 计算窗口的偏移量，确保中心位置在指定位置
            x_offset = self._clamp_int(
                center[0] - (width // 2), self.cam.OffsetX.get_range()
            )
            y_offset = self._clamp_int(
                center[1] - (height // 2), self.cam.OffsetY.get_range()
            )
            x_target, y_target = center[0] - (width // 2), center[1] - (height // 2)
            if (x_offset, y_offset) != (x_target, y_target):
                logger.warning(
                    "Window offset ({}, {}) (center {}, size ({}, {})) out of camera "
                    "range, clamped to ({}, {})",
                    x_target, y_target, center, width, height, x_offset, y_offset,
                )
        self.cam.OffsetX.set(x_offset)
        self.cam.OffsetY.set(y_offset)
        logger.info("ROI Window offset: ({}, {})", x_offset, y_offset)
        self.__update_properties()
        # 不在这里 stream_on: 复流由 reset_window 的 finally 唯一负责 (抛错也复流)。
        # 下面的 readback 只读 GenICam 特征 (Width/Height/OffsetX/OffsetY), 不需要取流。

        # 读回校验：SDK 可能静默保留旧窗口/旧偏移（越界 set 不报错），
        # 返回实际生效值并 warning，避免调用方把请求值当生效值使用。
        eff_w, eff_h = self.cam_width, self.cam_height
        if (eff_w, eff_h) != (width, height):
            logger.warning(
                "Camera kept the previous window: requested ({}, {}), read back "
                "({}, {})",
                width,
                height,
                eff_w,
                eff_h,
            )
        eff_x = int(self.cam.OffsetX.get() or x_offset)
        eff_y = int(self.cam.OffsetY.get() or y_offset)
        if (eff_x, eff_y) != (x_offset, y_offset):
            logger.warning(
                "Camera kept the previous offsets: requested ({}, {}), read back "
                "({}, {})",
                x_offset,
                y_offset,
                eff_x,
                eff_y,
            )

        # 返回实际生效的窗口：((宽, 高), (实际中心x, 实际中心y))
        return (eff_w, eff_h), (eff_x + eff_w // 2, eff_y + eff_h // 2)

    def __take_one_shot(self) -> npt.NDArray[np.uint8]:
        """拍摄一张相机图像 (uint8)。

        🔴 **未开流绝不取帧**: ``data_stream[0].get_image()`` 在 ``stream_off`` 之后
        **永不返回** (阻塞等一帧不会来的数据), 下面的 ``while True`` 会把它变成死循环
        —— 采集线程无声挂死, 没有超时、没有日志、Ctrl-C 都未必能捞回来。故先查
        ``_acquisition_on`` (唯一置真点是 ``stream_on()`` 成功返回之后), 未开流直接抛
        :class:`CameraError`。``initialize`` 的 ``stream_on`` 之前、``reset_window`` 的
        停流窗口期、``close`` 之后都落在这一类。

        返回:
            np.ndarray: 拍摄到的图像数据, 数据类型 uint8。

        抛出:
            CameraError: 设备未打开, SDK 取流未开启, 触发模式下在
                ``trigger_frame_timeout_s`` 内没有等到一帧, 或连续模式下在
                ``continuous_frame_timeout_s`` 内没有等到一帧。

        两种模式都**有界等待 + 明确异常** (SDK 的 ``get_image()`` 在无帧到达时会
        无限阻塞): 触发模式用 ``trigger_frame_timeout_s``, 连续模式用
        ``continuous_frame_timeout_s``; 每次 ``get_image(timeout<=1000 ms)``,
        到 deadline 即抛 CameraError, 不再静默循环。坏帧 (非 SUCCESS) 继续跳过。
        """
        self._ensure_open()
        if not self._acquisition_on:
            raise CameraError(
                "Daheng 取流未开启 (_acquisition_on=False): get_image() 在停流状态下"
                "永不返回, 拒绝取帧以免死等; 请先 initialize()/open()"
            )
        if self._trigger_enabled:
            deadline = time.monotonic() + max(0.0, float(self.trigger_frame_timeout_s))
            while True:
                remaining_ms = int((deadline - time.monotonic()) * 1000)
                if remaining_ms <= 0:
                    raise CameraError(
                        f"Daheng 触发模式下等待一帧超时 "
                        f"({self.trigger_frame_timeout_s:g} s): "
                        "请确认已调用 trigger_software() 或外部触发信号已接入 "
                        "(Line0 逻辑 1 需 5-24 V)"
                    )
                raw_image = self.cam.data_stream[0].get_image(
                    timeout=min(remaining_ms, 1000)
                )
                if raw_image and raw_image.get_status() == gx.GxFrameStatusList.SUCCESS:
                    return raw_image.get_numpy_array()
        # 连续模式: 同样必须有界。取流已开但没有帧到达时 (掉线/SDK 静默),
        # 裸 get_image() 会无限阻塞, 下面的 while True 会无声挂死。
        deadline = time.monotonic() + max(0.0, float(self.continuous_frame_timeout_s))
        while True:
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0:
                raise CameraError(
                    f"Daheng 连续模式下等待一帧超时 "
                    f"({self.continuous_frame_timeout_s:g} s): "
                    "连续模式无帧到达, 请确认取流已开启 (stream_on)、相机在线、"
                    "网线连接正常 (长曝光需在实例上调大 continuous_frame_timeout_s)"
                )
            raw_image = self.cam.data_stream[0].get_image(
                timeout=min(remaining_ms, 1000)
            )
            if raw_image and raw_image.get_status() == gx.GxFrameStatusList.SUCCESS:
                return raw_image.get_numpy_array()

    def get_numpy_image(
        self, n_sample: int = 1, skip_first: bool = True
    ) -> npt.NDArray[np.uint16] | npt.NDArray[np.uint8] | npt.NDArray[np.float32]:
        """获取相机图像数据并做平均处理 (n_sample 必须 > 0, 多帧平均为 float32)。"""
        if n_sample <= 0:
            raise ValueError("Sample count must be > 0")
        if skip_first:
            self.__take_one_shot()
        first_img = self.__take_one_shot()
        if n_sample == 1:
            return first_img
        total = np.asarray(first_img, dtype=np.float64).copy()
        for _ in range(n_sample - 1):
            total += self.__take_one_shot()
        avg_img = total / n_sample
        #: 满量程按**生效位深**标注, 不按 dtype: MONO12 帧的 dtype 是
        #: uint16, 若按 dtype 会得到 65535, 而真实满量程是 4095 ——
        #: 自动曝光峰值折算会把饱和帧误判成「过暗」, 把曝光一路推到上限。
        return AveragedFrame(avg_img, first_img.dtype, full_scale=self._full_scale(first_img.dtype))

    # 满量程 / 峰值折算已上移到 BaseCamera (issue #246): 大恒只负责声明生效位深
    # (``bit_depth`` 契约属性), 满量程一律经 ``_full_scale()`` /
    # ``effective_full_scale()`` 取值, 不再重复实现折算。

    def auto_exposure(
        self,
        target_max: float = BaseCamera.AUTO_EXPOSURE_TARGET_MAX,
        tolerance: float = BaseCamera.AUTO_EXPOSURE_TOLERANCE,
        twice_valid: bool = True,
        max_iterations: int = BaseCamera.AUTO_EXPOSURE_MAX_ITERATIONS,
        n_sample: int = BaseCamera.AUTO_EXPOSURE_N_SAMPLE,
        use_sdk_auto: bool = True,
        sdk_settle_frames: int = 3,
    ) -> npt.NDArray[np.uint8]:
        """自动曝光调整 - 优先大恒 SDK 原生自动曝光, 再比例迭代修正。

        ``target_max``/``tolerance`` 均为 **0-255 灰度** (与 SDK ``ExpectedGrayValue``
        一致)。阶段 1 (use_sdk_auto): ExposureAuto="Once"+ExpectedGrayValue=target →
        采 sdk_settle_frames 帧让 SDK 收敛 → 读回曝光作初值 → 切手动。阶段 2 比例迭代:
        拍图取峰值, 落 ``target±tolerance`` (twice_valid 需连续两次) 即停; 否则
        ``new_exp = exp*target/peak`` (单步放大上限 3×) 裁剪到 [min,max], 处理已到
        边界仍不达标, 重复至收敛或 max_iterations。
        """
        self._ensure_open()
        if tolerance <= 0:
            raise ValueError("tolerance must be > 0")

        target_val = float(target_max)
        low = int(max(target_val - tolerance, 10))
        high = int(min(target_val + tolerance, 254))
        min_exp, max_exp = self.get_exposure_range()

        # ── 阶段 1: SDK 原生自动曝光 ──
        if use_sdk_auto:
            sdk_auto_enabled = False
            try:
                sdk_target = int(max(0, min(255, target_val)))
                self.cam.ExposureAuto.set(constants.GxAutoEntry.ONCE.value)
                sdk_auto_enabled = True
                self.cam.ExpectedGrayValue.set(sdk_target)
                logger.info(
                    "[SDK auto-exposure] enabled, target={}, waiting {} frames "
                    "for convergence...",
                    sdk_target,
                    sdk_settle_frames,
                )
                # 采集若干帧让 SDK 内部自动曝光收敛
                for _ in range(sdk_settle_frames):
                    self.__take_one_shot()
                logger.info(
                    "[SDK auto-exposure] converged: exp={:.2f}ms",
                    self.get_exposure_time_ms(),
                )
            except Exception as e:  # 保留宽泛捕获: gxipy 第三方 Feature 访问, 不支持时抛出的类型不可枚举 (UnexpectedError/FeatureTypeError/ParameterTypeError 各自独立继承 Exception, 无公共基类)
                logger.warning(
                    "[SDK auto-exposure] not available, falling back to manual: {}",
                    e,
                )
            finally:
                # SDK auto-exposure must never stay enabled when falling through to the
                # manual proportional loop, including when settle raised mid-run.
                if sdk_auto_enabled:
                    try:
                        self.cam.ExposureAuto.set(constants.GxAutoEntry.OFF.value)
                    except Exception as disable_exc:
                        # policy: 关不掉 SDK 自动曝光只是降级路径不完美, 真失败已由
                        # 上方 SDK 调用抛出; 这里再抛会吞掉手动回路本身的错误。
                        logger.warning(
                            "[SDK auto-exposure] disable failed: {}", disable_exc
                        )

        logger.info(
            "Auto exposure start: target={:.0f}±{:.0f} (range=[{}, {}]ms, max_iter={})",
            target_val,
            tolerance,
            min_exp,
            max_exp,
            max_iterations,
        )

        # ── 阶段 2: 比例迭代修正 ──
        twice_ok = False
        # 循环前的首次取帧仍需 skip_first=True: 阶段 1 刚从 SDK 自动曝光切到手动,
        # 流水线里可能还有 SDK 自动模式下的过渡帧, reset_exposure_time 尚未被调用,
        # 无法靠它兜底。
        img = self.get_numpy_image(n_sample, skip_first=True)

        for i in range(max(1, int(max_iterations))):
            # 0-255 灰度量纲 (与基类同一入口): 12/16-bit 帧满量程不是 255
            peak = self._auto_exposure_peak(img)

            if low <= peak <= high:
                if twice_ok or not twice_valid:
                    logger.info(
                        "Auto exposure converged at iter {}: exp={:.3f}ms, max={:.1f}",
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
                # 用**生效值**判边界: reset_exposure_time 会把请求钳到设备量程,
                # 拿请求值比较会在「设备拒绝该值」时一直转到 max_iterations。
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

            # reset_exposure_time 已消费 EXPOSURE_CHANGE_DISCARD_FRAMES(=3) 帧,
            # 「改曝光后下一帧即新曝光」已是驱动层不变量, skip_first 再丢 1 帧
            # 纯属重复浪费 (2026-12-08 优化: 每轮迭代省 1 帧)。
            img = self.get_numpy_image(n_sample, skip_first=False)

        logger.info(
            "Auto exposure finished: exp={:.3f}ms, max={:.1f}",
            self.get_exposure_time_ms(),
            self._auto_exposure_peak(img),
        )
        return img

    def __update_properties(self):
        self._ensure_open()
        width_val = self.cam.Width.get()
        height_val = self.cam.Height.get()
        assert width_val is not None and height_val is not None, (
            "camera size not available"
        )
        self.cam_width = int(width_val)
        self.cam_height = int(height_val)
        logger.info(
            f"Open cam {self._sn} success. width={self.cam_width}, height={self.cam_height}"
        )
        self.xv, self.yv = self.__get_grid(self.cam_width, self.cam_height)

    @property
    def exposure_time(self) -> float:
        self._ensure_open()
        _exp_time = self.cam.ExposureTime.get()
        return _exp_time / 1000.0 if _exp_time else 0.0

    @exposure_time.setter
    def exposure_time(self, time_ms: float):
        self._ensure_open()
        self.reset_exposure_time(time_ms)

    @staticmethod
    def __get_grid(width, height):
        x = np.arange(0, width)
        y = np.arange(0, height)
        xv, yv = np.meshgrid(x, y)
        return xv, yv

    @staticmethod
    def get_cam_list() -> list[Any]:
        """获取可用相机列表（大恒返回 SDK 的设备信息对象）；枚举统一走 discovery 漏斗, 不 ping 固定 IP。"""
        return discovery.enumerate_devices().devices

    def _update_exposure_range(self) -> tuple[float, float]:
        """从设备回读曝光范围, 刷新本地 min/max 缓存并返回 (min_ms, max_ms)。

        范围原先只在 ``initialize()`` 里采一次; 但 ``ExposureTime.ms`` 的 setter 对
        越界值**抛 ValueError**, 而 ``reset_exposure_time`` 又把**设备回读值**写回缓存,
        ``auto_exposure`` 还拿这个范围当裁剪边界。缓存一旦与设备脱节 (initialize 时
        ``get_range()`` 返回空而沿用了 dataclass 默认的 0~100000 ms、SDK 侧改过量程、
        配置文件覆盖了曝光), 一次合法的改曝光就会在写缓存时炸掉, 或者把曝光裁到错误
        边界。故凡把范围当真值用的入口都先回读。

        读不到 (``get_range()`` 返回空 / 不是字典 / 缺键 / ``max <= min``) 时**沿用上次
        缓存**并记 warning, 不抛错: ``get_exposure_range`` 是查询入口, ``auto_exposure``
        每轮都调它, 一个读不出来的量程不该把整个自动曝光打死 —— 退回缓存的行为与
        修复前一致, 而设备**答得上来**时缓存就再也不会陈旧。
        """
        self._ensure_open()
        cached = (
            float(self.__exposure_time_ms.min),
            float(self.__exposure_time_ms.max),
        )
        float_range = self.cam.ExposureTime.get_range()
        parsed = self._parse_exposure_range(float_range)
        if parsed is None:
            logger.warning(
                f"Daheng ExposureTime.get_range() 不可用 ({float_range!r}); "
                f"沿用上次缓存的曝光范围 [{cached[0]}, {cached[1]}] ms"
            )
            return cached
        lo, hi = parsed
        self.__exposure_time_ms.min = lo
        self.__exposure_time_ms.max = hi
        return lo, hi

    @staticmethod
    def _parse_exposure_range(float_range: Any) -> tuple[float, float] | None:
        """把 SDK 的 ``ExposureTime.get_range()`` (µs) 解析成 ``(min_ms, max_ms)``。

        不可用 (空 / 不是字典 / 缺键 / 值不是数 / ``max <= min``) 一律返回 ``None``
        = 「读不到」, 由调用方退回缓存。**这里不抛**: 量程读不到是降级而非致命错误。
        ``isinstance(..., dict)`` 这道闸是必要的 —— 裸 ``MagicMock`` 的 ``float()``
        会安静地给出 1.0, 让"读不到"伪装成"读到一个 1 µs 的荒谬量程"。
        """
        if not isinstance(float_range, dict):
            return None
        try:
            lo = float(float_range["min"]) / 1000.0  # SDK 单位 µs → 全驱动统一 ms
            hi = float(float_range["max"]) / 1000.0
        except (KeyError, TypeError, ValueError):
            return None
        if not hi > lo >= 0:
            return None
        return lo, hi

    def get_exposure_range(self) -> tuple[float, float]:
        """获取相机支持的曝光时间范围 (min_ms, max_ms); 每次从设备回读, 不返回陈旧缓存。"""
        return self._update_exposure_range()

    def get_exposure_time_ms(self) -> float:
        """从设备**回读**当前生效的曝光时间 (ms); 读 SDK ``ExposureTime`` 特征而非本地缓存。"""
        return float(self.exposure_time)

    @staticmethod
    def _int_from_readback(raw: Any) -> int | None:
        """把 GenICam 特征回读值归一化成 int; 认不出来返回 ``None`` (= 校验失败)。

        gxipy 的 ``get()`` 形态不唯一: 纯 int/float、``(value, name)`` 元组、枚举成员
        都出现过 (``initialize`` 里 ``StreamBufferHandlingMode.get()[0]``、
        ``_bit_depth.bit_depth_of_format`` 处理 ``PixelFormat`` 时同源)。
        ``None`` 一律当**失败**而不是「跳过校验」: 一个认不出的回读值 (包括测试里的
        裸 ``MagicMock``) 绝不能被当成「设备已确认」, 否则 M1 这道校验形同虚设。
        """
        if isinstance(raw, (bool, int, float)):
            return int(raw)
        if isinstance(raw, tuple) and raw:
            return DahengCamera._int_from_readback(raw[0])
        value = getattr(raw, "value", None)
        if isinstance(value, (bool, int, float)):
            return int(value)
        return None

    @staticmethod
    def _float_from_readback(raw: Any) -> float | None:
        """把 GenICam 浮点特征回读值归一化成 float; 认不出来返回 ``None``。

        与 :meth:`_int_from_readback` 同源: gxipy 的 ``get()`` 可能返回纯数值、
        ``(value, name)`` 元组或带 ``.value`` 的枚举成员。浮点量 (如
        ``AutoExposureTimeMin`` 的 µs) 走这条路径才不丢精度。
        """
        if isinstance(raw, (bool, int, float)):
            return float(raw)
        if isinstance(raw, tuple) and raw:
            return DahengCamera._float_from_readback(raw[0])
        value = getattr(raw, "value", None)
        if isinstance(value, (bool, int, float)):
            return float(value)
        return None

    def _verify_int_feature(self, name: str, expected: int, raw: Any) -> None:
        """校验一个整数特征的回读值; 不符 (含认不出) 抛 :class:`CameraError`。

        与 :meth:`set_bit_depth` 的 ``PixelFormat`` 回读、:meth:`reset_window` 的窗口
        回读同一口径: **设备真值优先**, 请求值不算数。
        """
        got = self._int_from_readback(raw)
        if got != int(expected):
            raise CameraError(
                f"Daheng {name} readback mismatch: requested {int(expected)}, "
                f"device reports {raw!r} (parsed={got})"
            )

    def enable_auto_exposure(self, enable: bool = True, mode: int = 1) -> bool:
        """启用或关闭自动曝光 (大恒 SDK ``ExposureAuto``), **写后回读校验**。

        ``mode`` 仅 enable=True 时有意义 (大恒 SDK 无单独模式枚举, 始终用连续模式)。

        返回:
            bool: 成功 True; 设备根本没有该特征 (不支持) False。

        抛出:
            CameraError: 特征存在但写入未生效 (回读与请求不符)。「不支持」与「写了没生效」
                必须分开: 前者调用方可以退回比例迭代, 后者必须让 ``auto_exposure`` 的
                阶段 1 失败 —— 否则它会拿**手动曝光**的帧当「SDK 已收敛」的结果,
                把曝光一路推到边界 (与 12-bit 满量程误判同型的静默错误)。
        """
        self._ensure_open()
        entry = (
            constants.GxAutoEntry.CONTINUOUS if enable else constants.GxAutoEntry.OFF
        )
        try:
            self.cam.ExposureAuto.set(entry.value)
            raw = self.cam.ExposureAuto.get()
        except Exception as e:  # gxipy Feature 访问, 不支持时抛出的类型不可枚举
            logger.warning(f"Auto exposure not supported on Daheng camera: {e}")
            return False
        self._verify_int_feature("ExposureAuto", entry.value, raw)
        return True

    def set_auto_exposure_target(self, target: int) -> int:
        """设置自动曝光的目标亮度 (SDK ``ExpectedGrayValue``, 0-255), 返回**生效值**。

        越界请求先钳到 [0, 255] (契约见 :meth:`BaseCamera.set_auto_exposure_target`:
        返回钳制后的生效值, 不返回请求值)。仅在自动曝光启用时生效。

        抛出:
            CameraError: 特征存在但写入未生效 (回读与请求不符)。
        """
        self._ensure_open()
        target = max(0, min(255, int(target)))
        try:
            self.cam.ExpectedGrayValue.set(target)
            raw = self.cam.ExpectedGrayValue.get()
        except Exception as e:  # 同上: gxipy Feature 访问, 不支持时抛出的类型不可枚举
            logger.warning(f"Auto exposure target not supported: {e}")
            return target
        self._verify_int_feature("ExpectedGrayValue", target, raw)
        logger.info(f"Auto exposure target brightness set to {target}")
        return target

    def get_auto_exposure_state(self) -> dict:
        """获取当前自动曝光状态 (**以设备寄存器回读为准**, 不合成状态)。

        返回:
            enabled / mode / target / exposure_time_ms / auto_time_range_ms 字典。

        ``ExposureAuto`` 是 GenICam 枚举特征, 回读为 ``(value, symbolic)``, 其
        符号名只有 ``Off`` / ``Continuous`` / ``Once`` (``GxAutoEntry``); **没有
        ``On``** —— ``On`` 属于二值开关 ``GxSwitchEntry``。历史实现按
        ``auto_key == "On"`` 判定, 于是设备明明已是 ``Continuous`` 却报
        ``enabled=False`` (2026-12-04 实验系统检查 D 项)。这里改为按枚举**数值**
        映射 (Continuous/Once ⇒ 启用, Off ⇒ 关闭), 并区分连续 (mode=1) 与单次
        (mode=2)。回读认不出来时保持默认 False, 不猜测。

        时间范围经 :meth:`get_auto_exposure_range` 的真实回读填入, 不使用
        ``set_auto_exposure_range`` 的请求值。
        """
        self._ensure_open()
        state: dict = {
            "enabled": False,
            "mode": 0,
            "target": 120,
            "exposure_time_ms": 0.0,
            "auto_time_range_ms": (0.0, 0.0),
        }
        try:
            raw = self.cam.ExposureAuto.get()
        except Exception as e:  # gxipy Feature 访问, 不支持时抛出的类型不可枚举
            logger.warning(f"Auto exposure state not supported: {e}")
            return state

        entry_value = self._int_from_readback(raw)
        if entry_value == constants.GxAutoEntry.CONTINUOUS.value:
            state["enabled"] = True
            state["mode"] = 1
        elif entry_value == constants.GxAutoEntry.ONCE.value:
            # 单次自动曝光: 收敛期间设备仍在自行调曝光, 但不会长期停在该档。
            state["enabled"] = True
            state["mode"] = 2
        elif entry_value == constants.GxAutoEntry.OFF.value:
            state["enabled"] = False
            state["mode"] = 0
        else:
            logger.warning(f"Auto exposure readback unrecognized: {raw!r}")

        try:
            target = self._int_from_readback(self.cam.ExpectedGrayValue.get())
            if target is not None:
                state["target"] = target
        except Exception:  # 可选寄存器: 快照只记录该固件确实暴露的字段
            pass
        try:
            state["exposure_time_ms"] = self.get_exposure_time_ms()
        except Exception as exc:  # policy: 可选回读降级为 0.0 快照, 不抛 (状态查询不得因单字段炸)
            logger.debug(
                "Daheng 曝光回读快照失败, 该字段留 0.0: {}: {}",
                type(exc).__name__,
                exc,
            )
        state["auto_time_range_ms"] = self.get_auto_exposure_range()
        return state

    def get_auto_exposure_range(self) -> tuple[float, float]:
        """回读自动曝光的时间搜索范围 ``(min_ms, max_ms)``, 单位毫秒。

        来源是设备 ``AutoExposureTimeMin/Max`` (FloatFeature, **µs**), 与
        :meth:`set_auto_exposure_range` 的写入单位对齐后返回。读取失败或该固件
        不暴露这两个特征时返回 ``(0.0, 0.0)`` 并记 warning —— 这是一个只读
        诊断入口, 不抛异常。
        """
        self._ensure_open()
        try:
            raw_min = self.cam.AutoExposureTimeMin.get()
            raw_max = self.cam.AutoExposureTimeMax.get()
        except Exception as e:  # gxipy Feature 访问, 不支持时抛出的类型不可枚举
            logger.warning(f"Auto exposure range not supported: {e}")
            return (0.0, 0.0)
        min_us = self._float_from_readback(raw_min)
        max_us = self._float_from_readback(raw_max)
        if min_us is None or max_us is None:
            logger.warning(
                f"Auto exposure range readback unrecognized: "
                f"min={raw_min!r}, max={raw_max!r}"
            )
            return (0.0, 0.0)
        return (min_us / 1000.0, max_us / 1000.0)

    def set_auto_exposure_range(
        self,
        max_time_ms: int = 350,
        min_time_ms: int = 0,
        max_gain: int = 300,
        min_gain: int = 100,
    ) -> bool:
        """设置自动曝光的时间与增益范围, 返回成功 True / 不支持 False。

        对应大恒 SDK ``AutoExposureTimeMin/Max`` (FloatFeature, µs) 与
        ``AutoGainMin/Max``, 限定自动曝光/增益的搜索空间。
        """
        self._ensure_open()
        try:
            self.cam.AutoExposureTimeMin.set(min_time_ms * 1000)
            self.cam.AutoExposureTimeMax.set(max_time_ms * 1000)
            self.cam.AutoGainMin.set(min_gain)
            self.cam.AutoGainMax.set(max_gain)
            logger.info(
                f"Auto exposure range set: time=[{min_time_ms}, {max_time_ms}]ms, "
                f"gain=[{min_gain}, {max_gain}]"
            )
            return True
        except Exception as e:  # 同上: gxipy Feature 访问, 不支持时抛出的类型不可枚举
            logger.warning(f"Auto exposure range not supported: {e}")
            return False

    @property
    def auto_exposure_value(self) -> float:
        """当前自动曝光的数值 (曝光时间, ms); 启用时返回 SDK 调到的值, 关闭时返回手动值。"""
        return self.exposure_time
