"""离线测试: 相机「沿用设备现有配置」打开 + ROI 窗口回读。

需求 (2026-12-04): 两台相机的曝光与开窗位置独立设置; 应用打开相机时**默认不写**
曝光/开窗/自动曝光/增益, 直接沿用设备当前配置, 只读取并显示。为了实现这条,
驱动新增两个非抽象契约:

* ``open_existing_configuration()`` —— 打开并保留设备配置。基类默认**报不支持**
  (抛 ``CameraError``), 因为大多数后端的 ``open()`` 自身会写曝光/ROI, 默认委托
  ``open()`` 等于自欺; Daheng / MIICam 覆写为「临时 ``_preserve_device_config``
  标记 + ``open()``」, 在 ``initialize`` 内跳过配置写入, 只保留必要触发复位、
  开流与属性回读。
* ``get_window() -> ((w, h), (cx, cy))`` —— 从**设备真值**回读 ROI; 后端无可信
  偏移量回读时明确抛 ``CameraError``, **不拿默认配置冒充**。

全程假 SDK, 不枚举设备、不开实验系统、不碰 SLM/激光。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ao_shaping.drivers.ccd.base import BaseCamera, CameraError
from ao_shaping.drivers.ccd.daheng import constants
from ao_shaping.drivers.ccd.daheng import driver as daheng_driver
from ao_shaping.drivers.ccd.daheng.driver import DahengCamera
from ao_shaping.drivers.ccd.miicam import driver as miicam_driver
from ao_shaping.drivers.ccd.miicam.driver import MIICamera

# ── 基类契约 ─────────────────────────────────────────────


class _MinimalCamera(BaseCamera):
    """只够基类契约跑的最小后端: open/initialize 记录调用, 不写任何配置。"""

    def __init__(self) -> None:
        super().__init__()
        self.open_calls = 0
        self.initialized = 0

    def initialize(self) -> None:
        self.initialized += 1

    def open(self) -> None:
        self.open_calls += 1

    def close(self) -> None:
        pass

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def reset_exposure_time(self, time_ms: float) -> float:
        return float(time_ms)

    def reset_window(self, center=(0, 0), size=(0, 0)):
        return None

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True):
        raise NotImplementedError

    def enable_auto_exposure(self, enable: bool = True, mode: int = 1) -> bool:
        return False

    def get_auto_exposure_state(self) -> dict:
        return {}

    def set_auto_exposure_range(self, *args, **kwargs) -> bool:
        return False

    @staticmethod
    def get_cam_list():
        return []


def test_base_open_existing_configuration_is_unsupported_by_default():
    """基类默认必须报「不支持」, 不许偷偷 ``open()`` 再声称保留配置。

    大多数真实后端的 ``open()`` 自身会写曝光/ROI, 把默认实现做成 ``self.open()``
    等于自欺: 调用方以为设备配置没被动过, 实际已被驱动改写。
    """
    cam = _MinimalCamera()
    with pytest.raises(CameraError, match="does not support opening with the existing"):
        cam.open_existing_configuration()
    assert cam.open_calls == 0


def test_base_get_window_refuses_to_fake_defaults():
    with pytest.raises(CameraError, match="does not support reading the ROI window"):
        _MinimalCamera().get_window()


# ── 假大恒 SDK ───────────────────────────────────────────


class _Feature:
    """GenICam 特征; ``tuple_get=True`` 时 ``get()`` 返回 ``(value, name)``。"""

    def __init__(self, value, *, name: str = "", tuple_get: bool = False):
        self.value = value
        self.name = name
        self.tuple_get = tuple_get
        self.set_calls: list[object] = []

    def set(self, value) -> None:
        self.set_calls.append(value)
        self.value = value

    def get(self):
        return (self.value, self.name) if self.tuple_get else self.value

    def get_range(self):
        return {"min": 10.0, "max": 1_000_000.0}

    def __call__(self, *args, **kwargs):
        return self.value


class _Stream:
    _NEWEST = constants.GxDSStreamBufferHandlingModeEntry.NEWEST_ONLY.value

    def __init__(self) -> None:
        self.StreamBufferHandlingMode = _Feature(0, name="OldestFirst", tuple_get=True)
        self.StreamAnnouncedBufferCount = _Feature(0, name="AnnouncedBufferCount")
        self.buffer_count_calls: list[int] = []

    def set_acquisition_buffer_number(self, count: int) -> None:
        self.buffer_count_calls.append(count)
        # 实验系统语义: 设值在 stream_on 后反映到 StreamAnnouncedBufferCount。
        self.StreamAnnouncedBufferCount.value = count

    def get_image(self, timeout=None):  # pragma: no cover - 保留配置打开不取帧
        raise AssertionError("preserve-open must not pull frames")

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class _FakeAhCam:
    """够 Daheng ``initialize()`` 跑完的假设备, 记录每个配置特征的写入。"""

    def __init__(self) -> None:
        self.ExposureTime = _Feature(37_500, name="ExposureTime")  # 37.5 ms
        self.ExposureAuto = _Feature(
            1, name="Continuous", tuple_get=True
        )  # 设备侧 AE 开
        self.Gain = _Feature(12.0, name="Gain")
        self.BinningHorizontal = _Feature(2, name="BinningHorizontal")
        self.BinningVertical = _Feature(2, name="BinningVertical")
        self.OffsetX = _Feature(100, name="OffsetX")
        self.OffsetY = _Feature(50, name="OffsetY")
        self.Width = _Feature(640, name="Width")
        self.Height = _Feature(480, name="Height")
        self.WidthMax = _Feature(2592, name="WidthMax")
        self.HeightMax = _Feature(1944, name="HeightMax")
        self.PixelFormat = _Feature(
            constants.GxPixelFormatEntry.MONO12, name="Mono12", tuple_get=True
        )
        self.TriggerSelector = _Feature(
            constants.GxTriggerSelectorEntry.FRAME_START.value, name="FrameStart"
        )
        self.TriggerMode = _Feature(constants.GxTriggerModeEntry.ON.value, name="On")
        self.data_stream = [_Stream()]
        self.stream_on_calls = 0
        self.stream_off_calls = 0
        self.closed = 0

    def __getattr__(self, name: str) -> _Feature:
        # 兜底桩: 任何未显式建模的特征都只记录, 不崩 (但它们不属于采集配置断言范围)。
        return _Feature(0, name=name)

    def stream_on(self) -> None:
        self.stream_on_calls += 1

    def stream_off(self) -> None:
        self.stream_off_calls += 1

    def close_device(self) -> None:
        self.closed += 1


class _FakeDeviceManager:
    def __init__(self, cam: _FakeAhCam) -> None:
        self._cam = cam

    def update_device_list(self):
        return 1, [{"sn": "SN-FAKE", "model_name": "MER2-FAKE"}]

    def open_device_by_sn(self, sn):
        return self._cam


def _install_fake_daheng(monkeypatch, fake_cam: _FakeAhCam) -> DahengCamera:
    fake_gx = SimpleNamespace(
        gxiapi=SimpleNamespace(InvalidAccess=type("InvalidAccess", (Exception,), {})),
        GxPixelFormatEntry=constants.GxPixelFormatEntry,
    )
    monkeypatch.setattr(daheng_driver, "gx", fake_gx)
    monkeypatch.setattr(
        daheng_driver.CCD_CONFIG, "apply_from_config", lambda *a, **k: None
    )
    monkeypatch.setattr(DahengCamera, "load_config", lambda self: {})
    cam = DahengCamera(exposure_time_ms=20.0)
    cam.device_manager = _FakeDeviceManager(fake_cam)
    return cam


def test_daheng_preserve_open_does_not_write_acquisition_config(monkeypatch):
    fake = _FakeAhCam()
    cam = _install_fake_daheng(monkeypatch, fake)

    cam.open_existing_configuration()

    # 设备现有曝光是唯一真值: 未写 ExposureTime / ExposureAuto / 增益
    assert fake.ExposureTime.set_calls == []
    assert fake.ExposureAuto.set_calls == []
    assert fake.Gain.set_calls == []
    assert cam.get_exposure_time_ms() == pytest.approx(37.5)

    # 开窗原样保留, 且回读的是设备真值 (不是构造默认)
    assert fake.Width.set_calls == []
    assert fake.Height.set_calls == []
    assert fake.OffsetX.set_calls == []
    assert fake.OffsetY.set_calls == []
    assert fake.BinningHorizontal.set_calls == []
    assert fake.BinningVertical.set_calls == []
    assert cam.get_window() == ((640, 480), (100 + 320, 50 + 240))

    # 位深只回读 PixelFormat, 不写 (PixelFormat.set 会改设备输出格式)
    assert fake.PixelFormat.set_calls == []
    assert cam.bit_depth == 12

    # 必要动作保留: 触发复位 (设备持久态) + 开流
    assert fake.TriggerMode.set_calls == [constants.GxTriggerModeEntry.OFF.value]
    assert fake.stream_on_calls == 1
    assert cam._acquisition_on is True


def test_daheng_open_still_writes_config_for_compatibility(monkeypatch):
    fake = _FakeAhCam()
    cam = _install_fake_daheng(monkeypatch, fake)

    cam.open()

    assert fake.ExposureTime.set_calls  # 旧 open 仍下发曝光
    assert fake.ExposureAuto.set_calls == [constants.GxAutoEntry.OFF.value]
    assert fake.Gain.set_calls == [0.0]
    assert fake.PixelFormat.set_calls  # 位深照旧下发
    assert fake.OffsetX.set_calls == [0]
    assert fake.OffsetY.set_calls == [0]
    assert fake.Width.set_calls == [2592]
    assert fake.Height.set_calls == [1944]
    assert fake.stream_on_calls == 1


def test_daheng_non_preserve_open_resets_persisted_binning_to_one(monkeypatch):
    """回归 (2026-12-09 真机): binning 是设备持久寄存器, 非 preserve open 必须复位为 1。

    某次以 ``skip_sampling=True`` 打开的进程把 BinningHorizontal/Vertical 留成 2,
    下一次 ``skip_sampling=False`` 的 open 若不复位, ``WidthMax`` 会读到 1296/972,
    全帧请求被静默缩半 (冻结的 pilot 全帧坐标随之越界崩溃, capture_20261209 实测)。
    因此非 preserve 打开必须把 binning 显式写回 1; preserve 打开不得改动
    (见 ``test_daheng_preserve_open_does_not_write_acquisition_config``)。
    """
    fake = _FakeAhCam()  # 出厂即 binning=2, 模拟上一次 skip_sampling=True 的残留
    assert fake.BinningHorizontal.get() == 2
    assert fake.BinningVertical.get() == 2
    cam = _install_fake_daheng(monkeypatch, fake)

    cam.open()

    assert fake.BinningHorizontal.set_calls == [1]
    assert fake.BinningVertical.set_calls == [1]
    assert fake.BinningHorizontal.get() == 1
    assert fake.BinningVertical.get() == 1
    # 复位 binning 后仍按全帧设置宽高 (证明顺序: 先 binning 再 WidthMax 回读)
    assert fake.Width.set_calls == [2592]
    assert fake.Height.set_calls == [1944]


def test_daheng_get_window_requires_open_device(monkeypatch):
    fake = _FakeAhCam()
    cam = _install_fake_daheng(monkeypatch, fake)
    with pytest.raises(CameraError, match="camera not initialized"):
        cam.get_window()


# ── 假 MiiCam SDK ────────────────────────────────────────


class _FakeMiiCam:
    """够驱动走完 open / reset_exposure_time / reset_window 的假 MiiCam。

    ``roi`` 模拟设备当前硬件 ROI; 设成 ``None`` 即模拟「老封装/该型号没有
    ``get_Roi`` 回读」。所有写入口 (``put_ExpoTime`` / ``put_AutoExpoEnable`` /
    ``put_ExpoAGain`` / ``put_Size`` / ``put_Roi`` / ``put_Option``) 都计数, 供测试
    直接证明「保留配置打开一次 setter 都没触发」。
    """

    def __init__(
        self,
        *,
        roi: tuple[int, int, int, int] | None = (100, 50, 640, 480),
        bitdepth_option: int | None = 0,
    ) -> None:
        self._size = (1280, 720)
        self._roi = roi
        self._bitdepth_option = bitdepth_option
        self.expo_calls: list[int] = []
        self.auto_expo_calls: list[int] = []
        self.gain_calls: list[int] = []
        self.size_calls: list[tuple[int, int]] = []
        self.roi_calls: list[tuple[int, int, int, int]] = []
        self.option_calls: list[tuple[int, int]] = []
        self.start_calls = 0
        self.stop_calls = 0

    def Stop(self) -> None:
        self.stop_calls += 1

    def Close(self) -> None:
        pass

    def put_Option(self, option: int, value: int) -> None:
        self.option_calls.append((option, value))

    def get_Option(self, option: int) -> int:
        if self._bitdepth_option is None:
            raise AttributeError("get_Option not available in this wrapper")
        return self._bitdepth_option

    def MaxBitDepth(self) -> int:
        return 12

    def SerialNumber(self) -> str:
        return "SN-MII-FAKE"

    def StartPullModeWithCallback(self, callback, context) -> None:
        self.start_calls += 1

    def get_Size(self):
        return self._size

    def get_FinalSize(self):
        # ROI + rotate + binning 之后的出帧尺寸; 本假相机只体现 ROI
        if self._roi is None:
            return self._size
        _, _, width, height = self._roi
        return (width, height)

    def get_Resolution(self, index: int):
        return (2688, 1520)

    def get_RawFormat(self):
        return "YYYY", 0

    def put_ExpoTime(self, micro_seconds: int) -> None:
        self.expo_calls.append(micro_seconds)

    def put_AutoExpoEnable(self, value: int) -> None:
        self.auto_expo_calls.append(value)

    def put_ExpoAGain(self, value: int) -> None:
        self.gain_calls.append(value)

    def put_Size(self, width: int, height: int) -> None:
        self.size_calls.append((width, height))
        self._size = (width, height)

    def put_Roi(self, x_offset: int, y_offset: int, width: int, height: int) -> None:
        for value in (x_offset, y_offset, width, height):
            assert value % 2 == 0, f"put_Roi 要求偶数, got {value}"
        self.roi_calls.append((x_offset, y_offset, width, height))
        self._roi = (x_offset, y_offset, width, height)

    def get_Roi(self):
        if self._roi is None:
            raise AttributeError("get_Roi not available in this wrapper")
        return self._roi


def _install_fake_miicam(monkeypatch, **fake_kwargs) -> _FakeMiiCam:
    fake_cam = _FakeMiiCam(**fake_kwargs)
    fake_sdk = SimpleNamespace(
        Miicam=SimpleNamespace(
            EnumV2=lambda: [SimpleNamespace(id="mii-0")],
            Open=lambda device_id: fake_cam,
        ),
        HRESULTException=type("HRESULTException", (Exception,), {}),
        MIICAM_OPTION_FLUSH=1,
        MIICAM_OPTION_BITDEPTH=2,
        MIICAM_OPTION_RGB=3,
        MIICAM_OPTION_RAW=4,
    )
    monkeypatch.setattr(miicam_driver, "miicam", fake_sdk)
    monkeypatch.setattr(miicam_driver.time, "sleep", lambda seconds: None)
    return fake_cam


def test_miicam_preserve_open_writes_no_config_and_reads_back_device_roi(
    monkeypatch,
):
    fake = _install_fake_miicam(monkeypatch, roi=(100, 50, 640, 480))
    cam = MIICamera(exposure_time_ms=1.0)

    cam.open_existing_configuration()

    # 曝光/自动曝光/增益/分辨率/ROI/位深全部沿用设备: 一次写都没下发
    assert fake.expo_calls == []
    assert fake.auto_expo_calls == []
    assert fake.gain_calls == []
    assert fake.size_calls == []
    assert fake.roi_calls == []
    # 位深模式不写 (FLUSH 是开流前的缓冲刷新, 不是采集配置)
    assert all(option != 2 for option, _ in fake.option_calls)

    # 未显式写曝光 ⇒ 缓存 (构造参数 1.0ms) 不是设备值, 必须明确报错
    with pytest.raises(CameraError, match="曝光"):
        cam.get_exposure_time_ms()

    # 设备现有开窗与位置原样暴露 (get_Roi 是只读回读)
    assert cam.get_window() == ((640, 480), (420, 290))

    # 流仍然开起来 (必要动作保留)
    assert fake.start_calls >= 1


def test_miicam_explicit_exposure_write_restores_readback_semantics(monkeypatch):
    fake = _install_fake_miicam(monkeypatch)
    cam = MIICamera(exposure_time_ms=1.0)
    cam.open_existing_configuration()

    applied = cam.reset_exposure_time(5.0)

    assert applied == pytest.approx(5.0)
    assert fake.expo_calls == [5000]
    assert cam.get_exposure_time_ms() == pytest.approx(5.0)


def test_miicam_open_still_writes_config_for_compatibility(monkeypatch):
    fake = _install_fake_miicam(monkeypatch)
    cam = MIICamera(exposure_time_ms=5.0)

    cam.open()

    # 旧 open() 的兼容行为不变: 曝光/AE/增益/位深/尺寸都真的下发
    assert fake.expo_calls == [5000]
    assert fake.auto_expo_calls[0] == 0
    assert fake.gain_calls == [100]
    assert (2, 0) in fake.option_calls  # BITDEPTH=0 (默认 8-bit)
    assert fake.size_calls  # put_Size 至少一次
    assert cam.get_exposure_time_ms() == pytest.approx(5.0)


def test_miicam_get_window_requires_open_device(monkeypatch):
    _install_fake_miicam(monkeypatch)
    cam = MIICamera()
    with pytest.raises(CameraError, match="camera not initialized"):
        cam.get_window()


def test_miicam_get_window_reports_capability_limit_without_hardware_roi(monkeypatch):
    # 型号/封装没有 get_Roi: 明确报能力限制, 不返回猜测的 (0, 0) 中心
    _install_fake_miicam(monkeypatch, roi=None)
    cam = MIICamera()
    cam.open()
    with pytest.raises(CameraError, match="ROI"):
        cam.get_window()


def test_miicam_get_window_rejects_invalid_device_roi(monkeypatch):
    _install_fake_miicam(monkeypatch, roi=(0, 0, 0, 0))
    cam = MIICamera()
    cam.open()
    with pytest.raises(CameraError, match="ROI"):
        cam.get_window()


def test_miicam_reset_window_sends_roi_offset_and_returns_device_readback(monkeypatch):
    fake = _install_fake_miicam(monkeypatch, roi=(0, 0, 2688, 1520))
    cam = MIICamera()
    cam.open()

    window = cam.reset_window(center=(800, 600), size=(640, 480))

    # 位置真的下发给了设备 (offset 量化到偶数), 不是算完就丢
    assert fake.roi_calls == [(480, 360, 640, 480)]
    # 返回设备回读的生效窗口, 中心 = offset + size//2
    assert window == ((640, 480), (800, 600))
    assert cam.get_window() == ((640, 480), (800, 600))


def test_miicam_reset_window_falls_back_to_size_only_without_hardware_roi(monkeypatch):
    fake = _install_fake_miicam(monkeypatch, roi=None)
    cam = MIICamera()
    cam.open()

    window = cam.reset_window(center=(800, 600), size=(640, 480))

    # put_Roi 不可用: 只设尺寸 (旧行为), 返回请求值并明确未经回读校验
    assert fake.size_calls[-1] == (640, 480)
    assert window == ((640, 480), (800, 600))
