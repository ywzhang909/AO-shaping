"""与 C++ 工程对应的数据结构（双目快反 FSM 核心库）。

本模块移植自 ``DualSpotFSM/python/src/dual_spot_fsm/types.py``，
仅含纯数据结构与共享常量，无任何设备 / 线程 / Qt 依赖。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Point = tuple[float, float]

#: 相机开窗 ``((width, height), (center_x, center_y))``，中心为绝对传感器像素。
#: 与 ``BaseCamera.get_window`` / ``Camera.set_window`` 使用同一形状。
Window = tuple[tuple[int, int], tuple[int, int]]

# 快反协议位置限幅（厂商协议：1 urad/LSB，设定与软限位半幅 ±24000 urad = ±24 mrad）：
# 发送前编码位置、收到回包解码位置、加载标定位置、检查闭环命令都用同一口径。
# 不同型号快反镜行程不同，具体步进/限值由 SerialPortFSM / Fsm 的构造参数覆盖；
# 本常量是协议默认口径，也是控制/存储/闭环限位的单一来源。
POSITION_LIMIT = 24000.0


@dataclass
class CameraFrame:
    """单台相机的一帧（含软件触发分组号）。"""

    camera: int = -1
    group: int = 0
    image: np.ndarray | None = None
    trigger_fps: float = 0.0


@dataclass
class SpotResult:
    """单台相机光斑的质心计算结果。"""

    image: np.ndarray | None = None
    centroid: Point = (0.0, 0.0)
    valid: bool = False
    minimum: int = 0
    maximum: int = 0
    trigger_fps: float = 0.0


@dataclass
class PairResult:
    """一对 (A, B) 光斑的配对结果。"""

    group: int = 0
    a: SpotResult = field(default_factory=SpotResult)
    b: SpotResult = field(default_factory=SpotResult)
    processing_fps: float = 0.0


@dataclass
class ControlSample:
    """一次闭环控制采样（由 PairResult 转换而来）。"""

    group: int = 0
    a: Point = (0.0, 0.0)
    b: Point = (0.0, 0.0)
    valid_a: bool = False
    valid_b: bool = False
    processing_fps: float = 0.0


@dataclass
class AcquisitionSettings:
    """采集参数设置。

    ``exposure_us`` / ``auto_exposure`` 是 A 相机（也是旧配置的共用值）的
    主字段；``exposure_us_b`` / ``auto_exposure_b`` 为 ``None`` 时表示 B 沿用
    主字段，非 ``None`` 时只覆盖 B。``width_b`` / ``height_b`` / ``offset_x_b``
    / ``offset_y_b`` 同理只覆盖 B 的开窗。新字段追加在末尾，旧的位置参数含义
    不变。

    这些字段是**界面请求值**：``AcquisitionWorker.open_cameras`` 不再把它们
    写进设备（打开时沿用相机现有配置），设备真值经 ``get_window_all`` /
    ``get_exposure_ms_all`` 回读；显式用户操作才走 ``set_window`` /
    ``set_exposure``。
    """

    width: int = 400
    height: int = 400
    offset_x: int = 0
    offset_y: int = 0
    exposure_us: float = 1000.0
    gain_a: float = 1.0
    gain_b: float = 1.0
    auto_exposure: bool = False
    simulate: bool = False
    #: B 相机独立曝光（微秒）；``None`` 表示沿用 :attr:`exposure_us`。
    exposure_us_b: float | None = None
    #: B 相机独立自动曝光；``None`` 表示沿用 :attr:`auto_exposure`。
    auto_exposure_b: bool | None = None
    #: B 相机独立开窗；``None`` 表示沿用共用字段。单位：传感器像素。
    width_b: int | None = None
    height_b: int | None = None
    offset_x_b: int | None = None
    offset_y_b: int | None = None

    def window_for(self, index: int) -> Window:
        """第 ``index`` 台相机（0=A，1=B）的**请求**开窗。

        与 ``BaseCamera.get_window`` / ``Camera.set_window`` 同形：
        ``((width, height), (center_x, center_y))``，中心为绝对传感器像素
        ``偏移 + 尺寸 // 2``。B 未单独配置的字段沿用共用值；这是请求值，
        设备实际窗口以 ``Camera.get_window_all`` 的回读为准。
        """
        if index == 1:
            width = self.width if self.width_b is None else int(self.width_b)
            height = self.height if self.height_b is None else int(self.height_b)
            offset_x = (
                self.offset_x if self.offset_x_b is None else int(self.offset_x_b)
            )
            offset_y = (
                self.offset_y if self.offset_y_b is None else int(self.offset_y_b)
            )
        elif index == 0:
            width, height = int(self.width), int(self.height)
            offset_x, offset_y = int(self.offset_x), int(self.offset_y)
        else:
            raise ValueError(f"相机索引必须为 0 或 1，收到 {index}")
        return (width, height), (offset_x + width // 2, offset_y + height // 2)

    def exposure_us_for(self, index: int) -> float:
        """第 ``index`` 台相机（0=A, 1=B）的曝光（微秒）。"""
        if index == 1 and self.exposure_us_b is not None:
            return float(self.exposure_us_b)
        return float(self.exposure_us)

    def auto_exposure_for(self, index: int) -> bool:
        """第 ``index`` 台相机（0=A, 1=B）是否启用自动曝光。"""
        if index == 1 and self.auto_exposure_b is not None:
            return bool(self.auto_exposure_b)
        return bool(self.auto_exposure)
