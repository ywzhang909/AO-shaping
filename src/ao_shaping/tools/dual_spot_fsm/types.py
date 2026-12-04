"""与 C++ 工程对应的数据结构（双目快反 FSM 核心库）。

本模块移植自 ``DualSpotFSM/python/src/dual_spot_fsm/types.py``，
仅含纯数据结构与共享常量，无任何设备 / 线程 / Qt 依赖。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Point = tuple[float, float]

# 快反协议位置限幅（物理行程 ±1000，见 fsm.cpp 的 clamp(v, -1000, +1000)）：
# 发送前编码位置、收到回包解码位置、加载标定位置、检查闭环命令都用同一口径。
POSITION_LIMIT = 1000.0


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
    """采集参数设置。"""

    width: int = 400
    height: int = 400
    offset_x: int = 0
    offset_y: int = 0
    exposure_us: float = 1000.0
    gain_a: float = 1.0
    gain_b: float = 1.0
    auto_exposure: bool = False
    simulate: bool = False
