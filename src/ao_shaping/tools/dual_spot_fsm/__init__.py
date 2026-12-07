"""双目快反 FSM 核心库（无界面 headless 移植）。

本包从 ``DualSpotFSM/python/src/dual_spot_fsm/`` 移植而来，目标是提供一个
与 AO-Shaping 的 ``drivers/ccd/base.py`` / ``drivers/tm/serial_port_fsm.py``
对接、可单相机或双相机离线运行的核心库（无 Qt、无 gxipy SDK、无硬件依赖）。

子模块:
- ``types``       : 纯数据结构 (CameraFrame / SpotResult / PairResult / ControlSample / AcquisitionSettings)
- ``camera``      : BaseCamera 相机 rig (N=1..2) 与 SimulatedCamera (无硬件)
- ``acquisition`` : 采集配对/超时/丢弃语义 (AcquisitionWorker)
- ``processing``  : 暗减/阈值/质心 (Processor)
- ``storage``     : 结果存储文件格式 (Storage)
- ``fsm``         : SerialPortFSM 薄适配与 FakeSink (Fsm)
- ``control``     : 增量 PID 闭环 (ControlWorker)
- ``axis_mapping``: 每相机坐标方向映射 (AxisMapping / map_to_fsm)
"""

from __future__ import annotations

from ao_shaping.tools.dual_spot_fsm.acquisition import AcquisitionWorker
from ao_shaping.tools.dual_spot_fsm.axis_mapping import (
    IDENTITY_MAPPING,
    AxisMapping,
    map_to_fsm,
)
from ao_shaping.tools.dual_spot_fsm.camera import Camera, SimulatedCamera
from ao_shaping.tools.dual_spot_fsm.control import ControlWorker
from ao_shaping.tools.dual_spot_fsm.fsm import FakeSink, Fsm
from ao_shaping.tools.dual_spot_fsm.processing import Processor
from ao_shaping.tools.dual_spot_fsm.storage import Storage
from ao_shaping.tools.dual_spot_fsm.types import (
    AcquisitionSettings,
    CameraFrame,
    ControlSample,
    PairResult,
    Point,
    SpotResult,
)

__all__ = [
    "AcquisitionSettings",
    "AcquisitionWorker",
    "AxisMapping",
    "Camera",
    "CameraFrame",
    "ControlSample",
    "ControlWorker",
    "FakeSink",
    "Fsm",
    "IDENTITY_MAPPING",
    "PairResult",
    "Point",
    "Processor",
    "SimulatedCamera",
    "SpotResult",
    "Storage",
    "map_to_fsm",
]
