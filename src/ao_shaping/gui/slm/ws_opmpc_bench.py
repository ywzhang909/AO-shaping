"""向后兼容导出门面：WS-OPMPC 硬件与仿真台架适配器已迁至 ``ao_shaping.tools.slm.ws_opmpc.bench``。"""

from __future__ import annotations

from ao_shaping.tools.slm.ws_opmpc.bench import (
    RealWSOPMPCBench,
    SimulatedWSOPMPCBench,
    WSOPMPCBenchProtocol,
)

__all__ = [
    "RealWSOPMPCBench",
    "SimulatedWSOPMPCBench",
    "WSOPMPCBenchProtocol",
]
