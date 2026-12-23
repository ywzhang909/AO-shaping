"""WS-OPMPC 无界面动态闭环工具包（算子、台架驱动适配器、会话与 CLI 统一入口）。"""

from __future__ import annotations

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.tools.slm.ws_opmpc.bench import (
    RealWSOPMPCBench,
    SimulatedWSOPMPCBench,
    WSOPMPCBenchProtocol,
)
from ao_shaping.tools.slm.ws_opmpc.session import (
    DynamicShapingEvent,
    WSOPMPCConfig,
    WSOPMPCSession,
    compute_adaptive_settle_s,
)
from ao_shaping.utils.image.offaxis_roi import (
    FULL_SCALE,
    SAT_LEVEL,
    SHAPE_LABELS,
    SHAPES,
    DynamicShapingMetrics,
    TargetSpec,
    build_target_mask,
    evaluate_roi_metrics,
    roi_border_bg_stats,
)
from ao_shaping.utils.slm.offaxis_calibration import (
    ENCODING_SCALE,
    FULL_H,
    FULL_W,
    PANEL_H,
    PANEL_W,
    Stage1Calibration,
    find_latest_stage1_record,
)

__all__ = [
    "ENCODING_SCALE",
    "FULL_H",
    "FULL_SCALE",
    "FULL_W",
    "PANEL_H",
    "PANEL_W",
    "SAT_LEVEL",
    "SHAPES",
    "SHAPE_LABELS",
    "DynamicShapingEvent",
    "DynamicShapingMetrics",
    "OffAxisPhysicalShaper",
    "RealWSOPMPCBench",
    "SimulatedWSOPMPCBench",
    "Stage1Calibration",
    "TargetSpec",
    "WSOPMPCBenchProtocol",
    "WSOPMPCConfig",
    "WSOPMPCSession",
    "build_target_mask",
    "compute_adaptive_settle_s",
    "evaluate_roi_metrics",
    "find_latest_stage1_record",
    "roi_border_bg_stats",
]
