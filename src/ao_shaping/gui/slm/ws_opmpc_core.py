"""向后兼容导出门面：WS-OPMPC 核心算子与会话已分层迁至 ``utils/``、``algorithm/`` 与 ``tools/``。

权威位置（新代码请直接按分层导入）：
* ROI 掩膜与指标算子：``ao_shaping.utils.image.offaxis_roi``
* Stage 1 标定数据契约：``ao_shaping.utils.slm.offaxis_calibration``
* GPU 物理正向与 Wirtinger/CUDA Graph 求解器：``ao_shaping.algorithm.signal_processing.offaxis_physical_shaper``
* 无界面台架协议与并行会话：``ao_shaping.tools.slm.ws_opmpc``
"""

from __future__ import annotations

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.tools.slm.ws_opmpc.bench import WSOPMPCBenchProtocol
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
