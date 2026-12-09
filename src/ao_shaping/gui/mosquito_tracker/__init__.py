"""蚊虫识别监视 GUI（独立于 dual_spot_fsm 快反闭环）。"""

from __future__ import annotations

__all__ = [
    "DEFAULT_CONFIG",
    "DetectionConfig",
    "DetectorPipeline",
    "MonitorFrame",
    "MonitorStatus",
    "TrackerWorker",
]


def __getattr__(name: str) -> object:
    # 延迟导入：``import ao_shaping`` 不得强依赖 Qt / 相机 SDK。
    if name in {"DEFAULT_CONFIG", "DetectionConfig", "DetectorPipeline"}:
        from ao_shaping.gui.mosquito_tracker import detector

        return getattr(detector, name)
    if name in {"MonitorFrame", "MonitorStatus", "TrackerWorker"}:
        from ao_shaping.gui.mosquito_tracker import worker

        return getattr(worker, name)
    raise AttributeError(name)
