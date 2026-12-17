"""入口：``python -m ao_shaping.gui.mosquito_tracker``。

环境变量（均可选）：

- ``MOSQUITO_TRACKER_SOURCE``：``daheng`` / ``usb`` / ``rtsp`` / ``miicam`` / ``sim``。
   设置后启动即连接该来源；不设置时界面停在「未连接」，不碰任何相机。
- ``MOSQUITO_TRACKER_TARGET``：设备索引（整数）、RTSP 流地址，或 ``sim`` 时的**本地视频文件路径**。
- ``MOSQUITO_TRACKER_SIM_GAIN``：``sim`` 时的整幅亮度增益倍率（缺省 1.0；>1 变亮并可过曝）。
- ``MOSQUITO_TRACKER_BG_FRAMES``：冻结背景预卷帧数（默认 360，最少 20）。

``--frames N`` 仅供离屏自检：采集 N 帧后自动退出（需配合 ``QT_QPA_PLATFORM=offscreen``）。
"""

from __future__ import annotations

import os
import sys

from loguru import logger
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from ao_shaping.gui.mosquito_tracker.detector import DetectionConfig, with_bg_frames
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    SIM_BASE_EXPOSURE_MS,
    _daheng_available_ids,
    normalize_daheng_target,
)
from ao_shaping.gui.mosquito_tracker.ui import MosquitoMonitorWindow
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker
from ao_shaping.gui.dual_spot_fsm.theme import apply_theme


def _parse_frames(argv: list[str]) -> int:
    if "--frames" in argv:
        index = argv.index("--frames")
        if index + 1 < len(argv):
            try:
                return max(1, int(argv[index + 1]))
            except ValueError:
                logger.warning("--frames 需要整数: {}", argv[index + 1])
    return 0


@logger.catch(reraise=True)
def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)

    bg_frames = int(os.environ.get("MOSQUITO_TRACKER_BG_FRAMES", "360"))
    config = with_bg_frames(DetectionConfig(), bg_frames)
    worker = TrackerWorker(config)
    window = MosquitoMonitorWindow(worker=worker)
    window.show()

    kind = os.environ.get("MOSQUITO_TRACKER_SOURCE", "").strip()
    target = os.environ.get("MOSQUITO_TRACKER_TARGET", "").strip()
    if kind == "sim":
        # 仿真来源：TARGET 是本地视频路径，增益由 SIM_GAIN 给（缺省 1.0）。
        try:
            gain = float(os.environ.get("MOSQUITO_TRACKER_SIM_GAIN", "1.0"))
            if not (gain > 0.0):
                gain = 1.0
        except ValueError:
            logger.warning("MOSQUITO_TRACKER_SIM_GAIN 不是数字，按 1.0 处理")
            gain = 1.0
        window.set_sim_gain(gain)
        worker.set_exposure_ms(gain * SIM_BASE_EXPOSURE_MS)

    if kind:
        if kind == "daheng":
            # 环境变量 / 保存配置里的 daheng:<id> 必须对齐驱动 0 基索引；
            # 旧的 SDK 1 基编号（单相机时的 daheng:1）在此归一化，避免打开即失败。
            try:
                target = normalize_daheng_target(target, _daheng_available_ids())
            except ValueError as exc:
                logger.warning("大恒目标索引无效，按原值交给驱动报错: {}", exc)
        worker.connect(CameraSourceSpec(kind=kind, target=target))

    frames = _parse_frames(args)
    if frames:
        delivered = {"count": 0}

        def _stop_when_enough() -> None:
            item = worker.latest()
            if item is not None and item.sequence != delivered["count"]:
                delivered["count"] = item.sequence
                if item.sequence >= frames:
                    logger.info("已采集 {} 帧，自动退出", item.sequence)
                    app.quit()

        timer = QTimer()
        timer.setInterval(100)
        timer.timeout.connect(_stop_when_enough)
        timer.start()
        app.exec()
        timer.stop()
        worker.shutdown()
        return 0

    exit_code = app.exec()
    worker.shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
