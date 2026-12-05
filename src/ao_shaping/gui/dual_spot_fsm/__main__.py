"""入口：``python -m ao_shaping.gui.dual_spot_fsm``。

环境变量：

- ``DUAL_SPOT_FSM_UI``：覆盖 ``mainwindow.ui`` 路径。
- ``DUAL_SPOT_FSM_DATA_DIR``： ``Storage`` 数据根目录（UPC / Savedata）。
- ``DUAL_SPOT_FSM_CAMERAS``：相机台数，``1`` 单相机、``2`` 双相机（默认 2）。
- ``DUAL_SPOT_FSM_CAMERA_TYPE_A`` / ``DUAL_SPOT_FSM_CAMERA_TYPE_B``：A/B 独立真实
  相机类型，支持 ``daheng`` / ``miicam``（默认均为 ``daheng``）。仿真源不是用户
  功能，入口不提供开启开关；内部 ``SimulatedCamera`` 仅供测试注入。
- ``DUAL_SPOT_FSM_CAM_ID_A`` / ``DUAL_SPOT_FSM_CAM_ID_B``：A/B 相机各自**后端局部**
  设备索引（默认 0）；同后端多台真实相机时显式设 B 为 1、2…。

可选的 ``--frames N`` 在采集 N 组后自动停止并退出，供离屏自检使用；不传则正常进入事件循环。
"""

from __future__ import annotations

import os
import sys

from loguru import logger
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from ao_shaping.gui.dual_spot_fsm.mainwindow import MainWindow
from ao_shaping.tools.dual_spot_fsm._logging import configure_logging


def _parse_frames(argv: list[str]) -> int:
    frames = 0
    if "--frames" in argv:
        index = argv.index("--frames")
        if index + 1 < len(argv):
            try:
                frames = max(1, int(argv[index + 1]))
            except ValueError as exc:
                logger.opt(exception=exc).debug("--frames 参数需要整数: {}", argv[index + 1])
                logger.warning("--frames 需要整数")
    return frames


@logger.catch(reraise=True)
def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = list(sys.argv[1:] if argv is None else argv)
    app = QApplication.instance() or QApplication(sys.argv)
    camera_count = int(os.environ.get("DUAL_SPOT_FSM_CAMERAS", "2"))
    # 仿真不是用户功能：入口默认且只能选择真实后端；内部模拟相机仅经
    # MainWindow(cameras=[...]) 注入，用于测试。
    simulate = False
    camera_type_a = os.environ.get("DUAL_SPOT_FSM_CAMERA_TYPE_A", "daheng")
    camera_type_b = os.environ.get("DUAL_SPOT_FSM_CAMERA_TYPE_B", camera_type_a)
    cam_id_a = int(os.environ.get("DUAL_SPOT_FSM_CAM_ID_A", "0"))
    cam_id_b = int(os.environ.get("DUAL_SPOT_FSM_CAM_ID_B", "0"))
    logger.debug(
        "入口参数 camera_count={} simulate={} camera_type_a={} camera_type_b={} cam_id_a={} cam_id_b={} args={}",
        camera_count,
        simulate,
        camera_type_a,
        camera_type_b,
        cam_id_a,
        cam_id_b,
        args,
    )
    window = MainWindow(
        camera_count=camera_count,
        simulate=simulate,
        camera_type=camera_type_a,
        camera_type_b=camera_type_b,
        cam_id_a=cam_id_a,
        cam_id_b=cam_id_b,
    )
    logger.debug(
        "主窗口已创建 camera_count={} simulate={} camera_type_a={} camera_type_b={} cam_id_a={} cam_id_b={}",
        camera_count,
        simulate,
        camera_type_a,
        camera_type_b,
        cam_id_a,
        cam_id_b,
    )
    window.show()
    window.open_cameras()

    frames = _parse_frames(args)
    if frames:
        timer = QTimer(window)

        def check() -> None:
            if window._last_result >= window._start_group + frames:
                logger.debug("采集自动停止 frames={}", frames)
                window.status(f"已采集 {frames} 组，自动停止")
                print(f"已采集 {frames} 组，自动停止", flush=True)
                timer.stop()
                window.close_cameras()
                window.shutdown()
                app.quit()

        timer.timeout.connect(check)
        timer.start(50)

    result = app.exec()
    logger.debug("应用退出 result={}", result)
    window.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
