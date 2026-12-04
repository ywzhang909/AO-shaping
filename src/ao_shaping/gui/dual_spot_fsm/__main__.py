"""入口：``python -m ao_shaping.gui.dual_spot_fsm``。

环境变量：

- ``DUAL_SPOT_FSM_SIMULATE``：``1``（默认）使用模拟相机与假串口；``0`` 关闭模拟。
- ``DUAL_SPOT_FSM_UI``：覆盖 ``mainwindow.ui`` 路径。
- ``DUAL_SPOT_FSM_DATA_DIR``： ``Storage`` 数据根目录（UPC / Savedata）。
- ``DUAL_SPOT_FSM_CAMERAS``：相机台数，``1`` 单相机、``2`` 双相机（默认 2）。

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
                print("--frames 需要整数", file=sys.stderr)
    return frames


@logger.catch(reraise=True)
def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = list(sys.argv[1:] if argv is None else argv)
    app = QApplication.instance() or QApplication(sys.argv)
    camera_count = int(os.environ.get("DUAL_SPOT_FSM_CAMERAS", "2"))
    simulate = os.environ.get("DUAL_SPOT_FSM_SIMULATE", "1") == "1"
    logger.debug("入口参数 camera_count={} simulate={} args={}", camera_count, simulate, args)
    window = MainWindow(camera_count=camera_count, simulate=simulate)
    logger.debug("主窗口已创建 camera_count={} simulate={}", camera_count, simulate)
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
