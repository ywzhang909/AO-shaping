r"""离屏证据：完整模拟流程（launch → open camera → dark → calibrate → store N frames → shutdown）。

用法：
  $env:QT_QPA_PLATFORM='offscreen'; $env:AO_SKIP_CUBLAS_PRELOAD='1'
  .venv\\Scripts\\python.exe scripts/_ds_gui_workflow.py <camera_count> <data_dir>
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("AO_SKIP_CUBLAS_PRELOAD", "1")

from PySide6.QtWidgets import QApplication

from ao_shaping.gui.dual_spot_fsm import MainWindow


def _pump(app: QApplication, seconds: float = 0.02) -> None:
    app.processEvents()
    time.sleep(seconds)
    app.processEvents()


def _wait_for(app: QApplication, condition, timeout_s: float = 12.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        _pump(app)
        if condition():
            return True
    return False


def main() -> int:
    camera_count = int(sys.argv[1])
    data_dir = Path(sys.argv[2])
    data_dir.mkdir(parents=True, exist_ok=True)
    frames = 6
    app = QApplication([])
    window = MainWindow(camera_count=camera_count, simulate=True, data_dir=data_dir)
    window.show()
    _pump(app)
    print(f"[wf] camera_count={camera_count} constructed")

    window._open_fsm.click()
    assert window._fsm_open, "FSM (fake) 未打开"
    print("[wf] fsm opened (FAKE)")

    window.open_cameras()
    assert _wait_for(app, lambda: window._acquiring), "相机未进入采集中"
    print(f"[wf] cameras opened, acquiring, camera_count={window._acquisition.camera_count}")

    window._ui.darkButton.click()
    assert _wait_for(app, lambda: (data_dir / "UPC" / "DarkA.txt").exists()), "DarkA 未落盘"
    if camera_count == 2:
        assert (data_dir / "UPC" / "DarkB.txt").exists()
    else:
        assert not (data_dir / "UPC" / "DarkB.txt").exists()
    print("[wf] dark captured -> UPC/DarkA.txt" + (" + DarkB" if camera_count == 2 else ""))

    window._ui.calibrateButton.click()
    assert _wait_for(app, lambda: window._has_calibration), "质心标定未完成"
    assert (data_dir / "UPC" / "Centroid.txt").exists()
    print("[wf] centroid calibrated -> UPC/Centroid.txt")

    window._store.click()
    assert _wait_for(app, lambda: window._stored_frames >= frames), f"未采到 {frames} 帧"
    print(f"[wf] stored {window._stored_frames} frames")

    window._stop_store.click()
    position_files = sorted((data_dir / "Savedata").glob("Position_*.txt"))
    assert len(position_files) == 1
    lines = position_files[0].read_text(encoding="utf-8").splitlines()
    assert lines[0] == "group ax ay bx by dx dy valid", lines[0]
    print(f"[wf] position file closed: {position_files[0].name} ({len(lines)} lines)")

    window.close_cameras()
    window.shutdown()
    assert window._acq_thread is None
    _pump(app)
    print("[wf] shutdown ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())