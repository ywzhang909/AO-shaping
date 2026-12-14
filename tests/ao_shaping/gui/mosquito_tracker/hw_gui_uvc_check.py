"""真机 GUI 核验（icspring camera）：列表选择 → 档位下拉 → 连接 / 断开。

两轮：先「最高（自动）」，再选 640×480，验证档位真正下发且实测帧尺寸跟随；
每轮断开后观察 3 s，确认不会自动重连。离屏 Qt 平台，串行占用。
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from ao_shaping.gui.mosquito_tracker.detector import (
    DetectionConfig,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.ui import MosquitoMonitorWindow
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker


def pump(app: QApplication, seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.02)


def wait_for(app: QApplication, pred, timeout: float) -> bool:
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    return False


def run_pass(app: QApplication, window, worker, label: str, expect: tuple[int, int]) -> bool:
    print(f"--- PASS {label} (expect {expect}) ---")
    window.connect_button.click()
    if not wait_for(app, lambda: worker.status().state == "running", 40):
        print("FAIL: 未进入 running", worker.status().state, worker.status().message)
        return False
    wait_for(app, lambda: worker.latest() is not None, 15)
    frame = worker.latest()
    shape = None if frame is None else frame.frame.shape
    print("spec resolution:", window._current_resolution(), "| frame:", shape)
    ok = shape is not None and (shape[1], shape[0]) == expect
    seq = None if frame is None else frame.sequence
    window.connect_button.click()
    stopped = wait_for(
        app,
        lambda: worker.status().state not in {"running", "background", "connecting"},
        10,
    )
    pump(app, 3.0)
    after = worker.status()
    latest = worker.latest()
    released = getattr(worker, "_source", "missing") is None
    no_reconnect = after.state not in {"running", "background", "connecting"}
    no_new_frame = latest is None or latest.sequence == seq
    print("after:", after.state, "| released:", released,
          "| no_reconnect:", no_reconnect, "| no_new_frame:", no_new_frame)
    return ok and stopped and released and no_reconnect and no_new_frame


def main() -> int:
    app = QApplication.instance() or QApplication([])
    worker = TrackerWorker(with_bg_frames(DetectionConfig(), 30))
    window = MosquitoMonitorWindow(worker=worker)
    window.show()
    ok = True
    try:
        window.request_scan_cameras()
        assert wait_for(app, lambda: window.camera_table.rowCount() > 0, 20), "扫描超时"
        uids = [
            window.camera_table.item(r, 0).text()
            for r in range(window.camera_table.rowCount())
        ]
        print("TABLE:", uids)
        row = next((r for r, u in enumerate(uids) if "icspring" in u), None)
        assert row is not None, "列表里没有 icspring camera"
        window.camera_table.selectRow(row)
        print("SELECTED:", window.source_combo.currentData(), window.target_edit.text())
        # 档位由后台线程查询，等下拉填充出来。
        wait_for(app, lambda: window.resolution_combo.count() > 1, 20)
        modes = [
            window.resolution_combo.itemText(i)
            for i in range(window.resolution_combo.count())
        ]
        print("MODES:", modes)
        ok &= window.source_combo.currentData() == "usb"
        ok &= len(modes) > 1 and modes[0] == "最高（自动）"

        print("[occupy] usb:", window.target_edit.text())
        ok &= run_pass(app, window, worker, "既有默认最高", (1920, 1080))

        pos = next(
            (
                i
                for i in range(window.resolution_combo.count())
                if window.resolution_combo.itemData(i) == (640, 480)
            ),
            -1,
        )
        assert pos > 0, "档位里没有 640×480"
        window.resolution_combo.setCurrentIndex(pos)
        ok &= run_pass(app, window, worker, "640x480", (640, 480))

        # 默认仍回到最高：再选一次「最高（自动）」确认下拉可切回。
        window.resolution_combo.setCurrentIndex(0)
        print("back to", window.resolution_combo.currentText())
        ok &= window._current_resolution() is None
    finally:
        worker.shutdown()
        window.close()
        pump(app, 0.5)
    print("GUI_UVC_OK" if ok else "GUI_UVC_FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
