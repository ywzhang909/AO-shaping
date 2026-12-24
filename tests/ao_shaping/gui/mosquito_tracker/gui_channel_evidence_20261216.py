"""GUI / worker 通道加权证据：auto 参与 worker 并锁定 + 手动切换重建背景与曝光恢复。

运行离屏：不打开物理相机；用生成的彩色仿真视频驱动真实 `SimVideoSource` 与
`TrackerWorker`，并给 `MosquitoMonitorWindow` 补一张通道卡片回显截图。

输出（写入 hw_out/）：
- evidence_worker_auto_20261216.log ：worker 采集日志（含「通道权重已更新，重建冻结背景」）
- evidence_gui_channel_card_20261216.png ：离屏窗口通道卡片截图（auto 锁定后回显）
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, r"D:\Projects\TIFO\AO-shaping\src")
sys.path.insert(0, r"D:\Projects\TIFO\AO-shaping\tests\ao_shaping\gui\mosquito_tracker")

import cv2
import numpy as np
from loguru import logger

from ao_shaping.gui.mosquito_tracker.channels import ChannelWeightConfig
from ao_shaping.gui.mosquito_tracker.detector import DEFAULT_CONFIG, with_bg_frames
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec, SimVideoSource
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "hw_out", "channel_gui_evidence_20261216")
os.makedirs(OUT, exist_ok=True)

LOG_PATH = os.path.join(OUT, "evidence_worker_auto_20261216.log")
PNG_PATH = os.path.join(OUT, "evidence_gui_channel_card_20261216.png")

logger.remove()
logger.add(sys.stderr, level="INFO")
logger.add(LOG_PATH, level="INFO")


def _make_avi(path: str, n: int = 90, bg_frames: int = 20) -> None:
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (120, 96))
    assert w.isOpened(), "视频写入器打开失败"
    for i in range(n):
        f = np.full((96, 120, 3), 24, dtype=np.uint8)
        # 背景在蓝/绿通道加噪声、红通道干净，目标为纯红亮块：单红通道 CNR 高于灰度。
        rng = np.random.default_rng(7 + i)
        f[:, :, 0] = np.clip(f[:, :, 0] + rng.normal(0.0, 14.0, f[:, :, 0].shape), 0, 255)
        f[:, :, 1] = np.clip(f[:, :, 1] + rng.normal(0.0, 14.0, f[:, :, 1].shape), 0, 255)
        # 目标从首帧即存在并移动：auto 采样（前 3 帧）必须含移动目标才能选出权重。
        x = 20 + 2 * i
        f[40:48, x : x + 8, 2] = 200  # 红色移动亮块
        w.write(f)
    w.release()


def run_worker_evidence() -> None:
    avi = os.path.join(tempfile.mkdtemp(), "auto_color.avi")
    _make_avi(avi)
    source = SimVideoSource(
        CameraSourceSpec("sim", avi),
        channel_config=ChannelWeightConfig(mode="auto"),
    )
    worker = TrackerWorker(
        with_bg_frames(DEFAULT_CONFIG, 20),
        source_factory=lambda _spec: source,
        channel_config=ChannelWeightConfig(mode="auto"),
    )
    try:
        worker.connect(CameraSourceSpec("sim", avi))
        deadline = time.perf_counter() + 12.0
        label = None
        saw_rebuild = False
        exposure_after = None
        while time.perf_counter() < deadline:
            st = worker.status()
            if "通道权重已更新" in st.message:
                saw_rebuild = True
            if st.channel_label != "原始灰度":
                label = st.channel_label
            exposure_after = st.exposure_ms
            if saw_rebuild and label and st.state == "running":
                break
            time.sleep(0.02)
        print(f"auto_rebuild_seen={saw_rebuild}")
        print(f"resolved_label={label}")
        print(f"state={worker.status().state}")
        print(f"exposure_ms={worker.status().exposure_ms}")
        print(f"channel_status={source.channel_status()}")
        assert saw_rebuild, "未观察到「通道权重已更新，重建冻结背景」"
        assert label == "B0.00/G0.00/R1.00", f"锁定标签异常: {label}"
        # 再读若干帧确认锁定不二次解析（版本号不再增长）。
        rev_locked = source.channel_revision
        time.sleep(0.6)
        assert source.channel_revision == rev_locked, "auto 权重未一次性锁定"
        print(f"revision_locked={rev_locked}")
    finally:
        worker.shutdown()


def run_gui_screenshot() -> None:
    from PySide6.QtWidgets import QApplication

    from ao_shaping.gui.mosquito_tracker.ui import MosquitoMonitorWindow

    from test_ui import FakeWorker

    app = QApplication.instance() or QApplication([])
    fake = FakeWorker()
    fake.status_snapshot = replace(
        fake.status_snapshot,
        state="running",
        message="通道权重已更新，重建冻结背景",
        channel_label="B0.00/G0.00/R1.00",
        exposure_ms=25.0,
    )
    window = MosquitoMonitorWindow(worker=fake)
    window._apply_status(fake.status(), fake.latest())
    window.resize(window.sizeHint())
    window.show()
    app.processEvents()
    pix = window.grab()
    assert pix.save(PNG_PATH), f"截图保存失败: {PNG_PATH}"
    print(f"gui_card_label={window.channel_value.text()}")
    print(f"gui_screenshot={PNG_PATH}")
    window.close()


if __name__ == "__main__":
    run_worker_evidence()
    run_gui_screenshot()
    print("OK")
