#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""循环播放参考蚊虫视频，为 MiiCam 拍屏正例复测提供可控画面。

只打开本地视频文件与一个 Qt 全屏窗口，不占用任何物理相机/SLM/激光。
逐帧把当前视频帧号与单调时钟写入 ``state_path``（原子替换），供采集脚本
按时间戳精确对齐；显示画面不做任何叠加，保持与真值基准同一素材。

用法：
  uv run python tests/ao_shaping/gui/mosquito_tracker/hw_reference_video_player_20261216.py \
      --state C:/Users/zhangh/AppData/Local/Temp/opencode/reference_player_state.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
from PySide6.QtCore import QTimer, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication, QLabel

DEFAULT_VIDEO = Path(
    r"C:\Users\zhangh\Videos\mosquito_sample_20261214\C_zoom8x_slow50.mp4"
)


def _write_state(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument(
        "--state",
        type=Path,
        default=Path(
            r"C:\Users\zhangh\AppData\Local\Temp\opencode\reference_player_state.json"
        ),
    )
    parser.add_argument("--windowed", action="store_true")
    args = parser.parse_args()

    if not args.video.is_file():
        raise SystemExit(f"参考视频不存在：{args.video}")
    args.state.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"参考视频无法打开：{args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not 1.0 <= fps <= 240.0:
        fps = 30.0

    app = QApplication([])
    label = QLabel()
    label.setScaledContents(True)
    label.setWindowTitle("Reference video loop for MiiCam validation")
    if args.windowed:
        label.resize(1280, 1040)
        label.show()
    else:
        label.showFullScreen()

    state = {"frame": 0, "t_perf": time.perf_counter(), "fps": fps}

    @Slot()
    def tick() -> None:
        nonlocal state
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok:
            return
        state = {
            "frame": int(state["frame"]),
            "t_perf": time.perf_counter(),
            "t_wall": time.time(),
            "fps": fps,
            "video": str(args.video),
        }
        _write_state(args.state, state)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        )
        label.setPixmap(QPixmap.fromImage(image.copy()))
        state = {**state, "frame": int(state["frame"]) + 1}

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(max(1, int(round(1000.0 / fps))))
    app.aboutToQuit.connect(cap.release)
    print(f"PLAYER pid={os.getpid()} video={args.video} fps={fps:.3f}", flush=True)
    app.exec()
    print("PLAYER released", flush=True)


if __name__ == "__main__":
    main()
