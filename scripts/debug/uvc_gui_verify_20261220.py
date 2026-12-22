#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真机 UVC 蚊虫识别监视界面验证（离屏 GUI + 真实相机 + 权威 AVI 正样本）。

约束：
- 不修改产品源码；本脚本是 scripts/debug 下的新增验证脚本。
- 所有产物只写 data/debug/uvc_gui_verify_20261220/。
- 相机句柄由 TrackerWorker.shutdown 在 finally 中释放，并记录 open/close 状态。
- 判定采用两路口径：进程内猴补记录每帧判定 + 离线同配置复算核对。

运行：
    .venv\\Scripts\\python.exe scripts/debug/uvc_gui_verify_20261220.py
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import dataclasses
import gc
import hashlib
import json
import sys
import threading
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(r"D:\Projects\TIFO\AO-shaping")
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

LJ_ROOT = Path(r"D:\Projects\laser-mosquito-kill")
AUTH_SCRIPTS = LJ_ROOT / "scripts" / "mosquito_tracking"
if str(AUTH_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(AUTH_SCRIPTS))

from loguru import logger
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ao_shaping.gui.dual_spot_fsm.theme import apply_theme
from ao_shaping.gui.mosquito_tracker import detector as det
from ao_shaping.gui.mosquito_tracker import sources as srcs
from ao_shaping.gui.mosquito_tracker.detector import (
    DetectionConfig,
    DetectorPipeline,
)
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    RealCameraSource,
    dshow_video_devices,
    dshow_video_modes,
    enumerate_cameras,
    open_source,
)
from ao_shaping.gui.mosquito_tracker.ui import (
    MosquitoMonitorWindow,
    _state_text,
)
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker

import detection as auth

OUT = ROOT / "data/debug/uvc_gui_verify_20261220"
SHOTS = OUT / "screenshots"
FRAMES = OUT / "frames"
VIDEO = LJ_ROOT / "datasets" / "mosquito" / "_2026-12-01_18_23_43_476.avi"
WINDOW_START = 716536
WINDOW_END = 716852
BG_FRAMES = 360
BG_START = WINDOW_START - BG_FRAMES
SIM_OFFSET = BG_START - 1  # worker 取帧后先自增，故偏移设为首帧号 - 1
UVC_TARGET = "1"
N_NEGATIVE = 60
N_PARAM_FRAMES = 5
THR_NEW = 0.45
PLACEHOLDER_REASON = "仅预览，未做识别"

SCREENSHOTS: list[dict[str, Any]] = []


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def dump_json(name: str, payload: Any) -> None:
    (OUT / name).write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def summarize_analysis(ana: Any) -> dict[str, Any]:
    target = ana.target
    return {
        "frame_index": int(ana.frame_index),
        "valid": bool(ana.valid),
        "invalid_reason": ana.invalid_reason,
        "n_det": len(ana.detections),
        "detections": [d.as_dict() for d in ana.detections],
        "n_confirmed": len(ana.confirmed),
        "confirmed": [o.as_dict() for o in ana.confirmed],
        "target": None if target is None else target.as_dict(),
        "center": list(ana.center) if ana.center is not None else None,
        "delta": list(ana.delta) if ana.delta is not None else None,
        "scene_spot_count": int(ana.scene_spot_count),
        "local_added": int(ana.local_added),
        "n_foreign_alerts": len(ana.foreign_alerts),
        "processed_present": ana.processed is not None,
    }


def _frame_stats(frame: np.ndarray) -> dict[str, float]:
    return {
        "min": float(frame.min()),
        "max": float(frame.max()),
        "mean": round(float(frame.mean()), 3),
        "std": round(float(frame.std()), 3),
    }


class Recorder:
    """猴补记录器：帧判定、配置下发、背景采纳、设备句柄状态。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.phase = "init"
        self.force_fps_none = True  # 与历史基线同口径：analyze 未传 fps
        self.analyze: list[dict[str, Any]] = []
        self.apply_config_events: list[dict[str, Any]] = []
        self.background_events: list[dict[str, Any]] = []
        self.source_events: list[dict[str, Any]] = []
        self.status_messages: list[dict[str, Any]] = []
        self.ui_applied_frames: list[dict[str, Any]] = []

    def set_phase(self, phase: str) -> None:
        with self.lock:
            self.phase = phase

    def add_analyze(
        self,
        phase: str,
        frame: np.ndarray,
        frame_index: int,
        fps_arg: Any,
        fps_effective: Any,
        want_processed: bool,
        cfg: DetectionConfig,
        ana: Any,
    ) -> None:
        contiguous = np.ascontiguousarray(frame)
        with self.lock:
            self.analyze.append(
                {
                    "seq": len(self.analyze),
                    "phase": phase,
                    "frame_index": int(frame_index),
                    "fps_arg": fps_arg,
                    "fps_effective": fps_effective,
                    "want_processed": bool(want_processed),
                    "cfg": asdict(cfg),
                    "summary": summarize_analysis(ana),
                    "frame_sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
                    "frame": contiguous.copy(),
                }
            )

    def add_apply_config(self, phase: str, cfg: DetectionConfig, bg: Any) -> None:
        with self.lock:
            self.apply_config_events.append(
                {
                    "phase": phase,
                    "timestamp": time.time(),
                    "cfg": asdict(cfg),
                    "bg": _copy_background(bg) if bg is not None else None,
                }
            )

    def add_background(self, phase: str, bg: Any) -> None:
        with self.lock:
            self.background_events.append(
                {
                    "phase": phase,
                    "timestamp": time.time(),
                    "bg": _copy_background(bg),
                    "bg_info": bg.info(),
                }
            )

    def add_source(self, event: str, label: str, inner: Any) -> None:
        with self.lock:
            self.source_events.append(
                {
                    "event": event,
                    "label": label,
                    "timestamp": time.time(),
                    "inner_opened": getattr(inner, "_opened", None),
                    "camera_is_none": (
                        getattr(inner, "_camera", None) is None
                        if hasattr(inner, "_camera")
                        else None
                    ),
                }
            )

    def add_status(self, message: Any) -> None:
        with self.lock:
            self.status_messages.append(
                {
                    "phase": self.phase,
                    "timestamp": time.time(),
                    "message": message,
                }
            )

    def add_ui_frame(self, frame: Any) -> None:
        with self.lock:
            self.ui_applied_frames.append(
                {
                    "phase": self.phase,
                    "frame_index": (
                        frame.analysis.frame_index if frame is not None else None
                    ),
                    "valid": (
                        bool(frame.analysis.valid) if frame is not None else None
                    ),
                    "invalid_reason": (
                        frame.analysis.invalid_reason if frame is not None else None
                    ),
                    "has_target": (
                        frame.analysis.target is not None
                        if frame is not None
                        else None
                    ),
                }
            )

    def records(self, phase: str) -> list[dict[str, Any]]:
        with self.lock:
            return [r for r in self.analyze if r["phase"] == phase]

    def clear_frames(self) -> None:
        with self.lock:
            for rec in self.analyze:
                rec["frame"] = None


def _copy_background(bg: Any) -> Any:
    if bg is None:
        return None
    return replace(
        bg,
        image=bg.image.copy(),
        as_float=bg.as_float.copy(),
        inv_headroom=bg.inv_headroom.copy(),
        supported=bg.supported.copy(),
    )


REC = Recorder()
_orig_analyze = DetectorPipeline.analyze
_orig_apply_config = DetectorPipeline.apply_config
_orig_adopt_background = DetectorPipeline.adopt_background


def _patched_analyze(
    self: DetectorPipeline,
    frame: np.ndarray,
    frame_index: int,
    fps: Any = None,
    *,
    want_processed: bool = False,
) -> Any:
    cfg = self.config
    effective = None if REC.force_fps_none else fps
    ana = _orig_analyze(
        self, frame, frame_index, fps=effective, want_processed=want_processed
    )
    REC.add_analyze(
        REC.phase, frame, frame_index, fps, effective, want_processed, cfg, ana
    )
    return ana


def _patched_apply_config(
    self: DetectorPipeline, cfg: DetectionConfig, frames: Any = None
) -> Any:
    result = _orig_apply_config(self, cfg, frames)
    REC.add_apply_config(REC.phase, cfg, self.background)
    return result


def _patched_adopt_background(self: DetectorPipeline, background: Any) -> Any:
    result = _orig_adopt_background(self, background)
    REC.add_background(REC.phase, background)
    return result


DetectorPipeline.analyze = _patched_analyze
DetectorPipeline.apply_config = _patched_apply_config
DetectorPipeline.adopt_background = _patched_adopt_background

_orig_set_status = TrackerWorker._set_status


def _patched_set_status(self: TrackerWorker, **changes: Any) -> Any:
    status = _orig_set_status(self, **changes)
    REC.add_status(getattr(status, "message", None))
    return status


TrackerWorker._set_status = _patched_set_status

_orig_apply_frame = MosquitoMonitorWindow._apply_frame


def _patched_apply_frame(
    self: MosquitoMonitorWindow, frame: Any, status: Any
) -> Any:
    REC.add_ui_frame(frame)
    return _orig_apply_frame(self, frame, status)


MosquitoMonitorWindow._apply_frame = _patched_apply_frame


class TrackedSource:
    """USB 来源包装：只记录 open/close 与句柄状态，其余完全委托产品实现。"""

    def __init__(self, inner: Any, label: str) -> None:
        self._inner = inner
        self._label = label

    def open(self) -> None:
        self._inner.open()
        REC.add_source("open", self._label, self._inner)

    def close(self) -> None:
        self._inner.close()
        REC.add_source("close", self._label, self._inner)

    def read(self) -> np.ndarray | None:
        return self._inner.read()

    def exposure_ms(self) -> float | None:
        return self._inner.exposure_ms()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class WindowedSimSource:
    """sim 来源适配器：按权威帧窗口只读解码原 AVI，不重编码、不落盘。

    对外暴露 FrameSource 契约（open/read/close/exposure_ms），worker 与界面
    走与本地视频回放完全相同的装配路径；帧号从 BG_START 起连续推进。
    """

    def __init__(self, spec: CameraSourceSpec) -> None:
        self._spec = spec
        self._opened = False
        self._gen: Any = None
        self._count = 0
        self._max = BG_FRAMES + (WINDOW_END - WINDOW_START)
        self._info: Any = None

    def open(self) -> None:
        self._info = auth.probe_stream(str(VIDEO))
        self._gen = auth.iter_window_frames(
            str(VIDEO), BG_START, WINDOW_END, stream_info=self._info
        )
        self._count = 0
        self._opened = True
        REC.add_source("open", "sim:authoritative-window", self)

    def read(self) -> np.ndarray | None:
        if self._count >= self._max or self._gen is None:
            return None
        try:
            _index, frame = next(self._gen)
        except StopIteration:
            return None
        self._count += 1
        return frame

    def close(self) -> None:
        gen = self._gen
        self._gen = None
        if gen is not None:
            try:
                gen.close()
            except Exception:
                pass
        self._opened = False
        REC.add_source("close", "sim:authoritative-window", self)

    def exposure_ms(self) -> float | None:
        return 20.0

    @property
    def yielded(self) -> int:
        return self._count


def usb_factory(spec: CameraSourceSpec) -> Any:
    if spec.normalized_kind() != "usb":
        raise ValueError(f"UVC 阶段仅接受 usb 来源，收到 {spec.kind!r}")
    inner: RealCameraSource = open_source(spec)
    return TrackedSource(inner, f"usb:{spec.target}")


def sim_factory(spec: CameraSourceSpec) -> Any:
    if spec.normalized_kind() != "sim":
        raise ValueError(f"正样本阶段仅接受 sim 来源，收到 {spec.kind!r}")
    return WindowedSimSource(spec)


def stop_timer(window: MosquitoMonitorWindow) -> None:
    timer = getattr(window, "_timer", None)
    if timer is not None:
        timer.stop()


def pump(
    app: QApplication,
    window: MosquitoMonitorWindow,
    condition: Any,
    timeout: float,
    description: str,
    *,
    on_tick: Any = None,
) -> bool:
    started = time.time()
    while time.time() - started < timeout:
        app.processEvents()
        window.refresh_from_worker()
        if on_tick is not None:
            on_tick()
        if condition():
            return True
        time.sleep(0.02)
    logger.warning("等待超时: {} ({}s)", description, timeout)
    return False


def screenshot(window: Any, name: str, title: str, *, panel: bool = False) -> None:
    target = SHOTS / name
    pixmap = window.panel.grab() if panel else window.grab()
    ok = bool(pixmap.save(str(target)))
    SCREENSHOTS.append(
        {
            "file": str(target.relative_to(OUT)).replace("\\", "/"),
            "title": title,
            "ok": ok,
            "bytes": target.stat().st_size if target.is_file() else 0,
        }
    )


def status_dict(status: Any, worker: TrackerWorker) -> dict[str, Any]:
    return {
        "state": status.state,
        "message": status.message,
        "source": status.source,
        "background_frames": status.background_frames,
        "background_target": status.background_target,
        "background_builds": status.background_builds,
        "frames_processed": status.frames_processed,
        "detected_frames": status.detected_frames,
        "confirmed_frames": status.confirmed_frames,
        "observations": status.observations,
        "confirmed_targets": status.confirmed_targets,
        "exposure_ms": status.exposure_ms,
        "fps": status.fps,
        "generation": status.generation,
        "pending_preview": worker.preview_pending(),
    }


def snapshot_ui(
    app: QApplication,
    window: MosquitoMonitorWindow,
    worker: TrackerWorker,
    phase: str,
    *,
    refresh: bool = True,
) -> dict[str, Any]:
    app.processEvents()
    if refresh:
        window.refresh_from_worker()
    status = worker.status()
    shown = window._last_shown_frame
    latest = worker.latest()
    ui = {
        "status_value": window.status_value.text(),
        "status_message": window.status_message.text(),
        "hint": window.hint_label.text(),
        "detected_frames": window.detected_frames_value.text(),
        "confirmed_frames": window.confirmed_frames_value.text(),
        "frame_index": window.frame_index_value.text(),
        "bg": window.bg_value.text(),
        "target": window.target_value.text(),
        "target_state": window.target_state.text(),
        "panel_has_frame": bool(window.panel.has_frame),
        "panel_sequence": (
            window.panel._frame.sequence if window.panel._frame is not None else None
        ),
        "detection_pending": bool(window.detection_pending_label.isVisible()),
    }
    shown_summary = None if shown is None else summarize_analysis(shown.analysis)
    panel_summary = None
    if window.panel._frame is not None:
        panel_summary = summarize_analysis(window.panel._frame.analysis)
    checks = {
        "state_label": ui["status_value"] == _state_text(status.state),
        "status_message": ui["status_message"] == window._status_message_text(status),
        "detected_frames_counter": ui["detected_frames"] == str(status.detected_frames),
        "confirmed_frames_counter": ui["confirmed_frames"] == str(status.confirmed_frames),
        "frame_index": (
            ui["frame_index"] == str(shown.analysis.frame_index)
            if shown is not None
            else ui["frame_index"] == "--"
        ),
        "panel_shows_same_frame": (
            bool(window.panel.has_frame)
            and window.panel._frame is not None
            and shown is not None
            and window.panel._frame.sequence == shown.sequence
            and panel_summary == shown_summary
        ),
    }
    if shown is not None:
        target = shown.analysis.target
        if target is None:
            checks["target_label"] = ui["target"] == "--"
        else:
            checks["target_label"] = (
                ui["target"].startswith(f"#{target.track_id}")
                and f"({target.cx:.1f}, {target.cy:.1f})" in ui["target"]
            )
    return {
        "phase": phase,
        "status": status_dict(status, worker),
        "ui": ui,
        "shown": shown_summary,
        "latest": None if latest is None else summarize_analysis(latest.analysis),
        "shown_equals_latest": (
            shown is not None
            and latest is not None
            and shown.sequence == latest.sequence
        ),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def phase_totals(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "frames": len(records),
        "valid_frames": sum(1 for r in records if r["summary"]["valid"]),
        "invalid_frames": sum(1 for r in records if not r["summary"]["valid"]),
        "total_detections": sum(r["summary"]["n_det"] for r in records),
        "frames_with_detection": sum(1 for r in records if r["summary"]["n_det"] > 0),
        "total_confirmations": sum(r["summary"]["n_confirmed"] for r in records),
        "frames_with_confirmed": sum(
            1 for r in records if r["summary"]["n_confirmed"] > 0
        ),
        "frames_with_target": sum(
            1 for r in records if r["summary"]["target"] is not None
        ),
        "target_frame_indices": [
            r["frame_index"] for r in records if r["summary"]["target"] is not None
        ],
    }


def pairing_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """按独立帧序号统计界面应用帧与识别结果的配对情况。

    界面每拍都可能重复应用同一帧，所以配对率按去重后的帧序号算，重复应用单列。
    占位文案只允许出现在还没有任何可配对结果的启动阶段：``placeholder`` 里的
    帧序号不得晚于该阶段首个已配对帧。
    """
    order: list[int] = []
    by_index: dict[int, dict[str, Any]] = {}
    for row in rows:
        index = row["frame_index"]
        if index is None or index in by_index:
            continue
        order.append(index)
        by_index[index] = row
    paired = [i for i in order if by_index[i]["valid"]]
    placeholder = [
        i
        for i in order
        if not by_index[i]["valid"]
        and by_index[i]["invalid_reason"] == PLACEHOLDER_REASON
    ]
    first_paired = paired[0] if paired else None
    late_placeholder = [
        i for i in placeholder if first_paired is not None and i > first_paired
    ]
    last = by_index[order[-1]] if order else None
    return {
        "unique_frames": len(order),
        "repeated_applications": len(rows) - len(order),
        "paired_frames": len(paired),
        "paired_ratio": round(len(paired) / len(order), 4) if order else 0.0,
        "placeholder_frames": len(placeholder),
        "placeholder_ratio": round(len(placeholder) / len(order), 4) if order else 0.0,
        "placeholder_after_first_paired": len(late_placeholder),
        "frames_with_target": sum(1 for i in order if by_index[i]["has_target"]),
        "last_frame_index": order[-1] if order else None,
        "last_frame_paired": None if last is None else bool(last["valid"]),
        "last_frame_has_target": None if last is None else bool(last["has_target"]),
    }


def recompute_phase(
    phase: str, bg: Any, records: list[dict[str, Any]]
) -> dict[str, Any]:
    if not records:
        return {"phase": phase, "n_frames": 0, "n_mismatch": 0, "mismatches": []}
    cfg_dict = records[0]["cfg"]
    cfg = DetectionConfig(**cfg_dict)
    pipeline = DetectorPipeline(cfg)
    pipeline.adopt_background(bg)
    mismatches: list[dict[str, Any]] = []
    for rec in records:
        ana = _orig_analyze(
            pipeline,
            rec["frame"],
            rec["frame_index"],
            fps=rec["fps_effective"],
            want_processed=rec["want_processed"],
        )
        fresh = summarize_analysis(ana)
        if fresh != rec["summary"]:
            mismatches.append(
                {
                    "frame_index": rec["frame_index"],
                    "recorded": rec["summary"],
                    "recomputed": fresh,
                }
            )
    return {
        "phase": phase,
        "n_frames": len(records),
        "n_mismatch": len(mismatches),
        "mismatches": mismatches[:5],
        "cfg_thr": cfg.thr,
        "background_n_frames": bg.n_frames,
    }


def background_for(phase: str, *, adopt_phase: str | None = None) -> Any:
    for event in reversed(REC.apply_config_events):
        if event["phase"] == phase and event["bg"] is not None:
            return event["bg"]
    wanted = adopt_phase or phase
    for event in reversed(REC.background_events):
        if event["phase"] == wanted and event["bg"] is not None:
            return event["bg"]
    raise RuntimeError(f"未找到阶段 {phase} 的背景对象")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    SHOTS.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    logger.add(OUT / "run.log", level="DEBUG", encoding="utf-8", enqueue=False)

    checks: dict[str, bool] = {}
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    base_cfg = DetectionConfig()
    dump_json("config.json", asdict(base_cfg))

    # ---------------------------------------------------------------- 设备枚举
    enum_window = MosquitoMonitorWindow(worker=TrackerWorker(base_cfg))
    enum_window.show()
    app.processEvents()
    stop_timer(enum_window)
    t0 = time.time()
    entries = enumerate_cameras()
    enum_elapsed = time.time() - t0
    devices = dshow_video_devices()
    modes = {name: dshow_video_modes(name) for name, _uid in devices}
    enum_payload = {
        "elapsed_s": round(enum_elapsed, 3),
        "entries": [
            {
                "uid": e.uid,
                "kind": e.kind,
                "target": e.target,
                "type_label": getattr(e, "type_label", None),
            }
            for e in entries
        ],
        "dshow_devices": [{"name": name, "uid": uid} for name, uid in devices],
        "dshow_modes": modes,
        "note": "枚举在第一次 worker.connect 之前完成；枚举结束后才连接 UVC。",
    }
    dump_json("device_enumeration.json", enum_payload)
    checks["device_enumeration"] = any(
        e.target == UVC_TARGET and e.kind == "usb" for e in entries
    )

    enum_window.set_camera_entries(entries)
    for row in range(enum_window.camera_table.rowCount()):
        if entries[row].target == UVC_TARGET:
            enum_window.camera_table.selectRow(row)
            break
    enum_window.target_edit.setText(UVC_TARGET)
    enum_window.refresh_from_worker()
    screenshot(enum_window, "01_device_enumeration.png", "设备枚举结果（索引 1 已选中）")
    enum_window.hide()

    # ---------------------------------------------------------------- UVC 真机
    REC.set_phase("uvc_background")
    uvc_worker = TrackerWorker(base_cfg, source_factory=usb_factory)
    uvc_worker.configure_recording(False)
    uvc_window = MosquitoMonitorWindow(worker=uvc_worker)
    uvc_window.show()
    app.processEvents()
    stop_timer(uvc_window)
    uvc_worker.connect(CameraSourceSpec(kind="usb", target=UVC_TARGET))
    started = time.time()
    uvc_running = pump(
        app,
        uvc_window,
        lambda: uvc_worker.status().state == "running",
        420.0,
        "UVC 冻结背景建立完成",
    )
    uvc_connect_s = round(time.time() - started, 3)
    status_at_running = status_dict(uvc_worker.status(), uvc_worker)

    REC.set_phase("uvc_negative")
    started = time.time()
    uvc_enough = pump(
        app,
        uvc_window,
        lambda: uvc_worker.status().frames_processed >= N_NEGATIVE,
        420.0,
        "UVC 负对照评估帧",
    )
    uvc_eval_s = round(time.time() - started, 3)
    negative_records = REC.records("uvc_negative")
    negative_totals = phase_totals(negative_records)
    negative_totals.update(
        {
            "connect_wait_s": uvc_connect_s,
            "eval_wait_s": uvc_eval_s,
            "status_at_running": status_at_running,
            "real_reached_running": uvc_running,
            "eval_frames_reached": uvc_enough,
            "frame_sha256": [r["frame_sha256"] for r in negative_records],
            "frame_stats": [
                _frame_stats(r["frame"]) for r in negative_records[:10]
            ],
            "cfg_thr": negative_records[0]["cfg"]["thr"] if negative_records else None,
            "fps_effective": sorted(
                {str(r["fps_effective"]) for r in negative_records}
            ),
        }
    )
    dump_json("uvc_negative_control.json", negative_totals)
    checks["uvc_negative_zero"] = (
        uvc_running
        and uvc_enough
        and negative_totals["invalid_frames"] == 0
        and negative_totals["total_detections"] == 0
        and negative_totals["total_confirmations"] == 0
        and negative_totals["frames_with_target"] == 0
    )

    uvc_consistency = snapshot_ui(app, uvc_window, uvc_worker, "uvc_negative")
    dump_json("gui_consistency_uvc.json", uvc_consistency)
    checks["uvc_gui_consistency"] = uvc_consistency["all_checks_pass"]
    screenshot(uvc_window, "02_uvc_negative_running.png", "UVC 负对照：运行中且无目标")
    screenshot(
        uvc_window, "02b_uvc_panel.png", "UVC 观察井原始画面", panel=True
    )
    if negative_records:
        sample = negative_records[0]["frame"]
        cv2.imwrite(str(FRAMES / "uvc_sample.png"), sample)

    # ---------------------------------------------------------------- 参数链路
    bg_before = uvc_worker.status().background_builds
    thr_before = float(uvc_worker.config.thr)
    uvc_window.thr_spin.setValue(THR_NEW)
    uvc_window.refresh_from_worker()
    pending_before = bool(uvc_window.detection_pending_label.isVisible())
    signature_diff = (
        uvc_window._detection_signature()
        != uvc_window._detection_applied_signature
    )
    screenshot(uvc_window, "03_uvc_params_pending.png", "参数已改但未应用（待生效标记）")
    REC.set_phase("param_changed")
    uvc_window.apply_detection_params()
    hint_after_apply = uvc_window.hint_label.text()

    def _applied(phase: str, thr: float) -> bool:
        return any(
            r["phase"] == phase and abs(r["cfg"]["thr"] - thr) < 1e-9
            for r in REC.analyze
        )

    def _message_seen(phase: str) -> bool:
        return any(
            e["phase"] == phase and e["message"] == "检测参数已应用，背景已保留"
            for e in REC.status_messages
        )

    applied_new = pump(
        app,
        uvc_window,
        lambda: _applied("param_changed", THR_NEW)
        and _message_seen("param_changed"),
        120.0,
        "新阈值参数生效",
    )
    bg_after_new = uvc_worker.status().background_builds
    pending_after = bool(uvc_window.detection_pending_label.isVisible())
    new_cfg_events = [
        e for e in REC.apply_config_events if e["phase"] == "param_changed"
    ]
    screenshot(uvc_window, "04_uvc_params_applied.png", "参数已应用：背景保留，待生效标记隐藏")

    pump(
        app,
        uvc_window,
        lambda: len(REC.records("param_changed")) >= N_PARAM_FRAMES,
        120.0,
        "改参数后的分析帧",
    )
    # 恢复默认阈值
    REC.set_phase("restored")
    uvc_window.thr_spin.setValue(thr_before)
    uvc_window.apply_detection_params()
    restored = pump(
        app,
        uvc_window,
        lambda: _applied("restored", thr_before)
        and _message_seen("restored"),
        120.0,
        "阈值恢复默认",
    )
    pump(
        app,
        uvc_window,
        lambda: len(REC.records("restored")) >= N_PARAM_FRAMES,
        120.0,
        "恢复后的分析帧",
    )
    bg_after_restore = uvc_worker.status().background_builds
    param_payload = {
        "thr_before": thr_before,
        "thr_new": THR_NEW,
        "thr_after_restore": uvc_worker.config.thr,
        "pending_visible_before_apply": pending_before,
        "signature_diff_before_apply": signature_diff,
        "hint_after_apply": hint_after_apply,
        "status_message_after_apply": uvc_worker.status().message,
        "status_message_observed": {
            "param_changed": _message_seen("param_changed"),
            "restored": _message_seen("restored"),
        },
        "status_messages_by_phase": [
            {
                "phase": e["phase"],
                "message": e["message"],
            }
            for e in REC.status_messages
            if e["phase"] in ("param_changed", "restored")
        ][:20],
        "applied_new_observed": applied_new,
        "background_builds_before": bg_before,
        "background_builds_after_new": bg_after_new,
        "background_builds_after_restore": bg_after_restore,
        "pending_visible_after_apply": pending_after,
        "apply_config_events": [
            {
                "phase": e["phase"],
                "thr": e["cfg"]["thr"],
                "bg_n_frames": None if e["bg"] is None else e["bg"].n_frames,
            }
            for e in REC.apply_config_events
        ],
        "analyze_thr_by_phase": {
            phase: sorted(
                {str(r["cfg"]["thr"]) for r in REC.records(phase)}
            )
            for phase in ("uvc_negative", "param_changed", "restored")
        },
        "analyze_thr_sequence_by_phase": {
            phase: [r["cfg"]["thr"] for r in REC.records(phase)]
            for phase in ("uvc_negative", "param_changed", "restored")
        },
        "analyze_counts_by_phase": {
            phase: len(REC.records(phase))
            for phase in ("uvc_negative", "param_changed", "restored")
        },
        "restored_observed": restored,
    }
    def _transition_ok(sequence: list[float], old: float, new: float) -> bool:
        """允许切换前最后一帧在途旧配置；新配置一旦出现后不得再回退。"""
        seen_new = False
        new_count = 0
        for value in sequence:
            if abs(value - new) < 1e-9:
                seen_new = True
                new_count += 1
            elif seen_new and abs(value - old) < 1e-9:
                return False
        return seen_new and new_count >= 2

    dump_json("param_chain.json", param_payload)
    checks["param_chain"] = (
        pending_before
        and signature_diff
        and hint_after_apply == "检测参数已应用，背景已保留"
        and _message_seen("param_changed")
        and _message_seen("restored")
        and applied_new
        and restored
        and bg_after_new == bg_before
        and bg_after_restore == bg_before
        and not pending_after
        and any(abs(e["cfg"]["thr"] - THR_NEW) < 1e-9 for e in new_cfg_events)
        and any(
            abs(e["cfg"]["thr"] - thr_before) < 1e-9
            for e in REC.apply_config_events
            if e["phase"] == "restored"
        )
        and _transition_ok(
            param_payload["analyze_thr_sequence_by_phase"]["param_changed"],
            thr_before,
            THR_NEW,
        )
        and _transition_ok(
            param_payload["analyze_thr_sequence_by_phase"]["restored"],
            THR_NEW,
            thr_before,
        )
    )

    # ---------------------------------------------------------------- UVC 离线复算
    uvc_recompute = [
        recompute_phase(
            "uvc_negative",
            background_for("uvc_negative", adopt_phase="uvc_background"),
            negative_records,
        ),
        recompute_phase(
            "param_changed",
            background_for("param_changed"),
            REC.records("param_changed"),
        ),
        recompute_phase(
            "restored", background_for("restored"), REC.records("restored")
        ),
    ]
    dump_json("recompute_uvc.json", uvc_recompute)
    checks["uvc_recompute"] = all(x["n_mismatch"] == 0 for x in uvc_recompute)
    REC.clear_frames()
    gc.collect()

    uvc_worker.shutdown(timeout=8.0)
    uvc_window.hide()

    # ---------------------------------------------------------------- 权威 AVI 正样本
    REC.set_phase("avi_background")
    avi_worker = TrackerWorker(
        base_cfg, source_factory=sim_factory, frame_index_offset=SIM_OFFSET
    )
    avi_worker.configure_recording(False)
    avi_window = MosquitoMonitorWindow(worker=avi_worker)
    avi_window.show()
    app.processEvents()
    stop_timer(avi_window)
    avi_worker.connect(CameraSourceSpec(kind="sim", target=str(VIDEO)))
    started = time.time()
    avi_running = pump(
        app,
        avi_window,
        lambda: avi_worker.status().state == "running",
        420.0,
        "AVI 冻结背景建立完成",
    )
    avi_connect_s = round(time.time() - started, 3)
    REC.set_phase("avi_eval")
    started = time.time()
    avi_target_snapshot: dict[str, Any] = {}
    avi_target_shot = {"done": False}

    def capture_avi_target() -> None:
        """在首个已配对显示且含目标的帧上抓图，证明画面与识别结果同帧。"""
        if avi_target_shot["done"]:
            return
        shown = avi_window._last_shown_frame
        if shown is None or shown.analysis.target is None:
            return
        snap = snapshot_ui(
            app, avi_window, avi_worker, "avi_eval_target", refresh=False
        )
        if not snap["all_checks_pass"]:
            return
        target = shown.analysis.target
        avi_target_snapshot.update(snap)
        screenshot(
            avi_window,
            "05_avi_positive_target.png",
            f"权威 AVI 正样本：目标 #{target.track_id} 已确认（帧 {shown.analysis.frame_index}）",
        )
        screenshot(
            avi_window,
            "05b_avi_panel.png",
            "AVI 观察井原始画面（目标帧）",
            panel=True,
        )
        dump_json("gui_consistency_avi_target.json", snap)
        avi_target_shot["done"] = True

    avi_enough = pump(
        app,
        avi_window,
        lambda: avi_worker.status().frames_processed
        >= (WINDOW_END - WINDOW_START),
        600.0,
        "AVI 评估帧完成",
        on_tick=capture_avi_target,
    )
    avi_eval_s = round(time.time() - started, 3)
    avi_records = REC.records("avi_eval")
    avi_totals = phase_totals(avi_records)
    avi_totals.update(
        {
            "video": str(VIDEO),
            "window": [WINDOW_START, WINDOW_END],
            "bg_start": BG_START,
            "bg_frames": BG_FRAMES,
            "connect_wait_s": avi_connect_s,
            "eval_wait_s": avi_eval_s,
            "real_reached_running": avi_running,
            "eval_frames_reached": avi_enough,
            "source_frame_index_offset": SIM_OFFSET,
            "fps_effective": sorted({str(r["fps_effective"]) for r in avi_records}),
            "note": "sim 来源只读解码权威 AVI 窗口，无重编码；为与历史基线同口径，analyze 的 fps 置为 None。",
        }
    )
    dump_json("avi_positive.json", avi_totals)
    checks["avi_positive_baseline"] = (
        avi_running
        and avi_enough
        and avi_totals["total_detections"] == 255
        and avi_totals["total_confirmations"] == 255
        and avi_totals["frames_with_target"] == 253
    )

    avi_consistency = snapshot_ui(app, avi_window, avi_worker, "avi_eval")
    dump_json("gui_consistency_avi.json", avi_consistency)
    checks["avi_gui_consistency"] = avi_consistency["all_checks_pass"]
    checks["avi_target_screenshot"] = (
        avi_target_shot["done"]
        and bool(avi_target_snapshot)
        and avi_target_snapshot.get("all_checks_pass") is True
        and (SHOTS / "05_avi_positive_target.png").is_file()
    )
    if not avi_target_shot["done"]:
        screenshot(
            avi_window,
            "05_avi_positive_target.png",
            "权威 AVI 正样本：评估结束帧",
        )
        screenshot(avi_window, "05b_avi_panel.png", "AVI 观察井原始画面", panel=True)
    if avi_records:
        cv2.imwrite(
            str(FRAMES / "avi_sample.png"),
            avi_records[min(31, len(avi_records) - 1)]["frame"],
        )

    avi_recompute = [
        recompute_phase(
            "avi_eval",
            background_for("avi_eval", adopt_phase="avi_background"),
            avi_records,
        )
    ]
    dump_json("recompute_avi.json", avi_recompute)
    checks["avi_recompute"] = all(x["n_mismatch"] == 0 for x in avi_recompute)
    REC.clear_frames()
    gc.collect()

    avi_worker.shutdown(timeout=8.0)
    avi_window.hide()

    # ---------------------------------------------------------------- 设备句柄
    last_usb = [e for e in REC.source_events if e["label"].startswith("usb:")]
    last_sim = [e for e in REC.source_events if e["label"].startswith("sim:")]
    lifecycle = {
        "events": REC.source_events,
        "usb_open_count": sum(1 for e in last_usb if e["event"] == "open"),
        "usb_close_count": sum(1 for e in last_usb if e["event"] == "close"),
        "usb_final_opened": last_usb[-1]["inner_opened"] if last_usb else None,
        "usb_final_camera_is_none": (
            last_usb[-1]["camera_is_none"] if last_usb else None
        ),
        "sim_open_count": sum(1 for e in last_sim if e["event"] == "open"),
        "sim_close_count": sum(1 for e in last_sim if e["event"] == "close"),
        "sim_final_opened": last_sim[-1]["inner_opened"] if last_sim else None,
    }
    dump_json("device_lifecycle.json", lifecycle)
    checks["device_lifecycle"] = (
        lifecycle["usb_open_count"] == 1
        and lifecycle["usb_close_count"] == 1
        and lifecycle["usb_final_opened"] is False
        and lifecycle["usb_final_camera_is_none"] is True
        and lifecycle["sim_open_count"] == 1
        and lifecycle["sim_close_count"] == 1
        and lifecycle["sim_final_opened"] is False
    )

    ui_applied = REC.ui_applied_frames
    observation = {
        "note": (
            "画面与同帧识别结果配对后交付界面；配对率按独立帧序号统计，重复应用单列。"
            "占位文案只应出现在还没有任何可配对结果的启动阶段。"
        ),
        "applied_frames_total": len(ui_applied),
        "by_phase": {
            phase: {
                "applied": len(rows),
                "analyzed": sum(1 for r in rows if r["valid"]),
                "placeholder": sum(1 for r in rows if not r["valid"]),
                "with_target": sum(1 for r in rows if r["has_target"]),
                "sample": rows[:3],
            }
            for phase in ("uvc_negative", "param_changed", "restored", "avi_eval")
            for rows in [[r for r in ui_applied if r["phase"] == phase]]
        },
        "pairing": {
            phase: pairing_stats([r for r in ui_applied if r["phase"] == phase])
            for phase in (
                "uvc_background",
                "uvc_negative",
                "param_changed",
                "restored",
                "avi_background",
                "avi_eval",
            )
        },
    }
    dump_json("ui_frame_applied.json", observation)
    uvc_pair = observation["pairing"]["uvc_negative"]
    checks["uvc_ui_pairing"] = (
        uvc_pair["unique_frames"] >= 40
        and uvc_pair["paired_ratio"] >= 0.9
        and uvc_pair["placeholder_after_first_paired"] == 0
    )
    avi_pair = observation["pairing"]["avi_eval"]
    checks["avi_ui_pairing"] = (
        avi_pair["unique_frames"] >= 250
        and avi_pair["paired_ratio"] >= 0.9
        and avi_pair["placeholder_after_first_paired"] == 0
        and avi_pair["frames_with_target"] >= 200
        and avi_pair["last_frame_paired"] is True
    )

    dump_json("screenshots.json", SCREENSHOTS)
    checks["screenshots"] = bool(SCREENSHOTS) and all(s["ok"] for s in SCREENSHOTS)
    dump_json(
        "checks.json",
        {
            "checks": checks,
            "observation_file": "ui_frame_applied.json",
            "fps_policy": "猴补记录时把 worker 的实测 fps 置为 None，与历史基线 analyze(frame,index) 同口径",
            "baseline": {
                "uvc": {
                    "eval_frames": 60,
                    "detections": 0,
                    "confirmations": 0,
                    "target_frames": 0,
                    "source": "data/debug/uvc_steady_fix_20261219/uvc_after_final.json",
                },
                "avi": {
                    "eval_frames": 316,
                    "detections": 255,
                    "confirmations": 255,
                    "target_frames": 253,
                    "source": "data/debug/uvc_steady_fix_20261219/avi_after_gate2.json",
                },
            },
        },
    )
    exit_code = 0 if all(checks.values()) else 1
    dump_json(
        "result.json",
        {
            "exit_code": exit_code,
            "checks": checks,
            "failed": [k for k, v in checks.items() if not v],
        },
    )
    print(json.dumps({"exit_code": exit_code, "checks": checks}, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    try:
        code = main()
    except BaseException as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        dump_json(
            "fatal.json",
            {"error": repr(exc), "traceback": traceback.format_exc()},
        )
        logger.exception("验证脚本异常退出")
        print(f"FATAL: {exc!r}")
        raise
    raise SystemExit(code)
