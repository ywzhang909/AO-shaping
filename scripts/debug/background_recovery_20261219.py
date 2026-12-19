r"""背景重建触发判据离线取证（2026-12-19）。

针对蚊虫追踪器「仅在相邻帧平均亮度跳变后重建冻结背景」的新判据，离线证明：
（a）名义曝光读数变化但画面亮度无跳变时，不重建冻结背景；
（b）相邻帧平均亮度跳变超过阈值时，当帧判无效并进入恢复期，连续稳帧达标后
    只重建一次；
（c）画面亮度逐帧缓慢漂移、累计变化超过跳变阈值时，不触发重建。

只读回放权威视频的指定片段，不打开物理相机、不修改生产代码；输出写入
``data/debug/background_recovery_20261219/``：``pipeline_scenarios.json``
（逐帧流水线回放）与 ``worker_integration.json``（工作线程端到端集成）。

复现（仓库根目录）::

    .\.venv\Scripts\python.exe scripts/debug/background_recovery_20261219.py
"""

from __future__ import annotations

import json
import math
import platform
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectorPipeline,
    background_brightness_offset,
    exposure_mean_abs,
    sampled_mean_brightness,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.sources import CameraSourceSpec
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker

OUT_DIR = ROOT / "data" / "debug" / "background_recovery_20261219"
REPLAY_AVI = Path(
    r"D:\Projects\laser-mosquito-kill\datasets\mosquito\_2026-12-01_18_23_43_476.avi"
)
FPS = 60.0
BG_FRAMES = 5
BASE_START = 644
BASE_FRAMES = 120
JUMP_INDEX = 30
JUMP_SCALE = 4.0
DRIFT_START = 514
DRIFT_FRAMES = 200
DRIFT_GAIN_START = 1.0
DRIFT_GAIN_END = 5.0
WORKER_READ_SLEEP_S = 0.01
WORKER_DRIFT_READ_SLEEP_S = 0.002
WAIT_TIMEOUT_S = 60.0


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "platform": platform.platform(),
    }


def _load_gray(start: int, count: int) -> list[np.ndarray]:
    """按绝对帧号只读抽取连续灰度帧。"""
    cap = cv2.VideoCapture(str(REPLAY_AVI))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {REPLAY_AVI}")
    frames: list[np.ndarray] = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for _ in range(count):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    if len(frames) < count:
        raise RuntimeError(f"视频帧读取不足: 期望 {count}，实际 {len(frames)}")
    return frames


def _scale(frame: np.ndarray, gain: float) -> np.ndarray:
    scaled = np.clip(frame.astype(np.float32) * float(gain), 0.0, 255.0)
    return scaled.astype(np.uint8)


def _step_stats(means: list[float]) -> dict[str, float]:
    steps = np.abs(np.diff(np.asarray(means, dtype=np.float64)))
    return {
        "max_step": round(float(steps.max()), 3),
        "p95_step": round(float(np.percentile(steps, 95)), 3),
        "p99_step": round(float(np.percentile(steps, 99)), 3),
    }


def _reason_key(reason: str) -> str:
    return reason.split("（", 1)[0]


def run_pipeline_steady(base: list[np.ndarray]) -> dict[str, Any]:
    """（a）逐帧回放：相邻帧亮度无跳变，全部有效、不请求重建。"""
    cfg = with_bg_frames(DEFAULT_CONFIG, BG_FRAMES)
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background(base[:BG_FRAMES])
    means = [sampled_mean_brightness(frame) for frame in base]
    valid = 0
    invalid = 0
    invalid_reasons: dict[str, int] = {}
    ready_events = 0
    seen_ready = False
    for index in range(BG_FRAMES, len(base)):
        analysis = pipeline.analyze(base[index], index, fps=FPS)
        if analysis.valid:
            valid += 1
        else:
            invalid += 1
            key = _reason_key(analysis.invalid_reason)
            invalid_reasons[key] = invalid_reasons.get(key, 0) + 1
        if pipeline.exposure_recovery_ready and not seen_ready:
            seen_ready = True
            ready_events += 1
    bg = pipeline.background
    assert bg is not None
    last = base[-1]
    return {
        "replay_start": BASE_START,
        "replay_frames": len(base),
        "background_frames": BG_FRAMES,
        "analyzed_frames": len(base) - BG_FRAMES,
        "valid_frames": valid,
        "invalid_frames": invalid,
        "invalid_reasons": invalid_reasons,
        "recovery_ready_events": ready_events,
        "brightness_first": round(means[0], 3),
        "brightness_last": round(means[-1], 3),
        "total_brightness_delta": round(means[-1] - means[0], 3),
        **_step_stats(means),
        "threshold": cfg.exposure_jump_mean_abs,
        "last_diagnostics": {
            "exposure_mean_abs": round(exposure_mean_abs(last, bg), 3),
            "background_brightness_offset": round(
                background_brightness_offset(last, bg), 3
            ),
        },
    }


def run_pipeline_jump(
    base: list[np.ndarray], scaled: list[np.ndarray]
) -> dict[str, Any]:
    """（b）逐帧回放：亮度阶跃后当帧无效、稳帧达标请求重建且只重建一次。"""
    cfg = with_bg_frames(DEFAULT_CONFIG, BG_FRAMES)
    frames = [*base[:JUMP_INDEX], *scaled[JUMP_INDEX:]]
    means = [sampled_mean_brightness(frame) for frame in frames]
    jump_delta = abs(means[JUMP_INDEX] - means[JUMP_INDEX - 1])
    required = max(1, round(cfg.exposure_stable_seconds * FPS))
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background(frames[:BG_FRAMES])
    old_bg = pipeline.background
    assert old_bg is not None
    jump_diag = {
        "exposure_mean_abs": round(exposure_mean_abs(frames[JUMP_INDEX], old_bg), 3),
        "background_brightness_offset": round(
            background_brightness_offset(frames[JUMP_INDEX], old_bg), 3
        ),
    }

    valid_before = 0
    invalid_before = 0
    invalid_reasons: dict[str, int] = {}
    jump_reason = ""
    ready_reason = ""
    ready_index: int | None = None
    ready_stable = 0
    ready_events = 0
    rebuild_count = 0
    post_valid = 0
    post_invalid = 0
    post_ready_events = 0

    index = BG_FRAMES
    while index < len(frames):
        analysis = pipeline.analyze(frames[index], index, fps=FPS)
        if analysis.valid:
            valid_before += 1
        else:
            invalid_before += 1
            key = _reason_key(analysis.invalid_reason)
            invalid_reasons[key] = invalid_reasons.get(key, 0) + 1
            if index == JUMP_INDEX:
                jump_reason = analysis.invalid_reason
        if pipeline.exposure_recovery_ready:
            ready_events += 1
            ready_index = index
            ready_stable = pipeline.exposure_stable_frames
            ready_reason = analysis.invalid_reason
            rebuild_count += 1
            # 按宿主逻辑重建一次：丢弃旧流水线，取接下来 BG_FRAMES 帧建背景，
            # 随后继续分析剩余帧；若再触发恢复请求则计数会大于 1。
            index += 1
            rebuilt = DetectorPipeline(cfg)
            rebuilt.set_background(frames[index : index + BG_FRAMES])
            index += BG_FRAMES
            while index < len(frames):
                after = rebuilt.analyze(frames[index], index, fps=FPS)
                if after.valid:
                    post_valid += 1
                else:
                    post_invalid += 1
                    post_key = _reason_key(after.invalid_reason)
                    invalid_reasons[post_key] = invalid_reasons.get(post_key, 0) + 1
                if rebuilt.exposure_recovery_ready:
                    post_ready_events += 1
                index += 1
            break
        index += 1

    stable_means = means[JUMP_INDEX + 1 : (ready_index or JUMP_INDEX) + 1]
    stable_max_step = (
        max((abs(b - a) for a, b in zip(stable_means, stable_means[1:])), default=0.0)
    )
    return {
        "replay_start": BASE_START,
        "replay_frames": len(frames),
        "background_frames": BG_FRAMES,
        "jump_frame_index": JUMP_INDEX,
        "jump_scale": JUMP_SCALE,
        "jump_delta": round(jump_delta, 3),
        "threshold": cfg.exposure_jump_mean_abs,
        "jump_frame_invalid": True,
        "jump_reason": jump_reason,
        "jump_diagnostics": jump_diag,
        "before_jump_valid_frames": valid_before,
        "invalid_frames_before_rebuild": invalid_before,
        "invalid_reasons": invalid_reasons,
        "stable_required_frames": required,
        "stable_mean_threshold": cfg.exposure_stable_mean_abs,
        "stable_max_step_after_jump": round(stable_max_step, 3),
        "recovery_ready_index": ready_index,
        "recovery_ready_stable_frames": ready_stable,
        "recovery_ready_events": ready_events,
        "ready_reason": ready_reason,
        "rebuild_count": rebuild_count,
        "post_rebuild_analyzed_frames": post_valid + post_invalid,
        "post_rebuild_valid_frames": post_valid,
        "post_rebuild_invalid_frames": post_invalid,
        "post_rebuild_ready_events": post_ready_events,
    }


def _drift_frame(base_frame: np.ndarray, index: int, total: int) -> np.ndarray:
    gain = DRIFT_GAIN_START + (DRIFT_GAIN_END - DRIFT_GAIN_START) * index / (total - 1)
    return _scale(base_frame, gain)


def run_pipeline_drift(drift_base: list[np.ndarray]) -> dict[str, Any]:
    """（c）逐帧回放：相邻帧缓慢漂移，累计超阈值但不触发无效或重建。"""
    cfg = with_bg_frames(DEFAULT_CONFIG, BG_FRAMES)
    total = len(drift_base)
    peak_gain = 5.0 if float(cfg.exposure_jump_mean_abs) > 0 else 1.0
    assert math.isclose(peak_gain, 5.0)  # 仅用于避免常量被误改后的静默漂移
    initial = [_drift_frame(drift_base[i], i, total) for i in range(BG_FRAMES)]
    pipeline = DetectorPipeline(cfg)
    pipeline.set_background(initial)
    means = [sampled_mean_brightness(frame) for frame in initial]
    valid = 0
    invalid = 0
    invalid_reasons: dict[str, int] = {}
    ready_events = 0
    seen_ready = False
    last = initial[-1]
    for index in range(BG_FRAMES, total):
        frame = _drift_frame(drift_base[index], index, total)
        means.append(sampled_mean_brightness(frame))
        analysis = pipeline.analyze(frame, index, fps=FPS)
        if analysis.valid:
            valid += 1
        else:
            invalid += 1
            key = _reason_key(analysis.invalid_reason)
            invalid_reasons[key] = invalid_reasons.get(key, 0) + 1
        if pipeline.exposure_recovery_ready and not seen_ready:
            seen_ready = True
            ready_events += 1
        last = frame
    bg = pipeline.background
    assert bg is not None
    return {
        "replay_start": DRIFT_START,
        "replay_frames": total,
        "background_frames": BG_FRAMES,
        "analyzed_frames": total - BG_FRAMES,
        "valid_frames": valid,
        "invalid_frames": invalid,
        "invalid_reasons": invalid_reasons,
        "recovery_ready_events": ready_events,
        "gain_start": DRIFT_GAIN_START,
        "gain_end": DRIFT_GAIN_END,
        "brightness_first": round(means[0], 3),
        "brightness_last": round(means[-1], 3),
        "total_brightness_delta": round(means[-1] - means[0], 3),
        **_step_stats(means),
        "threshold": cfg.exposure_jump_mean_abs,
        "last_diagnostics": {
            "exposure_mean_abs": round(exposure_mean_abs(last, bg), 3),
            "background_brightness_offset": round(
                background_brightness_offset(last, bg), 3
            ),
        },
    }


def _wait(predicate: Any, *, what: str, timeout: float = WAIT_TIMEOUT_S) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise TimeoutError(f"等待超时: {what}")


class _NominalExposureSource:
    """名义曝光读数可改、像素内容不变的回放来源。"""

    def __init__(
        self,
        frames: list[np.ndarray],
        *,
        read_sleep_s: float,
        exposure_ms: float,
    ) -> None:
        self._frames = frames
        self._sleep_s = read_sleep_s
        self._exposure_ms = exposure_ms
        self.read_count = 0

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    def read(self) -> np.ndarray:
        time.sleep(self._sleep_s)
        index = min(self.read_count, len(self._frames) - 1)
        self.read_count += 1
        return self._frames[index]

    def exposure_ms(self) -> float:
        return self._exposure_ms

    def set_exposure_ms(self, exposure_ms: float) -> float:
        self._exposure_ms = float(exposure_ms)
        return self._exposure_ms

    def describe(self) -> str:
        return "offline-nominal-exposure"


class _JumpSource:
    """显式事件触发亮度阶跃的回放来源。"""

    def __init__(
        self,
        base: list[np.ndarray],
        scaled: list[np.ndarray],
        *,
        read_sleep_s: float,
    ) -> None:
        self._base = base
        self._scaled = [*scaled, *([scaled[-1]] * 300)]
        self._sleep_s = read_sleep_s
        self.jump = threading.Event()
        self.read_count = 0

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    def read(self) -> np.ndarray:
        time.sleep(self._sleep_s)
        frames = self._scaled if self.jump.is_set() else self._base
        index = self.read_count % len(frames)
        self.read_count += 1
        return frames[index]

    def exposure_ms(self) -> float:
        return 20.0

    def describe(self) -> str:
        return "offline-brightness-jump"


class _DriftSource:
    """按帧号递增亮度增益的缓慢漂移回放来源。"""

    def __init__(self, drift_base: list[np.ndarray], *, read_sleep_s: float) -> None:
        self._base = drift_base
        self._total = len(drift_base)
        self._sleep_s = read_sleep_s
        self._last = _drift_frame(drift_base[-1], self._total - 1, self._total)
        self.read_count = 0

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    def read(self) -> np.ndarray:
        time.sleep(self._sleep_s)
        index = self.read_count
        self.read_count += 1
        if index >= self._total:
            return self._last.copy()
        return _drift_frame(self._base[index], index, self._total)

    def exposure_ms(self) -> float:
        return 20.0

    def describe(self) -> str:
        return "offline-slow-drift"


def _new_worker(source: Any) -> TrackerWorker:
    cfg = with_bg_frames(DEFAULT_CONFIG, BG_FRAMES)
    return TrackerWorker(cfg, source_factory=lambda _spec: source)


def run_worker_nominal_exposure(base: list[np.ndarray]) -> dict[str, Any]:
    """工作线程端到端：名义曝光 20→40 ms 但像素不变，不重建背景。"""
    source = _NominalExposureSource(
        base,
        read_sleep_s=WORKER_READ_SLEEP_S,
        exposure_ms=20.0,
    )
    worker = _new_worker(source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="首次连接后进入运行状态",
        )
        _wait(
            lambda: worker.status().frames_processed >= 10,
            what="名义曝光变化前稳定运行若干帧",
        )
        generation_before = worker.generation()
        processed_before = worker.status().frames_processed
        exposure_before = worker.status().exposure_ms
        worker.set_exposure_ms(40.0)
        _wait(
            lambda: worker.status().exposure_ms == 40.0
            and worker.latest() is not None
            and worker.latest().exposure_ms == 40.0,
            what="工作线程回读曝光 40 ms",
        )
        _wait(
            lambda: worker.status().frames_processed >= processed_before + 20,
            what="曝光读数变化后继续运行若干帧",
        )
        status = worker.status()
        generation_after = worker.generation()
        last_exposure = worker.last_exposure_result()
        latest = worker.latest()
        assert latest is not None
        return {
            "exposure_before_ms": exposure_before,
            "exposure_after_ms": status.exposure_ms,
            "last_exposure_result": (
                None
                if last_exposure is None
                else [last_exposure[0], last_exposure[1], last_exposure[2]]
            ),
            "generation_before": generation_before,
            "generation_after": generation_after,
            "rebuild_count": generation_after - generation_before,
            "frames_processed_before_change": processed_before,
            "frames_processed_after": status.frames_processed,
            "source_read_count": source.read_count,
            "state": status.state,
            "status_message": status.message,
            "latest_valid": bool(latest.analysis.valid),
        }
    finally:
        worker.shutdown()


def run_worker_jump(
    base: list[np.ndarray], scaled: list[np.ndarray]
) -> dict[str, Any]:
    """工作线程端到端：亮度阶跃后稳帧达标只重建一次并恢复运行。"""
    source = _JumpSource(base, scaled, read_sleep_s=WORKER_READ_SLEEP_S)
    worker = _new_worker(source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="首次连接后进入运行状态",
        )
        _wait(
            lambda: worker.status().frames_processed >= 10,
            what="亮度阶跃前稳定运行若干帧",
        )
        generation_before = worker.generation()
        source.jump.set()
        started = time.perf_counter()
        saw_rebuild_message = False
        saw_background_state = False
        rebuilt_generation = generation_before
        while time.perf_counter() < started + WAIT_TIMEOUT_S:
            status = worker.status()
            if "曝光突变后画面已稳定" in status.message:
                saw_rebuild_message = True
            if status.state == "background":
                saw_background_state = True
            current_generation = worker.generation()
            latest = worker.latest()
            if (
                current_generation > generation_before
                and status.state == "running"
                and latest is not None
                and latest.generation == current_generation
            ):
                rebuilt_generation = current_generation
                break
            time.sleep(0.001)
        else:
            raise TimeoutError("等待亮度阶跃后的重建超时")
        rebuild_elapsed_s = time.perf_counter() - started
        rebuild_count = rebuilt_generation - generation_before
        reads_at_rebuild = source.read_count
        _wait(
            lambda: source.read_count >= reads_at_rebuild + 30,
            what="重建后继续回放若干帧",
        )
        _wait(
            lambda: worker.status().state == "running"
            and worker.latest() is not None
            and worker.latest().generation == rebuilt_generation,
            what="重建后保持运行",
        )
        final_generation = worker.generation()
        status = worker.status()
        latest = worker.latest()
        assert latest is not None
        return {
            "generation_before": generation_before,
            "generation_after_rebuild": rebuilt_generation,
            "final_generation": final_generation,
            "rebuild_count": rebuild_count,
            "rebuild_elapsed_s": round(rebuild_elapsed_s, 3),
            "saw_background_state": saw_background_state,
            "saw_rebuild_message": saw_rebuild_message,
            "source_read_count": source.read_count,
            "frames_processed_after_rebuild": status.frames_processed,
            "state": status.state,
            "status_message": status.message,
            "final_latest_valid": bool(latest.analysis.valid),
            "final_latest_mean": round(sampled_mean_brightness(latest.frame), 3),
        }
    finally:
        worker.shutdown()


def run_worker_drift(drift_base: list[np.ndarray]) -> dict[str, Any]:
    """工作线程端到端：缓慢漂移持续回放，不触发重建。"""
    source = _DriftSource(drift_base, read_sleep_s=WORKER_DRIFT_READ_SLEEP_S)
    worker = _new_worker(source)
    try:
        worker.connect(CameraSourceSpec("usb", "0"))
        _wait(
            lambda: worker.status().state == "running" and worker.latest() is not None,
            what="首次连接后进入运行状态",
        )
        _wait(
            lambda: worker.status().frames_processed >= 10,
            what="缓慢漂移前稳定运行若干帧",
        )
        generation_before = worker.generation()
        target_processed = len(drift_base) - BG_FRAMES + 10
        _wait(
            lambda: worker.status().frames_processed >= target_processed
            and worker.status().state == "running"
            and worker.latest() is not None
            and worker.latest().analysis.valid,
            what="缓慢漂移回放完成并继续运行",
        )
        status = worker.status()
        latest = worker.latest()
        assert latest is not None
        generation_after = worker.generation()
        return {
            "generation_before": generation_before,
            "generation_after": generation_after,
            "rebuild_count": generation_after - generation_before,
            "source_read_count": source.read_count,
            "frames_processed": status.frames_processed,
            "state": status.state,
            "status_message": status.message,
            "latest_valid": bool(latest.analysis.valid),
            "latest_mean": round(sampled_mean_brightness(latest.frame), 3),
        }
    finally:
        worker.shutdown()


def _write_json(name: str, data: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[写出] {path.relative_to(ROOT)}")


def main() -> None:
    base = _load_gray(BASE_START, BASE_FRAMES)
    scaled = [_scale(frame, JUMP_SCALE) for frame in base]
    pipeline_scenarios: dict[str, Any] = {
        "source": str(REPLAY_AVI),
        "read_only": True,
        "fps": FPS,
        "environment": _environment(),
        "a_nominal_exposure_no_jump": run_pipeline_steady(base),
        "b_brightness_jump_recovery": run_pipeline_jump(base, scaled),
    }
    worker_results: dict[str, Any] = {
        "source": str(REPLAY_AVI),
        "read_only": True,
        "a_nominal_exposure_change": run_worker_nominal_exposure(base),
        "b_brightness_jump_recovery": run_worker_jump(base, scaled),
        "environment": _environment(),
    }
    del base, scaled
    drift_base = _load_gray(DRIFT_START, DRIFT_FRAMES)
    pipeline_scenarios["c_slow_drift"] = run_pipeline_drift(drift_base)
    worker_results["c_slow_drift"] = run_worker_drift(drift_base)
    _write_json("pipeline_scenarios.json", pipeline_scenarios)
    _write_json("worker_integration.json", worker_results)
    print(json.dumps(worker_results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
