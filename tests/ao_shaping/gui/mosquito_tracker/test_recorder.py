"""触发录像器离线锁定：预卷/后卷、确认触发、压力与写盘产物（假帧，不碰硬件）。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import pytest

from ao_shaping.gui.mosquito_tracker.detector import FrameAnalysis, Observation
from ao_shaping.gui.mosquito_tracker.recorder import RecorderConfig, SceneRecorder
from ao_shaping.gui.mosquito_tracker.worker import MonitorFrame

_WIDTH = 64
_HEIGHT = 48
_CENTER = ((_WIDTH - 1) / 2.0, (_HEIGHT - 1) / 2.0)


def _observation(track_id: int, frame_index: int) -> Observation:
    return Observation(
        track_id=track_id,
        frame_index=frame_index,
        cx=28.0,
        cy=20.0,
        bbox_x=20,
        bbox_y=12,
        bbox_w=16,
        bbox_h=16,
        area=256,
        score=0.95,
    )


def _analysis(
    frame_index: int,
    *,
    confirmed: tuple[Observation, ...] = (),
    target: Observation | None = None,
) -> FrameAnalysis:
    delta = None
    if target is not None and target.frame_index == frame_index:
        delta = (target.cx - _CENTER[0], target.cy - _CENTER[1])
    return FrameAnalysis(
        frame_index=frame_index,
        valid=True,
        invalid_reason="",
        detections=(),
        confirmed=confirmed,
        target=target,
        center=_CENTER,
        delta=delta,
    )


def _frame(
    frame_index: int,
    *,
    fps: float = 10.0,
    confirmed: tuple[Observation, ...] = (),
    target: Observation | None = None,
    value: int = 40,
) -> MonitorFrame:
    image = np.full((_HEIGHT, _WIDTH), value, dtype=np.uint8)
    return MonitorFrame(
        frame=image,
        analysis=_analysis(frame_index, confirmed=confirmed, target=target),
        fps=fps,
        exposure_ms=None,
        generation=0,
        sequence=frame_index,
    )


def _config(tmp_path: Path, **changes: object) -> RecorderConfig:
    values: dict[str, object] = {
        "pre_roll_s": 1.5,
        "post_roll_s": 0.5,
        "fps": 60.0,  # 故意与帧实际 fps 不同，验证录像器使用 frame.fps
        "queue_max": 4,
        "overlay": False,
        "encoder": "cv2",
        "output_dir": tmp_path,
    }
    values.update(changes)
    return RecorderConfig(**values)  # type: ignore[arg-type]


def _decode(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    return frames


def _feed_trigger(
    recorder: SceneRecorder,
    *,
    frame_index: int,
    track_id: int,
    fps: float = 10.0,
    confirmed: tuple[Observation, ...] | None = None,
) -> None:
    target = _observation(track_id, frame_index)
    obs = confirmed if confirmed is not None else (target,)
    recorder.feed(_frame(frame_index, fps=fps, confirmed=obs, target=target))


def test_no_target_writes_nothing(tmp_path: Path) -> None:
    recorder = SceneRecorder(_config(tmp_path))
    recorder.set_enabled(True)
    for index in range(30):
        recorder.feed(_frame(index))
    recorder.close(timeout=15.0)

    status = recorder.status()
    assert status.clip_count == 0
    assert list(tmp_path.glob("*.mp4")) == []
    assert status.error == ""


def test_seed_only_target_does_not_trigger(tmp_path: Path) -> None:
    recorder = SceneRecorder(_config(tmp_path, pre_roll_s=0.5, post_roll_s=0.0))
    recorder.set_enabled(True)
    seed = _observation(3, 0)
    # 当帧是 1/2；target 仍是帧 0 的 seed，必须等本帧确认后才允许触发。
    recorder.feed(_frame(1, confirmed=(seed,), target=seed))
    recorder.feed(_frame(2, confirmed=(seed,), target=seed))
    recorder.close(timeout=15.0)

    assert recorder.status().clip_count == 0
    assert list(tmp_path.glob("*.mp4")) == []


def test_preroll_post_and_decode(tmp_path: Path) -> None:
    recorder = SceneRecorder(_config(tmp_path, pre_roll_s=1.5, post_roll_s=0.5))
    recorder.set_enabled(True)
    for index in range(20):
        recorder.feed(_frame(index, fps=10.0))
    _feed_trigger(recorder, frame_index=20, track_id=1)
    for index in range(21, 26):
        recorder.feed(_frame(index, fps=10.0))
    recorder.close(timeout=15.0)

    path = Path(recorder.status().last_path)
    assert path.suffix == ".mp4"
    frames = _decode(path)
    # 1.5 s × 10 fps = 15 预卷 + 触发帧 + 0.5 s × 10 fps = 5 录后。
    assert len(frames) == 21
    assert all(frame.shape == (_HEIGHT, _WIDTH, 3) for frame in frames)

    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["frame_count"] == 21
    assert manifest["pre_frames"] == 15
    assert manifest["post_frames"] == 5
    assert manifest["trigger_frame"] == 20
    assert manifest["truncated"] is False


def test_frame_fps_controls_ring_and_post(tmp_path: Path) -> None:
    # 配置 fps=60，但帧实际 10 fps：预卷/录后必须按 10 fps 折算。
    recorder = SceneRecorder(_config(tmp_path, pre_roll_s=1.0, post_roll_s=1.0))
    recorder.set_enabled(True)
    for index in range(20):
        recorder.feed(_frame(index, fps=10.0, value=30 + index))
    _feed_trigger(recorder, frame_index=20, track_id=2, fps=10.0)
    for index in range(21, 31):
        recorder.feed(_frame(index, fps=10.0, value=30 + index))
    recorder.close(timeout=15.0)

    manifest = json.loads(Path(recorder.status().last_path).with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["pre_frames"] == 10
    assert manifest["post_frames"] == 10
    assert manifest["frame_count"] == 21


def test_same_track_once_and_reusable_after_close(tmp_path: Path) -> None:
    recorder = SceneRecorder(_config(tmp_path, pre_roll_s=0.0, post_roll_s=0.0))
    recorder.set_enabled(True)
    _feed_trigger(recorder, frame_index=0, track_id=7)
    # 同一 track 再次确认不得重复触发。
    for index in range(1, 6):
        _feed_trigger(recorder, frame_index=index, track_id=7)
    recorder.close(timeout=15.0)

    first = recorder.status()
    assert first.clip_count == 1
    assert first.last_path != ""
    first_path = first.last_path

    # close 清空已触发轨迹集合；同一 track 在新会话里可以再次触发。
    recorder.set_enabled(True)
    _feed_trigger(recorder, frame_index=6, track_id=7)
    recorder.close(timeout=15.0)

    second = recorder.status()
    assert second.clip_count == 2
    assert second.last_path != first_path
    assert Path(first_path).exists()


def test_close_flushes_truncated_clip(tmp_path: Path) -> None:
    recorder = SceneRecorder(_config(tmp_path, pre_roll_s=1.0, post_roll_s=3.0))
    recorder.set_enabled(True)
    for index in range(10):
        recorder.feed(_frame(index, fps=10.0))
    _feed_trigger(recorder, frame_index=10, track_id=4)
    for index in range(11, 14):
        recorder.feed(_frame(index, fps=10.0))
    recorder.close(timeout=15.0)

    path = Path(recorder.status().last_path)
    frames = _decode(path)
    # 预卷 10 + 触发帧 + 已到的 3 录后帧。
    assert len(frames) == 14
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["truncated"] is True
    assert manifest["post_frames"] == 3


def test_seed_csv_keeps_absolute_event_frame(tmp_path: Path) -> None:
    recorder = SceneRecorder(_config(tmp_path, pre_roll_s=0.5, post_roll_s=0.0))
    recorder.set_enabled(True)
    for index in range(10):
        recorder.feed(_frame(index, fps=10.0))
    seed = _observation(5, 9)
    current = _observation(6, 10)
    recorder.feed(_frame(10, fps=10.0, confirmed=(seed, current), target=current))
    recorder.close(timeout=15.0)

    path = Path(recorder.status().last_path)
    with path.with_suffix(".csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    seed_row = next(row for row in rows if int(row["track_id"]) == 5)
    target_row = next(row for row in rows if int(row["track_id"]) == 6)
    # seed 的 event_frame 必须是它的真实绝对帧号 9，而不是当帧 10 或视频序号。
    assert int(seed_row["event_frame"]) == 9
    assert int(seed_row["is_target"]) == 0
    assert int(target_row["event_frame"]) == 10
    assert int(target_row["is_target"]) == 1
    assert [int(target_row[key]) for key in ("bbox_x", "bbox_y", "bbox_w", "bbox_h")] == [20, 12, 16, 16]
    assert float(target_row["cx"]) == 28.0
    assert float(target_row["cy"]) == 20.0
    assert float(target_row["delta_x"]) == -3.5
    assert float(target_row["delta_y"]) == -3.5

    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["observations"] == 2


def test_overlay_draws_target_color(tmp_path: Path) -> None:
    overlay_dir = tmp_path / "overlay"
    plain_dir = tmp_path / "plain"
    overlay_dir.mkdir()
    plain_dir.mkdir()

    overlay = SceneRecorder(_config(overlay_dir, pre_roll_s=0.0, post_roll_s=0.0, overlay=True))
    overlay.set_enabled(True)
    _feed_trigger(overlay, frame_index=0, track_id=9)
    overlay.close(timeout=15.0)

    plain = SceneRecorder(_config(plain_dir, pre_roll_s=0.0, post_roll_s=0.0, overlay=False))
    plain.set_enabled(True)
    _feed_trigger(plain, frame_index=0, track_id=9)
    plain.close(timeout=15.0)

    overlay_frame = _decode(Path(overlay.status().last_path))[0].astype(np.int16)
    plain_frame = _decode(Path(plain.status().last_path))[0].astype(np.int16)

    def green_count(frame: np.ndarray) -> int:
        return int(np.count_nonzero(frame[:, :, 1] - frame[:, :, 2] > 60))

    assert green_count(overlay_frame) > 20
    assert green_count(plain_frame) <= 2


def test_pressure_drops_oldest_clip_and_feed_never_blocks(tmp_path: Path) -> None:
    recorder = SceneRecorder(
        _config(tmp_path, pre_roll_s=0.0, post_roll_s=0.0, queue_max=1)
    )
    recorder.set_enabled(True)

    started = threading.Event()
    release = threading.Event()
    original = recorder._write_clip  # type: ignore[attr-defined]

    def blocked(job: object) -> None:
        started.set()
        assert release.wait(timeout=20.0)
        original(job)  # type: ignore[arg-type]

    recorder._write_clip = blocked  # type: ignore[method-assign]

    elapsed: list[float] = []

    def timed_feed(frame_index: int, track_id: int) -> None:
        begin = time.perf_counter()
        _feed_trigger(recorder, frame_index=frame_index, track_id=track_id)
        elapsed.append(time.perf_counter() - begin)

    timed_feed(0, 1)
    assert started.wait(timeout=5.0), "写盘线程未取到第一个片段"
    timed_feed(1, 2)  # 队列 1/1
    timed_feed(2, 3)  # 满：丢弃最旧的 track 2，最新 track 3 入队

    assert max(elapsed) < 0.2
    status = recorder.status()
    assert status.dropped_clips == 1
    assert status.dropped_frames == 1

    release.set()
    recorder.close(timeout=20.0)

    final = recorder.status()
    assert final.clip_count == 2
    assert len(list(tmp_path.glob("*.mp4"))) == 2
    # 最新触发（track 3）的片段被保留，没有被压力丢掉。
    assert "t3_" in Path(final.last_path).name


@pytest.mark.parametrize("encoder", ["cv2"])
def test_encoder_smoke(tmp_path: Path, encoder: str) -> None:
    """最小编码冒烟：当前环境至少 cv2 可用；ffmpeg 缺失时 auto 回退。"""
    recorder = SceneRecorder(
        _config(tmp_path, pre_roll_s=0.0, post_roll_s=0.0, encoder=encoder)
    )
    recorder.set_enabled(True)
    _feed_trigger(recorder, frame_index=0, track_id=11)
    recorder.close(timeout=15.0)
    assert recorder.status().clip_count == 1
    assert _decode(Path(recorder.status().last_path))
