"""蚊虫入画触发录像：环形预卷 + 确认目标触发 + 录后片段 + 同轨迹冷却。

设计边界（与采集/推理解耦）：

- :meth:`SceneRecorder.feed` 由采集线程每帧调用，**只做 O(1) 入环形缓冲/续写活动片段**，
  绝不编码、绝不写盘、绝不阻塞：编码与落盘全部交给独立后台线程。
- 触发条件必须来自**本帧已确认观测**（``FrameAnalysis.target``，其 ``frame_index``
  等于当帧绝对帧号），绝不用上一帧的种子观测或预测点。同一条 ``track_id`` 只触发
  一次；:meth:`SceneRecorder.close` 结束会话时清空该集合。
- 每条片段 = 触发前的预卷帧（含触发前帧）+ 触发帧 + 录后 N 帧。预卷/录后帧数按
  **当帧实际 ``fps``** 折算（回放 60 fps、现场读帧频率均按现场值），不冻结在配置里的
  默认 60。片段写盘走有界片段队列；队列满时丢弃最旧片段并在状态计数中显式报告，
  最新片段（含 start/stop）总能入队。
- 视频优先 ffmpeg ``rawvideo`` 管道；无 ffmpeg 回退 ``cv2.VideoWriter``；两者都不可用
  时抛出 :class:`RecorderError`（明确报错，不静默失败）。
- 每帧叠加识别框 / 轨迹 id / 中心十字 / Δ；同目录写 CSV sidecar（逐观测事件，
  含 seed 事件按其真实 ``event_frame``）与 JSON manifest。
- :meth:`SceneRecorder.close` 刷新并关闭写盘线程；未完成片段亦落盘并标记 ``truncated``。
  ``close`` 保留 ``last_path`` / ``error`` 状态，清空环形缓冲与已触发轨迹集合，之后可
  直接 ``set_enabled(True)`` 开始新会话。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import csv
from datetime import datetime
import json
from pathlib import Path
import queue
import shutil
import subprocess
import threading
from typing import TYPE_CHECKING

import cv2
import numpy as np
from loguru import logger

from ao_shaping.gui.mosquito_tracker.detector import FrameAnalysis

if TYPE_CHECKING:  # 仅用于类型标注，避免 recorder <-> worker 运行期循环导入
    from ao_shaping.gui.mosquito_tracker.worker import MonitorFrame


#: 默认输出目录（相对当前工作目录，可被配置覆盖）。
DEFAULT_OUTPUT_DIR = Path("artifacts") / "mosquito_clips"
#: 默认预卷 1.5 s、录后 3 s。
DEFAULT_PRE_ROLL_S = 1.5
DEFAULT_POST_ROLL_S = 3.0
#: 默认回退帧率；真实帧率会从 ``MonitorFrame.fps`` 更新。
DEFAULT_FPS = 60.0
#: 默认有界片段队列长度（片段数，不是帧数）。队列只装整段片段，内存上界为
#: ``queue_max × (预卷 + 1 + 录后)`` 帧。
DEFAULT_QUEUE_MAX = 4

_CSV_COLUMNS: tuple[str, ...] = (
    "video_frame",
    "event_frame",
    "track_id",
    "is_target",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "cx",
    "cy",
    "delta_x",
    "delta_y",
    "score",
)

#: 叠加层颜色（BGR）。目标亮绿、其它确认观测冷青、中心十字与 Δ 灰白。
_TARGET_COLOR = (80, 220, 90)
_OTHER_COLOR = (200, 190, 60)
_CROSS_COLOR = (220, 220, 220)
_TEXT_COLOR = (255, 255, 255)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


class RecorderError(RuntimeError):
    """编码器不可用或写盘失败（明确报错，供界面展示）。"""


@dataclass(frozen=True)
class RecorderConfig:
    """录像配置；``pre_roll_s`` / ``post_roll_s`` 以秒表示，按**实际 fps** 折算帧数。"""

    pre_roll_s: float = DEFAULT_PRE_ROLL_S
    post_roll_s: float = DEFAULT_POST_ROLL_S
    fps: float = DEFAULT_FPS
    queue_max: int = DEFAULT_QUEUE_MAX
    overlay: bool = True
    encoder: str = "auto"  # auto | ffmpeg | cv2
    output_dir: Path = DEFAULT_OUTPUT_DIR

    def validate(self) -> None:
        if self.pre_roll_s < 0.0:
            raise ValueError(f"pre_roll_s 必须 >= 0，收到 {self.pre_roll_s}")
        if self.post_roll_s < 0.0:
            raise ValueError(f"post_roll_s 必须 >= 0，收到 {self.post_roll_s}")
        if self.fps <= 0.0:
            raise ValueError(f"fps 必须 > 0，收到 {self.fps}")
        if self.queue_max < 1:
            raise ValueError(f"queue_max 必须 >= 1，收到 {self.queue_max}")
        if self.encoder not in {"auto", "ffmpeg", "cv2"}:
            raise ValueError(f"未知 encoder: {self.encoder!r}")

    def pre_roll_frames(self) -> int:
        """按**配置** fps 折算的预卷帧数（仅作无帧率信息时的回退）。"""
        return max(0, int(round(self.pre_roll_s * self.fps)))

    def post_roll_frames(self) -> int:
        """按**配置** fps 折算的录后帧数（仅作无帧率信息时的回退）。"""
        return max(0, int(round(self.post_roll_s * self.fps)))


DEFAULT_RECORDER_CONFIG = RecorderConfig()


@dataclass(frozen=True)
class RecorderStatus:
    """不可变状态快照，界面/工作线程可跨线程安全读取。"""

    enabled: bool = False
    recording: bool = False
    recording_track_id: int | None = None
    clip_count: int = 0
    last_path: str = ""
    last_frames: int = 0
    last_observations: int = 0
    dropped_frames: int = 0
    dropped_clips: int = 0
    queued: int = 0
    error: str = ""


@dataclass(frozen=True)
class _ClipJob:
    """一段已完成的片段：预卷 + 触发帧 + 录后帧（仅持引用，不复制像素）。"""

    track_id: int
    trigger_frame: int
    fps: float
    frames: tuple["MonitorFrame", ...]
    stem: str
    pre_frames: int
    post_frames: int
    truncated: bool = field(default=False)


@dataclass
class _ActiveClip:
    """正在累计录后帧的片段；``frames`` 只追加引用，不复制。"""

    track_id: int
    trigger_frame: int
    fps: float
    frames: list["MonitorFrame"]
    post_remaining: int
    pre_frames: int


def _ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


class _VideoSink:
    """编码器抽象：接收 BGR 帧，写出 mp4。"""

    encoder: str = ""

    def __init__(self, path: Path, width: int, height: int, fps: float, *, encoder: str) -> None:
        raise NotImplementedError

    def write(self, bgr: np.ndarray) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class _FFmpegSink(_VideoSink):
    def __init__(self, path: Path, width: int, height: int, fps: float, *, encoder: str) -> None:
        exe = _ffmpeg_path()
        if exe is None:
            raise RecorderError("未找到 ffmpeg（PATH 中不可用）")
        size = f"{int(width)}x{int(height)}"
        cmd = [
            exe, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", size, "-r", f"{fps:.6f}", "-i", "-",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ]
        self._path = path
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._width = int(width)
        self._height = int(height)
        self._closed = False
        self.encoder = encoder

    def write(self, bgr: np.ndarray) -> None:
        if self._closed or self._proc.stdin is None:
            raise RecorderError("ffmpeg 进程已关闭")
        if bgr.shape[0] != self._height or bgr.shape[1] != self._width:
            raise RecorderError(
                f"帧尺寸 {bgr.shape[:2]} 与管道 {self._height, self._width} 不一致（片段内尺寸不得变化）"
            )
        try:
            self._proc.stdin.write(np.ascontiguousarray(bgr, dtype=np.uint8).tobytes())
        except (BrokenPipeError, OSError) as exc:
            raise RecorderError(f"写入 ffmpeg 管道失败: {exc}") from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait(timeout=30.0)
        except Exception as exc:  # 宽捕获：关闭异常不应抹掉已写出的文件
            logger.warning("ffmpeg 关闭异常: {}", exc)
            try:
                self._proc.kill()
            except Exception:
                pass
        if self._proc.returncode not in (0, None):
            raise RecorderError(f"ffmpeg 退出码 {self._proc.returncode}（{self._path.name}）")


class _Cv2Sink(_VideoSink):
    def __init__(self, path: Path, width: int, height: int, fps: float, *, encoder: str) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(path), fourcc, float(fps), (int(width), int(height)), True)
        if not self._writer.isOpened():
            raise RecorderError(f"cv2.VideoWriter 无法打开 mp4（{path.name}），本机无可用编码器")
        self._width = int(width)
        self._height = int(height)
        self._closed = False
        self.encoder = encoder

    def write(self, bgr: np.ndarray) -> None:
        if bgr.shape[0] != self._height or bgr.shape[1] != self._width:
            raise RecorderError(
                f"帧尺寸 {bgr.shape[:2]} 与编码器 {self._height, self._width} 不一致"
            )
        self._writer.write(bgr)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._writer.release()


def _open_sink(path: Path, width: int, height: int, fps: float, encoder: str) -> _VideoSink:
    """按配置选择编码器；两者都不可用时明确报错。"""
    ffmpeg_ok = _ffmpeg_path() is not None
    if encoder == "ffmpeg":
        return _FFmpegSink(path, width, height, fps, encoder=encoder)
    if encoder == "cv2":
        return _Cv2Sink(path, width, height, fps, encoder=encoder)
    if ffmpeg_ok:
        try:
            return _FFmpegSink(path, width, height, fps, encoder="auto")
        except RecorderError as exc:
            logger.warning("ffmpeg 切片失败，回退 cv2: {}", exc)
    return _Cv2Sink(path, width, height, fps, encoder="auto")


def _draw_overlay(frame: np.ndarray, analysis: FrameAnalysis) -> np.ndarray:
    """把灰度帧转 BGR 并叠加识别框 / 轨迹 id / 中心十字 / Δ（画的是当帧真实观测）。"""
    bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    height, width = bgr.shape[:2]
    cx, cy = int(round(analysis.center[0])), int(round(analysis.center[1]))
    gap, tick = 6, 10
    for x1, y1, x2, y2 in (
        (cx - gap - tick, cy, cx - gap, cy),
        (cx + gap, cy, cx + gap + tick, cy),
        (cx, cy - gap - tick, cx, cy - gap),
        (cx, cy + gap, cx, cy + gap + tick),
    ):
        cv2.line(bgr, (x1, y1), (x2, y2), _CROSS_COLOR, 1)
    cv2.circle(bgr, (cx, cy), 5, _CROSS_COLOR, 1)

    target = analysis.target
    target_key = None if target is None else (target.track_id, target.frame_index)
    for obs in analysis.current_confirmations:
        key = (obs.track_id, obs.frame_index)
        is_target = key == target_key
        color = _TARGET_COLOR if is_target else _OTHER_COLOR
        x0, y0 = int(obs.bbox_x), int(obs.bbox_y)
        x1, y1 = x0 + int(obs.bbox_w), y0 + int(obs.bbox_h)
        cv2.rectangle(bgr, (x0, y0), (x1, y1), color, 2)
        label = f"#{obs.track_id}"
        ty = max(12, y0 - 5)
        cv2.putText(bgr, label, (x0, ty), _FONT, 0.5, color, 1, cv2.LINE_AA)

    if target is not None and analysis.delta is not None:
        dx, dy = analysis.delta
        cv2.putText(
            bgr, f"d=({dx:+.1f},{dy:+.1f})px", (8, 22),
            _FONT, 0.55, _TEXT_COLOR, 1, cv2.LINE_AA,
        )
        cv2.putText(
            bgr, f"f={analysis.frame_index} #{target.track_id}",
            (8, height - 10), _FONT, 0.55, _TEXT_COLOR, 1, cv2.LINE_AA,
        )
    return bgr


def _observation_rows(video_frame: int, analysis: FrameAnalysis) -> list[dict[str, float | int | str]]:
    """把当帧所有 emitted 观测（含 seed）转成 sidecar 行，seed 用其真实 event_frame。"""
    rows: list[dict[str, float | int | str]] = []
    target = analysis.target
    target_key = None if target is None else (target.track_id, target.frame_index)
    for obs in analysis.confirmed:
        key = (obs.track_id, obs.frame_index)
        rows.append(
            {
                "video_frame": video_frame,
                "event_frame": obs.frame_index,
                "track_id": obs.track_id,
                "is_target": 1 if key == target_key else 0,
                "bbox_x": obs.bbox_x,
                "bbox_y": obs.bbox_y,
                "bbox_w": obs.bbox_w,
                "bbox_h": obs.bbox_h,
                "cx": obs.cx,
                "cy": obs.cy,
                "delta_x": obs.cx - analysis.center[0],
                "delta_y": obs.cy - analysis.center[1],
                "score": obs.score,
            }
        )
    return rows


def _frame_size(frame: "MonitorFrame") -> tuple[int, int]:
    image = frame.frame
    return int(image.shape[1]), int(image.shape[0])


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(image)


class SceneRecorder:
    """触发式录像器：采集线程 ``feed``，独立写盘线程消费有界片段队列。

    队列装的是**整段**片段（预卷 + 触发帧 + 录后帧），因此 start/stop 不会作为
    独立控制消息在压力下丢失；队列满时丢弃最旧片段，最新片段总能入队。
    """

    def __init__(self, config: RecorderConfig = DEFAULT_RECORDER_CONFIG) -> None:
        config.validate()
        self._config = config
        self._lock = threading.Lock()
        # 环形缓冲容量按实际 fps 手动裁剪，避免 fps 变化后固定 maxlen 不更新。
        self._ring: deque[MonitorFrame] = deque()
        self._queue: queue.Queue[_ClipJob] | None = None
        self._halt: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._enabled = False
        self._active: _ActiveClip | None = None
        self._triggered_tracks: set[int] = set()
        self._fps = config.fps
        self._status = RecorderStatus(enabled=False)
        self._clip_seq = 0

    # ------------------------------------------------------------------ API
    @property
    def config(self) -> RecorderConfig:
        return self._config

    def set_enabled(self, enabled: bool) -> None:
        """开/关录像。关闭时把进行中的片段截断并落盘（不阻塞调用线程）。"""
        enabled = bool(enabled)
        with self._lock:
            self._enabled = enabled
            if not enabled and self._active is not None:
                self._finalize_active_locked(truncated=True)
            if not enabled:
                # 关闭后不再保留旧预卷，重新开启时从当前画面重新起卷。
                self._ring.clear()
            self._status = replace(self._status, enabled=enabled)
        if enabled:
            self._ensure_thread()

    def configure(self, *, pre_roll_s: float | None = None, post_roll_s: float | None = None) -> None:
        """更新预卷/录后时长；对下一条片段生效（不打断进行中的片段）。"""
        changes: dict[str, float] = {}
        if pre_roll_s is not None:
            changes["pre_roll_s"] = float(pre_roll_s)
        if post_roll_s is not None:
            changes["post_roll_s"] = float(post_roll_s)
        if not changes:
            return
        new = replace(self._config, **changes)
        new.validate()
        with self._lock:
            self._config = new
            # 环形缓冲容量随预卷变化；保留已有内容但截到新长度。
            self._trim_ring_locked()

    def feed(self, frame: "MonitorFrame") -> None:
        """采集线程每帧调用：入环形缓冲、续写活动片段或触发新片段。绝不阻塞。"""
        try:
            self._feed(frame)
        except Exception as exc:  # 宽捕获：录像故障不得拖垮采集
            logger.exception(
                "录像 feed 失败（帧 {}）",
                getattr(getattr(frame, "analysis", None), "frame_index", "?"),
            )
            with self._lock:
                self._status = replace(self._status, error=str(exc))

    def status(self) -> RecorderStatus:
        with self._lock:
            queued = 0 if self._queue is None else self._queue.qsize()
            return replace(self._status, queued=queued)

    def close(self, timeout: float = 15.0) -> None:
        """结束会话：截断活动片段、刷新队列、关闭写盘线程，并清空预卷/触发集合。

        保留 ``last_path`` / ``error`` 等历史状态；返回后可直接 ``set_enabled(True)``
        开始新会话（同一条 ``track_id`` 可再次触发）。
        """
        with self._lock:
            self._enabled = False
            if self._active is not None:
                self._finalize_active_locked(truncated=True)
            self._ring.clear()
            self._triggered_tracks.clear()
            self._status = replace(
                self._status,
                enabled=False,
                recording=False,
                recording_track_id=None,
            )
        halt = self._halt
        thread = self._thread
        if halt is not None:
            halt.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        if thread is not None and thread.is_alive():
            message = f"录像写盘线程未在 {timeout} s 内退出"
            logger.warning(message)
            with self._lock:
                self._status = replace(self._status, error=message)
        else:
            with self._lock:
                self._thread = None
                # 旧写盘线程已退出；新会话使用全新的有界队列与停止事件。
                self._queue = None
                self._halt = None

    # -------------------------------------------------------------- internals
    def _ensure_thread(self) -> None:
        thread = self._thread
        if thread is not None and thread.is_alive() and self._halt is not None and not self._halt.is_set():
            return
        with self._lock:
            if (
                self._thread is not None
                and self._thread.is_alive()
                and self._halt is not None
                and not self._halt.is_set()
            ):
                return
            job_queue: queue.Queue[_ClipJob] = queue.Queue(maxsize=self._config.queue_max)
            halt = threading.Event()
            self._queue = job_queue
            self._halt = halt
            self._thread = threading.Thread(
                target=self._run,
                args=(job_queue, halt),
                name="mosquito-recorder",
                daemon=True,
            )
            self._thread.start()

    def _feed(self, frame: "MonitorFrame") -> None:
        analysis = frame.analysis
        raw_fps = getattr(frame, "fps", 0.0)
        fps = float(raw_fps) if raw_fps is not None else 0.0
        with self._lock:
            if not self._enabled:
                return
            if fps > 1.0 and abs(fps - self._fps) > 1e-6:
                self._fps = fps
                self._trim_ring_locked()

            if self._active is not None:
                self._active.frames.append(frame)
                self._active.post_remaining -= 1
                self._push_ring_locked(frame)
                if self._active.post_remaining <= 0:
                    self._finalize_active_locked(truncated=False)
                return

            trigger = self._trigger_track(analysis)
            if trigger is not None:
                pre_count = self._pre_roll_frames_locked()
                pre = list(self._ring)[-pre_count:] if pre_count > 0 else []
                self._push_ring_locked(frame)
                self._triggered_tracks.add(trigger)
                post_count = self._post_roll_frames_locked()
                self._active = _ActiveClip(
                    track_id=trigger,
                    trigger_frame=int(analysis.frame_index),
                    fps=self._fps,
                    frames=[*pre, frame],
                    post_remaining=post_count,
                    pre_frames=len(pre),
                )
                self._status = replace(
                    self._status,
                    recording=True,
                    recording_track_id=trigger,
                )
                if post_count <= 0:
                    self._finalize_active_locked(truncated=False)
                return

            self._push_ring_locked(frame)

    def _trigger_track(self, analysis: FrameAnalysis) -> int | None:
        """只在**本帧真实确认**的 target 上触发；seed 与预测点永不触发。"""
        target = analysis.target
        if target is None or target.frame_index != analysis.frame_index:
            return None
        if target.track_id in self._triggered_tracks:
            return None
        # 防御：target 必须是本帧 confirmed 里真实存在的观测。
        if not any(
            obs.track_id == target.track_id and obs.frame_index == target.frame_index
            for obs in analysis.current_confirmations
        ):
            return None
        return target.track_id

    def _pre_roll_frames_locked(self) -> int:
        return max(0, int(round(self._config.pre_roll_s * self._fps)))

    def _post_roll_frames_locked(self) -> int:
        return max(0, int(round(self._config.post_roll_s * self._fps)))

    def _trim_ring_locked(self) -> None:
        capacity = self._pre_roll_frames_locked()
        while len(self._ring) > capacity:
            self._ring.popleft()

    def _push_ring_locked(self, frame: "MonitorFrame") -> None:
        self._ring.append(frame)
        self._trim_ring_locked()

    def _finalize_active_locked(self, *, truncated: bool) -> None:
        active = self._active
        if active is None:
            return
        self._active = None
        self._status = replace(
            self._status,
            recording=False,
            recording_track_id=None,
        )
        job = _ClipJob(
            track_id=active.track_id,
            trigger_frame=active.trigger_frame,
            fps=active.fps,
            frames=tuple(active.frames),
            stem=self._next_stem_locked(active.track_id, active.trigger_frame),
            pre_frames=active.pre_frames,
            # 实际录后帧数（截断片段小于计划数），不把触发帧算进去。
            post_frames=len(active.frames) - active.pre_frames - 1,
            truncated=truncated,
        )
        self._enqueue_job_locked(job)

    def _enqueue_job_locked(self, job: _ClipJob) -> None:
        """最新片段必须入队：队列满时丢弃最旧片段并计数，绝不在采集线程阻塞。"""
        job_queue = self._queue
        if job_queue is None:
            # 队列只由 set_enabled(True) 创建；理论上不可达，显式记录为失败。
            logger.error("录像队列不存在，片段 {} 未能入队", job.stem)
            self._status = replace(
                self._status,
                dropped_frames=self._status.dropped_frames + len(job.frames),
                dropped_clips=self._status.dropped_clips + 1,
                error="录像写盘队列未启动",
            )
            return
        try:
            job_queue.put_nowait(job)
            return
        except queue.Full:
            pass
        dropped: _ClipJob | object | None = None
        try:
            dropped = job_queue.get_nowait()
        except queue.Empty:
            dropped = None
        dropped_frames = len(dropped.frames) if isinstance(dropped, _ClipJob) else 0
        dropped_clips = 1 if isinstance(dropped, _ClipJob) else 0
        try:
            job_queue.put_nowait(job)
        except queue.Full:
            # 队列持续满（写盘线程完全跟不上）：最新片段也无法入队，显式计数。
            dropped_frames += len(job.frames)
            dropped_clips += 1
            logger.error("录像队列持续满，片段 {} 丢弃", job.stem)
        self._status = replace(
            self._status,
            dropped_frames=self._status.dropped_frames + dropped_frames,
            dropped_clips=self._status.dropped_clips + dropped_clips,
        )
        if dropped_clips:
            logger.warning(
                "录像队列满，丢弃 {} 帧 / {} 个片段（累计 {} / {}）",
                dropped_frames,
                dropped_clips,
                self._status.dropped_frames,
                self._status.dropped_clips,
            )

    def _next_stem_locked(self, track_id: int, frame_index: int) -> str:
        self._clip_seq += 1
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{stamp}_t{track_id}_f{frame_index}_{self._clip_seq:03d}"

    # -------------------------------------------------------------- writer
    def _run(self, job_queue: queue.Queue[_ClipJob], halt: threading.Event) -> None:
        while True:
            try:
                job = job_queue.get(timeout=0.1)
            except queue.Empty:
                if halt.is_set():
                    break
                continue
            try:
                self._write_clip(job)
            except Exception as exc:  # 宽捕获：单片段失败不得终止写盘线程
                logger.exception("录像片段 {} 写盘失败", job.stem)
                with self._lock:
                    self._status = replace(self._status, error=str(exc))
            finally:
                job_queue.task_done()

    def _write_clip(self, job: _ClipJob) -> None:
        if not job.frames:
            raise RecorderError("片段没有帧")
        width, height = _frame_size(job.frames[0])
        output_dir = Path(self._config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{job.stem}.mp4"
        csv_path = output_dir / f"{job.stem}.csv"
        manifest_path = output_dir / f"{job.stem}.json"

        sink = _open_sink(path, width, height, job.fps, self._config.encoder)
        rows: dict[tuple[int, int], dict[str, float | int | str]] = {}
        try:
            for video_frame, monitor_frame in enumerate(job.frames):
                image = monitor_frame.frame
                bgr = _draw_overlay(image, monitor_frame.analysis) if self._config.overlay else _to_bgr(image)
                sink.write(bgr)
                for row in _observation_rows(video_frame, monitor_frame.analysis):
                    key = (int(row["track_id"]), int(row["event_frame"]))
                    existing = rows.get(key)
                    if existing is None:
                        rows[key] = row
                    elif row["is_target"] and not existing["is_target"]:
                        existing["is_target"] = 1
        finally:
            sink.close()

        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(_CSV_COLUMNS))
            writer.writeheader()
            writer.writerows(rows.values())

        manifest = {
            "video": path.name,
            "csv": csv_path.name,
            "track_id": job.track_id,
            "trigger_frame": job.trigger_frame,
            "fps": job.fps,
            "frame_count": len(job.frames),
            "pre_frames": job.pre_frames,
            "post_frames": job.post_frames,
            "truncated": job.truncated,
            "observations": len(rows),
            "encoder": sink.encoder or self._config.encoder,
            "overlay": self._config.overlay,
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        with self._lock:
            self._status = replace(
                self._status,
                clip_count=self._status.clip_count + 1,
                last_path=str(path),
                last_frames=len(job.frames),
                last_observations=len(rows),
            )
        logger.info(
            "录像片段已写出 {}（{} 帧，{} 条观测，truncated={}）",
            path.name,
            len(job.frames),
            len(rows),
            job.truncated,
        )
