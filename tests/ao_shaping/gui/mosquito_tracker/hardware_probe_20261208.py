"""短时真机验证：mosquito_tracker 的 sources → detector → worker → UI 读数链路。

每一轮打开相机后立即 ``try/finally`` 关闭；直接采集阶段结束并确认句柄释放后才进入
worker 阶段。脚本只做短采集，不碰 SLM / 激光。

任一硬判据失败都会打印 ``CHECK FAIL`` 并以非零退出；不重试。

用法::

    .venv\\Scripts\\python.exe tests/ao_shaping/gui/mosquito_tracker/hardware_probe_20261208.py \
        --kind usb --target 0 --frames 16 --bg-frames 12 --worker-seconds 2
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
import time

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectorPipeline,
    with_bg_frames,
)
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    RealCameraSource,
)
from ao_shaping.gui.mosquito_tracker.ui import MosquitoMonitorWindow
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker


class ProbeFailure(RuntimeError):
    """任一硬判据失败；main 捕获后以非零退出。"""


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def require(condition: bool, message: str, failures: list[str]) -> None:
    """记录硬判据；失败时打印 CHECK FAIL（继续收集其余判据后统一抛错）。"""
    if condition:
        return
    print(f"[{stamp()}] CHECK FAIL {message}")
    failures.append(message)


def probe_reader(spec: CameraSourceSpec, frames_n: int, bg_n: int) -> None:
    """直连 RealCameraSource，验证真实帧 shape/dtype/曝光 + 冻结背景检测。"""
    failures: list[str] = []
    source = RealCameraSource(spec)
    opened = False
    images: list[np.ndarray] = []
    times: list[float] = []
    exposure_ms: float | None = None
    try:
        t0 = time.perf_counter()
        source.open()
        opened = True
        print(
            f"[{stamp()}] OPEN ok {spec.describe()} "
            f"elapsed={time.perf_counter()-t0:.3f}s"
        )
        for index in range(frames_n):
            t1 = time.perf_counter()
            frame = source.read()
            times.append(time.perf_counter() - t1)
            if frame is None:
                print(f"[{stamp()}] READ {index}: None")
                continue
            images.append(np.asarray(frame, dtype=np.uint8).copy())
        # 曝光读取必须在句柄仍打开时完成（close 后 _camera 为 None）。
        exposure_ms = source.exposure_ms()
        print(f"[{stamp()}] EXPOSURE readback_ms={exposure_ms}")
        if images:
            first = images[0]
            print(
                f"[{stamp()}] FRAME shape={first.shape} dtype={first.dtype} "
                f"n={len(images)}/{frames_n} "
                f"read_ms_mean={1000*float(np.mean(times)):.1f}"
            )
            print(
                "FRAME stats "
                f"min={int(first.min())} max={int(first.max())} "
                f"mean={float(first.mean()):.2f} "
                f"tail_mean={float(images[-1].mean()):.2f}"
            )

            usable_bg = min(bg_n, len(images))
            pipeline = DetectorPipeline(with_bg_frames(DEFAULT_CONFIG, usable_bg))
            background = pipeline.set_background(images[:usable_bg])
            print(
                f"BACKGROUND frozen shape={background.image.shape} "
                f"dtype={background.image.dtype} frames={usable_bg}"
            )
            confirmed_total = 0
            target_total = 0
            invalid_total = 0
            for offset, frame in enumerate(images[usable_bg:], start=usable_bg):
                analysis = pipeline.analyze(frame, offset)
                confirmed_total += len(analysis.confirmed)
                target_total += analysis.target is not None
                invalid_total += not analysis.valid
                print(
                    f"ANALYZE frame={offset} valid={analysis.valid} "
                    f"reason={analysis.invalid_reason!r} "
                    f"detections={len(analysis.detections)} "
                    f"confirmed={len(analysis.confirmed)} "
                    f"target={analysis.target_as_dict()} "
                    f"delta={analysis.delta} center={analysis.center}"
                )
            print(
                f"DETECT summary confirmed_total={confirmed_total} "
                f"target_frames={target_total} "
                f"invalid_frames={invalid_total} "
                f"analyzed={max(0, len(images)-usable_bg)}"
            )
    except Exception as exc:  # 硬件失败原样报告，不重试
        print(f"[{stamp()}] READER ERROR {type(exc).__name__}: {exc}")
        failures.append(f"reader exception {type(exc).__name__}: {exc}")
    finally:
        handle = getattr(source, "_camera", None)
        source.close()
        remaining = getattr(source, "_camera", None)
        released = handle is not None and remaining is None
        print(
            f"[{stamp()}] CLOSE reader opened={opened} "
            f"handle_released={released}"
        )
        require(released, "reader handle_released 必须为 True", failures)

    require(opened, "reader 打开成功", failures)
    require(
        len(images) == frames_n,
        f"reader 有效帧数 {len(images)}/{frames_n}",
        failures,
    )
    require(
        exposure_ms is not None and exposure_ms > 0,
        f"reader exposure_ms 非 None 且 >0（实际 {exposure_ms}）",
        failures,
    )
    require(frames_n > bg_n, f"frames({frames_n}) 必须大于 bg-frames({bg_n})", failures)
    if images:
        first = images[0]
        require(
            first.ndim == 2 and first.dtype == np.uint8 and min(first.shape) > 0,
            f"reader 帧 shape/dtype 合法（实际 shape={first.shape} dtype={first.dtype}）",
            failures,
        )
        require(
            all(
                image.shape == first.shape and image.dtype == np.uint8
                for image in images
            ),
            "reader 全部帧 shape/dtype 一致且为 uint8 灰度",
            failures,
        )
    if failures:
        raise ProbeFailure("; ".join(failures))


def wait_for(predicate, timeout_s: float, what: str) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    print(f"[{stamp()}] TIMEOUT waiting {what}")
    return False


def probe_worker(
    spec: CameraSourceSpec, bg_n: int, seconds: float, app: QApplication
) -> None:
    """同一 worker 连续 connect/stop 两轮，读取界面标签与线程快照。"""
    failures: list[str] = []
    worker = TrackerWorker(with_bg_frames(DEFAULT_CONFIG, bg_n))
    window = MosquitoMonitorWindow(worker)
    window.show()
    app.processEvents()
    try:
        for round_index in (1, 2):
            print(f"[{stamp()}] WORKER round={round_index} connect")
            worker.connect(spec)
            if not wait_for(
                lambda: worker.status().state in {"running", "error"},
                15.0,
                "running/error",
            ):
                failures.append(f"round {round_index}: 等待 running/error 超时")
                break
            status = worker.status()
            print(
                f"[{stamp()}] WORKER status={status.state!r} "
                f"message={status.message!r} generation={status.generation} "
                f"exposure_ms={status.exposure_ms} "
                f"background={status.background_frames}/{status.background_target}"
            )
            if status.state != "running":
                failures.append(
                    f"round {round_index}: 未进入 running（state={status.state!r} "
                    f"message={status.message!r}）"
                )
                break
            require(
                status.exposure_ms is not None and status.exposure_ms > 0,
                f"round {round_index}: worker exposure_ms 非 None 且 >0"
                f"（实际 {status.exposure_ms}）",
                failures,
            )

            time.sleep(seconds)
            window.refresh_from_worker()
            latest = worker.latest()
            print(
                f"[{stamp()}] UI labels status={window.status_value.text()!r} "
                f"center={window.center_value.text()!r} "
                f"target={window.target_value.text()!r} "
                f"target_state={window.target_state.text()!r} "
                f"dx={window.delta_x_value.text()!r} "
                f"dy={window.delta_y_value.text()!r}"
            )
            if latest is None:
                print("WORKER latest=None")
            else:
                analysis = latest.analysis
                print(
                    f"WORKER frame seq={latest.sequence} "
                    f"frame_index={analysis.frame_index} "
                    f"valid={analysis.valid} center={analysis.center} "
                    f"target={analysis.target_as_dict()} "
                    f"delta={analysis.delta} "
                    f"fps={latest.fps:.2f} exposure_ms={latest.exposure_ms}"
                )
            require(latest is not None, f"round {round_index}: 运行中必须已有最新帧", failures)

            generation_before = worker.generation()
            worker.disconnect()
            if not wait_for(
                lambda: worker.status().state == "disconnected"
                and worker.latest() is None,
                8.0,
                "disconnected",
            ):
                failures.append(f"round {round_index}: 等待 disconnected 超时")
                break
            window.refresh_from_worker()
            generation_after = worker.generation()
            center = window.center_value.text()
            target = window.target_value.text()
            dx = window.delta_x_value.text()
            dy = window.delta_y_value.text()
            print(
                f"[{stamp()}] STOP labels status={window.status_value.text()!r} "
                f"center={center!r} target={target!r} "
                f"dx={dx!r} dy={dy!r} "
                f"generation {generation_before}->{generation_after}"
            )
            require(
                generation_after > generation_before,
                f"round {round_index}: 停止后 generation 必须递增"
                f"（{generation_before}->{generation_after}）",
                failures,
            )
            require(
                worker.latest() is None,
                f"round {round_index}: 停止后 latest 必须为 None",
                failures,
            )
            require(
                center == "--" and target == "--" and dx == "--" and dy == "--",
                f"round {round_index}: 停止后读数必须清空"
                f"（center={center!r} target={target!r} dx={dx!r} dy={dy!r}）",
                failures,
            )
    except Exception as exc:
        print(f"[{stamp()}] WORKER ERROR {type(exc).__name__}: {exc}")
        failures.append(f"worker exception {type(exc).__name__}: {exc}")
    finally:
        worker.shutdown(timeout=8.0)
        thread_alive = worker._thread is not None
        print(f"[{stamp()}] WORKER shutdown done thread_alive={thread_alive}")
        require(thread_alive is False, "worker 结束后 thread_alive 必须为 False", failures)
        require(worker.latest() is None, "worker shutdown 后 latest 必须为 None", failures)
    if failures:
        raise ProbeFailure("; ".join(failures))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, help="daheng / usb")
    parser.add_argument("--target", required=True, help="相机索引（RTSP 时为 URL）")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--bg-frames", type=int, default=12)
    parser.add_argument("--worker-seconds", type=float, default=2.0)
    args = parser.parse_args()

    spec = CameraSourceSpec(args.kind, args.target)
    print(f"[{stamp()}] START spec={spec.describe()} qt={os.environ['QT_QPA_PLATFORM']}")
    app = QApplication.instance() or QApplication([])
    try:
        probe_reader(spec, args.frames, args.bg_frames)
        probe_worker(spec, args.bg_frames, args.worker_seconds, app)
    except ProbeFailure as exc:
        print(f"[{stamp()}] PROBE FAIL {exc}")
        return 1
    print(f"[{stamp()}] DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
