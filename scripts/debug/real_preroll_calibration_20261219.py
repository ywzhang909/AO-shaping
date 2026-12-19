"""真实相机（MiiCam）预卷标定整包验证：从当前工作曝光直接开始预卷冻结背景。

只跑无需用户操作的预卷部分（``do_dark=False``，暗场留到有遮光盖时另采）。
验证点：
1. 相机连接后进入背景/运行态，以当前工作曝光直接累积冻结背景，不改曝光；
2. 预卷落定后 ``last_preroll_result()`` 给出
   ``ok / exposure_ms / background_frames``；
3. 标定期间预览不阻塞：逐拍统计 ``take_preview()`` 取到新帧的节拍数；
4. 现场场景亮度采样（max / mean / 饱和占比），供判断 ``frame_bright_max=200``
   在真实场景上是否足够（真蚊虫本体灰度标定仍需单独素材，此点只记录数据）。
5. 相机用毕关闭并释放（``shutdown`` 后确认线程退出）。

产物：``data/debug/real_preroll_20261219/run.json``。

用法（仓库根，使用仓库 .venv）：
    .venv\\Scripts\\python.exe scripts\\debug\\real_preroll_calibration_20261219.py
    [--kind miicam] [--target 0]
    [--bg-frames N] [--timeout 180]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ao_shaping.gui.mosquito_tracker.detector import DEFAULT_CONFIG, with_bg_frames
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    RealCameraSource,
)
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker


def _scene_stats(frames: list[np.ndarray]) -> dict[str, float]:
    """一组灰度帧的 max / mean / 饱和占比（>=250）汇总。"""
    if not frames:
        return {"max": 0.0, "mean": 0.0, "sat_frac": 0.0}
    stacked = np.stack([np.asarray(f, dtype=np.uint8) for f in frames])
    return {
        "max": float(stacked.max()),
        "mean": float(stacked.mean(dtype=np.float64)),
        "sat_frac": float(np.count_nonzero(stacked >= 250) / stacked.size),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", default="miicam", help="相机类型（默认 miicam）")
    ap.add_argument("--target", default="0", help="相机索引（默认 0）")
    ap.add_argument("--bg-frames", type=int, default=None, help="预卷背景帧数（默认配置 360）")
    ap.add_argument("--timeout", type=float, default=180.0, help="整包超时（秒）")
    args = ap.parse_args()

    out_dir = Path("data/debug/real_preroll_20261219")
    out_dir.mkdir(parents=True, exist_ok=True)

    config = (
        with_bg_frames(DEFAULT_CONFIG, args.bg_frames)
        if args.bg_frames is not None
        else DEFAULT_CONFIG
    )
    spec = CameraSourceSpec(kind=args.kind, target=args.target)
    worker = TrackerWorker(
        config=config,
        source_factory=lambda s: RealCameraSource(s),
    )

    log: dict[str, object] = {
        "kind": args.kind,
        "target": args.target,
        "bg_frames": args.bg_frames,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "steps_seen": [],
        "preview_frames_seen": 0,
    }

    try:
        # 1) 连接并等待进入采集状态。
        worker.connect(spec)
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            st = worker.status()
            if st.state in ("background", "running") and st.frames_processed > 3:
                break
            time.sleep(0.2)
        st0 = worker.status()
        log["connect_state"] = st0.state
        log["initial_exposure_ms"] = st0.exposure_ms
        log["initial_frames_processed"] = st0.frames_processed
        if st0.state not in ("background", "running"):
            log["error"] = f"相机未进入采集态：{st0.state} / {st0.message}"
            log["ok"] = False
            return _emit(out_dir, log)

        # 2) 现场场景亮度采样（标定前、初始曝光下）。
        pre_frames: list[np.ndarray] = []
        for _ in range(6):
            f = worker.take_preview()
            if f is not None:
                pre_frames.append(f.frame)
            time.sleep(0.12)
        log["scene_before"] = _scene_stats(pre_frames)

        # 3) 请求预卷标定（从当前工作曝光直接开始预卷背景），并逐拍观察进度与预览流量。
        worker.request_preroll_calibration(
            bg_frames=args.bg_frames,
            do_dark=False,
        )
        t0 = time.monotonic()
        last_step = None
        result = None
        preview_times: list[float] = []
        timeline: list[dict[str, object]] = []
        last_seq: object = None
        preview_examples: list[dict[str, object]] = []
        while time.monotonic() - t0 < args.timeout:
            now = round(time.monotonic() - t0, 3)
            prog = worker.preroll_progress()
            if prog.step != last_step:
                last_step = prog.step
                log["steps_seen"].append(
                    {
                        "t_s": round(now, 2),
                        "step": prog.step,
                        "step_index": prog.step_index,
                        "step_count": prog.step_count,
                        "frame_index": prog.frame_index,
                        "frame_total": prog.frame_total,
                        "message": prog.message,
                    }
                )
            # 预览槽每拍应持续有新帧（标定不阻塞预览）；记录到达时刻，
            # 由最大间隔判停顿（>1s 即视为预览被标定卡住）。
            f = worker.take_preview()
            new_preview = False
            if f is not None:
                seq = f.sequence
                new_preview = seq != last_seq
                last_seq = seq
                if new_preview:
                    log["preview_frames_seen"] = int(log["preview_frames_seen"]) + 1
                    preview_times.append(now)
                    if len(preview_examples) < 3:
                        preview_examples.append(
                            {
                                "t_s": now,
                                "shape": list(f.frame.shape),
                                "sequence": int(seq) if isinstance(seq, int) else None,
                                "exposure_ms": f.exposure_ms,
                            }
                        )
            st = worker.status()
            timeline.append(
                {
                    "t_s": now,
                    "step": prog.step,
                    "frame_index": prog.frame_index,
                    "frame_total": prog.frame_total,
                    "status_state": st.state,
                    "bg_frames": st.background_frames,
                    "exposure_ms": st.exposure_ms,
                    "preview_seq": int(last_seq) if isinstance(last_seq, int) else None,
                    "new_preview": new_preview,
                }
            )
            result = worker.last_preroll_result()
            if result is not None:
                break
            time.sleep(0.1)

        log["preview_examples"] = preview_examples
        # 压缩时间线：只保留状态/序号变化或预览停顿间隔 >0.5s 的节点。
        squeezed: list[dict[str, object]] = []
        prev_key = None
        prev_t = None
        for row in timeline:
            key = (row["step"], row["status_state"], row["bg_frames"], row["exposure_ms"])
            if (
                key != prev_key
                or (prev_t is not None and row["t_s"] - prev_t > 0.5)
            ):
                squeezed.append(row)
                prev_key = key
                prev_t = row["t_s"]
            else:
                prev_key = key
        log["timeline"] = squeezed[:120]

        log["elapsed_s"] = round(time.monotonic() - t0, 2)
        # 预览停顿还包括「最后一次新帧 → 标定结束」这一段：同步建背景时
        # 最后几秒可能完全无新帧，若只算相邻到达会漏掉这段停顿。
        ended_s = round(time.monotonic() - t0, 3)
        preview_points = [*preview_times, ended_s]
        gaps = [
            b - a for a, b in zip(preview_points, preview_points[1:])
        ] if len(preview_points) >= 2 else []
        log["preview_distinct_times"] = [round(x, 2) for x in preview_times]
        log["preview_max_gap_s"] = round(max(gaps), 3) if gaps else None
        log["preview_gaps_over_1s"] = int(sum(1 for g in gaps if g > 1.0))
        if gaps:
            idx = max(range(len(gaps)), key=lambda i: gaps[i])
            log["preview_max_gap_at_s"] = [
                round(preview_points[idx], 2),
                round(preview_points[idx + 1], 2),
            ]
        if result is None:
            log["ok"] = False
            log["error"] = f"预卷标定在 {args.timeout}s 内未完成"
        else:
            log["ok"] = bool(result.ok)
            log["result_exposure_ms"] = result.exposure_ms
            log["result_background_frames"] = result.background_frames
            log["result_message"] = result.message

        # 4) 收尾状态 + 现场亮度采样（标定后、工作曝光下）。
        st1 = worker.status()
        log["final_state"] = st1.state
        log["final_exposure_ms"] = st1.exposure_ms
        log["final_fps"] = st1.fps
        log["final_frames_processed"] = st1.frames_processed
        log["final_observations"] = st1.observations
        log["final_detected_frames"] = st1.detected_frames
        post_frames: list[np.ndarray] = []
        for _ in range(6):
            f = worker.take_preview()
            if f is not None:
                post_frames.append(f.frame)
            time.sleep(0.12)
        log["scene_after"] = _scene_stats(post_frames)
    except Exception as exc:  # 宽捕获：整包验证失败也要落盘并释放相机
        log["ok"] = False
        log["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        worker.shutdown(timeout=15.0)
        log["shutdown_done"] = True
        log["thread_alive_after_shutdown"] = bool(
            worker._thread is not None and worker._thread.is_alive()
        )
        log["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    return _emit(out_dir, log)


def _emit(out_dir: Path, log: dict[str, object]) -> int:
    out = out_dir / "run.json"
    out.write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(log, ensure_ascii=False, indent=2))
    print(f"\n[written] {out}")
    return 0 if log.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
