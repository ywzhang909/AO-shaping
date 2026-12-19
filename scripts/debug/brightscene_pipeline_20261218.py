"""亮区/过曝误检与掩膜占比的 pipeline 口径取证（2026-12-18）。

**口径**（父车道核定的测量方式）：

1. ``DetectorPipeline(cfg)``，``cfg = DEFAULT_CONFIG``（不改 enhance_contrast，
   不加任何手动背景增益）；
2. ``rebuild_background(frames[:bg_n])`` 建冻结背景，``bg_n`` 取
   ``DEFAULT_CONFIG.bg_frames`` 与帧数的较小者；
3. 自 ``bg_n`` 起逐帧 ``analyze(frame, i, fps=..., want_processed=True)``；
4. 统计
   - ``mask% = (processed == 255).mean() * 100``，给出 mean / p50 / p95；
   - 检测帧数 = ``len(analysis.detections) > 0`` 的帧数；
   - 亮区误检连通域数 = 检测质心落在「背景亮区」内的个数，亮区定义为
     ``bg.image >= bg_bright_max - 8``（含灯晕过渡带）；
   - 过曝误检数 = 检测质心处背景 ``>= bg_bright_max``。
5. 真值：相邻帧 ``|I_t - I_{t-1}| >= 25`` 且面积 ``>= 9`` 的连通域质心，检测在
   6 px 内算命中，给出命中帧数与命中率。

复跑::

    & .\\.venv\\Scripts\\python.exe scripts/debug/brightscene_pipeline_20261218.py ^
        --video avi --tag before

产物写 ``data/debug/brightscene_<YYYYMMDD>/<tag>.json``，脚本本体随仓库保存。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    DetectorPipeline,
    DetectionConfig,
    with_bg_frames,
)

AVI = Path("D:/Projects/laser-mosquito-kill/datasets/mosquito/_2026-12-01_18_23_43_476.avi")
VIDEOS = {"avi": AVI}


def load_gray(path: Path, limit: int) -> tuple[np.ndarray, float]:
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    while len(frames) < limit:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame)
    cap.release()
    return np.stack(frames), fps


def truth_centroids(frame: np.ndarray, prev: np.ndarray) -> list[tuple[float, float]]:
    diff = np.abs(frame.astype(np.int16) - prev.astype(np.int16)).astype(np.uint8)
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(
        (diff >= 25).astype(np.uint8), connectivity=8
    )
    return [
        (float(cents[i][0]), float(cents[i][1]))
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] >= 9
    ]


def evaluate(
    frames: np.ndarray,
    cfg: DetectionConfig,
    fps: float | None,
    label: str,
    bg_n_override: int | None = None,
) -> dict:
    # 短验证片段不能照搬实机 6s 预卷（``bg_frames=360``）：那样会吃掉几乎整段素材，
    # 评测窗口塌缩到 1 帧。默认口径「尽量少的预卷 + 尽量多的评测帧」：预卷取
    # ``bg_min_frames``（该配置自身声明的最小可用预卷）与片段长度的 1/6 中较大者，
    # 但不超过片段长度的一半，确保留下足够评测窗口。
    # ``bg_n_override`` 用于显式指定预卷帧数——当探查过片段内容、找到真正平坦的
    # 预卷窗口时（本片段是 0-63 帧），优先于通用启发式，避免背景冻结在漂移区。
    if bg_n_override is not None:
        bg_n = max(int(cfg.bg_min_frames), min(int(bg_n_override), len(frames) - 1))
    else:
        reserve = max(int(cfg.bg_min_frames), len(frames) // 6)
        bg_n = max(int(cfg.bg_min_frames), min(reserve, len(frames) // 2))
    cfg = with_bg_frames(cfg, bg_n)
    # 背景重建按宿主约定重建：``analyze()`` 在跳变/漂移且连续稳帧达到阈值后置
    # ``exposure_recovery_ready``，并把该帧判为无效（invalid_reason 带「重建背景」）。
    # 宿主（worker.py）随后**丢弃旧管线、新建 DetectorPipeline、以之后的帧重新
    # 累积新背景**，而不是复用旧背景。这里严格照做，否则一次跳变就把后面所有帧
    # 都卡在守卫里，量不到任何跳变期间的检测结果。
    pipeline = DetectorPipeline(cfg)
    bg = pipeline.set_background(frames[:bg_n])
    bright = bg.image >= max(0, cfg.bg_bright_max - 8)
    saturated = bg.image >= cfg.bg_bright_max
    occ: list[float] = []
    det_frames = 0
    bright_comps = 0
    sat_comps = 0
    samples: list[dict] = []
    truth_frames = 0
    hit_frames = 0
    hit_in_bright = 0
    invalid_frames = 0
    rebuilds = 0
    prev = frames[bg_n - 1]
    idx = bg_n
    while idx < len(frames):
        frame = frames[idx]
        analysis = pipeline.analyze(frame, idx, fps=fps, want_processed=True)
        mask = analysis.processed
        if not analysis.valid or mask is None:
            # 曝光跳变/漂移帧：analyze() 按设计不产出 processed 掩膜与检测，
            # 不计入掩膜占比统计，但仍计入真值扫描（避免错过该帧内的真实目标）。
            invalid_frames += 1
            truth = truth_centroids(frame, prev)
            prev = frame
            if truth:
                truth_frames += 1
            if pipeline.exposure_recovery_ready:
                # 与 worker.py 一致：丢弃旧管线，用之后的帧重建背景再继续。
                nxt = idx + 1
                if nxt + bg_n > len(frames):
                    break  # 剩余帧不足以重建背景，评测到此为止
                pipeline = DetectorPipeline(cfg)
                bg = pipeline.set_background(frames[nxt : nxt + bg_n])
                bright = bg.image >= max(0, cfg.bg_bright_max - 8)
                saturated = bg.image >= cfg.bg_bright_max
                rebuilds += 1
                prev = frames[nxt + bg_n - 1]
                idx = nxt + bg_n
                continue
            idx += 1
            continue
        occ.append(float((mask == 255).mean() * 100.0))
        dets = analysis.detections
        if dets:
            det_frames += 1
        for det in dets:
            x, y = int(round(det.cx)), int(round(det.cy))
            if not (0 <= y < bright.shape[0] and 0 <= x < bright.shape[1]):
                continue
            if saturated[y, x]:
                sat_comps += 1
            elif bright[y, x]:
                bright_comps += 1
            if (saturated[y, x] or bright[y, x]) and len(samples) < 300:
                samples.append(
                    {
                        "frame": idx,
                        "cx": det.cx,
                        "cy": det.cy,
                        "bg": int(bg.image[y, x]),
                        "area": det.area,
                        "score": det.score,
                    }
                )
        truth = truth_centroids(frame, prev)
        prev = frame
        if truth:
            truth_frames += 1
            hit_pts = [
                (tx, ty)
                for tx, ty in truth
                if any(abs(d.cx - tx) <= 6 and abs(d.cy - ty) <= 6 for d in dets)
            ]
            if hit_pts:
                hit_frames += 1
                if any(
                    bright[int(round(ty)), int(round(tx))] for tx, ty in hit_pts
                ):
                    hit_in_bright += 1
    arr = np.array(occ) if occ else np.zeros(1)
    frames_n = len(arr)
    return {
        "label": label,
        "video_frames": int(len(frames)),
        "bg_frames_used": bg_n,
        "evaluated_frames": frames_n,
        "invalid_frames": invalid_frames,
        "background_rebuilds": rebuilds,
        "frame_hw": list(frames.shape[1:]),
        "fps": fps,
        "bg_stats": {
            "mean": round(float(bg.image.mean()), 3),
            "p50": int(np.median(bg.image)),
            "p99": int(np.percentile(bg.image, 99)),
            "max": int(bg.image.max()),
            "bright_frac": round(float(bright.mean()), 4),
            "saturated_frac": round(float(saturated.mean()), 4),
            "noise_sigma": round(float(bg.noise_sigma), 3),
        },
        "frame_mean_first_last": [
            round(float(frames[bg_n].mean()), 3),
            round(float(frames[-1].mean()), 3),
        ],
        "mask_pct": {
            "mean": round(float(arr.mean()), 3),
            "p50": round(float(np.median(arr)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "max": round(float(arr.max()), 3),
        },
        "detection_frames": det_frames,
        "detection_frame_frac": round(det_frames / frames_n, 4),
        "bright_false_components": bright_comps,
        "bright_false_per_frame": round(bright_comps / frames_n, 4),
        "saturated_false_components": sat_comps,
        "truth_frames": truth_frames,
        "hit_frames": hit_frames,
        "hit_rate": round(hit_frames / truth_frames, 4) if truth_frames else 0.0,
        "hit_frames_in_bright": hit_in_bright,
        "samples": samples,
        "config": {
            "thr": cfg.thr,
            "raw_floor": cfg.raw_floor,
            "headroom_min": cfg.headroom_min,
            "noise_floor_k": cfg.noise_floor_k,
            "min_area": cfg.min_area,
            "bg_bright_max": cfg.bg_bright_max,
            "enhance_contrast": cfg.enhance_contrast,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="avi", choices=sorted(VIDEOS))
    ap.add_argument("--frames", type=int, default=360)
    ap.add_argument("--tag", default="before")
    ap.add_argument("--out", default="data/debug/brightscene_20261218")
    ap.add_argument(
        "--bg-frames",
        type=int,
        default=None,
        help="显式指定预卷帧数（探查片段后手工确认的平坦窗口），覆盖通用启发式",
    )
    args = ap.parse_args()

    frames, fps = load_gray(VIDEOS[args.video], args.frames)
    cfg = DEFAULT_CONFIG
    result = evaluate(
        frames, cfg, fps if fps > 0 else None, f"{args.video}_{args.tag}", bg_n_override=args.bg_frames
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    (out / f"{args.video}_{args.tag}.json").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
