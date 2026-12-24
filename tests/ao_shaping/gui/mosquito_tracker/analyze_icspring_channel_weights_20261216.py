"""icspring 彩色原始序列的通道加权离线对比（2026-12-16）。

输入：``hw_out/icspring_color_probe_20261216/raw_bgr_frames.npz``（600 帧
640×480×3 uint8 BGR，CAP_DSHOW 实采，来源见同目录 probe_summary.json）。

对同一原始序列依次应用：原灰度、B/G/R 单通道、等权、暖红、冷蓝、
CNR² 比例权重与自动选择权重，按与 worker 相同的流程（前 90 帧冻结中值背景，
其余 510 帧逐帧检测/跟踪，fps=29.78）输出：
- 每策略 CNR：固定螺丝 ROI 原图对比度 CNR、残差 CNR、自动探针同口径 CNR；
- 检测/跟踪指标：覆盖帧率、目标帧数、唯一 ID 数、ID 切换数、最长漏检、位移分位；
- 逐策略代表帧与原始彩图对照（PNG）、所有数值（JSON/CSV）。

所有输出写到本脚本同级的 ``hw_out/icspring_channel_weights_20261216/``。
脚本只读已存原始帧，不打开任何相机或硬件。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.channels import (
    AUTO_SAMPLE_MAX_FRAMES,
    GRAY_WEIGHTS_BGR,
    ChannelCandidateMetric,
    _auto_candidate_cnr,
    _downsample_samples,
    apply_channel_weights_uint8,
    frame_channel_layout,
    normalize_channel_weights,
    select_auto_channel_weights,
)
from ao_shaping.gui.mosquito_tracker.detector import (
    DEFAULT_CONFIG,
    BackgroundAccumulator,
    DetectorPipeline,
)

HERE = Path(__file__).resolve().parent
RAW = HERE / "hw_out" / "icspring_color_probe_20261216" / "raw_bgr_frames.npz"
PROBE_SUMMARY = RAW.parent / "probe_summary.json"
OUT = HERE / "hw_out" / "icspring_channel_weights_20261216"

BG_FRAMES = 90
FPS = 29.78
#: 抖动脚本钉头模板（x0, y0, x1, y1），作为固定目标 ROI。
TARGET_ROI = (515, 225, 566, 286)

STRATEGIES: tuple[tuple[str, tuple[float, float, float] | None], ...] = (
    ("gray", None),
    ("b", (1.0, 0.0, 0.0)),
    ("g", (0.0, 1.0, 0.0)),
    ("r", (0.0, 0.0, 1.0)),
    ("equal", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
    ("warm_red", (0.15, 0.35, 0.50)),
    ("cool_blue", (0.50, 0.35, 0.15)),
    ("cnr_proportional", (0.31216984854577073, 0.3006560706304285, 0.3871740808238007)),
)


def to_gray(frame: np.ndarray, weights: tuple[float, float, float] | None) -> np.ndarray:
    if weights is None:
        return np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    out = apply_channel_weights_uint8(frame, weights)
    assert out is not None
    return out


def roi_cnr(frames: np.ndarray) -> dict[str, float]:
    """固定螺丝 ROI 对比度 CNR（逐帧计算后取均值）与残差 CNR。"""
    x0, y0, x1, y1 = TARGET_ROI
    roi_mask = np.zeros(frames.shape[1:], dtype=bool)
    roi_mask[y0:y1, x0:x1] = True
    bg_mask = ~roi_mask
    raw_cnrs: list[float] = []
    res_cnrs: list[float] = []
    bg_for_roi = np.median(frames[:BG_FRAMES].astype(np.float32), axis=0)
    for frame in frames.astype(np.float32):
        target_mean = float(frame[roi_mask].mean())
        bg_values = frame[bg_mask]
        raw_cnrs.append((target_mean - float(bg_values.mean())) / (float(bg_values.std()) + 1e-6))
        residual = np.clip(frame - bg_for_roi, 0.0, None)
        res_cnrs.append(
            float(residual[roi_mask].mean()) / (float(residual[bg_mask].std()) + 1e-6)
        )
    return {
        "cnr_raw_mean": float(np.mean(raw_cnrs)),
        "cnr_residual_mean": float(np.mean(res_cnrs)),
    }


def probe_cnr(
    raw_samples: list[np.ndarray], weights: tuple[float, float, float]
) -> float:
    """与自动选择同口径的 CNR（同一活动掩膜、同一 RMS 背景噪声）。"""
    samples = _downsample_samples(raw_samples)
    if len(samples) > AUTO_SAMPLE_MAX_FRAMES:
        idx = np.linspace(0, len(samples) - 1, AUTO_SAMPLE_MAX_FRAMES).round().astype(int)
        samples = [samples[i] for i in idx]
    stack = np.stack(samples, axis=0).astype(np.float32)
    per_channel_bg = np.median(stack, axis=0)
    activity = np.abs(stack - per_channel_bg[None]).mean(axis=0).max(axis=-1)
    threshold = max(3.0 * float(np.median(activity)), 0.2 * float(np.percentile(activity, 99.9)), 1e-3)
    mask = activity >= threshold
    max_pixels = max(16, int(activity.size * 0.25))
    if int(mask.sum()) > max_pixels:
        flat = activity.ravel()
        idx = np.argpartition(flat, -max_pixels)[-max_pixels:]
        mask = np.zeros(flat.size, dtype=bool)
        mask[idx] = True
        mask = mask.reshape(activity.shape)
    cnr, _, _ = _auto_candidate_cnr(stack, weights, mask, ~mask)
    return cnr


def evaluate_strategy(
    name: str,
    weights: tuple[float, float, float] | None,
    raw_frames: np.ndarray,
    raw_samples: list[np.ndarray],
) -> tuple[dict[str, object], list[dict[str, object]], np.ndarray]:
    frames = np.stack([to_gray(raw_frames[i], weights) for i in range(raw_frames.shape[0])])
    cfg = DEFAULT_CONFIG
    acc = BackgroundAccumulator(frames.shape[1:], BG_FRAMES)
    for i in range(BG_FRAMES):
        acc.add(frames[i])
    pipeline = DetectorPipeline(cfg)
    pipeline.adopt_background(acc.build(cfg))
    rows: list[dict[str, object]] = []
    target_ids: list[int | None] = []
    centers: list[tuple[float, float] | None] = []
    observations_count = 0
    for i in range(BG_FRAMES, frames.shape[0]):
        analysis = pipeline.analyze(frames[i], frame_index=i, fps=FPS)
        target = analysis.target
        current_ids = [obs.track_id for obs in analysis.current_confirmations]
        observations_count += len(analysis.current_confirmations)
        if target is not None:
            target_ids.append(target.track_id)
            centers.append((target.cx, target.cy))
        else:
            target_ids.append(None)
            centers.append(None)
        rows.append(
            {
                "frame": i,
                "valid": int(analysis.valid),
                "detections": len(analysis.detections),
                "confirmed": len(analysis.current_confirmations),
                "target_id": "" if target is None else target.track_id,
                "cx": "" if target is None else round(target.cx, 3),
                "cy": "" if target is None else round(target.cy, 3),
                "score": "" if target is None else round(target.score, 4),
                "current_ids": "|".join(str(v) for v in current_ids),
            }
        )
    evaluated = len(rows)
    target_frame_count = sum(1 for t in target_ids if t is not None)
    unique_ids = len({t for t in target_ids if t is not None})
    switches = 0
    last_id: int | None = None
    for tid in target_ids:
        if tid is not None:
            if last_id is not None and tid != last_id:
                switches += 1
            last_id = tid
    max_miss = 0
    miss_run = 0
    for tid in target_ids:
        if tid is None:
            miss_run += 1
            max_miss = max(max_miss, miss_run)
        else:
            miss_run = 0
    step_values: list[float] = []
    prev: tuple[float, float] | None = None
    prev_idx: int | None = None
    for idx, center in enumerate(centers):
        if center is not None and prev is not None and prev_idx is not None:
            if idx == prev_idx + 1:
                step_values.append(float(np.hypot(center[0] - prev[0], center[1] - prev[1])))
        if center is not None:
            prev = center
            prev_idx = idx
    quantiles = (
        np.percentile(step_values, [50, 90, 99]).tolist() if step_values else [0.0, 0.0, 0.0]
    )
    cnr = roi_cnr(frames)
    metric: dict[str, object] = {
        "strategy": name,
        "weights_bgr": None if weights is None else list(weights),
        "cnr_raw_mean": cnr["cnr_raw_mean"],
        "cnr_residual_mean": cnr["cnr_residual_mean"],
        "cnr_probe": probe_cnr(raw_samples, weights or GRAY_WEIGHTS_BGR),
        "frames_evaluated": evaluated,
        "target_frames": target_frame_count,
        "coverage": target_frame_count / evaluated if evaluated else 0.0,
        "confirmed_observations": observations_count,
        "unique_target_ids": unique_ids,
        "target_switches": switches,
        "max_miss_run": max_miss,
        "step_p50_px": float(quantiles[0]),
        "step_p90_px": float(quantiles[1]),
        "step_p99_px": float(quantiles[2]),
        "step_max_px": float(max(step_values)) if step_values else 0.0,
        "gate_rejections": pipeline.gate_rejections,
        "static_rejections": pipeline.static_rejections,
        "static_track_ends": pipeline.static_track_ends,
    }
    return metric, rows, frames


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = np.load(RAW)
    raw_frames = raw["frames"]
    assert raw_frames.ndim == 4 and raw_frames.shape[-1] == 3
    channels, order = frame_channel_layout(raw_frames[0])
    probe = json.loads(PROBE_SUMMARY.read_text(encoding="utf-8")) if PROBE_SUMMARY.exists() else {}

    sample_indices = np.linspace(0, BG_FRAMES - 1, 24).round().astype(int)
    raw_samples = [raw_frames[i] for i in sample_indices]
    auto = select_auto_channel_weights(raw_samples)
    auto_weights = auto.weights_bgr if auto.weights_bgr is not None else None
    auto_strategy = ("auto", auto_weights)

    metrics: list[dict[str, object]] = []
    all_rows: dict[str, list[dict[str, object]]] = {}
    frames_cache: dict[str, np.ndarray] = {}
    strategies = list(STRATEGIES)
    if auto_strategy[0] not in [s[0] for s in strategies]:
        strategies.append(auto_strategy)
    for name, weights in strategies:
        print(f"=== {name} weights={weights}", flush=True)
        metric, rows, frames = evaluate_strategy(name, weights, raw_frames, raw_samples)
        metrics.append(metric)
        all_rows[name] = rows
        frames_cache[name] = frames
        with (OUT / f"frames_{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"coverage={metric['coverage']:.4f} targets={metric['target_frames']} "
            f"ids={metric['unique_target_ids']} switches={metric['target_switches']} "
            f"cnr_raw={metric['cnr_raw_mean']:.3f} cnr_res={metric['cnr_residual_mean']:.3f} "
            f"cnr_probe={metric['cnr_probe']:.3f}",
            flush=True,
        )

    summary = {
        "source": str(RAW),
        "source_shape": list(raw_frames.shape),
        "source_layout": {"channels": channels, "order": order, "dtype": str(raw_frames.dtype)},
        "probe_summary": probe,
        "bg_frames": BG_FRAMES,
        "fps": FPS,
        "target_roi_xyxy": list(TARGET_ROI),
        "auto_selection": auto.as_dict(),
        "strategies": metrics,
    }
    (OUT / "channel_weights_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 候选指标长表，便于对比排序。
    candidate_rows: list[dict[str, object]] = []
    for cand in auto.candidates:
        item = cand.as_dict()
        item["selected"] = int(cand.name == auto.selected)
        candidate_rows.append(item)
    with (OUT / "channel_weights_candidates.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["name", "weights_bgr", "cnr", "signal", "noise", "selected"],
        )
        writer.writeheader()
        writer.writerows(candidate_rows)

    # 代表帧对照图：原始 BGR 与各策略灰度（带固定 ROI 框）。
    pick = (BG_FRAMES + 20, BG_FRAMES + 200, BG_FRAMES + 400)
    tiles: list[np.ndarray] = []
    x0, y0, x1, y1 = TARGET_ROI
    color = raw_frames[pick[1]].copy()
    cv2.rectangle(color, (x0, y0), (x1, y1), (0, 255, 0), 1)
    cv2.putText(color, "raw BGR", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    tiles.append(color)
    for name, _ in strategies:
        gray = frames_cache[name][pick[1]]
        tile = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(tile, (x0, y0), (x1, y1), (0, 255, 0), 1)
        cv2.putText(tile, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        tiles.append(tile)
    cols = 5
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(OUT / "channel_weights_comparison.png"), grid)

    for idx in pick:
        cv2.imwrite(
            str(OUT / f"raw_bgr_frame_{idx:04d}.png"),
            raw_frames[idx],
        )
        for name in ("gray", "auto"):
            cv2.imwrite(
                str(OUT / f"gray_{name}_frame_{idx:04d}.png"),
                frames_cache[name][idx],
            )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
