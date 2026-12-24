"""只读回放离轴光瞳门控闭环真机成功批的ABBA原始帧并复算关键指标。

本脚本不打开任何设备、不修改原始数据，只从已落盘的``stage234``原始帧中读取
每个形状的开环块（A1/A2）与闭环块（B1/B2）首帧，按``offaxis_roi``库的统一口径
复算核心区变异系数、目标Pearson相关系数、窗口能量占比、窗口超额能量与峰值，
并给出闭环相对开环的比值。重复帧完整中位数见同目录``record.json``，本脚本只
复算单帧块中位数，两者统计样本不同，不互相替代。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.utils.image.offaxis_roi import (
    TargetSpec,
    build_target_mask,
    evaluate_roi_metrics,
)

DEFAULT_RAW_DIR = (
    ROOT
    / "data"
    / "debug"
    / "dynamic_closed_loop_20261223"
    / "stage234_20261223T125302Z"
    / "raw"
)
SHAPES = ("square", "circle", "cross", "star")
ROI_SIZE = 512
TARGET_HALF_PX = 75.0
OPEN_TAGS = ("abba_A1", "abba_A2")
CLOSED_TAGS = ("abba_B1", "abba_B2")
METRIC_FIELDS = (
    "core_cv_bgsub",
    "target_pearson_roi",
    "ee_window",
    "total_excess",
    "peak",
    "roi_snr",
)


def _median_block(
    frames: list[np.ndarray], target: np.ndarray, core: np.ndarray
) -> dict[str, float]:
    metrics = [evaluate_roi_metrics(frame, target, core) for frame in frames]
    return {
        field: float(np.median([getattr(item, field) for item in metrics]))
        for field in METRIC_FIELDS
    }


def replay(raw_dir: Path) -> dict[str, Any]:
    """复算四种形状的开环/闭环单帧块中位数及相对比值。"""
    rows: dict[str, dict[str, Any]] = {}
    for shape in SHAPES:
        target, core = build_target_mask(
            TargetSpec(shape=shape, half_w_px=TARGET_HALF_PX, half_h_px=TARGET_HALF_PX),
            ROI_SIZE,
            ROI_SIZE,
        )
        open_frames = [np.load(raw_dir / f"s2_{shape}_{tag}.npy") for tag in OPEN_TAGS]
        closed_frames = [
            np.load(raw_dir / f"s2_{shape}_{tag}.npy") for tag in CLOSED_TAGS
        ]
        open_med = _median_block(open_frames, target, core)
        closed_med = _median_block(closed_frames, target, core)
        rows[shape] = {
            "open": open_med,
            "closed": closed_med,
            "cv_reduction_pct": 100.0
            * (open_med["core_cv_bgsub"] - closed_med["core_cv_bgsub"])
            / open_med["core_cv_bgsub"],
            "pearson_gain": closed_med["target_pearson_roi"]
            - open_med["target_pearson_roi"],
            "excess_ratio": closed_med["total_excess"] / open_med["total_excess"],
            "peak_ratio": closed_med["peak"] / open_med["peak"],
            "ee_delta": closed_med["ee_window"] - open_med["ee_window"],
        }
    return {
        "raw_dir": str(raw_dir),
        "roi_size": ROI_SIZE,
        "target_half_px": TARGET_HALF_PX,
        "rows": rows,
    }


def _ranges(result: dict[str, Any]) -> dict[str, list[float]]:
    rows = [result["rows"][shape] for shape in SHAPES]
    return {
        "open_cv": [
            min(r["open"]["core_cv_bgsub"] for r in rows),
            max(r["open"]["core_cv_bgsub"] for r in rows),
        ],
        "closed_cv": [
            min(r["closed"]["core_cv_bgsub"] for r in rows),
            max(r["closed"]["core_cv_bgsub"] for r in rows),
        ],
        "open_pearson": [
            min(r["open"]["target_pearson_roi"] for r in rows),
            max(r["open"]["target_pearson_roi"] for r in rows),
        ],
        "closed_pearson": [
            min(r["closed"]["target_pearson_roi"] for r in rows),
            max(r["closed"]["target_pearson_roi"] for r in rows),
        ],
        "closed_ee": [
            min(r["closed"]["ee_window"] for r in rows),
            max(r["closed"]["ee_window"] for r in rows),
        ],
        "excess_ratio": [
            min(r["excess_ratio"] for r in rows),
            max(r["excess_ratio"] for r in rows),
        ],
        "peak_ratio": [
            min(r["peak_ratio"] for r in rows),
            max(r["peak_ratio"] for r in rows),
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="只读回放离轴闭环ABBA原始帧并复算关键指标"
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="stage234原始帧目录"
    )
    parser.add_argument("--json", action="store_true", help="以纯JSON输出完整结果")
    args = parser.parse_args(argv)
    if not args.raw_dir.is_dir():
        logger.error("原始帧目录不存在：{}", args.raw_dir)
        return 2
    result = replay(args.raw_dir)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    for shape in SHAPES:
        row = result["rows"][shape]
        logger.info(
            "{} 开环CV={:.4f} 闭环CV={:.4f} 开环Pearson={:.4f} 闭环Pearson={:.4f} "
            "闭环EE={:.4f} 超额能量比={:.4f} 峰值比={:.4f}",
            shape,
            row["open"]["core_cv_bgsub"],
            row["closed"]["core_cv_bgsub"],
            row["open"]["target_pearson_roi"],
            row["closed"]["target_pearson_roi"],
            row["closed"]["ee_window"],
            row["excess_ratio"],
            row["peak_ratio"],
        )
    ranges = _ranges(result)
    logger.info(
        "汇总 开环CV={:.3f}–{:.3f} 闭环CV={:.3f}–{:.3f} 开环Pearson={:.3f}–{:.3f} "
        "闭环Pearson={:.3f}–{:.3f} 闭环EE={:.3f}–{:.3f} 超额能量比={:.3f}–{:.3f} 峰值比={:.3f}–{:.3f}",
        *ranges["open_cv"],
        *ranges["closed_cv"],
        *ranges["open_pearson"],
        *ranges["closed_pearson"],
        *ranges["closed_ee"],
        *ranges["excess_ratio"],
        *ranges["peak_ratio"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
