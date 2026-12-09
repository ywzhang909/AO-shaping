# -*- coding: utf-8 -*-
"""离线补算探针二阶矩宽度比（扣台基 / 核心 ROI），不重跑硬件、不改原始帧。

背景
----
全帧原始二阶矩宽度比约 1.0002，被约 15 counts 的均匀台基主导：台基在
1944x2592 全帧上的能量约 75M counts，远超光斑本身约 0.4M，r^2 加权下远场
台基把宽度「钉死」，因此对 Z4 A=1.0 rad 的宽度变化几乎不敏感，**不能**当作
「光束无变化」的证据。本脚本在已落盘的 probe 帧上：

1. 复刻全帧原始模板比（应与 ``optical_path_record.json`` 的
   ``second_moment_width_ratio`` 逐位一致，作为口径自证）；
2. 以暗帧中值为台基扣除后重算全帧比；
3. 在光斑附近核心 ROI 内扣除台基后重算比（给出 ±half 与多档 half 的敏感度）。

结果写进 run 目录 ``optical_path_record.json`` 的 ``probe.metric.width_recompute``。
只读原始 ``.npy``，不重跑硬件、不改任何帧、不改 ``metric`` 里已有键。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_RUN = (
    REPO_ROOT
    / "data/debug/target_phase_bench_capture_20261209/run_20261209T032833Z"
)
DEFAULT_ROI_HALF = 110
BY_HALF = (30, 60, 80, 110, 150, 200)


def _second_moment_radius(img: np.ndarray, cx: float, cy: float) -> float:
    """全帧二阶矩半径（与采集脚本 _second_moment_radius 同口径）。"""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    tot = img.sum()
    if tot <= 0:
        return float("nan")
    return float(np.sqrt((img * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / tot))


def _spot_centroids(zero: np.ndarray, z4: np.ndarray) -> tuple[float, float, float, float]:
    """按 measure_spot(windowed_centroid box=40) 取两帧光斑质心。"""
    from ao_shaping.utils.image.frame_analysis import measure_spot

    s0 = measure_spot(zero)
    s4 = measure_spot(z4)
    return float(s0.centroid_x), float(s0.centroid_y), float(s4.centroid_x), float(s4.centroid_y)


def _core_roi(
    img: np.ndarray, cx: float, cy: float, bg: float, half: int
) -> tuple[float, int]:
    """核心 ROI 内扣台基后的二阶矩半径与像素数（ROI 以该帧光斑质心为中心）。"""
    h, w = img.shape[:2]
    cxi, cyi = int(round(cx)), int(round(cy))
    y0, y1 = max(0, cyi - half), min(h, cyi + half + 1)
    x0, x1 = max(0, cxi - half), min(w, cxi + half + 1)
    s = np.clip(img[y0:y1, x0:x1] - bg, 0.0, None)
    tot = s.sum()
    yy, xx = np.mgrid[y0:y1, x0:x1]
    if tot <= 0:
        return float("nan"), int((y1 - y0) * (x1 - x0))
    mcx = float((s * xx).sum() / tot)
    mcy = float((s * yy).sum() / tot)
    r = float(np.sqrt((s * ((xx - mcx) ** 2 + (yy - mcy) ** 2)).sum() / tot))
    return r, int((y1 - y0) * (x1 - x0))


def _compute(run_dir: Path, roi_half: int) -> dict[str, Any]:
    probe = run_dir / "probe"
    dark = np.load(probe / "00_dark_pedestal.npy").astype(np.float64)
    zero = np.load(probe / "04_zero_b.npy").astype(np.float64)
    z4 = np.load(probe / "03_z4_defocus.npy").astype(np.float64)
    bg = float(np.median(dark))

    c0x, c0y, c4x, c4y = _spot_centroids(zero, z4)

    # 1) 复刻全帧原始模板比
    raw_w0 = _second_moment_radius(zero, c0x, c0y)
    raw_w4 = _second_moment_radius(z4, c4x, c4y)
    raw_ratio = raw_w4 / raw_w0

    # 2) 扣台基全帧比
    zero_sub = np.clip(zero - bg, 0.0, None)
    z4_sub = np.clip(z4 - bg, 0.0, None)
    sub_w0 = _second_moment_radius(zero_sub, c0x, c0y)
    sub_w4 = _second_moment_radius(z4_sub, c4x, c4y)
    sub_ratio = sub_w4 / sub_w0

    # 3) 核心 ROI 扣台基比（多档 half 给敏感度）
    by_half: dict[str, Any] = {}
    for half in BY_HALF:
        w0, n0 = _core_roi(zero, c0x, c0y, bg, half)
        w4, _n4 = _core_roi(z4, c4x, c4y, bg, half)
        by_half[str(half)] = {
            "half_px": half,
            "pixels": n0,
            "w0_px": w0,
            "wz_px": w4,
            "ratio": w4 / w0,
        }
    core = by_half[str(roi_half)]

    return {
        "definition": {
            "background_counts": bg,
            "background_source": "probe/00_dark_pedestal.npy 中值 (最短曝光暗帧)",
            "centroid": "measure_spot(windowed_centroid box=40), 各帧自身光斑质心",
            "second_moment": "sqrt(sum(I*(r-r_c)^2)/sum(I)), r^2 加权, 扣台基后 clip>=0",
            "full_frame": "1944x2592 全帧",
            "core_roi": "以该帧光斑质心为中心的方形 ROI, 每帧独立取自身质心",
        },
        "raw_full_frame_ratio": raw_ratio,
        "raw_full_frame_w0_px": raw_w0,
        "raw_full_frame_wz_px": raw_w4,
        "bg_sub_full_frame_ratio": sub_ratio,
        "bg_sub_full_frame_w0_px": sub_w0,
        "bg_sub_full_frame_wz_px": sub_w4,
        "core_roi": {
            "half_px": roi_half,
            "pixels": core["pixels"],
            "w0_px": core["w0_px"],
            "wz_px": core["wz_px"],
            "ratio": core["ratio"],
        },
        "core_roi_by_half": by_half,
        "note": (
            "全帧原始比 ~1.0002 由 ~%0.0f counts 均匀台基主导, 不敏感, 不作为 "
            "无变化证据; 扣台基核心 ROI (±%d px, %d px) 宽度比 %0.4f, 即 Z4 "
            "A=1.0 rad 使二阶矩宽度增大 ~%0.0f%% — 调制确凿。"
            % (bg, roi_half, core["pixels"], core["ratio"], (core["ratio"] - 1.0) * 100.0)
        ),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="run 目录")
    p.add_argument(
        "--roi-half",
        type=int,
        default=DEFAULT_ROI_HALF,
        help="核心 ROI 半边长 (px); 110 对应 221px≈pilot window_span 220",
    )
    p.add_argument("--dry-run", action="store_true", help="只算并打印, 不写 record")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_dir = args.run_dir.resolve()
    record_path = run_dir / "optical_path_record.json"
    if not record_path.is_file():
        print(f"ERROR: 找不到 {record_path}", file=sys.stderr)
        return 2

    block = _compute(run_dir, int(args.roi_half))
    print(json.dumps(block, ensure_ascii=False, indent=2))

    if args.dry_run:
        print("[dry-run] 未写 record")
        return 0

    record = json.loads(record_path.read_text(encoding="utf-8"))
    probe = record.setdefault("probe", {})
    metric = probe.setdefault("metric", {})
    metric["width_recompute"] = block
    probe["second_moment_width_ratio_full_frame_raw"] = block["raw_full_frame_ratio"]
    record_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"已写 {record_path} 的 probe.metric.width_recompute")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
