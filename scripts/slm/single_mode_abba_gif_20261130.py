# -*- coding: utf-8 -*-
"""B-1 单模 ABBA 采集的离线出图：GIF + 差分接触表 + 摘要 JSON（只读归档帧）。

输入是 ``scripts/slm/single_mode_abba_capture_20261130.py --execute`` 落盘的目录
（``manifest.json`` + ``sample_%04d.npz``）。本脚本**不打开任何设备**，只做三件事：

1. ``abba_sequence.gif``：按采集顺序逐探针播放远场 ROI（仅 ``p**`` 探针），
   让 ``+ - - +`` 的紧邻交替与整段稳定性可以直接看出来；
2. ``abba_diff_montage.png``：每个 (mode, repeat) 一行一列，画
   ``mean(+) - mean(-)`` 的差分图，即 B-1 真正要标定的响应；
3. ``abba_summary.json``：曝光、峰值、饱和像元、光斑漂移与每个
   (mode, repeat) 的差分 RMS / 质心位移，供报告与判读脚本复核。

用法::

    python scripts/slm/single_mode_abba_gif_20261130.py \
        --out data/debug/slm_transfer/b1_single_mode_20261130 \
        --report-dir report/shape_trials/single_mode_abba_20261130
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

LABEL_RE = re.compile(r"^p(\d+)_Z(\d+)_([+-])(\d+(?:\.\d+)?)$")
ROI_HALF = 150
GAMMA = 0.55


def load_manifest(out: Path) -> list[dict]:
    """读取 manifest；只保留有 npz 的行。"""
    rows = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    keep = []
    for row in rows:
        path = out / str(row["file"])
        if path.is_file():
            keep.append(row)
    return keep


def roi_bounds(rows: list[dict], half: int) -> tuple[int, int, int, int]:
    """按所有探针 spot_xy 的中位数定一个固定 ROI（row0,row1,col0,col1）。"""
    xs = [float(r["spot_xy"][0]) for r in rows if r.get("spot_xy")]
    ys = [float(r["spot_xy"][1]) for r in rows if r.get("spot_xy")]
    cx, cy = int(round(np.median(xs))), int(round(np.median(ys)))
    return cy - half, cy + half, cx - half, cx + half


def probe_mean_frames(out: Path, row: dict, bounds: tuple[int, int, int, int]) -> np.ndarray:
    """返回该探针 ROI 内的逐帧均值图 (frames, H, W) 与整幅峰值。"""
    r0, r1, c0, c1 = bounds
    with np.load(out / str(row["file"])) as store:
        raw = np.asarray(store["raw_frames"])
    crop = raw[:, r0:r1, c0:c1]
    return crop


def to_uint8(img: np.ndarray, vmax: float) -> np.ndarray:
    """线性归一化 + gamma 拉伸到 8 bit。"""
    scaled = np.clip(img.astype(np.float32) / max(vmax, 1.0), 0.0, 1.0)
    return (255.0 * np.power(scaled, GAMMA)).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="采集目录")
    parser.add_argument("--report-dir", type=Path, required=True, help="图表输出目录")
    parser.add_argument("--roi-half", type=int, default=ROI_HALF)
    parser.add_argument("--min-duration-ms", type=int, default=160)
    args = parser.parse_args()

    from PIL import Image, ImageDraw

    rows = load_manifest(args.out)
    probes = [r for r in rows if LABEL_RE.match(str(r["label"]))]
    if not probes:
        raise SystemExit(f"{args.out} 里没有 p** 探针行，无法出图")
    args.report_dir.mkdir(parents=True, exist_ok=True)

    bounds = roi_bounds(probes, args.roi_half)
    vmax = float(np.percentile([float(r["peak"]) for r in probes], 95))

    # ---- 1) GIF：按采集顺序播放 ----------------------------------------- #
    frames: list[Image.Image] = []
    for row in probes:
        crop = probe_mean_frames(args.out, row, bounds)
        img = to_uint8(crop.mean(axis=0), vmax)
        rgb = np.repeat(img[:, :, None], 3, axis=2)
        tile = Image.fromarray(rgb, mode="RGB")
        canvas = Image.new("RGB", (tile.width, tile.height + 26), (16, 16, 16))
        canvas.paste(tile, (0, 26))
        draw = ImageDraw.Draw(canvas)
        peak = float(np.max(crop))
        draw.text(
            (6, 6),
            f"{row['label']}  exp={row['exposure_ms']:.3f}ms  peak={peak:.0f}",
            fill=(235, 235, 235),
        )
        frames.append(canvas)
    gif_path = args.report_dir / "abba_sequence.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=args.min_duration_ms,
        loop=0,
        optimize=True,
    )

    # ---- 2) 差分接触表：每 (mode, repeat) 一张 ---------------------------- #
    modes = sorted({int(LABEL_RE.match(str(r["label"])).group(2)) for r in probes})
    repeats = sorted({int(LABEL_RE.match(str(r["label"])).group(1)) for r in probes})

    pair_cache: dict[tuple[int, int, int], np.ndarray | None] = {}

    def mean_probe(sign: int, mode: int, repeat: int) -> np.ndarray | None:
        """一个 (mode, repeat, sign) 的 ROI 均值图，形状 ``(H, W)``。

        接触表要对同一对探针取两次，用 ``pair_cache`` 免得重复读 18 MB 的 npz。
        """
        key = (mode, repeat, sign)
        if key in pair_cache:
            return pair_cache[key]
        stack = []
        for row in probes:
            m = LABEL_RE.match(str(row["label"]))
            if int(m.group(2)) != mode or int(m.group(1)) != repeat:
                continue
            if (m.group(3) == "+") != (sign > 0):
                continue
            # probe_mean_frames -> (frames, H, W)；只对帧取均值，保留二维图。
            stack.append(probe_mean_frames(args.out, row, bounds).mean(axis=0))
        value = np.mean(stack, axis=0) if stack else None
        pair_cache[key] = value
        return value

    diffs: dict[str, float] = {}
    absmax: dict[str, float] = {}
    centers: dict[str, list[float]] = {}
    for mode in modes:
        for repeat in repeats:
            plus = mean_probe(+1, mode, repeat)
            minus = mean_probe(-1, mode, repeat)
            if plus is None or minus is None:
                continue
            diff = plus - minus
            key = f"Z{mode}_r{repeat}"
            diffs[key] = float(np.sqrt(np.mean(diff**2)))
            absmax[key] = float(np.max(np.abs(diff)))
            # 差分质心（只取正部），坐标相对 ROI 左上角。
            pos = np.clip(diff, 0.0, None)
            wsum = float(pos.sum())
            if wsum > 0.0:
                grid_y, grid_x = np.indices(diff.shape, dtype=np.float64)
                centers[key] = [
                    float((grid_x * pos).sum() / wsum),
                    float((grid_y * pos).sum() / wsum),
                ]
            else:
                centers[key] = [float("nan"), float("nan")]

    scale = max(absmax.values()) if absmax else 1.0
    if not (scale > 0.0):
        scale = 1.0
    cell = 150
    montage = Image.new("RGB", (cell * len(repeats) + 70, cell * len(modes) + 30), (16, 16, 16))
    mdraw = ImageDraw.Draw(montage)
    for r_i, repeat in enumerate(repeats):
        mdraw.text((70 + r_i * cell + 4, 6), f"rep{repeat}", fill=(220, 220, 220))
    for m_i, mode in enumerate(modes):
        mdraw.text((6, 30 + m_i * cell + 60), f"Z{mode}", fill=(220, 220, 220))
        for r_i, repeat in enumerate(repeats):
            plus = mean_probe(+1, mode, repeat)
            minus = mean_probe(-1, mode, repeat)
            if plus is None or minus is None:
                continue
            diff = (plus - minus) / scale
            img = np.clip(0.5 + 0.5 * diff, 0.0, 1.0)
            # 灰底上的红/蓝双向差分：正为红，负为蓝。
            rgb = np.zeros((*img.shape, 3), dtype=np.uint8)
            rgb[..., 0] = (255 * img).astype(np.uint8)
            rgb[..., 2] = (255 * (1.0 - img)).astype(np.uint8)
            rgb[..., 1] = (60 * (1.0 - np.abs(diff))).astype(np.uint8)
            tile = Image.fromarray(rgb, mode="RGB").resize(
                (cell, cell), Image.Resampling.BOX
            )
            montage.paste(tile, (70 + r_i * cell, 30 + m_i * cell))
    montage_path = args.report_dir / "abba_diff_montage.png"
    montage.save(montage_path)

    # ---- 3) 摘要 JSON ---------------------------------------------------- #
    exposures = sorted({round(float(r["exposure_ms"]), 5) for r in probes})
    peaks = np.array([float(r["peak"]) for r in probes], dtype=float)
    sats = np.array([int(r.get("saturation_pixels") or 0) for r in probes], dtype=int)
    xs = np.array([float(r["spot_xy"][0]) for r in probes], dtype=float)
    ys = np.array([float(r["spot_xy"][1]) for r in probes], dtype=float)
    summary = {
        "schema": "single_mode_abba_gif_20261130/1",
        "source_dir": str(args.out),
        "n_probes": len(probes),
        "n_frames": int(sum(len(r["frames"]) for r in probes)),
        "modes": modes,
        "repeats": repeats,
        "exposure_ms_values": exposures,
        "peak_min": float(peaks.min()),
        "peak_median": float(np.median(peaks)),
        "peak_max": float(peaks.max()),
        "saturation_pixels_max": int(sats.max()),
        "saturation_probes": int((sats > 0).sum()),
        "spot_x_range": [float(xs.min()), float(xs.max())],
        "spot_y_range": [float(ys.min()), float(ys.max())],
        "spot_std_px": [float(xs.std()), float(ys.std())],
        "roi_bounds_row_col": list(bounds),
        "gif_vmax": vmax,
        "diff_rms": diffs,
        "diff_absmax": absmax,
        "diff_centroid_roi_px": centers,
        "gif": str(gif_path),
        "montage": str(montage_path),
    }
    (args.report_dir / "abba_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in ("n_probes", "n_frames", "exposure_ms_values",
                                              "peak_min", "peak_max", "saturation_pixels_max",
                                              "spot_std_px")}, ensure_ascii=False, indent=2))
    print(f"GIF    -> {gif_path}")
    print(f"montage-> {montage_path}")
    print(f"summary-> {args.report_dir / 'abba_summary.json'}")


if __name__ == "__main__":
    main()
