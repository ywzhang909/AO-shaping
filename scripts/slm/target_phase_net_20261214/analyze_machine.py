from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from loguru import logger

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective
from scripts.slm import target_phase_bench_capture_20261209 as frozen_metrics

METHODS = ("net", "net_tto", "transfer")
METRICS = ("ee_roi", "cv", "target_pearson")


def joint_win(candidate: dict[str, float], reference: dict[str, float]) -> bool:
    return bool(
        candidate["ee_roi"] > reference["ee_roi"]
        and candidate["cv"] < reference["cv"]
        and candidate["target_pearson"] > reference["target_pearson"]
    )


def median_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {name: float(np.median([row[name] for row in rows])) for name in METRICS}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for shape in ("cross", "star", "pooled"):
        subset = rows if shape == "pooled" else [r for r in rows if r["shape"] == shape]
        grouped = {
            method: [r for r in subset if r["method"] == method] for method in METHODS
        }
        medians = {method: median_metrics(grouped[method]) for method in METHODS}
        reference = {(r["shape"], r["repeat"]): r for r in grouped["transfer"]}
        comparisons = {}
        for method in METHODS[:2]:
            pairs = [(r, reference[(r["shape"], r["repeat"])]) for r in grouped[method]]
            comparisons[method] = {
                "group_median_joint_win": joint_win(
                    medians[method], medians["transfer"]
                ),
                "instance_joint_wins": sum(joint_win(a, b) for a, b in pairs),
                "instance_count": len(pairs),
                "pairs": [
                    {"shape": a["shape"], "repeat": a["repeat"], "win": joint_win(a, b)}
                    for a, b in pairs
                ],
            }
        result[shape] = {"group_medians": medians, "comparisons": comparisons}
    return result


def analyze(capture: Path, transfer_plates: Path, figures: Path) -> dict[str, Any]:
    manifest = json.loads(
        (capture / "capture_manifest.json").read_text(encoding="utf-8")
    )
    if manifest["status"] != "ok" or manifest["exit_code"] != 0:
        raise ValueError("采集未完整通过；不生成联合判定")
    config = json.loads((capture / "frozen_config.json").read_text(encoding="utf-8"))
    frozen = json.loads(
        (capture / "frozen_denominators.json").read_text(encoding="utf-8")
    )
    xy = np.load(transfer_plates / "camera_xy.npy", allow_pickle=False)
    objectives = {
        shape: ShapeObjective(
            np.load(transfer_plates / f"target_{shape}.npy", allow_pickle=False)
        )
        for shape in ("cross", "star")
    }
    rows = []
    diagnostic_rows: dict[str, list[dict[str, Any]]] = {"pedestal": [], "zero_mask": []}
    hashes = []
    for item in manifest["frames"]:
        path = Path(item["path"])
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != item["sha256"] or not item["pass"]:
            raise ValueError(f"原始帧哈希/门禁不符：{path}")
        frame = np.load(path, allow_pickle=False)
        if frame.shape != (1944, 2592) or frame.dtype != np.dtype("uint16"):
            raise ValueError(f"原始帧形状/类型不符：{path}")
        hashes.append({"path": str(path), "sha256": actual, "ok": True})
        if item["label"].startswith("flat_"):
            continue
        shape, rest = item["label"].split("_", 1)
        method, repeat = rest.rsplit("_", 1)
        base = {
            "shape": shape,
            "method": method,
            "repeat": int(repeat),
            "frame": str(path),
        }
        metrics = frozen_metrics._group_metrics(
            frame, xy, objectives[shape], frozen, shape
        )
        rows.append({**base, **metrics})
        corners = np.concatenate(
            [
                frame[:128, :128].ravel(),
                frame[:128, -128:].ravel(),
                frame[-128:, :128].ravel(),
                frame[-128:, -128:].ravel(),
            ]
        )
        floor = float(np.median(corners))
        corrected = np.clip(frame.astype(np.float64) - floor, 0, None)
        diag = frozen_metrics._group_metrics(
            corrected, xy, objectives[shape], frozen, shape
        )
        diagnostic_rows["pedestal"].append(
            {**base, **diag, "estimated_pedestal": floor}
        )
        yy, xx = np.ogrid[: frame.shape[0], : frame.shape[1]]
        zx, zy = frozen["flat_centroid_xy"]
        mask = (xx - zx) ** 2 + (yy - zy) ** 2 <= frozen["zero_order_radius_px"] ** 2
        zero_removed = frame.copy()
        zero_removed[mask] = 0
        diag = frozen_metrics._group_metrics(
            zero_removed, xy, objectives[shape], frozen, shape
        )
        diagnostic_rows["zero_mask"].append({**base, **diag})
    expected = {
        f"{shape}_{method}" for shape in ("cross", "star") for method in METHODS
    }
    if {f"{r['shape']}_{r['method']}" for r in rows} != expected:
        raise ValueError("正式采集缺少方法或形状")
    counts = [
        sum(r["shape"] == shape and r["method"] == method for r in rows)
        for shape in ("cross", "star")
        for method in METHODS
    ]
    if len(set(counts)) != 1 or not counts[0]:
        raise ValueError("各组重复数不一致")
    result = {
        "primary": summarize(rows),
        "per_frame": rows,
        "diagnostics": {
            name: summarize(items) for name, items in diagnostic_rows.items()
        },
        "diagnostic_frames": diagnostic_rows,
        "sha_checks": hashes,
        "frozen_denominators": frozen,
        "config": config,
        "note": "冻结判定保持未扣减口径；扣台基/扣零级仅为诊断，不构成翻案。四角台基估计不是同曝光暗库。",
    }
    figures.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    colors = ["#2d6a9f", "#d88b23", "#70777d"]
    for i, shape in enumerate(("cross", "star")):
        for j, name in enumerate(METRICS):
            ax = axes[i, j]
            medians = result["primary"][shape]["group_medians"]
            values = [medians[method][name] for method in METHODS]
            ax.bar(METHODS, values, color=colors, width=0.65)
            ax.set_title(f"{shape} — {name} {'↓' if name == 'cv' else '↑'}")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.18)
    fig.savefig(figures / "metrics.png", dpi=180)
    plt.close(fig)
    # 原始强度只在显示时log1p；指标始终读取未扣减全帧。
    for shape in ("cross", "star"):
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
        for j, method in enumerate(METHODS):
            plate = config["plates"][f"{shape}_{method}"]
            phase = np.load(plate["phase_path"], allow_pickle=False)
            axes[0, j].imshow(
                np.mod(phase, 2 * np.pi), cmap="twilight", vmin=0, vmax=2 * np.pi
            )
            axes[0, j].set_title(f"{method}: wrapped phase")
            row = next(
                r
                for r in rows
                if r["shape"] == shape and r["method"] == method and r["repeat"] == 0
            )
            sampled = frozen_metrics._sample_window(
                np.load(row["frame"], allow_pickle=False), xy
            )
            axes[1, j].imshow(np.log1p(sampled), cmap="inferno", origin="upper")
            target = (
                objectives[shape].target
                if hasattr(objectives[shape], "target")
                else np.load(transfer_plates / f"target_{shape}.npy")
            )
            axes[1, j].contour(target, levels=[0.5], colors=["cyan"], linewidths=0.6)
            axes[1, j].set_title("measured CCD: log1p(counts)")
            axes[0, j].set_axis_off()
            axes[1, j].set_axis_off()
        fig.savefig(figures / f"{shape}_phase_ccd.png", dpi=160)
        plt.close(fig)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--transfer-plates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = analyze(args.capture, args.transfer_plates, args.figures)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("冻结口径复算完成：{}帧SHA全部一致", len(result["sha_checks"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
