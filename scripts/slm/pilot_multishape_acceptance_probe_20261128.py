#!/usr/bin/env python3
"""多形状验收 pilot 探针：只算可达性，不产出验收结论（2026-11-28）。

读一次已归档的形状验收运行目录（``manifest.json`` + ``capture_*.npz``），
按目标形状分组统计产线 ``image_metrics()`` 的三个字段：

* ``target_pearson`` —— 全窗口 Pearson（实测帧 vs 目标掩膜）
* ``ee_roi``         —— 目标框内能量 / 全帧能量
* ``cv``             —— 核心区（``target > .5`` 腐蚀 2 次）变异系数

外加逐帧饱和计数（``frame >= full_scale``）。掩膜从 npz 的 ``target`` 现场
推导，随后与 npz 里已有的 ``core`` 做等式校验——不一致直接报错，防止旧产物
用了不同的掩膜口径。

**这是 pilot，不是验收**：输出里的 ``pilot_reference`` 是先验参考值，
用来判断「这些阈值能不能达到」，任何情况下都不得当作验收通过/不通过。
阈值冻结流程见 ``docs/dev/transfer_multishape_acceptance_prereg_20261128.md``。

用法::

    python scripts/slm/pilot_multishape_acceptance_probe_20261128.py \
        --run data/debug/slm_transfer/live_no_gs_cv_20261024 \
        --out data/debug/pilot_multishape_probe_20261128.json

纯离线：不导入任何设备模块，不打开相机/SLM。
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np

# 先验参考值（草案，未冻结）。来自 transfer 适配的既有 correlation 下界与
# 预注册草案 §2；只用于 pilot 可达性判断。
PILOT_REFERENCE: dict[str, Any] = {
    "target_pearson_min": 0.85,
    "ee_roi_min": 0.70,
    "cv_max": 0.30,
    "clipped_px_max": 0,
}

KNOWN_SHAPES = ("square", "triangle", "circle", "star", "rectangle")


def _load_manifest(run: Path) -> list[dict[str, Any]]:
    path = run / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"缺 manifest.json：{path}")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"manifest.json 不是列表：{path}")
    return rows


def _shape_of(label: str) -> str | None:
    prefix = label.split("_", 1)[0]
    return prefix if prefix in KNOWN_SHAPES else None


def _sampled_frames(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 ``(sampled, target, core)``。

    ``sampled`` 形状为 ``(frames, h, w)``：相机帧按 ``camera_xy`` 采样到目标网格。
    采样用四舍五入并夹到帧内，越界（相机窗口小于目标网格）会直接报错，
    不静默补零——补零会伪造黑边、把 Pearson 和 CV 一起拉偏。
    """
    with np.load(npz_path) as saved:
        for key in ("raw_frames", "camera_xy", "target", "core"):
            if key not in saved.files:
                raise KeyError(f"{npz_path.name} 缺 '{key}'，不是形状验收产物")
        raw = np.asarray(saved["raw_frames"])
        xy = np.asarray(saved["camera_xy"])
        target = np.asarray(saved["target"])
        core = np.asarray(saved["core"])

    if raw.ndim == 2:
        raw = raw[None, ...]
    if xy.shape[:2] != target.shape:
        raise ValueError(
            f"{npz_path.name}: camera_xy {xy.shape[:2]} 与 target {target.shape} 不匹配"
        )
    rows = np.rint(xy[..., 1]).astype(np.int64)
    cols = np.rint(xy[..., 0]).astype(np.int64)
    height, width = raw.shape[1], raw.shape[2]
    if rows.min() < 0 or cols.min() < 0 or rows.max() >= height or cols.max() >= width:
        raise ValueError(
            f"{npz_path.name}: camera_xy 越界 "
            f"(rows {rows.min()}..{rows.max()} / {height}, "
            f"cols {cols.min()}..{cols.max()} / {width})"
        )
    return raw[:, rows, cols].astype(np.float64), target, core


def _check_core_matches_target(
    npz_path: Path, target: np.ndarray, core: np.ndarray
) -> None:
    """掩膜口径自检：``core`` 必须等于 ``target > .5`` 腐蚀 2 次。

    旧产物若用别的掩膜定义（例如方框近似三角），这里会直接报错，而不是
    带着不可比的口径继续算指标。
    """
    from scipy.ndimage import binary_erosion

    expected = binary_erosion(target > 0.5, iterations=2)
    if expected.shape != core.shape:
        raise ValueError(
            f"{npz_path.name}: core {core.shape} 与 target {target.shape} 尺寸不符"
        )
    mismatched = int(np.count_nonzero(expected != core.astype(bool)))
    if mismatched:
        raise ValueError(
            f"{npz_path.name}: core 与 target>0.5 腐蚀 2 次不一致（{mismatched} px），"
            "该产物用了不同的掩膜口径，不能参与跨形状比较"
        )


def _frame_metrics(
    sampled: np.ndarray, target: np.ndarray, core: np.ndarray
) -> dict[str, float | None]:
    from ao_shaping.algorithm.signal_processing.multishape_objective import (
        target_pearson,
    )
    from ao_shaping.utils.image.beam_metrics import masked_cv, masked_energy_fraction

    box = target > 0.5
    mean = float(sampled[core].mean()) if core.any() else 0.0
    return {
        "cv": masked_cv(sampled, core) if mean > 0 else None,
        "ee_roi": masked_energy_fraction(sampled, box, floor=1e-9),
        "target_pearson": target_pearson(sampled, target),
    }


def _probe_row(
    run: Path, row: dict[str, Any], full_scale: float | None
) -> dict[str, Any]:
    from ao_shaping.drivers.ccd.common import full_scale as resolve_full_scale

    npz_path = run / str(row["file"])
    if not npz_path.is_file():
        raise FileNotFoundError(f"manifest 指向的 npz 不存在：{npz_path}")

    sampled, target, core = _sampled_frames(npz_path)
    _check_core_matches_target(npz_path, target, core)

    with np.load(npz_path) as saved:
        raw = np.asarray(saved["raw_frames"])
    if raw.ndim == 2:
        raw = raw[None, ...]
    ceiling = (
        float(full_scale)
        if full_scale is not None
        else float(resolve_full_scale(raw[0], camera=None))
    )
    clipped = int(np.count_nonzero(raw >= ceiling))

    per_frame = [_frame_metrics(frame, target, core) for frame in sampled]
    return {
        "label": row.get("label", ""),
        "shape": _shape_of(str(row.get("label", ""))),
        "file": str(row["file"]),
        "frames": len(per_frame),
        "full_scale": ceiling,
        "clipped_px": clipped,
        "per_frame": per_frame,
        "manifest_delta": _manifest_delta(row.get("metrics"), per_frame),
    }


def _manifest_delta(
    manifest_metrics: Any, per_frame: list[dict[str, float | None]]
) -> dict[str, float]:
    """复算值与 manifest 自带 ``metrics`` 的差（口径对账）。

    产线 ``validate.py`` 采集行在部分运行里已写入 ``metrics``（``cv`` / ``ee_roi``
    等）。本脚本独立复算一遍，差值落在 1e-3 以内说明两侧用的是同一套掩膜与指标
    实现；差得远则说明复算路径与产线不一致，pilot 数字不可用。
    """
    if not isinstance(manifest_metrics, dict) or not per_frame:
        return {}
    delta: dict[str, float] = {}
    for key, expected in manifest_metrics.items():
        if not isinstance(expected, (int, float)):
            continue
        recomputed = [float(f[key]) for f in per_frame if f.get(key) is not None]
        if not recomputed:
            continue
        delta[key] = abs(statistics.median(recomputed) - float(expected))
    return delta


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_shape: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["shape"] is None:
            continue
        by_shape.setdefault(row["shape"], []).append(row)

    summary: dict[str, Any] = {}
    for shape, entries in sorted(by_shape.items()):
        # 每个 manifest 行先对帧取中位，再对行取中位/极值：避免帧数多的行
        # 把形状级统计拉偏。
        row_pearson, row_ee, row_cv = [], [], []
        for entry in entries:
            p = [
                float(f["target_pearson"])
                for f in entry["per_frame"]
                if f["target_pearson"] is not None
            ]
            e = [
                float(f["ee_roi"])
                for f in entry["per_frame"]
                if f["ee_roi"] is not None
            ]
            c = [float(f["cv"]) for f in entry["per_frame"] if f["cv"] is not None]
            if p:
                row_pearson.append(statistics.median(p))
            if e:
                row_ee.append(statistics.median(e))
            if c:
                row_cv.append(statistics.median(c))

        summary[shape] = {
            "rows": len(entries),
            "frames": sum(int(e["frames"]) for e in entries),
            "target_pearson": {
                "median": _median(row_pearson),
                "min": min(row_pearson) if row_pearson else None,
                "max": max(row_pearson) if row_pearson else None,
            },
            "ee_roi": {
                "median": _median(row_ee),
                "min": min(row_ee) if row_ee else None,
                "max": max(row_ee) if row_ee else None,
            },
            "cv": {
                "median": _median(row_cv),
                "min": min(row_cv) if row_cv else None,
                "max": max(row_cv) if row_cv else None,
                "undefined_rows": len(entries) - len(row_cv),
            },
            "clipped_frames": sum(
                int(e["frames"]) for e in entries if int(e["clipped_px"]) > 0
            ),
            "clipped_rows": sum(1 for e in entries if int(e["clipped_px"]) > 0),
            "manifest_delta_max": _manifest_delta_max(entries),
        }
    return summary


def _manifest_delta_max(entries: list[dict[str, Any]]) -> dict[str, float]:
    """该形状所有行里，复算值与 manifest ``metrics`` 的最大绝对差。"""
    worst: dict[str, float] = {}
    for entry in entries:
        for key, value in (entry.get("manifest_delta") or {}).items():
            worst[key] = max(worst.get(key, 0.0), float(value))
    return worst


def _reachable(stats: dict[str, Any]) -> dict[str, Any]:
    """pilot 可达性：逐形状逐判据是否落在先验参考线内。"""
    verdict: dict[str, Any] = {}
    for shape, s in stats.items():
        pearson = s["target_pearson"]["median"]
        ee = s["ee_roi"]["median"]
        cv = s["cv"]["median"]
        verdict[shape] = {
            "pearson_ok": None
            if pearson is None
            else pearson >= PILOT_REFERENCE["target_pearson_min"],
            "ee_ok": None if ee is None else ee >= PILOT_REFERENCE["ee_roi_min"],
            "cv_ok": None if cv is None else cv <= PILOT_REFERENCE["cv_max"],
            "no_clipping": s["clipped_rows"] == 0,
        }
    return verdict


def _format_table(stats: dict[str, Any]) -> str:
    headers = (
        "shape",
        "rows",
        "frames",
        "pearson(med/min)",
        "ee(med/min)",
        "cv(med/max)",
        "clipped_rows",
    )
    out = [" ".join(f"{h:>18}" for h in headers)]
    out.append(" ".join("-" * 18 for _ in headers))
    for shape, s in stats.items():
        cells = (
            shape,
            str(s["rows"]),
            str(s["frames"]),
            _fmt_pair(s["target_pearson"]["median"], s["target_pearson"]["min"]),
            _fmt_pair(s["ee_roi"]["median"], s["ee_roi"]["min"]),
            _fmt_pair(s["cv"]["median"], s["cv"]["max"]),
            str(s["clipped_rows"]),
        )
        out.append(" ".join(f"{c:>18}" for c in cells))
    return "\n".join(out)


def _fmt_pair(first: float | None, second: float | None) -> str:
    if first is None or second is None:
        return "n/a"
    return f"{first:.3f}/{second:.3f}"


MANIFEST_DELTA_TOL = 1e-3


def _report_manifest_deltas(stats: dict[str, Any]) -> None:
    """打印复算值与产线 ``metrics`` 的对账结果；超容差直接判为不可用。"""
    worst = 0.0
    for shape_stats in stats.values():
        for value in (shape_stats.get("manifest_delta_max") or {}).values():
            worst = max(worst, float(value))
    if worst == 0.0:
        print("口径对账：本轮运行没有产线 metrics 可对比（仅复算）。")
        return
    verdict = "一致" if worst <= MANIFEST_DELTA_TOL else "不一致，pilot 数字不可用"
    print(
        f"口径对账：复算值与产线 metrics 最大绝对差 {worst:.2e}"
        f"（容差 {MANIFEST_DELTA_TOL:.0e}）→ {verdict}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="多形状验收 pilot 探针：统计 target_pearson / ee_roi / cv / 饱和（不产出验收结论）。"
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="运行目录（含 manifest.json），可多次传入。",
    )
    parser.add_argument(
        "--full-scale",
        type=float,
        default=None,
        help="覆盖饱和满量程（uint16 容器的 12-bit 相机应传 4095）。",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="JSON 输出路径（默认打印摘要）。"
    )
    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []
    for run_str in args.run:
        run = Path(run_str)
        rows = _load_manifest(run)
        print(f"\n=== {run.name}：{len(rows)} 条记录 ===")
        for row in rows:
            if _shape_of(str(row.get("label", ""))) is None:
                continue
            all_rows.append(_probe_row(run, row, args.full_scale))

    if not all_rows:
        print(
            "没有可统计的形状记录（label 前缀须为 square/triangle/circle/star/rectangle）。"
        )
        return 1

    stats = _summarise(all_rows)
    print(_format_table(stats))
    print(
        f"\npilot 参考线（未冻结）：pearson ≥ {PILOT_REFERENCE['target_pearson_min']}, "
        f"ee_roi ≥ {PILOT_REFERENCE['ee_roi_min']}, cv ≤ {PILOT_REFERENCE['cv_max']}, 零饱和"
    )
    _report_manifest_deltas(stats)

    report = {
        "pilot_only": True,
        "note": "pilot 可达性判断，不是验收结论；阈值冻结见 transfer_multishape_acceptance_prereg_20261128.md",
        "runs": [str(r) for r in args.run],
        "pilot_reference": PILOT_REFERENCE,
        "per_shape": stats,
        "reachability": _reachable(stats),
        "rows": all_rows,
    }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"报告已写入：{args.out}")
    else:
        print(
            json.dumps(
                {k: report[k] for k in ("per_shape", "reachability")},
                indent=2,
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
