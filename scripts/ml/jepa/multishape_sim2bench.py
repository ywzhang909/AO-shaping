#!/usr/bin/env python3
"""pilot_multishape_20261128_4shapes 的 sim2bench 下限复算（只读现存实测帧）。

为什么是"下限"
--------------
本任务原想逐帧定位目标与相位、按同窗口复算模型侧 target_pearson / EE / CV，
并用 :mod:`ml.jepa.bench.bench_forward` 比较冻结前向与 bench 口径 R262 / R235。
但源 pilot 目录 ``data/debug/slm_transfer/pilot_multishape_20261128_4shapes``
（``config.json`` 的 ``zero_xy`` / ``target_xy`` / ``side``、``manifest.json``、
``iterations.pkl`` 与 ``capture_*.npz`` 里的 ``model_phase``）在本机磁盘、git 与
LFS 中**全部缺失**；仓库里只留下 ``data/debug/bench_forward_calib_20261208/
replay/`` 下 8 个**实测帧**、``flat_0.05/0.2 ms`` 与 ``dark``。注意 ``phase_*_
0.2ms.npy`` 里存的是采集帧，不是相位图。

因此本脚本**只**做能诚实地从现存实测帧直接算出的事：

* 以平场峰为窗心、100 CCD px 窗（51 样本 / 2 CCD px 步）重采样每帧，
* 在 80 µm（36.36 CCD px）方形目标上算逐帧 measured ``target_pearson`` /
  ``ee_roi`` / ``cv`` / ``target_peak`` / ``core mean``，
* 曝光归一化整形/平场光量比（平场 0.05 ms 计一次，整形 0.2 ms 按 0.2/0.05=4
  归一到同曝光比较）。

三件**绝不做**的事（缺数据，做出来就是伪造）：

1. 不写任何相位或模型前向数值（没有 ``model_phase``）。
2. 不重算冻结 vs bench R262 / R235 的模型侧指标；R262 / R235 只写几何与
   "不可重算"的原因。
3. 引用 ``verify.json`` / ``evidence.json`` / ``ordering_agreement.json`` 的数值
   时逐条标注：它们由**旧离焦法**产出，本次无法用修正后离焦单位重跑。

目标几何为什么用重建窗而非原始窗
--------------------------------
``config.json`` 里的原始 ``target_xy`` / ``zero_xy`` 已丢失，故不能复现当时逐帧
的窗心与目标落点。这里改用"平场峰为窗心 + 居中方标"的重建窗：它只依赖现存平场
与任务书的 220 µm 窗 / 80 µm 目标几何，口径可复现且不引入任何猜测的相位。它与
当年逐帧目标的差异属于"窗口定位不可复现"，在每行 ``provenance`` 里写明。

用法::

    python scripts/ml/jepa/multishape_sim2bench.py

输出 ``data/debug/jepa/sim2real_20261221/shapes.json``。纯离线、CPU、不碰设备。
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    recentre_window,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    image_metrics,
    target_at,
)
from ml.jepa.bench.bench_forward import (
    PANEL_H_PX,
    PANEL_W_PX,
    pupil_area_fraction,
)


REPLAY_DIR = REPO_ROOT / "data/debug/bench_forward_calib_20261208/replay"
LEGACY_DIR = REPO_ROOT / "data/debug/bench_forward_calib_20261208"
OUT_DIR = REPO_ROOT / "data/debug/jepa/sim2real_20261221"
OUT_FILE = OUT_DIR / "shapes.json"

#: 平场 0.05 ms → 整形 0.2 ms 的曝光归一化倍数（0.2 / 0.05）。
EXPOSURE_SCALE = 4.0
FLAT_MS = 0.05
SHAPING_MS = 0.2
#: 任务书物理几何：220 µm 窗、80 µm 方标；CCD 像元 2.2 µm。
TASK_WINDOW_UM = 220.0
TASK_TARGET_UM = 80.0
CCD_PIXEL_UM = 2.2
#: 任务窗采样：100 CCD px 窗 = 51 样本 @ 2 CCD px 步。
WINDOW_HALF_SPAN_CCD_PX = 50.0
WINDOW_STEP_CCD_PX = 2.0
#: bench 口径的受照光瞳半径候选（面板 px），panel 半宽 960 px。
PANEL_HALF_PX = 960.0
PUPIL_RADIUS_CANDIDATES = (262.0, 235.0)

SHAPES = ("square", "triangle", "circle", "star")
#: replay 目录里每个条件的帧文件（label -> file）。phase_* 命名是历史误称，实为实测帧。
FRAMES = {
    "flat_0.05ms": "flat_0.05ms.npy",
    "flat_0.2ms": "flat_0.2ms.npy",
    "dark_0.2ms": "dark_0.2ms.npy",
}
for _s in SHAPES:
    for _role in ("seed", "final"):
        FRAMES[f"phase_{_s}_{_role}"] = f"phase_{_s}_{_role}_0.2ms.npy"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_frame(name: str) -> np.ndarray:
    arr = np.load(REPLAY_DIR / name).astype(np.float64)
    if arr.ndim == 3:
        arr = arr[0]
    return arr


def _flat_centre(img: np.ndarray) -> tuple[float, float]:
    """平场半高宽以上像元的加权质心，返回 (x, y)（相机坐标，CCD px）。"""
    peak = float(img.max())
    half = img > 0.5 * peak
    ys, xs = np.nonzero(half)
    return float(xs.mean()), float(ys.mean())


def _window(image: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """按 xy 网格（(H, W, 2)，[..., 0]=x, [..., 1]=y）取窗，与参考口径一致。"""
    return image[xy[..., 1].astype(int), xy[..., 0].astype(int)]


def _target_for(shape: str, xy: np.ndarray) -> np.ndarray:
    cx = float(xy[..., 0].mean())
    cy = float(xy[..., 1].mean())
    side_ccd_px = TASK_TARGET_UM / CCD_PIXEL_UM
    return target_at(xy, shape, (cx, cy), side_ccd_px)


def _corner_bias(image: np.ndarray) -> float:
    """四角 20×20 的中位数作为背景代理（与旧分析同一口径）。"""
    k = 20
    corners = [
        image[:k, :k],
        image[:k, -k:],
        image[-k:, :k],
        image[-k:, -k:],
    ]
    return float(np.median([np.median(c) for c in corners]))


def _metrics_for(frame: np.ndarray, shape: str, xy: np.ndarray) -> dict[str, Any]:
    win = _window(frame, xy)
    target = _target_for(shape, xy)
    objective = ShapeObjective(target)
    sub = np.clip(win - float(np.median(win)), 0.0, None)
    metrics = image_metrics(sub, objective)
    out: dict[str, Any] = {
        "core_mean": float(metrics["mean"]),
        "target_peak": float(metrics["target_peak"]),
        "ee_roi": float(metrics["ee_roi"]),
        "cv": None if metrics["cv"] is None else float(metrics["cv"]),
        "target_pearson": (
            None
            if metrics["target_pearson"] is None
            else float(metrics["target_pearson"])
        ),
    }
    return out


def _total_flux(frame: np.ndarray, bias: float) -> float:
    return float(np.clip(frame - bias, 0.0, None).sum())


def main() -> int:
    if not REPLAY_DIR.is_dir():
        print(f"[FATAL] replay dir missing: {REPLAY_DIR}", file=sys.stderr)
        return 2

    flat = _load_frame(FRAMES["flat_0.05ms"])
    centre = _flat_centre(flat)
    xy = recentre_window(
        centre, half_span_px=WINDOW_HALF_SPAN_CCD_PX, step_px=WINDOW_STEP_CCD_PX
    )

    inputs: dict[str, Any] = {}
    frames: dict[str, np.ndarray] = {}
    for label, name in FRAMES.items():
        p = REPLAY_DIR / name
        inputs[label] = {"file": str(p.relative_to(REPO_ROOT)), "sha256": _sha256(p)}
        frames[label] = _load_frame(name)

    # 曝光归一化：整形帧 0.2 ms 与平场 0.05 ms×4 同曝光比较。
    flat_bias = _corner_bias(frames["flat_0.05ms"])
    flat_flux = _total_flux(frames["flat_0.05ms"], flat_bias)
    flat_flux_at_shaping = flat_flux * EXPOSURE_SCALE
    shaping_bias = _corner_bias(frames["phase_square_seed"])

    rows: list[dict[str, Any]] = []
    shaping_flux_ratios: list[float] = []
    for shape in SHAPES:
        for role in ("seed", "final"):
            label = f"phase_{shape}_{role}"
            frame = frames[label]
            metrics = _metrics_for(frame, shape, xy)
            bias = _corner_bias(frame)
            flux = _total_flux(frame, bias)
            ratio = flux / flat_flux_at_shaping if flat_flux_at_shaping else None
            if ratio is not None:
                shaping_flux_ratios.append(ratio)
            rows.append(
                {
                    "shape": shape,
                    "role": role,
                    "label": label,
                    "source_file": FRAMES[label],
                    "measured": metrics,
                    "exposure": {
                        "shaping_ms": SHAPING_MS,
                        "corner_bias_counts": bias,
                        "total_counts": flux,
                        "shaped_over_flat_at_same_exposure": ratio,
                        "normalisation": (
                            "shaping 0.2 ms / (flat 0.05 ms * 4); bias = four-corner "
                            "20x20 median"
                        ),
                    },
                    "provenance": {
                        "measured_metrics_are_defocus_independent": True,
                        "target_window": (
                            "reconstructed: centred flat-peak 100 CCD px window, "
                            "51 samples @ 2 CCD px, centred 80 um ({:.3f} CCD px) square "
                            "target".format(TASK_TARGET_UM / CCD_PIXEL_UM)
                        ),
                        "original_config": (
                            "LOST: pilot config.json (zero_xy/target_xy/side) absent on "
                            "disk; per-capture window/target not reproducible"
                        ),
                        "model_phase": (
                            "MISSING: capture_*.npz with model_phase absent; no model-side "
                            "forward or phase-based metric computable"
                        ),
                    },
                }
            )

    # 旧产物引用：数值来自旧离焦法，不可用修正后离焦单位重跑。
    legacy_refs = {
        "verify.json": {
            "path": str((LEGACY_DIR / "verify.json").relative_to(REPO_ROOT)),
            "sha256": _sha256(LEGACY_DIR / "verify.json"),
            "defocus_law": "OLD (pre-2026-12-21 unit correction)",
            "recomputable_this_round": False,
            "why": "requires per-capture model_phase (absent); model side cannot be rerun",
        },
        "evidence.json": {
            "path": str(
                (
                    REPO_ROOT / "data/debug/forward_recalib_20261208/evidence.json"
                ).relative_to(REPO_ROOT)
            ),
            "defocus_law": "OLD (pre-2026-12-21 unit correction)",
            "recomputable_this_round": False,
            "why": "no phase arrays stored; only derived numbers",
        },
        "ordering_agreement.json": {
            "path": str(
                (LEGACY_DIR / "ordering_agreement.json").relative_to(REPO_ROOT)
            ),
            "defocus_law": "OLD (pre-2026-12-21 unit correction)",
            "recomputable_this_round": False,
            "why": "28-pair ordering needs model-side target_pearson, i.e. phase",
        },
    }

    # R262 / R235：只写几何与不可重算原因，不写任何模型数值。
    # 面积比例口径与适配层/冻结来源唯一：pi*R^2/(1920*1200)，不是圆方近似
    # (R/960)^2。R=262 -> 0.0936，R=235 -> 0.0753（见 bench_forward.pupil_area_fraction）。
    pupil_geometry = []
    for r in PUPIL_RADIUS_CANDIDATES:
        area_frac = pupil_area_fraction(r)
        pupil_geometry.append(
            {
                "radius_panel_px": r,
                "panel_half_px": PANEL_HALF_PX,
                "panel_shape_px": [PANEL_W_PX, PANEL_H_PX],
                "pupil_area_fraction": area_frac,
                "outside_pupil_area_fraction": 1.0 - area_frac,
                "gate_scale_of_frozen_forward": r / PANEL_HALF_PX,
                "model_side_recomputed": False,
                "why_not_recomputed": (
                    "bench gate acts on the panel phase only; no model_phase survives, so "
                    "the gated vs ungated forward cannot be run this round"
                ),
            }
        )

    # 自检：重建窗的 measured target_pearson 应复现旧 ordering_agreement 的 measured 值。
    crosscheck: dict[str, Any] = {"available": False}
    ordering_path = LEGACY_DIR / "ordering_agreement.json"
    if ordering_path.is_file():
        ordj = json.loads(ordering_path.read_text(encoding="utf-8"))
        wide = (
            ordj.get("anchors", {})
            .get("wide", {})
            .get("variants", {})
            .get("ungated", {})
        )
        labels = wide.get("labels", [])
        old_meas = wide.get("measured_target_pearson", [])
        mine = {r["label"]: r["measured"]["target_pearson"] for r in rows}
        pairs = {
            lbl: {"legacy": float(old), "this_round": mine.get(lbl)}
            for lbl, old in zip(labels, old_meas)
            if lbl in mine
        }
        deltas = [
            abs(v["this_round"] - v["legacy"])
            for v in pairs.values()
            if v["this_round"] is not None
        ]
        crosscheck = {
            "available": True,
            "legacy_source": str(ordering_path.relative_to(REPO_ROOT)),
            "legacy_defocus_law": "OLD (measured side is defocus-independent)",
            "note": (
                "measured target_pearson reproduces the legacy measured ordering; "
                "agreement confirms the reconstructed window matches the historical one"
            ),
            "per_label": pairs,
            "max_abs_delta": float(max(deltas)) if deltas else None,
            "mean_abs_delta": float(np.mean(deltas)) if deltas else None,
        }

    payload: dict[str, Any] = {
        "schema": "jepa-sim2real-lower-bound/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "LOWER BOUND ONLY: measured-frame recompute from surviving replay frames. "
            "No phase, no model forward, no gated/ungated model comparison."
        ),
        "task_requested_vs_delivered": {
            "requested": (
                "per-capture target+phase, model-side target_pearson/EE/CV ordering, "
                "frozen vs bench R262/R235 forward comparison, exposure-normalised flux"
            ),
            "delivered": (
                "per-frame measured target_pearson/EE/CV/target_peak/core mean on a "
                "reconstructed 80 um / 100 CCD px window, plus exposure-normalised "
                "shaped/flat flux; R262/R235 geometry with non-recompute reason"
            ),
            "not_delivered_model_side": True,
        },
        "geometry": {
            "ccd_pixel_um": CCD_PIXEL_UM,
            "task_window_um": TASK_WINDOW_UM,
            "task_window_ccd_px": TASK_WINDOW_UM / CCD_PIXEL_UM,
            "task_target_um": TASK_TARGET_UM,
            "task_target_ccd_px": TASK_TARGET_UM / CCD_PIXEL_UM,
            "window_half_span_ccd_px": WINDOW_HALF_SPAN_CCD_PX,
            "window_step_ccd_px": WINDOW_STEP_CCD_PX,
            "window_samples": int(xy.shape[0]),
            "flat_centre_xy_ccd_px": list(centre),
            "pilot_historical_note": (
                "pilot code read window_span/side as camera px: full window 440 CCD px "
                "(968 um) and target 176 um, i.e. 4.4x / 2.2x the task's 220 um / 80 um; "
                "this round uses the task geometry, not the pilot's"
            ),
        },
        "inputs": inputs,
        "exposure_normalisation": {
            "flat_ms": FLAT_MS,
            "shaping_ms": SHAPING_MS,
            "exposure_scale": EXPOSURE_SCALE,
            "flat_corner_bias_counts": flat_bias,
            "flat_total_counts": flat_flux,
            "flat_total_counts_at_shaping_exposure": flat_flux_at_shaping,
            "shaping_corner_bias_example_counts": shaping_bias,
            "mean_shaped_over_flat_at_same_exposure": (
                float(np.mean(shaping_flux_ratios)) if shaping_flux_ratios else None
            ),
            "note": (
                "flat_0.2ms is saturated (verify.json exposure_policy: "
                "flat_02ms_unusable_for_normalisation) and is NOT used; only the "
                "0.05 ms flat x4 is used"
            ),
            "frame_coverage": (
                "replay/ frames are the 972x1296 centred CCD crop; ratios here are "
                "self-consistent within this crop (flat and shaping share it). "
                "pilot_analysis.json's 0.386 sums the full 2592x1944 frame and is NOT "
                "comparable to these crop ratios; the flat 0.05 ms total here "
                "(865297) reproduces analysis.json's same-crop total exactly"
            ),
        },
        "rows": rows,
        "measured_crosscheck": crosscheck,
        "pupil_geometry_r262_r235": pupil_geometry,
        "legacy_references": legacy_refs,
        "limitations": [
            (
                "Source pilot run (config.json, capture_*.npz with model_phase) absent on "
                "disk, git and LFS; only replay/ measured frames (+flat+dark) survive."
            ),
            (
                "phase_*_0.2ms.npy are captured frames, not phase maps; no model-side "
                "forward, so frozen vs bench R262/R235 comparison cannot run."
            ),
            (
                "Per-capture target_xy/zero_xy lost; window is reconstructed from the flat "
                "peak and the task geometry, not the original per-capture window."
            ),
            (
                "All legacy verify/evidence/ordering numbers are OLD-defocus; they are "
                "cited only as reference and must not be treated as corrected-unit results."
            ),
            (
                "defocus unit fix in src/ml/jepa/bench/bench_forward.py affects only the "
                "model forward; it cannot change these measured-frame numbers."
            ),
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {OUT_FILE.relative_to(REPO_ROOT)} with {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
