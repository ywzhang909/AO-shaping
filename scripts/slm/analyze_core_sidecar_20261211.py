#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""核心区模型精度 + 固定背景伪影分析：上机采集数据的离线预期分析。

读取 ``hw_verify_core_sidecar_20261211.py`` 产出的采集目录，计算：

1. **核心区（r<100px）模型精度上限**：模型预测 vs 实测的 2D 相关 / 径向剖面 bin_corr / 峰位比。
2. **外围（r>100px）固定背景伪影验证**：
   - 重复帧稳定性：同形状重复帧间外围 NCC（固定背景应高相关）。
   - 跨形状共享性：不同形状帧外围互相相关（固定背景应跨形状共享）。
   - 曝光扫描：外围均值随曝光倍数的线性度（固定背景应线性，形状信号非线性）。
   - 平场反相关：外围与平场帧的 Pearson（固定背景应反相关）。
3. **侧车校验**：``best_phase_ok`` 热启动判比，验证实测帧参照在真机可用。

口径与 ``diag_forward_baseline_stage3_20261210.py`` 一致：GRID_N=221、GRID_STEP_PX=2、
OUTER_R_PX=100，中心取平场参考帧峰值。

用法::

    .venv\Scripts\python.exe scripts\slm\analyze_core_sidecar_20261211.py \
        data/capture/core_sidecar_20261211 \
        --output data/debug/core_sidecar_20261211/analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

GRID_N = 221
GRID_STEP_PX = 2.0
OUTER_R_PX = 100.0

#: 径向剖面 bin 数
RADIAL_BINS = 20


# --------------------------------------------------------------------------- #
# 基础指标（与 diag 脚本口径一致）
# --------------------------------------------------------------------------- #
def _q(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lo = int(np.floor(k))
    hi = int(np.ceil(k))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] * (hi - k) + ordered[hi] * (k - lo))


def _stat(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "q1": None, "q3": None, "min": None, "max": None}
    return {
        "n": len(values),
        "median": float(np.median(values)),
        "q1": _q(values, 0.25),
        "q3": _q(values, 0.75),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size or x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _ncc(a: np.ndarray, b: np.ndarray) -> float | None:
    """归一化互相关（零均值），范围 [-1, 1]。"""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size or x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (x.std() * y.std()))


def _build_grid(centre: tuple[float, float], shape: tuple[int, int]) -> dict[str, Any]:
    height, width = shape
    xs = centre[0] + (np.arange(GRID_N) - (GRID_N - 1) / 2.0) * GRID_STEP_PX
    ys = centre[1] + (np.arange(GRID_N) - (GRID_N - 1) / 2.0) * GRID_STEP_PX
    gx, gy = np.meshgrid(xs, ys)
    rows = np.rint(gy).astype(int).clip(0, height - 1)
    cols = np.rint(gx).astype(int).clip(0, width - 1)
    radius2 = (gx - centre[0]) ** 2 + (gy - centre[1]) ** 2
    return {
        "xy": np.stack((gx, gy), axis=-1),
        "rows": rows,
        "cols": cols,
        "outer": radius2 > OUTER_R_PX**2,
        "inner": radius2 <= OUTER_R_PX**2,
        "radius": np.sqrt(radius2),
    }


def _radial_profile(grid: dict[str, Any], sampled: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """计算径向剖面（各 bin 均值），返回 (半径中心, 剖面值)。

    Args:
        grid: 采样网格（含 ``radius``）。
        sampled: 已按 ``grid["rows"]/["cols"]`` 采样后的 2D 值，形状 (GRID_N, GRID_N)。
    """
    radius = grid["radius"]
    values = np.asarray(sampled, dtype=np.float64)
    r_max = float(radius.max())
    bin_edges = np.linspace(0.0, r_max, bins + 1)
    profile = np.zeros(bins, dtype=np.float64)
    counts = np.zeros(bins, dtype=np.int64)
    for i in range(bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (radius >= lo) & (radius < hi)
        counts[i] = int(mask.sum())
        if counts[i] > 0:
            profile[i] = float(values[mask].mean())
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    return bin_centers, profile


def _bin_corr(prof_a: np.ndarray, prof_b: np.ndarray, min_count: int = 5) -> float | None:
    """径向剖面相关性（跳过 count < min_count 的空 bin）。"""
    a = np.asarray(prof_a, dtype=np.float64)
    b = np.asarray(prof_b, dtype=np.float64)
    mask = np.abs(a) > 1e-12
    return _pearson(a[mask], b[mask])


def _peak_ratio(sampled_pred: np.ndarray, sampled_meas: np.ndarray, inner: np.ndarray) -> float | None:
    """核心区峰值比：预测峰 / 实测峰（输入为已采样的 2D 值）。"""
    if not inner.any():
        return None
    p_vals = np.asarray(sampled_pred, dtype=np.float64)[inner]
    m_vals = np.asarray(sampled_meas, dtype=np.float64)[inner]
    if m_vals.max() < 1e-12:
        return None
    return float(p_vals.max() / m_vals.max())


# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #
def _load_frame(out_root: Path, rel: str) -> np.ndarray:
    arr = np.load(out_root / rel)
    return arr.astype(np.float64)


def _load_phase(out_root: Path, rel: str) -> np.ndarray:
    arr = np.load(out_root / rel)
    return arr.astype(np.float64)


def _load_sidecar(out_root: Path) -> dict[str, np.ndarray] | None:
    """加载侧车 ``_optical_probe_best.npz``。"""
    path = out_root / "_optical_probe_best.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


# --------------------------------------------------------------------------- #
# 核心分析
# --------------------------------------------------------------------------- #
def _analyze_prediction(
    grid: dict[str, Any],
    pred: np.ndarray,
    meas: np.ndarray,
    flat: np.ndarray,
) -> dict[str, Any]:
    """模型预测 vs 实测：核心区 / 外围 / 整窗 相关 + 径向剖面。"""
    p_vals = np.asarray(pred, dtype=np.float64)[grid["rows"], grid["cols"]]
    m_vals = np.asarray(meas, dtype=np.float64)[grid["rows"], grid["cols"]]
    f_vals = np.asarray(flat, dtype=np.float64)[grid["rows"], grid["cols"]]

    inner = grid["inner"]
    outer = grid["outer"]

    r_centers, p_prof = _radial_profile(grid, p_vals, RADIAL_BINS)
    _, m_prof = _radial_profile(grid, m_vals, RADIAL_BINS)

    result: dict[str, Any] = {
        "pearson_full": _pearson(p_vals, m_vals),
        "pearson_core": _pearson(p_vals[inner], m_vals[inner]),
        "pearson_outer": _pearson(p_vals[outer], m_vals[outer]),
        "ncc_full": _ncc(p_vals, m_vals),
        "ncc_core": _ncc(p_vals[inner], m_vals[inner]),
        "ncc_outer": _ncc(p_vals[outer], m_vals[outer]),
        "pearson_flat_outer": _pearson(f_vals[outer], m_vals[outer]),
        "peak_ratio_core": _peak_ratio(p_vals, m_vals, inner),
        "bin_corr": _bin_corr(p_prof, m_prof),
        "radial_profile_pred": p_prof.tolist(),
        "radial_profile_meas": m_prof.tolist(),
        "radial_bin_centers": r_centers.tolist(),
    }
    return result


def _analyze_repeat_stability(
    grid: dict[str, Any],
    frames: dict[str, np.ndarray],
    shapes: list[str],
) -> dict[str, Any]:
    """重复帧稳定性：同形状重复帧间外围 NCC。"""
    result: dict[str, Any] = {"per_shape": {}, "summary": {}}
    ncc_values: list[float] = []
    for shape in shapes:
        stems = sorted([
            s for s in frames
            if s.startswith(f"{shape}__") and "rep" in s
        ])
        shape_frames = [frames[s] for s in stems]
        if len(shape_frames) < 2:
            continue
        outer_ncc_list: list[float] = []
        for i in range(len(shape_frames) - 1):
            for j in range(i + 1, len(shape_frames)):
                a = np.asarray(shape_frames[i], dtype=np.float64)[grid["rows"], grid["cols"]]
                b = np.asarray(shape_frames[j], dtype=np.float64)[grid["rows"], grid["cols"]]
                ncc = _ncc(a[grid["outer"]], b[grid["outer"]])
                if ncc is not None:
                    outer_ncc_list.append(ncc)
                    ncc_values.append(ncc)
        result["per_shape"][shape] = {
            "repeat_count": len(shape_frames),
            "outer_ncc": _stat(outer_ncc_list),
        }
    result["summary"] = _stat(ncc_values)
    return result


def _analyze_cross_shape(
    grid: dict[str, Any],
    frames: dict[str, np.ndarray],
    shapes: list[str],
) -> dict[str, Any]:
    """跨形状外围共享性：不同形状帧外围互相相关。"""
    result: dict[str, Any] = {"pairs": {}, "summary": {}}
    pearson_values: list[float] = []
    stems_by_shape: dict[str, list[str]] = {}
    for stem in frames:
        for shape in shapes:
            if stem.startswith(f"{shape}__"):
                stems_by_shape.setdefault(shape, []).append(stem)
                break
    for s1, s2 in itertools_pairs(list(stems_by_shape.keys())):
        for stem1 in stems_by_shape[s1]:
            for stem2 in stems_by_shape[s2]:
                a = np.asarray(frames[stem1], dtype=np.float64)[grid["rows"], grid["cols"]]
                b = np.asarray(frames[stem2], dtype=np.float64)[grid["rows"], grid["cols"]]
                p = _pearson(a[grid["outer"]], b[grid["outer"]])
                if p is not None:
                    key = f"{s1}_vs_{s2}"
                    result["pairs"].setdefault(key, []).append(p)
                    pearson_values.append(p)
    for key in result["pairs"]:
        result["pairs"][key] = _stat(result["pairs"][key])
    result["summary"] = _stat(pearson_values)
    return result


def itertools_pairs(items: list[str]) -> list[tuple[str, str]]:
    import itertools

    return list(itertools.combinations(items, 2))


def _analyze_exposure_scan(
    grid: dict[str, Any],
    frames: dict[str, np.ndarray],
    manifest_frames: list[dict[str, Any]],
) -> dict[str, Any]:
    """曝光扫描：外围均值 / 核心区均值 随曝光倍数的线性度。"""
    exposure_records = [r for r in manifest_frames if r.get("kind") == "exposure"]
    if not exposure_records:
        return {"n": 0}
    result: dict[str, Any] = {"per_frame": [], "linearity": {}}
    outer_means: list[float] = []
    inner_means: list[float] = []
    multipliers: list[float] = []
    for rec in exposure_records:
        stem = rec["stem"]
        frame = frames.get(stem)
        if frame is None:
            continue
        vals = np.asarray(frame, dtype=np.float64)[grid["rows"], grid["cols"]]
        outer_mean = float(vals[grid["outer"]].mean())
        inner_mean = float(vals[grid["inner"]].mean())
        exp_ms = float(rec.get("exposure_ms_used", rec.get("exposure_ms_requested", 0.0)))
        mult = float(rec.get("multiplier", 1.0))
        outer_means.append(outer_mean)
        inner_means.append(inner_mean)
        multipliers.append(mult)
        result["per_frame"].append({
            "stem": stem,
            "multiplier": mult,
            "exposure_ms": exp_ms,
            "outer_mean": outer_mean,
            "inner_mean": inner_mean,
        })
    # 线性度：各倍数外/内均值除以基准（×1.0）
    if multipliers and 1.0 in multipliers:
        base_idx = multipliers.index(1.0)
        base_outer = outer_means[base_idx]
        base_inner = inner_means[base_idx]
        outer_ratios = [om / base_outer if base_outer > 1e-12 else None for om in outer_means]
        inner_ratios = [im / base_inner if base_inner > 1e-12 else None for im in inner_means]
        result["linearity"] = {
            "outer_mean_ratios": outer_ratios,
            "inner_mean_ratios": inner_ratios,
            "outer_pearson_vs_mult": _pearson(np.array(multipliers), np.array(outer_means)),
            "inner_pearson_vs_mult": _pearson(np.array(multipliers), np.array(inner_means)),
        }
    return result


def _analyze_sidecar(
    sidecar: dict[str, np.ndarray] | None,
) -> dict[str, Any]:
    """侧车校验：best_phase_ok 热启动判比。

    判比口径为「实测帧 vs 模型预测」(assess_best_phase → FlatComparison →
    best_phase_ok)，不套二阶矩形状门 (参照是模型预测时二阶矩门会误杀正样本)。
    """
    if sidecar is None:
        return {"available": False, "reason": "侧车文件不存在"}
    try:
        from ao_shaping.tools.slm.transfer.optical_probe import assess_best_phase, best_phase_ok

        zero_xy = tuple(float(v) for v in sidecar["zero_xy"])
        frame = sidecar["frame"]
        prediction = sidecar["prediction"]
        exposure_ms = float(sidecar["exposure_ms"])
        comparison = assess_best_phase(frame, prediction)
        verdict = best_phase_ok(comparison, use_shape_gate=False)
        return {
            "available": True,
            "best_phase_ok": verdict,
            "sidecar_keys": list(sidecar.keys()),
            "phase_grid_shape": list(sidecar["phase_grid"].shape),
            "frame_shape": list(sidecar["frame"].shape),
            "prediction_shape": list(sidecar["prediction"].shape),
            "zero_xy": zero_xy,
            "exposure_ms": exposure_ms,
        }
    except Exception as exc:
        return {"available": True, "error": str(exc), "best_phase_ok": None}


def _analyze_sidecar_prediction(
    sidecar: dict[str, np.ndarray] | None,
    grid: dict[str, Any],
    flat: np.ndarray,
) -> dict[str, Any]:
    """侧车内预测 vs 实测帧的核心区分析（直接读取侧车内 prediction/frame）。"""
    if sidecar is None:
        return {"available": False}
    pred = sidecar.get("prediction")
    frame = sidecar.get("frame")
    if pred is None or frame is None:
        return {"available": False, "reason": "侧车缺 prediction 或 frame"}
    return _analyze_prediction(grid, pred, frame, flat)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="核心区模型精度 + 背景稳定性分析")
    parser.add_argument("--capture", type=Path, required=True, help="采集目录（hw_verify 输出）")
    parser.add_argument("--output", type=Path, required=True, help="分析输出目录")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="冻结前向检查点（可选，用于补算预测）")
    return parser


def run(args: argparse.Namespace) -> int:
    capture_dir: Path = args.capture
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)

    manifest_path = capture_dir / "core_sidecar_manifest.json"
    if not manifest_path.exists():
        print(f"ERROR: manifest 不存在: {manifest_path}")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # ---- 光束中心 ----
    flat_ref = manifest.get("references", {}).get("flat_start", {})
    peak_xy = flat_ref.get("peak_xy_cam")
    if peak_xy is None:
        peak_xy = [1050.0, 712.5]
    centre = (float(peak_xy[0]), float(peak_xy[1]))

    # ---- 加载参考帧 ----
    flat_path = capture_dir / flat_ref.get("frame", "references/flat_start.npy")
    flat = _load_frame(capture_dir, flat_ref["frame"])

    # ---- 加载所有帧 ----
    frames: dict[str, np.ndarray] = {}
    for rec in manifest.get("frames", []):
        stem = rec["stem"]
        frames[stem] = _load_frame(capture_dir, rec["frame"])

    # ---- 构建采样网格 ----
    # 用最大帧形状
    max_h = max(f.shape[0] for f in frames.values())
    max_w = max(f.shape[1] for f in frames.values())
    grid = _build_grid(centre, (max_h, max_w))

    # ---- 侧车 ----
    sidecar = _load_sidecar(capture_dir)

    # ---- 分析 ----
    payload: dict[str, Any] = {
        "schema": "core-sidecar-analysis/1",
        "capture_dir": str(capture_dir),
        "centre": centre,
        "grid": {
            "n": GRID_N,
            "step_px": GRID_STEP_PX,
            "outer_r_px": OUTER_R_PX,
            "radial_bins": RADIAL_BINS,
        },
        "repeat_frames": len([r for r in manifest.get("frames", []) if r.get("kind") == "repeat"]),
        "exposure_frames": len([r for r in manifest.get("frames", []) if r.get("kind") == "exposure"]),
        "prediction_analysis": {},
        "repeat_stability": {},
        "cross_shape": {},
        "exposure_scan": {},
        "sidecar": {},
        "sidecar_prediction": {},
    }

    # 1. 侧车内预测分析（直接用侧车的 prediction/frame）
    sidecar_pred_analysis = _analyze_sidecar_prediction(sidecar, grid, flat)
    payload["sidecar_prediction"] = sidecar_pred_analysis

    # 2. 若有检查点，对每个 repeat 帧做预测分析（补算）
    if args.checkpoint and args.checkpoint.exists():
        try:
            from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
                FrozenDefocusForward,
                load_frozen_parameters,
            )
            import torch

            params = load_frozen_parameters(args.checkpoint)
            h, w = max_h, max_w
            xs = np.arange(w, dtype=np.float64)
            ys = np.arange(h, dtype=np.float64)
            gx, gy = np.meshgrid(xs, ys)
            camera_xy = np.stack((gx, gy), axis=-1)
            torch.set_num_threads(4)
            forward = FrozenDefocusForward(params, camera_xy, device="cpu")

            from scripts.slm.eval_forward_prediction_baseline_20261210 import _control_grid

            repeat_stems = [
                r["stem"] for r in manifest.get("frames", [])
                if r.get("kind") == "repeat"
            ]
            per_frame: dict[str, Any] = {}
            for stem in repeat_stems:
                rec = next(r for r in manifest["frames"] if r["stem"] == stem)
                phase = _load_phase(capture_dir, rec["phase"])
                meas = frames[stem]
                exp_ms = float(rec.get("exposure_ms_used", 0.2))
                control = _control_grid(phase, int(params.grid_size))
                with torch.no_grad():
                    out = forward.predict(
                        torch.as_tensor(control[None]), exposure_ms=exp_ms
                    )
                pred = out[0].detach().cpu().numpy().astype(np.float64)
                per_frame[stem] = _analyze_prediction(grid, pred, meas, flat)
            payload["prediction_analysis"] = {
                "checkpoint": str(args.checkpoint),
                "grid_size": int(params.grid_size),
                "per_frame": per_frame,
            }
        except Exception as exc:
            payload["prediction_analysis"] = {"error": str(exc)}
    else:
        payload["prediction_analysis"] = {
            "skipped": True,
            "reason": "未提供 --checkpoint 或检查点不存在；仅用侧车内 prediction 分析",
        }

    # 3. 重复帧稳定性
    repeat_stems = sorted([
        r["stem"] for r in manifest.get("frames", [])
        if r.get("kind") == "repeat"
    ])
    shapes_in_repeat = sorted({r["shape"] for r in manifest.get("frames", []) if r.get("kind") == "repeat"})
    payload["repeat_stability"] = _analyze_repeat_stability(grid, frames, shapes_in_repeat)

    # 4. 跨形状共享性
    payload["cross_shape"] = _analyze_cross_shape(grid, frames, shapes_in_repeat)

    # 5. 曝光扫描
    payload["exposure_scan"] = _analyze_exposure_scan(grid, frames, manifest.get("frames", []))

    # 6. 侧车校验
    payload["sidecar"] = _analyze_sidecar(sidecar)

    # ---- 写输出 ----
    (output / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- 生成 Markdown ----
    _write_markdown(output, payload)

    print(f"wrote {output / 'summary.json'}")
    print(f"wrote {output / 'summary.md'}")
    return 0


def _write_markdown(output: Path, p: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# 核心区模型精度 + 固定背景伪影分析\n")
    lines.append(f"- 采集目录：`{p['capture_dir']}`")
    lines.append(f"- 光束中心：({p['centre'][0]:.1f}, {p['centre'][1]:.1f})")
    lines.append(f"- 网格：{p['grid']['n']}×{p['grid']['n']}，步长 {p['grid']['step_px']} px，"
                 f"外围阈值 r>{p['grid']['outer_r_px']:.0f} px")
    lines.append(f"- 重复帧：{p['repeat_frames']}，曝光扫描帧：{p['exposure_frames']}\n")

    # 侧车预测分析
    spa = p.get("sidecar_prediction", {})
    if spa.get("available"):
        lines.append("## 侧车内预测 vs 实测\n")
        lines.append("| 指标 | 值 |")
        lines.append("|---|---|")
        lines.append(f"| 整窗 Pearson | {_fmt(spa.get('pearson_full'))} |")
        lines.append(f"| 核心区 Pearson (r≤100px) | {_fmt(spa.get('pearson_core'))} |")
        lines.append(f"| 外围 Pearson (r>100px) | {_fmt(spa.get('pearson_outer'))} |")
        lines.append(f"| 核心区 NCC | {_fmt(spa.get('ncc_core'))} |")
        lines.append(f"| 外围 NCC | {_fmt(spa.get('ncc_outer'))} |")
        lines.append(f"| 核心区峰值比 | {_fmt(spa.get('peak_ratio_core'))} |")
        lines.append(f"| 径向剖面 bin_corr | {_fmt(spa.get('bin_corr'))} |")
        lines.append(f"| 平场 vs 实测 外围 Pearson | {_fmt(spa.get('pearson_flat_outer'))} |")
        lines.append("")

    # 补算预测分析
    pa = p.get("prediction_analysis", {})
    if pa.get("per_frame"):
        lines.append("## 补算预测 vs 实测（逐帧）\n")
        lines.append("| 帧 | 整窗 | 核心区 | 外围 | 径向 bin_corr | 峰位比 |")
        lines.append("|---|---|---|---|---|---|")
        for stem, r in pa["per_frame"].items():
            lines.append(
                f"| `{stem}` | {_fmt(r.get('pearson_full'))} | "
                f"{_fmt(r.get('pearson_core'))} | {_fmt(r.get('pearson_outer'))} | "
                f"{_fmt(r.get('bin_corr'))} | {_fmt(r.get('peak_ratio_core'))} |"
            )
        lines.append("")
    elif pa.get("skipped"):
        lines.append("## 补算预测\n")
        lines.append(f"跳过：{pa.get('reason', '')}\n")

    # 重复帧稳定性
    rs = p.get("repeat_stability", {})
    if rs:
        lines.append("## 重复帧稳定性（外围 NCC）\n")
        lines.append("| 形状 | 重复数 | 外围 NCC 中位 |")
        lines.append("|---|---|---|")
        for shape, r in rs.get("per_shape", {}).items():
            ncc = r.get("outer_ncc", {})
            lines.append(f"| {shape} | {r.get('repeat_count')} | {_fmt(ncc.get('median'))} |")
        s = rs.get("summary", {})
        lines.append(f"\n**汇总**：外围 NCC 中位 {_fmt(s.get('median'))}，"
                     f"范围 [{_fmt(s.get('min'))}, {_fmt(s.get('max'))}]，n={s.get('n')}\n")

    # 跨形状共享性
    cs = p.get("cross_shape", {})
    if cs and cs.get("summary", {}).get("n"):
        lines.append("## 跨形状外围共享性\n")
        lines.append("| 配对 | Pearson 中位 |")
        lines.append("|---|---|")
        for pair, r in cs.get("pairs", {}).items():
            lines.append(f"| {pair} | {_fmt(r.get('median'))} |")
        s = cs["summary"]
        lines.append(f"\n**汇总**：跨形状外围 Pearson 中位 {_fmt(s.get('median'))}，"
                     f"n={s.get('n')}\n")

    # 曝光扫描
    es = p.get("exposure_scan", {})
    if es and es.get("n"):
        lines.append("## 曝光扫描\n")
        lines.append("| 帧 | 倍数 | 曝光(ms) | 外围均值 | 核心区均值 |")
        lines.append("|---|---|---|---|---|")
        for r in es.get("per_frame", []):
            lines.append(
                f"| `{r['stem']}` | {r['multiplier']}× | {r['exposure_ms']:.4f} | "
                f"{r['outer_mean']:.1f} | {r['inner_mean']:.1f} |"
            )
        lin = es.get("linearity", {})
        if lin:
            lines.append(f"\n- 外围均值 vs 倍数 Pearson：{_fmt(lin.get('outer_pearson_vs_mult'))}")
            lines.append(f"- 核心区均值 vs 倍数 Pearson：{_fmt(lin.get('inner_pearson_vs_mult'))}")
            lines.append(f"- 外围均值比（相对 ×1.0）：{lin.get('outer_mean_ratios')}")
            lines.append(f"- 核心区均值比（相对 ×1.0）：{lin.get('inner_mean_ratios')}")
            lines.append("")

    # 侧车校验
    sc = p.get("sidecar", {})
    lines.append("## 侧车校验\n")
    if sc.get("available"):
        lines.append(f"- best_phase_ok：{sc.get('best_phase_ok')}")
        lines.append(f"- phase_grid：{sc.get('phase_grid_shape')}")
        lines.append(f"- frame：{sc.get('frame_shape')}")
        lines.append(f"- prediction：{sc.get('prediction_shape')}")
        lines.append(f"- zero_xy：{sc.get('zero_xy')}")
        lines.append(f"- exposure_ms：{sc.get('exposure_ms')}")
    else:
        lines.append(f"- 侧车不可用：{sc.get('reason', '未知')}")
    lines.append("")

    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _fmt(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
