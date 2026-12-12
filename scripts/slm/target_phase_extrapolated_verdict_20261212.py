"""离线裁定：flat 0.034 ms 线性外推为 1.446 ms 分母，反演 vs 迁移 final 三指标联合判定。

只读输入、核对双清单 SHA；不开设备、不改冻结实现。严格未扣减唯一主口径。

* 帧由 capture_manifest.json::exposure_gate 自动定位每个 gate 收敛的最终 attempt
  （flat_gray0→0.034 ms；cross/star 的 inversion/transfer_final→1.446 ms），拒绝饱和、
  非 uint16 全幅、峰值越界或曝光非正，避免误用 pair_gate 1.061 ms 或饱和 flat。
* 分母是**推断**：flat 整帧（含台基）× k=1.446/0.034 线性外推，不是实测同曝光。
* 采样网格与目标以 plates_manifest.files 登记 SHA 为准（无登记时如实标 unregistered）。
* 主采样口径 = 双线性（冻结 inversion_bench_capture._sample_window，order=1）；
  整数(nearest) 与面积权重 |J| 版并列诊断，不参与判定。
* EE 主口径 = 裸 box 采样点求和 / 外推全帧 E0；CV = std(core) / 外推 flat 核心均值；
  Pearson = 采样整窗与目标相关（adapter._pearson）。
* 本批冻结 401×401 采样网格（2 px 步长、跨度 800 px、中心 1654.8/1107.1）为用户
  定案的正式主值；用户口径的 221² 属 12-09 批描述，本批无物理对应，不构造替代网格，
  也不得跨批横比绝对 EE。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.slm.target_phase_bench_capture_20261209 import (
    CORE_CV_MAX,
    EE_ROI_MIN,
    PEARSON_MIN,
)
from scripts.slm.target_phase_metric_adapter_20261211 import (
    _cv,
    _pearson,
    _sample_window_bilinear,
    _sample_window_nearest,
    load_sampling_grid,
)

DEFAULT_RUN = ROOT / "data/debug/target_phase_tool_20261211/pair_capture_converged_retry_20261212"
DEFAULT_PLATES = ROOT / "data/debug/target_phase_tool_20261211/phases"
DEFAULT_OUT = ROOT / "data/debug/target_phase_tool_20261211/extrapolated_verdict_20261212"
SHAPES = ("cross", "star")
SIDES = ("inversion", "transfer_final")
SAT = 4095
FULL_FRAME_HW = (1944, 2592)
PEAK_RANGE = (2000, 3600)
GRID_LABEL = "frozen_401_primary_authorized"
#: 仅用于定位诊断（扣固定台基求质心），不参与三指标、不进入分母。
LOCATE_PEDESTAL = 15.0


class VerdictError(RuntimeError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_out_dir(out_dir: Path, *inputs: Path) -> None:
    out = out_dir.resolve()
    for raw in inputs:
        src = raw.resolve()
        if out == src or src in out.parents or out in src.parents:
            raise VerdictError(f"输出目录 {out} 与输入 {src} 重叠，拒绝写入")


def _registry(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    files = manifest.get("plates_manifest", {}).get("files", {})
    return {name: rec for name, rec in files.items() if isinstance(rec, dict)}


def _check_registered(path: Path, registry: dict[str, dict[str, Any]],
                      name: str) -> dict[str, Any]:
    sha = _sha(path)
    rec = registry.get(name)
    if rec is None:
        return {"registered_in_plates_manifest": False, "sha256": sha}
    if rec.get("sha256") != sha:
        raise VerdictError(f"{name}: SHA {sha} 与 plates_manifest 登记 {rec.get('sha256')} 不符")
    return {"registered_in_plates_manifest": True, "sha256": sha,
            "sha256_registered": rec.get("sha256")}


def _final_gate_frame(manifest: dict[str, Any], gate: str, run: Path,
                      index: dict[str, dict[str, Any]], *,
                      expected_hw: tuple[int, int] = FULL_FRAME_HW,
                      expected_dtype: str = "uint16",
                      peak_range: tuple[float, float] = PEAK_RANGE) -> dict[str, Any]:
    g = manifest["exposure_gate"][gate]
    if not g.get("converged") or int(g.get("saturated_px", 1)) != 0:
        raise VerdictError(f"{gate}: 未收敛或饱和")
    last = g["attempts"][-1]
    rel = f"gate/{gate}/attempt_{int(last['attempt']):02d}_frame.npy"
    entry = index.get(rel)
    if entry is None:
        raise VerdictError(f"{gate}: manifest 无 {rel}")
    path = run / rel
    sha = _sha(path)
    if sha != entry["sha256"]:
        raise VerdictError(f"{rel}: SHA 不符 {sha} != {entry['sha256']}")
    raw = np.load(path, allow_pickle=False)
    if raw.dtype != np.uint16 or str(raw.dtype) != expected_dtype:
        raise VerdictError(f"{rel}: dtype {raw.dtype} 非 {expected_dtype}")
    if tuple(raw.shape) != tuple(expected_hw):
        raise VerdictError(f"{rel}: shape {tuple(raw.shape)} 非全幅 {expected_hw}")
    if list(raw.shape) != list(entry["shape"]) or str(raw.dtype) != entry["dtype"]:
        raise VerdictError(f"{rel}: dtype/shape 与 manifest 不符")
    exp = float(entry["exposure_ms_readback"])
    if exp <= 0 or exp != float(g["exposure_ms"]):
        raise VerdictError(f"{rel}: 曝光读回 {exp} 非正或与 gate {g['exposure_ms']} 不符")
    peak = int(raw.max())
    if not peak_range[0] <= peak <= peak_range[1]:
        raise VerdictError(f"{rel}: 峰值 {peak} 不在 {peak_range}")
    if peak != int(entry["peak"]):
        raise VerdictError(f"{rel}: 峰值 {peak} 与 manifest {entry['peak']} 不符")
    if int((raw >= SAT).sum()) != 0:
        raise VerdictError(f"{rel}: 含饱和像素")
    return {"gate": gate, "path": str(path), "sha256": sha, "dtype": str(raw.dtype),
            "shape": list(raw.shape), "exposure_ms_readback": exp,
            "requested_ms": entry.get("requested_ms"), "peak": peak,
            "saturated_px": 0, "frame": raw}


def _metrics(frame: np.ndarray, sampler, grid, obj, target, e0: float,
             flat_core_mean: float) -> dict[str, Any]:
    s = np.asarray(sampler(frame, grid.xy), dtype=np.float64)
    box_sum = float(s[obj.box].sum())
    box_sum_area = float((s[obj.box] * grid.area[obj.box]).sum())
    return {
        "ee_numerator_box_sum": box_sum,
        "ee_denominator_e0_extrapolated": e0,
        "ee_roi": box_sum / e0,
        "diag_ee_numerator_area_weighted": box_sum_area,
        "diag_ee_roi_area_weighted": box_sum_area / e0,
        "core_std": float(s[obj.core].std()),
        "core_mean_own": float(s[obj.core].mean()),
        "cv_denominator_flat_core_mean_extrapolated": flat_core_mean,
        "core_cv": _cv(s[obj.core], flat_core_mean),
        "target_pearson": _pearson(s, target),
    }


def _joint(inv: dict[str, Any], tr: dict[str, Any], ee_key: str) -> dict[str, Any]:
    def _diff(a: Any, b: Any) -> float | None:
        if a is None or b is None:
            return None
        return float(a) - float(b)

    d_ee = _diff(inv[ee_key], tr[ee_key])
    d_cv = _diff(inv["core_cv"], tr["core_cv"])
    d_p = _diff(inv["target_pearson"], tr["target_pearson"])
    wins = {"ee_up": d_ee is not None and d_ee > 0,
            "cv_down": d_cv is not None and d_cv < 0,
            "pearson_up": d_p is not None and d_p > 0}
    return {"delta_ee_inv_minus_tr": d_ee, "delta_cv_inv_minus_tr": d_cv,
            "delta_pearson_inv_minus_tr": d_p, **wins,
            "joint_inversion_wins": all(wins.values()),
            "verdict": "反演胜" if all(wins.values()) else "反演未胜（负结果）"}


def _diag(m: dict[str, Any]) -> dict[str, Any]:
    p = m["target_pearson"]
    return {"ee_ge_0.5": m["ee_roi"] >= EE_ROI_MIN, "cv_le_1.5": m["core_cv"] <= CORE_CV_MAX,
            "pearson_ge_0.5": None if p is None else p >= PEARSON_MIN,
            "note": "诊断参照，非硬停"}


def _location_diagnostic(frame: np.ndarray, grid, bounds: dict[str, float]) -> dict[str, Any]:
    """只读定位：最亮点与扣固定台基 15 的加权质心相对采样窗/目标框。不进入三指标。"""
    yy, xx = np.indices(frame.shape)
    peak_y, peak_x = np.unravel_index(int(np.argmax(frame)), frame.shape)
    weight = np.clip(frame.astype(np.float64) - LOCATE_PEDESTAL, 0.0, None)
    total = float(weight.sum())
    cx = float((weight * xx).sum() / total) if total > 0 else None
    cy = float((weight * yy).sum() / total) if total > 0 else None
    gx0, gx1 = float(grid.xy[..., 0].min()), float(grid.xy[..., 0].max())
    gy0, gy1 = float(grid.xy[..., 1].min()), float(grid.xy[..., 1].max())
    bx0, bx1 = bounds["x_min"], bounds["x_max"]
    by0, by1 = bounds["y_min"], bounds["y_max"]

    def inside(x: float, y: float, x0: float, x1: float, y0: float, y1: float) -> bool:
        return bool(x0 <= x <= x1 and y0 <= y <= y1)

    peak_in_box = inside(peak_x, peak_y, bx0, bx1, by0, by1)
    centroid_in_box = None if cx is None else inside(cx, cy, bx0, bx1, by0, by1)
    return {
        "peak_value": int(frame.max()),
        "peak_xy": [int(peak_x), int(peak_y)],
        "pedestal_subtracted_centroid_xy": [cx, cy],
        "pedestal_used": LOCATE_PEDESTAL,
        "sample_window_bounds": {"x": [gx0, gx1], "y": [gy0, gy1]},
        "target_box_bounds": {"x": [bx0, bx1], "y": [by0, by1]},
        "peak_inside_sample_window": inside(peak_x, peak_y, gx0, gx1, gy0, gy1),
        "centroid_inside_sample_window": (
            None if cx is None else inside(cx, cy, gx0, gx1, gy0, gy1)),
        "peak_inside_target_box": peak_in_box,
        "centroid_inside_target_box": centroid_in_box,
        "statement": ("最亮点与扣固定台基质心均在目标框外"
                      if (not peak_in_box and centroid_in_box is False)
                      else "最亮点或扣固定台基质心至少一项落在目标框内"),
        "used_in_metrics": False,
    }


def _load_target(plates: Path, shape: str, registry: dict[str, dict[str, Any]],
                 grid_shape: tuple[int, int]) -> tuple[np.ndarray, dict[str, Any]]:
    npy_path = plates / f"target_{shape}.npy"
    reg = _check_registered(npy_path, registry, f"target_{shape}.npy")
    target = np.asarray(np.load(npy_path, allow_pickle=False), dtype=np.float32)
    if target.shape != grid_shape:
        raise VerdictError(f"target_{shape}.npy {target.shape} 与网格 {grid_shape} 不符")
    npz_path = plates / f"{shape}_seed.npz"
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as z:
            if "target" not in z.files or not np.array_equal(z["target"], target):
                raise VerdictError(f"{npz_path.name} target 与登记 target_{shape}.npy 不符")
    reg.update({"path": str(npy_path), "npz_cross_checked": npz_path.exists()})
    return target, reg


def run(run_dir: Path, plates: Path, out_dir: Path, *,
        expected_hw: tuple[int, int] = FULL_FRAME_HW) -> dict[str, Any]:
    from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective

    _check_out_dir(out_dir, run_dir, plates)

    man_path = run_dir / "capture_manifest.json"
    raw_path = run_dir / "raw_manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    raw_man = json.loads(raw_path.read_text(encoding="utf-8"))
    index = {e["path"].replace("\\", "/"): e for e in manifest["frames"]}
    raw_index = {e["path"].replace("\\", "/"): e for e in raw_man["raw_files"]}
    registry = _registry(manifest)
    geometry = manifest["plates_manifest"].get("geometry", {})
    if tuple(geometry.get("ccd_shape_hw", ())) != tuple(expected_hw):
        raise VerdictError(f"plates_manifest 全幅 {geometry.get('ccd_shape_hw')} 非 {expected_hw}")

    grid_path = plates / "camera_xy.npy"
    grid_reg = _check_registered(grid_path, registry, "camera_xy.npy")
    grid = load_sampling_grid(grid_path)
    entry_shape = registry.get("camera_xy.npy", {}).get("shape")
    if entry_shape is not None and list(entry_shape[:2]) != list(grid.xy.shape[:2]):
        raise VerdictError(f"网格 {grid.xy.shape[:2]} 与登记 {entry_shape[:2]} 不符")

    flat = _final_gate_frame(manifest, "flat_gray0", run_dir, index, expected_hw=expected_hw)
    rel_flat = Path(flat["path"]).relative_to(run_dir).as_posix()
    if raw_index.get(rel_flat, {}).get("sha256") != flat["sha256"]:
        raise VerdictError("flat SHA 与 raw_manifest 不符")
    sources = [{k: v for k, v in flat.items() if k != "frame"}]
    target_bounds = geometry.get("target_bounds")
    if not isinstance(target_bounds, dict):
        raise VerdictError("plates_manifest.geometry 缺 target_bounds，拒绝无几何定位")
    shapes_out: dict[str, Any] = {}
    for shape in SHAPES:
        target, target_reg = _load_target(plates, shape, registry, grid.xy.shape[:2])
        obj = ShapeObjective(target)
        frames = {side: _final_gate_frame(manifest, f"{shape}_{side}", run_dir, index,
                                         expected_hw=expected_hw) for side in SIDES}
        locations = {}
        for side, f in frames.items():
            rel = Path(f["path"]).relative_to(run_dir).as_posix()
            if raw_index.get(rel, {}).get("sha256") != f["sha256"]:
                raise VerdictError(f"{rel}: raw_manifest SHA 不符")
            sources.append({k: v for k, v in f.items() if k != "frame"})
            locations[side] = _location_diagnostic(f["frame"], grid, target_bounds)
        exps = {f["exposure_ms_readback"] for f in frames.values()}
        if len(exps) != 1:
            raise VerdictError(f"{shape}: 两侧曝光不同 {exps}")
        num_exp = exps.pop()
        k = num_exp / flat["exposure_ms_readback"]
        flat_ext = flat["frame"].astype(np.float64) * k
        e0 = float(flat_ext.sum())
        per_cal: dict[str, Any] = {}
        for cal, sampler in (("bilinear", _sample_window_bilinear),
                             ("nearest", _sample_window_nearest)):
            fs = np.asarray(sampler(flat_ext, grid.xy), dtype=np.float64)
            fcm = float(fs[obj.core].mean())
            sides = {side: _metrics(f["frame"], sampler, grid, obj, target, e0, fcm)
                     for side, f in frames.items()}
            for m in sides.values():
                m["diagnostic_thresholds_not_hard_stop"] = _diag(m)
            per_cal[cal] = {
                "flat_core_mean_measured_0p034ms": fcm / k,
                "flat_core_mean_extrapolated": fcm,
                "sides": sides,
                "joint_main_bare_box_sum": _joint(sides["inversion"],
                                                  sides["transfer_final"], "ee_roi"),
                "diag_joint_area_weighted_ee": _joint(
                    sides["inversion"], sides["transfer_final"], "diag_ee_roi_area_weighted"),
            }
        shapes_out[shape] = {
            "grid_label": GRID_LABEL,
            "target": target_reg, "target_shape": list(target.shape),
            "box_samples": int(obj.box.sum()), "core_samples": int(obj.core.sum()),
            "numerator_exposure_ms": num_exp,
            "denominator_measured_exposure_ms": flat["exposure_ms_readback"],
            "extrapolation_factor": k,
            "e0_measured_0p034ms": float(flat["frame"].astype(np.float64).sum()),
            "e0_extrapolated": e0,
            "main_caliber": "bilinear",
            "calibers": per_cal,
            "verdict_main": per_cal["bilinear"]["joint_main_bare_box_sum"]["verdict"],
            "location_diagnostic_frames": locations,
        }

    result = {
        "scope": "extrapolated-denominator offline verdict, un-subtracted only",
        "grid_label": GRID_LABEL,
        "grid_label_note": "本批冻结 401×401 采样网格为正式主值：2 px 步长、跨度 800 px、"
                           "中心 x=1654.8/y=1107.1、目标边 600 px；221² 属 12-09 批描述，"
                           "本批无物理对应，不构造替代网格，不得跨批横比绝对 EE。",
        "inputs": {"capture_manifest": str(man_path), "capture_manifest_sha256": _sha(man_path),
                   "raw_manifest": str(raw_path), "raw_manifest_sha256": _sha(raw_path),
                   "grid": grid_reg, "grid_report": grid.report,
                   "plates_manifest_sha256": manifest.get("plates_manifest_sha256")},
        "geometry": geometry,
        "sources": sources,
        "extrapolation": {"factor": None, "formula": "1.446/0.034 (读回)",
                          "applied_to": "完整 flat 数组（含台基）线性缩放"},
        "assumptions": [
            "分母为推断：flat 0.034 ms 实测帧线性外推，非实测同曝光；分子 1.446 ms 实测，异曝光。",
            "线性依据仅为 flat 0.034 ms 峰值 3126<4095 且 0 饱和；单点未饱和不能验证 42.5 倍线性。",
            "台基/暗电平被同倍缩放（会高估分母台基分量），未扣减为唯一主口径。",
            "采样网格为已定案 401×401 正式主值：2 px 步长、跨度 800 px、中心 1654.8/1107.1；"
            "221² 属 12-09 批描述，本批无物理对应，不构造替代网格，不跨批横比绝对 EE。",
            "诊断阈值 EE≥0.5 / CV≤1.5 / Pearson≥0.5 仅参照，非硬停。",
            "定位诊断扣固定台基 15 仅为求质心，不进入 EE/CV/Pearson，也不改窗口。",
        ],
        "shapes": shapes_out,
    }
    factors = {v["extrapolation_factor"] for v in shapes_out.values()}
    if len(factors) != 1:
        raise VerdictError(f"各形状外推因子不一致 {factors}")
    result["extrapolation"]["factor"] = factors.pop()

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "extrapolated_verdict.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float),
                   encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    p.add_argument("--plates-dir", type=Path, default=DEFAULT_PLATES)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    a = p.parse_args(argv)
    r = run(a.run_dir, a.plates_dir, a.out_dir)
    for s, v in r["shapes"].items():
        b = v["calibers"]["bilinear"]
        print(s, "k=%.4f" % v["extrapolation_factor"], v["verdict_main"],
              json.dumps({sd: {kk: m[kk] for kk in ("ee_roi", "core_cv", "target_pearson")}
                          for sd, m in b["sides"].items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
