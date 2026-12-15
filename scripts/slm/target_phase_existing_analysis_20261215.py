"""离线复算既有采集证据，不占用 SLM/CCD/激光。

本脚本只读两次新采集与 v4 机上裁决的原始帧和侧车文件，复用采集脚本中
已冻结的能量曲线、拟合与指标实现，核对 manifest/summary 数值、逐帧 SHA、
帧数、饱和与曝光，并把零级光斑诊断与扣减诊断单独列出。冻结判定（半平面
硬失败、三指标联合判据）原样保留，离线结果不改变任何既有裁决。

用法::

    .venv\\Scripts\\python.exe scripts/slm/target_phase_existing_analysis_20261215.py

输出目录为 ``data/debug/target_phase_existing_analysis_20261215/``。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from scripts.slm.target_phase_net_20261214 import analyze_machine_v4 as v4judge

PRE_DIR = ROOT / "data/capture/modulation_precheck_postrotation_20261215"
HALF_DIR = ROOT / "data/capture/halfplane_boundary_20261215_y"
V4_DIR = ROOT / "data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture"
DEFAULT_OUT = ROOT / "data/debug/target_phase_existing_analysis_20261215"

SHAPES = ("cross", "star")
METHODS = ("net", "net_tto", "transfer")
CORE_METRICS = ("ee_roi", "cv", "target_pearson")


def _load_frozen_module(name: str, path: Path) -> ModuleType:
    """按文件路径加载只读冻结实现，不修改被加载脚本。"""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载冻结实现: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PRE = _load_frozen_module(
    "frozen_modulation_precheck",
    ROOT / "scripts/slm/modulation_precheck_postrotation_20261214.py",
)
HALF = _load_frozen_module(
    "frozen_halfplane", ROOT / "scripts/slm/hwverify_halfplane_20261214.py"
)
S2B1 = _load_frozen_module(
    "frozen_illumination_map",
    ROOT / "scripts/slm/hwverify_s2b_illumination_map_20261210.py",
)


def sha256_file(path: Path) -> str:
    """文件 SHA-256。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    """数组字节 SHA-256（连续化后计算）。"""
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    """读取 JSON 对象。"""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    """原子写 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def utc_now() -> str:
    """UTC 时间戳。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def frame_stats(frame: np.ndarray, sat_level: float) -> dict[str, Any]:
    """逐帧峰值、峰值位置与饱和像素数（冻结饱和门限）。"""
    f = np.asarray(frame, dtype=np.float64)
    iy, ix = np.unravel_index(int(np.argmax(f)), f.shape)
    return {
        "peak": float(f[iy, ix]),
        "peak_xy": [int(ix), int(iy)],
        "saturated_px": int((f >= sat_level).sum()),
    }


def zero_disc_stats(frame: np.ndarray, cx: float, cy: float, radius: float) -> dict[str, Any]:
    """零级圆盘内的峰值、位置与能量占全帧比（仅诊断，不参与冻结判定）。"""
    f = np.asarray(frame, dtype=np.float64)
    h, w = f.shape
    x0, x1 = max(0, int(cx - radius)), min(w, int(cx + radius) + 1)
    y0, y1 = max(0, int(cy - radius)), min(h, int(cy + radius) + 1)
    sub = f[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
    vals = np.where(mask, sub, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(vals)), sub.shape)
    total = float(f.sum())
    energy = float(sub[mask].sum())
    return {
        "peak": float(sub[iy, ix]),
        "peak_xy": [int(x0 + ix), int(y0 + iy)],
        "energy": energy,
        "energy_fraction": energy / total if total > 0 else 0.0,
        "n_px": int(mask.sum()),
    }


def compare_numbers(
    recorded: Any, recomputed: Any, tol: float = 1e-9
) -> tuple[float, list[str]]:
    """递归比较记录值与复算值，返回最大绝对差和不一致路径。"""
    max_diff = 0.0
    mismatches: list[str] = []

    def walk(rec: Any, new: Any, path: str) -> None:
        nonlocal max_diff
        if isinstance(rec, dict) and isinstance(new, dict):
            if set(rec) != set(new):
                mismatches.append(f"{path}: keys {sorted(set(rec) ^ set(new))}")
            for key in rec.keys() & new.keys():
                walk(rec[key], new[key], f"{path}.{key}" if path else str(key))
        elif isinstance(rec, (list, tuple)) and isinstance(new, (list, tuple)):
            if len(rec) != len(new):
                mismatches.append(f"{path}: len {len(rec)} != {len(new)}")
            for i, (a, b) in enumerate(zip(rec, new)):
                walk(a, b, f"{path}[{i}]")
        elif isinstance(rec, bool) or isinstance(new, bool):
            if rec is not new:
                mismatches.append(f"{path}: {rec!r} != {new!r}")
        elif isinstance(rec, (int, float)) and isinstance(new, (int, float)):
            diff = abs(float(rec) - float(new))
            max_diff = max(max_diff, diff)
            if diff > tol:
                mismatches.append(f"{path}: {rec!r} != {new!r} (diff={diff:.3g})")
        elif isinstance(rec, str) or isinstance(new, str):
            if rec != new:
                mismatches.append(f"{path}: {rec!r} != {new!r}")
        elif rec is not None and new is not None and rec != new:
            mismatches.append(f"{path}: {rec!r} != {new!r}")

    walk(recorded, recomputed, "")
    return max_diff, mismatches


def precheck_verification() -> dict[str, Any]:
    """两遍 0/π 调制预检：逐帧 SHA/饱和/曝光与指标复算。"""
    manifest_path = PRE_DIR / "manifest.json"
    manifest = load_json(manifest_path)
    sat_level = PRE.FULL_SCALE * 0.95
    frame_checks: list[dict[str, Any]] = []
    for key, entry in sorted(manifest["frames"].items()):
        path = PRE_DIR / entry["file"]
        frame = np.load(path, allow_pickle=False)
        st = frame_stats(frame, sat_level)
        sha = sha256_file(path)
        ok = (
            sha == entry["sha256"]
            and list(frame.shape) == entry["shape"]
            and frame.dtype.name == entry["dtype"]
            and st["peak"] == entry["peak"]
            and st["saturated_px"] == entry["saturated_px"]
            and entry["exposure_ms"] <= PRE.EXPOSURE_CAP_MS
        )
        frame_checks.append({"key": key, "file": entry["file"], "sha256": sha, "ok": bool(ok)})

    passes: list[dict[str, Any]] = []
    pass_compare: dict[str, Any] = {}
    for name in ("pass1", "pass2"):
        exposure = float(manifest["passes"][name]["exposure_ms"])
        fs = [
            np.load(PRE_DIR / manifest["frames"][f"{name}_{tag}"]["file"], allow_pickle=False)
            for tag in ("f0", "f2", "f3")
        ]
        recomputed = PRE.analyze_pass(*fs, exposure)
        passes.append(recomputed)
        recorded = manifest["passes"][name]
        fields = ("centroid", "R0_px", "R", "E", "B", "saturated_px", "appendix")
        subset_rec = {k: recorded[k] for k in fields}
        subset_new = {k: recomputed[k] for k in fields}
        max_diff, mismatches = compare_numbers(subset_rec, subset_new)
        pass_compare[name] = {"max_abs_diff": max_diff, "mismatches": mismatches}

    judge = PRE.judge(passes)
    recorded_judge = {
        "verdict": manifest["verdict"],
        "checks": manifest["judge"]["checks"],
        "R_post": manifest["R_post"],
    }
    recomputed_judge = {
        "verdict": judge["verdict"],
        "checks": judge["checks"],
        "R_post": judge["R_post"],
    }
    jdiff, jmis = compare_numbers(recorded_judge, recomputed_judge)
    mismatches = [m for r in pass_compare.values() for m in r["mismatches"]] + jmis
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "frame_count": len(frame_checks),
        "frame_checks": frame_checks,
        "frames_all_ok": all(f["ok"] for f in frame_checks),
        "exposure_ms": sorted({e["exposure_ms"] for e in manifest["frames"].values()}),
        "passes": passes,
        "pass_comparison": pass_compare,
        "judge": judge,
        "judge_comparison": {"max_abs_diff": jdiff, "mismatches": jmis},
        "verdict_frozen": recorded_judge["verdict"],
        "recomputed_verdict": recomputed_judge["verdict"],
        "mismatches": mismatches,
    }


def halfplane_verification() -> dict[str, Any]:
    """y 轴两遍半平面扫描：能量曲线、拟合、判据与硬失败复算。"""
    cfg_path = HALF_DIR / "config.json"
    cfg = load_json(cfg_path)
    manifest = load_json(HALF_DIR / "halfplane_manifest.json")
    summary = load_json(HALF_DIR / "summary.json")
    sat_level = float(cfg["sat_level"])
    zero_peak = summary["precheck"]["zero_peak_cam"]
    grid = cfg["sweep_grids_px"]["y"]
    xs = np.arange(float(grid["lo"]), float(grid["hi"]) + 1e-9, float(grid["step"]))
    n_expected = int(grid["n_points"])

    cfg_ok = sha256_file(cfg_path) == manifest["config_sha256"]
    pre_manifest_ok = (
        sha256_file(PRE_DIR / "manifest.json") == cfg["precheck"]["manifest_sha256"]
    )
    frame_checks: list[dict[str, Any]] = []
    frame_shas: list[str] = []
    for p in (1, 2):
        for i in range(n_expected):
            path = HALF_DIR / "frames" / f"y_pass{p}_{i:04d}.npy"
            frame = np.load(path, allow_pickle=False)
            st = frame_stats(frame, sat_level)
            sha = sha256_file(path)
            frame_shas.append(sha)
            frame_checks.append({"file": path.relative_to(HALF_DIR).as_posix(), "sha256": sha, **st})
    extra = sorted(
        p.name for p in (HALF_DIR / "frames").glob("*.npy") if p.name not in {f["file"].split("/")[-1] for f in frame_checks}
    )
    sat_total = sum(int(f["saturated_px"]) for f in frame_checks)
    sat_frames = sum(int(f["saturated_px"] > 0) for f in frame_checks)

    passes: dict[int, dict[str, Any]] = {}
    curves: dict[int, list[float]] = {}
    diagnostics: dict[int, dict[str, Any]] = {}
    for p in (1, 2):
        ref = np.load(HALF_DIR / f"references/tilt_ref_y_pass{p}.npy", allow_pickle=False)
        fo = S2B1._first_order_peak(ref, (float(zero_peak[0]), float(zero_peak[1])))
        flat = np.load(HALF_DIR / "references/flat_start.npy", allow_pickle=False)
        ref_info = {"zero_peak_counts": float(flat.max())}
        energies: list[float] = []
        stats: list[dict[str, Any]] = []
        for i in range(n_expected):
            frame = np.load(HALF_DIR / "frames" / f"y_pass{p}_{i:04d}.npy", allow_pickle=False)
            energies.append(
                float(
                    S2B1._window_energy(
                        frame, fo["peak_cam"][0], fo["peak_cam"][1], HALF.FIRST_ORDER_HALF
                    )["E"]
                )
            )
            st = frame_stats(frame, sat_level)
            stats.append({"saturated_px": st["saturated_px"], "peak": st["peak"], "retakes": 0})
        E = np.asarray(energies, dtype=np.float64)
        res = HALF.analyze_axis("y", xs, E, fo, ref_info, stats)
        res["first_order"] = fo
        res["xs"] = [float(v) for v in xs]
        res["E"] = [float(v) for v in E]
        passes[p] = res
        curves[p] = energies
        quad = res["fit"]
        linear = res["fit_linear"]
        diagnostics[p] = {
            "converged_quad": bool(quad.get("converged")),
            "converged_linear": bool(linear.get("converged")),
            "rms_frac_quad": float(quad.get("rms_frac", float("nan"))),
            "rms_frac_linear": float(linear.get("rms_frac", float("nan"))),
            "quadratic_term_c2": quad.get("c2"),
            "r_quad": float(quad.get("R", float("nan"))),
            "r_linear": float(linear.get("R", float("nan"))),
            "cx_quad": float(quad.get("cx", float("nan"))),
            "cx_linear": float(linear.get("cx", float("nan"))),
            "r_rel_diff": abs(float(quad["R"]) - float(linear["R"])) / float(linear["R"]),
            "cx_abs_diff": abs(float(quad["cx"]) - float(linear["cx"])),
            "c5b_r_rel_tol": HALF.FIT_STABILITY_R_TOL,
            "c5b_cx_tol_px": HALF.FIT_STABILITY_CX_TOL,
            "plateau_n_ge_95pct": int((E >= 0.95 * E.max()).sum()),
            "signal": res["signal"],
            "first_order_peak_cam": [float(v) for v in fo["peak_cam"]],
        }

    r1 = float(passes[1]["fit"]["R"])
    r2 = float(passes[2]["fit"]["R"])
    d1 = float(passes[1]["d_star_px"])
    d2 = float(passes[2]["d_star_px"])
    recomputed_axis = {
        "passes": {str(p): bool(passes[p]["all_pass"]) for p in (1, 2)},
        "pass_fails": {
            f"pass{p}.{cid}": bool(ok)
            for p in (1, 2)
            for cid, ok in passes[p]["passes"].items()
            if not ok
        },
        "R_pass1": r1,
        "R_pass2": r2,
        "two_pass_r_ok": abs(r1 - r2) <= HALF.TWO_PASS_R_TOL,
        "two_pass_diff_px": abs(r1 - r2),
        "d_star_pass1_px": d1,
        "d_star_pass2_px": d2,
        "two_pass_dstar_ok": abs(d1 - d2) <= HALF.TWO_PASS_DSTAR_TOL,
        "two_pass_dstar_diff_px": abs(d1 - d2),
        "two_pass_dstar_tol_px": HALF.TWO_PASS_DSTAR_TOL,
        "cx_pass1": float(passes[1]["fit"]["cx"]),
        "cx_pass2": float(passes[2]["fit"]["cx"]),
    }
    recorded_axis = summary["axis_status"]["y"]
    keys = (
        "passes", "R_pass1", "R_pass2", "two_pass_r_ok", "two_pass_diff_px",
        "d_star_pass1_px", "d_star_pass2_px", "two_pass_dstar_ok",
        "two_pass_dstar_diff_px", "cx_pass1", "cx_pass2",
    )
    adiff, amis = compare_numbers(
        {k: recorded_axis[k] for k in keys}, {k: recomputed_axis[k] for k in keys}
    )
    sum_diff, sum_mis = compare_numbers(
        {
            "status": recorded_axis["status"],
            "saturated_px_total": summary["saturated_px_total"],
            "saturated_frames": summary["saturated_frames"],
        },
        {
            "status": "hard_fail" if not recomputed_axis["two_pass_r_ok"] else "ok",
            "saturated_px_total": sat_total,
            "saturated_frames": sat_frames,
        },
    )
    mismatches = [*amis, *sum_mis]
    if not str(summary["verdict"]).startswith("PUPIL_RADIUS"):
        mismatches.append("verdict: 冻结硬失败代号不一致")
    return {
        "config_sha256": sha256_file(cfg_path),
        "config_sha_matches_manifest": cfg_ok,
        "precheck_manifest_sha_matches_config": pre_manifest_ok,
        "frame_count": len(frame_checks),
        "frame_count_expected": 2 * n_expected,
        "extra_frames": extra,
        "frame_shas": frame_shas,
        "frame_checks": frame_checks,
        "saturated_px_total": sat_total,
        "saturated_frames": sat_frames,
        "exposure": manifest["exposure"],
        "zero_peak_cam": zero_peak,
        "first_order_peaks": {str(p): passes[p]["first_order"]["peak_cam"] for p in (1, 2)},
        "passes": {str(p): passes[p] for p in (1, 2)},
        "curves": {"xs": [float(v) for v in xs], "pass1": curves[1], "pass2": curves[2]},
        "diagnostics": {str(p): diagnostics[p] for p in (1, 2)},
        "recomputed_axis": recomputed_axis,
        "axis_comparison": {"max_abs_diff": adiff, "mismatches": amis},
        "summary_comparison": {"max_abs_diff": sum_diff, "mismatches": sum_mis},
        "verdict_frozen": summary["verdict"],
        "status_frozen": recorded_axis["status"],
        "mismatches": mismatches,
    }


def v4_verification() -> dict[str, Any]:
    """v4 33 帧：冻结分母、三指标、零级光斑与联合判据复算。"""
    analysis_path = V4_DIR / "analysis_v4.json"
    analysis = load_json(analysis_path)
    cfg_path = V4_DIR / "frozen_config.json"
    cfg = load_json(cfg_path)
    manifest = load_json(V4_DIR / "capture_manifest.json")
    factor = float(analysis["extrapolation_factor"])
    frozen, prov = v4judge.load_frozen(V4_DIR, factor)

    cfg_ok = sha256_file(cfg_path) == analysis["config_sha256"]
    manifest_ok = sha256_file(V4_DIR / "capture_manifest.json") == analysis["capture_manifest_sha256"]
    frame_rows = manifest["frames"]
    frame_checks: list[dict[str, Any]] = []
    for row in frame_rows:
        path = ROOT / Path(row["path"])
        frame = np.load(path, allow_pickle=False)
        sha = sha256_file(path)
        st = frame_stats(frame, 0.95 * 4095.0)
        ok = (
            sha == row["sha256"]
            and list(frame.shape) == row["shape"]
            and frame.dtype.name == row["dtype"]
            and st["peak"] == row["window_peak"]
            and st["peak_xy"] == row["full_frame_peak_xy"]
        )
        frame_checks.append({"label": row["label"], "sha256": sha, "ok": bool(ok)})
    sha_verify_ok = analysis["sha_verify"] == {"count": 30, "bad": 0}

    frozen_compare = compare_numbers(analysis["frozen_denominators"], frozen)[1]

    camera_xy = np.load(Path(prov["camera_xy_path"]), allow_pickle=False)
    objectives = {
        shape: legacy._load_target_objective(shape, Path(prov["plates_dir"]))
        for shape in SHAPES
    }
    cx, cy = frozen["flat_centroid_xy"]
    radius = float(frozen["zero_order_radius_px"])
    records: list[dict[str, Any]] = []
    metric_mismatches: list[str] = []
    for rec in analysis["records"]:
        path = V4_DIR / f"{rec['label']}.npy"
        frame = np.load(path, allow_pickle=False)
        metrics = legacy._group_metrics(
            frame, camera_xy, objectives[rec["shape"]], frozen, rec["shape"]
        )
        mdiff, mmis = compare_numbers(rec["metrics"], metrics)
        metric_mismatches.extend(mmis)
        disc = zero_disc_stats(frame, float(cx), float(cy), radius)
        records.append(
            {
                "label": rec["label"],
                "shape": rec["shape"],
                "method": rec["method"],
                "repeat": rec["repeat"],
                "metrics": metrics,
                "zero_disc": disc,
                "metric_max_abs_diff": mdiff,
                "zero_fraction_recorded": rec["metrics"]["zero_order_fraction"],
            }
        )

    group_medians: dict[str, dict[str, float]] = {}
    for method in METHODS:
        subset = [r for r in records if r["method"] == method]
        group_medians[method] = {
            metric: float(np.median([float(r["metrics"][metric]) for r in subset]))
            for metric in (*CORE_METRICS, "zero_order_fraction")
        }
        group_medians[method]["zero_disc_peak"] = float(
            np.median([r["zero_disc"]["peak"] for r in subset])
        )
        group_medians[method]["zero_disc_x"] = float(
            np.median([r["zero_disc"]["peak_xy"][0] for r in subset])
        )
        group_medians[method]["zero_disc_y"] = float(
            np.median([r["zero_disc"]["peak_xy"][1] for r in subset])
        )
    group_core_compare = compare_numbers(
        {
            m: {k: analysis["group_medians"][m][k] for k in CORE_METRICS}
            for m in METHODS
        },
        {
            m: {k: group_medians[m][k] for k in CORE_METRICS}
            for m in METHODS
        },
    )[1]

    plate_checks: list[dict[str, Any]] = []
    for name, plate in sorted(cfg["plates"].items()):
        for kind in ("gray", "phase"):
            path = Path(plate[f"{kind}_path"])
            sha = sha256_file(path)
            plate_checks.append(
                {"plate": name, "kind": kind, "sha256": sha, "ok": sha == plate[f"{kind}_sha256"]}
            )

    nominal = cfg["geometry"]["zero_order_centre_xy"]
    mismatches = [
        *frozen_compare,
        *metric_mismatches,
        *group_core_compare,
    ]
    if not (cfg_ok and manifest_ok and sha_verify_ok):
        mismatches.append("source_sha256: 配置/清单/帧 SHA 不一致")
    if not all(p["ok"] for p in plate_checks):
        mismatches.append("plates: 相位盘 SHA 不一致")
    if not all(f["ok"] for f in frame_checks):
        mismatches.append("frames: 逐帧 SHA/峰值不一致")

    return {
        "analysis_sha256": sha256_file(analysis_path),
        "config_sha256": sha256_file(cfg_path),
        "capture_manifest_sha256": sha256_file(V4_DIR / "capture_manifest.json"),
        "config_sha_matches_analysis": cfg_ok,
        "manifest_sha_matches_analysis": manifest_ok,
        "frame_count": len(frame_rows),
        "frame_checks": frame_checks,
        "sha_verify_recorded": analysis["sha_verify"],
        "sha_verify_ok": sha_verify_ok,
        "plate_checks": plate_checks,
        "exposure_ms": analysis["exposure_ms"],
        "flat_exposure_ms": analysis["flat_exposure_ms"],
        "extrapolation_factor": factor,
        "frozen_denominators": frozen,
        "frozen_denominators_mismatches": frozen_compare,
        "records": records,
        "group_medians": group_medians,
        "group_core_mismatches": group_core_compare,
        "group_joint_win_frozen": analysis["group_joint_win"],
        "instance_joint_wins_frozen": analysis["instance_joint_wins"],
        "joint_win_recomputed": {
            method: bool(
                group_medians[method]["ee_roi"] > group_medians["transfer"]["ee_roi"]
                and group_medians[method]["cv"] < group_medians["transfer"]["cv"]
                and group_medians[method]["target_pearson"]
                > group_medians["transfer"]["target_pearson"]
            )
            for method in ("net", "net_tto")
        },
        "zero_order_geometry": {
            "nominal_centre_xy": nominal,
            "metric_centre_xy": [float(cx), float(cy)],
            "radius_px": radius,
            "offset_px": float(np.hypot(float(cx) - float(nominal[0]), float(cy) - float(nominal[1]))),
            "target_box_clearance_px": cfg["geometry"]["target_box_to_zero_disc_clearance_px"],
        },
        "diagnostic_only": {
            "dark_subtracted_ee_roi": analysis["diagnostic_only_background_subtracted_ee_roi"],
            "note": "扣台基/扣零级仅作诊断，不参与冻结三指标判定",
        },
        "mismatches": mismatches,
    }


def render_figures(result: dict[str, Any], out_dir: Path) -> list[str]:
    """生成两张诊断图（曲线与零级比较），不写入报告目录。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    produced: list[str] = []
    half = result["halfplane"]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    for p in (1, 2):
        res = half["passes"][str(p)]
        xs = np.asarray(res["xs"], dtype=np.float64)
        E = np.asarray(res["E"], dtype=np.float64)
        ax.plot(xs, E, marker="o", ms=2.5, lw=1.2, label=f"pass {p} measured")
        ax.axvline(float(res["d_star_px"]), ls="--", lw=1.0, label=f"pass {p} d*")
    ax.set_xlabel("boundary position (CCD px)")
    ax.set_ylabel("first-order window energy (counts)")
    ax.set_title("Half-plane y scan: two passes")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    path = out_dir / "halfplane_curve.png"
    fig.savefig(path)
    plt.close(fig)
    produced.append(path.name)

    v4 = result["v4"]
    methods = list(METHODS)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), dpi=150)
    axes[0].bar(
        methods,
        [v4["group_medians"][m]["zero_order_fraction"] for m in methods],
        color=["#4c78a8", "#f58518", "#54a24b"],
    )
    axes[0].set_ylabel("zero-order energy / total")
    axes[0].set_title("Zero-order energy share")
    axes[1].bar(
        methods,
        [v4["group_medians"][m]["ee_roi"] for m in methods],
        color=["#4c78a8", "#f58518", "#54a24b"],
    )
    axes[1].set_ylabel("target-box energy / total")
    axes[1].set_title("Target ROI energy share")
    fig.tight_layout()
    path = out_dir / "v4_zeroorder.png"
    fig.savefig(path)
    plt.close(fig)
    produced.append(path.name)
    return produced


def run(args: argparse.Namespace) -> int:
    """执行离线复算并落盘。"""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "schema": "target-phase-existing-analysis/1",
        "generated_at_utc": utc_now(),
        "scope": "offline-only: no SLM/CCD/laser access, no device lock",
        "hardware_occupied": False,
        "precheck": precheck_verification(),
        "halfplane": halfplane_verification(),
        "v4": v4_verification(),
    }
    result["figures"] = render_figures(result, out)
    result["all_numeric_matches"] = all(
        not section["mismatches"] for section in (result["precheck"], result["halfplane"], result["v4"])
    )
    result["frozen_verdicts_preserved"] = {
        "precheck": result["precheck"]["verdict_frozen"],
        "halfplane": result["halfplane"]["verdict_frozen"],
        "v4_group_joint_win": result["v4"]["group_joint_win_frozen"],
        "v4_instance_joint_wins": result["v4"]["instance_joint_wins_frozen"],
    }
    write_json(out / "analysis.json", result)
    logger.info(
        "离线复算完成: 帧数 precheck={} halfplane={} v4={}; 数值一致={}; 产物={}",
        result["precheck"]["frame_count"],
        result["halfplane"]["frame_count"],
        result["v4"]["frame_count"],
        result["all_numeric_matches"],
        out,
    )
    return 0 if result["all_numeric_matches"] else 1


def build_parser() -> argparse.ArgumentParser:
    """CLI 参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出目录")
    return parser


def main() -> int:
    """入口。"""
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
