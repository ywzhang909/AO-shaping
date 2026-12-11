# -*- coding: utf-8 -*-
"""PSF-aware 反演 vs transfer shaping 上机对照采集。

用途
----
将离线 ``target_phase_inversion_20261210_bench_plates.py`` 产出的相位盘
（transfer shaping 优化器输出 vs 反演输出，cross/star 两个留出目标）
上机采集远场帧，做同曝光同会话的直接对比。判据与
``target_phase_robustness_scan_20261211/README.md`` 一致：EE_ROI↑ /
核心 CV↓ / target Pearson↑ 三指标联合同向为赢。

设计要点（与 ``target_phase_bench_capture_20261209.py`` 同纪律）
----------------------------------------------------------------
* **一次 open**：SLM 与相机只在会话开始时打开一次；全程 fail-fast。
* **锁与并发**：``DeviceLock.default("bench")`` 权威锁，take→全程持有→
  每阶段前复核；仓库根 ``bench.lock`` 属他车道文件，不删不抢，仅作并发哨兵。
* **证据口径**：每帧原始 CCD 独立 ``.npy``（相机原始 dtype、全帧尺寸）；
  相位命令 ``.npy``（驱动实际下发的面板灰度 uint16）；target/core 复用
  pilot 冻结网格；派生指标进小 JSON。
* **冻结分母**：EE_ROI 分母（全帧总能量）与核心区在采集**前**写入
  ``capture_manifest.json`` 的 ``frozen_denominators``，采集过程不改。
* **停止条件**：仅数据质量门——探针调制失败、台架忙/设备错误、饱和=0 与
  曝光窗口、漂移参考超出范围。绝对判线（EE_ROI≥0.5 / CV≤1.5）仅作诊断
  参照，不作硬停依据。

采集计划（10 帧）
-----------------
1. 探针调制验证 3 帧（dark / flat / Z4 defocus）
2. 冻结分母（flat 帧全帧能量 + 质心）
3. 每形状 3 帧：0 相位控制 → transfer 相位盘 → inversion 相位盘
   cross + star = 2 × 3 = 6 帧

用法（仓库根，项目 .venv）::

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_inversion_bench_capture_20261211.py \\
        --dry-run
    # 正式上机：
    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_inversion_bench_capture_20261211.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.slm.target_phase_offzero_geometry_20261211 import (
    CCD_SHAPE,
    TARGET_CENTRE_XY,
    TARGET_SIDE_PX,
    ZERO_ORDER_RADIUS_PX,
    ZERO_ORDER_REFERENCE_XY,
    camera_window,
    geometry_report,
)

logger = logging.getLogger("target_phase_inversion_bench_capture")

# 离线相位盘目录（bench_plates 产物）
PLATES_DIR = REPO_ROOT / "data/debug/target_phase_offzero_20261211/phases"
DEFAULT_OUT = REPO_ROOT / "data/debug/target_phase_offzero_capture_20261211"
REPO_BENCH_LOCK = REPO_ROOT / "bench.lock"

# 留出目标形状（未参与 few-shot 拟合）
TARGET_SHAPES = ("cross", "star")
# 每形状采集的相位盘标签
PLATE_VARIANTS = ("zero", "transfer", "inversion")

# 数据质量门（与 20261209 同口径）
EXPOSURE_PEAK_MIN = 2000.0
EXPOSURE_PEAK_MAX = 3600.0
EXPOSURE_MAX_ATTEMPTS = 8
DRIFT_MAX_PX = 15.0

# 诊断参照（非停止条件）
EE_ROI_MIN = 0.5
CORE_CV_MAX = 1.5
PEARSON_MIN = 0.5


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()


def _repo_lock_state() -> dict[str, Any] | None:
    if not REPO_BENCH_LOCK.is_file():
        return None
    st = REPO_BENCH_LOCK.stat()
    return dict(path=str(REPO_BENCH_LOCK), mtime=st.st_mtime,
                sha256=_sha256_file(REPO_BENCH_LOCK))


def _repo_lock_changed(base: dict[str, Any] | None, cur: dict[str, Any] | None) -> bool:
    if base is None and cur is None:
        return False
    if base is None or cur is None:
        return True
    return base.get("sha256") != cur.get("sha256") or abs(base.get("mtime", 0) - cur.get("mtime", 0)) > 1e-6


def _set_exposure(cam: Any, ms: float) -> float:
    ms = float(ms)
    if hasattr(cam, "reset_exposure_time"):
        cam.reset_exposure_time(ms)
    elif hasattr(cam, "set_exposure_time"):
        cam.set_exposure_time(ms)
    else:
        raise RuntimeError("相机不支持设置曝光")
    return float(cam.get_exposure_time_ms())


def _read_frame(cam: Any) -> np.ndarray:
    frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False)).copy()
    if frame.shape != CCD_SHAPE or frame.dtype != np.dtype("uint16"):
        raise CaptureHardStop(f"要求原生全幅 uint16，实际 {frame.shape} {frame.dtype}")
    return frame


def _display_and_grab(cam: Any, slm: Any, phase_rad: np.ndarray,
                      settle_s: float) -> tuple[np.ndarray, np.ndarray]:
    gray = np.ascontiguousarray(slm.create_phase_from_array(
        np.asarray(phase_rad, dtype=np.float64)))
    slm.display_data(gray)
    time.sleep(float(settle_s))
    frame = _read_frame(cam)
    return frame, np.asarray(gray)


def _saturation_count(frame: np.ndarray, full_scale: float) -> int:
    return int((np.asarray(frame) >= full_scale).sum())


def _sample_window(frame: np.ndarray, camera_xy: np.ndarray) -> np.ndarray:
    """按 CCD 浮点坐标双线性采样；不得把 CCD xy 当 SLM xy 或直接截断取整。"""
    from scipy.ndimage import map_coordinates
    return map_coordinates(np.asarray(frame, dtype=np.float64),
                           [camera_xy[..., 1], camera_xy[..., 0]],
                           order=1, mode="nearest")


def _energy_in_disc(frame: np.ndarray, cx: float, cy: float, radius: float) -> float:
    h, w = frame.shape
    yy, xx = np.mgrid[0:h, 0:w]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    return float(np.asarray(frame, dtype=np.float64)[mask].sum())


DARK_CORNER_PX = 128


def _corner_dark_level(frame: np.ndarray) -> float:
    """同曝光帧的四角中位数暗电平估计；不是独立暗库，仅供补充诊断。"""
    n = min(DARK_CORNER_PX, frame.shape[0] // 2, frame.shape[1] // 2)
    corners = np.concatenate([
        np.asarray(frame[:n, :n], dtype=np.float64).ravel(),
        np.asarray(frame[:n, -n:], dtype=np.float64).ravel(),
        np.asarray(frame[-n:, :n], dtype=np.float64).ravel(),
        np.asarray(frame[-n:, -n:], dtype=np.float64).ravel(),
    ])
    return float(np.median(corners))


def _measure_spot(frame: np.ndarray):
    from ao_shaping.utils.image.frame_analysis import measure_spot
    return measure_spot(frame)


# --------------------------------------------------------------------------- #
# 记录器
# --------------------------------------------------------------------------- #
@dataclass
class Recorder:
    root: Path
    manifest: dict[str, Any]

    def __post_init__(self) -> None:
        self.frames: list[dict[str, Any]] = []
        self.raw_files: list[dict[str, Any]] = []

    def save_frame(self, frame: np.ndarray, *, rel_path: str, label: str,
                   role: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.ascontiguousarray(frame)
        np.save(path, arr, allow_pickle=False)
        sha = _sha256_file(path)
        row = {"path": rel_path, "bytes": int(path.stat().st_size),
               "dtype": str(arr.dtype), "shape": list(arr.shape),
               "sha256": sha, "label": label, "role": role}
        if extra:
            row.update(extra)
        self.frames.append(row)
        self.raw_files.append(
            {"path": rel_path, "bytes": row["bytes"], "sha256": sha,
             "dtype": row["dtype"], "shape": row["shape"], "label": label, "role": role})
        return row

    def save_phase(self, gray: np.ndarray, rel_path: str, label: str,
                   phase_rad: np.ndarray) -> dict[str, Any]:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.ascontiguousarray(gray)
        np.save(path, arr, allow_pickle=False)
        row = {"path": rel_path, "bytes": int(path.stat().st_size),
               "dtype": str(arr.dtype), "shape": list(arr.shape),
               "sha256": _sha256_file(path), "label": label,
               "role": "phase_command",
               "phase_rad_sha256": _sha256_array(np.asarray(phase_rad, dtype=np.float64)),
               "gray_min": int(arr.min()), "gray_max": int(arr.max())}
        self.frames.append(row)
        self.raw_files.append(
            {"path": rel_path, "bytes": row["bytes"], "sha256": row["sha256"],
             "dtype": row["dtype"], "shape": row["shape"], "label": label,
             "role": "phase_command"})
        return row

    def flush(self) -> None:
        self.manifest["frames"] = self.frames
        _atomic_json(self.root / "capture_manifest.json", self.manifest)
        _atomic_json(self.root / "raw_manifest.json", {"raw_files": self.raw_files})


# --------------------------------------------------------------------------- #
# 并发哨兵
# --------------------------------------------------------------------------- #
class SentinelError(RuntimeError):
    """并发哨兵发现他车道占用。"""


class CaptureHardStop(RuntimeError):
    """数据质量门触发（任一触发即停手回报）。"""


class Concurrency:
    def __init__(self, lock: Any, baseline: dict[str, Any] | None) -> None:
        self.lock = lock
        self.baseline = baseline

    def check(self, stage: str) -> None:
        cur = _repo_lock_state()
        if _repo_lock_changed(self.baseline, cur):
            raise SentinelError(
                f"阶段 {stage}: 仓库根 bench.lock 变化，他车道占用，停手")


# --------------------------------------------------------------------------- #
# 探针调制验证
# --------------------------------------------------------------------------- #
def _stage_probe(cam: Any, slm: Any, rec: Recorder, args: Any) -> dict[str, Any]:
    """探针调制验证：dark / flat / Z4 defocus 三帧，确认光路可调。"""
    panel = (int(args.panel_h), int(args.panel_w))
    full_scale = float(2 ** int(args.bit_depth) - 1)
    settle = float(args.settle_s)

    _set_exposure(cam, float(args.exposure_dark))
    zeros = np.zeros(panel, dtype=np.float64)
    dark, gray_d = _display_and_grab(cam, slm, zeros, settle)
    rec.save_frame(dark, rel_path="probe/00_dark_pedestal.npy", label="dark",
                   role="zero", extra={"exposure_ms": float(args.exposure_dark)})
    rec.save_phase(gray_d, "phases/probe/00_dark_gray.npy", "dark", zeros)

    _set_exposure(cam, float(args.exposure_probe))
    flat, gray_f = _display_and_grab(cam, slm, zeros, settle)
    rec.save_frame(flat, rel_path="probe/01_flat.npy", label="flat_pre",
                   role="zero",
                   extra={"exposure_ms": float(args.exposure_probe),
                          "peak": int(flat.max())})
    rec.save_phase(gray_f, "phases/probe/01_flat_gray.npy", "flat_pre", zeros)

    # Z4 defocus 探针（Z2, Noll index 2）
    from ao_shaping.tools.kernels.bench_kernels import zernike_panel
    z4 = zernike_panel(
        {(2, 0): float(args.probe_amplitude)}, int(args.probe_radius),
        (int(args.probe_center[0]), int(args.probe_center[1])), panel,
    )
    z4 = np.clip(z4, -np.pi, np.pi)
    z4_frame, gray_z = _display_and_grab(cam, slm, z4, settle)
    rec.save_frame(z4_frame, rel_path="probe/02_z4_defocus.npy",
                   label="z4_defocus", role="transfer",
                   extra={"exposure_ms": float(args.exposure_probe),
                          "peak": int(z4_frame.max())})
    rec.save_phase(gray_z, "phases/probe/02_z4_gray.npy", "z4_defocus", z4)

    spot_flat = _measure_spot(flat)
    s_flat_cx, s_flat_cy = spot_flat.centroid_x, spot_flat.centroid_y
    spot_z4 = _measure_spot(z4_frame)
    centroid_delta = float(np.hypot(spot_z4.centroid_x - s_flat_cx,
                                   spot_z4.centroid_y - s_flat_cy))
    peak_ratio = float(z4_frame.max() / max(float(flat.max()), 1.0))
    measurable = bool(centroid_delta > 1.0 or peak_ratio < 0.97)

    return {
        "exposure_ms": float(args.exposure_probe),
        "peak": int(flat.max()),
        "full_scale": full_scale,
        "frames": ["probe/00_dark_pedestal.npy", "probe/01_flat.npy",
                   "probe/02_z4_defocus.npy"],
        "flat_centroid_xy": [s_flat_cx, s_flat_cy],
        "centroid_delta_px": centroid_delta,
        "peak_ratio": peak_ratio,
        "pass": measurable,
        "note": "探针调制验证：dark/flat/Z4 三帧；确认光路可调，不通过即停手",
    }


# --------------------------------------------------------------------------- #
# 曝光窗口与冻结分母
# --------------------------------------------------------------------------- #
def _determine_exposure_window(cam: Any, slm: Any, args: Any, settle_s: float
                               ) -> tuple[float, np.ndarray, dict[str, Any]]:
    full_scale = float(2 ** int(args.bit_depth) - 1)
    panel = (int(args.panel_h), int(args.panel_w))
    zeros = np.zeros(panel, dtype=np.float64)
    exposure = float(args.exposure_a)
    diag: dict[str, Any] = {"target_peak": [EXPOSURE_PEAK_MIN, EXPOSURE_PEAK_MAX],
                            "full_scale": full_scale, "attempts": []}
    for attempt in range(EXPOSURE_MAX_ATTEMPTS):
        exposure = _set_exposure(cam, exposure)
        flat, _ = _display_and_grab(cam, slm, zeros, settle_s)
        peak = float(flat.max())
        sat = _saturation_count(flat, full_scale)
        diag["attempts"].append({"attempt": attempt, "exposure_ms": exposure,
                                 "peak": peak, "saturation_px": sat})
        logger.info("exposure attempt=%d exposure_ms=%.6f peak=%.0f saturation=%d", attempt, exposure, peak, sat)
        if EXPOSURE_PEAK_MIN <= peak <= EXPOSURE_PEAK_MAX and sat == 0:
            diag["converged_attempt"] = attempt
            return exposure, flat, diag
        if peak > EXPOSURE_PEAK_MAX:
            exposure = max(0.01, exposure * 0.7)
        elif peak < EXPOSURE_PEAK_MIN:
            exposure = min(10.0, exposure * 1.4)
    raise CaptureHardStop(
        f"曝光窗口未收敛（{EXPOSURE_MAX_ATTEMPTS} 次尝试）: "
        f"最后 peak={diag['attempts'][-1]['peak']:.0f} sat={diag['attempts'][-1]['saturation_px']}")


def _freeze_denominators(flat_frame: np.ndarray, camera_xy: np.ndarray,
                         spot: Any, args: Any) -> dict[str, Any]:
    """采集前冻结 EE_ROI 分母（全帧总能量）与各形状核心区 CV 分母。"""
    total = float(np.asarray(flat_frame, dtype=np.float64).sum())
    cx, cy = float(spot.centroid_x), float(spot.centroid_y)
    zero = _energy_in_disc(flat_frame, cx, cy, float(args.zero_order_radius))
    sampled = _sample_window(flat_frame, camera_xy)

    from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective
    flat_core_mean_by_shape: dict[str, float] = {}
    for shape in TARGET_SHAPES:
        target = np.asarray(np.load(Path(args.plates_dir) / f"target_{shape}.npy"),
                            dtype=np.float32)
        obj = ShapeObjective(target)
        core_vals = sampled[obj.core]
        if core_vals.size == 0:
            raise CaptureHardStop(f"{shape}: 冻结核心掩膜为空")
        value = float(core_vals.mean())
        if not np.isfinite(value) or value <= 0:
            raise CaptureHardStop(f"{shape}: 平场核心均值非法: {value}")
        flat_core_mean_by_shape[shape] = value
    geometry = geometry_report(
        camera_xy, centre_xy=tuple(args.target_centre), side_px=float(args.target_side),
        zero_xy=(cx, cy), zero_radius_px=float(args.zero_order_radius),
        ccd_shape=flat_frame.shape)
    return {
        "total_energy": total,
        "ee_roi_denominator": total,
        "core_cv_denominator": "flat_core_mean_per_shape",
        "zero_order_energy": zero,
        "zero_order_radius_px": float(args.zero_order_radius),
        "zero_order_fraction": (zero / total) if total > 0 else 0.0,
        "flat_centroid_xy": [cx, cy],
        "flat_core_mean": float(sampled.mean()),
        "flat_core_mean_by_shape": flat_core_mean_by_shape,
        "dark_level_estimated": _corner_dark_level(flat_frame),
        "dark_estimator": f"same_frame_four_corner_median_{DARK_CORNER_PX}px",
        "geometry": geometry,
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "EE_ROI 分母=全帧总能量；核心 CV 分母=各形状平场核心掩膜均值；扣暗 EE 仅用同帧四角中位数估计作补充诊断",
    }


# --------------------------------------------------------------------------- #
# 目标形状与指标
# --------------------------------------------------------------------------- #
def _load_target_objective(shape: str, plates_dir: Path = PLATES_DIR):
    """从本批相位盘目录加载冻结目标，构建 ShapeObjective。"""
    from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective
    target = np.asarray(np.load(plates_dir / f"target_{shape}.npy"), dtype=np.float32)
    return ShapeObjective(target)


def _group_metrics(frame: np.ndarray, camera_xy: np.ndarray, objective,
                   frozen: dict[str, Any], shape: str) -> dict[str, Any]:
    """共用冻结指标实现；CV 分母固定为该形状的平场核心均值。"""
    from ao_shaping.algorithm.signal_processing.multishape_objective import image_metrics
    sampled = _sample_window(frame, camera_xy)
    m = image_metrics(sampled, objective)
    total = float(np.asarray(frame, dtype=np.float64).sum())
    frozen_e0 = float(frozen["total_energy"])
    box_energy = float(np.asarray(sampled, dtype=np.float64)[objective.box].sum())
    core_std = float(np.asarray(sampled, dtype=np.float64)[objective.core].std())
    flat_core_mean = float(frozen["flat_core_mean_by_shape"][shape])
    frozen_cv = core_std / flat_core_mean if flat_core_mean > 0 else None
    cx, cy = frozen["flat_centroid_xy"]
    zero = _energy_in_disc(frame, cx, cy, float(frozen["zero_order_radius_px"]))
    dark = _corner_dark_level(frame)
    dark_sampled = np.clip(np.asarray(sampled, dtype=np.float64) - dark, 0.0, None)
    dark_e0 = max(frozen_e0 - float(frozen["dark_level_estimated"]) * frame.size, 1.0)
    dark_box_energy = float(dark_sampled[objective.box].sum())
    return {
        "cv": frozen_cv, "mean": m["mean"], "legacy_per_frame_cv": m["cv"],
        "flat_core_mean_denominator": flat_core_mean,
        "ee_roi": (box_energy / frozen_e0) if frozen_e0 > 0 else 0.0,
        "ee_roi_window_denom": m["ee_roi"],
        "ee_roi_dark_estimated": dark_box_energy / dark_e0,
        "dark_level_estimated": dark,
        "target_peak": m["target_peak"],
        "target_pearson": m["target_pearson"],
        "zero_order_fraction": (zero / total) if total > 0 else 0.0,
    }


# --------------------------------------------------------------------------- #
# 采集主流程
# --------------------------------------------------------------------------- #
def _capture_plan(cam: Any, slm: Any, rec: Recorder, args: Any,
                  camera_xy: np.ndarray, frozen: dict[str, Any],
                  plates: dict[str, dict[str, np.ndarray]],
                   exposure_ms: float) -> dict[str, Any]:
    """采集每形状 3 帧：0 相位 → transfer → inversion。

    exposure_ms 必须是 _determine_exposure_window 收敛后的曝光，
    与冻结分母（flat 帧）保持同一曝光，不得回退到初始 exposure_a。
    """
    from ao_shaping.algorithm.signal_processing.multishape_objective import image_metrics

    panel = (int(args.panel_h), int(args.panel_w))
    zeros = np.zeros(panel, dtype=np.float64)
    settle = float(args.settle_s)
    _set_exposure(cam, exposure_ms)

    results: dict[str, Any] = {}
    for shape in TARGET_SHAPES:
        objective = _load_target_objective(shape, Path(args.plates_dir))
        shape_results: dict[str, Any] = {}
        for variant in PLATE_VARIANTS:
            Concurrency(None, rec.manifest["concurrency"]["repo_root_bench_lock_baseline"]).check(f"{shape}/{variant}")
            if variant == "zero":
                phase_rad = zeros
                phase_label = f"{shape}_zero"
            elif variant == "transfer":
                phase_rad = plates[shape]["transfer"]
                phase_label = f"{shape}_transfer"
            elif variant == "inversion":
                phase_rad = plates[shape]["inversion"]
                phase_label = f"{shape}_inversion"

            phase_sha = _sha256_array(np.asarray(phase_rad, dtype=np.float64))
            frame, gray = _display_and_grab(cam, slm, phase_rad, settle)
            rel = f"plan/{phase_label}_frame.npy"
            rec.save_frame(frame, rel_path=rel, label=phase_label, role=variant,
                           extra={"target_shape": shape, "exposure_ms": float(cam.get_exposure_time_ms()),
                                  "peak": int(frame.max()),
                                  "written_phase_sha256": phase_sha})
            phase_rel = rel.replace(".npy", "").replace("/", "_")
            rec.save_phase(gray, f"phases/plan/{phase_rel}_gray.npy", phase_label, phase_rad)
            rec.flush()
            if _saturation_count(frame, float(2 ** args.bit_depth - 1)):
                raise CaptureHardStop(f"{phase_label}: 全幅饱和像素非零")
            if variant == "zero":
                reference = _measure_spot(frame)
                drift = float(np.hypot(reference.centroid_x - frozen["flat_centroid_xy"][0],
                                       reference.centroid_y - frozen["flat_centroid_xy"][1]))
                if drift > DRIFT_MAX_PX:
                    raise CaptureHardStop(f"{phase_label}: 漂移 {drift:.3f} > {DRIFT_MAX_PX}")
            spot = _measure_spot(frame)
            m = _group_metrics(frame, camera_xy, objective, frozen, shape)
            shape_results[variant] = {
                "label": phase_label, "role": variant,
                "rel_path": rel, "centroid_xy": [float(spot.centroid_x), float(spot.centroid_y)],
                "peak": int(frame.max()), "metrics": m,
            }
            logger.info("[%s/%s] peak=%d ee_roi=%.4f cv=%s pearson=%.4f",
                        shape, variant, int(frame.max()), m["ee_roi"],
                        f"{m['cv']:.4f}" if m["cv"] is not None else "None",
                        m["target_pearson"])

        # 相对指标：inversion vs transfer（同曝光同会话直接对比）
        t = shape_results["transfer"]["metrics"]
        iv = shape_results["inversion"]["metrics"]
        cv_t = float(t["cv"]) if t["cv"] is not None else float("nan")
        cv_iv = float(iv["cv"]) if iv["cv"] is not None else float("nan")
        shape_results["delta_inversion_vs_transfer"] = {
            "d_ee_roi": float(iv["ee_roi"]) - float(t["ee_roi"]),
            "d_cv": cv_t - cv_iv,
            "d_target_pearson": float(iv["target_pearson"]) - float(t["target_pearson"]),
        }
        logger.info("[%s] Δ(inv-tr): dEE=%+.4f dCV=%+.4f dP=%+.4f",
                    shape,
                    shape_results["delta_inversion_vs_transfer"]["d_ee_roi"],
                    shape_results["delta_inversion_vs_transfer"]["d_cv"],
                    shape_results["delta_inversion_vs_transfer"]["d_target_pearson"])
        results[shape] = shape_results

    return results


# --------------------------------------------------------------------------- #
# dry-run stub 设备
# --------------------------------------------------------------------------- #
class _FakeSLM:
    def __init__(self, cam: "_FakeCam") -> None:
        self.cam = cam

    def create_phase_from_array(self, phase: np.ndarray) -> np.ndarray:
        wrapped = np.mod(np.asarray(phase, dtype=np.float64) + np.pi, 2 * np.pi) - np.pi
        return ((wrapped + np.pi) / (2 * np.pi) * 1023).astype(np.uint16)

    def display_data(self, gray: np.ndarray, wait_time_s: float | None = None) -> None:
        self.cam._rms = float(np.std(np.asarray(gray, dtype=np.float64))) / 1023.0 * 2 * np.pi


class _FakeCam:
    def __init__(self) -> None:
        self.exposure = 0.2
        self._rms = 0.0

    def reset_exposure_time(self, ms: float) -> None:
        self.exposure = float(ms)

    def get_exposure_time_ms(self) -> float:
        return self.exposure

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        h, w = 1944, 2592
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = 1227.0, 1103.0
        sigma = 20.0 + 55.0 * self._rms
        img = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2))
        peak = min(3200.0, 2600.0 * self.exposure / 0.2 * (1.0 / (1.0 + 2.0 * self._rms)))
        noise = np.random.default_rng(int(self.exposure * 1e4) + int(self._rms * 1e3)).normal(0, 3, (h, w))
        return np.clip(img * peak + noise, 0, 65535).astype(np.uint16)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plates-dir", type=Path, default=PLATES_DIR,
                   help="离线相位盘目录（bench_plates 产物）")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--cam-type", default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--bit-depth", type=int, default=12)
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--slm-wavelength", type=int, default=1064)
    p.add_argument("--panel-h", type=int, default=1200)
    p.add_argument("--panel-w", type=int, default=1920)
    p.add_argument("--settle-s", type=float, default=0.5)
    p.add_argument("--exposure-dark", type=float, default=0.02)
    p.add_argument("--exposure-probe", type=float, default=0.15)
    p.add_argument("--probe-amplitude", type=float, default=1.0)
    p.add_argument("--probe-radius", type=int, default=240)
    p.add_argument("--probe-center", type=float, nargs=2, default=[960.0, 600.0])
    p.add_argument("--exposure-a", type=float, default=0.2)
    p.add_argument("--core-radius", type=float, default=120.0)
    p.add_argument("--zero-order-radius", type=float, default=40.0)
    p.add_argument("--target-centre", type=float, nargs=2, default=list(TARGET_CENTRE_XY))
    p.add_argument("--target-side", type=float, default=TARGET_SIDE_PX)
    p.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    p.add_argument("--lock-timeout", type=float, default=600.0)
    p.add_argument("--dry-run", action="store_true", help="stub 设备，无硬件无锁")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 加载离线相位盘
    plates: dict[str, dict[str, np.ndarray]] = {}
    for shape in TARGET_SHAPES:
        tr_path = args.plates_dir / f"{shape}_transfer_phase_rad.npy"
        inv_path = args.plates_dir / f"{shape}_inverted_phase_rad.npy"
        if not (tr_path.is_file() and inv_path.is_file()):
            print(f"[error] 缺少相位盘: {tr_path} / {inv_path}", file=sys.stderr)
            return 1
        plates[shape] = {
            "transfer": np.load(tr_path),
            "inversion": np.load(inv_path),
        }
        print(f"[plates] {shape}: transfer {plates[shape]['transfer'].shape} "
              f"inversion {plates[shape]['inversion'].shape}")

    # camera_xy（与 20261209 同口径）
    camera_xy_path = args.plates_dir / "camera_xy.npy"
    camera_xy = np.load(camera_xy_path)
    geometry = geometry_report(camera_xy, centre_xy=tuple(args.target_centre),
                               side_px=args.target_side,
                               zero_xy=ZERO_ORDER_REFERENCE_XY)

    manifest: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": _git_head(),
        "mode": "dry_run" if args.dry_run else "live",
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "device": {"slm_number": args.slm_number, "cam_type": args.cam_type,
                   "cam_id": args.cam_id, "bit_depth": args.bit_depth,
                   "panel_shape": [args.panel_h, args.panel_w]},
        "plates_dir": str(args.plates_dir),
        "geometry_preflight": geometry,
        "plates_sha256": {
            f"{shape}_{variant}": _sha256_file(path)
            for shape in TARGET_SHAPES
            for variant, path in (("transfer", args.plates_dir / f"{shape}_transfer_phase_rad.npy"),
                                  ("inversion", args.plates_dir / f"{shape}_inverted_phase_rad.npy"))
        },
        "frozen_criteria": {
            "ee_roi": "↑ 为好（ROI 内能量占比，分母为采集前冻结的全帧总能量）",
            "cv": "↓ 为好（核心区变异系数）",
            "target_pearson": "↑ 为好（与目标形状的 Pearson 相关）",
            "note": "三指标联合同向才算赢；单指标不可拆分声明",
        },
    }

    baseline_lock = _repo_lock_state()
    manifest["concurrency"] = {
        "repo_root_bench_lock_baseline": baseline_lock,
        "note": "仓库根 bench.lock 属他车道文件，不删不抢，仅作并发哨兵基线",
    }

    rec = Recorder(args.out_dir, manifest)
    concurrency: Concurrency | None = None

    stack: ExitStack | None = None
    lock: Any = None

    try:
        if not args.dry_run:
            from contextlib import ExitStack
            from ao_shaping.tools.kernels.device_mutex import DeviceLock
            lock = DeviceLock.default("bench")
            if not lock.acquire(timeout=float(args.lock_timeout)):
                raise RuntimeError(f"权威锁获取失败: {lock.holder()}")
            logger.info("已取得权威锁 %s", lock.path)
            stack = ExitStack()
            logger.info("持锁等待 %.1fs，避免 SLM 两次开关间隔 <200s", args.post_acquire_delay_s)
            time.sleep(args.post_acquire_delay_s)
        concurrency = Concurrency(None, baseline_lock)

        if args.dry_run:
            cam = _FakeCam()
            slm = _FakeSLM(cam)
        else:
            from ao_shaping.drivers.ccd.common import create_camera
            from ao_shaping.drivers.slm.santec import Santec
            from ao_shaping.tools.slm.transfer.hardware import opened_device

            cam = stack.enter_context(opened_device(create_camera(
                args.cam_type, args.cam_id, exposure_time_ms=args.exposure_probe,
                bit_depth=args.bit_depth), attempts=1, delay_seconds=1.0))
            slm = stack.enter_context(opened_device(Santec(
                slm_number=args.slm_number, wavelength=args.slm_wavelength, video_mode=0),
                 attempts=1))
            slm.require_drive_board()
            manifest["device"]["wavelength_info"] = list(slm.get_wavelength_info())
            logger.info("相机与 SLM 已打开（单进程一次 open）")

        # 阶段 1：探针调制验证
        concurrency.check("probe")
        probe = _stage_probe(cam, slm, rec, args)
        manifest["probe"] = probe
        _atomic_json(args.out_dir / "optical_path_record.json", {
            "generated_at_utc": manifest["generated_at_utc"],
            "probe": probe,
        })
        rec.flush()
        logger.info("探针调制验证: pass=%s centroid_delta=%.2fpx peak_ratio=%.3f",
                    probe["pass"], probe["centroid_delta_px"], probe["peak_ratio"])
        if not probe["pass"]:
            raise RuntimeError("探针两帧远场无可测差异 → 停手")

        # 阶段 2：曝光窗口与冻结分母
        concurrency.check("exposure")
        exposure, flat_frame, exposure_diag = _determine_exposure_window(
            cam, slm, args, float(args.settle_s))
        manifest["exposure_window"] = exposure_diag
        manifest["exposure_ms"] = exposure
        rec.save_frame(flat_frame, rel_path="flat/exposure_flat.npy",
                       label="flat_exposure", role="zero",
                       extra={"exposure_ms": exposure, "peak": int(flat_frame.max())})
        flat_spot = _measure_spot(flat_frame)
        frozen = _freeze_denominators(flat_frame, camera_xy, flat_spot, args)
        manifest["frozen_denominators"] = frozen
        rec.flush()
        logger.info("冻结分母: total_energy=%.0f centroid=%.1f,%.1f",
                    frozen["total_energy"], frozen["flat_centroid_xy"][0],
                    frozen["flat_centroid_xy"][1])

        # 阶段 3：采集计划（每形状 3 帧）
        concurrency.check("plan")
        plan_results = _capture_plan(cam, slm, rec, args, camera_xy, frozen, plates,
                                     exposure_ms=exposure)
        manifest["plan_results"] = plan_results
        rec.flush()

        # 最终判定
        wins: dict[str, bool] = {}
        for shape in TARGET_SHAPES:
            d = plan_results[shape]["delta_inversion_vs_transfer"]
            # 三指标联合同向：EE↑ CV↓ Pearson↑
            ee_ok = d["d_ee_roi"] > 0
            cv_ok = d["d_cv"] > 0
            p_ok = d["d_target_pearson"] > 0
            wins[shape] = bool(ee_ok and cv_ok and p_ok)
            manifest.setdefault("verdicts", {})
            manifest["verdicts"][shape] = {
                "inversion_wins": wins[shape],
                "d_ee_roi": d["d_ee_roi"],
                "d_cv": d["d_cv"],
                "d_target_pearson": d["d_target_pearson"],
                "criteria": "EE_ROI↑ AND core CV↓ AND target Pearson↑（三指标联合同向）",
            }
            logger.info("[verdict] %s: inversion_wins=%s (dEE=%+.4f dCV=%+.4f dP=%+.4f)",
                        shape, wins[shape], d["d_ee_roi"], d["d_cv"], d["d_target_pearson"])

        rec.flush()
        logger.info("采集完成，输出目录: %s", args.out_dir)
        return 0

    except (SentinelError, CaptureHardStop) as exc:
        manifest["stop_reason"] = str(exc)
        logger.error("数据质量门触发: %s", exc)
        rec.flush()
        return 2
    except Exception as exc:
        manifest["stop_reason"] = repr(exc)
        logger.exception("采集异常")
        rec.flush()
        return 1
    finally:
        close_errors = []
        if stack is not None:
            try:
                stack.close()
            except Exception as exc:
                close_errors.append(repr(exc))
                logger.exception("关闭设备上下文失败")
        if lock is not None:
            try:
                lock.release()
            except Exception as exc:
                close_errors.append(repr(exc))
                logger.exception("释放权威锁失败")
        if not args.dry_run:
            try:
                _atomic_json(args.out_dir / "device_release.json",
                              {"released_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               "closed_normally": not close_errors, "close_errors": close_errors,
                               "lock_released": lock is not None and not close_errors})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
