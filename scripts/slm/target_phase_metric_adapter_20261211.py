# -*- coding: utf-8 -*-
"""目标相位指标适配层：冻结旧口径 vs 面积加权新口径（纯离线，不占设备）。

任务边界
--------
只新增本文件与同名单测；不改任何冻结脚本，不写原始数据，只把派生指标写到
``data/debug/target_phase_tool_20261211/metrics/``。

旧口径（原样复用冻结实现）
-------------------------
``scripts/slm/target_phase_bench_verify_20261210.py::_metric_row``（只读 import）：

* 采样是**整数截断** ``frame[y.astype(int), x.astype(int)]``（向下取整，不是四舍五入、
  也不是双线性）；列名里的 ``nearest`` 仅为兼容旧表保留，必须按“截断”理解；
* ``EE_ROI = Σ sampled[box] / E(0)`` —— 采样点直接求和，未计采样面积元；
* ``core CV = std(core) / mean(core)`` —— 分母是**本帧**核心均值；
* ``target_pearson`` 在整窗上算（目标掩膜 0/1 框内无方差，框内 Pearson 无定义）。

新口径（本文件新增，只在同批采样点上改两处定义）
-----------------------------------------------
* ``EE_ROI = Σ (sampled[box] × |J|[box]) / E(0)``，|J| 为 ``camera_xy`` 网格的
  局部面积元（CCD px²/采样点），使分子成为与全帧像素求和同量纲的面积积分；
* ``core CV = std(core) / flat_core_mean[shape]``，分母为本批**冻结**平场核心
  均值，跨帧可比；
* Pearson 对正面积元等比缩放不变，故只报一个值，并与旧行逐位核对。

分母与常数来源（逐项写入 ``frozen_sources.csv``）
------------------------------------------------
* E(0)：``<run>/capture_manifest.json::frozen_denominators.ee_roi_denominator``，
  并当场用 ``<run>/flat/exposure_flat.npy``（SHA-256 与清单一致）复算核对；
* 平场核心均值：同文件 ``::frozen_denominators.flat_core_mean_by_shape.<shape>``，
  并用该平场参考帧按冻结采样（双线性）复算核对；
* 采样网格：``<grid>.npy``（本批为 ``phases/camera_xy.npy``），面积元由差分
  ``|∂(x,y)/∂(row,col)|`` 求得。
本模块**不持有**任何 E(0)/核心均值常数：换批次只换 manifest、参考帧与网格。

面积元纪律
----------
任一样本 |J| 非有限、≤0 或网格退化即报错退出；采样点越出帧边界也报错，
绝不静默裁剪或假设一个面积常数。网格非均匀时按逐点 |J| 加权（这不是猜测，
是雅可比定义），但必须在报告里标出非均匀。

用法（仓库根，项目 .venv）::

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_metric_adapter_20261211.py
    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_metric_adapter_20261211.py \\
        --run-dir data/debug/target_phase_offzero_20261211/live \\
        --targets-dir data/debug/target_phase_offzero_20261211/phases \\
        --grid data/debug/target_phase_offzero_20261211/phases/camera_xy.npy \\
        --out-dir data/debug/target_phase_tool_20261211/metrics
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from scripts.slm.target_phase_bench_verify_20261210 import (
    _metric_row,
    _sample_window as _sample_window_nearest,
)
from scripts.slm.target_phase_inversion_bench_capture_20261211 import (
    _sample_window as _sample_window_bilinear,
)

DEFAULT_RUN_DIR = ROOT / "data/debug/target_phase_offzero_20261211/live"
DEFAULT_TARGETS_DIR = ROOT / "data/debug/target_phase_offzero_20261211/phases"
DEFAULT_GRID = DEFAULT_TARGETS_DIR / "camera_xy.npy"
DEFAULT_OUT_DIR = ROOT / "data/debug/target_phase_tool_20261211/metrics"

DEFAULT_VARIANTS = ("zero", "transfer", "inversion")
#: 冻结实现（旧口径）与采集脚本（本 run 的 plan 指标）复现容差。
REPLICA_RTOL = 1e-9
CORE_MEAN_RTOL = 1e-6
E0_RTOL = 1e-12


class MetricAdapterError(RuntimeError):
    """口径输入缺失、冻结常数与参考帧不一致或网格退化时直接停手。"""


@dataclass(frozen=True)
class SourceRecord:
    """一条分母/网格来源；字段名即 JSON 路径，可逐项追溯。"""

    file: str
    field: str
    value: Any
    used_by: str
    verification: str


@dataclass(frozen=True)
class SamplingGrid:
    """camera_xy 采样网格与其面积元。"""

    path: Path
    xy: np.ndarray
    area: np.ndarray
    report: dict[str, Any]


@dataclass(frozen=True)
class FrozenContext:
    """本批冻结分母与参考帧核对结果。"""

    run_dir: Path
    manifest_path: Path
    manifest: Mapping[str, Any]
    denominators: Mapping[str, Any]
    e0: float
    flat_core_mean_by_shape: Mapping[str, float]
    zero_order_radius_px: float
    dark_level_estimated: float
    flat_centroid_xy: tuple[float, float]
    flat_frame_path: Path
    sources: tuple[SourceRecord, ...]
    checks: tuple[dict[str, Any], ...]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    if not path.exists():
        raise MetricAdapterError(f"缺少清单文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise MetricAdapterError(f"{where} 缺少字段 {key}，禁止回退或假设")
    return mapping[key]


def _as_positive_float(value: Any, where: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise MetricAdapterError(f"{where} 非法（{value!r}），禁止回退或假设")
    return number


def load_sampling_grid(path: Path) -> SamplingGrid:
    """读取 camera_xy 并求逐点面积元 |J|（CCD px²/采样点）。"""
    if not path.exists():
        raise MetricAdapterError(f"缺少采样网格文件: {path}")
    xy = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    if xy.ndim != 3 or xy.shape[2] != 2:
        raise MetricAdapterError(f"camera_xy 形状应为 (rows, cols, 2)，实得 {xy.shape}")
    if min(xy.shape[0], xy.shape[1]) < 2:
        raise MetricAdapterError("camera_xy 少于 2×2 个采样点，无法定义面积元")
    if not np.all(np.isfinite(xy)):
        raise MetricAdapterError("camera_xy 含非有限值，无法定义面积元")

    d_x_d_col = np.gradient(xy[..., 0], axis=1)
    d_x_d_row = np.gradient(xy[..., 0], axis=0)
    d_y_d_col = np.gradient(xy[..., 1], axis=1)
    d_y_d_row = np.gradient(xy[..., 1], axis=0)
    jacobian = d_x_d_col * d_y_d_row - d_x_d_row * d_y_d_col
    area = np.abs(jacobian)
    if not np.all(np.isfinite(area)):
        raise MetricAdapterError("采样面积元含非有限值，禁止用猜测面积")
    if float(area.min()) <= 0.0:
        raise MetricAdapterError("采样网格退化或自交叠（|J|<=0），拒绝猜测面积元")

    step_x = np.diff(xy[..., 0], axis=1)
    step_y = np.diff(xy[..., 1], axis=0)
    drift_x = np.diff(xy[..., 0], axis=0)
    drift_y = np.diff(xy[..., 1], axis=1)
    median_x = float(np.median(step_x))
    median_y = float(np.median(step_y))
    uniform = bool(
        median_x > 0.0
        and median_y > 0.0
        and np.allclose(step_x, median_x, rtol=1e-9, atol=1e-12)
        and np.allclose(step_y, median_y, rtol=1e-9, atol=1e-12)
        and np.allclose(drift_x, 0.0, atol=1e-9)
        and np.allclose(drift_y, 0.0, atol=1e-9)
        and np.allclose(area, float(area.mean()), rtol=1e-9, atol=1e-12)
    )
    rows, cols = xy.shape[:2]
    span_x = float(xy[..., 0].max() - xy[..., 0].min())
    span_y = float(xy[..., 1].max() - xy[..., 1].min())
    sum_area = float(area.sum())
    footprint = float((rows - 1) * median_x * (cols - 1) * median_y)
    report = {
        "file": str(path),
        "shape_rows_cols": [rows, cols],
        "ccd_bounds_x": [float(xy[..., 0].min()), float(xy[..., 0].max())],
        "ccd_bounds_y": [float(xy[..., 1].min()), float(xy[..., 1].max())],
        "span_ccd_px": [span_x, span_y],
        "step_x_median": median_x,
        "step_y_median": median_y,
        "cross_term_max_abs": float(max(np.abs(drift_x).max(), np.abs(drift_y).max())),
        "area_min_ccd_px2": float(area.min()),
        "area_max_ccd_px2": float(area.max()),
        "area_uniform": uniform,
        "samples": int(area.size),
        "sum_area_ccd_px2": sum_area,
        "footprint_midpoint_ccd_px2": footprint,
        "edge_bias_relative": (sum_area / footprint - 1.0) if footprint > 0 else None,
        "conclusion": (
            "面积元由差分 Jacobian 求得；均匀步长时每点 |J|=step_x·step_y。"
            "Σ|J| 与中点求积覆盖面积之差仅为端点半格约定，已在 edge_bias_relative 标出。"
            if uniform
            else "网格非均匀：按逐点 |J| 加权（雅可比定义），不得当成常数。"
        ),
    }
    return SamplingGrid(path=path, xy=xy, area=area, report=report)


def _frame_index(manifest: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    frames = manifest.get("frames")
    if not isinstance(frames, list):
        raise MetricAdapterError("capture_manifest.json 缺少 frames 列表")
    index: dict[str, Mapping[str, Any]] = {}
    for row in frames:
        if not isinstance(row, dict) or "path" not in row:
            raise MetricAdapterError("capture_manifest.json 的 frames 行缺少 path")
        index[str(row["path"])] = row
    return index


def _load_verified_frame(path: Path, index: Mapping[str, Mapping[str, Any]],
                         where: str) -> np.ndarray:
    if not path.exists():
        raise MetricAdapterError(f"缺少帧文件: {path}")
    entry = index.get(where)
    if entry is None:
        raise MetricAdapterError(f"帧 {where} 未列入清单 frames，无法核对哈希")
    digest = _sha256_file(path)
    if digest != entry.get("sha256"):
        raise MetricAdapterError(f"帧 {where} SHA-256 与清单不符，拒绝使用")
    return np.asarray(np.load(path, allow_pickle=False))


def load_frozen_context(run_dir: Path, grid: SamplingGrid, targets_dir: Path,
                        shapes: Sequence[str]) -> FrozenContext:
    """读取冻结分母并逐项用参考帧复算核对；任一项不符即停手。"""
    manifest_path = run_dir / "capture_manifest.json"
    manifest = _load_json(manifest_path)
    denominators = _require(manifest, "frozen_denominators", str(manifest_path))
    if not isinstance(denominators, Mapping):
        raise MetricAdapterError("frozen_denominators 不是对象")

    e0 = _as_positive_float(
        _require(denominators, "ee_roi_denominator",
                 "frozen_denominators"),
        "frozen_denominators.ee_roi_denominator",
    )
    core_means = _require(denominators, "flat_core_mean_by_shape",
                          "frozen_denominators")
    if not isinstance(core_means, Mapping):
        raise MetricAdapterError("flat_core_mean_by_shape 不是对象")
    flat_core_mean_by_shape = {
        shape: _as_positive_float(
            _require(core_means, shape, "frozen_denominators.flat_core_mean_by_shape"),
            f"frozen_denominators.flat_core_mean_by_shape.{shape}",
        )
        for shape in shapes
    }
    zero_radius = _as_positive_float(
        _require(denominators, "zero_order_radius_px", "frozen_denominators"),
        "frozen_denominators.zero_order_radius_px",
    )
    centroid = _require(denominators, "flat_centroid_xy", "frozen_denominators")
    if len(centroid) != 2:
        raise MetricAdapterError("frozen_denominators.flat_centroid_xy 不是二元组")
    centroid_xy = (float(centroid[0]), float(centroid[1]))
    dark_level = float(_require(denominators, "dark_level_estimated",
                                "frozen_denominators"))

    index = _frame_index(manifest)
    flat_key = "flat/exposure_flat.npy"
    flat_path = run_dir / flat_key
    flat_frame = _load_verified_frame(flat_path, index, flat_key).astype(np.float64)
    recomputed_e0 = float(flat_frame.sum())
    if not math.isclose(recomputed_e0, e0, rel_tol=E0_RTOL, abs_tol=0.0):
        raise MetricAdapterError(
            "E(0) 与平场参考帧复算不一致: "
            f"manifest={e0!r} frame={recomputed_e0!r}"
        )

    from ao_shaping.algorithm.signal_processing.multishape_objective import (
        ShapeObjective,
    )

    sampled_flat = np.asarray(_sample_window_bilinear(flat_frame, grid.xy),
                              dtype=np.float64)
    checks: list[dict[str, Any]] = [
        {
            "check": "e0_vs_reference_frame_sum",
            "reference": flat_key,
            "manifest_value": e0,
            "recomputed_value": recomputed_e0,
            "relative_difference": 0.0,
            "passed": True,
        }
    ]
    for shape in shapes:
        seed_path = targets_dir / f"{shape}_seed.npz"
        if not seed_path.exists():
            raise MetricAdapterError(f"缺少目标文件: {seed_path}")
        target = np.asarray(np.load(seed_path, allow_pickle=True)["target"],
                            dtype=np.float32)
        plate_path = targets_dir / f"target_{shape}.npy"
        if plate_path.exists():
            plate = np.asarray(np.load(plate_path), dtype=np.float32)
            if not np.array_equal(plate, target):
                raise MetricAdapterError(
                    f"{shape}: target_{shape}.npy 与 {shape}_seed.npz 目标不一致"
                )
        objective = ShapeObjective(target)
        replica = float(sampled_flat[objective.core].mean())
        frozen_value = flat_core_mean_by_shape[shape]
        relative = abs(replica - frozen_value) / frozen_value
        checks.append({
            "check": f"flat_core_mean_replica[{shape}]",
            "reference": flat_key,
            "target": str(seed_path),
            "manifest_value": frozen_value,
            "recomputed_value": replica,
            "relative_difference": relative,
            "passed": relative <= CORE_MEAN_RTOL,
        })
        if relative > CORE_MEAN_RTOL:
            raise MetricAdapterError(
                f"{shape}: 冻结平场核心均值与参考帧复算不一致 "
                f"({frozen_value!r} vs {replica!r})"
            )

    sources = (
        SourceRecord(
            file=str(manifest_path),
            field="frozen_denominators.ee_roi_denominator",
            value=e0,
            used_by="EE 分母（旧/新口径共用）",
            verification=f"== Σ{flat_key}（SHA-256 与清单一致）",
        ),
        SourceRecord(
            file=str(manifest_path),
            field="frozen_denominators.total_energy",
            value=denominators.get("total_energy"),
            used_by="E(0) 同义字段（仅核对，不另取数）",
            verification="== ee_roi_denominator" if denominators.get(
                "total_energy") == e0 else "与 ee_roi_denominator 不同（未采用）",
        ),
        *(
            SourceRecord(
                file=str(manifest_path),
                field=f"frozen_denominators.flat_core_mean_by_shape.{shape}",
                value=flat_core_mean_by_shape[shape],
                used_by=f"新口径 core CV 分母（{shape}）",
                verification=f"== 平场参考帧双线性采样 {shape} core 掩膜均值",
            )
            for shape in shapes
        ),
        SourceRecord(
            file=str(manifest_path),
            field="frozen_denominators.zero_order_radius_px",
            value=zero_radius,
            used_by="冻结 _metric_row 扣零级诊断（不参与本层口径）",
            verification="原样传给旧口径",
        ),
        SourceRecord(
            file=str(manifest_path),
            field="frozen_denominators.core_cv_denominator",
            value=denominators.get("core_cv_denominator"),
            used_by="口径声明（应与本层新口径一致）",
            verification="按 flat_core_mean_per_shape 解释；未采用任何其它分母",
        ),
        SourceRecord(
            file=str(manifest_path),
            field="frozen_denominators.flat_core_mean",
            value=denominators.get("flat_core_mean"),
            used_by="仅核对，不采用（这是整窗均值，不是按形状核心掩膜均值）",
            verification="区别于 flat_core_mean_by_shape.<shape>",
        ),
        SourceRecord(
            file=str(manifest_path),
            field="frozen_denominators.dark_level_estimated",
            value=dark_level,
            used_by="节律说明：暗台基占 E(0) 的比例",
            verification="清单冻结值（采集脚本四角中位数）",
        ),
        SourceRecord(
            file=str(manifest_path),
            field="frozen_denominators.flat_centroid_xy",
            value=list(centroid_xy),
            used_by="冻结 _metric_row 零级盘中心（不参与本层口径）",
            verification="原样传给旧口径",
        ),
        SourceRecord(
            file=str(grid.path),
            field="<array> 由 np.gradient 求 |∂(x,y)/∂(row,col)|",
            value=grid.report["area_min_ccd_px2"],
            used_by="新口径 EE 面积元",
            verification=(
                f"逐点 |J|∈[{grid.report['area_min_ccd_px2']!r}, "
                f"{grid.report['area_max_ccd_px2']!r}] CCD px²"
            ),
        ),
        SourceRecord(
            file=str(manifest_path),
            field="plan_results.<shape>.<variant>.metrics",
            value="anchors",
            used_by="复算锚点（本 run 采集脚本写入的 bilinear 指标）",
            verification="与本层 bilinear 复算逐项比对",
        ),
    )
    logger.info("冻结分母已核对: E(0)={}, shapes={}", e0, ", ".join(shapes))
    return FrozenContext(
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
        denominators=denominators,
        e0=e0,
        flat_core_mean_by_shape=flat_core_mean_by_shape,
        zero_order_radius_px=zero_radius,
        dark_level_estimated=dark_level,
        flat_centroid_xy=centroid_xy,
        flat_frame_path=flat_path,
        sources=sources,
        checks=tuple(checks),
    )


def _assert_inside_frame(xy: np.ndarray, frame_shape: Sequence[int]) -> None:
    if len(frame_shape) != 2:
        raise MetricAdapterError(f"帧应为二维，实得形状 {tuple(frame_shape)}")
    height, width = int(frame_shape[0]), int(frame_shape[1])
    x, y = xy[..., 0], xy[..., 1]
    if x.min() < 0 or y.min() < 0 or x.max() > width - 1 or y.max() > height - 1:
        raise MetricAdapterError(
            "camera_xy 采样点越出帧边界: "
            f"x∈[{float(x.min()):.6g},{float(x.max()):.6g}] "
            f"y∈[{float(y.min()):.6g},{float(y.max()):.6g}] "
            f"frame={height}×{width}；拒绝静默裁剪"
        )


def _pearson(image: np.ndarray, target: np.ndarray) -> float | None:
    frame_values = np.asarray(image, dtype=np.float64)
    ref = np.asarray(target, dtype=np.float64)
    if frame_values.shape != ref.shape:
        raise MetricAdapterError("实测窗与目标掩膜未共用同一相机网格")
    if frame_values.size < 2 or frame_values.std() == 0 or ref.std() == 0:
        return None
    return float(np.corrcoef(frame_values.ravel(), ref.ravel())[0, 1])


def _cv(values: np.ndarray, denominator: float) -> float | None:
    return float(np.asarray(values, dtype=np.float64).std() / denominator)


def _plan_anchors(manifest: Mapping[str, Any], shape: str,
                  variant: str) -> Mapping[str, Any]:
    plan_results = _require(manifest, "plan_results", "capture_manifest.json")
    shape_rows = _require(plan_results, shape, "plan_results")
    variant_row = _require(shape_rows, variant, f"plan_results.{shape}")
    return _require(variant_row, "metrics", f"plan_results.{shape}.{variant}")


def _anchor_check(name: str, adapter_value: float | None,
                  anchor_value: Any) -> dict[str, Any]:
    if adapter_value is None or anchor_value is None:
        passed = adapter_value is None and anchor_value is None
        return {"metric": name, "adapter": adapter_value, "anchor": anchor_value,
                "difference": None, "passed": passed}
    difference = abs(float(adapter_value) - float(anchor_value))
    scale = max(abs(float(anchor_value)), 1e-300)
    return {"metric": name, "adapter": float(adapter_value),
            "anchor": float(anchor_value), "difference": difference,
            "passed": difference <= REPLICA_RTOL * scale}


def compute_variant_row(
    *,
    frame: np.ndarray,
    frame_key: str,
    grid: SamplingGrid,
    shape: str,
    variant: str,
    frozen: FrozenContext,
    dark: np.ndarray | None,
    targets_dir: Path = DEFAULT_TARGETS_DIR,
) -> dict[str, Any]:
    """在冻结旧口径之外，同批采样点上给出面积加权 EE 与冻结均值 CV。"""
    from ao_shaping.algorithm.signal_processing.multishape_objective import (
        ShapeObjective,
    )

    _assert_inside_frame(grid.xy, frame.shape)
    old = _metric_row(frame, grid.xy, targets_dir, shape, dict(frozen.denominators),
                      dark)
    verdict = old["verdict"]
    target = np.asarray(
        np.load(targets_dir / f"{shape}_seed.npz", allow_pickle=True)["target"],
        dtype=np.float32,
    )
    objective = ShapeObjective(target)
    box = objective.box
    core = objective.core

    sampled_nearest = np.asarray(_sample_window_nearest(frame, grid.xy),
                                 dtype=np.float64)
    sampled_bilinear = np.asarray(_sample_window_bilinear(frame, grid.xy),
                                  dtype=np.float64)
    area = grid.area
    e0 = frozen.e0
    flat_mean = frozen.flat_core_mean_by_shape[shape]

    ee_old_nearest = float(sampled_nearest[box].sum() / e0)
    ee_new_nearest = float((sampled_nearest[box] * area[box]).sum() / e0)
    ee_old_bilinear = float(sampled_bilinear[box].sum() / e0)
    ee_new_bilinear = float((sampled_bilinear[box] * area[box]).sum() / e0)

    core_nearest = sampled_nearest[core]
    core_bilinear = sampled_bilinear[core]
    core_mean_nearest = float(core_nearest.mean())
    cv_old_nearest = _cv(core_nearest, core_mean_nearest) if core_mean_nearest > 0 else None
    cv_new_nearest = _cv(core_nearest, flat_mean)
    core_mean_bilinear = float(core_bilinear.mean())
    cv_old_bilinear = (
        _cv(core_bilinear, core_mean_bilinear) if core_mean_bilinear > 0 else None
    )
    cv_new_bilinear = _cv(core_bilinear, flat_mean)

    pearson_nearest = _pearson(sampled_nearest, objective.target)
    pearson_bilinear = _pearson(sampled_bilinear, objective.target)
    frozen_pearson = verdict.get("target_pearson")
    pearson_matches_frozen = (
        pearson_nearest is None and frozen_pearson is None
    ) or (
        pearson_nearest is not None and frozen_pearson is not None
        and math.isclose(pearson_nearest, float(frozen_pearson),
                         rel_tol=0.0, abs_tol=1e-15)
    )

    anchors = _plan_anchors(frozen.manifest, shape, variant)
    checks = [
        _anchor_check("ee_old_bilinear_unweighted", ee_old_bilinear,
                      anchors.get("ee_roi")),
        _anchor_check("cv_old_bilinear_per_frame_mean", cv_old_bilinear,
                      anchors.get("legacy_per_frame_cv")),
        _anchor_check("cv_new_bilinear_flat_core_mean", cv_new_bilinear,
                      anchors.get("cv")),
        _anchor_check("pearson_bilinear", pearson_bilinear,
                      anchors.get("target_pearson")),
    ]
    failed = [row["metric"] for row in checks if not row["passed"]]
    if failed:
        raise MetricAdapterError(
            f"{shape}/{variant}: 与本 run 采集清单复算不一致: {', '.join(failed)}"
        )

    return {
        "shape": shape,
        "variant": variant,
        "frame_key": frame_key,
        "frame_shape": list(frame.shape),
        "e0_full_frame": e0,
        "e0_source_file": str(frozen.manifest_path),
        "e0_source_field": "frozen_denominators.ee_roi_denominator",
        "flat_core_mean": flat_mean,
        "cv_new_source_file": str(frozen.manifest_path),
        "cv_new_source_field": (
            f"frozen_denominators.flat_core_mean_by_shape.{shape}"
        ),
        "cv_old_source": (
            "frame/core mean（冻结 _metric_row: std(core)/mean(core)，"
            "整数截断采样）"
        ),
        "ee_new_source": (
            "Σ sampled[box]×|J|[box]/E(0)；|J| 来自 "
            f"{grid.path} 的差分 Jacobian"
        ),
        "pearson_source": "冻结 _metric_row target_pearson（整窗，整数截断采样）",
        "ee_old_nearest_unweighted": ee_old_nearest,
        "ee_new_nearest_area_weighted": ee_new_nearest,
        "ee_old_bilinear_unweighted": ee_old_bilinear,
        "ee_new_bilinear_area_weighted": ee_new_bilinear,
        "ee_area_factor_nearest": ee_new_nearest / ee_old_nearest,
        "ee_area_factor_bilinear": ee_new_bilinear / ee_old_bilinear,
        "cv_old_nearest_per_frame_mean": cv_old_nearest,
        "cv_new_nearest_flat_core_mean": cv_new_nearest,
        "cv_old_bilinear_per_frame_mean": cv_old_bilinear,
        "cv_new_bilinear_flat_core_mean": cv_new_bilinear,
        "core_mean_nearest": core_mean_nearest,
        "core_std_nearest": float(core_nearest.std()),
        "mean_ratio_nearest": core_mean_nearest / flat_mean,
        "pearson_nearest": pearson_nearest,
        "pearson_bilinear": pearson_bilinear,
        "pearson_matches_frozen_row": pearson_matches_frozen,
        "frozen_row_core_cv": verdict.get("core_cv"),
        "frozen_row_core_mean": verdict.get("core_mean"),
        "anchor_checks": checks,
    }


def cv_divergence(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """旧（本帧均值）与新（冻结平场均值）CV 的方向是否分歧。"""
    grouped: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["shape"]), {})[str(row["variant"])] = row
    conclusions: dict[str, Any] = {}
    epsilon = 1e-12
    for shape, variants in sorted(grouped.items()):
        if "transfer" not in variants or "inversion" not in variants:
            continue
        transfer = variants["transfer"]
        inversion = variants["inversion"]
        entry: dict[str, Any] = {}
        for label, prefix in (("nearest", "nearest"), ("bilinear", "bilinear")):
            key = ("cv_old_" + prefix + "_per_frame_mean", "cv_new_" + prefix +
                   "_flat_core_mean")
            old_transfer, old_inversion = (transfer[key[0]], inversion[key[0]])
            new_transfer, new_inversion = (transfer[key[1]], inversion[key[1]])
            if None in (old_transfer, old_inversion, new_transfer, new_inversion):
                entry[label] = {"available": False}
                continue
            delta_old = float(old_inversion) - float(old_transfer)
            delta_new = float(new_inversion) - float(new_transfer)
            sign_old = 0 if abs(delta_old) <= epsilon else (1 if delta_old > 0 else -1)
            sign_new = 0 if abs(delta_new) <= epsilon else (1 if delta_new > 0 else -1)
            entry[label] = {
                "available": True,
                "delta_cv_old_inversion_minus_transfer": delta_old,
                "delta_cv_new_inversion_minus_transfer": delta_new,
                "sign_old": sign_old,
                "sign_new": sign_new,
                "diverges": sign_old * sign_new < 0,
                "relative_gap_transfer": (
                    float(new_transfer) - float(old_transfer)
                ) / float(old_transfer) if float(old_transfer) else None,
                "relative_gap_inversion": (
                    float(new_inversion) - float(old_inversion)
                ) / float(old_inversion) if float(old_inversion) else None,
                "capability": "CV 越小越好：Δ>0 表示 inversion 比 transfer 更差",
            }
        pair = entry.get("nearest", {})
        if pair.get("available"):
            diverges = bool(pair["diverges"])
            entry["conclusion"] = (
                f"{shape}: ΔCV 旧={pair['delta_cv_old_inversion_minus_transfer']:+.6f}，"
                f"新={pair['delta_cv_new_inversion_minus_transfer']:+.6f}，"
                + ("方向分歧：口径会改变 inversion/transfer 的 CV 优劣判定。"
                   if diverges else
                   "方向一致：换分母不改变 CV 优劣判定，但绝对值不同"
                   f"（新旧相对差 transfer={pair['relative_gap_transfer']:+.2%}，"
                   f"inversion={pair['relative_gap_inversion']:+.2%}），"
                   "因此任何绝对阈值必须写明口径。")
            )
        conclusions[shape] = entry
    return conclusions


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MetricAdapterError(f"输出指标非有限值: {value!r}")
        return format(value, ".17g")
    return str(value)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]],
               fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _fmt(row.get(key)) for key in fieldnames})


def _select_dark_frame(manifest: Mapping[str, Any], index: Mapping[str, Any],
                       run_dir: Path) -> np.ndarray | None:
    candidates = [key for key, row in index.items()
                  if row.get("label") == "dark" and row.get("role") == "zero"
                  and len(row.get("shape", [])) == 2]
    preferred = "probe/00_dark_pedestal.npy"
    if preferred in candidates:
        key = preferred
    elif candidates:
        key = sorted(candidates)[0]
    else:
        logger.warning("清单未列出全帧暗帧：旧口径扣暗诊断将退到帧 1% 分位")
        return None
    return _load_verified_frame(run_dir / key, index, key)


RUN_COLUMNS = (
    "shape", "variant", "frame_key", "frame_shape",
    "e0_full_frame", "e0_source_file", "e0_source_field",
    "flat_core_mean", "cv_new_source_file", "cv_new_source_field",
    "cv_old_source", "ee_old_nearest_unweighted", "ee_new_nearest_area_weighted",
    "ee_new_source", "ee_old_bilinear_unweighted", "ee_new_bilinear_area_weighted",
    "ee_area_factor_nearest", "ee_area_factor_bilinear",
    "cv_old_nearest_per_frame_mean", "cv_new_nearest_flat_core_mean",
    "cv_old_bilinear_per_frame_mean", "cv_new_bilinear_flat_core_mean",
    "core_mean_nearest", "core_std_nearest", "mean_ratio_nearest",
    "pearson_nearest", "pearson_bilinear", "pearson_source",
    "pearson_matches_frozen_row", "frozen_row_core_cv", "frozen_row_core_mean",
)


def run_adapter(
    *,
    run_dir: Path = DEFAULT_RUN_DIR,
    targets_dir: Path = DEFAULT_TARGETS_DIR,
    grid_path: Path = DEFAULT_GRID,
    out_dir: Path = DEFAULT_OUT_DIR,
    shapes: Sequence[str] | None = None,
    variants: Sequence[str] | None = None,
) -> dict[str, Any]:
    """离线复算旧/新两套口径，写出 CSV 与 JSON；返回摘要。"""
    manifest = _load_json(run_dir / "capture_manifest.json")
    plan_results = _require(manifest, "plan_results", "capture_manifest.json")
    selected_shapes = tuple(shapes) if shapes else tuple(sorted(plan_results))
    selected_variants = tuple(variants) if variants else DEFAULT_VARIANTS

    grid = load_sampling_grid(grid_path)
    frozen = load_frozen_context(run_dir, grid, targets_dir, selected_shapes)
    index = _frame_index(manifest)
    dark = _select_dark_frame(manifest, index, run_dir)

    rows: list[dict[str, Any]] = []
    for shape in selected_shapes:
        shape_rows = _require(plan_results, shape, "plan_results")
        for variant in selected_variants:
            variant_row = _require(shape_rows, variant, f"plan_results.{shape}")
            frame_key = str(_require(variant_row, "rel_path",
                                     f"plan_results.{shape}.{variant}"))
            frame = _load_verified_frame(run_dir / frame_key, index, frame_key)
            row = compute_variant_row(
                frame=frame, frame_key=frame_key, grid=grid, shape=shape,
                variant=variant, frozen=frozen, dark=dark,
                targets_dir=targets_dir,
            )
            rows.append(row)
            logger.info(
                "{}/{}: EE 旧={} 新={}（×{}）; CV 旧={} 新={}; Pearson={}",
                shape, variant, row["ee_old_nearest_unweighted"],
                row["ee_new_nearest_area_weighted"], row["ee_area_factor_nearest"],
                row["cv_old_nearest_per_frame_mean"],
                row["cv_new_nearest_flat_core_mean"], row["pearson_nearest"],
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "metrics_old_new.csv", rows, RUN_COLUMNS)
    _write_csv(
        out_dir / "frozen_sources.csv",
        [
            {"file": source.file, "field": source.field, "value": source.value,
             "used_by": source.used_by, "verification": source.verification}
            for source in frozen.sources
        ],
        ("file", "field", "value", "used_by", "verification"),
    )

    e0 = frozen.e0
    frame_pixels = int(np.load(frozen.flat_frame_path, allow_pickle=False).size)
    pedestal_share = (frozen.dark_level_estimated * frame_pixels) / e0
    ee_factors = [row["ee_area_factor_nearest"] for row in rows]
    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "target_phase metric adapter: frozen old caliber vs area-weighted new",
        "run_dir": str(run_dir),
        "targets_dir": str(targets_dir),
        "manifest": {
            "file": str(frozen.manifest_path),
            "sha256": _sha256_file(frozen.manifest_path),
            "git_head": manifest.get("git_head"),
            "generated_at_utc": manifest.get("generated_at_utc"),
            "frozen_at_utc": frozen.denominators.get("frozen_at_utc"),
            "frozen_note": frozen.denominators.get("note"),
        },
        "denominators": {
            "e0_full_frame": e0,
            "e0_field": "frozen_denominators.ee_roi_denominator",
            "flat_core_mean_by_shape": dict(frozen.flat_core_mean_by_shape),
            "flat_core_mean_field": "frozen_denominators.flat_core_mean_by_shape.<shape>",
            "zero_order_radius_px": frozen.zero_order_radius_px,
            "dark_level_estimated": frozen.dark_level_estimated,
            "flat_centroid_xy": list(frozen.flat_centroid_xy),
            "reference_frame": str(frozen.flat_frame_path),
            "pedestal_share_of_e0": pedestal_share,
            "pedestal_note": (
                "E(0) 是全帧像素和，含暗台基；pedestal_share 为其占比。"
                "任何绝对 EE_ROI 判线都必须连同这个占比一起读。"
            ),
        },
        "sources": [
            {"file": source.file, "field": source.field, "value": source.value,
             "used_by": source.used_by, "verification": source.verification}
            for source in frozen.sources
        ],
        "reference_checks": list(frozen.checks),
        "sampling_grid": grid.report,
        "sampling_note": (
            "旧口径沿用冻结 _metric_row 的整数截断采样 "
            "frame[y.astype(int), x.astype(int)]（向下取整，不是四舍五入的 "
            "nearest，也不是双线性）；列名中的 nearest 仅为兼容旧表保留。"
            "新口径与采集清单锚点用双线性采样，两套列禁止混读。"
        ),
        "caliber_notes": {
            "ee_old": "Σ frame[int(y), int(x)][box] / E(0)（冻结 _metric_row，整数截断采样）",
            "ee_new": "Σ sampled[box]×|J|[box] / E(0)；|J| 由 camera_xy 差分 Jacobian 求得",
            "cv_old": "std(core)/mean(core)：分母是本帧核心均值（整数截断采样）",
            "cv_new": "std(core)/flat_core_mean_by_shape.<shape>：分母是本批冻结平场核心均值",
            "pearson": "整窗 Pearson；对正面积元等比缩放不变，故只报一个值",
            "source_columns": (
                "metrics_old_new.csv 每行自带 e0_source_file/e0_source_field、"
                "cv_new_source_file/cv_new_source_field（含形状实际键）与 cv_old_source，"
                "无需依赖 frozen_sources.csv 才能追溯分母出处。"
            ),
        },
        "ee_area_factor": {
            "min": min(ee_factors),
            "max": max(ee_factors),
            "note": (
                "|J| 在整张网格为常数时，新 EE 恰为旧 EE 的 |J| 倍；"
                "因此 EE 排序不变、绝对值量纲变为面积积分。"
                if grid.report["area_uniform"] else
                "网格非均匀：面积因子逐点不同，只能逐行读。"
            ),
        },
        "rows": rows,
        "cv_divergence": cv_divergence(rows),
    }
    summary_path = out_dir / "metrics_summary.json"
    summary_path.write_text(
        json.dumps(_jsonable(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("写出: {}, {}, {}",
                out_dir / "metrics_old_new.csv",
                out_dir / "frozen_sources.csv", summary_path)
    return summary


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR,
                        help="采集产物目录（含 capture_manifest.json）；换新采集时指向它")
    parser.add_argument("--targets-dir", type=Path, default=DEFAULT_TARGETS_DIR,
                        help="目标与采样网格目录（{shape}_seed.npz、target_*.npy）")
    parser.add_argument("--grid", type=Path, default=DEFAULT_GRID,
                        help="camera_xy.npy 采样网格；默认取 targets-dir 下同名文件")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="派生指标输出目录（只写这里）")
    parser.add_argument("--shape", action="append", dest="shapes",
                        help="只算指定形状（可重复）")
    parser.add_argument("--variant", action="append", dest="variants",
                        help="只算指定变体（可重复）")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = run_adapter(
        run_dir=args.run_dir,
        targets_dir=args.targets_dir,
        grid_path=args.grid,
        out_dir=args.out_dir,
        shapes=args.shapes,
        variants=args.variants,
    )
    logger.info("CV 分歧: {}", json.dumps(summary["cv_divergence"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
