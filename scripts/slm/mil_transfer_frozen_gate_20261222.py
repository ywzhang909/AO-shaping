# -*- coding: utf-8 -*-
"""下一轮单模型在环入口：冻结三指标诊断、前置门禁与自动停止条件。

用途
----
把既有 transfer 模型在环闭环（``mil_transfer_rounds_20261130``）对齐到冻结三指标
口径：目标中心/边长/采样网格/曝光/分母全部取自已冻结的 v4 采集，闭环每帧额外
按同一实现计算 EE_ROI / 核心区 CV / target Pearson，作为**诊断并列**记录。

判定纪律
--------
1. 冻结三指标三向同向（EE↑、CV↓、Pearson↑）才计胜；阈值只展示、不放宽。
2. 扣台基 / 扣零级只作诊断并列，不参与判定、不翻案。
3. 闭环自身的 ``1 - correlation + relative_l2`` 是窗口形状分，**不是**冻结三指标；
   两者分别记录，不互相替代。
4. 默认 plan-only：不创建输出、不加设备锁、不导入设备库。``--dry-run`` 用同口径
   离线回放跑通整条指标链；只有 ``--execute`` 才懒加载设备并复用既有闭环采集器。

设备停机期间只运行 plan-only / dry-run；本脚本不会自动打开 SLM、CCD 或申请采集锁。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _rel in ("", "src"):
    _path = str(ROOT / _rel)
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.slm.target_phase_inversion_bench_capture_20261211 import (
    _group_metrics,
    _load_target_objective,
)
from scripts.slm.target_phase_offzero_geometry_20261211 import camera_window

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# 冻结常量：取自 v4 正式采集，禁止在此放宽或改写冻结判定
# --------------------------------------------------------------------------- #
FROZEN_CAPTURE = (
    ROOT
    / "data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture"
)
FROZEN_ANALYSIS_JSON = FROZEN_CAPTURE / "analysis_v4.json"
FROZEN_CONFIG_JSON = FROZEN_CAPTURE / "frozen_config.json"
PLATES_DIR = ROOT / "data/debug/target_phase_offzero_20261211/phases"

#: 冻结绝对判线；仅作诊断展示，不改写冻结三指标的相对判定。
FROZEN_THRESHOLDS: dict[str, float] = {
    "ee_roi_min": 0.5,
    "core_cv_max": 1.5,
    "pearson_min": 0.5,
}
FROZEN_METRIC_KEYS = ("ee_roi", "cv", "target_pearson")
BOARD_TOLERANCE = 1e-12
DEVICE_TOUCHED = False

SCHEMA_CONFIG = "mil_transfer_frozen_gate/config/1"
SCHEMA_FRAMES = "mil_transfer_frozen_gate/frozen_frames/1"
SCHEMA_VERDICT = "mil_transfer_frozen_gate/verdict/1"
SCHEMA_CHECKLIST = "mil_transfer_frozen_gate/checklist/1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# --------------------------------------------------------------------------- #
# 冻结基线与配置
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FrozenBaseline:
    """v4 冻结基线：分母、采样网格、目标掩膜、参考相位与参考组中位。"""

    shape: str
    frozen: dict[str, Any]
    geometry: dict[str, Any]
    camera_xy: np.ndarray
    objective: Any
    reference_medians: dict[str, float]
    exposure_ms: float
    reference_phase_sha256: str


def load_frozen_baseline(
    shape: str = "star",
    *,
    reference_phase: Path | None = None,
) -> FrozenBaseline:
    """只读加载冻结基线，并校验采样网格与冻结配置逐点一致。"""
    if shape not in ("cross", "star"):
        raise ValueError(f"冻结目标仅支持 cross/star，收到 {shape!r}")
    analysis = json.loads(FROZEN_ANALYSIS_JSON.read_text(encoding="utf-8"))
    config = json.loads(FROZEN_CONFIG_JSON.read_text(encoding="utf-8"))
    geometry = config["geometry"]
    frozen = analysis["frozen_denominators"]
    if config["metric_source"] != (
        "scripts/slm/target_phase_inversion_bench_capture_20261211.py:"
        "_freeze_denominators/_group_metrics"
    ):
        raise ValueError("冻结指标来源与脚本实现不一致，拒绝复用")

    centre = tuple(float(v) for v in geometry["target_centre_xy"])
    side = float(geometry["target_side_px"])
    span = side + 200.0
    xy = camera_window(centre, span_px=span, stride_px=2.0)
    stored_xy = np.asarray(np.load(PLATES_DIR / "camera_xy.npy"), dtype=np.float64)
    if xy.shape != stored_xy.shape or not np.allclose(xy, stored_xy, rtol=0, atol=0):
        raise ValueError("冻结采样网格与 camera_xy.npy 不一致，拒绝复用")

    objective = _load_target_objective(shape, PLATES_DIR)
    ref = analysis["group_medians"]["transfer"]
    medians = {key: float(ref[key]) for key in FROZEN_METRIC_KEYS}

    plate = reference_phase or (PLATES_DIR / f"{shape}_transfer_phase_rad.npy")
    if not plate.is_file():
        raise FileNotFoundError(f"真实 transfer shaping 参考相位盘不存在：{plate}")
    phase = np.asarray(np.load(plate), dtype=np.float64)
    return FrozenBaseline(
        shape=shape,
        frozen=frozen,
        geometry=geometry,
        camera_xy=xy,
        objective=objective,
        reference_medians=medians,
        exposure_ms=float(config["exposure_ms"]),
        reference_phase_sha256=_sha256_array(phase),
    )


@dataclass(frozen=True)
class FrozenGateConfig:
    """下一轮单模型入口配置；所有几何与分母来自冻结基线。"""

    shape: str
    centre_xy: tuple[float, float]
    side_px: float
    span: int
    exposure_ms: float
    auto_expose: bool
    grid_size: int
    max_rounds: int
    max_consecutive_duplicate_candidates: int
    max_consecutive_gate_failures: int
    max_rounds_without_improvement: int
    refit_every: int
    candidate_policy: str
    baseline: FrozenBaseline

    def mil_cli_args(self, out: Path) -> list[str]:
        """生成既有闭环采集器的 CLI 参数；几何与曝光全部对齐冻结口径。"""
        return [
            "--out", str(out),
            "--shape", self.shape,
            "--centre-x", f"{self.centre_xy[0]:.6f}",
            "--centre-y", f"{self.centre_xy[1]:.6f}",
            "--side", f"{self.side_px:.6f}",
            "--span", str(self.span),
            "--exposure-ms", f"{self.exposure_ms:.6f}",
            "--no-auto-expose" if not self.auto_expose else "--auto-expose",
            "--max-rounds", str(self.max_rounds),
            "--max-consecutive-duplicate-candidates",
            str(self.max_consecutive_duplicate_candidates),
            "--max-consecutive-gate-failures", str(self.max_consecutive_gate_failures),
            "--max-rounds-without-improvement", str(self.max_rounds_without_improvement),
            "--refit-every", str(self.refit_every),
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_CONFIG,
            "created_utc": _utc_now(),
            "shape": self.shape,
            "geometry": {
                "centre_xy": list(self.centre_xy),
                "side_px": self.side_px,
                "span": self.span,
                "coordinate_system": self.baseline.geometry["coordinate_system"],
                "sampling_grid_hw": list(self.baseline.camera_xy.shape[:2]),
                "note": (
                    "闭环自身 analysis_grid 将中心取整到整数像素，与冻结 camera_xy "
                    "最多相差 0.2 px；冻结指标由 record 用冻结网格独立计算。"
                ),
            },
            "exposure_ms": self.exposure_ms,
            "auto_expose": self.auto_expose,
            "grid_size": self.grid_size,
            "stop_conditions": {
                "max_rounds": self.max_rounds,
                "max_consecutive_duplicate_candidates": self.max_consecutive_duplicate_candidates,
                "max_consecutive_gate_failures": self.max_consecutive_gate_failures,
                "max_rounds_without_improvement": self.max_rounds_without_improvement,
            },
            "candidate_policy": self.candidate_policy,
            "refit_every": self.refit_every,
            "frozen": {
                "denominators": self.baseline.frozen,
                "metric_source": (
                    "scripts/slm/target_phase_inversion_bench_capture_20261211.py:"
                    "_freeze_denominators/_group_metrics"
                ),
                "thresholds_diagnostic_only": FROZEN_THRESHOLDS,
                "transfer_reference_medians": self.baseline.reference_medians,
                "reference_phase_sha256": self.baseline.reference_phase_sha256,
            },
        }


def build_config(
    shape: str = "star",
    *,
    reference_phase: Path | None = None,
    grid_size: int = 384,
    max_rounds: int = 10,
) -> FrozenGateConfig:
    """从冻结基线构造下一轮配置；span=400 对应冻结的 ±400 px / 步长 2 网格。"""
    baseline = load_frozen_baseline(shape, reference_phase=reference_phase)
    centre = tuple(float(v) for v in baseline.geometry["target_centre_xy"])
    side = float(baseline.geometry["target_side_px"])
    span = int(round((side + 200.0) / 2.0))  # camera_window 半窗 400 px → span 400
    return FrozenGateConfig(
        shape=shape,
        centre_xy=centre,
        side_px=side,
        span=span,
        exposure_ms=baseline.exposure_ms,
        auto_expose=False,
        grid_size=grid_size,
        max_rounds=max_rounds,
        max_consecutive_duplicate_candidates=3,
        max_consecutive_gate_failures=3,
        max_rounds_without_improvement=6,
        refit_every=1,
        candidate_policy="auto",
        baseline=baseline,
    )


# --------------------------------------------------------------------------- #
# 冻结三指标记录器：包裹 Bench，不改变设备事务
# --------------------------------------------------------------------------- #
@dataclass
class FrozenFrameRecord:
    frame_id: int
    purpose: str
    exposure_ms: float
    metrics: dict[str, float | None]
    applied_phase_sha256: str | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "purpose": self.purpose,
            "exposure_ms": self.exposure_ms,
            "metrics": {
                k: (float(v) if v is not None else None) for k, v in self.metrics.items()
            },
            "applied_phase_sha256": self.applied_phase_sha256,
            "note": self.note,
        }


class FrozenMetricRecorder:
    """包裹任意 Bench，把每次采集的全幅帧按冻结口径算三指标。

    ``apply_phase``/``capture``/``close`` 完全透传；只在 ``capture`` 返回前用
    **冻结网格 + 冻结分母 + 冻结目标**计算一次三指标，绝不改动送去 refit 的帧。
    """

    def __init__(self, bench: Any, config: FrozenGateConfig) -> None:
        self.bench = bench
        self.config = config
        self.records: list[FrozenFrameRecord] = []
        self._current_phase_sha256: str | None = None

    def open(self) -> None:
        self.bench.open()

    def describe(self) -> dict[str, Any]:
        return self.bench.describe()

    def apply_phase(self, phase: np.ndarray, *, purpose: str = "candidate") -> str:
        self._current_phase_sha256 = _sha256_array(np.asarray(phase))
        return self.bench.apply_phase(phase, purpose=purpose)

    def capture(self, *, purpose: str = "candidate") -> Any:
        captured = self.bench.capture(purpose=purpose)
        metrics = _group_metrics(
            np.asarray(captured.frame),
            self.config.baseline.camera_xy,
            self.config.baseline.objective,
            self.config.baseline.frozen,
            self.config.shape,
        )
        self.records.append(
            FrozenFrameRecord(
                frame_id=int(captured.frame_id),
                purpose=purpose,
                exposure_ms=float(captured.exposure_ms),
                metrics={
                    key: (float(metrics[key]) if metrics[key] is not None else None)
                    for key in FROZEN_METRIC_KEYS
                },
                applied_phase_sha256=self._current_phase_sha256,
                note=(
                    "冻结口径：EE_ROI 分母=全帧总能量；CV 分母=该形状平场核心均值；"
                    "扣台基/扣零级未参与判定"
                ),
            )
        )
        return captured

    def close(self) -> None:
        self.bench.close()

    def write_frames(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "frozen_metrics.jsonl"
        path.write_text(
            "\n".join(
                json.dumps(r.to_dict(), ensure_ascii=False) for r in self.records
            )
            + "\n",
            encoding="utf-8",
        )
        return path


# --------------------------------------------------------------------------- #
# 停止条件与判定
# --------------------------------------------------------------------------- #
@dataclass
class StopCheck:
    stop: bool
    reason: str
    duplicate_streak: int = 0
    gate_fail_streak: int = 0
    rounds_without_improvement: int = 0


def evaluate_stop(
    rounds: Sequence[dict[str, Any]], config: FrozenGateConfig
) -> StopCheck:
    """按既有闭环的自动停止条件判定；不改变其阈值。"""
    dup_streak = 0
    gate_streak = 0
    stale = 0
    best: float | None = None
    for row in rounds:
        note = str(row.get("note") or "")
        if "重复候选" in note or row.get("duplicate_candidate") is True:
            dup_streak += 1
        else:
            dup_streak = 0
        if row.get("gate_ok") is False or row.get("decision") in ("gate_fail", "baseline_fail"):
            gate_streak += 1
        else:
            gate_streak = 0
        score = row.get("measured_score")
        if isinstance(score, (int, float)) and np.isfinite(score):
            value = float(score)
            if best is None or value < best - BOARD_TOLERANCE:
                best = value
                stale = 0
            else:
                stale += 1
    if len(rounds) >= config.max_rounds:
        return StopCheck(True, "达到最大轮数", dup_streak, gate_streak, stale)
    if dup_streak >= config.max_consecutive_duplicate_candidates:
        return StopCheck(True, "连续重复候选", dup_streak, gate_streak, stale)
    if gate_streak >= config.max_consecutive_gate_failures:
        return StopCheck(True, "连续门禁失败", dup_streak, gate_streak, stale)
    if stale >= config.max_rounds_without_improvement:
        return StopCheck(True, "连续无改进轮数达标", dup_streak, gate_streak, stale)
    return StopCheck(False, "继续", dup_streak, gate_streak, stale)


def joint_win(
    candidate: dict[str, float | None], reference: dict[str, float]
) -> tuple[bool, dict[str, bool]]:
    """冻结三指标三向同向；任一缺失或非法返回 False。"""
    flags: dict[str, bool] = {}
    for key in FROZEN_METRIC_KEYS:
        c = candidate.get(key)
        r = reference.get(key)
        if c is None or r is None or not np.isfinite(c) or not np.isfinite(r):
            return False, {k: False for k in FROZEN_METRIC_KEYS}
        if key == "ee_roi":
            flags[key] = bool(c > r + BOARD_TOLERANCE)
        elif key == "cv":
            flags[key] = bool(c < r - BOARD_TOLERANCE)
        else:
            flags[key] = bool(c > r + BOARD_TOLERANCE)
    return all(flags.values()), flags


def build_verdict(
    records: Sequence[FrozenFrameRecord], config: FrozenGateConfig
) -> dict[str, Any]:
    """按冻结口径判定；不输出任何扣减口径的翻案结论。"""
    candidate_rows = [r for r in records if r.purpose != "baseline"]
    by_id = {r.frame_id: r for r in records}
    wins: list[dict[str, Any]] = []
    for rec in candidate_rows:
        ok, flags = joint_win(rec.metrics, config.baseline.reference_medians)
        wins.append(
            {
                "frame_id": rec.frame_id,
                "metrics": rec.metrics,
                "joint_win": ok,
                "directions": flags,
            }
        )
    any_win = any(w["joint_win"] for w in wins)
    return {
        "schema": SCHEMA_VERDICT,
        "created_utc": _utc_now(),
        "shape": config.shape,
        "verdict": "GO" if any_win else "NO-GO",
        "rule": "冻结三指标三向同向（EE↑、CV↓、Pearson↑）；阈值仅诊断展示",
        "reference": {
            "source": "v4 formal_capture group_medians.transfer",
            "medians": config.baseline.reference_medians,
            "reference_phase_sha256": config.baseline.reference_phase_sha256,
        },
        "candidate_frames": wins,
        "baseline_frame_ids": [r.frame_id for r in records if r.purpose == "baseline"],
        "diagnostic_only": {
            "thresholds": FROZEN_THRESHOLDS,
            "statement": (
                "扣台基/扣零级及闭环窗口形状分均为诊断并列，不构成冻结判定，"
                "也不推翻既有冻结结论。"
            ),
        },
        "total_frames": len(records),
        "unique_frames": len(by_id),
        "device_touched": DEVICE_TOUCHED,
    }


# --------------------------------------------------------------------------- #
# 无设备离线回放
# --------------------------------------------------------------------------- #
@dataclass
class _SimCaptured:
    frame: np.ndarray
    frame_id: int
    exposure_ms: float
    full_scale: float = 4095.0
    monotonic_ns: int = 0


class _SimBench:
    """仅用于 dry-run：全幅定能量帧 + 目标形状位置的高斯增强。

    帧不是真实 CCD 图像，仅验证指标链、停止条件与判定结构；绝不写入实测结论。
    """

    def __init__(self, config: FrozenGateConfig, seed: int = 20261222) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.frame_id = 0
        self._phase: np.ndarray | None = None

    def open(self) -> None:
        self.frame_id = 0

    def describe(self) -> dict[str, Any]:
        return {"mode": "sim", "shape": self.config.shape}

    def apply_phase(self, phase: np.ndarray, *, purpose: str = "candidate") -> str:
        self._phase = np.asarray(phase, dtype=np.float64).copy()
        return f"sim_phase_{int(self._phase.size)}"

    def capture(self, *, purpose: str = "candidate") -> _SimCaptured:
        h, w = 1944, 2592
        frame = np.full((h, w), 800.0, dtype=np.float64)
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = self.config.baseline.geometry["zero_order_centre_xy"]
        frame += 50000.0 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 40.0**2)))
        tx, ty = self.config.centre_xy
        gain = 0.0 if self._phase is None else min(float(np.std(self._phase)), 0.5)
        frame += 1200.0 * gain * np.exp(
            -(((xx - tx) ** 2 + (yy - ty) ** 2) / (2 * 150.0**2))
        )
        frame += self.rng.normal(0.0, 2.0, size=frame.shape)
        self.frame_id += 1
        return _SimCaptured(frame, self.frame_id, self.config.exposure_ms)

    def close(self) -> None:
        return None


def build_checklist(config: FrozenGateConfig) -> dict[str, Any]:
    """逐项核对清单：目标、曝光、ROI/采样网格、指标分母与阈值（仅诊断）。"""
    from ao_shaping.algorithm.signal_processing.multishape_objective import target_at

    baseline = config.baseline
    frozen = baseline.frozen
    geometry = baseline.geometry
    analysis = json.loads(FROZEN_ANALYSIS_JSON.read_text(encoding="utf-8"))
    stored_target = np.load(PLATES_DIR / f"target_{config.shape}.npy")
    generated_target = target_at(
        baseline.camera_xy, config.shape, config.centre_xy, config.side_px
    )
    xy = baseline.camera_xy
    zero_xy = geometry["zero_order_centre_xy"]
    return {
        "schema": SCHEMA_CHECKLIST,
        "device_touched": DEVICE_TOUCHED,
        "target": {
            "shape": config.shape,
            "centre_xy": list(config.centre_xy),
            "side_px": config.side_px,
            "target_bounds": geometry["target_bounds"],
            "software_window_covers_target": bool(
                geometry["software_window_covers_target"]
            ),
            "zero_disc_target_box_overlap": bool(
                geometry["zero_disc_target_box_overlap"]
            ),
            "stored_target_sha256": _sha256_array(stored_target),
            "target_mask_matches_generated": bool(
                np.array_equal(stored_target, generated_target)
            ),
        },
        "exposure": {
            "frozen_exposure_ms": float(analysis["exposure_ms"]),
            "config_exposure_ms": float(config.exposure_ms),
            "flat_exposure_ms": float(analysis["flat_exposure_ms"]),
            "flat_extrapolation_factor": float(analysis["extrapolation_factor"]),
            "auto_expose": bool(config.auto_expose),
            "matches_frozen_capture": bool(
                abs(float(config.exposure_ms) - float(analysis["exposure_ms"])) < 1e-12
            ),
            "note": "曝光与冻结采集一致，自动曝光关闭；分母为异曝光线性外推。",
        },
        "roi_sampling_grid": {
            "camera_xy_shape_hw": [int(x) for x in xy.shape[:2]],
            "camera_xy_bounds": {
                "x_min": float(xy[..., 0].min()),
                "x_max": float(xy[..., 0].max()),
                "y_min": float(xy[..., 1].min()),
                "y_max": float(xy[..., 1].max()),
            },
            "span_half_px": int(config.span),
            "stride_px": 2.0,
            "centre_xy": list(config.centre_xy),
            "coordinate_system": geometry["coordinate_system"],
            "ccd_shape_hw": list(geometry["ccd_shape_hw"]),
            "zero_order_centre_xy": list(zero_xy),
            "zero_order_radius_px": float(geometry["zero_order_radius_px"]),
        },
        "metrics": {
            "metric_source": analysis["metric_source"],
            "frozen_metric_keys": list(FROZEN_METRIC_KEYS),
            "total_energy_denominator": float(frozen["total_energy"]),
            "dark_level_estimated": float(frozen["dark_level_estimated"]),
            "flat_core_mean_by_shape": {
                k: float(v) for k, v in frozen["flat_core_mean_by_shape"].items()
            },
            "reference_medians_transfer": baseline.reference_medians,
            "reference_phase_sha256": baseline.reference_phase_sha256,
            "thresholds_diagnostic_only": FROZEN_THRESHOLDS,
            "rule": (
                "冻结三指标三向同向（EE↑、CV↓、Pearson↑）才计胜；"
                "阈值仅诊断展示，不放宽。"
            ),
        },
    }


def run_dry_run(config: FrozenGateConfig, out_dir: Path) -> dict[str, Any]:
    """离线回放：用模拟设备跑通冻结三指标链；不导入设备库、不加锁。"""
    bench = _SimBench(config)
    recorder = FrozenMetricRecorder(bench, config)
    recorder.open()
    try:
        recorder.apply_phase(np.zeros((config.grid_size, config.grid_size)), purpose="baseline")
        recorder.capture(purpose="baseline")
        for index in range(config.max_rounds):
            phase = np.full(
                (config.grid_size, config.grid_size),
                0.02 * (index + 1),
                dtype=np.float64,
            )
            recorder.apply_phase(phase, purpose="candidate")
            recorder.capture(purpose="candidate")
    finally:
        recorder.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    recorder.write_frames(out_dir)
    verdict = build_verdict(recorder.records, config)
    (out_dir / "verdict.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "checklist.json").write_text(
        json.dumps(build_checklist(config), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("dry-run 完成：framed=%d verdict=%s", len(recorder.records), verdict["verdict"])
    return verdict


# --------------------------------------------------------------------------- #
# 前置门禁
# --------------------------------------------------------------------------- #
def preflight(config: FrozenGateConfig, out_dir: Path, *, execute: bool) -> str | None:
    """返回阻断原因；None 表示允许继续。"""
    if not FROZEN_ANALYSIS_JSON.is_file() or not FROZEN_CONFIG_JSON.is_file():
        return "冻结配置/分析文件缺失"
    if out_dir.exists() and any(out_dir.iterdir()):
        return "会话输出目录非空，拒绝覆盖既有证据"
    if execute and not config.baseline.reference_phase_sha256:
        return "真实 transfer 参考相位盘哈希缺失"
    return None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="独立证据目录")
    parser.add_argument("--shape", default="star", choices=("cross", "star"))
    parser.add_argument("--reference-phase", type=Path, default=None)
    parser.add_argument("--grid-size", type=int, default=384)
    parser.add_argument("--max-rounds", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true", help="模拟设备离线回放")
    parser.add_argument("--execute", action="store_true", help="真正占用设备（尚未开放）")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.dry_run and args.execute:
        logger.error("--dry-run 与 --execute 互斥")
        return 2
    if args.execute:
        logger.error("--execute 在本车道未开放：设备停机且入口尚未完成上机授权复核")
        return 2
    try:
        config = build_config(
            args.shape,
            reference_phase=args.reference_phase,
            grid_size=args.grid_size,
            max_rounds=args.max_rounds,
        )
    except (ValueError, FileNotFoundError) as exc:
        logger.error("冻结基线加载失败：%s", exc)
        return 2
    blocker = preflight(config, args.out, execute=args.execute)
    if blocker is not None:
        logger.error("前置门禁未通过：%s", blocker)
        return 2
    if args.dry_run:
        verdict = run_dry_run(config, args.out)
        logger.info("判定：%s（诊断口径，不替代冻结结论）", verdict["verdict"])
        return 0

    # plan-only：写配置与后续上机命令，不创建证据目录、不碰设备。
    print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2))
    print("后续上机命令（设备恢复且授权后由操作者执行）：")
    print("python scripts/slm/mil_transfer_rounds_20261130.py --execute "
          + " ".join(config.mil_cli_args(args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
