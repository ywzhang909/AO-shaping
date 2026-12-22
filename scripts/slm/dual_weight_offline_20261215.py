# -*- coding: utf-8 -*-
"""#266 双权重交替闭环的离线批量回灌（2026-12-15，纯 CPU，不占台架）。

设计口径见 ``report/beam-shaping/logs/plans/issue266_closed_loop_dual_weight_design_20261212.md``
§2.2（慢速交替，8–16 个相位/轮）、§4.2（逐轮判据）与 §5.1（纯离线可立即做）。
本脚本只做**离线回灌模拟**：A 权每个相位用 ``DifferentiableUniformityOptimizer``
在冻结 ``FrozenDefocusForward`` 上优化；S2 用存量 capture 样本重建回放目录
（``Recorder`` 格式，逐文件哈希），并把 A 产相位按同一格式写盘；B 权用
``PhysicalForwardFit`` 经 ``fit.main()`` 重拟合，但不写共享 ``latest``；S4 逐项
核验设计 §4.2 判据。

**边界**：回放帧属于存量样本自己的源相位，不是 A 产相位在 SLM 上的实测远场；
因此这里只验证数据流与判据执行，不构成真实闭环采纳证据。任何模式都不打开
SLM/CCD/激光，``--mode live`` 在本脚本一律拒绝。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    DifferentiableUniformityOptimizer,
    FrozenDefocusForward,
    UniformityObjective,
    load_frozen_parameters,
    policy_cv,
    recentre_window,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    gs_seed,
    target_at,
)
from ao_shaping.tools.slm.transfer import fit as _fit
from scripts.slm import dual_weight_loop_20261214 as _base
from scripts.slm.target_phase_inversion_bench_capture_20261211 import Recorder

SCHEMA = "ao_shaping.dual_weight_offline_batch/1"
MIN_PHASES_PER_ROUND = 8
MAX_PHASES_PER_ROUND = 16
DEFAULT_DATASET = _base.DEFAULT_DATASET
DEFAULT_CHECKPOINT = _base.DEFAULT_CHECKPOINT
DEFAULT_OUT = REPO_ROOT / "data/debug/dual_weight_offline_20261215"

# §4.2 判据阈值冻结（2026-12-17）：仅由干净基线存档派生，不加人为余量、取中位数。
# 推导与分布见 report/beam-shaping/logs/plans/issue266_dual_weight_threshold_freeze_20261217.md。
FROZEN_THRESHOLD_SOURCE = (
    "data/debug/dual_weight_clean_baseline_20261217/20261217T012318Z/report.json")
FROZEN_A_CV_TARGET = 0.23089722740005592
FROZEN_B_RELATIVE_L1_TARGET = 0.6000237917599613
FROZEN_THRESHOLD_TOL = 1e-9
FROZEN_THRESHOLDS: dict[str, Any] = {
    "source_baseline_archive": FROZEN_THRESHOLD_SOURCE,
    "frozen_date": "2026-12-17",
    "margin": 0.0,
    "derived_from": {
        "A_target_cv": "median(baseline round_00 per_phase cv_final, n=8)",
        "B_forward_relative_l1": (
            "baseline holdout_fidelity(validation, n=12).relative_l1_median"),
    },
    "A_target_cv": FROZEN_A_CV_TARGET,
    "B_forward_relative_l1": FROZEN_B_RELATIVE_L1_TARGET,
    "tolerance": FROZEN_THRESHOLD_TOL,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def validate_phases_per_round(n: int) -> int:
    """慢速交替口径：每轮 8–16 个相位（设计 §2.2）。"""
    n = int(n)
    if not MIN_PHASES_PER_ROUND <= n <= MAX_PHASES_PER_ROUND:
        raise ValueError(
            f"phases-per-round must be in [{MIN_PHASES_PER_ROUND}, "
            f"{MAX_PHASES_PER_ROUND}], got {n}")
    return n


def phase_seed_variants(seed: np.ndarray, n: int, *, rng_seed: int,
                        amplitude: float = 0.03) -> list[np.ndarray]:
    """从同一 GS 起点生成 n 个平滑随机扰动相位，避免批次内完全同相。"""
    n = validate_phases_per_round(n)
    seed = np.asarray(seed, dtype=np.float64)
    rng = np.random.default_rng(int(rng_seed))
    sigma = max(2.0, seed.shape[0] / 48.0)
    variants = [seed.copy()]
    for _ in range(n - 1):
        noise = gaussian_filter(rng.normal(size=seed.shape), sigma=sigma, mode="wrap")
        noise = noise - float(noise.mean())
        scale = float(np.std(noise))
        if scale > 1e-12:
            noise = noise * (float(amplitude) / scale)
        variants.append(seed + noise)
    return variants


def cv_monotonic(cv_series: list[float], *, tol: float = 1e-9) -> bool:
    """A 权均匀度收敛判据：逐步 CV 非增（容差仅吸收浮点抖动）。"""
    if len(cv_series) < 2:
        return False
    return all(b <= a + float(tol) for a, b in zip(cv_series, cv_series[1:]))


def optimize_phase_batch(
    *,
    checkpoint: Path,
    camera_centre: tuple[float, float],
    side: float,
    shape: str,
    half_span_px: float,
    step_px: float,
    phases_per_round: int,
    a_steps: int,
    a_lr: float,
    a_cap: float,
    exposure_ms: float,
    rng_seed: int,
) -> dict[str, Any]:
    """A 权：在当前冻结前向（即上一轮 B）上批量优化相位。"""
    n = validate_phases_per_round(phases_per_round)
    params = load_frozen_parameters(Path(checkpoint))
    camera_xy = recentre_window(camera_centre, half_span_px=half_span_px, step_px=step_px)
    forward = FrozenDefocusForward(params, camera_xy, device="cpu")
    forward.exposure_ms = float(exposure_ms)
    target = target_at(camera_xy, shape, camera_centre, side)
    shape_obj = ShapeObjective(target)
    objective = UniformityObjective(
        mask_box=shape_obj.box.copy(), mask_core=shape_obj.core.copy(), w_phase=0.01)
    seed = np.asarray(gs_seed(forward, camera_centre, side, shape), dtype=np.float64)

    phases: list[np.ndarray] = []
    per_phase: list[dict[str, Any]] = []
    for idx, seed_i in enumerate(phase_seed_variants(seed, n, rng_seed=rng_seed)):
        opt = DifferentiableUniformityOptimizer(
            forward, objective, seed_i, lr=float(a_lr),
            step_rms_cap=float(a_cap), device="cpu")
        cv_series: list[float] = []
        for _ in range(int(a_steps)):
            opt.update()
            cv_series.append(policy_cv(opt.loss_history[-1]))
        phase = np.asarray(opt.current_phase, dtype=np.float64)
        if not np.isfinite(phase).all():
            raise ValueError(f"non-finite A phase at index {idx}")
        phases.append(phase)
        per_phase.append({
            "index": idx,
            "phase_sha256": _sha256_array(phase),
            "seed_sha256": _sha256_array(seed_i),
            "cv_series": cv_series,
            "cv_initial": cv_series[0] if cv_series else None,
            "cv_final": cv_series[-1] if cv_series else None,
            "cv_monotonic": cv_monotonic(cv_series),
            "converged": bool(opt.is_converged) if hasattr(opt, "is_converged") else False,
            "n_steps": int(a_steps),
        })

    # 供 S2 回放与 S4 对照的单一代表相位（最后一相位的最终状态）
    representative = phases[-1]
    predicted = forward.predict(representative)
    if hasattr(predicted, "detach"):
        predicted = predicted.detach().cpu().numpy()
    return {
        "phases": phases,
        "per_phase": per_phase,
        "camera_xy": camera_xy,
        "mask_box": objective.mask_box,
        "mask_core": objective.mask_core,
        "seed_phase": seed,
        "predicted": np.asarray(predicted, dtype=np.float64),
        "a_cv_model": per_phase[-1]["cv_final"],
        "exposure_ms": float(exposure_ms),
        "forward_ckpt_sha256": _sha256_file(Path(checkpoint) / "frozen_parameters.json"),
    }


def write_phase_batch(*, root: Path, phases: list[np.ndarray],
                      per_phase: list[dict[str, Any]], round_index: int) -> Path:
    """用现有 ``Recorder`` 格式落盘 A 产相位（不新设数据格式）。"""
    root = Path(root)
    if root.exists():
        raise FileExistsError(f"refuse to overwrite phase batch dir: {root}")
    link_manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "kind": "offline_a_phase_batch",
        "round_index": int(round_index),
        "device_touched": False,
        "generated_utc": _now(),
        "note": "A 权产出相位；没有对应实测远场，不能作为 B 权实测回灌样本",
    }
    rec = Recorder(root, link_manifest)
    for i, phase in enumerate(phases):
        rec.save_frame(
            np.ascontiguousarray(phase, dtype=np.float32),
            rel_path=f"a_phases/phase_{i:02d}.npy",
            label=f"round{round_index}_a_phase_{i:02d}",
            role="a_phase_rad",
            extra={
                "phase_rad_sha256": per_phase[i]["phase_sha256"],
                "cv_initial": per_phase[i]["cv_initial"],
                "cv_final": per_phase[i]["cv_final"],
            },
        )
    rec.flush()
    return root / "capture_manifest.json"


def holdout_fidelity(*, checkpoint: Path, replay_capture: Path,
                     span: int, holdout_split: str = "validation") -> dict[str, Any]:
    """在指定留出版本行上计算给定冻结前向的逐行保真度指标。

    ``holdout_split`` 是评估留出版本（默认 ``validation``）：B 权重拟合只在
    ``train`` 版本行上训练，故两者行号天然互斥（见 ``run_batch`` 的互斥门禁）。
    原先用 ``~train`` 取补集，会把 ``test`` 行也算进评估留出，口径不封闭。
    """
    params = load_frozen_parameters(Path(checkpoint))
    rows, phases, images, xy, _matrix, _samples, _train = _fit.load_dataset(
        Path(replay_capture), params.grid_size, int(span))
    held = [int(i) for i, row in enumerate(rows)
            if str(row.get("split")) == str(holdout_split)]
    if not held:
        raise ValueError(
            f"holdout_split '{holdout_split}' 在 {replay_capture} 无行；可用 "
            f"{sorted({str(r.get('split')) for r in rows})}")
    forward = FrozenDefocusForward(params, np.asarray(xy, dtype=np.float64), device="cpu")
    per_row: list[dict[str, Any]] = []
    for idx in held:
        forward.exposure_ms = float(rows[int(idx)]["exposure_ms"])
        pred = forward.predict(np.asarray(phases[int(idx)], dtype=np.float64))
        if hasattr(pred, "detach"):
            pred = pred.detach().cpu().numpy()
        pred = np.asarray(pred, dtype=np.float64)
        if pred.ndim == 3:
            pred = pred[0]
        meas = np.asarray(images[int(idx)], dtype=np.float64)
        denom_l1 = float(np.linalg.norm(meas.ravel(), ord=1))
        denom_l2 = float(np.linalg.norm(meas.ravel()))
        corr = float(np.corrcoef(pred.ravel(), meas.ravel())[0, 1])
        per_row.append({
            "file": str(rows[int(idx)].get("file")),
            "pearson": corr,
            "relative_l1": float(np.abs(pred.ravel() - meas.ravel()).sum() / denom_l1)
            if denom_l1 > 0 else None,
            "relative_l2": float(np.linalg.norm(pred.ravel() - meas.ravel()) / denom_l2)
            if denom_l2 > 0 else None,
        })

    def _median(key: str) -> float | None:
        vals = [float(r[key]) for r in per_row if r.get(key) is not None
                and np.isfinite(r[key])]
        return float(np.median(vals)) if vals else None

    return {
        "n_held_out": int(len(held)),
        "pearson_median": _median("pearson"),
        "relative_l1_median": _median("relative_l1"),
        "relative_l2_median": _median("relative_l2"),
        "rows": per_row,
    }


def judge_criteria(*, rounds: list[dict[str, Any]],
                   holdout_before: dict[str, Any],
                   holdout_after: dict[str, Any],
                   a_cv_target: float = FROZEN_A_CV_TARGET,
                   b_relative_l1_target: float = FROZEN_B_RELATIVE_L1_TARGET,
                   tol: float = FROZEN_THRESHOLD_TOL) -> dict[str, Any]:
    """按设计 §4.2 逐项给出可执行判据；两项阈值取自 2026-12-17 冻结值。"""
    a_flags = [p["cv_monotonic"] for r in rounds for p in r["per_phase"]]
    a_finals = [p["cv_final"] for r in rounds for p in r["per_phase"]
                if p["cv_final"] is not None]
    a_initials = [p["cv_initial"] for r in rounds for p in r["per_phase"]
                  if p["cv_initial"] is not None]
    a_stepwise = bool(a_flags) and all(a_flags)
    a_not_above_initial = bool(a_finals) and all(
        f <= i + float(tol) for f, i in zip(a_finals, a_initials))
    a_within_target = bool(a_finals) and all(
        f <= float(a_cv_target) + float(tol) for f in a_finals)
    a_converged = a_stepwise and a_not_above_initial and a_within_target
    a_above_target = [float(f) for f in a_finals
                      if f > float(a_cv_target) + float(tol)]

    cv_round_means = [r["cv_final_mean"] for r in rounds
                      if r.get("cv_final_mean") is not None]
    rebound = (len(cv_round_means) >= 2
               and any(b > a + 1e-9 for a, b in zip(cv_round_means,
                                                     cv_round_means[1:])))

    l1_before = holdout_before.get("relative_l1_median")
    l1_after = holdout_after.get("relative_l1_median")
    held_ok = None
    if l1_before is not None and l1_after is not None and np.isfinite(l1_before) \
            and np.isfinite(l1_after):
        held_ok = bool(l1_after <= l1_before + 1e-12)

    b_after_ok = None
    b_before_ok = None
    if l1_after is not None and np.isfinite(l1_after) \
            and b_relative_l1_target is not None:
        b_after_ok = bool(l1_after <= float(b_relative_l1_target) + float(tol))
    if l1_before is not None and np.isfinite(l1_before) \
            and b_relative_l1_target is not None:
        b_before_ok = bool(l1_before <= float(b_relative_l1_target) + float(tol))

    # 回放源与评估留出是否互斥（按 split 行号，非 `~train` 补集口径）
    disjoint = None
    if rounds and all("replay_source_split" in r and "eval_holdout_split" in r
                      for r in rounds):
        disjoint = all(
            str(r.get("replay_source_split")) != str(r.get("eval_holdout_split"))
            and bool(r.get("replay_holdout_disjoint", False))
            for r in rounds)

    return {
        "frozen_thresholds": {
            "source_baseline_archive": FROZEN_THRESHOLD_SOURCE,
            "A_target_cv": float(a_cv_target),
            "B_forward_relative_l1": float(b_relative_l1_target),
            "tolerance": float(tol),
            "margin": 0.0,
        },
        "A_uniformity_convergence": {
            "status": "pass" if a_converged else "fail",
            "n_phases": int(len(a_flags)),
            "all_stepwise_nonincreasing": a_stepwise,
            "all_final_not_above_initial": a_not_above_initial,
            "frozen_target_cv": float(a_cv_target),
            "all_final_at_or_below_target": a_within_target,
            "n_phases_above_target": int(len(a_above_target)),
            "cv_final_median": float(np.median(a_finals)) if a_finals else None,
            "cv_final_max": float(np.max(a_finals)) if a_finals else None,
            "tolerance": float(tol),
            "note": ("判据为逐步 CV 非增、终值不高于初始且每相位 cv_final ≤ 冻结"
                     "目标 CV；目标=干净基线 8 相位 cv_final 中位数（不加余量）"),
        },
        "closed_loop_monotonicity": {
            "status": "undetermined",
            "round_cv_means": cv_round_means,
            "rebound_detected": bool(rebound),
            "note": "设计 §6 的反弹阈值未冻结；只报告是否出现反弹，不作通过结论",
        },
        "B_forward_fidelity": {
            "status": ("undetermined" if b_after_ok is None else
                       ("pass" if b_after_ok else "fail")),
            "frozen_relative_l1_target": float(b_relative_l1_target),
            "relative_l1_before": l1_before,
            "relative_l1_after": l1_after,
            "after_at_or_below_target": b_after_ok,
            "before_at_or_below_target": b_before_ok,
            "tolerance": float(tol),
            "note": ("判据为最终采纳冻结前向在评估留出集(validation)的 "
                     "relative_l1_median ≤ 冻结目标；目标=干净基线 "
                     "holdout_fidelity 相对 L1 中位数（不加余量）"),
        },
        "replay_data_validity": {
            "status": "undetermined" if held_ok is None else
                      ("pass" if held_ok else "fail"),
            "holdout_relative_l1_before": l1_before,
            "holdout_relative_l1_after": l1_after,
            "not_worse": held_ok,
            "replay_holdout_disjoint": disjoint,
            "note": ("判据为初始冻结前向→最终采纳前向在同一评估留出集上的相对 L1 不升；"
                     "回放源(train)与评估留出(validation)按 split 行号互斥，"
                     "B 只在单轮不劣化时被采纳（见 b_guard_audit），"
                     "留出集为存量源相位，不升仅验证回灌不劣化，不等于实测闭环增益"),
        },
        "replay_not_live": {
            "status": "pass",
            "device_touched": False,
            "note": "回放帧属于存量样本的源相位，A 产相位无对应实测远场；本模拟不构成采纳证据",
        },
    }


@dataclass
class BatchOptions:
    dataset: Path = DEFAULT_DATASET
    checkpoint: Path = DEFAULT_CHECKPOINT
    out: Path = DEFAULT_OUT
    mode: str = "offline"
    rounds: int = 2
    phases_per_round: int = MIN_PHASES_PER_ROUND
    a_steps: int = 3
    a_lr: float = 0.02
    a_cap: float = 0.1
    exposure_ms: float = 0.2
    b_iterations: int = 8
    b_patience: int = 8
    b_min_delta: float = 1e-4
    b_learn_lowfreq: bool = False
    span: int = 160
    split: str = "validation"
    replay_source_split: str = "train"
    eval_holdout_split: str = "validation"
    seed: int = 20261215
    camera_centre: tuple[float, float] = _base.DEFAULT_CENTRE
    side: float = _base.DEFAULT_SIDE
    shape: str = _base.DEFAULT_SHAPE
    half_span_px: float = _base.DEFAULT_HALF_SPAN
    step_px: float = _base.DEFAULT_STEP


def run_batch(opt: BatchOptions) -> dict[str, Any]:
    """执行批量 S0→S4；任何模式都不接触设备、不发布 latest。"""
    out = Path(opt.out)
    out.mkdir(parents=True, exist_ok=True)
    n = validate_phases_per_round(opt.phases_per_round)
    preflight = _base.stage_0_preflight(
        dataset=opt.dataset, checkpoint=opt.checkpoint, mode="offline",
        pupil_radius_px=None, pupil_center_x=None, pupil_center_y=None,
        optical_path_record=None)
    payload: dict[str, Any] = {
        "schema": SCHEMA, "generated_utc": _now(), "device_touched": False,
        "mode": "offline", "preflight": preflight,
        "rounds": int(opt.rounds), "phases_per_round": n,
        "dataset_sha256": _sha256_file(Path(opt.dataset) / "manifest.json"),
    }
    if str(opt.mode) != "offline":
        payload["status"] = "refused-live-gate"
        payload["reason"] = "本脚本仅离线回灌；live 采集需另立计划并完成 G1/G2 放行"
        _write_json(out / "report.json", payload)
        return payload
    if not preflight["dataset_ok"] or not preflight["checkpoint_ok"]:
        payload["status"] = "failed-preflight"
        _write_json(out / "report.json", payload)
        return payload
    if str(opt.replay_source_split) == str(opt.eval_holdout_split):
        payload["status"] = "refused-nondisjoint-split"
        payload["reason"] = (f"回放源 split '{opt.replay_source_split}' 与评估留出 "
                             f"split '{opt.eval_holdout_split}' 必须互斥")
        _write_json(out / "report.json", payload)
        return payload

    replay_dir = out / "replay_capture"
    current_ckpt = Path(opt.checkpoint)
    round_reports: list[dict[str, Any]] = []
    holdout_initial: dict[str, Any] | None = None
    holdout_before: dict[str, Any] | None = None
    holdout_after: dict[str, Any] | None = None
    verdict = None
    replay_holdout_disjoint = True

    for r in range(int(opt.rounds)):
        rdir = out / f"round_{r:02d}"
        rdir.mkdir(parents=True, exist_ok=True)
        a = optimize_phase_batch(
            checkpoint=current_ckpt, camera_centre=opt.camera_centre, side=opt.side,
            shape=opt.shape, half_span_px=opt.half_span_px, step_px=opt.step_px,
            phases_per_round=n, a_steps=opt.a_steps, a_lr=opt.a_lr, a_cap=opt.a_cap,
            exposure_ms=opt.exposure_ms, rng_seed=int(opt.seed) + r)

        phase_manifest = write_phase_batch(
            root=rdir / "a_phases_dir", phases=a["phases"],
            per_phase=a["per_phase"], round_index=r)

        if r == 0:
            s2 = _base.stage_2_replay_capture(
                dataset=Path(opt.dataset), checkpoint=current_ckpt,
                replay_dir=replay_dir, a_phase=a["phases"][-1],
                a_meta={
                    "camera_xy": a["camera_xy"], "seed_phase": a["seed_phase"],
                    "mask_box": a["mask_box"], "mask_core": a["mask_core"],
                    "exposure_ms": a["exposure_ms"],
                    "a_lr": opt.a_lr, "a_cap": opt.a_cap,
                },
                serial=None, split=opt.replay_source_split, a_backfill_steps=0)
        else:
            s2 = {"reused": True, "replay_dir": str(replay_dir),
                  "device_touched": False}

        holdout_before = holdout_fidelity(
            checkpoint=current_ckpt, replay_capture=replay_dir, span=opt.span,
            holdout_split=opt.eval_holdout_split)
        if r == 0:
            # 终态对照基准：初始冻结前向在同一评估留出集上的表现
            holdout_initial = holdout_before
        refit_dir = rdir / "fit_b"
        s3 = _base.stage_3_b_refit(
            replay_capture=replay_dir, checkpoint=current_ckpt, refit_dir=refit_dir,
            b_iterations=opt.b_iterations, b_patience=opt.b_patience,
            b_min_delta=opt.b_min_delta, span=opt.span,
            serial=None, publish_latest=False,
            b_learn_lowfreq=opt.b_learn_lowfreq)
        holdout_after = holdout_fidelity(
            checkpoint=refit_dir, replay_capture=replay_dir, span=opt.span,
            holdout_split=opt.eval_holdout_split)

        # 早停/正则守卫：只有当 B 重拟合不劣化留出集时才推进到下一轮；否则保持
        # 上一冻结前向。这使「留出集 L1 不升」成为可执行守卫，而不是事后统计。
        l1_before = holdout_before.get("relative_l1_median")
        l1_after = holdout_after.get("relative_l1_median")
        degraded = (l1_before is not None and l1_after is not None
                    and l1_after > l1_before + 1e-9)
        adopted = not bool(degraded)
        if adopted:
            current_ckpt = refit_dir
        else:
            current_ckpt = Path(opt.checkpoint) if r == 0 else current_ckpt

        finals = [p["cv_final"] for p in a["per_phase"] if p["cv_final"] is not None]
        round_reports.append({
            "round_index": r,
            "forward_checkpoint_sha256": a["forward_ckpt_sha256"],
            "replay_source_split": str(opt.replay_source_split),
            "eval_holdout_split": str(opt.eval_holdout_split),
            "replay_holdout_disjoint": replay_holdout_disjoint,
            "b_refit_adopted": adopted,
            "b_refit_reject_reason": (None if adopted
                                      else "holdout-relative-l1-degraded"),
            "relative_l1_before": l1_before,
            "relative_l1_after": l1_after,
            "n_phases": n,
            "cv_final_mean": float(np.mean(finals)) if finals else None,
            "cv_final_median": float(np.median(finals)) if finals else None,
            "all_cv_monotonic": all(bool(p["cv_monotonic"]) for p in a["per_phase"]),
            "per_phase": a["per_phase"],
            "phase_manifest": str(phase_manifest),
            "S2_replay": {k: v for k, v in s2.items() if k not in ("backfilled_phase",)},
            "S3_refit": s3,
            "S4_holdout_before": {
                k: v for k, v in holdout_before.items() if k != "rows"},
            "S4_holdout_after": {
                k: v for k, v in holdout_after.items() if k != "rows"},
            "device_touched": False,
        })
        # 慢速交替：B 只在「不劣化留出集」时被采纳（见上方 b_refit_adopted 守卫）；
        # 下一轮 A 用已采纳的冻结前向重建优化器。

    # 终态对照：以「最终采纳前向」在评估留出集上重测（被拒轮的 holdout_after 属于
    # 未采纳 checkpoint，不可当终态）；基准为第 0 轮初始冻结前向。
    holdout_final: dict[str, Any] | None = None
    if holdout_initial is not None and round_reports:
        holdout_final = holdout_fidelity(
            checkpoint=current_ckpt, replay_capture=replay_dir, span=opt.span,
            holdout_split=opt.eval_holdout_split)

    verdict = judge_criteria(
        rounds=round_reports,
        holdout_before=holdout_initial or {}, holdout_after=holdout_final or {})
    payload.update({
        "status": "complete",
        "latest_model_published": False,
        "final_forward_checkpoint": str(current_ckpt),
        "replay_source_split": str(opt.replay_source_split),
        "eval_holdout_split": str(opt.eval_holdout_split),
        "replay_holdout_disjoint": bool(replay_holdout_disjoint),
        "b_learn_lowfreq": bool(opt.b_learn_lowfreq),
        "b_rounds_adopted": [bool(r.get("b_refit_adopted")) for r in round_reports],
        "frozen_thresholds": dict(FROZEN_THRESHOLDS),
        "holdout_initial_relative_l1": (
            holdout_initial.get("relative_l1_median")
            if holdout_initial else None),
        "holdout_final_relative_l1": (
            holdout_final.get("relative_l1_median")
            if holdout_final else None),
        "b_guard_audit": [
            {
                "round_index": int(r["round_index"]),
                "l1_before": r.get("relative_l1_before"),
                "l1_after": r.get("relative_l1_after"),
                "degraded": not bool(r.get("b_refit_adopted")),
                "adopted": bool(r.get("b_refit_adopted")),
            }
            for r in round_reports
        ],
        "rounds_detail": round_reports,
        "verdict": verdict,
        "caveat": ("存量回放帧属于其自身源相位，A 产相位没有对应实测远场；"
                   "本结果只验证双权重数据流与判据执行，不构成真实闭环采纳证据"),
    })
    _write_json(out / "report.json", payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--mode", choices=("offline", "live"), default="offline")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--phases-per-round", type=int, default=MIN_PHASES_PER_ROUND)
    p.add_argument("--a-steps", type=int, default=3)
    p.add_argument("--a-lr", type=float, default=0.02)
    p.add_argument("--a-cap", type=float, default=0.1)
    p.add_argument("--exposure-ms", type=float, default=0.2)
    p.add_argument("--b-iterations", type=int, default=8)
    p.add_argument("--b-patience", type=int, default=8)
    p.add_argument("--b-min-delta", type=float, default=1e-4)
    p.add_argument("--b-learn-lowfreq", action="store_true",
                   help="B 重拟合学习低频相位对比自由度（低维正则，默认关）")
    p.add_argument("--span", type=int, default=160)
    p.add_argument("--split", default="validation",
                   help="已废弃：改用 --replay-source-split/--eval-holdout-split")
    p.add_argument("--replay-source-split", default="train",
                   help="回放源版本行（B 拟合训练源；与评估留出互斥）")
    p.add_argument("--eval-holdout-split", default="validation",
                   help="评估留出版本行（B 前向保真与不劣化判据）")
    p.add_argument("--seed", type=int, default=20261215)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    opt = BatchOptions(
        dataset=args.dataset, checkpoint=args.checkpoint, out=args.out,
        mode=args.mode, rounds=args.rounds, phases_per_round=args.phases_per_round,
        a_steps=args.a_steps, a_lr=args.a_lr, a_cap=args.a_cap,
        exposure_ms=args.exposure_ms, b_iterations=args.b_iterations,
        b_patience=args.b_patience, b_min_delta=args.b_min_delta,
        b_learn_lowfreq=args.b_learn_lowfreq,
        replay_source_split=args.replay_source_split,
        eval_holdout_split=args.eval_holdout_split,
        span=args.span, split=args.split, seed=args.seed)
    result = run_batch(opt)
    print(json.dumps({
        "status": result["status"], "report": str(Path(opt.out) / "report.json"),
        "verdict": result.get("verdict"), "device_touched": False,
    }, ensure_ascii=False, indent=2))
    return 0 if result["status"] in ("complete", "refused-live-gate",
                                      "failed-preflight") else 1


if __name__ == "__main__":
    raise SystemExit(main())
