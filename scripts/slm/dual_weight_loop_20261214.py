# -*- coding: utf-8 -*-
"""离线双权重闭环脚本（S0→S4）：A 权重可微均匀度优化 + B 权重物理预测重拟合。

纯离线：不占用 SLM/CCD，不改核心算法，不提交。S2 的「采集」用已落盘的存储帧
回放替代（见 ``replay_provenance.json`` 的 ``mode: "replay-offline"``），
``device_touched: false`` 始终为真。

阶段:
    S0  预检 (数据集/checkpoint 可用、G1 设备释放、G2 光瞳边界配置)
    S1  A 权重: ``DifferentiableUniformityOptimizer`` 在冻结物理预测上的模型步
        （square 目标, ``gs_seed`` 起点, ``UniformityObjective(w_phase=0.01)``）
    S2  采集回放: 用源数据集校验分割行重建 capture 目录 (hardlink 样本 + 元数据),
        再跑少量锚定步 (``update(measured_intensity=...)``, 重采样存储帧为测量)
    S3  B 权重: ``fit.main()`` 进程内驱动物理重拟合 + ``save_latest_model``
    S4  判定: A 模型窗内 CV vs 回放帧窗内 CV、B 重拟合在留出行上的残差

口径: 存储帧重采样到模型采样网格 ``xy`` 用
``frame[xy[...,1].astype(int), xy[...,0].astype(int)]``; 归一化用
``radiometry.count_rate`` (counts/ms)。回放帧来自源数据集的 **源相位**, 不是
A 相位本身——离线回放是机制验证与保真度对照, 判定如实报告 ``cross_phase_caveat``。

设备纪律与判定口径见 docs/dev/hardware_discipline.md 与
libs/skills/ao-diffraction-efficiency/SKILL.md。G1/G2 只是 **live** 模式的硬门禁;
offline 模式始终运行, 但 preflight 如实报告 G1/G2 状态。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (  # noqa: E402
    DifferentiableUniformityOptimizer,
    FrozenDefocusForward,
    UniformityObjective,
    load_frozen_parameters,
    recentre_window,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (  # noqa: E402
    ShapeObjective,
    gs_seed,
    target_at,
)
from ao_shaping.tools.slm.transfer import fit as _fit  # noqa: E402
from ao_shaping.tools.slm.transfer.latest_model import save_latest_model  # noqa: E402
from ao_shaping.tools.slm.transfer.radiometry import count_rate  # noqa: E402
from ao_shaping.utils.image.beam_metrics import masked_cv  # noqa: E402

SCHEMA = "ao_shaping.dual_weight_loop/1"
DEFAULT_DATASET = REPO_ROOT / "data/debug/slm_transfer/20261026_094555/capture"
DEFAULT_CHECKPOINT = REPO_ROOT / "data/debug/slm_transfer/20261026_094555/fit"
DEFAULT_OUT = REPO_ROOT / "data/debug/dual_weight_loop_20261214"
DEFAULT_CENTRE = (1227.67, 1103.73)
DEFAULT_SIDE = 80.0
DEFAULT_HALF_SPAN = 120.0
DEFAULT_STEP = 2.0
DEFAULT_SHAPE = "square"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _link_or_copy(src: Path, dst: Path) -> str:
    """优先硬链接, 跨设备回退拷贝; 返回写入方式。"""
    try:
        os_link = getattr(__import__("os"), "link")
        os_link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


# --------------------------------------------------------------------------- #
# S0 预检
# --------------------------------------------------------------------------- #
def stage_0_preflight(
    *,
    dataset: Path,
    checkpoint: Path,
    mode: str,
    pupil_radius_px: float | None,
    pupil_center_x: float | None,
    pupil_center_y: float | None,
    optical_path_record: Path | None,
) -> dict[str, Any]:
    """预检: 数据集/checkpoint 可用性 + G1 (设备释放) + G2 (光瞳边界配置)。

    G1/G2 是 **live** 模式的硬门禁; offline 模式照常运行, 但如实报告状态。
    G1 证据来自 ``optical_path_record`` (ao-optical-path-record/v1) 的
    ``occupancy`` 段; 未给记录时 ``g1_evidence`` 为 "absent" 且 ``g1_released``
    为 ``None`` (未知), 不臆测。
    """
    dataset = Path(dataset)
    checkpoint = Path(checkpoint)
    reasons: list[str] = []

    # 数据集可用性
    manifest = dataset / "manifest.json"
    if not manifest.is_file():
        reasons.append(f"数据集无 manifest.json: {dataset}")
        dataset_ok = False
    else:
        dataset_ok = True
        try:
            rows = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(rows, list) or not rows:
                raise ValueError("manifest 为空或非列表")
        except (OSError, ValueError) as exc:
            dataset_ok = False
            reasons.append(f"manifest 解析失败: {exc}")

    # checkpoint 物理性 (沿用 fit 的 F02 门禁)
    ckpt_ok = True
    try:
        _fit._require_physical_checkpoint(checkpoint)
    except (ValueError, FileNotFoundError) as exc:
        ckpt_ok = False
        reasons.append(f"checkpoint 非物理模型: {exc}")

    # G2 光瞳边界配置
    g2_configured = (
        pupil_radius_px is not None
        and pupil_center_x is not None
        and pupil_center_y is not None
    )

    # G1 设备释放 (来自 optical_path_record 的 occupancy)
    g1_released: bool | None = None
    g1_evidence = "absent"
    if optical_path_record is not None and optical_path_record.is_file():
        try:
            rec = json.loads(optical_path_record.read_text(encoding="utf-8"))
            occ = rec.get("occupancy", {})
            g1_evidence = "occupancy"
            busy = bool(occ.get("device_busy", False)) or bool(occ.get("slm_busy", False))
            g1_released = not busy
        except (OSError, ValueError) as exc:
            g1_evidence = "unreadable"
            g1_released = None
            reasons.append(f"optical_path_record 不可读: {exc}")

    # live 模式是否被允许: 数据集/checkpoint 可用 + G1 明确释放 + G2 已配置
    live_allowed = bool(
        dataset_ok and ckpt_ok and g2_configured and g1_released is True
    )
    live_blockers: list[str] = []
    if not dataset_ok:
        live_blockers.append("数据集不可用")
    if not ckpt_ok:
        live_blockers.append("checkpoint 非物理模型")
    if not g2_configured:
        live_blockers.append(
            "G2: 需 --pupil-radius-px / --pupil-center-x / --pupil-center-y")
    if g1_released is not True:
        live_blockers.append("G1: 设备未确认释放 (SLM_Ctrl_Open 可能返回 -10002)")

    return {
        "schema": SCHEMA,
        "mode": mode,
        "dataset": str(dataset),
        "checkpoint": str(checkpoint),
        "dataset_ok": dataset_ok,
        "checkpoint_ok": ckpt_ok,
        "g1_evidence": g1_evidence,
        "g1_released": g1_released,
        "g2_configured": g2_configured,
        "pupil_gate": {
            "radius_px": pupil_radius_px,
            "center_x": pupil_center_x,
            "center_y": pupil_center_y,
        },
        "live_allowed": live_allowed,
        "live_blockers": live_blockers,
        "refusal_reasons": reasons,
        "device_touched": False,
    }


# --------------------------------------------------------------------------- #
# S1 A 权重: 可微均匀度优化 (模型步)
# --------------------------------------------------------------------------- #
def stage_1_a_optimize(
    *,
    checkpoint: Path,
    camera_centre: tuple[float, float],
    side: float,
    shape: str,
    half_span_px: float,
    step_px: float,
    a_steps: int,
    a_lr: float,
    a_cap: float,
    exposure_ms: float,
) -> dict[str, Any]:
    """冻结物理预测上做 square 目标的可微均匀度优化 (模型步)。

    返回 ``phase`` (模型网格, rad), ``predicted`` (counts/ms, 模型网格),
    掩膜与收敛轨迹。
    """
    params = load_frozen_parameters(checkpoint)
    camera_xy = recentre_window(camera_centre, half_span_px=half_span_px, step_px=step_px)
    forward = FrozenDefocusForward(params, camera_xy)
    forward.exposure_ms = exposure_ms

    target = target_at(camera_xy, shape, camera_centre, side)
    shape_obj = ShapeObjective(target)
    seed = np.asarray(gs_seed(forward, camera_centre, side, shape), dtype=np.float64)
    objective = UniformityObjective(
        mask_box=shape_obj.box.copy(),
        mask_core=shape_obj.core.copy(),
        w_phase=0.01,
    )
    optimizer = DifferentiableUniformityOptimizer(
        forward, objective, seed, lr=a_lr, step_rms_cap=a_cap
    )
    history: list[dict[str, Any]] = []
    for step in range(int(a_steps)):
        optimizer.update()
        if optimizer.loss_history:
            history.append(dict(optimizer.loss_history[-1]))
    phase = np.asarray(optimizer.current_phase, dtype=np.float64)
    predicted = np.asarray(optimizer.last_candidate_prediction, dtype=np.float64)
    if predicted.ndim == 3:
        predicted = predicted[0]

    a_cv = float(masked_cv(predicted, shape_obj.core))
    return {
        "phase": phase,
        "predicted": predicted,
        "target": target,
        "mask_box": shape_obj.box,
        "mask_core": shape_obj.core,
        "camera_xy": camera_xy,
        "seed_phase": seed,
        "a_cv_model": a_cv,
        "loss_history": history,
        "converged": bool(optimizer.converged),
        "n_steps": int(a_steps),
        "exposure_ms": exposure_ms,
    }


# --------------------------------------------------------------------------- #
# S2 采集回放 + 锚定回填
# --------------------------------------------------------------------------- #
def _resample_frame(frame: np.ndarray, camera_xy: np.ndarray) -> np.ndarray:
    """把存储帧重采样到模型采样网格 (与 validate_b_model_refit 一致)。"""
    xi = camera_xy[..., 0]
    yi = camera_xy[..., 1]
    return frame[yi.astype(int), xi.astype(int)]


def stage_2_replay_capture(
    *,
    dataset: Path,
    checkpoint: Path,
    replay_dir: Path,
    a_phase: np.ndarray,
    a_meta: dict[str, Any],
    serial: str | None,
    split: str,
    a_backfill_steps: int,
) -> dict[str, Any]:
    """用源数据集校验分割行重建 capture 目录, 再跑锚定回填。

    写 ``manifest.json`` (复用源 manifest 行, 逐行标注 ``replay``)、样本 npz
    (hardlink, 回退拷贝)、``frozen_parameters.json`` (来自 checkpoint, 若无则跳过)、
    ``.capture_done`` (合成, 记录 slm_serial 与 device_touched)、
    ``replay_provenance.json`` (mode/device_touched/源哈希) 与
    ``applied_phase.npz`` (A 相位, 回填后为 ``backfilled_phase``)。

    锚定回填: 取校验分割第一行, 重采样其存储帧到模型网格并归一化 (counts/ms),
    喂给 ``update(measured_intensity=...)`` 跑 ``a_backfill_steps`` 步, 得到
    ``backfilled_phase``。
    """
    dataset = Path(dataset)
    replay_dir = Path(replay_dir)
    if replay_dir.exists():
        raise FileExistsError(f"refuse to overwrite existing replay dir: {replay_dir}")
    replay_dir.mkdir(parents=True)

    rows = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    wanted = [r for r in rows if str(r.get("split")) == split]
    if not wanted:
        raise ValueError(f"split '{split}' 无行: 可用 {sorted({str(r.get('split')) for r in rows})}")

    # 样本 npz: hardlink 全部 (源行引用的文件名), 逐行标注 replay
    file_map: dict[str, str] = {}
    for r in rows:
        fname = r.get("file")
        if not fname:
            continue
        src = dataset / fname
        dst = replay_dir / fname
        if src.is_file():
            method = _link_or_copy(src, dst)
            file_map[fname] = f"{method}:{_sha256(src)}"
    # capture_records.pkl (A 阶段/判定需要), 若存在
    for extra in ("capture_records.pkl", "config.json"):
        if (dataset / extra).is_file():
            _link_or_copy(dataset / extra, replay_dir / extra)

    replay_rows = []
    for r in rows:
        out_row = dict(r)
        if str(r.get("split")) == split:
            out_row["replay"] = {
                "source_dir": str(dataset),
                "source_file": r.get("file"),
                "sha256": _sha256(dataset / r["file"]) if r.get("file") and (dataset / r["file"]).is_file() else None,
            }
        replay_rows.append(out_row)
    (replay_dir / "manifest.json").write_text(
        json.dumps(replay_rows, indent=2), encoding="utf-8")

    # frozen_parameters.json: 来自 checkpoint (B 重拟合的物理起点快照)
    src_ckpt_frozen = Path(checkpoint) / "frozen_parameters.json"
    if src_ckpt_frozen.is_file():
        _link_or_copy(src_ckpt_frozen, replay_dir / "frozen_parameters.json")

    # .capture_done: 合成 (Recorder 真实落盘的是 manifest.json; 此处为离线回放标记)
    done = {
        "schema": "ao_shaping.dual_weight_loop/replay_capture_done/1",
        "slm_serial": serial,
        "timestamp_utc": _now(),
        "device_touched": False,
        "mode": "replay-offline",
    }
    (replay_dir / ".capture_done").write_text(json.dumps(done, indent=2), encoding="utf-8")

    # 锚定回填: 用校验分割第一行, 重采样 + 归一化, 喂锚定步
    backfilled_phase: np.ndarray | None = None
    backfill_meta: dict[str, Any] = {"steps_run": 0}
    if a_backfill_steps > 0:
        anchor_row = wanted[0]
        fname = anchor_row.get("file")
        if fname and (dataset / fname).is_file():
            z = np.load(dataset / fname, allow_pickle=True)
            frame = np.asarray(z["raw_frames"], dtype=np.float64)
            if frame.ndim == 3:
                frame = frame[0]
            camera_xy = np.asarray(a_meta["camera_xy"], dtype=np.float64)
            measured = count_rate(_resample_frame(frame, camera_xy), anchor_row)

            # 重建前向 (与 S1 相同配置) 再跑锚定步
            params = load_frozen_parameters(checkpoint)
            forward = FrozenDefocusForward(params, camera_xy)
            forward.exposure_ms = float(a_meta["exposure_ms"])
            seed = np.asarray(a_meta["seed_phase"], dtype=np.float64)
            objective = UniformityObjective(
                mask_box=np.asarray(a_meta["mask_box"], dtype=bool),
                mask_core=np.asarray(a_meta["mask_core"], dtype=bool),
                w_phase=0.01,
            )
            optimizer = DifferentiableUniformityOptimizer(
                forward, objective, seed, lr=float(a_meta["a_lr"]),
                step_rms_cap=float(a_meta["a_cap"]),
            )
            for _ in range(int(a_backfill_steps)):
                optimizer.update(measured_intensity=measured)
            backfilled_phase = np.asarray(optimizer.current_phase, dtype=np.float64)
            backfill_meta = {
                "steps_run": int(a_backfill_steps),
                "anchor_file": fname,
                "anchor_sha256": _sha256(dataset / fname),
                "measured_peak_counts_per_ms": float(np.nanmax(measured)),
                "last_loss": (optimizer.loss_history[-1] if optimizer.loss_history else None),
            }
        else:
            backfill_meta = {"steps_run": 0, "reason": "锚定行无文件, 跳过"}

    # 落盘 A 相位与回填相位
    np.savez(
        replay_dir / "applied_phase.npz",
        phase=a_phase,
        backfilled_phase=(backfilled_phase if backfilled_phase is not None else a_phase),
    )

    provenance = {
        "schema": SCHEMA,
        "mode": "replay-offline",
        "device_touched": False,
        "source_dataset": str(dataset),
        "source_checkpoint": str(checkpoint),
        "split": split,
        "replayed_rows": len(wanted),
        "total_rows": len(rows),
        "files": file_map,
        "applied_phase_sha256": _sha256_array(a_phase),
        "backfilled_phase_sha256": _sha256_array(backfilled_phase if backfilled_phase is not None else a_phase),
        "backfill": backfill_meta,
        "serial": serial,
        "created_utc": _now(),
    }
    (replay_dir / "replay_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")

    return {
        "replay_dir": str(replay_dir),
        "manifest_rows": len(replay_rows),
        "replayed_rows": len(wanted),
        "files": file_map,
        "backfilled_phase": backfilled_phase,
        "backfill_meta": backfill_meta,
        "provenance": provenance,
        "device_touched": False,
    }


# --------------------------------------------------------------------------- #
# S3 B 权重: 物理重拟合 + save_latest_model
# --------------------------------------------------------------------------- #
def stage_3_b_refit(
    *,
    replay_capture: Path,
    checkpoint: Path,
    refit_dir: Path,
    b_iterations: int,
    b_patience: int,
    b_min_delta: float,
    span: int,
    serial: str | None,
    publish_latest: bool,
    b_learn_lowfreq: bool = False,
) -> dict[str, Any]:
    """进程内驱动 ``fit.main()`` 跑物理重拟合, 再按需 ``save_latest_model``。

    ``fit()`` 用 ``args.out.mkdir(exist_ok=False)``, 故 ``refit_dir`` 必须**不存
    在**; 已存在则拒绝 (避免覆盖上一次产物)。``fit.main()`` 成功不 ``sys.exit``。
    ``save_latest_model`` 默认关闭 (``--publish-latest`` 未给, 或给了 ``--serial``
    才写), 需要显式 ``--serial``。
    """
    refit_dir = Path(refit_dir)
    if refit_dir.exists():
        raise FileExistsError(f"refuse to overwrite existing refit dir: {refit_dir}")
    # fit() 自己用 mkdir(exist_ok=False) 建 out; 这里只确保父目录存在。
    refit_dir.parent.mkdir(parents=True, exist_ok=True)

    # 保存并注入 sys.argv, 再调用 fit.main() (模块路由到 workflow.main, 不直接用 -m)
    saved_argv = sys.argv[:]
    sys.argv = [
        "dual_weight_loop_fit",
        "--dataset", str(replay_capture),
        "--checkpoint", str(checkpoint),
        "--out", str(refit_dir),
        "--iterations", str(int(b_iterations)),
        "--patience", str(int(b_patience)),
        "--min-delta", str(float(b_min_delta)),
        "--span", str(int(span)),
        "--adaptation", "full",
        "--radiometry", "exposure",
    ]
    if b_learn_lowfreq:
        sys.argv.append("--learn-lowfreq")
    try:
        _fit.main()
    finally:
        sys.argv = saved_argv

    frozen = refit_dir / "frozen_parameters.json"
    result_json = refit_dir / "result.json"
    fitted_frozen = frozen.is_file()
    result = None
    if result_json.is_file():
        try:
            result = json.loads(result_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            result = None

    published: Path | None = None
    if publish_latest and serial:
        published = save_latest_model(Path(refit_dir), serial)

    return {
        "refit_dir": str(refit_dir),
        "frozen_written": fitted_frozen,
        "frozen_sha256": _sha256(frozen) if fitted_frozen else None,
        "result": result,
        "result_json": str(result_json) if result_json.is_file() else None,
        "published_latest": str(published) if published is not None else None,
        "publish_latest": bool(publish_latest),
        "serial": serial,
        "device_touched": False,
    }


# --------------------------------------------------------------------------- #
# S4 判定
# --------------------------------------------------------------------------- #
def stage_4_verdict(
    *,
    replay_capture: Path,
    checkpoint: Path,
    refit_dir: Path,
    span: int,
    a_result: dict[str, Any],
    split: str,
    device_touched: bool,
) -> dict[str, Any]:
    """判定: A 模型窗内 CV vs 回放帧窗内 CV; B 重拟合在留出行上的残差。

    B 残差: 用 ``fit.build_fit_model`` 从重拟合 checkpoint 重建模型, 在
    ``train_all=False`` 下对非训练 (留出) 行做预测, 报告逐项相关与相对 L2。
    """
    refit_dir = Path(refit_dir)
    dataset = Path(replay_capture)

    # 重建 B 模型: 用重拟合的 frozen_parameters.json 作为 checkpoint 读 grid_size
    params = load_frozen_parameters(refit_dir)
    rows, phases, images, xy, matrix, ramp_samples, train = _fit.load_dataset(
        dataset, params.grid_size, span)
    del matrix, ramp_samples

    images_np = np.asarray(images, dtype=np.float64)
    phases_np = np.asarray(phases, dtype=np.float64)
    held_out = ~np.asarray(train, dtype=bool)
    n_held = int(held_out.sum())

    refit_metrics: dict[str, Any] = {"n_held_out": n_held, "rows": []}
    if n_held:
        # 逐行预测: 重建 FrozenDefocusForward 并逐行预测 (CPU, 避免 CUDA 张量转换)
        camera_xy = np.asarray(xy, dtype=np.float64)
        forward = FrozenDefocusForward(
            load_frozen_parameters(refit_dir), camera_xy, device="cpu")
        pred_list = []
        for idx in np.nonzero(held_out)[0]:
            row = rows[int(idx)]
            forward.exposure_ms = float(row["exposure_ms"])
            pred = forward.predict(phases_np[int(idx)])
            pred = pred.detach().cpu().numpy() if hasattr(pred, "detach") else np.asarray(pred)
            if pred.ndim == 3:
                pred = pred[0]
            pred_list.append(np.asarray(pred, dtype=np.float64))
        preds = np.stack(pred_list, axis=0)
        meas = images_np[held_out]
        corr_list, rel_l2_list = [], []
        for p, m in zip(preds, meas):
            corr_list.append(float(np.corrcoef(p.ravel(), m.ravel())[0, 1]))
            rel_l2_list.append(float(np.linalg.norm(p - m) / max(np.linalg.norm(m), 1e-12)))
        refit_metrics = {
            "n_held_out": n_held,
            "pearson_median": float(np.median(corr_list)),
            "pearson_min": float(np.min(corr_list)),
            "relative_l2_median": float(np.median(rel_l2_list)),
            "rows": [
                {"file": rows[int(i)]["file"], "pearson": c, "relative_l2": r}
                for i, c, r in zip(np.nonzero(held_out)[0], corr_list, rel_l2_list)
            ],
        }

    # A: 模型窗内 CV vs 回放帧窗内 CV
    core = np.asarray(a_result["mask_core"], dtype=bool)
    a_cv_model = float(a_result["a_cv_model"])
    a_pred = np.asarray(a_result["predicted"], dtype=np.float64)
    a_cv_pred_again = float(masked_cv(a_pred, core))
    # 回放帧窗内 CV (第一张校验帧, 重采样到模型网格)
    camera_xy = np.asarray(a_result["camera_xy"], dtype=np.float64)
    wanted = [r for r in json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
              if str(r.get("split")) == split]
    measured_cv: float | None = None
    measured_src = None
    if wanted:
        anchor_row = wanted[0]
        fname = anchor_row.get("file")
        if fname and (dataset / fname).is_file():
            z = np.load(dataset / fname, allow_pickle=True)
            frame = np.asarray(z["raw_frames"], dtype=np.float64)
            if frame.ndim == 3:
                frame = frame[0]
            resampled = _resample_frame(frame, camera_xy)
            measured_cv = float(masked_cv(resampled, core))
            measured_src = fname

    return {
        "schema": SCHEMA,
        "a_cv_model": a_cv_model,
        "a_cv_model_reeval": a_cv_pred_again,
        "a_measured_cv": measured_cv,
        "a_measured_source": measured_src,
        # 回放帧来自源相位, 与 A 相位不同相位——如实标注口径
        "cross_phase_caveat": (
            "回放帧来自源数据集 {split} 分割的**源相位**存储帧, 不是 A 相位本身; "
            "A 模型 CV 与回放帧 CV 是不同相位上的对照, 属机制验证而非相位匹配保真度"
        ).format(split=split),
        "b_refit": refit_metrics,
        "device_touched": device_touched,
    }


# --------------------------------------------------------------------------- #
# 编排
# --------------------------------------------------------------------------- #
@dataclass
class LoopOptions:
    dataset: Path = DEFAULT_DATASET
    checkpoint: Path = DEFAULT_CHECKPOINT
    out: Path = DEFAULT_OUT
    mode: str = "offline"
    rounds: int = 1
    a_steps: int = 20
    a_lr: float = 0.02
    a_cap: float = 0.1
    a_backfill_steps: int = 2
    b_iterations: int = 60
    b_patience: int = 8
    b_min_delta: float = 1e-4
    span: int = 160
    split: str = "validation"
    serial: str | None = None
    publish_latest: bool = False
    pupil_radius_px: float | None = None
    pupil_center_x: float | None = None
    pupil_center_y: float | None = None
    optical_path_record: Path | None = None
    camera_centre: tuple[float, float] = DEFAULT_CENTRE
    side: float = DEFAULT_SIDE
    shape: str = DEFAULT_SHAPE
    half_span_px: float = DEFAULT_HALF_SPAN
    step_px: float = DEFAULT_STEP
    exposure_ms: float = 0.2
    dry_run: bool = False
    report_path: Path | None = None


def _write_report(out: Path, payload: dict[str, Any]) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = out / "report.json"
    report.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def run_loop(opt: LoopOptions) -> dict[str, Any]:
    """执行 S0→S4 并返回汇总 dict (纯离线, 不占设备)。"""
    out = Path(opt.out)
    out.mkdir(parents=True, exist_ok=True)

    preflight = stage_0_preflight(
        dataset=opt.dataset,
        checkpoint=opt.checkpoint,
        mode=opt.mode,
        pupil_radius_px=opt.pupil_radius_px,
        pupil_center_x=opt.pupil_center_x,
        pupil_center_y=opt.pupil_center_y,
        optical_path_record=opt.optical_path_record,
    )

    # 数据集/checkpoint 不可用 → 任何模式都停
    if not preflight["dataset_ok"] or not preflight["checkpoint_ok"]:
        report = _write_report(out, {
            "schema": SCHEMA, "device_touched": False,
            "preflight": preflight, "stages": {},
            "status": "failed-preflight",
        })
        return {"preflight": preflight, "stages": {}, "status": "failed-preflight",
                "report": str(report)}

    # live 模式硬门禁
    if opt.mode == "live" and not preflight["live_allowed"]:
        report = _write_report(out, {
            "schema": SCHEMA, "device_touched": False,
            "preflight": preflight, "stages": {},
            "status": "refused-live-gate",
            "live_blockers": preflight["live_blockers"],
        })
        return {"preflight": preflight, "stages": {}, "status": "refused-live-gate",
                "report": str(report)}

    stages: dict[str, Any] = {}

    # S1 A 权重
    a_result = stage_1_a_optimize(
        checkpoint=opt.checkpoint,
        camera_centre=opt.camera_centre,
        side=opt.side,
        shape=opt.shape,
        half_span_px=opt.half_span_px,
        step_px=opt.step_px,
        a_steps=opt.a_steps,
        a_lr=opt.a_lr,
        a_cap=opt.a_cap,
        exposure_ms=opt.exposure_ms,
    )
    stages["S1_a_optimize"] = {
        "a_cv_model": a_result["a_cv_model"],
        "converged": a_result["converged"],
        "n_steps": a_result["n_steps"],
        "phase_sha256": _sha256_array(a_result["phase"]),
        "loss_tail": a_result["loss_history"][-3:] if a_result["loss_history"] else [],
    }

    # S2 采集回放 + 锚定回填
    replay_dir = out / "replay_capture"
    s2 = stage_2_replay_capture(
        dataset=opt.dataset,
        checkpoint=opt.checkpoint,
        replay_dir=replay_dir,
        a_phase=a_result["phase"],
        a_meta={
            "camera_xy": a_result["camera_xy"],
            "seed_phase": a_result["seed_phase"],
            "mask_box": a_result["mask_box"],
            "mask_core": a_result["mask_core"],
            "exposure_ms": a_result["exposure_ms"],
            "a_lr": opt.a_lr,
            "a_cap": opt.a_cap,
        },
        serial=opt.serial,
        split=opt.split,
        a_backfill_steps=opt.a_backfill_steps,
    )
    stages["S2_replay_capture"] = {
        "replay_dir": s2["replay_dir"],
        "replayed_rows": s2["replayed_rows"],
        "files_written": len(s2["files"]),
        "backfill": s2["backfill_meta"],
        "provenance": s2["provenance"],
    }

    # dry-run: 停在 B 之前
    if opt.dry_run:
        report = _write_report(out, {
            "schema": SCHEMA, "device_touched": False,
            "preflight": preflight, "stages": stages,
            "status": "dry-run-stopped-before-B",
        })
        return {"preflight": preflight, "stages": stages,
                "status": "dry-run-stopped-before-B", "report": str(report)}

    # S3 B 权重
    refit_dir = out / "fit_b_refit"
    s3 = stage_3_b_refit(
        replay_capture=replay_dir,
        checkpoint=opt.checkpoint,
        refit_dir=refit_dir,
        b_iterations=opt.b_iterations,
        b_patience=opt.b_patience,
        b_min_delta=opt.b_min_delta,
        span=opt.span,
        serial=opt.serial,
        publish_latest=opt.publish_latest,
    )
    stages["S3_b_refit"] = {
        "frozen_written": s3["frozen_written"],
        "frozen_sha256": s3["frozen_sha256"],
        "result_json": s3["result_json"],
        "published_latest": s3["published_latest"],
        "final_loss": (s3["result"] or {}).get("loss"),
    }

    # S4 判定
    s4 = stage_4_verdict(
        replay_capture=replay_dir,
        checkpoint=opt.checkpoint,
        refit_dir=refit_dir,
        span=opt.span,
        a_result=a_result,
        split=opt.split,
        device_touched=False,
    )
    stages["S4_verdict"] = s4

    report = _write_report(out, {
        "schema": SCHEMA, "device_touched": False,
        "preflight": preflight, "stages": stages, "status": "complete",
    })
    return {"preflight": preflight, "stages": stages, "status": "complete",
            "report": str(report)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--a-steps", type=int, default=20)
    parser.add_argument("--a-lr", type=float, default=0.02)
    parser.add_argument("--a-cap", type=float, default=0.1)
    parser.add_argument("--a-backfill-steps", type=int, default=2)
    parser.add_argument("--b-iterations", type=int, default=60)
    parser.add_argument("--b-patience", type=int, default=8)
    parser.add_argument("--b-min-delta", type=float, default=1e-4)
    parser.add_argument("--span", type=int, default=160)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--serial", default=None)
    parser.add_argument("--publish-latest", action="store_true")
    parser.add_argument("--pupil-radius-px", type=float, default=None)
    parser.add_argument("--pupil-center-x", type=float, default=None)
    parser.add_argument("--pupil-center-y", type=float, default=None)
    parser.add_argument("--optical-path-record", type=Path, default=None)
    parser.add_argument("--centre-x", type=float, default=DEFAULT_CENTRE[0])
    parser.add_argument("--centre-y", type=float, default=DEFAULT_CENTRE[1])
    parser.add_argument("--side", type=float, default=DEFAULT_SIDE)
    parser.add_argument("--shape", default=DEFAULT_SHAPE)
    parser.add_argument("--half-span-px", type=float, default=DEFAULT_HALF_SPAN)
    parser.add_argument("--step-px", type=float, default=DEFAULT_STEP)
    parser.add_argument("--exposure-ms", type=float, default=0.2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    opt = LoopOptions(
        dataset=args.dataset, checkpoint=args.checkpoint, out=args.out,
        mode=args.mode, rounds=args.rounds, a_steps=args.a_steps,
        a_lr=args.a_lr, a_cap=args.a_cap, a_backfill_steps=args.a_backfill_steps,
        b_iterations=args.b_iterations, b_patience=args.b_patience,
        b_min_delta=args.b_min_delta, span=args.span, split=args.split,
        serial=args.serial, publish_latest=args.publish_latest,
        pupil_radius_px=args.pupil_radius_px,
        pupil_center_x=args.pupil_center_x, pupil_center_y=args.pupil_center_y,
        optical_path_record=args.optical_path_record,
        camera_centre=(args.centre_x, args.centre_y), side=args.side,
        shape=args.shape, half_span_px=args.half_span_px, step_px=args.step_px,
        exposure_ms=args.exposure_ms, dry_run=args.dry_run,
    )
    result = run_loop(opt)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
