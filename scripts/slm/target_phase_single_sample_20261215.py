"""离线单样本/少样本 target→相位适配实验（2026-12-15）。

本脚本只读取既有 v4 观测、相位盘、平场/整形帧与 r3 检查点，**不接触任何硬件**。
目标：在冻结三指标（EE_ROI↑、core_cv↓、target_pearson↑，均未扣减）下，判定
"用一张实测观测对做条件、再用少量实测帧微调"是否让留出形状上的相位反演优于
零样本基线；所有数值都是**模型空间**结果，不能当作机上证据。

口径纪律：
* 只复用 ``target_phase_net_20261214`` 冻结的 core/data/model/train/evaluate/
  calibrate/export_plates；不新增第二套 FFT。
* 形状族按 ``core.TRAIN_SHAPES`` / ``core.HOLDOUT_SHAPES`` 划分；微调只用
  cross 或 star 中**一个**族的实测帧，测试只用另一个族 + triangle。
  禁止像素随机切分，禁止在测试形状上调阈值/步数。
* v4 机上裁决（``analysis_v4.json``）原样抄录为硬件事实；离线模型空间的
  胜负另列，两者不得混写。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from target_phase_net_20261214 import calibrate, core, data, evaluate, export_plates
from target_phase_net_20261214.model import PhaseGenerator, carrier_phase
from target_phase_net_20261214.train import masks_from_target, signal_zero

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "data/debug/target_phase_net_machine_20261214/comparison_v4"
CHECKPOINT = ROOT / "data/debug/target_phase_net_20261214/r3/generator.pt"
TRANSFER_DIR = ROOT / "data/debug/target_phase_tool_20261211/phases"
DEFAULT_OUT = ROOT / "data/debug/target_phase_single_sample_20261215"
GRID = 240
CAMERA_GRID = 192
CAPTURE_EXPOSURE_MS = 1.2
FROZEN_MODULES = ("core.py", "data.py", "model.py", "train.py", "evaluate.py",
                  "calibrate.py", "export_plates.py")
FOLDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cross", ("star", "triangle")),
    ("star", ("cross", "triangle")),
)
METRIC_KEYS = ("ee_roi", "core_cv", "target_pearson")


def sha256(path: Path) -> str:
    """文件 SHA256（配置/代码/数据可追溯）。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    """读取 UTF-8 JSON。"""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """写 UTF-8 JSON（缩进 2，便于人工核对）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_split(folds: Sequence[tuple[str, tuple[str, ...]]]) -> dict[str, Any]:
    """按形状族做泄漏检查；像素随机切分与测试形状调参均被禁止。"""
    train = set(core.TRAIN_SHAPES)
    holdout = set(core.HOLDOUT_SHAPES)
    adapt = {a for a, _ in folds}
    tests = {s for _, ss in folds for s in ss}
    report = {
        "train_shapes": sorted(train),
        "holdout_shapes": sorted(holdout),
        "adapt_shapes": sorted(adapt),
        "eval_shapes": sorted(tests),
        "train_holdout_overlap": sorted(train & holdout),
        "within_fold_adapt_eval_overlap": sorted(
            a for a, fold_tests in folds for s in fold_tests if a == s),
        "cross_fold_overlap_allowed": sorted(adapt & tests),
        "pixel_random_split": False,
        "test_shape_tuning": False,
        "folds": [{"adapt": a, "eval": list(ss)} for a, ss in folds],
    }
    if report["train_holdout_overlap"] or report["within_fold_adapt_eval_overlap"]:
        raise ValueError(f"形状族泄漏：{report}")
    if not adapt <= holdout or not tests <= holdout:
        raise ValueError("适配/测试形状必须都属于冻结留出族")
    return report


def nuisance_from_v4(nuisance_dir: Path) -> core.Nuisance:
    """从 v4 拟合文件中读取 nuisance（单观测对 CITL 适配结果）。"""
    rec = load_json(nuisance_dir / "nuisance_fit.json")["nuisance"]
    return core.Nuisance(
        exposure_ms=float(rec["exposure_ms"]),
        relative_gain=float(rec["relative_gain"]),
        pedestal=float(rec["pedestal"]),
        zero_amp=float(rec["zero_amp"]),
        zero_xy_offset=tuple(float(v) for v in rec["zero_xy_offset"]),
        zero_sigma_samples=float(rec["zero_sigma_samples"]),
        psf_sigma_samples=float(rec["psf_sigma_samples"]),
        defocus_rad=float(rec["defocus_rad"]),
    )


def capture_nuisance(nu: core.Nuisance) -> core.Nuisance:
    """把 0.022 ms 的计数侧 nuisance 外推到 1.2 ms 采集曝光（仅用于读实测帧）。"""
    factor = CAPTURE_EXPOSURE_MS / float(nu.exposure_ms)
    return replace(nu, exposure_ms=CAPTURE_EXPOSURE_MS,
                   pedestal=float(nu.pedestal) * factor,
                   zero_amp=float(nu.zero_amp) * factor)


def build_condition(shape: str, nu: core.Nuisance, probe: np.ndarray,
                    observation: np.ndarray, forward: Any, params: Any,
                    device: str) -> tuple[Any, Any]:
    """构造 (13 通道条件, 相机窗目标掩膜)；观测只用那一张实测探针对。"""
    batch = data.build_batch(shape, nu, grid=GRID, camera_grid=CAMERA_GRID,
                             centre=core.TARGET_CENTRE, side=core.TARGET_SIDE_PX,
                             probe=probe, observation=observation,
                             forward=forward, params=params)
    return data.condition_stack(batch).to(device), batch.target_camera.to(device)


def plate_phase(shape: str, method: str, device: str) -> torch.Tensor | None:
    """读取 v4 已上机相位盘，返回 240×240 控制网格相位；无盘返回 None。"""
    if method in ("net", "net_tto"):
        path = V4 / "network_plates_v4" / shape / f"{method}_model_phase.npy"
    else:
        path = TRANSFER_DIR / f"{shape}_transfer_phase_rad.npy"
    if not path.exists():
        return None
    arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if arr.shape != (GRID, GRID):
        arr = np.ascontiguousarray(arr[:GRID, :GRID], dtype=np.float32)
    if arr.shape != (GRID, GRID):
        raise ValueError(f"相位盘 {path} 无法还原到 {GRID}×{GRID}")
    return torch.as_tensor(arr, device=device)


def metric_row(image: torch.Tensor, target: torch.Tensor, *, ee_den: float,
               core_den: float, pedestal: float, flat_sig: float) -> dict[str, float]:
    """冻结三指标 + 仅诊断列；判定只用未扣减三项。"""
    return core.frozen_metrics(image.detach().cpu().numpy(), target.detach().cpu().numpy(),
                               denominator=ee_den, core_denominator=core_den,
                               pedestal=pedestal, light_denominator=flat_sig)


def frozen_reference(forward: Any, params: Any, nu: core.Nuisance,
                     target: torch.Tensor, sig0: torch.Tensor,
                     device: str) -> tuple[float, float, float, float]:
    """同曝光平场分母（与 evaluate.flat_reference 完全一致）。"""
    ee_den, core_den, _, pedestal, flat_sig = evaluate.flat_reference(
        forward, params, nu, grid=GRID, camera_grid=CAMERA_GRID,
        target=target, sig0=sig0)
    del device
    return ee_den, core_den, pedestal, flat_sig


def evaluate_phase(phase: torch.Tensor, nu: core.Nuisance, target: torch.Tensor,
                   *, forward: Any, params: Any, ee_den: float, core_den: float,
                   pedestal: float, flat_sig: float) -> dict[str, float]:
    """给定相位做一次冻结指标评估（模型空间）。"""
    with torch.no_grad():
        phase_t = torch.as_tensor(phase, device=target.device, dtype=torch.float32)
        image = core.render(forward, phase_t, nu, params=params, grid=GRID)
    return metric_row(image, target, ee_den=ee_den, core_den=core_den,
                      pedestal=pedestal, flat_sig=flat_sig)


def tto_phase(init: torch.Tensor, nu: core.Nuisance, target: torch.Tensor, *,
              forward: Any, params: Any, steps: int, lr: float,
              sig0: torch.Tensor) -> torch.Tensor:
    """冻结的测试时相位优化（与 evaluate.optimise_phase 同一损失）。"""
    return evaluate.optimise_phase(init, nu, forward=forward, params=params,
                                   target=target, grid=GRID, steps=steps, lr=lr,
                                   sig0=sig0)


def fine_tune(generator: PhaseGenerator, adapt_shape: str,
              frames: Sequence[np.ndarray], *, nu: core.Nuisance,
              probe: np.ndarray, observation: np.ndarray, forward: Any,
              params: Any, device: str, steps: int, lr: float) -> dict[str, Any]:
    """用同一形状族的少量实测帧微调生成器（不触碰测试形状）。

    损失只用结构项：渲染帧与实测窗各自按最大值归一化后的 MSE + 目标相关。
    绝对计数差异已由单观测对的 CITL nuisance 吸收，这里只转移空间结构。
    """
    cond, target = build_condition(adapt_shape, nu, probe, observation,
                                   forward, params, device)
    real = [torch.as_tensor(export_plates.sample_window(f, core.camera_window(
        centre=core.TARGET_CENTRE, grid=CAMERA_GRID)), dtype=torch.float32,
        device=device) for f in frames]
    opt = torch.optim.Adam(generator.parameters(), lr=float(lr))
    history: list[float] = []
    for step in range(int(steps) + 1):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for measured in real:
            phase = generator(cond)
            pred = core.render(forward, phase, nu, params=params, grid=GRID)
            pred_n = pred / pred.max().clamp_min(1e-6)
            meas_n = measured / measured.max().clamp_min(1e-6)
            _, core_mask = masks_from_target(target)
            corr = (pred_n[core_mask] - pred_n[core_mask].mean()) * (
                meas_n[core_mask] - meas_n[core_mask].mean())
            denom = (pred_n[core_mask].std() * meas_n[core_mask].std()
                     * core_mask.sum().clamp_min(1))
            pearson = (corr.mean() / denom.clamp_min(1e-6)).clamp(-1.0, 1.0)
            total = total + F.mse_loss(pred_n, meas_n) + 0.2 * (1.0 - pearson)
        loss = total / max(len(real), 1)
        if step in (0, int(steps)):
            history.append(float(loss.detach()))
        if step == int(steps):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()
    return {"adapt_shape": adapt_shape, "frames": len(real), "steps": int(steps),
            "lr": float(lr), "loss_start": history[0], "loss_end": history[-1]}


def win(challenger: dict[str, float], baseline: dict[str, float]) -> bool:
    """冻结联合判据：EE↑ 且 CV↓ 且 Pearson↑，无例外、无诊断翻案。"""
    return core.joins_win({k: challenger[k] for k in METRIC_KEYS},
                          {k: baseline[k] for k in METRIC_KEYS})


def hardware_facts() -> dict[str, Any]:
    """只读抄录 v4 机上裁决，不重算、不修改原文件。"""
    analysis = load_json(V4 / "formal_capture/analysis_v4.json")
    return {
        "source": (V4 / "formal_capture/analysis_v4.json").relative_to(ROOT).as_posix(),
        "sha256": sha256(V4 / "formal_capture/analysis_v4.json"),
        "exposure_ms": analysis["exposure_ms"],
        "flat_exposure_ms": analysis["flat_exposure_ms"],
        "extrapolation_factor": analysis["extrapolation_factor"],
        "group_medians": analysis["group_medians"],
        "group_joint_win": analysis["group_joint_win"],
        "instance_joint_wins": {
            k: {kk: vv for kk, vv in v.items() if kk in ("total", "joint_wins", "by_shape")}
            for k, v in analysis["instance_joint_wins"].items() if isinstance(v, dict)},
        "negative_result_disclosure": analysis["negative_result_disclosure"],
        "verdict": "v4 机上冻结三指标联合判据为负；离线结果不得翻案",
    }


def run(args: argparse.Namespace) -> int:
    """执行实验并写出全部产物；返回进程退出码。"""
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    split_report = check_split(FOLDS)

    params = core.load_base_parameters()
    xy = core.camera_window(grid=CAMERA_GRID)
    forward = core.build_forward(params, xy, device=args.device)
    probe_path = V4 / "observation_v4/observation_pair.npz"
    obs = np.load(probe_path, allow_pickle=False)
    frame = np.asarray(obs["frame"], dtype=np.float32)
    probe = np.asarray(obs["probe"], dtype=np.float32)
    obs_window = export_plates.sample_window(frame, xy)
    nu = nuisance_from_v4(V4 / "network_plates_v4")
    if int(args.refit_steps) > 0:
        fit = calibrate.fit_nuisance(obs_window, probe, forward=forward, params=params,
                                     grid=GRID, exposure_ms=float(nu.exposure_ms),
                                     steps=int(args.refit_steps), init=nu,
                                     device=args.device)
        nu = fit["nuisance"]
    else:
        fit = {"source": "v4 nuisance_fit.json", "loss_start": None, "loss_end": None}
    sig0 = signal_zero(forward, params, grid=GRID, exposure_ms=float(nu.exposure_ms))
    logger.info("nuisance: exposure={} ms, CITL 适配来自单张实测观测对", nu.exposure_ms)

    _, blob = evaluate.load_generator(CHECKPOINT, device=args.device)
    case_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    best_phases: dict[tuple[str, str], np.ndarray] = {}
    for adapt_shape, test_shapes in FOLDS:
        # 每个 fold 从同一检查点重新加载，禁止把上一 fold 的微调权重带进来。
        generator, _ = evaluate.load_generator(CHECKPOINT, device=args.device)
        adapt_dir = V4 / "formal_capture"
        adapt_frames = []
        for repeat in range(int(args.fine_tune_samples)):
            path = adapt_dir / f"{adapt_shape}_net_tto_{repeat:03d}.npy"
            if path.exists():
                adapt_frames.append(np.asarray(np.load(path, allow_pickle=False),
                                               dtype=np.float32))
        if not adapt_frames:
            raise FileNotFoundError(f"微调帧缺失：{adapt_shape}_net_tto_*")
        ft = fine_tune(generator, adapt_shape, adapt_frames, nu=nu, probe=probe,
                       observation=obs_window, forward=forward, params=params,
                       device=args.device, steps=args.fine_tune_steps,
                       lr=args.fine_tune_lr)
        fold_rows.append({"fold": adapt_shape, "test_shapes": list(test_shapes),
                          "fine_tune": ft})

        for shape in test_shapes:
            cond, target = build_condition(shape, nu, probe, obs_window,
                                           forward, params, args.device)
            ee_den, core_den, pedestal, flat_sig = frozen_reference(
                forward, params, nu, target, sig0, args.device)
            with torch.no_grad():
                zf = generator(cond).detach()
            # 零样本基线另存未微调的原始权重副本，避免被 fold 内微调污染。
            raw_gen, _ = evaluate.load_generator(CHECKPOINT, device=args.device)
            with torch.no_grad():
                zbase = raw_gen(cond)
            phases: dict[str, torch.Tensor] = {"r3_zero": zbase, "r3_finetune": zf}
            for method in ("transfer", "net", "net_tto"):
                plate = plate_phase(shape, method, args.device)
                if plate is not None:
                    phases[f"v4_{method}"] = plate
            tto_steps = int(args.tto_steps)
            phases["r3_zero_tto"] = tto_phase(zbase, nu, target, forward=forward,
                                              params=params, steps=tto_steps,
                                              lr=args.tto_lr, sig0=sig0)
            phases["r3_finetune_tto"] = tto_phase(zf, nu, target, forward=forward,
                                                  params=params, steps=tto_steps,
                                                  lr=args.tto_lr, sig0=sig0)
            phases["opt"] = tto_phase(carrier_phase(GRID, device=args.device), nu,
                                      target, forward=forward, params=params,
                                      steps=tto_steps, lr=args.tto_lr, sig0=sig0)
            metrics = {name: evaluate_phase(ph, nu, target, forward=forward,
                                            params=params, ee_den=ee_den,
                                            core_den=core_den, pedestal=pedestal,
                                            flat_sig=flat_sig)
                       for name, ph in phases.items()}
            baseline = metrics.get("v4_transfer")
            zero = metrics["r3_zero"]
            zero_tto = metrics["r3_zero_tto"]
            final = metrics["r3_finetune_tto"]
            best_phases[(adapt_shape, shape)] = phases["r3_finetune_tto"].detach().cpu().numpy()
            row = {
                "fold_adapt_shape": adapt_shape,
                "shape": shape,
                "metrics": metrics,
                "denominator_ee": ee_den,
                "denominator_core": core_den,
                "pedestal": pedestal,
                "flat_signal": flat_sig,
                "finetune_only_joint_win": win(metrics["r3_finetune"], zero),
                "adaptation_joint_win": win(final, zero_tto),
                "vs_transfer_joint_win": win(final, baseline) if baseline else None,
                "diagnostic_only": ["ee_roi_light", "core_cv_light"],
            }
            case_rows.append(row)
            logger.info("fold={} shape={} adapt_win={} vs_transfer={}",
                        adapt_shape, shape, row["adaptation_joint_win"],
                        row["vs_transfer_joint_win"])

    positive = bool(case_rows) and all(r["adaptation_joint_win"] and
                                       r["vs_transfer_joint_win"] for r in case_rows)
    provenance = {
        "argv": vars(args),
        "python": __import__("sys").version,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "checkpoint_meta": {k: v for k, v in blob.items() if k != "state_dict"},
        "observation_sha256": sha256(probe_path),
        "nuisance_fit_sha256": sha256(V4 / "network_plates_v4/nuisance_fit.json"),
        "frozen_config_sha256": sha256(V4 / "formal_capture/frozen_config.json"),
        "analysis_config_sha256": load_json(V4 / "formal_capture/analysis_v4.json")[
            "config_sha256"],
        "code_sha256": {name: sha256(Path(__file__).parent
                                    / "target_phase_net_20261214" / name)
                        for name in FROZEN_MODULES},
        "script_sha256": sha256(Path(__file__)),
        "nuisance_refit": fit,
        "split": split_report,
    }
    write_json(out / "config.json", provenance)
    write_json(out / "model_space_metrics.json", {"cases": case_rows, "folds": fold_rows,
                                                  "positive": positive})
    write_json(out / "hardware_facts_v4.json", hardware_facts())

    if positive and bool(args.export_plates):
        plate_dir = out / "phase_plates"
        plate_dir.mkdir(parents=True, exist_ok=True)
        records: dict[str, Any] = {}
        for (adapt_shape, shape), phase in sorted(best_phases.items()):
            stem = f"{shape}_adapt_{adapt_shape}"
            panel = export_plates.panel_phase(phase)
            np.save(plate_dir / f"{stem}_model_phase.npy", phase)
            np.save(plate_dir / f"{stem}_gray993.npy", export_plates.gray993(panel))
            records[stem] = {"shape": shape, "adapt_shape": adapt_shape,
                             "phase_sha256": sha256(plate_dir / f"{stem}_model_phase.npy"),
                             "gray_sha256": sha256(plate_dir / f"{stem}_gray993.npy")}
        write_json(plate_dir / "manifest.json", {
            "method": "r3_finetune_tto_conditioned_phase",
            "note": "离线模型空间正向结果；上机前必须按 device_validation_protocol.md 验证",
            "checkpoint_sha256": provenance["checkpoint_sha256"],
            "plates": records,
        })
    else:
        write_json(out / "no_phase_plates.json", {
            "exported": False,
            "positive": positive,
            "reason": ("冻结三指标联合判据未在全部留出形状上成立"
                       if not positive else "未指定 --export-plates"),
        })

    protocol = """# 设备验证协议（仅为交接，本车道未上机）

1. 冻结三指标口径不变：`ee_roi↑ && core_cv↓ && target_pearson↑`，分母取同曝光平场，不得扣减后翻案。
2. 先按 ao-optical-path-calibration 六步探测确认光路/设备状态，记录 `optical_path_record.json`。
3. 用本目录 `config.json` 的 checkpoint/代码 SHA 与 `hardware_facts_v4.json` 的 v4 数据 SHA 核对现场版本。
4. 若 `model_space_metrics.json` 的 `positive=true`，按 `phase_plates/` 的灰度盘在正式曝光下采集，每个形状 ≥5 次重复；
   否则只验证既有 transfer 基线，不宣称正向。
5. 用 v4 同一裁决脚本计算冻结三指标；只有机上联合判据同向成立才可宣布算法可用。
6. 本离线实验没有触碰 SLM/CCD/激光；任何机上结论都必须由设备车道单独给出。
"""
    (out / "device_validation_protocol.md").write_text(protocol, encoding="utf-8")
    logger.info("完成：positive={}, 输出目录={}", positive, out)
    return 0


def _main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--fine-tune-steps", type=int, default=60)
    p.add_argument("--fine-tune-lr", type=float, default=2e-5)
    p.add_argument("--fine-tune-samples", type=int, default=5)
    p.add_argument("--tto-steps", type=int, default=120)
    p.add_argument("--tto-lr", type=float, default=0.08)
    p.add_argument("--refit-steps", type=int, default=0)
    p.add_argument("--export-plates", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(_main())
