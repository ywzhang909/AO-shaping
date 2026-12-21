"""下一轮上机单模型入口：相机在环 nuisance 校准 + 冻结三指标判定。

本轮（2026-12-22）设备停机，仅提供入口与配置；禁止在 live 模式运行。
支持两种无设备模式：

    --mode dry-run    读取既有冻结数据与 checkpoint，复算 nuisance 可辨识性、
                      冻结三指标和采集计划；不导入任何硬件驱动。
    --mode simulate   用确定性合成帧走一遍"采集→拟合→门禁→落盘"控制流，
                      同样不导入硬件驱动，用于验证自动停止条件。

live 模式必须显式给出 --i-know-devices-are-online，且先通过全部前置门禁；
任何门禁失败立即以非零码停止，不得以诊断口径翻案。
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective, image_metrics,
)
from slm import target_phase_inversion_20261210 as tpi

DEFAULT_CONFIG = ROOT / "data/debug/citl_nuisance_calibration_20261222/next_round_config.json"
DEFAULT_OUT = ROOT / "data/debug/citl_nuisance_calibration_20261222/next_round"
FROZEN_KEYS = ("ee_roi", "cv", "target_pearson")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for key in ("checkpoint", "holdout_shape", "adapt_shapes", "pupil_radius_px",
                "exposure_ms", "judgement", "auto_stop"):
        if key not in cfg:
            raise ValueError(f"配置缺字段: {key}")
    return cfg


def _frozen_metrics(frame: np.ndarray, target: np.ndarray) -> dict[str, float | None]:
    obj = ShapeObjective(np.asarray(target, dtype=np.float32))
    out = image_metrics(np.asarray(frame, dtype=np.float64), obj)
    return {k: (float(out[k]) if out[k] is not None else None) for k in FROZEN_KEYS}


def _gates(cfg: dict[str, Any], challenger: dict[str, float | None],
           baseline: dict[str, float | None]) -> tuple[bool, list[str]]:
    """冻结裁定：EE_ROI↑ 且核心 CV↓ 且 target_pearson↑，三项联合，无例外。"""
    rule = cfg["judgement"]
    if rule.get("rule") != "joint_win":
        raise ValueError("仅支持冻结的联合裁定规则 joint_win")
    reasons: list[str] = []
    for key, better in (("ee_roi", "up"), ("cv", "down"), ("target_pearson", "up")):
        a, b = challenger[key], baseline[key]
        if a is None or b is None:
            reasons.append(f"{key} 存在空值，禁止判定")
            continue
        if better == "up" and not a > b:
            reasons.append(f"{key} {a:.6f} 未高于对照 {b:.6f}")
        if better == "down" and not a < b:
            reasons.append(f"{key} {a:.6f} 未低于对照 {b:.6f}")
    return (not reasons), reasons


def _calibrate(cfg: dict[str, Any]) -> dict[str, Any]:
    """离线复算 nuisance 可辨识性；这是上机前置门禁，不是判定翻案依据。"""
    params, xy = tpi.load_checkpoint("cpu")
    size = int(params.grid_size)
    if Path(cfg["checkpoint"]).resolve() != tpi.CHECKPOINT.resolve():
        raise ValueError("配置 checkpoint 与脚本冻结 checkpoint 不一致")
    frames = tpi.load_manifest()
    flat = tpi.frame_for_label(frames, "flat_pre")
    fy, fx = np.unravel_index(int(np.argmax(flat)), flat.shape)
    dist = (xy[..., 0] - fx) ** 2 + (xy[..., 1] - fy) ** 2
    zi, zj = np.unravel_index(int(np.argmin(dist)), dist.shape)
    zero_xy = (float(zj), float(zi))
    fwd = tpi.build_forward(params, xy, float(cfg["pupil_radius_px"]), "cpu")
    phys: dict[str, np.ndarray] = {}
    measured: dict[str, np.ndarray] = {}
    for shape in cfg["adapt_shapes"]:
        phase, _ = tpi.phase_grid(shape, "seed", size)
        phys[shape] = tpi.physical_intensity(
            fwd, phase, float(params.gain), float(params.background),
            exposure_ms=float(cfg["exposure_ms"]))
        measured[shape] = tpi.sample_window(
            tpi.frame_for_label(frames, f"{shape}_seed_self"), xy)
    theta, info = tpi.fit_nuisance(phys, measured, zero_xy, "cpu",
                                   psf_sigma_grid=(0.0,), enforce_nonnegative=True)
    return dict(params=vars(theta), identifiability=info["identifiability"],
                quality=info["quality"], grid_size=size, zero_xy=zero_xy)


def _simulate_frame(phase: np.ndarray, target: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """合成远场：中心衍射斑 + 目标弱调制 + 台基，仅用于验证控制流。"""
    h, w = target.shape
    yy, xx = np.mgrid[0:h, 0:w]
    centre = np.exp(-0.5 * (((yy - h / 2) / (0.11 * h)) ** 2
                            + ((xx - w / 2) / (0.11 * w)) ** 2))
    modulation = 0.35 * np.abs(phase) / max(float(np.abs(phase).max()), 1e-9)
    frame = 8.0 + 180.0 * centre + 24.0 * modulation * target
    return np.clip(frame + rng.normal(0.0, 0.5, size=frame.shape), 0.0, 4095.0)


def run(args: argparse.Namespace) -> int:
    cfg = _load_config(Path(args.config))
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    calib = _calibrate(cfg)
    record: dict[str, Any] = dict(
        mode=args.mode, config=str(Path(args.config).resolve()),
        config_sha256=_sha(Path(args.config)),
        checkpoint_sha256=_sha(tpi.CHECKPOINT),
        calibration=calib, decisions=[], stopped=False, stop_reason=None)

    # 前置门禁 1：nuisance 增益必须为正且可辨识；否则不生成采集计划。
    # simulate 模式只验证控制流，允许越过该门禁并显式记录"不代表真实校准通过"。
    if not calib["identifiability"]["identifiable"]:
        if args.mode == "simulate":
            record["calibration_gate_override"] = (
                "simulate 模式仅验证控制流，越过校准门禁不代表真实校准通过")
        else:
            record.update(stopped=True,
                          stop_reason="nuisance 不可辨识（曝光增益非正），禁止进入采集")
            (out / "next_round_decision.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2, default=float) + "\n",
                encoding="utf-8")
            print("[STOP]", record["stop_reason"])
            return 2

    # 前置门禁 2：曝光窗口必须在传感器范围内且无饱和；本轮只接受清单冻结值。
    manifest = json.loads((tpi.RUN_DIR / "capture_manifest.json").read_text(encoding="utf-8"))
    window = manifest["exposure_window"]
    if not window.get("converged") or int(window.get("saturation_px", 1)) != 0:
        record.update(stopped=True, stop_reason="曝光窗口未收敛或存在饱和像素")
        (out / "next_round_decision.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=float) + "\n",
            encoding="utf-8")
        print("[STOP]", record["stop_reason"])
        return 3

    # 采集计划（dry-run 与 live 共用）；CCD 坐标语义，目标尺寸/中心按 px。
    plan = dict(shapes=[cfg["holdout_shape"], *cfg["adapt_shapes"]],
                exposure_ms=float(cfg["exposure_ms"]),
                pupil_radius_px=float(cfg["pupil_radius_px"]),
                panel_shape=[1200, 1920],
                zero_xy_window=calib["zero_xy"],
                note="目标中心与边长均为 CCD 像素；不得把相机 +x 当 SLM +x。")
    record["plan"] = plan

    if args.mode == "simulate":
        rng = np.random.default_rng(int(cfg.get("simulate_seed", 20261222)))
        phase, target = tpi.phase_grid(cfg["holdout_shape"], "seed", calib["grid_size"])
        # 合成帧在窗口网格上，target 已是窗口网格。
        frame = _simulate_frame(np.zeros_like(target, dtype=np.float64), target, rng)
        challenger = _frozen_metrics(frame, target)
        # 合成对照：同一合成模型下目标调制更弱的一帧，仅验证联合裁定控制流。
        baseline_frame = _simulate_frame(
            np.zeros_like(target, dtype=np.float64), 0.3 * target, rng)
        baseline = _frozen_metrics(baseline_frame, target)
        ok, reasons = _gates(cfg, challenger, baseline)
        record["decisions"].append(dict(stage="simulate_capture", metrics=challenger,
                                        baseline=baseline, pass_gates=ok, reasons=reasons))
        if not ok:
            record.update(stopped=True, stop_reason="; ".join(reasons))
        print("[simulate]", challenger, "baseline=", baseline, "pass=", ok)
    elif args.mode == "live":
        if not args.i_know_devices_are_online:
            record.update(stopped=True, stop_reason="live 模式缺少在线确认开关")
            (out / "next_round_decision.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2, default=float) + "\n",
                encoding="utf-8")
            print("[STOP]", record["stop_reason"])
            return 4
        # live 采集实现按设备驱动接口接入；本轮不执行，故此处只登记计划后停止。
        record.update(stopped=True, stop_reason="本轮为离线审计，live 采集未启用")
        print("[STOP]", record["stop_reason"])
        (out / "next_round_decision.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=float) + "\n",
            encoding="utf-8")
        return 5

    (out / "next_round_decision.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=float) + "\n",
        encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2, default=float))
    return 0 if not record["stopped"] else 6


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("dry-run", "simulate", "live"), default="dry-run")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--i-know-devices-are-online", action="store_true",
                    help="仅 live 模式需要；本轮不得使用")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
