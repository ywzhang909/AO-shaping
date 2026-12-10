# -*- coding: utf-8 -*-
"""目标掩膜 → 可微优化相位 → SLM 灰度盘 → 采集 → 三指标一致性判读（端到端胶水）。

本脚本只做**胶水**：物理前向、可微优化、指标、设备封装全部复用既有实现，
不新增第二套物理/指标，也不改 ``src/`` 语义。

复用的既有实现
--------------
* :class:`ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity.FrozenDefocusForward`
  —— 冻结物理前向（含光瞳门控等另一车道正在改动的层，本脚本只调公开接口）；
* :func:`ao_shaping.gui.slm.closed_loop_shaping.refine_phase`
  —— 有界相位增量 Adam 优化（损失 ``1-Pearson + norm-diff``）；
* :class:`ao_shaping.algorithm.signal_processing.multishape_objective.ShapeObjective` /
  :func:`...image_metrics` —— 任意目标掩膜上的 EE / 核心 CV / 目标 Pearson；
* ``ao_shaping.utils.image.target.metrics.roi_energy_loss`` —— 冻结分母相对损失；
* ``scripts/slm/target_phase_bench_verify_20261210.py`` —— 既有采集纪律与冻结分母
  实现（``_determine_exposure`` / ``_freeze_denominators`` / ``_sample_window`` /
  ``_measure_spot`` / ``_saturation_count`` 等），通过 importlib 复用，不复制粘贴。

口径（不可混用）
----------------
* 控制网格 = 检查点 ``grid_size``（当前 384×384）；相机采样窗 = 221×221，步长 2 CCD px；
* 面板 = 1200×1920，驱动写入用 ``to_panel(model_phase)`` 后交给 ``create_phase_from_array``；
  物理 2π 灰度旁车 = ``round(phase/2π*993) mod 994``（uint16，0..993），与驱动标度 1023 严格区分；
* 冻结分母：机上 = 采开始时冻结的**全帧** E(0)（0 相位平场）；离线 = 模拟 0 相位在采样窗内的
  总能量，报告字段明确标出来源，二者不互相替代；
* 判读：EE_ROI↑ / 核心 CV↓ / 目标 Pearson↑ 三项联合，绝不单看能量占比。

用法（仓库根，项目 .venv）
--------------------------
    # 1) 离线优化（不占设备）：用既有 pilot 相位盘的目标与迁移初值
    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_end2end_20261210.py optimize \
        --target data/debug/target_phase_bench_capture_20261209/phases/cross_seed.npz \
        --init transfer \
        --transfer data/debug/target_phase_bench_capture_20261209/phases/cross_seed.npz \
        --out-dir data/debug/target_phase_end2end_20261210/offline_cross --steps 180

    # 2) 零初值对照
    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_end2end_20261210.py optimize \
        --target <npy|png|npz> --init zero --out-dir <dir>

    # 3) 机上采集（台架释放后，必须先报计划；--acquire 走设备封装）
    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_end2end_20261210.py acquire \
        --run-dir <optimize 的输出目录> --wait-until-idle 900 --post-acquire-delay-s 0.35

    # 4) 只从已存帧复算
    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_end2end_20261210.py analyse \
        --run-dir <带 acquire_manifest.json 的目录>
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

TASK_DIR = ROOT / "data/debug/target_phase_bench_capture_20261209"
PHASES_DIR = TASK_DIR / "phases"
CHECKPOINT = ROOT / "data/slm_models/22030108/latest/frozen_parameters.json"
DEFAULT_TARGETS = PHASES_DIR
PANEL_H, PANEL_W = 1200, 1920
TWO_PI_GRAY_1064 = 993
PUPIL_CENTRE = (1050.0, 712.5)
PHYSICAL_RADIUS = 262.0
REPO_BENCH_LOCK = ROOT / "bench.lock"

# --------------------------------------------------------------------------- #
# 复用既有脚本里的采集纪律 / 冻结分母实现（不复制物理与指标）
# --------------------------------------------------------------------------- #
_VERIFY: Any = None


def verify() -> Any:
    """importlib 复用 target_phase_bench_verify_20261210.py 的既有实现。"""
    global _VERIFY
    if _VERIFY is None:
        path = Path(__file__).resolve().parent / "target_phase_bench_verify_20261210.py"
        spec = importlib.util.spec_from_file_location("_ao_e2e_verify", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载既有采集实现: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _VERIFY = module
    return _VERIFY


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2),
                    encoding="utf-8")


def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    return v


def utc() -> str:
    return verify()._utc()


# --------------------------------------------------------------------------- #
# 目标 / 相位加载
# --------------------------------------------------------------------------- #
def load_target(path: Path, *, window: tuple[int, int] = (221, 221)) -> np.ndarray:
    """读入 npy / npz(target|mask) / png 任意目标掩膜，落到冻结采样窗网格。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"目标文件不存在: {p}")
    suffix = p.suffix.lower()
    if suffix == ".npz":
        z = np.load(p, allow_pickle=False)
        key = "target" if "target" in z.files else ("mask" if "mask" in z.files else None)
        if key is None:
            raise ValueError(f"npz 内无 target/mask 键: {p} (keys={z.files})")
        arr = np.asarray(z[key], dtype=np.float64)
    elif suffix == ".png":
        from PIL import Image

        arr = np.asarray(Image.open(p).convert("L"), dtype=np.float64)
    elif suffix in (".npy", ".np"):
        arr = np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)
    else:
        raise ValueError(f"不支持的目标格式 {suffix}（支持 npy/npz/png）")
    if arr.ndim != 2:
        raise ValueError(f"目标必须是二维掩膜, got {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(arr.max())
    if peak > 1.0:
        arr = arr / peak
    if tuple(arr.shape) != tuple(window):
        import cv2

        arr = cv2.resize(arr, (window[1], window[0]), interpolation=cv2.INTER_AREA)
    return np.clip(arr, 0.0, 1.0)


def panel_phase_to_grid(panel: np.ndarray, grid_size: int) -> np.ndarray:
    """1200×1920 面板相位 → 控制网格相位（与 ``to_panel`` 的 repeat 互逆）。"""
    arr = np.asarray(panel, dtype=np.float64)
    step = PANEL_W // grid_size
    if arr.shape == (PANEL_H, PANEL_W):
        return np.ascontiguousarray(
            arr[: grid_size * step, : grid_size * step][::step, ::step])
    raise ValueError(f"面板相位形状 {arr.shape} 与 (PANEL_H, PANEL_W) 不一致")


def load_phase(path: Path, *, grid_size: int) -> np.ndarray:
    """从 npz(model_phase|panel_phase) / npy 读初值相位，统一到控制网格。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"相位文件不存在: {p}")
    if p.suffix.lower() == ".npz":
        z = np.load(p, allow_pickle=False)
        key = ("model_phase" if "model_phase" in z.files else
               ("panel_phase" if "panel_phase" in z.files else None))
        if key is None:
            raise ValueError(f"npz 内无 model_phase/panel_phase: {p}")
        arr = np.asarray(z[key], dtype=np.float64)
    else:
        arr = np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)
    if arr.shape == (grid_size, grid_size):
        return arr
    return panel_phase_to_grid(arr, grid_size)


# --------------------------------------------------------------------------- #
# 物理前向（公开接口，只调用不修改）
# --------------------------------------------------------------------------- #
def build_forward(checkpoint: Path, gate_radius: float, device: str,
                  gate_source: str = "panel") -> tuple[Any, Any, np.ndarray]:
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        FrozenDefocusParameters,
    )
    from ao_shaping.utils.wavefront.pupil_gate import PupilGate

    raw = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
    params = FrozenDefocusParameters.from_dicts(
        raw, raw["ramp_matrix"], grid_size=raw["grid_size"],
        fft_size=raw["fft_size"], pixel_samples=raw["pixel_samples"],
    ).effective_parameters()
    xy = np.load(PHASES_DIR / "camera_xy.npy")
    if gate_source == "panel":
        # panel 模式：光瞳半径未裁定，暂不裁切，不施加光瞳门控（历史全幅高斯口径）。
        gate = None
    else:
        gate = PupilGate(centre_xy_px=PUPIL_CENTRE, radius_px=float(gate_radius))
    fwd = FrozenDefocusForward(params, xy, device=device,
                               pupil_gate=gate, amplitude_gate=gate)
    return fwd, params, xy


def physical_intensity(fwd: Any, phase: np.ndarray, params: Any) -> np.ndarray:
    """复用既有反演脚本的 predict → 去 gain/bg → 非负物理强度。"""
    inv = _load_inversion()
    return np.asarray(inv.physical_intensity(fwd, phase, float(params.gain),
                                             float(params.background)), dtype=np.float64)


_INVERSION: Any = None


def _load_inversion() -> Any:
    global _INVERSION
    if _INVERSION is None:
        path = Path(__file__).resolve().parent / "target_phase_inversion_20261210.py"
        spec = importlib.util.spec_from_file_location("_ao_e2e_inversion", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载既有物理后处理: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _INVERSION = module
    return _INVERSION


def gray993(panel_phase_rad: np.ndarray) -> np.ndarray:
    """物理 2π=993 灰度（@1064nm 设备读数口径），与驱动标度 1023 严格区分。"""
    return np.mod(np.rint(np.asarray(panel_phase_rad, dtype=np.float64) /
                          (2.0 * math.pi) * TWO_PI_GRAY_1064),
                  TWO_PI_GRAY_1064 + 1).astype(np.uint16)


# --------------------------------------------------------------------------- #
# 可微优化（refine_phase 公开接口 + 分块真实早停）
# --------------------------------------------------------------------------- #
def optimize_phase(fwd: Any, target: np.ndarray, init_phase: np.ndarray, *,
                   steps: int, chunk: int, lr: float, max_step_rad: float,
                   phase_rms_cap: float, patience: int, min_delta: float,
                   device: str, bias: float | None) -> dict[str, Any]:
    from ao_shaping.gui.slm.closed_loop_shaping import refine_phase

    phase = np.ascontiguousarray(init_phase, dtype=np.float64)
    curve: list[float] = []
    chunk_log: list[dict[str, Any]] = []
    t0 = time.time()
    stop = "iterations_exhausted"
    done = 0
    while done < steps:
        n = min(int(chunk), steps - done)
        proposal = refine_phase(
            fwd, target, phase,
            iterations=n, lr=float(lr), max_step_rad=float(max_step_rad),
            phase_rms_cap=float(phase_rms_cap), device=device, bias=bias,
        )
        hist = [float(v) for v in proposal.history]
        curve.extend(hist)
        phase = np.ascontiguousarray(proposal.phase, dtype=np.float64)
        done += int(proposal.iterations)
        chunk_log.append({"iterations": done, "chunk_loss": hist[0] if hist else None,
                          "chunk_final": hist[-1] if hist else None,
                          "predicted_score": float(proposal.predicted_score),
                          "phase_rms_rad": float(proposal.rms_rad)})
        if len(curve) >= 2 and patience > 0:
            recent = curve[-min(len(curve), max(2, patience * 3)):]
            if max(recent) - min(recent) < float(min_delta):
                stop = "loss_plateau"
                break
    elapsed = time.time() - t0
    best = int(np.argmin(curve)) if curve else 0
    return {
        "phase": phase, "iterations": done, "stop_condition": stop,
        "lr": float(lr), "max_step_rad": float(max_step_rad),
        "phase_rms_cap": float(phase_rms_cap),
        "loss_history": curve, "chunk_log": chunk_log,
        "best_iteration": best, "best_loss": float(curve[best]) if curve else None,
        "final_loss": float(curve[-1]) if curve else None,
        "elapsed_s": elapsed,
    }


# --------------------------------------------------------------------------- #
# 冻结分母与三指标分析（复用 multishape_objective / metrics.py）
# --------------------------------------------------------------------------- #
def analyse_window(image: np.ndarray, target: np.ndarray, e0: float, *,
                   e0_source: str) -> dict[str, Any]:
    """单一冻结分母下的三指标；box/core/pearson 全部走既有实现。"""
    from ao_shaping.algorithm.signal_processing.multishape_objective import (
        ShapeObjective,
        image_metrics,
    )
    from ao_shaping.utils.image.target.metrics import roi_energy_loss

    obj = ShapeObjective(np.asarray(target, dtype=np.float32))
    img = np.asarray(image, dtype=np.float64)
    m = image_metrics(img, obj)
    if not (np.isfinite(e0) and e0 > 0):
        raise ValueError("冻结分母非法，拒绝回退")
    box_energy = float(img[obj.box].sum())
    return {
        "ee_roi_frozen_e0": box_energy / float(e0),
        "ee_roi_frame_own": float(m["ee_roi"]),
        "roi_energy_loss_vs_frozen": float(roi_energy_loss(float(e0), box_energy)),
        "core_cv": float(m["cv"]) if m["cv"] is not None else None,
        "core_mean": float(m["mean"]),
        "target_pearson": float(m["target_pearson"]) if m["target_pearson"] is not None else None,
        "e0_source": e0_source,
    }


def model_measured_pearson(model: np.ndarray, measured: np.ndarray) -> float | None:
    from ao_shaping.algorithm.signal_processing.multishape_objective import target_pearson

    return target_pearson(np.asarray(model, dtype=np.float64),
                          np.asarray(measured, dtype=np.float64))


def three_way_table(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """三方对照 + 三指标联合裁定（优化相位 vs 迁移整形基线）。"""
    keys = ("ee_roi_frozen_e0", "core_cv", "target_pearson")
    a, b = rows.get("transfer"), rows.get("optimized")
    joint: dict[str, Any] = {"rule": "EE_ROI↑ 且 核心CV↓ 且 目标Pearson↑ 才判 optimized 胜；三指标联合，绝不单看 EE_ROI"}
    if a is None or b is None:
        joint["verdict"] = "missing_comparator"
    else:
        delta = {}
        for k in keys:
            va, vb = a["metrics"].get(k), b["metrics"].get(k)
            delta[k] = (float(vb) - float(va)) if (va is not None and vb is not None) else None
        ee, cv, pear = (delta[k] for k in keys)
        if any(v is None for v in (ee, cv, pear)):
            label = "metric_infeasible"
        elif ee > 0 and cv < 0 and pear > 0:
            label = "optimized_wins_joint"
        elif ee < 0 and cv > 0 and pear < 0:
            label = "transfer_wins_joint"
        else:
            label = "mixed_no_joint_winner"
        joint.update({"verdict": label, "delta_optimized_minus_transfer": delta})
    return {"rows": rows, "joint": joint}


# --------------------------------------------------------------------------- #
# 离线：优化 + 模拟三方对照
# --------------------------------------------------------------------------- #
def command_optimize(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = ("cuda" if args.device == "auto" and __import__("torch").cuda.is_available()
              else ("cpu" if args.device == "auto" else args.device))
    target = load_target(Path(args.target))
    fwd, params, xy = build_forward(Path(args.checkpoint), args.gate_radius, device,
                                    gate_source=args.gate_source)
    grid = int(params.grid_size)
    if tuple(xy.shape[:2]) != tuple(target.shape):
        raise ValueError(f"目标窗 {target.shape} 与相机采样网格 {xy.shape[:2]} 不一致")

    if args.init == "transfer":
        if args.transfer is None:
            raise ValueError("--init transfer 必须给 --transfer <npz|npy>")
        init = load_phase(Path(args.transfer), grid_size=grid)
    else:
        init = np.zeros((grid, grid), dtype=np.float64)
    from ao_shaping.gui.slm.closed_loop_shaping import forward_bias

    bias = forward_bias(fwd, args.exposure_ms)
    opt = optimize_phase(fwd, target, init, steps=args.steps, chunk=args.chunk,
                         lr=args.lr, max_step_rad=args.max_step_rad,
                         phase_rms_cap=args.phase_rms_cap, patience=args.patience,
                         min_delta=args.min_delta, device=device, bias=bias)
    model_phase = opt.pop("phase")
    panel_phase = np.ascontiguousarray(_panel(model_phase))
    plate = gray993(panel_phase)

    phases_dir = out_dir / "phases"
    phases_dir.mkdir(parents=True, exist_ok=True)
    np.savez(phases_dir / "optimized.npz", model_phase=model_phase,
             panel_phase=panel_phase, panel_gray993=plate,
             target=target.astype(np.float32), init_phase=init)
    np.save(phases_dir / "optimized_gray993.npy", plate)
    write_json(out_dir / "optimize_record.json", {
        "task": "target_phase_end2end_20261210",
        "generated_at_utc": utc(), "target_file": str(args.target),
        "target_sha256": sha256_file(Path(args.target)),
        "init": args.init, "transfer_file": str(args.transfer) if args.transfer else None,
        "checkpoint": str(args.checkpoint),
        "gate_source": args.gate_source,
        "gate_radius_px": (None if args.gate_source == "panel" else float(args.gate_radius)),
        "device": device, "exposure_ms": args.exposure_ms, "bias": float(bias),
        "grid_size": grid, "window": list(target.shape),
        "model_phase_sha256": sha256_array(model_phase),
        "panel_phase_sha256": sha256_array(panel_phase),
        "gray993_sha256": sha256_array(plate.astype(np.float64)),
        "gray_encoding": "physical_2pi_993_gray_1064nm",
        "driver_scale_note": "驱动 create_phase_from_array 用配置标度 1023；993 为设备读数口径，二者严格区分",
        **opt,
    })
    write_json(phases_dir / "manifest.json", {
        "files": {
            "optimized.npz": {"sha256": sha256_file(phases_dir / "optimized.npz"),
                              "model_phase_sha256": sha256_array(model_phase),
                              "panel_phase_sha256": sha256_array(panel_phase)},
            "optimized_gray993.npy": {"sha256": sha256_file(phases_dir / "optimized_gray993.npy")},
        },
        "grid_size": grid, "panel": [PANEL_H, PANEL_W],
        "two_pi_gray_1064": TWO_PI_GRAY_1064,
    })

    # 离线模拟三方：0 相位平场 / 迁移整形初值 / 优化相位；冻结分母 = 模拟平场窗能量。
    flat = physical_intensity(fwd, np.zeros((grid, grid)), params)
    transfer = physical_intensity(fwd, init, params)
    optimized = physical_intensity(fwd, model_phase, params)
    e0 = float(flat.sum())
    table = three_way_table({
        label: {"metrics": analyse_window(img, target, e0,
                                          e0_source="model_simulated_flat_window"),
                "model_measured_pearson": None,
                "note": "离线模拟，非实测；模型-实测 Pearson 仅在 acquire/analyse 后可得"}
        for label, img in (("flat_zero", flat), ("transfer", transfer),
                           ("optimized", optimized))
    })
    write_json(out_dir / "offline_analysis.json", {
        "generated_at_utc": utc(), "frozen_e0": e0,
        "frozen_denominator_note": "离线 E(0)=模拟 0 相位采样窗总能量；与机上全帧 E(0) 不作为同一分母",
        "window": list(target.shape), "gate_source": args.gate_source,
        "gate_radius_px": (None if args.gate_source == "panel" else float(args.gate_radius)),
        **table,
    })
    print(json.dumps({
        "out_dir": str(out_dir), "iterations": opt["iterations"],
        "stop_condition": opt["stop_condition"], "best_loss": opt["best_loss"],
        "panel_gray993_sha256": sha256_array(plate.astype(np.float64)),
        "joint_verdict": table["joint"]["verdict"],
    }, ensure_ascii=False))
    return 0


def _panel(grid: np.ndarray) -> np.ndarray:
    from ao_shaping.tools.slm.transfer.capture import to_panel

    return to_panel(np.asarray(grid, dtype=np.float64))


# --------------------------------------------------------------------------- #
# 机上采集（台架释放后；--acquire 走既有设备封装 + 纪律）
# --------------------------------------------------------------------------- #
def command_acquire(args: argparse.Namespace) -> int:
    from contextlib import ExitStack

    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.factory import require_drive_board_entry
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle
    from ao_shaping.tools.slm.transfer.hardware import opened_device

    v = verify()
    run_dir: Path = args.run_dir
    record_path = run_dir / "optimize_record.json"
    if not record_path.exists():
        raise RuntimeError(f"缺少 optimize_record.json，请先跑 optimize: {run_dir}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    target = load_target(Path(record["target_file"]))
    npz = np.load(run_dir / "phases/optimized.npz", allow_pickle=False)
    optimized_phase = np.asarray(npz["panel_phase"], dtype=np.float64)
    transfer_phase = None
    if record.get("init") == "transfer" and record.get("transfer_file"):
        tp = Path(record["transfer_file"])
        if tp.suffix.lower() == ".npz":
            z = np.load(tp, allow_pickle=False)
            tp_rad = (np.asarray(z["panel_phase"], dtype=np.float64)
                      if "panel_phase" in z.files else _panel(np.asarray(z["model_phase"])))
        else:
            arr = np.asarray(np.load(tp, allow_pickle=False), dtype=np.float64)
            tp_rad = _panel(arr) if arr.shape != (PANEL_H, PANEL_W) else arr
        transfer_phase = np.ascontiguousarray(tp_rad)

    out_dir: Path = args.out_dir or (run_dir / "capture")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "task": "target_phase_end2end_20261210/acquire",
        "generated_at_utc": utc(), "run_dir": str(run_dir),
        "exposure": {}, "frozen_denominators": None, "frames": {},
        "probe": None, "drift": None, "device": {}, "timeline": [],
        "capture_complete": False,
    }
    write_json(out_dir / "acquire_manifest.json", manifest)

    # 等待台架空闲（锁 → 进程 → 探针，既有实现）
    verdict = wait_until_idle(
        float(args.wait_until_idle), lock=DeviceLock.default("bench"),
        own_paths=[Path(__file__).resolve()],
        slm_number=int(args.slm_number), cam_id=int(args.cam_id),
        cam_type=str(args.cam_type), exposure_ms=float(args.exposure_ms),
    )
    if not verdict.ok or verdict.lock is None:
        manifest["device_unavailable"] = {"headline": verdict.headline()}
        manifest["finished"] = utc()
        write_json(out_dir / "acquire_manifest.json", manifest)
        write_json(out_dir / "device_release.json", {
            "schema": "device-release/1", "bench_lock": None, "released": None,
            "note": "no lock acquired; device not idle at wait_until_idle",
        })
        raise RuntimeError(f"设备未空闲: {verdict.headline()}")
    lock = verdict.lock
    manifest["timeline"].append({"utc": utc(), "event": "lock_acquired",
                                 "path": str(getattr(lock, "path", ""))})
    write_json(out_dir / "acquire_manifest.json", manifest)

    stack: Any = None
    release_record: dict[str, Any] = {
        "schema": "device-release/1", "bench_lock": str(getattr(lock, "path", "")),
        "acquired_utc": utc(), "released": None,
    }
    try:
        stack = ExitStack()
        cam = stack.enter_context(opened_device(create_camera(
            args.cam_type, args.cam_id, exposure_time_ms=float(args.exposure_ms),
            bit_depth=int(args.bit_depth)), attempts=3, delay_seconds=1.0))
        slm = stack.enter_context(opened_device(Santec(
            slm_number=int(args.slm_number), wavelength=int(args.slm_wavelength),
            video_mode=0), attempts=1))
        manifest["timeline"].append({"utc": utc(), "event": "devices_opened_once"})
        sn = {"slm": v._sn_of(slm), "cam": v._sn_of(cam)}
        manifest["device"]["sn"] = sn
        if sn["slm"] != v.EXPECTED_SLM_SN or sn["cam"] != v.EXPECTED_CAM_SN:
            raise RuntimeError(f"设备序列号确认失败: {sn}")
        require_drive_board_entry(slm)

        settle = float(args.post_acquire_delay_s)
        full_scale = float(2 ** int(args.bit_depth) - 1)
        gray_zero = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)

        # 平场 + 曝光窗口：peak 2000..3600 且饱和=0（既有实现，失败即停手）
        exposure, flat, exposure_diag = v._determine_exposure(cam, slm, args, gray_zero)
        manifest["exposure"] = exposure_diag
        if v._saturation_count(flat, full_scale) != 0:
            raise RuntimeError("平场饱和不为 0，拒绝采集")
        v._save_frame(flat, out_dir, "frames/flat_zero.npy", {
            "role": "flat_zero", "exposure_ms": exposure,
            "saturated": v._saturation_count(flat, full_scale),
        }, manifest)

        fwd, params, xy = build_forward(Path(record["checkpoint"]),
                                        float(record["gate_radius_px"]), "cpu")
        grid = int(params.grid_size)
        e0 = float(np.asarray(flat, dtype=np.float64).sum())
        manifest["frozen_denominators"] = {
            "ee_roi_denominator": e0,
            "source": "measured_flat_zero_full_frame",
            "frozen_at_utc": utc(),
            "note": "全帧 E(0) 冻结于采集开始，逐候选不回退；核心 CV/Pearson 同一 221×221 窗",
        }
        write_json(out_dir / "acquire_manifest.json", manifest)

        labels: list[tuple[str, np.ndarray | None, np.ndarray | None]] = [
            ("transfer", transfer_phase,
             load_phase(Path(record["transfer_file"]), grid_size=grid)
             if (record.get("init") == "transfer" and record.get("transfer_file")) else None),
            ("optimized", optimized_phase,
             np.asarray(npz["model_phase"], dtype=np.float64)),
        ]
        cap_phases = out_dir / "phases"
        cap_phases.mkdir(parents=True, exist_ok=True)
        for label, panel, grid_phase in labels:
            if panel is None:
                continue
            np.save(cap_phases / f"{label}_phase_panel.npy",
                    np.ascontiguousarray(np.asarray(panel, dtype=np.float64)))
            if grid_phase is not None:
                np.save(cap_phases / f"{label}_phase_grid.npy",
                        np.ascontiguousarray(np.asarray(grid_phase, dtype=np.float64)))
            gray = np.ascontiguousarray(plate_for_display(panel, slm))
            slm.display_data(gray)
            time.sleep(settle)
            frame = v._read_frame(cam)
            sat = v._saturation_count(frame, full_scale)
            if sat != 0:
                raise RuntimeError(f"{label} 帧饱和={sat}，拒绝该帧")
            v._save_frame(frame, out_dir, f"frames/{label}.npy", {
                "role": label, "exposure_ms": exposure, "saturated": sat,
                "written_phase_sha256": sha256_array(panel),
                "written_gray_sha256": verify()._sha256_array(gray),
                "phase_panel_file": str(cap_phases / f"{label}_phase_panel.npy"),
                "phase_grid_file": str(cap_phases / f"{label}_phase_grid.npy")
                    if grid_phase is not None else None,
            }, manifest)

        # 回位平场漂移复核（≤1 px）
        slm.display_data(gray_zero)
        time.sleep(settle)
        back = v._read_frame(cam)
        s0, s1 = v._measure_spot(flat), v._measure_spot(back)
        drift = float(np.hypot(s1.centroid_x - s0.centroid_x,
                               s1.centroid_y - s0.centroid_y))
        manifest["drift"] = {"centroid_delta_px": drift, "limit_px": 1.0,
                             "pass": drift <= 1.0}
        if drift > 1.0:
            raise RuntimeError(f"回位平场质心漂移 {drift:.2f} px > 1 px")
        manifest["capture_complete"] = True
        manifest["timeline"].append({"utc": utc(), "event": "capture_complete"})
        write_json(out_dir / "acquire_manifest.json", manifest)
        print(json.dumps({"out_dir": str(out_dir), "capture_complete": True,
                          "exposure_ms": exposure, "drift_px": drift}, ensure_ascii=False))
    finally:
        if stack is not None:
            stack.close()
        lock.release()
        release_record["released"] = utc()
        release_record["note"] = "finally released after acquire/failure"
        write_json(out_dir / "device_release.json", release_record)
        manifest["timeline"].append({"utc": utc(), "event": "lock_released"})
        write_json(out_dir / "acquire_manifest.json", manifest)
    return 0


def plate_for_display(panel_phase: np.ndarray, slm: Any) -> np.ndarray:
    """面板相位 rad → 真正上屏灰度（驱动既有换算），不另造一套物理。"""
    return slm.create_phase_from_array(np.asarray(panel_phase, dtype=np.float64))


# --------------------------------------------------------------------------- #
# 只读分析：从已存帧复算（跨设备可复现）
# --------------------------------------------------------------------------- #
def command_analyse(args: argparse.Namespace) -> int:
    v = verify()
    run_dir: Path = args.run_dir
    mp = run_dir / "acquire_manifest.json"
    if not mp.exists():
        mp = run_dir / "capture_manifest.json"  # 兼容既有 verify 批次
    if not mp.exists():
        raise FileNotFoundError(f"缺少 acquire_manifest.json/capture_manifest.json: {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8-sig"))
    if not manifest.get("capture_complete"):
        raise RuntimeError("采集未完成（capture_complete=false），拒绝分析")
    frozen = manifest.get("frozen_denominators") or {}
    e0 = float(frozen.get("ee_roi_denominator", 0.0))
    if not (math.isfinite(e0) and e0 > 0):
        raise RuntimeError("冻结全帧 E(0) 缺失或非法，禁止回退")
    record_path = run_dir / "optimize_record.json"
    record = (json.loads(record_path.read_text(encoding="utf-8-sig"))
              if record_path.exists() else {})
    target_file = record.get("target_file") or args.target
    if not target_file and args.shape:
        target_file = PHASES_DIR / f"{args.shape}_seed.npz"
    if not target_file:
        raise RuntimeError("缺少目标文件：需 optimize_record.json、--target 或 --shape")
    target = load_target(Path(target_file))
    fwd, params, xy = build_forward(Path(record.get("checkpoint", CHECKPOINT)),
                                    float(record.get("gate_radius_px", PHYSICAL_RADIUS)), "cpu")
    grid = int(params.grid_size)
    opt_npz = run_dir / "phases/optimized.npz"
    cap_phases = run_dir / "capture" / "phases"
    # 优先用 acquire 落盘的**控制网格相位**（模型可直接预测）；面板相位 1200×1920
    # 到 384 网格是损失映射（1920/384=5 但 1200 不整除，to_panel 已裁掉后 144 行），
    # 仅在没有网格相位文件时才回退，并在记录里标出该回退。
    def _grid_of(label: str) -> tuple[np.ndarray | None, str | None]:
        gp = cap_phases / f"{label}_phase_grid.npy"
        if gp.exists():
            return np.asarray(np.load(gp, allow_pickle=False), dtype=np.float64), None
        pp = cap_phases / f"{label}_phase_panel.npy"
        if pp.exists():
            return (panel_phase_to_grid(np.asarray(np.load(pp, allow_pickle=False),
                                                   dtype=np.float64), grid),
                    f"{label} 无网格相位文件，由面板相位逆推（1200 高不整除 5×384，"
                    f"后 144 行相位缺失，模型预测仅供参考）")
        return None, None

    opt_phase, opt_note = _grid_of("optimized")
    if opt_phase is None and opt_npz.exists():
        opt_phase = np.asarray(np.load(opt_npz, allow_pickle=False)["model_phase"],
                               dtype=np.float64)
        opt_note = None
    transfer_phase, transfer_note = _grid_of("transfer")

    # 本脚本采集布局 run_dir/capture/frames/*；兼容既有 verify 批次的平铺帧。
    frames_dir = run_dir / "capture" / "frames"
    if not frames_dir.is_dir():
        frames_dir = run_dir
    candidates = {
        "flat_zero": ("flat_zero.npy", "flat_e0.npy"),
        "transfer": ("transfer.npy", f"{args.shape}_transfer.npy" if args.shape else "transfer.npy"),
        "optimized": ("optimized.npy", f"{args.shape}_inverted.npy" if args.shape else "optimized.npy"),
    }
    rows: dict[str, Any] = {}
    for label, names in candidates.items():
        fp = next((frames_dir / n for n in dict.fromkeys(names) if (frames_dir / n).exists()), None)
        if fp is None:
            continue
        frame = np.asarray(np.load(fp, allow_pickle=False), dtype=np.float64)
        win = np.asarray(v._sample_window(frame, xy), dtype=np.float64)
        if label == "flat_zero":
            model = physical_intensity(fwd, np.zeros((grid, grid)), params)
        elif label == "optimized" and opt_phase is not None:
            model = physical_intensity(fwd, opt_phase, params)
        elif label == "transfer" and transfer_phase is not None:
            model = physical_intensity(fwd, transfer_phase, params)
        else:
            model = None
        notes: list[str] = []
        if label == "optimized" and opt_phase is None:
            notes.append("legacy verify 帧：该批次的 inverted 相位非本脚本 optimized 相位，"
                         "此处仅用于复算分析链路，不作一致性主张")
        if label == "optimized" and opt_note:
            notes.append(opt_note)
        if label == "transfer" and transfer_note:
            notes.append(transfer_note)
        rows[label] = {
            "metrics": analyse_window(win, target, e0,
                                      e0_source=frozen.get("source", "measured_flat_zero_full_frame")),
            "model_measured_pearson": (model_measured_pearson(model, win)
                                       if model is not None else None),
            "frame_sha256": sha256_file(fp),
            "frame_file": str(fp),
            "note": "；".join(notes) if notes else None,
        }
    table = three_way_table(rows)
    write_json(run_dir / "analysis.json", {
        "generated_at_utc": utc(), "frozen_denominators": frozen,
        "window": list(target.shape), **table,
        "boundary": "机上一致性结论仅限本次冻结窗与本次冻结分母；离线优化改善不等于机上提升；不宣称未达成的精度",
    })
    print(json.dumps({"run_dir": str(run_dir),
                      "joint_verdict": table["joint"]["verdict"],
                      "labels": list(rows)}, ensure_ascii=False))
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    o = sub.add_parser("optimize", help="离线目标→相位优化与模拟三方对照（不占设备）")
    o.add_argument("--target", required=True, help="目标掩膜 npy/npz(键 target|mask)/png")
    o.add_argument("--out-dir", type=Path, required=True)
    o.add_argument("--init", choices=("zero", "transfer"), default="zero")
    o.add_argument("--transfer", help="迁移整形相位 npz(model_phase|panel_phase)/npy")
    o.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    o.add_argument("--gate-radius", type=float, default=PHYSICAL_RADIUS)
    o.add_argument("--gate-source", choices=("panel", "radius"), default="panel",
                   help="panel=光瞳半径未裁定，暂不裁切（默认）；radius=施加 --gate-radius 硬边门控")
    o.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    o.add_argument("--steps", type=int, default=240)
    o.add_argument("--chunk", type=int, default=60)
    o.add_argument("--lr", type=float, default=0.02)
    o.add_argument("--max-step-rad", type=float, default=0.35)
    o.add_argument("--phase-rms-cap", type=float, default=1.2)
    o.add_argument("--patience", type=int, default=3)
    o.add_argument("--min-delta", type=float, default=1e-5)
    o.add_argument("--exposure-ms", type=float, default=None)

    a = sub.add_parser("acquire", help="机上采集（台架释放后；走设备封装与纪律）")
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--out-dir", type=Path, default=None)
    a.add_argument("--wait-until-idle", type=float, default=900.0)
    a.add_argument("--post-acquire-delay-s", type=float, default=0.35)
    a.add_argument("--cam-type", default="daheng")
    a.add_argument("--cam-id", type=int, default=0)
    a.add_argument("--bit-depth", type=int, default=12)
    a.add_argument("--slm-number", type=int, default=1)
    a.add_argument("--slm-wavelength", type=int, default=1064)
    a.add_argument("--exposure-ms", type=float, default=0.12)
    a.add_argument("--exposure-dark", type=float, default=0.01)
    a.add_argument("--settle-s", type=float, default=0.35)
    a.add_argument("--probe-amplitude", type=float, default=1.0)
    a.add_argument("--probe-radius", type=int, default=240)
    a.add_argument("--lock-timeout", type=float, default=600.0)

    for name, help_text in (("analyse", "只从已存帧复算三指标与联合裁定"),
                            ("analyze-only", "analyse 的别名（从已存帧复算，不碰设备）")):
        an = sub.add_parser(name, help=help_text)
        an.add_argument("--run-dir", type=Path, required=True)
        an.add_argument("--target", help="缺 optimize_record.json 时指定目标掩膜")
        an.add_argument("--shape", help="既有 verify 批次平铺帧的形状前缀（如 cross）")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "optimize":
        return command_optimize(args)
    if args.command == "acquire":
        return command_acquire(args)
    if args.command in ("analyse", "analyze-only"):
        return command_analyse(args)
    raise RuntimeError(f"未知命令 {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
