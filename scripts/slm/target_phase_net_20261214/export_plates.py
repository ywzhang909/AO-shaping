"""现场 CITL 观测 → 网络相位盘（net / net_tto），几何与 transfer final 盘完全一致。

本脚本只做**导出**：复用 ``core`` / ``data`` / ``calibrate`` / ``evaluate`` 的冻结前向与
算法，不新增第二套 FFT，不修改 ``core`` / ``model`` / ``calibrate`` / ``evaluate``。
面板展开沿用 transfer 的 :func:`ao_shaping.tools.slm.transfer.capture.to_panel`
（控制网格 ``grid×grid`` → ``1200×1920``），灰度沿用 ``gray993``（``2π → 993``）。

现场输入（一对）：探测相位 ``probe`` 与其 1 帧 CCD 观测 ``frame``：

* ``probe`` = :func:`core.probe_phase` (``240×240``，确定性低阶 Zernike 混合；
  不是任何目标形状，故不触碰留出定义)；
* ``frame`` = 全帧 CCD ``1944×2592``（或已采样好的 ``192×192`` 窗口）；
* ``exposure_ms`` 固定（本轮 ``0.034``），不参与拟合，也不对相位做曝光缩放。

也接受预拟合 nuisance JSON（``--nuisance``），此时跳过现场拟合。没有现场观测又未显式
``--synthetic`` 时**拒绝**导出，避免拿旧/伪造观测冒充现场 CITL。

输出到**新目录**（拒绝覆盖）：每形状 ``net`` / ``net_tto`` 的
``<shape>/<method>_model_phase.npy``（``g×g`` float64 弧度）、
``<shape>/<method>_phase_rad.npy``（``1200×1920`` float64 弧度）、
``<shape>/<method>_gray993.npy``（``1200×1920`` uint16），外加 ``probe_plate/`` 与
``manifest.json``（``files`` / ``meta`` / ``per_shape``；每条记录含 sha256、shape、dtype，
不内嵌原始字节）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from ao_shaping.tools.slm.transfer.capture import to_panel
from target_phase_net_20261214 import calibrate, core, data
from target_phase_net_20261214 import evaluate
from target_phase_net_20261214.model import PhaseGenerator
from target_phase_net_20261214.train import signal_zero

#: 2π 对应的 SLM 灰度（与 transfer final 盘一致）。
GRAY_FOR_2PI = 993.0
#: 默认现场 CITL 观测曝光（ms，固定；相位与曝光无关）。
DEFAULT_EXPOSURE_MS = 0.034
#: 默认输出根目录（新目录；probe 落在其 ``probe_plate/`` 子目录）。
DEFAULT_OUT_DIR = "data/debug/target_phase_net_machine_20261214"
#: 默认 r3 生成器检查点。
DEFAULT_CHECKPOINT = "data/debug/target_phase_net_20261214/r3/generator.pt"

_PATH = Path
_ROOT = _PATH(__file__).resolve().parents[3]


# --------------------------------------------------------------------------- 编码
def gray993(phase: np.ndarray) -> np.ndarray:
    """弧度 → 993 灰度：先按 ``2π`` 包裹再量化（负相位/多周相位同物理编码）。

    与 ``scripts/slm/target_phase_predict_20261211.gray993`` 逐位一致（已用 cross/star
    参考盘字节哈希复核）。
    """
    wrapped = np.remainder(np.asarray(phase, dtype=np.float64), 2 * np.pi)
    return np.rint(wrapped * (GRAY_FOR_2PI / (2 * np.pi))).astype(np.uint16)


def panel_grid_ok(grid: int) -> bool:
    """控制网格能否用 :func:`to_panel` 平铺 ``1200×1920`` 物理面板。"""
    if grid <= 0 or 1920 % int(grid):
        return False
    return 1200 % (1920 // int(grid)) == 0


def panel_phase(model_phase: np.ndarray) -> np.ndarray:
    """``grid×grid`` 模型相位 → ``1200×1920`` 面板弧度（float64，C 序）。"""
    arr = np.asarray(model_phase, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"模型相位必须是方阵，得到 {arr.shape}")
    grid = int(arr.shape[0])
    if not panel_grid_ok(grid):
        raise ValueError(f"控制网格 {grid} 无法平铺 1200×1920 面板（to_panel 约束）")
    if not np.isfinite(arr).all():
        raise ValueError("模型相位含非有限值")
    panel = np.ascontiguousarray(to_panel(arr), dtype=np.float64)
    if panel.shape != core.PANEL_SHAPE:
        raise ValueError(f"面板展开得到 {panel.shape}，应为 {core.PANEL_SHAPE}")
    return panel


# --------------------------------------------------------------------------- 记录
def file_record(path: Path) -> dict[str, Any]:
    """文件字节哈希 + 数组几何 + dtype（不内嵌 bytes）。"""
    path = _PATH(path)
    array = np.load(path, allow_pickle=False)
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "shape": [int(v) for v in array.shape],
        "dtype": str(array.dtype),
    }


def sha_record(path: Path) -> dict[str, Any]:
    """非数组文件（JSON 等）的字节哈希记录（不含 shape/dtype）。"""
    path = _PATH(path)
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def nuisance_record(nu: core.Nuisance) -> dict[str, Any]:
    """``core.Nuisance`` → JSON 可序列化字段（二元组转列表）。"""
    rec = dict(nu.__dict__)
    rec["zero_xy_offset"] = [float(v) for v in rec["zero_xy_offset"]]
    return rec


def _nuisance_from_mapping(rec: dict[str, Any]) -> core.Nuisance:
    """从 JSON 字段还原 ``core.Nuisance``（容忍缺省字段）。"""
    known = set(core.NUISANCE_FIELDS)
    fields = {k: v for k, v in rec.items() if k in known}
    if "zero_xy_offset" in fields:
        fields["zero_xy_offset"] = tuple(float(v) for v in fields["zero_xy_offset"])
    return core.Nuisance(**fields)  # type: ignore[arg-type]


def load_nuisance_json(path: Path) -> tuple[core.Nuisance, dict[str, Any]]:
    """读预拟合 nuisance JSON（接受嵌套 ``nuisance`` 或顶层字段）。"""
    raw = json.loads(_PATH(path).read_text(encoding="utf-8"))
    rec = raw.get("nuisance", raw)
    return _nuisance_from_mapping(rec), raw


def _require_absent(paths: list[Path], force: bool) -> None:
    """新目录纪律：目标文件已存在则拒绝（``--force`` 除外）。"""
    existing = [str(p) for p in paths if _PATH(p).exists()]
    if existing and not force:
        raise FileExistsError(
            "拒绝覆盖已存在文件（新目录纪律；如确定要覆盖请加 --force）:\n  "
            + "\n  ".join(existing)
        )


def _write_npy(path: Path, array: np.ndarray) -> None:
    path = _PATH(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ascontiguousarray(array))


def _write_plate(
    dest: Path, prefix: str | None, model_phase: np.ndarray, *, force: bool = False
) -> dict[str, Any]:
    """写一组盘：``<prefix>_model_phase/_phase_rad/_gray993``。"""
    dest = _PATH(dest)
    p = f"{prefix}_" if prefix else ""
    names = [f"{p}model_phase.npy", f"{p}phase_rad.npy", f"{p}gray993.npy"]
    _require_absent([dest / n for n in names], force)
    model = np.asarray(model_phase, dtype=np.float64)
    panel = panel_phase(model)
    gray = gray993(panel)
    _write_npy(dest / names[0], model)
    _write_npy(dest / names[1], panel)
    _write_npy(dest / names[2], gray)
    return {
        "model_phase": file_record(dest / names[0]),
        "phase_rad": file_record(dest / names[1]),
        "gray993": file_record(dest / names[2]),
    }


# --------------------------------------------------------------------------- 观测
@dataclass(frozen=True)
class Observation:
    """现场（或显式合成）CITL 观测对。"""

    frame: np.ndarray  # (camera_grid, camera_grid) 计数
    probe: np.ndarray  # (grid, grid) 弧度
    exposure_ms: float
    source: dict[str, Any]


def sample_window(frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """按 ``camera_window`` 坐标（CCD xy）对全帧双线性重采样成相机窗。"""
    from scipy.ndimage import map_coordinates  # 局部导入，probe-only 不依赖 scipy

    full = np.asarray(frame, dtype=np.float64)
    if xy.shape[-1] != 2:
        raise ValueError(f"camera_xy 末维应为 2，得到 {xy.shape}")
    rows = xy[..., 1]
    cols = xy[..., 0]
    return map_coordinates(full, [rows, cols], order=1, mode="nearest").astype(
        np.float64
    )


def load_observation(
    path: Path,
    *,
    grid: int,
    camera_grid: int,
    centre: tuple[float, float],
    span: float,
    default_exposure: float,
) -> Observation:
    """读现场观测。接受 ``.npy``（单帧）或 ``.npz``（frame/probe/exposure_ms/camera_xy）。

    帧形状：
    * ``(camera_grid, camera_grid)`` —— 已采样好的相机窗，直接使用；
    * ``(1944, 2592)`` —— 全帧 CCD，按 ``core.camera_window`` 重采样；
    * 其他形状但带 ``camera_xy`` —— 按其坐标重采样。
    """
    path = _PATH(path)
    if not path.is_file():
        raise FileNotFoundError(f"观测文件不存在: {path}")
    payload: dict[str, Any]
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as npz:
            payload = {k: np.asarray(npz[k]) for k in npz.files}
    else:
        payload = {"frame": np.load(path, allow_pickle=False)}

    if "frame" in payload:
        frame = payload["frame"]
    elif "observation" in payload:
        frame = payload["observation"]
    else:
        raise ValueError(f"{path} 缺少 frame/observation 数组")
    frame = np.asarray(frame, dtype=np.float64)
    if frame.ndim != 2 or not np.isfinite(frame).all() or frame.min() < 0:
        raise ValueError(f"观测帧须为有限非负二维数组，得到 {frame.shape}")

    if "probe" in payload:
        probe = np.asarray(payload["probe"], dtype=np.float64)
        if probe.shape != (int(grid), int(grid)):
            raise ValueError(f"probe 形状 {probe.shape}，应为 {(grid, grid)}")
    else:
        probe = (
            core.probe_phase(int(grid), device="cpu")
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    npz_exposure = float(payload["exposure_ms"]) if "exposure_ms" in payload else None
    if "camera_xy" in payload:
        xy = np.asarray(payload["camera_xy"], dtype=np.float64)
    else:
        xy = core.camera_window(centre=centre, span_px=span, grid=int(camera_grid))

    if frame.shape == (int(camera_grid), int(camera_grid)):
        window = frame
        sampling = "identity_window"
    elif frame.shape == tuple(core.CCD_SHAPE):
        window = sample_window(frame, xy)
        sampling = "full_ccd_sampled"
    elif "camera_xy" in payload:
        window = sample_window(frame, xy)
        sampling = "custom_camera_xy"
    else:
        raise ValueError(
            f"观测帧形状 {frame.shape} 既不是相机窗 {(camera_grid, camera_grid)} "
            f"也不是全帧 {core.CCD_SHAPE}；自定义窗请提供 camera_xy"
        )

    if window.shape != (int(camera_grid), int(camera_grid)):
        raise ValueError(
            f"采样后得到 {window.shape}，应为 {(camera_grid, camera_grid)}"
        )

    exposure = default_exposure if npz_exposure is None else float(npz_exposure)
    if npz_exposure is not None and abs(npz_exposure - default_exposure) > 1e-9:
        logger.warning(
            "观测 npz 的 exposure_ms={} 覆盖期望 {}（相位与曝光无关，但拟合固定此值）",
            npz_exposure,
            default_exposure,
        )
    source = {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "frame_shape": [int(v) for v in frame.shape],
        "sampling": sampling,
        "exposure_ms": exposure,
    }
    return Observation(frame=window, probe=probe, exposure_ms=exposure, source=source)


def load_target_override(
    path: Path, *, camera_grid: int, centre: tuple[float, float], span: float
) -> np.ndarray:
    """读目标掩膜覆盖并重采样到相机窗 ``camera_grid×camera_grid``。

    接受：全帧 CCD ``1944×2592``（按 ``camera_window`` 采样）；同一物理窗的
    任意方形栅格（如 401×401 step2，按面积平均重采样到 ``camera_grid``）；
    已是 ``camera_grid×camera_grid`` 则原样返回。仅为让网络条件通道可选地吃
    评分用的 401 目标（定义与 ``target_at`` 同一，本函数只改栅格化），不改 core。
    """
    import torch.nn.functional as F

    arr = np.asarray(np.load(_PATH(path), allow_pickle=False), dtype=np.float64)
    if arr.ndim != 2 or not np.isfinite(arr).all() or arr.min() < 0:
        raise ValueError(f"目标覆盖须为有限非负二维数组，得到 {arr.shape}")
    if arr.shape == (int(camera_grid), int(camera_grid)):
        return arr
    if arr.shape == tuple(core.CCD_SHAPE):
        xy = core.camera_window(centre=centre, span_px=span, grid=int(camera_grid))
        return sample_window(arr, xy)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"目标覆盖须为方阵或全帧，得到 {arr.shape}")
    t = torch.as_tensor(arr, dtype=torch.float32)[None, None]
    return F.adaptive_avg_pool2d(t, int(camera_grid))[0, 0].numpy().astype(np.float64)


# --------------------------------------------------------------------------- 探针盘
def export_probe(probe_dir: Path, *, grid: int, force: bool = False) -> dict[str, Any]:
    """写确定性探针盘（无需检查点/设备）。返回其 manifest。"""
    probe_dir = _PATH(probe_dir)
    if not panel_grid_ok(int(grid)):
        raise ValueError(f"控制网格 {grid} 无法平铺 1200×1920 面板")
    model = (
        core.probe_phase(int(grid), device="cpu")
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    targets = [
        probe_dir / "model_phase.npy",
        probe_dir / "phase_rad.npy",
        probe_dir / "gray993.npy",
        probe_dir / "manifest.json",
    ]
    _require_absent(targets, force)
    records = _write_plate(probe_dir, None, model, force=force)
    manifest = {
        "files": {
            "model_phase.npy": records["model_phase"],
            "phase_rad.npy": records["phase_rad"],
            "gray993.npy": records["gray993"],
        },
        "meta": {
            "kind": "probe_plate",
            "grid": int(grid),
            "panel_shape": [int(v) for v in core.PANEL_SHAPE],
            "probe_source": "core.probe_phase(grid)",
            "gray_for_2pi": GRAY_FOR_2PI,
            "wrap": "mod 2*pi",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "deterministic probe; no checkpoint/device used",
        },
        "per_shape": {},
    }
    _write_json(probe_dir / "manifest.json", manifest)
    return manifest


# --------------------------------------------------------------------------- 全量导出
def _load_generator(path: Path, device: str) -> tuple[PhaseGenerator, dict[str, Any]]:
    return evaluate.load_generator(_PATH(path), device=device)


def _resolve_observation(
    args: argparse.Namespace,
    *,
    grid: int,
    camera_grid: int,
    centre: tuple[float, float],
    span: float,
    forward,
    params,
) -> Observation:
    if args.nuisance:
        raise ValueError("内部：--nuisance 分支不应走到观测加载")
    if args.observation:
        return load_observation(
            _PATH(args.observation),
            grid=grid,
            camera_grid=camera_grid,
            centre=centre,
            span=span,
            default_exposure=float(args.exposure_ms),
        )
    if not args.synthetic:
        raise ValueError(
            "缺少现场观测：请给 --observation（现场 phase/frame npz）或 --nuisance（预拟合 JSON）。"
            "拒绝用旧/伪造观测冒充现场 CITL；离线自检请显式 --synthetic。"
        )
    rng = np.random.default_rng(int(args.seed))
    truth = core.sample_nuisance(rng, exposure_ms=float(args.exposure_ms))
    frame, probe = core.observe(
        forward, truth, params=params, grid=int(grid), noise_counts=3.0, rng=rng
    )
    return Observation(
        frame=np.asarray(frame, dtype=np.float64),
        probe=np.asarray(probe, dtype=np.float64),
        exposure_ms=float(args.exposure_ms),
        source={
            "path": None,
            "sha256": None,
            "sampling": "synthetic",
            "exposure_ms": float(args.exposure_ms),
            "frame_shape": [int(v) for v in np.shape(frame)],
        },
    )


def export_run(args: argparse.Namespace) -> int:
    out_dir = _PATH(args.out_dir)
    checkpoint = (
        _PATH(args.checkpoint)
        if _PATH(args.checkpoint).is_absolute()
        else _ROOT / args.checkpoint
    )
    if not checkpoint.is_file():
        raise FileNotFoundError(f"检查点不存在: {checkpoint}")

    generator, blob = _load_generator(checkpoint, device=args.device)
    grid = int(blob["grid"])
    camera_grid = int(blob["camera_grid"])
    if args.grid is not None and int(args.grid) != grid:
        raise ValueError(f"--grid={args.grid} 与检查点 grid={grid} 不一致")
    if args.camera_grid is not None and int(args.camera_grid) != camera_grid:
        raise ValueError(
            f"--camera-grid={args.camera_grid} 与检查点 camera_grid={camera_grid} 不一致"
        )
    if not panel_grid_ok(grid):
        raise ValueError(f"检查点 grid={grid} 无法平铺 1200×1920 面板")

    centre = (float(args.centre[0]), float(args.centre[1]))
    span = float(args.span)
    params = core.load_base_parameters()
    xy = core.camera_window(centre=centre, span_px=span, grid=camera_grid)
    forward = core.build_forward(params, xy, device=args.device)

    # 1) 现场观测 / 预拟合 nuisance
    fit_record: dict[str, Any] | None = None
    if args.nuisance:
        nuisance, raw = load_nuisance_json(_PATH(args.nuisance))
        exposure_ms = float(raw.get("exposure_ms", args.exposure_ms))
        source = {"path": str(_PATH(args.nuisance).resolve()), "kind": "prefit"}
        obs = None
    else:
        obs = _resolve_observation(
            args,
            grid=grid,
            camera_grid=camera_grid,
            centre=centre,
            span=span,
            forward=forward,
            params=params,
        )
        exposure_ms = float(obs.exposure_ms)
        source = obs.source
        fit = calibrate.fit_nuisance(
            obs.frame,
            obs.probe,
            forward=forward,
            params=params,
            grid=grid,
            exposure_ms=exposure_ms,
            steps=int(args.calib_steps),
            device=args.device,
        )
        nuisance = fit["nuisance"]
        fit_record = {
            "loss_start": fit["loss_start"],
            "loss_end": fit["loss_end"],
            "history": list(fit["history"]),
            "steps": int(args.calib_steps),
        }

    if float(nuisance.relative_gain) <= 0 or not np.isfinite(
        float(nuisance.relative_gain)
    ):
        raise ValueError("拟合得到非正/非有限增益，停止导出")

    shapes = [s.strip() for s in str(args.shapes).split(",") if s.strip()]
    probe = (
        np.asarray(obs.probe, dtype=np.float64)
        if obs is not None
        else core.probe_phase(grid, device="cpu").detach().cpu().numpy()
    )
    signal0 = signal_zero(forward, params, grid=grid, exposure_ms=exposure_ms)
    target_overrides: dict[str, str] = {}
    for spec in args.target or []:
        shape_name, _, target_path = spec.partition("=")
        shape_name, target_path = shape_name.strip(), target_path.strip()
        if not shape_name or not target_path:
            raise ValueError(f"--target 需为 shape=path，得到 {spec!r}")
        target_overrides[shape_name] = target_path

    # 2) 探针盘（同一次运行的一部分，确定性）
    probe_dir = out_dir / "probe_plate"
    probe_manifest = export_probe(probe_dir, grid=grid, force=bool(args.force))

    # 3) 每形状 net / net_tto
    per_shape: dict[str, Any] = {}
    for shape in shapes:
        batch = data.build_batch(
            shape,
            nuisance,
            grid=grid,
            camera_grid=camera_grid,
            centre=centre,
            side=float(args.side),
            probe=probe,
            observation=(obs.frame if obs is not None else None),
            forward=forward,
            params=params,
        )
        if shape in target_overrides:
            tc = torch.as_tensor(
                load_target_override(
                    _PATH(target_overrides[shape]),
                    camera_grid=camera_grid,
                    centre=centre,
                    span=span,
                ),
                dtype=torch.float32,
                device=batch.target_camera.device,
            )
            batch = replace(
                batch, target_camera=tc, target_control=data.resample(tc, grid)
            )
        condition = data.condition_stack(batch).to(args.device)
        target = batch.target_camera.to(args.device)
        with torch.no_grad():
            net_phase = generator(condition).detach()
        net_tto_phase = evaluate.optimise_phase(
            net_phase,
            nuisance,
            forward=forward,
            params=params,
            target=target,
            grid=grid,
            steps=int(args.tto_steps),
            lr=float(args.tto_lr),
            sig0=signal0,
        )
        shape_dir = out_dir / shape
        per_shape[shape] = {
            "net": _write_plate(
                shape_dir,
                "net",
                net_phase.detach().cpu().numpy(),
                force=bool(args.force),
            ),
            "net_tto": _write_plate(
                shape_dir,
                "net_tto",
                net_tto_phase.detach().cpu().numpy(),
                force=bool(args.force),
            ),
        }
        logger.info("导出 {}: net / net_tto（{} 步）完成", shape, int(args.tto_steps))

    # 4) nuisance 记录
    nuisance_fit = {
        "nuisance": nuisance_record(nuisance),
        "exposure_ms": exposure_ms,
        "source": source,
        "fit": fit_record,
    }
    nuisance_path = out_dir / "nuisance_fit.json"
    _require_absent([nuisance_path], bool(args.force))
    _write_json(nuisance_path, nuisance_fit)

    # 5) manifest
    files: dict[str, Any] = {
        f"probe_plate/{k}": v for k, v in probe_manifest["files"].items()
    }
    for shape, methods in per_shape.items():
        for method, recs in methods.items():
            for kind, rec in recs.items():
                files[f"{shape}/{method}_{kind}.npy"] = rec
    files["nuisance_fit.json"] = sha_record(nuisance_path)

    manifest = {
        "files": files,
        "meta": {
            "kind": "net_plates",
            "checkpoint": {
                "path": str(checkpoint.resolve()),
                "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "grid": grid,
                "camera_grid": camera_grid,
                "features": [int(v) for v in blob["features"]],
                "trained_exposure_ms": float(blob.get("exposure_ms", 0.0)),
                "saved_step": int(blob.get("saved_step", 0)),
            },
            "geometry": {
                "coordinate_system": "CCD_xy_not_SLM_xy",
                "target_centre_xy": [centre[0], centre[1]],
                "target_side_px": float(args.side),
                "window_span_px": span,
                "camera_grid": camera_grid,
                "control_grid": grid,
                "panel_shape": [int(v) for v in core.PANEL_SHAPE],
                "ccd_shape_hw": [int(v) for v in core.CCD_SHAPE],
            },
            "observation": source,
            "nuisance": nuisance_record(nuisance),
            "target_overrides": {s: sha_record(p) for s, p in target_overrides.items()},
            "steps": {
                "calib": int(args.calib_steps),
                "tto": int(args.tto_steps),
                "tto_lr": float(args.tto_lr),
            },
            "encoding": {
                "gray_for_2pi": GRAY_FOR_2PI,
                "wrap": "mod 2*pi",
                "panel_expand": "ao_shaping.tools.slm.transfer.capture.to_panel",
            },
            "mode": "synthetic_selfcheck" if args.synthetic else "machine",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "per_shape": per_shape,
    }
    manifest_path = out_dir / "manifest.json"
    _require_absent([manifest_path], bool(args.force))
    _write_json(manifest_path, manifest)
    logger.info("导出完成: {}", out_dir)
    return 0


# --------------------------------------------------------------------------- IO
def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path = _PATH(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)


# --------------------------------------------------------------------------- CLI
def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="现场 CITL 观测 → 网络相位盘（net 零样本 / net_tto 单样本 450 步）"
    )
    p.add_argument(
        "--export-probe-only",
        action="store_true",
        help="只导出确定性探针盘（无需检查点/观测），写到 --out-dir 本身",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help="网络生成器检查点（r3 generator.pt）",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help="输出目录（新目录；probe 在 <out>/probe_plate）",
    )
    p.add_argument(
        "--observation",
        type=str,
        default=None,
        help="现场观测 .npz/.npy（frame[/probe/exposure_ms/camera_xy]）",
    )
    p.add_argument(
        "--nuisance",
        type=str,
        default=None,
        help="预拟合 nuisance JSON（跳过现场拟合）",
    )
    p.add_argument(
        "--exposure-ms",
        type=float,
        default=DEFAULT_EXPOSURE_MS,
        help="现场 CITL 固定曝光（相位与曝光无关；默认 0.034）",
    )
    p.add_argument(
        "--shapes",
        type=str,
        default="cross,star,triangle",
        help="逗号分隔的目标形状（默认留出集）",
    )
    p.add_argument(
        "--target",
        action="append",
        default=None,
        metavar="SHAPE=PATH",
        help="目标掩膜覆盖（可重复）。用评分用的 401 目标等，按面积重采样到相机窗；"
        "定义与 core 的 target_at 相同，只改栅格化，不改 core",
    )
    p.add_argument("--grid", type=int, default=None, help="控制网格（默认取检查点）")
    p.add_argument(
        "--camera-grid", type=int, default=None, help="相机窗采样数（默认取检查点）"
    )
    p.add_argument(
        "--centre",
        type=float,
        nargs=2,
        default=list(core.TARGET_CENTRE),
        metavar=("X", "Y"),
        help="目标中心 CCD xy",
    )
    p.add_argument(
        "--side", type=float, default=core.TARGET_SIDE_PX, help="目标边长 CCD px"
    )
    p.add_argument(
        "--span", type=float, default=core.WINDOW_SPAN_PX, help="相机窗跨度 CCD px"
    )
    p.add_argument("--tto-steps", type=int, default=450, help="net_tto 迁移步数")
    p.add_argument("--tto-lr", type=float, default=0.08, help="net_tto Adam 学习率")
    p.add_argument(
        "--calib-steps", type=int, default=400, help="CITL nuisance 拟合步数"
    )
    p.add_argument("--device", type=str, default="cuda", help="cuda / cpu")
    p.add_argument("--seed", type=int, default=20261214, help="--synthetic 自检种子")
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="离线自检：用虚拟台架合成观测（显式标记，绝不冒充现场）",
    )
    p.add_argument("--force", action="store_true", help="允许覆盖已存在文件")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.export_probe_only:
            grid = int(args.grid if args.grid is not None else 240)
            manifest = export_probe(
                _PATH(args.out_dir), grid=grid, force=bool(args.force)
            )
            logger.info(
                "探针盘: {}（gray993 sha256={}）",
                _PATH(args.out_dir),
                manifest["files"]["gray993.npy"]["sha256"],
            )
            return 0
        return export_run(args)
    except (FileNotFoundError, ValueError, FileExistsError) as exc:
        logger.error("{}", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
