"""v4 net_tto 逐迭代离线回放（纯模型预测，不接触任何设备）。

用途：为 v4 机上对比补一份**明确标注为模型预测**的 net_tto 逐迭代 GIF。
本脚本不修改 ``core`` / ``model`` / ``calibrate`` / ``evaluate``，也不改
``network_plates_v4`` 既有产物；按与 :mod:`export_plates` 完全相同的口径重建
条件通道与目标，再逐迭代重放 :func:`evaluate.optimise_phase` 的 Adam 循环
（同 ``steps`` / ``lr`` / 损失定义），记录每步可微指标，并按 ``--record-every``
保存相位快照，用冻结前向渲染预测远场生成 GIF。

输出目录默认 ``comparison_v4/net_tto_replay/``（新目录，拒绝覆盖既有文件）：

* ``phase_frames_<shape>.npz`` —— ``phase`` ``(M, grid, grid)`` float32 快照与
  ``frame_index`` ``(M,)`` int64；
* ``metrics_<shape>.json`` —— 快照帧对应的模型空间可微指标（EE/CV/Pearson/l1/loss），
  口径为训练/优化损失（``train.differentiable_metrics``），**不是**机上裁定口径；
* ``final_phase_<shape>.npy`` —— 末步模型相位（float64）；
* ``gifs/net_tto_<shape>_iterations.gif`` —— 每帧含预测远场、目标轮廓与零级圆、
  控制相位面板与指标；页眉写明 ``offline model-predicted (not measured)``；
* ``manifest.json`` —— 输入哈希、配置、复现校验（与 v4 导出盘
  ``net_tto_model_phase.npy`` 的最大绝对差 / RMS）与产物哈希。

复现校验：若 ``network_plates_v4/<shape>/net_tto_model_phase.npy`` 存在，逐点比较
末步相位，结果写入 manifest。GPU 上数百步 Adam 存在浮点级非确定性（无法逐位相等，
个别像素 max_abs_diff 可波动），默认以 ``rms_diff <= 0.01 rad`` 且
``max_abs_diff <= 0.5 rad`` 作数值一致容差（可用 ``--repro-max-abs-tol-rad`` /
``--repro-rms-tol-rad`` 调整）；超限时 stdout 打印 ``WARN``，且 manifest 中
``within_tolerance`` 为 false。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from target_phase_net_20261214 import core, data, evaluate
from target_phase_net_20261214.export_plates import (
    GRAY_FOR_2PI,
    load_nuisance_json,
    load_observation,
    load_target_override,
    panel_phase,
)
from target_phase_net_20261214.train import (
    differentiable_metrics,
    flat_signal,
    loss_from,
    masks_from_target,
    signal_zero,
)

# --------------------------------------------------------------------------- 几何（与 v4 冻结配置一致）
TARGET_CENTRE = (1654.8, 1107.1)
TARGET_SIDE_PX = 600.0
WINDOW_SPAN_PX = 800.0
ZERO_CENTRE_XY = (1234.0, 1106.0)
ZERO_RADIUS_PX = 40.0
#: 远场显示额外暗底扣除（计数）；模型渲染的台基另按冻结参数计算扣除。
DARK = 0.0

#: GIF 版面
FAR_W = 420
FAR_H = 420
PHASE_W = 280
PHASE_H = 448  # 1200×1920 面板按 5:8 比例缩放
CANVAS_W = 15 + FAR_W + 25 + PHASE_W + 15
CANVAS_H = 64 + PHASE_H + 58


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    arr = np.load(path, allow_pickle=False)
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "shape": [int(v) for v in arr.shape],
        "dtype": str(arr.dtype),
    }


def _npz_record(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as npz:
        entries = {
            key: {"shape": [int(v) for v in npz[key].shape], "dtype": str(npz[key].dtype)}
            for key in npz.files
        }
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "arrays": entries,
    }


def _require_absent(paths: list[Path], force: bool) -> None:
    existing = [str(p) for p in paths if p.exists()]
    if existing and not force:
        raise FileExistsError(
            "拒绝覆盖已存在文件（新目录纪律；确定要覆盖请加 --force）:\n  "
            + "\n  ".join(existing)
        )


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


# --------------------------------------------------------------------------- 上下文
def _build_context(
    checkpoint: Path,
    nuisance_path: Path,
    observation_path: Path | None,
    target_dir: Path,
    *,
    device: str,
) -> dict[str, Any]:
    """加载生成器、冻结前向与 v4 输入，返回回放上下文。"""
    generator, blob = evaluate.load_generator(checkpoint, device=device)
    grid = int(blob["grid"])
    camera_grid = int(blob["camera_grid"])

    params = core.load_base_parameters()
    xy = core.camera_window(centre=TARGET_CENTRE, span_px=WINDOW_SPAN_PX, grid=camera_grid)
    forward = core.build_forward(params, xy, device=device)

    nuisance, raw = load_nuisance_json(nuisance_path)
    exposure_ms = float(raw.get("exposure_ms", nuisance.exposure_ms))
    obs = None
    if observation_path is not None:
        obs = load_observation(
            observation_path,
            grid=grid,
            camera_grid=camera_grid,
            centre=TARGET_CENTRE,
            span=WINDOW_SPAN_PX,
            default_exposure=exposure_ms,
        )
        if abs(float(obs.exposure_ms) - exposure_ms) > 1e-9:
            raise ValueError(
                f"观测曝光 {obs.exposure_ms} ms 与 nuisance {exposure_ms} ms 不一致"
            )
        probe = np.asarray(obs.probe, dtype=np.float64)
        observation_frame = obs.frame
    else:
        probe = core.probe_phase(grid, device="cpu").detach().cpu().numpy()
        observation_frame = None
    signal0 = signal_zero(forward, params, grid=grid, exposure_ms=exposure_ms)
    # 与 core.render 的常数项一致：bg + bias + 台基，显示前扣除以留出光信号对比。
    bias = float(getattr(params, "bias_counts", 0.0)) / max(exposure_ms, 1e-6)
    background_floor = float(params.background) + bias + float(nuisance.pedestal)

    return {
        "generator": generator,
        "forward": forward,
        "params": params,
        "nuisance": nuisance,
        "probe": probe,
        "observation_frame": observation_frame,
        "signal0": signal0,
        "grid": grid,
        "camera_grid": camera_grid,
        "target_dir": target_dir,
        "device": device,
        "exposure_ms": exposure_ms,
        "background_floor": background_floor,
        "checkpoint": checkpoint,
        "nuisance_path": nuisance_path,
        "observation_path": observation_path,
        "observation_source": None if obs is None else obs.source,
    }


def _shape_inputs(ctx: dict[str, Any], shape: str) -> tuple[torch.Tensor, torch.Tensor]:
    """按 export_run 口径装配条件通道与目标栅格。"""
    target_path = ctx["target_dir"] / f"target_{shape}.npy"
    if not target_path.is_file():
        raise FileNotFoundError(f"目标覆盖不存在: {target_path}")
    batch = data.build_batch(
        shape,
        ctx["nuisance"],
        grid=ctx["grid"],
        camera_grid=ctx["camera_grid"],
        centre=TARGET_CENTRE,
        side=TARGET_SIDE_PX,
        probe=ctx["probe"],
        observation=ctx["observation_frame"],
        forward=ctx["forward"],
        params=ctx["params"],
    )
    tc = torch.as_tensor(
        load_target_override(
            target_path,
            camera_grid=ctx["camera_grid"],
            centre=TARGET_CENTRE,
            span=WINDOW_SPAN_PX,
        ),
        dtype=torch.float32,
        device=batch.target_camera.device,
    )
    batch = replace(batch, target_camera=tc, target_control=data.resample(tc, ctx["grid"]))
    condition = data.condition_stack(batch).to(ctx["device"])
    return condition, batch.target_camera.to(ctx["device"])


def _render(ctx: dict[str, Any], phase: torch.Tensor) -> torch.Tensor:
    return core.render(
        ctx["forward"], phase, ctx["nuisance"],
        params=ctx["params"], grid=ctx["grid"],
    )


# --------------------------------------------------------------------------- 回放
def _replay_shape(
    ctx: dict[str, Any],
    shape: str,
    *,
    steps: int,
    lr: float,
    record_every: int,
    out_dir: Path,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """逐迭代重放 net_tto 优化循环，保存相位快照与逐帧指标。

    循环体与 :func:`evaluate.optimise_phase` 逐步一致（Adam，同损失），仅在记录帧
    额外做一次 ``no_grad`` 前向求指标供展示，不影响参数更新。
    """
    condition, target = _shape_inputs(ctx, shape)
    with torch.no_grad():
        net_phase = ctx["generator"](condition).detach()

    phase = net_phase.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([phase], lr=lr)
    box, core_mask = masks_from_target(target)
    pedestal = core.pedestal_of(ctx["params"], ctx["nuisance"])
    flat_sig = float(flat_signal(ctx["forward"], ctx["params"], ctx["nuisance"],
                                 grid=ctx["grid"], sig0=ctx["signal0"]))

    frames: list[np.ndarray] = []
    frame_idx: list[int] = []
    frame_metrics: list[dict[str, Any]] = []

    def record(k: int, p: torch.Tensor) -> None:
        with torch.no_grad():
            img = _render(ctx, p)
            m = differentiable_metrics(img, target, box, core_mask, pedestal, flat_sig)
            loss = float(loss_from(m, p).detach().cpu())
        rec: dict[str, Any] = {
            "frame": int(k),
            "loss": loss,
            **{name: float(v.detach().cpu()) for name, v in m.items()},
        }
        frame_metrics.append(rec)
        frames.append(p.detach().cpu().numpy().astype(np.float32))
        frame_idx.append(int(k))

    record(0, net_phase)

    for k in range(int(steps)):
        image = _render(ctx, phase)
        metrics = differentiable_metrics(image, target, box, core_mask, pedestal, flat_sig)
        loss = loss_from(metrics, phase)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step = k + 1
        if step % int(record_every) == 0 or step == int(steps):
            record(step, phase)

    final_phase = phase.detach().cpu().numpy().astype(np.float64)
    phases_arr = np.stack(frames).astype(np.float32)
    idx_arr = np.asarray(frame_idx, dtype=np.int64)

    np.savez_compressed(
        out_dir / f"phase_frames_{shape}.npz",
        phase=phases_arr,
        frame_index=idx_arr,
    )
    (out_dir / f"metrics_{shape}.json").write_text(
        json.dumps(frame_metrics, indent=2), encoding="utf-8"
    )
    np.save(out_dir / f"final_phase_{shape}.npy", np.ascontiguousarray(final_phase))

    ref_plate = out_dir.parent / "network_plates_v4" / shape / "net_tto_model_phase.npy"
    check: dict[str, Any] = {
        "frames_saved": len(frame_idx),
        "frame_index_saved": frame_idx,
        "steps": int(steps),
        "lr": float(lr),
        "record_every": int(record_every),
        "final_phase": _file_record(out_dir / f"final_phase_{shape}.npy"),
        "phase_frames": _npz_record(out_dir / f"phase_frames_{shape}.npz"),
        "reproduce_vs_v4": None,
    }
    if ref_plate.is_file():
        ref = np.load(ref_plate, allow_pickle=False).astype(np.float64)
        if ref.shape != final_phase.shape:
            check["reproduce_vs_v4"] = {
                "reference": str(ref_plate.resolve()),
                "sha256": _sha256(ref_plate),
                "shape_mismatch": [list(ref.shape), list(final_phase.shape)],
            }
        else:
            diff = np.abs(final_phase - ref)
            check["reproduce_vs_v4"] = {
                "reference": str(ref_plate.resolve()),
                "sha256": _sha256(ref_plate),
                "max_abs_diff_rad": float(diff.max()),
                "rms_diff_rad": float(np.sqrt(np.mean(diff ** 2))),
                "exact_equal": bool(np.array_equal(final_phase, ref)),
            }
    return check, phases_arr, idx_arr, frame_metrics


# --------------------------------------------------------------------------- GIF 渲染
def _target_outline(target_dir: Path, shape: str) -> tuple[np.ndarray, np.ndarray] | None:
    """401×401 目标掩膜 → 模型相机窗内轮廓折线 (xs, ys)（CCD px）。"""
    path = target_dir / f"target_{shape}.npy"
    if not path.is_file():
        return None
    mask = np.load(path, allow_pickle=False) > 0.5
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    rows: list[tuple[int, int, int]] = []
    for y in np.unique(ys):
        xrow = xs[ys == y]
        rows.append((int(y), int(xrow.min()), int(xrow.max())))
    x0 = TARGET_CENTRE[0] - WINDOW_SPAN_PX / 2
    y0 = TARGET_CENTRE[1] - WINDOW_SPAN_PX / 2
    scale = WINDOW_SPAN_PX / (mask.shape[0] - 1)
    left = [(x0 + xmin * scale, y0 + y * scale) for y, xmin, _ in rows]
    right = [(x0 + xmax * scale, y0 + y * scale) for y, _, xmax in reversed(rows)]
    poly = np.asarray(left + right)
    return poly[:, 0], poly[:, 1]


def _window_to_px(xs: np.ndarray, ys: np.ndarray) -> list[tuple[float, float]]:
    x0 = TARGET_CENTRE[0] - WINDOW_SPAN_PX / 2
    y0 = TARGET_CENTRE[1] - WINDOW_SPAN_PX / 2
    sx = FAR_W / WINDOW_SPAN_PX
    sy = FAR_H / WINDOW_SPAN_PX
    return [(float((x - x0) * sx), float((y - y0) * sy)) for x, y in zip(xs, ys)]


def _farfield_image(frame: np.ndarray, background_floor: float) -> Image.Image:
    """模型预测相机窗（192×192 计数）→ 显示图（扣台基后逐帧 99.5 分位 sqrt）。"""
    sub = np.clip(
        np.asarray(frame, dtype=np.float64) - float(background_floor) - DARK,
        0.0, None,
    )
    hi = float(np.percentile(sub, 99.5))
    if hi <= 0:
        hi = 1.0
    vis = np.sqrt(np.clip(sub / hi, 0.0, 1.0))
    rgb = np.stack([
        np.clip(vis * 0.95, 0.0, 1.0),
        np.clip(vis * 0.85, 0.0, 1.0),
        np.clip(vis * 0.55, 0.0, 1.0),
    ], axis=-1)
    return Image.fromarray((rgb * 255).astype(np.uint8), "RGB").resize(
        (FAR_W, FAR_H), Image.Resampling.LANCZOS
    )


def _phase_image(phase: np.ndarray) -> Image.Image:
    """控制相位 → 面板灰度（2π → 993）→ 缩略图。"""
    panel = np.remainder(panel_phase(phase), 2 * np.pi)
    gray = np.rint(panel * (GRAY_FOR_2PI / (2 * np.pi))).astype(np.float64)
    vis = np.clip(gray / GRAY_FOR_2PI * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(vis, "L").convert("RGB").resize(
        (PHASE_W, PHASE_H), Image.Resampling.LANCZOS
    )


def _make_gif(
    ctx: dict[str, Any],
    shape: str,
    phases: np.ndarray,
    frame_idx: np.ndarray,
    metrics: list[dict[str, Any]],
    target_dir: Path,
    out_path: Path,
    *,
    duration_ms: int,
) -> dict[str, Any]:
    from imageio.v3 import imwrite

    outline = _target_outline(target_dir, shape)
    font_title = _font(13)
    font_text = _font(11)
    total = int(frame_idx[-1])

    images: list[np.ndarray] = []
    for i, k in enumerate(frame_idx):
        ph_np = phases[i]
        ph = torch.as_tensor(ph_np, dtype=torch.float32, device=ctx["device"])
        with torch.no_grad():
            frame = _render(ctx, ph).detach().cpu().numpy()

        far = _farfield_image(frame, float(ctx["background_floor"]))
        d_far = ImageDraw.Draw(far)
        if outline is not None:
            pts = _window_to_px(*outline)
            d_far.line(pts + [pts[0]], fill=(255, 80, 80), width=2)
        # 零级圆：中心在模型窗外左侧，仅右侧弧段可见，仍按真实几何绘制。
        cx = (ZERO_CENTRE_XY[0] - (TARGET_CENTRE[0] - WINDOW_SPAN_PX / 2)) * FAR_W / WINDOW_SPAN_PX
        cy = (ZERO_CENTRE_XY[1] - (TARGET_CENTRE[1] - WINDOW_SPAN_PX / 2)) * FAR_W / WINDOW_SPAN_PX
        rr = ZERO_RADIUS_PX * FAR_W / WINDOW_SPAN_PX
        d_far.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(80, 200, 255), width=1)

        canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (18, 18, 18))
        d = ImageDraw.Draw(canvas)
        d.text(
            (15, 6),
            f"net_tto {shape} | iteration {int(k)}/{total} | offline model-predicted (NOT measured)",
            fill=(255, 255, 255), font=font_title,
        )
        d.text(
            (15, 24),
            "model window: 800x800 CCD px centered (1654.8, 1107.1); red=target outline; "
            "cyan=zero-order disc r=40px (mostly left of window)",
            fill=(170, 170, 170), font=font_text,
        )
        d.text(
            (15 + FAR_W + 25, 42),
            "control phase (2pi -> 993 gray)",
            fill=(200, 200, 200), font=font_text,
        )

        canvas.paste(far, (15, 60))
        canvas.paste(_phase_image(ph_np), (15 + FAR_W + 25, 60))

        m = metrics[i] if i < len(metrics) else {}
        my = 60 + FAR_H + 8
        d.text(
            (15, my),
            f"loss={m.get('loss', float('nan')):.4f}  EE={m.get('ee', float('nan')):.3e}  "
            f"CV={m.get('cv', float('nan')):.4f}  Pearson={m.get('pearson', float('nan')):.3f}  "
            f"l1={m.get('l1', float('nan')):.4f}",
            fill=(220, 220, 220), font=font_text,
        )
        d.text(
            (15, my + 16),
            "metrics above are model-space differentiable loss terms (not the frozen machine verdict)",
            fill=(140, 140, 140), font=font_text,
        )
        d.text(
            (15 + FAR_W + 25, 60 + PHASE_H + 6),
            "phase wrapped mod 2pi; offline model-predicted replay",
            fill=(140, 140, 140), font=font_text,
        )
        images.append(np.asarray(canvas))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    imwrite(out_path, images, duration=int(duration_ms), loop=0)
    return {
        "path": str(out_path.resolve()),
        "sha256": _sha256(out_path),
        "frames": len(images),
        "size_bytes": out_path.stat().st_size,
        "size_px": [CANVAS_W, CANVAS_H],
        "duration_ms": int(duration_ms),
        "label": "offline model-predicted (not measured)",
    }


# --------------------------------------------------------------------------- CLI
def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str,
                   default="data/debug/target_phase_net_20261214/r3/generator.pt")
    p.add_argument("--nuisance", type=str,
                   default="data/debug/target_phase_net_machine_20261214/comparison_v4/"
                           "network_plates_v4/nuisance_fit.json")
    p.add_argument("--observation", type=str,
                   default="data/debug/target_phase_net_machine_20261214/comparison_v4/"
                           "observation_v4/observation_pair.npz",
                   help="v4 现场观测（条件通道输入；不存在时置空并警告）")
    p.add_argument("--targets-dir", type=str,
                   default="data/debug/target_phase_tool_20261211/phases")
    p.add_argument("--out", type=str,
                   default="data/debug/target_phase_net_machine_20261214/comparison_v4/"
                           "net_tto_replay")
    p.add_argument("--shapes", type=str, default="cross,star")
    p.add_argument("--steps", type=int, default=450)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--record-every", type=int, default=5)
    p.add_argument("--device", type=str, default="cuda", help="cuda / cpu")
    p.add_argument("--make-gif", action="store_true", help="生成逐迭代 GIF")
    p.add_argument("--gif-duration-ms", type=int, default=100)
    p.add_argument("--repro-max-abs-tol-rad", type=float, default=0.5,
                   help="复现校验 max_abs_diff 容差（rad）")
    p.add_argument("--repro-rms-tol-rad", type=float, default=1e-2,
                   help="复现校验 rms 容差（rad）")
    p.add_argument("--force", action="store_true", help="允许覆盖已存在文件")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.steps < 0:
        raise ValueError("--steps 不能为负")
    if args.record_every <= 0:
        raise ValueError("--record-every 必须为正")

    checkpoint = Path(args.checkpoint)
    nuisance_path = Path(args.nuisance)
    target_dir = Path(args.targets_dir)
    out = Path(args.out)
    shapes = [s.strip() for s in args.shapes.split(",") if s.strip()]
    if not shapes:
        raise ValueError("--shapes 不能为空")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"检查点不存在: {checkpoint}")
    if not nuisance_path.is_file():
        raise FileNotFoundError(f"nuisance JSON 不存在: {nuisance_path}")

    observation_path = Path(args.observation) if args.observation else None
    if observation_path is not None and not observation_path.is_file():
        print(f"WARN 观测文件不存在，按 observation=None 回放: {observation_path}")
        observation_path = None

    planned = [out / f"phase_frames_{s}.npz" for s in shapes]
    planned += [out / f"metrics_{s}.json" for s in shapes]
    planned += [out / f"final_phase_{s}.npy" for s in shapes]
    planned += [out / "manifest.json"]
    if args.make_gif:
        planned += [out / "gifs" / f"net_tto_{s}_iterations.gif" for s in shapes]
    _require_absent(planned, bool(args.force))
    out.mkdir(parents=True, exist_ok=True)

    ctx = _build_context(checkpoint, nuisance_path, observation_path, target_dir, device=args.device)

    per_shape: dict[str, Any] = {}
    gifs: dict[str, Any] = {}
    for shape in shapes:
        rec, phases, idx, metrics = _replay_shape(
            ctx, shape,
            steps=args.steps, lr=args.lr, record_every=args.record_every,
            out_dir=out,
        )
        if args.make_gif:
            gif = _make_gif(
                ctx, shape, phases, idx, metrics, target_dir,
                out / "gifs" / f"net_tto_{shape}_iterations.gif",
                duration_ms=args.gif_duration_ms,
            )
            rec["gif"] = gif
            gifs[shape] = gif
        per_shape[shape] = rec

    for shape in shapes:
        rep = per_shape[shape].get("reproduce_vs_v4")
        if rep is None:
            continue
        if "max_abs_diff_rad" in rep:
            rep["tolerance"] = {
                "max_abs_diff_rad": float(args.repro_max_abs_tol_rad),
                "rms_diff_rad": float(args.repro_rms_tol_rad),
            }
            rep["within_tolerance"] = bool(
                rep["max_abs_diff_rad"] <= float(args.repro_max_abs_tol_rad)
                and rep["rms_diff_rad"] <= float(args.repro_rms_tol_rad)
            )
        else:
            rep["within_tolerance"] = False

    manifest = {
        "kind": "net_tto_replay_v4",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": "offline model prediction only; no hardware was accessed",
        "inputs": {
            "checkpoint": {"path": str(checkpoint.resolve()), "sha256": _sha256(checkpoint)},
            "nuisance": {"path": str(nuisance_path.resolve()), "sha256": _sha256(nuisance_path)},
            "observation": (
                None if observation_path is None else {
                    "path": str(observation_path.resolve()),
                    "sha256": _sha256(observation_path),
                    "source": ctx["observation_source"],
                }
            ),
            "targets": {
                s: {
                    "path": str((target_dir / f"target_{s}.npy").resolve()),
                    "sha256": _sha256(target_dir / f"target_{s}.npy"),
                }
                for s in shapes
            },
        },
        "config": {
            "steps": int(args.steps),
            "lr": float(args.lr),
            "record_every": int(args.record_every),
            "device": args.device,
            "exposure_ms": float(ctx["exposure_ms"]),
            "geometry": {
                "target_centre_xy": list(TARGET_CENTRE),
                "target_side_px": TARGET_SIDE_PX,
                "window_span_px": WINDOW_SPAN_PX,
                "camera_grid": int(ctx["camera_grid"]),
                "control_grid": int(ctx["grid"]),
            },
            "display": {
                "background_floor_counts": float(ctx["background_floor"]),
                "dark_subtract_counts": float(DARK),
                "stretch": "per-frame 99.5 percentile sqrt after background floor subtract",
                "gif_duration_ms": int(args.gif_duration_ms),
            },
        },
        "per_shape": per_shape,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"OK shapes={shapes} steps={args.steps} lr={args.lr} device={args.device}")
    for shape in shapes:
        rec = per_shape[shape]
        rep = rec.get("reproduce_vs_v4")
        msg = "reference missing"
        msg = "reference missing"
        if rep is not None:
            if "max_abs_diff_rad" in rep:
                msg = (f"max_abs_diff={rep['max_abs_diff_rad']:.3e} rad "
                       f"rms={rep['rms_diff_rad']:.3e} exact={rep['exact_equal']} "
                       f"within_tolerance={rep.get('within_tolerance')}")
            else:
                msg = str(rep)
            if not rep.get("within_tolerance", False):
                print(f"WARN {shape}: 复现差超出容差 (max_abs_tol={args.repro_max_abs_tol_rad} rad, "
                      f"rms_tol={args.repro_rms_tol_rad} rad)")
        print(f"  {shape}: frames={rec['frames_saved']} reproduce_vs_v4: {msg}")
        if "gif" in rec:
            print(f"  {shape}: gif={rec['gif']['path']} frames={rec['gif']['frames']} "
                  f"bytes={rec['gif']['size_bytes']}")
    print(f"manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
