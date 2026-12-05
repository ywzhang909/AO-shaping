"""持续整形（矩形过渡）的实验系统运行入口：plan-only / self-check / execute。

为什么需要这个脚本
------------------
页 4「持续整形 · 矩形过渡」是交互式的：路径点未达标要人工选 重试/跳过/中止，保持
阶段只能手动停止。实验系统采集需要**可复现、带设备锁、带完整落盘证据**的非交互入口，
因此有这个脚本。它复用同一套核心（``ContinuousShapingSession`` /
``SessionHardwareBench``），不在脚本里另写一套整形逻辑。

三种模式
--------
* 默认（不带 ``--execute``）：**plan-only**。只校验参数、检查点与分析窗口，打印
  计划 JSON，不导入驱动、不占用设备。
* ``--self-check``：**离线自检**。用离线仿真台 + 可微假模型跑完整编排（含未达标跳过、
  保持阶段、预算停止），断言「每次下发都有帧与落盘」「保持阶段有采样」「全程未导入
  任何驱动」。不需要检查点文件。
* ``--execute``：真实采集。先建物理预测模型（失败不持锁），再拿 ``DeviceLock``
  （``--wait-until-idle``），整场只开关设备一次，结束写 ``session.json`` /
  ``optical_path_record.json`` / ``release.json``。

与页 4 的差异（都是脚本场景的有意取舍，不改核心行为）
------------------------------------------------------
* 未达标路径点：脚本没有人工，用 ``--on-blocked``（默认 ``abort``）决策并写日志；
* 保持阶段：核心是无界的，脚本用 ``--hold-seconds`` 预算到点后 ``request_stop()``；
* 候选策略固定 ``auto``（脚本里没有人可以确认候选）。

默认参数的来源（不是随便挑的）
------------------------------
``--exposure-ms 0.05`` / 控制网格 640 沿用 2026-11-28 08:23 UTC 那场闭环计时采集
（``data/debug/closed_loop_timing_20261128_cuda/session.json``）。

其余默认值按首轮实测（2026-11-28 `session_20261128_101201`）的复盘结论重设：

* 检查点默认用派生检查点 ``promoted_0016_reg20261128``：它在上游
  ``promoted_0016`` 之上写死 ``registration_shift_ccd_px = (dy, dx) = (6.6, −2.0)``
  （9 组 phase/frame、1 px 网格、span 12 拟合；模型-实测平均 corr 0.347 → 0.923）。
  模型与相机逐像素比较的口径必须带这个偏移，靠换检查点保证，不靠命令行补参数。
* ``--span 12``：首轮 span 4（5×5、步长 2 px）让 12×12 px 目标只占几个采样点；
  上述拟合同时在 span 12、1 px 步长上给出 0.92 的模型-实测一致性，说明窗口可扩到 ±12 px。
* 分析中心 ``(1226, 1105)``：9 帧实测质心 1226.2–1226.8 / 1103.7–1106.6，取整所得。
* 起始 12×12 px、最终 16×10 px：零相位 PSF 的 1 px 读数 ``FWHM_x = 15.53`` /
  ``FWHM_y = 9.86 px``，两个半宽都不能低于 5 px（``MIN_EDGE_TO_PSF_RATIO`` 告警门）。
* ``--max-step-rad 2.0``：0.35 的信任域把优化器锁在零点附近（corr 0.53），2.0 才过线。

本脚本不控制激光出光/功率，不设绝对温度上限（温度跳变 >2 °C 由核心判 FAULT）。
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = (
    "data/debug/closed_loop_timing_20261128_cuda/promoted_0016_reg20261128"
)
DEFAULT_OUT = "data/debug/continuous_shaping_20261128"
LOCK_POLL_S = 1.0
SESSION_SCHEMA = "continuous_shaping_run/session/1"


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def resolve_path(text: str | Path) -> Path:
    path = Path(text).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def checkpoint_grid_size(checkpoint: Path) -> int | None:
    """只读 JSON 取控制网格尺寸；读不到返回 None（不 import torch）。"""
    path = checkpoint if checkpoint.is_file() else checkpoint / "frozen_parameters.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    try:
        grid = int(data.get("grid_size"))
    except (TypeError, ValueError):
        return None
    return grid if grid > 0 else None


def _spec_kwargs(args: argparse.Namespace, prefix: str) -> dict[str, float]:
    centre_x = getattr(args, f"{prefix}_cx")
    centre_y = getattr(args, f"{prefix}_cy")
    return {
        "centre_x": float(args.centre_x if centre_x is None else centre_x),
        "centre_y": float(args.centre_y if centre_y is None else centre_y),
        "half_width": float(getattr(args, f"{prefix}_hw")),
        "half_height": float(getattr(args, f"{prefix}_hh")),
    }


def build_specs(args: argparse.Namespace) -> tuple[Any, Any]:
    from ao_shaping.gui.slm.continuous_shaping import RectangleSpec

    start = RectangleSpec(**_spec_kwargs(args, "start"))
    final = RectangleSpec(**_spec_kwargs(args, "final"))
    start.validate()
    final.validate()
    return start, final


def validate_window(specs: tuple[Any, Any], args: argparse.Namespace) -> None:
    """两个矩形（含中心偏移）必须落在分析窗口内，否则等开了设备才报错就晚了。"""
    for label, spec in zip(("初始", "最终"), specs, strict=True):
        needed = max(
            abs(float(spec.centre_x) - float(args.centre_x)) + float(spec.half_width),
            abs(float(spec.centre_y) - float(args.centre_y)) + float(spec.half_height),
        )
        if needed > float(args.span) + 1e-9:
            raise ValueError(
                f"{label}矩形需要分析半宽 ≥ {needed:.3f} px，当前 --span={args.span}。"
                "span 必须由「模型-实测一致性在多大窗口内验证过」决定，不能只为了"
                "装下目标就调大（2026-11-28 复盘：span 12 是 1 px 网格拟合同时验证过的上限）。"
            )


def build_plan(args: argparse.Namespace, specs: tuple[Any, Any]) -> Any:
    from ao_shaping.gui.slm.continuous_shaping import TrajectoryPlan

    steps = int(args.steps) if args.steps is not None else None
    return TrajectoryPlan.between(
        specs[0], specs[1], max_step_px=float(args.max_step_px), steps=steps
    )


def build_carrier_phase(alpha: float, grid_size: int) -> np.ndarray:
    """构造沿 x 轴的线性载波相位（弧度），mod 2π 由 ``create_phase_from_array`` 负责。

    与 ``scripts/slm/tilt_verification_20261201.py:88-96`` 同式：
    ``alpha * (x - centre)`` 沿列方向线性斜坡，tiled 到整面板。
    SLM↔相机 90° 轴交换下，该相位在 CCD 上把衍射斑搬向 −y 方向。
    ``alpha=0.0`` 时返回全零相位，等价于原行为。
    """
    if alpha == 0.0:
        return np.zeros((grid_size, grid_size), dtype=np.float64)
    centre = (grid_size - 1) / 2.0
    x = np.arange(grid_size, dtype=np.float64) - centre
    return np.tile(alpha * x, (grid_size, 1)).astype(np.float64)


def psf_precheck(
    specs: Any,
    checkpoint: Path,
    *,
    xy: np.ndarray,
    exposure_ms: float,
    soften_edge_px: float = 0.0,
    normalize_amplitude: bool = False,
    max_step_rad: float = 0.35,
    carrier_tilt_y: float = 0.0,
) -> tuple[dict[str, Any], str | None]:
    """零相位 PSF 分辨率预检 + 窗口对比度可达性检查（离线，不占设备）。

    返回（PSF 摘要, 最差目标的拒绝理由或 ``None``）。目标最小边长低于
    ``0.5 × FWHM`` 时，起点 PSF 已比目标宽，必须在采第一帧之前拒绝，而不是跑满
    轮次后归因为"算法不收敛"。

    对比度可达性（报告 §4.6.3 第 9 条）：用 ``refine_phase`` 在分析网格上优化
    出的相位预测，在目标窗口内算可达 CV（cv_field，与决策时
    ``compare_to_target`` 同口径），与目标 CV 比较。目标 CV 超过可达 CV 时，
    窗口内物理上不存在目标对比度，闭环再优化也无法达成，在计划阶段拒绝。
    注意：可达上限是**优化后模型能拿到的 cv_field**，不是零相位 PSF 的 CV
    （零相位只是未整形的下界参考，整形可以把对比度提高）。

    ``soften_edge_px`` / ``normalize_amplitude`` / ``max_step_rad`` 要传会话自己的
    口径（policy 的值）：这里报的 ``cv_target`` / ``cv_field`` 必须与闭环验收读到的
    是同一组数，否则同一窗口在这里报 1.957、在闭环里读 1.68，两边对不上。

    FWHM 必须量在 **1 px 步长、以检查点 ``origin_xy`` 为中心**的探针网格上：
    会话分析网格步长 2 px，采样不足会把 FWHM 算偏（2026-11-28：同一点 2 px 网格
    给 16.99 px、1 px 网格给 15.53 px；span 4 小窗口上更会因半高交点落在窗外而
    截断成 4.17 px）。探针构不出时回退分析网格并记录原因。
    """
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        load_frozen_parameters,
    )
    from ao_shaping.gui.slm.continuous_shaping import (
        check_target_against_psf,
        predict_psf_fwhm,
        psf_probe_grid,
    )

    params = load_frozen_parameters(checkpoint)
    origin = (float(params.origin_xy[0]), float(params.origin_xy[1]))

    # ---- 视场守卫：分析窗口中心必须在模型可表示视场内 ----
    # 模型视场半宽约 30-40 px（+40 px 处信号衰减至 0.1，+60 px 全暗），
    # 新窗口距 origin 119 px 时模型预测恒为背景 bias，refine_phase 全暗哨兵触发后 blocked。
    # 保守阈值 40 px，超出则在计划阶段拒绝（不在设备上浪费）。
    analysis_centre = (float(xy[..., 0].mean()), float(xy[..., 1].mean()))
    dx = analysis_centre[0] - origin[0]
    dy = analysis_centre[1] - origin[1]
    dist = (dx**2 + dy**2) ** 0.5
    FOV_GUARD_PX = 40.0
    if dist > FOV_GUARD_PX:
        return (
            {"bias": float(params.bias_counts), "origin_xy": origin},
            f"分析窗口 ({analysis_centre[0]:.0f}, {analysis_centre[1]:.0f}) 距模型校准原点 {origin} {dist:.1f} px，超过视场半宽 {FOV_GUARD_PX} px（模型在该窗口预测恒为背景 bias，全暗哨兵触发后 blocked）",
        )

    # 探针网格中心改为分析窗口（而非 origin），确保预检看到的与分析窗口一致
    # 原逻辑以 origin 为中心，导致新窗口 (1226,985) 处的视场边界问题未能在 precheck 发现
    try:
        probe = FrozenDefocusForward(
            params, psf_probe_grid(analysis_centre), device=None
        )
        psf = predict_psf_fwhm(probe, exposure_ms=float(exposure_ms), step_px=1.0)
        psf["probe_grid"] = "1px"
    except (AttributeError, TypeError, ValueError) as exc:
        logger.warning("PSF 预检回退到分析网格：1 px 探针网格构建失败（{}）", exc)
        forward = FrozenDefocusForward(params, np.asarray(xy), device=None)
        psf = predict_psf_fwhm(forward, exposure_ms=float(exposure_ms))
        psf["probe_grid"] = "analysis"

    # 窗口对比度可达性检查（报告 §4.6.3 第 9 条）：用 ``refine_phase``
    # 在分析网格上优化出的相位预测，在目标窗口内算可达 CV（cv_field），
    # 与目标 CV（cv_target）比较。目标 CV 超过可达 CV 时，窗口内物理上
    # 不存在目标对比度，闭环再优化也无法达成，必须在计划阶段拒绝。
    #
    # 注意：**不是**用零相位 PSF 的 CV 当上限 —— 零相位是未整形的参考，
    # 整形可以把对比度提高，所以零相位 CV 只是下界而非上界。真正的可达
    # 上限是 ``refine_phase`` 优化后能拿到的 cv_field（与 ``--check-model``
    # 同口径，也与决策时 compare_to_target 的 cv_field 同口径）。
    import torch

    from ao_shaping.gui.slm.continuous_shaping import build_target
    from ao_shaping.gui.slm.closed_loop_shaping import (
        compare_to_target,
        forward_bias,
        refine_phase,
    )

    analysis_forward = FrozenDefocusForward(params, np.asarray(xy), device=None)
    grid_size = int(getattr(analysis_forward.params, "grid_size", 0) or 0)
    device = getattr(analysis_forward, "device", None)
    bias = forward_bias(analysis_forward, float(exposure_ms))

    worst: tuple[float, str] | None = None
    worst_contrast: tuple[float, str] | None = None
    for spec in specs:
        reason = check_target_against_psf(spec, psf)
        if reason is not None:
            edge = 2.0 * min(float(spec.half_width), float(spec.half_height))
            ratio = edge / float(psf["fwhm_px"])
            if worst is None or ratio < worst[0]:
                worst = (ratio, reason)

        # 对比度可达性：refine_phase 优化后模型在窗口内能达到的 cv_field
        target_field = build_target(
            np.asarray(xy),
            spec,
            soften_edge_px=float(soften_edge_px),
            normalize_amplitude=bool(normalize_amplitude),
        )
        target_cv = (
            float(np.std(target_field) / np.mean(target_field))
            if np.mean(target_field) > 0
            else 0.0
        )
        # 优化相位后在窗口内的可达 CV（与 decision-time cv_field 同口径）
        # iterations/lr/phase_rms_cap 取闭环默认值（step_iterations=60、step_lr=0.02、
        # phase_rms_cap=1.2），只把 max_step_rad 交给 policy，与第 1822 行的候选生成
        # 同式。
        proposal = refine_phase(
            analysis_forward,
            target_field,
            build_carrier_phase(carrier_tilt_y, grid_size),
            iterations=60,
            lr=0.02,
            max_step_rad=float(max_step_rad),
            phase_rms_cap=1.2,
            device=device,
            exposure_ms=float(exposure_ms),
            bias=bias,
        )
        with torch.no_grad():
            predicted = analysis_forward.predict(
                torch.as_tensor(
                    np.asarray(proposal.phase, dtype=np.float32), device=device
                ),
                exposure_ms=float(exposure_ms),
            )
        predicted_np = predicted.detach().cpu().numpy()
        while predicted_np.ndim > 2:
            predicted_np = predicted_np[0]
        metrics = compare_to_target(predicted_np, target_field, bias=bias)
        reachable_cv = float(metrics.get("cv_field", 0.0))
        if target_cv > reachable_cv and reachable_cv > 0:
            contrast_reason = (
                f"目标 CV {target_cv:.3f} > 窗口可达上限 {reachable_cv:.3f}"
                f"（refine_phase 优化后模型在目标窗口内可达的 cv_field；"
                f"模型预测分数 {proposal.predicted_score:.3f}）。"
                "目标对比度在当前分析窗口内物理不可达，闭环优化无法凭空造出（报告 §4.6.3）。"
            )
            if worst_contrast is None or target_cv > worst_contrast[0]:
                worst_contrast = (target_cv, contrast_reason)

    # 优先返回更严重的拒绝理由：先比对度可达性，再比分辨率
    if worst_contrast is not None:
        return psf, worst_contrast[1]
    return psf, None if worst is None else worst[1]


def build_policy(args: argparse.Namespace) -> Any:
    from ao_shaping.gui.slm.continuous_shaping import AcceptancePolicy

    return AcceptancePolicy(
        max_relative_l2=float(args.max_l2),
        min_correlation=float(args.min_corr),
        dwell_s=float(args.dwell_ms) / 1000.0,
        max_rounds_per_waypoint=int(args.max_rounds),
        hold_interval_s=float(args.hold_interval),
        soften_edge_px=float(args.soften_edge),
        min_cv_field=float(args.min_cv_field),
        normalize_target_amplitude=not bool(args.no_normalize),
        max_step_rad=float(args.max_step_rad),
    )


def checkpoint_registration_shift(checkpoint: Path | None) -> list[float] | None:
    """检查点里写死的模型-相机配准偏移 ``(dy, dx)``；未写则返回 ``None``。

    会话 config 必须自带这个值：模型与相机逐像素比较的口径依赖它，靠换检查点传递，
    不能靠命令行补参数（契约 §10.7）。
    """
    if checkpoint is None:
        return None
    path = checkpoint if checkpoint.is_file() else checkpoint / "frozen_parameters.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    shift = data.get("registration_shift_ccd_px")
    if shift is None:
        return None
    try:
        value = [float(item) for item in shift]
    except (TypeError, ValueError):
        return None
    return value if len(value) == 2 else None


def build_config(
    args: argparse.Namespace,
    *,
    specs: tuple[Any, Any],
    plan: Any,
    policy: Any,
    grid_size: int,
    checkpoint: Path | None,
) -> dict[str, Any]:
    return {
        "initial": specs[0].as_dict(),
        "final": specs[1].as_dict(),
        "analysis_centre": [float(args.centre_x), float(args.centre_y)],
        "span": int(args.span),
        "steps": int(args.steps) if args.steps is not None else "auto",
        "max_step_px": float(args.max_step_px),
        "waypoints": len(plan.waypoints),
        "policy": policy.as_dict(),
        "candidate_policy": "auto",
        "exposure_ms": float(args.exposure_ms),
        "grid_size": int(grid_size),
        "grid_size_cli": int(args.grid_size),
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "registration_shift_ccd_px": checkpoint_registration_shift(checkpoint),
        "device": {
            "slm_number": int(args.slm_number),
            "wavelength": int(args.wavelength),
            "camera": f"{args.camera}:{args.cam_id}",
            "settle_s": float(args.settle_s),
            "discard_frames": int(args.discard_frames),
        },
        "hold_seconds": None if args.hold_seconds is None else float(args.hold_seconds),
        "max_seconds": float(args.max_seconds),
        "on_blocked": str(args.on_blocked),
        "allow_target_below_psf": bool(getattr(args, "allow_target_below_psf", False)),
        "script": str(Path(__file__).resolve()),
        "argv": list(sys.argv[1:]),
    }


def event_sink() -> tuple[Callable[[Any], None], dict[str, Any]]:
    """会话事件 → 日志 + 一个线程可读的小状态盒（当前阶段、设备描述）。"""
    box: dict[str, Any] = {
        "stage": None,
        "bench": None,
        "exposure_ms": None,
        "events": [],
    }
    interesting = {
        "session_started",
        "stage",
        "waypoint_started",
        "waypoint_accepted",
        "waypoint_blocked",
        "waypoint_skipped",
        "hold_correcting",
        "paused",
        "resumed",
        "finished",
        "fault",
    }

    def sink(event: Any) -> None:
        kind = getattr(event, "kind", None)
        payload = getattr(event, "payload", None)
        if kind == "stage" and isinstance(payload, Mapping):
            box["stage"] = payload.get("stage")
        if kind == "session_started" and isinstance(payload, Mapping):
            box["bench"] = payload.get("bench")
            box["exposure_ms"] = payload.get("exposure_ms")
        box["events"].append({"kind": kind, "utc": utc_now()})
        if kind in interesting:
            logger.info("[session] {} {}", kind, str(payload)[:240])

    return sink, box


def drive_session(
    session: Any,
    *,
    box: dict[str, Any],
    hold_seconds: float | None,
    max_seconds: float,
    on_blocked: str,
) -> dict[str, Any]:
    """在 worker 线程跑 ``session.run()``，主线程只做三件有界的事。

    * 未达标路径点：按 ``on_blocked`` 给决策（核心会一直等到有决策）；
    * 保持阶段：预算到点 ``request_stop()``；
    * 兜底：``--max-seconds`` 与 Ctrl+C 都走 ``request_stop()``，绝不强杀线程。
    """
    result: dict[str, Any] = {"summary": None, "error": None, "traceback": None}
    done = threading.Event()

    def worker() -> None:
        try:
            result["summary"] = session.run()
        except Exception as exc:  # 设备/模型异常必须变成证据，而不是静默退线程
            result["error"] = exc
            result["traceback"] = traceback.format_exc()
        finally:
            done.set()

    thread = threading.Thread(
        target=worker, name="continuous-shaping-session", daemon=True
    )
    started = time.monotonic()
    hold_started: float | None = None
    stop_requested = False
    thread.start()
    try:
        while not done.wait(0.05):
            if session.blocked:
                logger.warning("路径点未达标：脚本按 --on-blocked={} 决策", on_blocked)
                if on_blocked == "skip":
                    session.request_skip()
                elif on_blocked == "retry":
                    session.request_retry()
                else:
                    session.request_abort()
                while session.blocked and not done.wait(0.05):
                    pass
                continue
            if box.get("stage") == "hold" and hold_seconds is not None:
                if hold_started is None:
                    hold_started = time.monotonic()
                    logger.info("进入保持阶段，预算 {:.1f} s", hold_seconds)
                elif (
                    not stop_requested
                    and time.monotonic() - hold_started >= hold_seconds
                ):
                    logger.info("保持预算到点：请求停止（相位保持，不回零，不动激光）")
                    session.request_stop()
                    stop_requested = True
            if not stop_requested and time.monotonic() - started > max_seconds:
                logger.error("超过 --max-seconds={:.0f}，请求停止", max_seconds)
                session.request_stop()
                stop_requested = True
    except KeyboardInterrupt:
        logger.warning("收到中断：请求停止并等待会话正常收尾")
        session.request_stop()
        done.wait(60.0)
    thread.join(timeout=120.0)
    result["thread_alive"] = bool(thread.is_alive())
    result["wall_s"] = round(time.monotonic() - started, 3)
    return result


def acquire_lock(wait_s: float) -> tuple[Any, dict[str, Any]]:
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    record: dict[str, Any] = {
        "acquired_utc": None,
        "released_utc": None,
        "released": None,
    }
    lock = DeviceLock.default()
    deadline = time.monotonic() + max(0.0, float(wait_s))
    while True:
        if lock.acquire(timeout=0.0):
            record["acquired_utc"] = utc_now()
            logger.info("已占用实验系统设备锁（SLM #1 + CCD）")
            return lock, record
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"设备锁在 {wait_s:.0f} s 内未空出：可能有另一场采集在飞，未占用任何设备"
            )
        logger.warning("设备锁被占用，等待（--wait-until-idle={:.0f}s）", wait_s)
        time.sleep(min(LOCK_POLL_S, max(0.0, deadline - time.monotonic())))


def release_lock(lock: Any, record: dict[str, Any]) -> None:
    acquired = record.get("acquired_utc")
    if acquired is not None:
        record["held_s"] = round(
            (datetime.now(UTC) - datetime.fromisoformat(str(acquired))).total_seconds(),
            3,
        )
    try:
        lock.release()
        record["released"] = True
    except Exception as exc:  # 释放失败是证据，不掩盖退出码
        record["released"] = False
        record["release_error"] = repr(exc)
    record["released_utc"] = utc_now()


def write_optical_path_record(
    session_dir: Path,
    args: argparse.Namespace,
    config: Mapping[str, Any],
    box: Mapping[str, Any],
) -> None:
    """标准光路记录：只写本次确知的字段，探针状态如实标注为沿用。"""
    record = {
        "schema": "ao-optical-path-record/v1",
        "run_id": session_dir.name,
        "date": datetime.now(UTC).date().isoformat(),
        "operator_note": (
            "持续整形（矩形过渡）会话采集；光路与曝光沿用 2026-11-28 08:23 UTC 闭环计时"
            "采集（data/debug/closed_loop_timing_20261128_cuda），本场未重跑光路探针"
        ),
        "devices": {
            "slm": {
                "model": "Santec SLM-200",
                "slm_number": int(args.slm_number),
                "wavelength_nm": int(args.wavelength),
                "open_mode": "memory",
            },
            "camera": {
                "model": "MER2-507-23GM NIR",
                "camera": f"{args.camera}:{args.cam_id}",
                "exposure_used_ms": box.get("exposure_ms"),
            },
            "wfs": "not used",
            "dm": "not used",
            "laser": "not controlled by this script",
        },
        "optical_path": {
            "probe_status": "reused_20261128_closed_loop_timing",
            "analysis_centre": config["analysis_centre"],
            "span": config["span"],
            "grid_size": config["grid_size"],
            "checkpoint": config["checkpoint"],
        },
        "bench": box.get("bench"),
    }
    (session_dir / "optical_path_record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def execute(args: argparse.Namespace) -> int:
    from ao_shaping.gui.slm.closed_loop_shaping import analysis_grid
    from ao_shaping.gui.slm.continuous_shaping import (
        ContinuousShapingSession,
        SessionRecorder,
    )
    from ao_shaping.gui.slm.continuous_shaping_bench import SessionHardwareBench

    checkpoint = resolve_path(args.checkpoint)
    if not checkpoint.exists():
        logger.error("检查点不存在：{}（未占用设备）", checkpoint)
        return 2
    grid_size = checkpoint_grid_size(checkpoint) or int(args.grid_size)
    specs = build_specs(args)
    validate_window(specs, args)

    # 方案 A：预整形相位 → 跳过 start 路径点，直接从 final 验收
    pre_shape_phase: np.ndarray | None = None
    if args.pre_shape_phase:
        pre_shape_path = resolve_path(args.pre_shape_phase)
        if not pre_shape_path.exists():
            logger.error("预整形相位文件不存在：{}", pre_shape_path)
            return 2
        pre_shape_phase = np.load(pre_shape_path)
        logger.info(
            "已加载预整形相位：{} shape={}", pre_shape_path, pre_shape_phase.shape
        )
        # 只保留 final 路径点（单点验收）
        from ao_shaping.gui.slm.continuous_shaping import TrajectoryPlan

        # 方案 A：单点验收（start=final，只验 final 矩形）
        plan = TrajectoryPlan([specs[1], specs[1]])
    else:
        plan = build_plan(args, specs)
    policy = build_policy(args)
    xy = analysis_grid((float(args.centre_x), float(args.centre_y)), int(args.span))
    config = build_config(
        args,
        specs=specs,
        plan=plan,
        policy=policy,
        grid_size=grid_size,
        checkpoint=checkpoint,
    )

    # 先建物理预测模型：模型加载失败时不持锁、不占设备。
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        load_frozen_parameters,
    )

    params = load_frozen_parameters(checkpoint)
    forward = FrozenDefocusForward(params, np.asarray(xy), device=None)
    logger.info(
        "物理预测模型就绪：checkpoint={} grid={} span={} 路径点={}",
        checkpoint,
        grid_size,
        args.span,
        len(plan.waypoints),
    )

    # 计划阶段对比度可达性预检（报告 §4.6.3 第 9 条）：在拿锁、占设备之前，
    # 用 refine_phase 优化后的模型在目标窗口内可达的 cv_field 与目标 CV 比较。
    # 目标 CV 超过可达上限时拒绝启动，避免跑满轮次后归因为"算法不收敛"。
    if not bool(args.allow_target_below_psf):
        try:
            _psf, precheck_reason = psf_precheck(
                specs,
                checkpoint,
                xy=xy,
                exposure_ms=float(args.exposure_ms),
                soften_edge_px=float(policy.soften_edge_px),
                normalize_amplitude=bool(policy.normalize_target_amplitude),
                max_step_rad=float(policy.max_step_rad),
                carrier_tilt_y=float(args.carrier_tilt_y),
            )
        except Exception as exc:  # 载波相位下模型预测可能过饱和
            logger.error("PSF 预检异常（可用 --allow-target-below-psf 跳过）：{}", exc)
            return 2
        if precheck_reason is not None:
            logger.error("PSF 预检拒绝启动：{}", precheck_reason)
            return 2

    session_dir = resolve_path(args.out) / f"session_{datetime.now(UTC):%Y%m%d_%H%M%S}"
    lock, lock_record = acquire_lock(float(args.wait_until_idle))
    recorder = SessionRecorder(session_dir, config=config)
    bench = SessionHardwareBench(
        slm_number=int(args.slm_number),
        wavelength=int(args.wavelength),
        camera_type=str(args.camera),
        cam_id=args.cam_id,
        exposure_ms=float(args.exposure_ms),
        settle_s=float(args.settle_s),
        discard_frames=int(args.discard_frames),
    )
    sink, box = event_sink()
    # 方案 A：预整形相位 + 载波作为起点；无预整形时退回全载波
    if pre_shape_phase is not None:
        start_phase = pre_shape_phase + build_carrier_phase(
            float(args.carrier_tilt_y), grid_size
        )
    else:
        start_phase = build_carrier_phase(float(args.carrier_tilt_y), grid_size)
    session = ContinuousShapingSession(
        bench,
        xy=xy,
        plan=plan,
        policy=policy,
        recorder=recorder,
        start_phase=start_phase,
        forward=forward,
        candidate_policy="auto",
        allow_target_below_psf=bool(args.allow_target_below_psf),
        state_provider=bench.read_slm_state,
        on_event=sink,
    )
    exit_code = 1
    try:
        result = drive_session(
            session,
            box=box,
            hold_seconds=args.hold_seconds,
            max_seconds=float(args.max_seconds),
            on_blocked=str(args.on_blocked),
        )
        summary = result["summary"]
        if result["traceback"]:
            (session_dir / "error.txt").write_text(
                str(result["traceback"]), encoding="utf-8"
            )
            logger.error("会话异常：{}\n{}", result["error"], result["traceback"])
        if summary is not None:
            accepted = sum(1 for w in summary.waypoints if w.get("state") == "accepted")
            if summary.state == "stopped" and not result["thread_alive"]:
                exit_code = 0 if accepted == len(summary.waypoints) else 3
            logger.info(
                "会话结束：state={} reason={} 路径点 {}/{} 达标 保持采样 {} 次",
                summary.state,
                summary.reason,
                accepted,
                len(summary.waypoints),
                summary.hold_samples,
            )
        payload = {
            "schema": SESSION_SCHEMA,
            "mode": "execute",
            "started_utc": lock_record.get("acquired_utc"),
            "finished_utc": utc_now(),
            "config": config,
            "state": None if summary is None else summary.state,
            "reason": None if summary is None else summary.reason,
            "waypoints": None if summary is None else summary.waypoints,
            "hold_samples": None if summary is None else summary.hold_samples,
            "wall_s": result["wall_s"],
            "error": None if result["error"] is None else repr(result["error"]),
            "lock": lock_record,
            "paths": recorder.paths,
            "exit_code": exit_code,
        }
        (session_dir / "session.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        write_optical_path_record(session_dir, args, config, box)
        logger.info("会话目录：{}", session_dir)
    finally:
        release_lock(lock, lock_record)
        release = {
            "utc": utc_now(),
            "bench_closed": bool(session.bench.closed),
            "lock": lock_record,
            "note": "设备由会话 shutdown() 关闭；面板保留最后一帧，不回零，不改激光状态",
        }
        (session_dir / "release.json").write_text(
            json.dumps(release, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(
            "设备锁已释放：{}；会话设备已关闭：{}",
            lock_record["released"],
            session.bench.closed,
        )
    return exit_code


def check_model(args: argparse.Namespace) -> int:
    """不占设备的模型预检：真实检查点 + 真实 ``refine_phase`` 生成一次候选。

    抓的是「检查点 / span / 控制网格不一致」这类一旦开设备才暴露的问题：预测形状
    与分析网格不一致时 ``refine_phase`` 会直接抛错，在这里失败比在采集里失败便宜。
    """
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        load_frozen_parameters,
    )
    from ao_shaping.gui.slm.closed_loop_shaping import (
        analysis_grid,
        compare_to_target,
        forward_bias,
        refine_phase,
    )
    from ao_shaping.gui.slm.continuous_shaping import (
        build_target,
        check_target_against_psf,
    )

    checkpoint = resolve_path(args.checkpoint)
    if not checkpoint.exists():
        logger.error("检查点不存在：{}", checkpoint)
        return 2
    specs = build_specs(args)
    validate_window(specs, args)
    policy = build_policy(args)
    grid_size = checkpoint_grid_size(checkpoint) or int(args.grid_size)
    xy = analysis_grid((float(args.centre_x), float(args.centre_y)), int(args.span))
    # 方案 A 段 1（``--save-phase``）：输出的 φ_shape 要叠载波后在**新窗口**验收
    # final 矩形，因此整形目标必须取 final（``specs[1]``）而非 start（``specs[0]``）。
    # 两者半宽/半高不同（6/6 vs 8/5），取错会让段 2 的首帧系统性偏离验收口径。
    shaping_spec = specs[1] if getattr(args, "save_phase", None) else specs[0]
    target = build_target(
        xy,
        shaping_spec,
        soften_edge_px=policy.soften_edge_px,
        normalize_amplitude=policy.normalize_target_amplitude,
    )
    params = load_frozen_parameters(checkpoint)
    forward = FrozenDefocusForward(params, np.asarray(xy), device=None)
    # 分辨率预检：目标小于 PSF 极限时如实报告（不拦 --check-model，它是诊断）。
    # 与 plan-only 共用同一探针口径：1 px 步长、以检查点 origin_xy 为中心。
    try:
        psf, _ = psf_precheck(
            specs,
            checkpoint,
            xy=xy,
            exposure_ms=float(args.exposure_ms),
            soften_edge_px=float(policy.soften_edge_px),
            normalize_amplitude=bool(policy.normalize_target_amplitude),
            max_step_rad=float(policy.max_step_rad),
            carrier_tilt_y=float(args.carrier_tilt_y),
        )
    except Exception as exc:  # 载波相位下模型预测可能过饱和
        logger.error("零相位 PSF 预检失败：{}", exc)
        psf = None
    psf_rejects = [
        reason
        for spec in specs
        if psf is not None
        and (reason := check_target_against_psf(spec, psf)) is not None
    ]
    started = time.monotonic()
    proposal = refine_phase(
        forward,
        target,
        build_carrier_phase(float(args.carrier_tilt_y), grid_size),
        iterations=int(args.check_iterations),
        max_step_rad=float(policy.max_step_rad),
        exposure_ms=float(args.exposure_ms),
    )
    # ``predicted_score`` 已是验收尺度（0–2，越小越好）；同一口径下再给拟合指标，
    # 让「模型预测的形状有多接近目标」与闭环验收用同一组数读。
    import torch

    with torch.no_grad():
        predicted = forward.predict(
            torch.as_tensor(
                np.asarray(proposal.phase, dtype=np.float32),
                device=getattr(forward, "device", None),
            ),
            exposure_ms=float(args.exposure_ms),
        )
    predicted_np = predicted.detach().cpu().numpy()
    while predicted_np.ndim > 2:
        predicted_np = predicted_np[0]
    try:
        predicted_metrics = compare_to_target(
            predicted_np,
            target,
            bias=forward_bias(forward, float(args.exposure_ms)),
        )
    except ValueError as exc:  # 载波相位下模型预测可能过饱和
        logger.warning("模型预测指标不可算：{}", exc)
        predicted_metrics = None
    document = {
        "mode": "check-model",
        "ok": bool(np.isfinite(proposal.predicted_score)),
        "checkpoint": str(checkpoint),
        "grid_size": grid_size,
        "span": int(args.span),
        "analysis_shape": list(np.asarray(xy).shape[:2]),
        "phase_shape": list(np.asarray(proposal.phase).shape),
        "predicted_score": float(proposal.predicted_score),
        "predicted_score_scale": "验收尺度（0–2，越小越好；与 compare_to_target 同式）",
        "predicted_metrics": (
            {
                key: float(predicted_metrics[key])
                for key in (
                    "correlation",
                    "relative_l2",
                    "cv_field",
                    "cv_target",
                    "clipped_fraction",
                )
            }
            if predicted_metrics is not None
            else None
        ),
        "psf": psf,
        "psf_reject": psf_rejects or None,
        "allow_target_below_psf": bool(args.allow_target_below_psf),
        "rms_rad": float(proposal.rms_rad),
        "iterations": int(proposal.iterations),
        "loss_history": [float(v) for v in proposal.history],
        "elapsed_s": round(time.monotonic() - started, 3),
        "note": "仅模型与候选生成：未导入驱动、未占用 SLM/CCD/激光",
    }
    # 方案 A 段 1：保存预整形相位
    if getattr(args, "save_phase", None):
        out_path = resolve_path(args.save_phase)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, np.asarray(proposal.phase, dtype=np.float64))
        logger.info("预整形相位已保存：{} shape={}", out_path, proposal.phase.shape)
    print(json.dumps(document, ensure_ascii=False, indent=2, default=str))
    return 0 if document["ok"] else 2


class _SimBench:
    """离线自检仿真台：固定亮斑帧，不模拟收敛（未达标路径本来就要走到 blocked）。"""

    def __init__(self, exposure_ms: float) -> None:
        self.exposure_ms = float(exposure_ms)
        self.opened = False
        self.closed = False
        self._frame_id = 0

    def describe(self) -> dict[str, Any]:
        return {"mode": "self-check", "exposure_ms": self.exposure_ms}

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True
        self.opened = False

    def apply_phase(self, phase: np.ndarray) -> str:
        if np.asarray(phase).ndim != 2:
            raise ValueError("phase must be 2-D")
        return "sim-slot"

    def capture(self) -> Any:
        from ao_shaping.gui.slm.closed_loop_shaping import CapturedFrame

        self._frame_id += 1
        yy, xx = np.mgrid[:64, :64]
        frame = 1200.0 * np.exp(-(((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / 128.0)) + 5.0
        return CapturedFrame(
            frame=frame,
            frame_id=self._frame_id,
            exposure_ms=self.exposure_ms,
            full_scale=4095.0,
            monotonic_ns=time.monotonic_ns(),
        )


class _SimForward:
    """可微假模型：把控制网格相位池化成分析网格亮度，让 refine_phase 真能跑。"""

    def __init__(self, shape: tuple[int, int]) -> None:
        self._shape = tuple(int(v) for v in shape)

    def predict(self, phase: Any, exposure_ms: float | None = None) -> Any:
        import torch
        import torch.nn.functional as functional

        tensor = (
            phase
            if torch.is_tensor(phase)
            else torch.as_tensor(phase, dtype=torch.float32)
        )
        pooled = functional.adaptive_avg_pool2d(
            torch.sigmoid(tensor.float())[None, None], self._shape
        )
        return pooled[0, 0]


def self_check(args: argparse.Namespace) -> int:
    """离线跑完整编排并断言落盘契约；不导入任何驱动、不需要检查点。"""
    from ao_shaping.gui.slm.closed_loop_shaping import analysis_grid
    from ao_shaping.gui.slm.continuous_shaping import (
        ContinuousShapingSession,
        SessionRecorder,
    )

    import tempfile

    args.centre_x, args.centre_y, args.span = 32.0, 32.0, 4
    # 自检不看目标几何是否可达（有假模型、不量 PSF），只需要小矩形塞进 span 4，
    # 否则会继承命令行的复盘默认（12×12 → 16×10 px）而被 validate_window 拒。
    args.start_x = args.start_y = 32.0
    args.final_x, args.final_y = 32.0, 32.0
    args.start_hw = args.start_hh = 1.0
    args.final_hw, args.final_hh = 1.5, 1.0
    args.grid_size = 16
    args.steps = 1
    args.max_rounds = 1
    args.dwell_ms = 1.0
    args.hold_interval = 0.01
    args.hold_seconds = 0.2
    args.max_seconds = 60.0
    args.on_blocked = "skip"
    specs = build_specs(args)
    validate_window(specs, args)
    plan = build_plan(args, specs)
    policy = build_policy(args)
    xy = analysis_grid((32.0, 32.0), 4)
    sink, box = event_sink()
    with tempfile.TemporaryDirectory(prefix="continuous_shaping_selfcheck_") as tmp:
        session_dir = Path(tmp) / "session_selfcheck"
        config = build_config(
            args, specs=specs, plan=plan, policy=policy, grid_size=16, checkpoint=None
        )
        config["mode"] = "self-check"
        recorder = SessionRecorder(session_dir, config=config)
        bench = _SimBench(exposure_ms=0.05)
        session = ContinuousShapingSession(
            bench,
            xy=xy,
            plan=plan,
            policy=policy,
            recorder=recorder,
            start_phase=np.zeros((16, 16), dtype=np.float64),
            forward=_SimForward((int(xy.shape[0]), int(xy.shape[1]))),
            candidate_policy="auto",
            on_event=sink,
        )
        result = drive_session(
            session,
            box=box,
            hold_seconds=float(args.hold_seconds),
            max_seconds=float(args.max_seconds),
            on_blocked="skip",
        )
        summary = result["summary"]
        checks: dict[str, bool] = {}
        details: dict[str, Any] = {}
        checks["no_exception"] = result["error"] is None
        checks["summary_returned"] = summary is not None
        if summary is not None:
            checks["stopped"] = summary.state == "stopped"
            checks["hold_sampled"] = summary.hold_samples >= 1
            details["state"] = summary.state
            details["reason"] = summary.reason
            details["hold_samples"] = summary.hold_samples
            details["waypoints"] = [w.get("state") for w in summary.waypoints]
        frames = sorted((session_dir / "frames").glob("*.npy"))
        phases = sorted((session_dir / "phases").glob("*.npy"))
        checks["frames_saved"] = len(frames) >= 1
        checks["phases_saved"] = len(phases) >= 1
        summary_doc = session_dir / "summary.json"
        checks["summary_json"] = summary_doc.is_file()
        if summary_doc.is_file():
            payload = json.loads(summary_doc.read_text(encoding="utf-8"))
            counts = payload.get("counts", {})
            details["counts"] = counts
            # 核心契约：每次下发都有相位落盘，每次采集都有原始帧落盘。
            checks["every_push_saved"] = (
                counts.get("phase_pushes") == counts.get("phases") == len(phases)
            )
            checks["every_capture_saved"] = (
                counts.get("captures") == counts.get("frames") == len(frames)
            )
            checks["slm_state_recorded"] = (
                session_dir / "slm_state.jsonl"
            ).stat().st_size > 0
        checks["records_jsonl"] = (session_dir / "records.jsonl").stat().st_size > 0
        checks["bench_closed"] = bool(bench.closed)
        checks["no_driver_imported"] = (
            "ao_shaping.drivers.slm.santec" not in sys.modules
            and "ao_shaping.drivers.ccd.common" not in sys.modules
        )
        if result["traceback"]:
            details["traceback"] = result["traceback"]
        verdict = {
            "mode": "self-check",
            "ok": all(checks.values()),
            "checks": checks,
            "details": details,
        }
        print(json.dumps(verdict, ensure_ascii=False, indent=2, default=str))
        return 0 if verdict["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_argument_group("模式（默认 plan-only，不占设备）")
    mode.add_argument(
        "--execute", action="store_true", help="真实采集：拿设备锁、开 SLM/CCD"
    )
    mode.add_argument(
        "--self-check",
        action="store_true",
        help="离线自检：离线仿真台 + 假模型，不断言收敛",
    )
    mode.add_argument(
        "--check-model",
        action="store_true",
        help="模型预检：真实检查点跑候选生成，不占设备",
    )
    mode.add_argument(
        "--check-iterations", type=int, default=3, help="--check-model 的迭代数"
    )
    geometry = parser.add_argument_group("分析窗口与矩形（坐标为 CCD 像素）")
    geometry.add_argument("--centre-x", type=float, default=1226.0)
    geometry.add_argument("--centre-y", type=float, default=1105.0)
    geometry.add_argument(
        "--span",
        type=int,
        default=12,
        help="分析窗口半宽（步长 2 px）；默认 12 由注册偏移拟合同时验证的模型-实测一致性支撑",
    )
    geometry.add_argument(
        "--carrier-tilt-y",
        type=float,
        default=0.0,
        help="线性载波相位幅度（rad/控制像素，沿 x 轴）；SLM↔相机 90° 轴交换下在 CCD 上把衍射斑搬向 −y。"
        "0.0=全零相位（原行为）；0.1 ≈ 搬移 −120 px（2026-12-01 纯倾斜实测）",
    )
    for prefix, label, hw, hh in (
        ("start", "初始", 6.0, 6.0),
        ("final", "最终", 8.0, 5.0),
    ):
        geometry.add_argument(
            f"--{prefix}-cx",
            type=float,
            default=None,
            help=f"{label}矩形中心 x（默认=分析中心）",
        )
        geometry.add_argument(
            f"--{prefix}-cy",
            type=float,
            default=None,
            help=f"{label}矩形中心 y（默认=分析中心）",
        )
        geometry.add_argument(
            f"--{prefix}-hw", type=float, default=hw, help=f"{label}矩形半宽"
        )
        geometry.add_argument(
            f"--{prefix}-hh", type=float, default=hh, help=f"{label}矩形半高"
        )
    geometry.add_argument(
        "--max-step-px", type=float, default=1.0, help="相邻路径点最大几何变化"
    )
    geometry.add_argument(
        "--steps", type=int, default=None, help="路径步数（默认按 max-step-px 自动）"
    )
    model = parser.add_argument_group("物理预测模型")
    model.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="frozen_parameters.json 或其目录",
    )
    model.add_argument(
        "--grid-size",
        type=int,
        default=128,
        help="控制网格兜底；检查点可读时以检查点为准",
    )
    model.add_argument(
        "--pre-shape-phase",
        type=str,
        default=None,
        help="预整形相位文件路径（.npy）；若提供，session 从该相位启动并叠加载波，跳过 start 路径点直接验收 final（方案 A 两段式）",
    )
    model.add_argument(
        "--save-phase",
        type=str,
        default=None,
        help="--check-model 时保存优化相位到 .npy（方案 A 段 1 输出）",
    )
    device = parser.add_argument_group("设备（--execute 才生效）")
    device.add_argument("--slm-number", type=int, default=1)
    device.add_argument("--wavelength", type=int, default=1064)
    device.add_argument("--camera", default="daheng")
    device.add_argument("--cam-id", default="0")
    device.add_argument("--exposure-ms", type=float, default=0.05)
    device.add_argument("--settle-s", type=float, default=0.15)
    device.add_argument("--discard-frames", type=int, default=3)
    device.add_argument(
        "--wait-until-idle", type=float, default=120.0, help="设备锁等待上限（秒）"
    )
    policy_group = parser.add_argument_group("判据与节奏")
    policy_group.add_argument("--max-l2", type=float, default=0.5)
    policy_group.add_argument("--min-corr", type=float, default=0.90)
    policy_group.add_argument(
        "--min-cv-field",
        type=float,
        default=0.05,
        help="归一化场 CV 下限（挡平场骗过高相关）",
    )
    policy_group.add_argument(
        "--dwell-ms",
        type=float,
        default=200.0,
        help="每次下发后的停留（用户指定 200 ms）",
    )
    policy_group.add_argument(
        "--max-rounds", type=int, default=8, help="每路径点最大轮次"
    )
    policy_group.add_argument(
        "--hold-interval", type=float, default=1.0, help="保持阶段采样间隔（秒）"
    )
    policy_group.add_argument(
        "--soften-edge",
        type=float,
        default=1.0,
        help="目标边缘软化 px（契约 §2 默认 1.0；0=硬边缘）",
    )
    policy_group.add_argument(
        "--allow-target-below-psf",
        action="store_true",
        help="放行小于 PSF 分辨率极限的目标（记录进 config，结果不可达属预期）",
    )
    policy_group.add_argument(
        "--no-normalize", action="store_true", help="关闭目标幅值归一（记录进 config）"
    )
    policy_group.add_argument(
        "--max-step-rad",
        type=float,
        default=2.0,
        help="相位信赖域半径（rad）；0.35 时优化器几乎不动（2026-11-28 探针）",
    )
    policy_group.add_argument(
        "--on-blocked", choices=["abort", "skip", "retry"], default="abort"
    )
    policy_group.add_argument(
        "--hold-seconds", type=float, default=60.0, help="保持阶段预算，到点停止"
    )
    policy_group.add_argument(
        "--max-seconds", type=float, default=900.0, help="整场墙钟兜底"
    )
    parser.add_argument(
        "--out", default=DEFAULT_OUT, help="会话根目录（其下建 session_<时间戳>）"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if sum(bool(v) for v in (args.self_check, args.execute, args.check_model)) > 1:
        logger.error("--self-check / --check-model / --execute 三者互斥")
        return 2
    if args.self_check:
        return self_check(args)
    if args.check_model:
        return check_model(args)
    if not args.execute:
        specs = build_specs(args)
        validate_window(specs, args)
        if getattr(args, "pre_shape_phase", None):
            from ao_shaping.gui.slm.continuous_shaping import TrajectoryPlan

            plan = TrajectoryPlan([specs[1], specs[1]])
        else:
            plan = build_plan(args, specs)
        policy = build_policy(args)
        checkpoint = resolve_path(args.checkpoint)
        grid_size = checkpoint_grid_size(checkpoint) or int(args.grid_size)
        document = {
            "schema": SESSION_SCHEMA,
            "mode": "plan",
            "execute": False,
            "note": "plan-only：未导入驱动、未占用设备；加 --execute 才采集",
            "checkpoint": str(checkpoint),
            "checkpoint_exists": checkpoint.exists(),
            "grid_size": grid_size,
            "config": build_config(
                args,
                specs=specs,
                plan=plan,
                policy=policy,
                grid_size=grid_size,
                checkpoint=checkpoint,
            ),
            "waypoints": [spec.as_dict() for spec in plan.waypoints],
            "pre_shape_phase": getattr(args, "pre_shape_phase", None),
            "session_root": str(resolve_path(args.out)),
            "psf": None,
            "psf_reject": None,
        }
        ok = checkpoint.exists()
        if ok:
            # 分辨率预检：目标比 PSF 还小时拒绝启动（离线即可判定）。
            from ao_shaping.gui.slm.closed_loop_shaping import analysis_grid

            xy = analysis_grid(
                (float(args.centre_x), float(args.centre_y)), int(args.span)
            )
            try:
                psf, reason = psf_precheck(
                    plan.waypoints,
                    checkpoint,
                    xy=xy,
                    exposure_ms=float(args.exposure_ms),
                    soften_edge_px=float(policy.soften_edge_px),
                    normalize_amplitude=bool(policy.normalize_target_amplitude),
                    max_step_rad=float(policy.max_step_rad),
                    carrier_tilt_y=float(args.carrier_tilt_y),
                )
            except Exception as exc:  # 预测失败与 run 里的预检同源，早报更便宜
                logger.error("零相位 PSF 预检失败：{}", exc)
                psf, reason = None, f"零相位 PSF 预检失败：{exc}"
            document["psf"] = psf
            document["psf_reject"] = reason
            document["allow_target_below_psf"] = bool(args.allow_target_below_psf)
            if reason is not None and not args.allow_target_below_psf:
                ok = False
                logger.error("PSF 预检拒绝启动：{}", reason)
        print(json.dumps(document, ensure_ascii=False, indent=2, default=str))
        return 0 if ok else 2
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
