"""Transfer 模型在环（MIL）闭环整形：逐轮「可微求相位 → 下发 SLM → 采 CCD → 重拟合」。

背景
----
``slm_model_in_loop`` 那条物理预测路线已弃用（``docs/dev/module_inventory.md``）。
本轮要的是**可微逆向 + 实测回灌重拟合**的闭环，而 GUI 侧已经有一份经过实测的
实现，本脚本只做无 GUI 的编排，不另写采集或拟合链：

* :func:`ao_shaping.gui.slm.closed_loop_shaping.refine_phase` —— 在冻结 transfer
  前向上对相位做梯度下降，产出候选；
* ``OnlineTransferAdapter`` —— 会话目录就是标准 transfer 数据集，逐轮
  ``add_round`` 登记 ``(model_phase, raw_frames)``，``refit`` 从在位检查点累计
  重拟合，独立验证确认更好才晋级；
* ``ClosedLoopRunner`` —— 写相位 → 取帧 → 帧门禁 → 实测指标 → 适配 →
  接受/回滚，轮次边界才响应停止；
* ``HardwareBench`` —— 真实 SLM/CCD 事务（--execute 才懒导入）。

一轮的语义（与 GUI 闭环逐字一致）
--------------------------------
1. ``adapter.ready()`` 为真时 ``refit()``；晋级则把 ``forward`` 换成新检查点的；
2. ``refine_phase`` 从**当前已确认相位**出发求候选；
3. 下发候选、丢掉过渡帧、取一帧，门禁判饱和/低信号/质心跳变/曝光失配；
4. 门禁过则算实测形状指标，与已确认轮比较；接受 → 该相位成为新起点并登记
   样本（按 ``--validation-every`` 事先声明验证族），拒绝 → 回滚已确认相位。

安全契约
--------
* 默认（无 ``--execute``）是 plan-only：**不导入设备模块、不加设备锁、不创建
  ``--out``**，只把解析后的目标/策略/轮次计划打到 stdout 供离线复核。
* ``--execute`` 才懒导入 ``device_mutex`` 与 ``HardwareBench``；按
  ``--wait-until-idle`` 等设备空出后拿共享锁，锁在 ``finally`` 里释放，释放
  失败单独记录，绝不掩盖运行退出码。
* ``--session-dir`` 已存在 ``manifest.json`` 时拒绝执行（追加会重写 manifest，
  旧样本行会丢）。每场闭环必须用新目录。
* 本脚本不 commit、不改共享脚本；证据全部写在 ``--out`` 下。

证据
----
``<out>/rounds.jsonl``：每轮一行——门禁、实测/预测分数、形状指标、适配状态与决策。
``<out>/session.json``：plan、设备回读、适配政策、锁记录、状态迁移时间线、结论。
``<out>/session/``：闭环会话数据集（``manifest.json`` + ``sample_XXXX.npz``），
可直接 ``fit --dataset`` 离线复算。

已知停滞风险
------------
``candidate_policy=auto`` 下被拒的候选会把 SLM 送回已确认相位，若此时 ``forward``
仍是同一个冻结前向，下一轮候选会**与上一轮逐字节相同**（2026-11-28 实测 8 轮
里 7 轮如此）。所以本脚本默认 ``--reject-duplicate-candidates``：命中即不下发、
只发 ``duplicate_candidate`` 事件；连续命中 ``--max-consecutive-duplicate-candidates``
次就 STOPPED 转人工，而不是静默烧完轮次。要真正跑满 10 轮，政策参数必须让
``forward`` 每 1–2 轮就能晋级一次（见 ``--min-train-rows`` / ``--validation-every``）。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from ao_shaping.gui.slm.closed_loop_shaping import (
    AdaptationPolicy,
    ClosedLoopConfig,
    ClosedLoopRunner,
    LoopEvent,
    OnlineTransferAdapter,
    analysis_grid,
    target_field,
)

logger = logging.getLogger(__name__)

ROUNDS_SCHEMA = "mil_transfer_rounds/rounds/1"
SESSION_SCHEMA = "mil_transfer_rounds/session/1"
LOCK_POLL_S = 0.5

#: ``target_at`` 能画的形状（栅格样板在 ``utils.image.target.patterns``）。
RASTER_SHAPES = ("square", "triangle", "circle", "star")
#: ``target_field`` 直接按解析式画的形状，用半宽/半高给尺寸（像素）。
FIELD_SHAPES = ("rect", "ring")
ALL_SHAPES = RASTER_SHAPES + FIELD_SHAPES

#: 检查点缺失时退回的实测质心（2026-11-24 光路探针，见
#: ``data/runs/20261124_133208_gui_device_smoke/optical_path_record.json``）。
FALLBACK_CENTRE = (1228.0, 1107.0)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


# --------------------------------------------------------------------------- #
# 检查点与几何
# --------------------------------------------------------------------------- #


def _checkpoint_file(checkpoint: str | Path) -> Path | None:
    path = Path(checkpoint).expanduser()
    if path.is_dir():
        path = path / "frozen_parameters.json"
    return path if path.is_file() else None


def checkpoint_parameters(checkpoint: str | Path) -> dict[str, Any]:
    """读冻结检查点字典；文件缺失/不可解析返回空字典（不要吞掉「不存在」）。"""
    path = _checkpoint_file(checkpoint)
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def checkpoint_grid_size(checkpoint: str | Path) -> int | None:
    """从冻结检查点读 ``grid_size``；缺失返回 ``None``。

    ``FrozenDefocusForward`` 按检查点的 ``grid_size`` 构建 SLM 控制网格，
    ``refine_phase`` 喂给它的相位必须同尺寸，否则第一轮候选就 shape 失配。
    """
    try:
        value = int(checkpoint_parameters(checkpoint).get("grid_size", 0))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def checkpoint_origin(checkpoint: str | Path) -> tuple[float, float] | None:
    """冻结模型的光斑原点（CCD 像素）；缺失返回 ``None``。"""
    origin = checkpoint_parameters(checkpoint).get("origin")
    try:
        return (float(origin[0]), float(origin[1]))
    except (TypeError, ValueError, IndexError):
        return None


def resolve_centre(args: argparse.Namespace) -> tuple[tuple[float, float], str]:
    """分析窗口中心：CLI 显式 > 检查点 origin > 光路探针兜底。"""
    has_x = args.centre_x is not None
    has_y = args.centre_y is not None
    if has_x != has_y:
        raise ValueError("--centre-x 与 --centre-y 必须同时给出")
    if has_x and has_y:
        centre = (float(args.centre_x), float(args.centre_y))
        if not all(np.isfinite(v) for v in centre):
            raise ValueError("中心坐标必须有限")
        return centre, "cli"
    origin = checkpoint_origin(args.checkpoint)
    if origin is not None:
        return origin, "checkpoint_origin"
    return FALLBACK_CENTRE, "contract_fallback"


# --------------------------------------------------------------------------- #
# 目标场
# --------------------------------------------------------------------------- #


def build_target(
    xy: np.ndarray,
    shape: str,
    centre: tuple[float, float],
    side: float,
) -> np.ndarray:
    """在模型网格上生成目标场（1 在目标内）。

    ``square`` / ``triangle`` / ``circle`` / ``star`` 走
    ``multishape_objective.target_at`` 的栅格样板（与 pilot 同一套形状口径）；
    ``rect`` / ``ring`` 走解析式 ``target_field``，半宽/半高取 ``side / 2``。
    """
    if shape in FIELD_SHAPES:
        return target_field(
            xy,
            centre_xy=centre,
            half_width=float(side) / 2.0,
            half_height=float(side) / 2.0,
            shape=shape,
        )
    if shape not in RASTER_SHAPES:
        raise ValueError(f"未知形状 {shape!r}，可选：{', '.join(ALL_SHAPES)}")
    from ao_shaping.algorithm.signal_processing.multishape_objective import target_at

    return np.asarray(target_at(xy, shape, centre, float(side)), dtype=np.float64)


def target_summary(xy: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    """目标场的尺寸与覆盖率，供 plan 复核「目标是不是落在空白区」。"""
    grid = np.asarray(target)
    inside = int(np.count_nonzero(grid > 0.5))
    return {
        "grid_shape": list(np.asarray(xy).shape[:2]),
        "target_shape": list(grid.shape),
        "target_pixels": int(grid.size),
        "target_inside": inside,
        "target_coverage": round(inside / float(grid.size), 6) if grid.size else 0.0,
        "target_mean": float(np.mean(grid)) if grid.size else 0.0,
    }


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #


def build_policy(args: argparse.Namespace) -> AdaptationPolicy:
    return AdaptationPolicy(
        min_train_rows=int(args.min_train_rows),
        min_validation_rows=int(args.min_validation_rows),
        refit_every=int(args.refit_every),
        promotion_margin=float(args.promotion_margin),
        iterations=int(args.fit_iterations),
        lr=float(args.fit_lr),
        adaptation=str(args.adaptation),
    )


def build_config(
    args: argparse.Namespace,
    xy: np.ndarray,
    target: np.ndarray,
    centre: tuple[float, float],
    centre_source: str,
) -> ClosedLoopConfig:
    grid_size = int(args.grid_size)
    ckpt_grid = checkpoint_grid_size(args.checkpoint)
    if ckpt_grid is not None and ckpt_grid != grid_size:
        logger.info(
            "start_phase 网格从 checkpoint grid_size=%d 对齐（--grid-size=%d 忽略）",
            ckpt_grid,
            grid_size,
        )
        grid_size = ckpt_grid
    if grid_size < 8:
        raise ValueError(f"SLM 控制网格异常：{grid_size}")
    return ClosedLoopConfig(
        xy=xy,
        target=target,
        start_phase=np.zeros((grid_size, grid_size), dtype=np.float64),
        max_rounds=int(args.max_rounds),
        # 整场无人值守：门禁失败由 runner 自己回滚，不做人工确认。
        candidate_policy="auto",
        auto_accept_margin=float(args.auto_accept_margin),
        max_consecutive_gate_failures=int(args.max_consecutive_gate_failures),
        max_rounds_without_improvement=int(args.max_rounds_without_improvement),
        step_iterations=int(args.step_iterations),
        step_lr=float(args.step_lr),
        max_step_rad=float(args.max_step_rad),
        phase_rms_cap=float(args.phase_rms_cap),
        adapt=True,
        exposure_ms=float(args.exposure_ms),
        auto_expose=bool(args.auto_expose),
        auto_expose_target_fraction=float(args.auto_expose_target_fraction),
        auto_expose_max_steps=int(args.auto_expose_max_steps),
        auto_expose_band=float(args.auto_expose_band),
        validation_every=int(args.validation_every),
        register_rejected_samples=bool(args.register_rejected_samples),
        reject_duplicate_candidates=bool(args.reject_duplicate_candidates),
        max_consecutive_duplicate_candidates=int(args.max_consecutive_duplicate_candidates),
    )


def session_dir(args: argparse.Namespace) -> Path:
    return Path(args.session_dir).expanduser() if args.session_dir else Path(args.out) / "session"


def adapter_inputs_error(args: argparse.Namespace) -> str | None:
    """适配输入校验：必须在占设备之前拦下（占设备后才发现等于白烧一轮）。"""
    checkpoint = Path(args.checkpoint).expanduser()
    if _checkpoint_file(checkpoint) is None:
        return f"checkpoint 不存在或不是 frozen_parameters.json：{checkpoint}"
    if checkpoint_grid_size(checkpoint) is None:
        return f"checkpoint 缺 grid_size：{checkpoint}"
    # seed_from_source() 读 <source>/manifest.json，source 必须是目录，不是 npz 文件。
    dataset = Path(args.source_dataset).expanduser()
    if not dataset.is_dir():
        return f"source_dataset 不是目录（应含 manifest.json）：{dataset}"
    manifest = dataset / "manifest.json"
    if not manifest.is_file():
        return f"source_dataset 缺 manifest.json：{manifest}"
    try:
        rows = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"manifest.json 解析失败：{exc}"
    labels = {str(row.get("label")) for row in rows}
    if "reference_start" not in labels:
        return f"source_dataset 缺 reference_start 行：{dataset}"
    for axis in ("x", "y"):
        for size in (64, 128):
            negative = f"ramp_{axis}_{size}_-1"
            if negative not in labels:
                return f"source_dataset 缺负 ramp：{negative}"
    target_dir = session_dir(args)
    if (target_dir / "manifest.json").is_file():
        return (
            f"会话目录已有 manifest.json：{target_dir}；"
            "追加会重写 manifest 丢旧行，请换一个新的 --out/--session-dir"
        )
    return None


def plan_doc(
    args: argparse.Namespace,
    config: ClosedLoopConfig,
    xy: np.ndarray,
    target: np.ndarray,
    centre: tuple[float, float],
    centre_source: str,
) -> dict[str, Any]:
    policy = build_policy(args)
    summary = target_summary(xy, target)
    return {
        "schema": SESSION_SCHEMA,
        "mode": "plan",
        "execute": False,
        "out": str(Path(args.out).expanduser().resolve()),
        "session_dir": str(session_dir(args).resolve()),
        "goal": "transfer 模型在环：逐轮可微求相位 → 下发 → 采集 → 重拟合",
        "target": {
            "shape": args.shape,
            "side_px": float(args.side),
            "centre_xy": [float(centre[0]), float(centre[1])],
            "centre_source": centre_source,
            "span": int(args.span),
            **summary,
        },
        "config": {
            "grid_size": int(config.start_phase.shape[0]),
            "grid_size_cli": int(args.grid_size),
            "max_rounds": config.max_rounds,
            "exposure_ms": config.exposure_ms,
            "candidate_policy": config.candidate_policy,
            "auto_accept_margin": config.auto_accept_margin,
            "step_iterations": config.step_iterations,
            "step_lr": config.step_lr,
            "max_step_rad": config.max_step_rad,
            "phase_rms_cap": config.phase_rms_cap,
            "validation_every": config.validation_every,
            "register_rejected_samples": config.register_rejected_samples,
            "reject_duplicate_candidates": config.reject_duplicate_candidates,
            "max_consecutive_duplicate_candidates": config.max_consecutive_duplicate_candidates,
            "max_consecutive_gate_failures": config.max_consecutive_gate_failures,
            "max_rounds_without_improvement": config.max_rounds_without_improvement,
        },
        "policy": {
            "min_train_rows": policy.min_train_rows,
            "min_validation_rows": policy.min_validation_rows,
            "refit_every": policy.refit_every,
            "promotion_margin": policy.promotion_margin,
            "iterations": policy.iterations,
            "lr": policy.lr,
            "adaptation": policy.adaptation,
        },
        "adapter": {
            "checkpoint": str(Path(args.checkpoint).expanduser()),
            "source_dataset": str(Path(args.source_dataset).expanduser()),
            "span": int(args.span),
            "compute_device": args.compute_device,
            "error": adapter_inputs_error(args),
        },
        "device": {
            "slm_number": int(args.slm_number),
            "wavelength": args.wavelength,
            "camera": args.camera,
            "cam_id": args.cam_id,
            "settle_s": float(args.settle_s),
            "discard_frames": int(args.discard_frames),
            "exposure_ms": float(args.exposure_ms),
            "auto_expose": bool(config.auto_expose),
            "auto_expose_target_fraction": float(config.auto_expose_target_fraction),
            "auto_expose_max_steps": int(config.auto_expose_max_steps),
            "auto_expose_band": float(config.auto_expose_band),
        },
        "wait_until_idle_s": float(args.wait_until_idle),
        "post_acquire_delay_s": float(args.post_acquire_delay_s),
        "stop_conditions": [
            f"连续 {config.max_consecutive_gate_failures} 轮帧门禁未通过 → FAULT",
            f"连续 {config.max_rounds_without_improvement} 轮未被接受 → STOPPED",
            f"连续 {config.max_consecutive_duplicate_candidates} 次候选与已被拒相位相同 → STOPPED",
            f"达到 {config.max_rounds} 轮 → STOPPED（保持当前相位）",
        ],
    }


# --------------------------------------------------------------------------- #
# 设备锁
# --------------------------------------------------------------------------- #


def acquire_device_lock(wait_s: float) -> Any | None:
    """拿 ``DeviceLock.default()``，最多轮询 ``wait_s`` 秒。"""
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    lock = DeviceLock.default()
    deadline = time.monotonic() + max(0.0, float(wait_s))
    warned = False
    while True:
        if lock.acquire(timeout=0.0):
            return lock
        if not warned:
            logger.warning("bench 设备锁被占用，最多等待 %.1fs", wait_s)
            warned = True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(LOCK_POLL_S, remaining))


def release_device_lock(lock: Any, record: dict[str, Any]) -> None:
    """在 ``finally`` 里释放；释放失败只是证据，不改变退出码。"""
    acquired = record.get("acquired_utc")
    if acquired is not None:
        record["held_s"] = round(
            (datetime.now(timezone.utc) - datetime.fromisoformat(str(acquired))).total_seconds(),
            3,
        )
    try:
        lock.release()
        record["released"] = True
    except Exception as exc:  # policy: 释放失败只记录
        record["released"] = False
        record["release_error"] = repr(exc)
    record["released_utc"] = _utc_now()


# --------------------------------------------------------------------------- #
# 证据
# --------------------------------------------------------------------------- #


class Timeline:
    """把 runner 事件与轮次记录串成可审时间线（门禁失败轮也留证）。"""

    def __init__(self) -> None:
        self._origin: float | None = None
        self.events: list[dict[str, Any]] = []
        self.round_records: dict[str, Any] = {}

    def _stamp(self) -> float:
        now = time.perf_counter()
        if self._origin is None:
            self._origin = now
        return round((now - self._origin) * 1000.0, 3)

    def on_event(self, event: LoopEvent) -> None:
        payload = event.payload
        entry: dict[str, Any] = {
            "t_ms": self._stamp(),
            "kind": event.kind,
            "state": event.state.value if event.state is not None else None,
        }
        if isinstance(payload, str):
            entry["note"] = payload
        elif event.kind == "adaptation":
            # ``status`` 之外的 detail 是唯一能说明「为什么没晋级」的字段。
            entry["adaptation"] = {
                "status": getattr(payload, "status", None),
                "detail": getattr(payload, "detail", None),
                "validation_score": getattr(payload, "validation_score", None),
                "incumbent_score": getattr(payload, "incumbent_score", None),
                "train_rows": getattr(payload, "train_rows", None),
                "validation_rows": getattr(payload, "validation_rows", None),
            }
        elif event.kind == "duplicate_candidate":
            entry["duplicate"] = payload
        self.events.append(entry)
        if event.kind == "round" and getattr(payload, "phase_id", None) is not None:
            self.round_records[str(payload.phase_id)] = payload


def _as_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def round_row(record: Any) -> dict[str, Any]:
    """``RoundRecord`` → 一行可 JSON 化的证据。"""
    metrics = record.metrics or {}
    return {
        "schema": ROUNDS_SCHEMA,
        "round_index": int(record.round_index),
        "phase_id": str(record.phase_id),
        "frame_id": int(record.frame_id),
        "exposure_ms": _as_float(record.exposure_ms),
        "decision": record.decision,
        "adaptation": record.adaptation,
        "gate_ok": bool(record.gate.ok),
        "gate_reasons": list(record.gate.reasons),
        "peak": _as_float(record.gate.peak),
        "full_scale": _as_float(record.gate.full_scale),
        "saturation_pixels": int(record.gate.saturation_pixels),
        "centroid_xy": (
            [float(v) for v in record.gate.centroid_xy]
            if record.gate.centroid_xy is not None
            else None
        ),
        "measured_score": _as_float(record.measured_score),
        "predicted_score": _as_float(record.predicted_score),
        "phase_step_rms": _as_float(record.phase_step_rms),
        "window_fraction": _as_float(record.window_fraction),
        # 形状指标原样落盘：cv / correlation / relative_l2 / ee_roi 都在这里。
        "metrics": {str(k): _as_float(v) for k, v in sorted(metrics.items())},
        "note": record.note,
    }


def write_evidence(out_dir: Path, rows: Sequence[dict[str, Any]], session: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "rounds.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (out_dir / "session.json").write_text(
        json.dumps(session, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _default_checkpoint() -> str:
    return str(ROOT / "data" / "slm_models" / "22030108" / "latest" / "frozen_parameters.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "transfer 模型在环闭环整形（可微求相位 → 下发 → 采集 → 重拟合）；"
            "无 --execute 为 plan-only，不占设备。"
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--out", required=True, help="证据目录（--execute 时创建）")
    parser.add_argument("--execute", action="store_true", help="真正占用 SLM/CCD 运行")
    parser.add_argument("--max-rounds", type=int, default=10, help="闭环轮数（默认 10）")
    parser.add_argument("--shape", default="square", choices=ALL_SHAPES, help="目标形状")
    parser.add_argument("--side", type=float, default=80.0, help="目标边长/直径（CCD 像素）")
    parser.add_argument(
        "--span",
        type=int,
        default=160,
        help="分析窗口半宽（像素，采样步长 2）：与 pilot/fit 的 span 同义；默认 160 取实测瞳区口径（R=262 → span=524）",
    )
    # 兜底控制网格固定 384：术语表 T-85 把它钉为「历史复现用控制网格」，
    # 与实测瞳区口径（span=524）无关；有 checkpoint 时按其 grid_size 覆盖（见 build_config）。
    parser.add_argument("--grid-size", type=int, default=384, help="无检查点时的兜底控制网格")
    parser.add_argument("--centre-x", type=float, default=None, help="分析窗口中心 x（默认取检查点 origin）")
    parser.add_argument("--centre-y", type=float, default=None, help="分析窗口中心 y（默认取检查点 origin）")
    # 曝光默认取 pilot 已验证的 0.2 ms（12-bit，full_scale 4095，整形目标比点目标更散）。
    parser.add_argument("--exposure-ms", type=float, default=0.2)
    parser.add_argument(
        "--auto-expose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="开场在起点相位下收放曝光，把峰值定到目标带内（默认开）",
    )
    parser.add_argument("--auto-expose-target-fraction", type=float, default=0.80)
    parser.add_argument("--auto-expose-max-steps", type=int, default=6)
    parser.add_argument("--auto-expose-band", type=float, default=0.15)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--wavelength", type=int, default=1064)
    parser.add_argument("--camera", default="daheng")
    parser.add_argument("--cam-id", default=0)
    parser.add_argument("--settle-s", type=float, default=0.15)
    parser.add_argument("--discard-frames", type=int, default=3)
    parser.add_argument("--wait-until-idle", type=float, default=300.0, help="等设备空闲的秒数，0 = 不等待")
    parser.add_argument(
        "--post-acquire-delay-s",
        type=float,
        default=0.0,
        help=(
            "拿到设备锁后、构造并打开 SLM/CCD 前先睡的秒数；"
            "用于「背对背 open/close 间隔 ≥200 s」纪律（排队接在别的硬件会话后面时设 210）"
        ),
    )
    # 适配输入
    parser.add_argument("--checkpoint", default=_default_checkpoint(), help="冻结 transfer 检查点")
    parser.add_argument("--source-dataset", required=True, help="开场标定数据集（含 reference/ramp）")
    parser.add_argument("--session-dir", default=None, help="闭环会话目录（默认 <out>/session）")
    parser.add_argument("--compute-device", default="auto", help="拟合/候选用的 torch 设备（auto/cpu/cuda）")
    # 适配政策：10 轮节奏比库里的保守默认更紧（默认值用于 GUI 长跑，不适合 10 轮）。
    parser.add_argument("--min-train-rows", type=int, default=2)
    parser.add_argument("--min-validation-rows", type=int, default=1)
    parser.add_argument("--refit-every", type=int, default=1)
    parser.add_argument("--promotion-margin", type=float, default=0.0)
    parser.add_argument("--fit-iterations", type=int, default=40)
    parser.add_argument("--fit-lr", type=float, default=0.01)
    parser.add_argument("--adaptation", default="alignment", help="configure_adaptation 的释放范围")
    # 候选求解
    parser.add_argument("--step-iterations", type=int, default=60)
    parser.add_argument("--step-lr", type=float, default=0.02)
    parser.add_argument("--max-step-rad", type=float, default=0.35)
    parser.add_argument("--phase-rms-cap", type=float, default=0.2)
    # 门禁与接受
    parser.add_argument("--validation-every", type=int, default=2, help="每 N 个被接受轮留一轮做验证")
    parser.add_argument("--auto-accept-margin", type=float, default=0.0)
    parser.add_argument(
        "--register-rejected-samples",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="门禁通过但被拒的轮也登记样本（MIL 收集口径，默认开）",
    )
    parser.add_argument(
        "--reject-duplicate-candidates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="候选与本场已被拒相位相同则不下发（默认开）",
    )
    parser.add_argument("--max-consecutive-duplicate-candidates", type=int, default=3)
    parser.add_argument("--max-consecutive-gate-failures", type=int, default=3)
    parser.add_argument("--max-rounds-without-improvement", type=int, default=6)
    parser.add_argument("--log-level", default="INFO", help="logging 级别")
    return parser


def _default_bench_factory(args: argparse.Namespace) -> Callable[[], Any]:
    def factory() -> Any:
        from ao_shaping.gui.slm.closed_loop_bench import HardwareBench

        return HardwareBench(
            slm_number=int(args.slm_number),
            wavelength=int(args.wavelength),
            camera_type=str(args.camera),
            cam_id=args.cam_id,
            exposure_ms=float(args.exposure_ms),
            settle_s=float(args.settle_s),
            discard_frames=int(args.discard_frames),
        )

    return factory


def _default_adapter_factory(args: argparse.Namespace) -> Callable[[np.ndarray], Any]:
    policy = build_policy(args)

    def factory(grid: np.ndarray) -> Any:
        del grid  # adapter.forward 自己按 span 建网格
        return OnlineTransferAdapter(
            checkpoint=args.checkpoint,
            session_dir=session_dir(args),
            span=int(args.span),
            device=None if args.compute_device == "auto" else args.compute_device,
            policy=policy,
            source_dataset=args.source_dataset,
        )

    return factory


def main(
    argv: Sequence[str] | None = None,
    *,
    bench_factory: Callable[[], Any] | None = None,
    adapter_factory: Callable[[np.ndarray], Any] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        centre, centre_source = resolve_centre(args)
        xy = analysis_grid(centre, int(args.span))
        if int(args.span) < 20 or int(args.span) % 2:
            raise ValueError("--span 必须为偶数且 >= 20（与 fit --span 同一约束）")
        if float(args.side) <= 0 or not np.isfinite(float(args.side)):
            raise ValueError("--side 必须是有限正数")
        target = build_target(xy, str(args.shape), centre, float(args.side))
        summary = target_summary(xy, target)
        if summary["target_inside"] == 0:
            raise ValueError(
                f"目标在分析窗口内一个点都没覆盖：centre={centre} side={args.side} span={args.span}"
            )
        config = build_config(args, xy, target, centre, centre_source)
        plan = plan_doc(args, config, xy, target, centre, centre_source)
    except ValueError as exc:
        logger.error("配置无效，未占用设备：%s", exc)
        return 2

    if not args.execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    problem = adapter_inputs_error(args)
    if problem is not None:
        logger.error("适配输入校验失败，未占用设备：%s", problem)
        return 2

    if bench_factory is None:
        bench_factory = _default_bench_factory(args)
    if adapter_factory is None:
        adapter_factory = _default_adapter_factory(args)

    lock_record: dict[str, Any] = {
        "acquired_utc": None,
        "released_utc": None,
        "released": None,
        "release_error": None,
        "held_s": None,
    }
    lock = acquire_device_lock(args.wait_until_idle) if args.wait_until_idle > 0 else None
    if args.wait_until_idle > 0 and lock is None:
        logger.error("等待设备空闲超时，未启动闭环")
        return 3
    if lock is not None:
        lock_record["acquired_utc"] = _utc_now()
    # 背对背 open/close 间隔纪律：持锁空等，避免别的车道在"释放→我开启"之间插队
    # 把间隔压到 200 s 以下（实测会把 SLM #1 驱动板打到假死，只能手动重启）。
    if args.post_acquire_delay_s > 0:
        logger.info(
            "拿到设备锁后先等 %.1fs 再开设备（背对背 open/close 间隔纪律）",
            args.post_acquire_delay_s,
        )
        time.sleep(float(args.post_acquire_delay_s))

    started_utc = _utc_now()
    timeline = Timeline()
    summary_obj: Any = None
    bench_info: dict[str, Any] = {}
    adapter_info: dict[str, Any] = {}
    exit_code = 0
    try:
        adapter = adapter_factory(xy)
        bench = bench_factory()
        runner = ClosedLoopRunner(
            bench,
            config=config,
            forward=None,
            adapter=adapter,
            on_event=timeline.on_event,
            on_frame=None,
        )
        summary_obj = runner.run()
        bench_info = dict(bench.describe())
        state = str(
            summary_obj.state.value if hasattr(summary_obj.state, "value") else summary_obj.state
        )
        logger.info(
            "闭环结束：state=%s reason=%s rounds=%d",
            state,
            summary_obj.reason,
            len(getattr(summary_obj, "rounds", ())),
        )
        if state.upper() not in {"COMPLETED", "STOPPED"}:
            exit_code = 4
    except Exception as exc:  # policy: 现场异常要落盘再退出，不能静默
        logger.exception("闭环执行异常：%s", exc)
        exit_code = 5
    finally:
        if lock is not None:
            release_device_lock(lock, lock_record)

    # 适配侧结论：种子是否成功、累计行数、晋级过的检查点。
    try:
        adapter_info = {
            "seeded": bool(getattr(adapter, "seeded", False)),
            "seed_error": getattr(adapter, "seed_error", None),
            "session_dir": str(getattr(adapter, "session_dir", session_dir(args))),
            "counts": list(adapter.counts()) if hasattr(adapter, "counts") else None,
        }
    except Exception as exc:  # 适配摘要失败不该毁掉已采证据
        adapter_info = {"error": repr(exc)}

    # 门禁失败轮不进 summary.rounds；用 timeline.round_records 补齐。
    records_by_id: dict[str, Any] = {}
    if summary_obj is not None:
        for record in getattr(summary_obj, "rounds", ()):
            records_by_id[str(record.phase_id)] = record
    records_by_id.update(timeline.round_records)
    rows = [round_row(records_by_id[key]) for key in sorted(records_by_id)]

    best_phase = getattr(summary_obj, "best_phase", None) if summary_obj is not None else None
    applied_phase = (
        getattr(summary_obj, "applied_phase", None) if summary_obj is not None else None
    )
    session: dict[str, Any] = {
        "schema": SESSION_SCHEMA,
        "mode": "execute",
        "started_utc": started_utc,
        "finished_utc": _utc_now(),
        "exit_code": exit_code,
        "plan": plan,
        "device": bench_info,
        "adapter": adapter_info,
        "lock": lock_record,
        "state": (
            str(
                summary_obj.state.value
                if hasattr(summary_obj.state, "value")
                else summary_obj.state
            )
            if summary_obj is not None
            else None
        ),
        "reason": getattr(summary_obj, "reason", None) if summary_obj is not None else None,
        "best_score": _as_float(getattr(summary_obj, "best_score", None)),
        "applied_score": _as_float(getattr(summary_obj, "applied_score", None)),
        "best_phase_sha256": _phase_digest(best_phase),
        "applied_phase_sha256": _phase_digest(applied_phase),
        "rounds_recorded": len(rows),
        "timeline": timeline.events,
    }
    write_evidence(Path(args.out).expanduser(), rows, session)
    return exit_code


def _phase_digest(phase: Any) -> str | None:
    if phase is None:
        return None
    import hashlib

    array = np.ascontiguousarray(np.asarray(phase, dtype=np.float64))
    return hashlib.sha256(array.tobytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
