"""零相位参考帧重试采集执行器（2026-11-27；默认只打印实验清单）。

依据 ``data/debug/model_refit_20261127/anchor_normalization_audit_20261127.json`` 的
``retry_protocol``（用户已授权一次重试采集）：上一轮
``scripts/slm/zero_phase_recapture_20261127.py`` 采集的 27 帧里光强首末差 −29.9%、
burst 内帧间离散最大 25.6%，总判定 INCONCLUSIVE。重试协议把帧数、锚帧交错、曝光与
光强门写死：

* 3 个 burst；每 burst 7 个零相位帧（分 4+3 两段），3 个锚帧块（每块 1 帧
  ``ramp_x_64_1`` + 1 帧 ``ramp_y_64_1``），锚帧与零帧秒级交错；
* 每 burst 顺序：预检 ``verify_light`` → 锚块 → 零段 → 锚块 → 零段 → 锚块 → 后检；
  仅第 1 个 burst 的预检作预热，不进入光强门；
* 锚帧相位在 128 SLM 控制网格上按 ``transfer.capture.probes`` 同一定义生成：控制坐标
  按面板像素缩放（``mgrid * 1920/128``），相位 ``2π·xx/64`` / ``2π·yy/64``（即
  ``ramp_x_64_1`` / ``ramp_y_64_1``）；``cap.to_panel`` 铺成 1920×1200、每格 15 px
  台阶。落盘 ``model_phase`` 就是这张 128 控制网格（判据脚本按
  ``repeat(model_phase, 15)[:1200]`` 与 ``panel_phase`` 交叉校验）；
* 曝光：种子 0.06 ms，``adapt_exposure`` 定到峰值 fraction≈0.45，落在 0.05–0.07 ms
  带内整段冻结；0.16 ms 禁用（该档 probe 已达 91% 满量程、出现压缩）；
* 采集期光强门（硬门，不达即中止）：预热读数排除后，``verify_light`` 首末差 ≤10%、
  首检后相邻差 ≤10%，每 burst 零帧组内相对极差 ≤10%（``(max−min)/min``）。

本脚本默认 **plan-only**：只打印帧序列、曝光协议、光强门阈值与占用估计，不打开任何
设备。``--execute`` 才等设备、持整把 ``DeviceLock``、采集并落盘；``--self-check``
离线自检（合成 manifest、相位重建、帧数对表、光强门判定，不打开设备）。

硬件流程全部复用生产原语，不重新实现：``transfer.capture`` 的 ``to_panel`` /
``verify_light`` / ``exposure_setter`` / ``LightGuard`` / ``clock``、
``panel.focus_probe.adapt_exposure``、``panel.exposure_adapt.robust_peak``、
``kernels.device_mutex`` 的 ``wait_until_idle`` / ``DeviceLock``。

输出目录必须不存在（``mkdir(exist_ok=False)``，存在则 exit 2），布局沿用
``transfer.capture``：``manifest.json``（逐块记录，``full_scale=4095``）、
``sample_XXXX.npz``（``raw_frames`` / ``frame`` / ``model_phase`` / ``panel_phase`` /
``panel_gray`` / ``exposure_probe_frames``）、``config.json``、``light_check_*.json``，
另写 ``retry_recapture_record.json``。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO_ROOT
    / "data"
    / "debug"
    / "model_refit_20261127"
    / "zero_phase_recapture_retry_1"
)

SCHEMA = "ao_shaping.model_refit.zero_phase_recapture_retry/1"
AUDIT_JSON = "data/debug/model_refit_20261127/anchor_normalization_audit_20261127.json"

# ---- 协议常量：与 retry_protocol 逐条对应，改这些等于改协议 ------------------ #
BURST_COUNT = 3
ZERO_FRAMES_PER_BURST = 7  # 分 4+3 两段，锚块夹在中间
ANCHOR_BLOCKS_PER_BURST = 3
ANCHOR_FRAMES_PER_BLOCK = 2  # 1 帧 ramp_x_64_1 + 1 帧 ramp_y_64_1
ANCHOR_AXES = ("x", "y")
ANCHOR_PERIOD = 64
ANCHOR_GRID = 128  # SLM 控制网格；to_panel 后每格 15 px（1920 // 128）
MODEL_GRID = 128  # 落盘 model_phase = 同一控制网格，panel = repeat(model, 15)[:1200]

EXPOSURE_SEED_MS = 0.06
EXPOSURE_TARGET_FRACTION = 0.45
EXPOSURE_PREFERRED_MS = (0.05, 0.07)
EXPOSURE_FORBIDDEN_MS = 0.16
EXPOSURE_READBACK_TOL_MS = 0.0005  # 0.5 µs

GATE_VERIFY_START_END_REL = 0.10
GATE_VERIFY_ADJACENT_REL = 0.10
GATE_INTRA_BURST_REL = 0.10
GATE_WARMUP_LABEL = "verify_light_1_pre"

VERIFY_LIGHT_RUNGS_MS = (0.05, 0.07)  # 预检两档都留在 0.05–0.07 带内，绝不碰 0.16
BIT_DEPTH = 12
FULL_SCALE_EXPECTED = 4095.0
NEAR_SATURATION = 0.90
SETTLE_S = 0.6

# 占用估计用的固定开销（秒）；与 2026-11-27 model_refit 采集会话同一量级。
OPEN_SDK_S = 8.0
VERIFY_LIGHT_S = 6.0
ADAPT_EXPOSURE_S = 20.0
FRAME_READ_S = 0.12
NPZ_SAVE_S = 0.8
RELEASE_S = 2.0
DIAGNOSTIC_READS = 2  # 锚帧饱和度预检 + 零相位信噪比；不进入 manifest 帧数


class LightGateViolation(RuntimeError):
    """采集期光强前置门不通过：立即中止并标 ``aborted_light_gate``。"""

    def __init__(self, gate: str, detail: dict[str, Any]) -> None:
        self.gate = gate
        self.detail = detail
        super().__init__(
            f"光强门 {gate} 不通过: {json.dumps(detail, ensure_ascii=False)}"
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _anchor_grid(axis: str, size: int = ANCHOR_GRID) -> np.ndarray:
    """与 ``transfer.capture.probes`` 的 ``ramp_x_64_1`` / ``ramp_y_64_1`` 同一定义。

    控制坐标按面板像素缩放（``mgrid * 1920/size``），所以 128 网格上
    ``2π·coord/64`` 的相位周期是 64 个面板像素，``to_panel`` 后成为 15 px 台阶；
    这正是判据脚本 ``mandatory_judge_fix`` 认定的实际显示相位。
    """
    if axis not in ANCHOR_AXES:
        raise ValueError(f"锚帧轴只能是 {ANCHOR_AXES}，实际 {axis!r}")
    yy, xx = np.mgrid[:size, :size] * (1920 / size)
    coord = xx if axis == "x" else yy
    return np.float32(2 * np.pi * coord / ANCHOR_PERIOD)


def _phase_grid(kind: str, axis: str | None = None) -> np.ndarray:
    if kind == "zero":
        return np.zeros((ANCHOR_GRID, ANCHOR_GRID), np.float32)
    if kind == "anchor":
        if axis is None:
            raise ValueError("锚帧相位必须指定 axis")
        return _anchor_grid(axis)
    raise ValueError(f"unknown phase kind: {kind}")


def _model_phase(grid: np.ndarray) -> np.ndarray:
    """落盘 ``model_phase``：SLM 控制网格本身（判据脚本按 ``repeat(..., 15)`` 铺）。

    判据脚本 ``_displayed_phase`` / 交叉校验都假定 ``model_phase`` 就是 SLM 收到的
    控制网格、面板是它的 ``1920 // cells`` 像素块重复；这里必须原样返回，不能抽样
    或块均值，否则 ``panel_phase`` 与 ``repeat(model_phase, 15)`` 对不上。
    """
    grid = np.asarray(grid, dtype=np.float32)
    if grid.shape != (MODEL_GRID, MODEL_GRID):
        raise ValueError(f"控制网格 {grid.shape} 不等于 {MODEL_GRID}×{MODEL_GRID}")
    return grid


def build_sequence() -> list[dict[str, Any]]:
    """构造帧序列：预检 → 锚块 → 零段 → 锚块 → 零段 → 锚块 → 后检，×bursts。"""
    first_zero = (ZERO_FRAMES_PER_BURST + 1) // 2
    second_zero = ZERO_FRAMES_PER_BURST - first_zero
    sequence: list[dict[str, Any]] = []
    for burst in range(1, BURST_COUNT + 1):
        sequence.append(
            {
                "kind": "verify_light",
                "role": "pre",
                "burst": burst,
                "label": f"verify_light_{burst}_pre",
                "frames": 0,
                "warmup": burst == 1,
            }
        )
        for block in range(1, ANCHOR_BLOCKS_PER_BURST + 1):
            side = ("pre", "mid", "post")[block - 1]
            for axis in ANCHOR_AXES:
                sequence.append(
                    {
                        "kind": "frames",
                        "role": "anchor",
                        "phase": "anchor",
                        "axis": axis,
                        "block": block,
                        "side": side,
                        "burst": burst,
                        "label": f"anchor_{burst}_b{block}_{axis}",
                        "frames": 1,
                    }
                )
            if block == 1:
                sequence.append(
                    {
                        "kind": "frames",
                        "role": "zero",
                        "phase": "zero",
                        "axis": None,
                        "segment": "a",
                        "side": "mid",
                        "burst": burst,
                        "label": f"zero_{burst}_a",
                        "frames": first_zero,
                    }
                )
            elif block == 2:
                sequence.append(
                    {
                        "kind": "frames",
                        "role": "zero",
                        "phase": "zero",
                        "axis": None,
                        "segment": "b",
                        "side": "mid",
                        "burst": burst,
                        "label": f"zero_{burst}_b",
                        "frames": second_zero,
                    }
                )
        sequence.append(
            {
                "kind": "verify_light",
                "role": "post",
                "burst": burst,
                "label": f"verify_light_{burst}_post",
                "frames": 0,
                "warmup": False,
            }
        )
    return sequence


def count_plan(sequence: list[dict[str, Any]]) -> dict[str, int]:
    zero_frames = sum(s["frames"] for s in sequence if s["role"] == "zero")
    anchor_frames = sum(s["frames"] for s in sequence if s["role"] == "anchor")
    verify_checks = sum(1 for s in sequence if s["kind"] == "verify_light")
    blocks = sum(1 for s in sequence if s["kind"] == "frames")
    return {
        "bursts": BURST_COUNT,
        "blocks": blocks,
        "zero_frames": zero_frames,
        "anchor_frames": anchor_frames,
        "total_frames": zero_frames + anchor_frames,
        "verify_checks": verify_checks,
        "verify_checks_gated": verify_checks - 1,
    }


def estimate_duration(sequence: list[dict[str, Any]]) -> dict[str, float]:
    counts = count_plan(sequence)
    blocks = counts["blocks"]
    frames = counts["total_frames"] + DIAGNOSTIC_READS
    typical = (
        OPEN_SDK_S
        + counts["verify_checks"] * VERIFY_LIGHT_S
        + ADAPT_EXPOSURE_S
        + blocks * SETTLE_S
        + frames * FRAME_READ_S
        + blocks * NPZ_SAVE_S
        + RELEASE_S
    )
    worst = typical + ADAPT_EXPOSURE_S + NPZ_SAVE_S * blocks * 0.5
    return {
        "typical_s": round(typical, 1),
        "worst_case_s": round(worst, 1),
        "frame_read_s": FRAME_READ_S,
        "settle_per_block_s": SETTLE_S,
        "verify_light_per_check_s": VERIFY_LIGHT_S,
        "adapt_exposure_s": ADAPT_EXPOSURE_S,
    }


MANIFEST_BASE_KEYS = (
    "kind",
    "label",
    "file",
    "exposure_ms",
    "frames",
    "exposure_probe_clocks",
    "full_scale",
    "bit_depth",
    "burst",
    "side",
)


def _manifest_row(
    *,
    step: dict[str, Any],
    file: str,
    exposure_ms: float,
    per_frame: list[dict[str, Any]],
    probe_clocks: list[dict[str, Any]],
) -> dict[str, Any]:
    """按判据脚本的数据契约构造 manifest 行。

    ``kind=anchor`` 才带 ``axis`` 与 ``phase_kind=anchor``；``kind=zero`` 只有
    ``kind`` 与帧信息。``verify_light`` 不进入 manifest。
    """
    row: dict[str, Any] = {"kind": step["role"]}
    if step["role"] == "anchor":
        row["axis"] = step["axis"]
        row["phase_kind"] = "anchor"
    row.update(
        {
            "label": step["label"],
            "file": file,
            "exposure_ms": float(exposure_ms),
            "frames": per_frame,
            "exposure_probe_clocks": probe_clocks,
            "full_scale": FULL_SCALE_EXPECTED,
            "bit_depth": BIT_DEPTH,
            "burst": int(step["burst"]),
            "side": step.get("side"),
        }
    )
    return row


def _relative_change(before: float, after: float) -> float:
    if before == 0:
        return float("inf") if after != 0 else 0.0
    return abs(after - before) / abs(before)


def _verify_light_gate(
    checks: list[dict[str, Any]], *, final: bool
) -> dict[str, Any]:
    """预热外 ``verify_light`` 读数门。

    ``final=False`` 只查相邻差（逐检即时中止）；``final=True`` 追加首末差。
    """
    if not checks:
        return {"passed": None, "checks": 0}
    rates = [float(c["counts_per_ms"]) for c in checks]
    adjacent: list[dict[str, Any]] = []
    for index in range(1, len(checks)):
        rel = _relative_change(rates[index - 1], rates[index])
        adjacent.append(
            {
                "from": checks[index - 1]["label"],
                "to": checks[index]["label"],
                "relative": round(rel, 6),
            }
        )
    worst = max((item["relative"] for item in adjacent), default=0.0)
    summary: dict[str, Any] = {
        "checks": len(checks),
        "counts_per_ms": [round(rate, 4) for rate in rates],
        "adjacent": adjacent,
        "adjacent_max_rel": round(worst, 6),
        "limit_adjacent_rel": GATE_VERIFY_ADJACENT_REL,
    }
    if worst > GATE_VERIFY_ADJACENT_REL:
        worst_item = max(adjacent, key=lambda item: item["relative"])
        raise LightGateViolation(
            "verify_light_adjacent", {**summary, "failed_pair": worst_item}
        )
    if final:
        start_end = _relative_change(rates[0], rates[-1])
        summary["start_end_rel"] = round(start_end, 6)
        summary["limit_start_end_rel"] = GATE_VERIFY_START_END_REL
        if start_end > GATE_VERIFY_START_END_REL:
            raise LightGateViolation("verify_light_start_end", summary)
        summary["passed"] = True
    else:
        summary["passed"] = None
    return summary


def _zero_dispersion(rates: list[float]) -> float:
    """零帧组内的相对极差 ``(max−min)/min``；不足 2 帧返回 0。"""
    if len(rates) < 2:
        return 0.0
    low = float(min(rates))
    high = float(max(rates))
    if low <= 0:
        return float("inf")
    return (high - low) / low


def _save_block(
    out: Path,
    *,
    label: str,
    model_phase: np.ndarray,
    panel_phase: np.ndarray,
    panel_gray: np.ndarray,
    raw: np.ndarray,
    row_meta: dict[str, Any],
) -> dict[str, Any]:
    name = f"sample_{len(list(out.glob('sample_*.npz'))):04d}.npz"
    frame = np.asarray(raw, dtype=np.float64).mean(0)
    np.savez_compressed(
        out / name,
        raw_frames=raw,
        frame=frame,
        model_phase=np.asarray(model_phase, dtype=np.float32),
        panel_phase=np.asarray(panel_phase, dtype=np.float32),
        panel_gray=np.asarray(panel_gray),
        exposure_probe_frames=np.stack(raw).astype(np.uint16),
    )
    return {
        "file": name,
        "label": label,
        "exposure_ms": float(row_meta["exposure_ms"]),
        "frames": row_meta["frames"],
        "exposure_probe_clocks": row_meta["exposure_probe_clocks"],
        "frame": frame,
    }


def _prepare_camera(args: argparse.Namespace) -> Any:
    from ao_shaping.tools.slm.transfer.hardware import prepare_camera_sdk

    prepare_camera_sdk(args.camera)


def _verify_full_scale(cam: Any, requested_bit_depth: int) -> float:
    """与 ``transfer.capture._verify_capture_bit_depth`` 同语义：位深不符直接拒绝。"""
    actual = getattr(cam, "bit_depth", None)
    if actual is not None and int(actual) != int(requested_bit_depth):
        raise RuntimeError(
            f"请求位深 {requested_bit_depth}，相机回报 {actual}；拒绝用错满量程采集"
        )
    full_scale_fn = getattr(cam, "_full_scale", None)
    if full_scale_fn is None:
        return 255.0
    full_scale = float(full_scale_fn())
    if abs(full_scale - FULL_SCALE_EXPECTED) > 1.0:
        raise RuntimeError(
            f"满量程 {full_scale} 与协议 {FULL_SCALE_EXPECTED} 不符"
            "（12-bit 采集才能与 fit 阈值一致）"
        )
    return full_scale


def _acquire_lock(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    from ao_shaping.tools.kernels import device_mutex
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    budget = float(args.wait_until_idle)
    if budget <= 0:
        return None, {
            "budget_s": 0.0,
            "status": "disabled",
            "waited_s": 0.0,
            "detail": "budget=0：关闭等待与加锁（仅限确认无人使用时）",
        }
    verdict = device_mutex.wait_until_idle(
        budget,
        slm_number=int(args.slm_number),
        cam_id=int(args.cam_id),
        cam_type=str(args.camera),
        exposure_ms=float(args.exposure_ms),
        own_paths=[Path(__file__).resolve()],
    )
    info = {
        "budget_s": budget,
        "status": verdict.status,
        "waited_s": float(verdict.waited_s),
        "detail": verdict.reason or verdict.detail,
        "holder_is_me": bool(verdict.holder_is_me),
    }
    if not verdict.ok:
        raise SystemExit(
            f"设备等不来（{verdict.status}）：{verdict.reason or verdict.detail}；"
            f"当前预算 {budget:g}s"
        )
    lock = verdict.lock if verdict.lock is not None else DeviceLock.default()
    if not lock.is_locked():
        lock.acquire(timeout=0.0)
    info["acquired_utc"] = _utcnow()
    return lock, info


def build_record(args: argparse.Namespace, sequence: list[dict[str, Any]]) -> dict[str, Any]:
    counts = count_plan(sequence)
    return {
        "schema": SCHEMA,
        "created_utc": _utcnow(),
        "git_head": _git_head(),
        "script": str(Path(__file__).resolve()),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "cross_checked_with": AUDIT_JSON,
        "out": str(args.out),
        "grid_size": ANCHOR_GRID,
        "model_grid": MODEL_GRID,
        "bit_depth": BIT_DEPTH,
        "full_scale": FULL_SCALE_EXPECTED,
        "camera": args.camera,
        "cam_id": args.cam_id,
        "slm_number": args.slm_number,
        "protocol": {
            "burst_count": BURST_COUNT,
            "zero_frames_per_burst": ZERO_FRAMES_PER_BURST,
            "zero_split": [(ZERO_FRAMES_PER_BURST + 1) // 2, ZERO_FRAMES_PER_BURST // 2],
            "anchor_blocks_per_burst": ANCHOR_BLOCKS_PER_BURST,
            "anchor_frames_per_block": ANCHOR_FRAMES_PER_BLOCK,
            "anchor_phases": [
                f"ramp_{axis}_{ANCHOR_PERIOD}_1" for axis in ANCHOR_AXES
            ],
            "anchor_model_phase": (
                "model_phase = 128×128 SLM 控制网格（与 probes 同定义）；"
                "panel_phase = cap.to_panel(model_phase)，即 repeat ×15 后取 1200 行"
            ),
            "interleave": (
                "verify(pre) → anchor → zero → anchor → zero → anchor → verify(post)，"
                "仅 burst 1 的 pre 作预热"
            ),
            "exposure_seed_ms": args.exposure_ms,
            "exposure_target_fraction": EXPOSURE_TARGET_FRACTION,
            "exposure_preferred_ms": list(EXPOSURE_PREFERRED_MS),
            "exposure_forbidden_ms": EXPOSURE_FORBIDDEN_MS,
            "exposure_readback_tol_ms": EXPOSURE_READBACK_TOL_MS,
            "verify_light_rungs_ms": list(VERIFY_LIGHT_RUNGS_MS),
        },
        "gate_limits": {
            "verify_light_start_end_rel": GATE_VERIFY_START_END_REL,
            "verify_light_adjacent_rel": GATE_VERIFY_ADJACENT_REL,
            "intra_burst_zero_rel": GATE_INTRA_BURST_REL,
            "warmup_label": GATE_WARMUP_LABEL,
            "metric": "verify_light 用 counts_per_ms；零帧组内用 peak/exposure 的相对极差",
        },
        "plan": sequence,
        "counts": counts,
        "diagnostic_reads": DIAGNOSTIC_READS,
        "total_camera_reads": counts["total_frames"] + DIAGNOSTIC_READS,
        "duration_estimate": estimate_duration(sequence),
        "wait_until_idle_s": args.wait_until_idle,
        "status": "planned",
        "abort": None,
        "started_utc": None,
        "finished_utc": None,
        "lock_released_utc": None,
        "acquired_frames": 0,
    }


def print_plan(args: argparse.Namespace, sequence: list[dict[str, Any]]) -> None:
    counts = count_plan(sequence)
    duration = estimate_duration(sequence)
    print("=" * 78)
    print("零相位参考帧重试采集 · 实验清单（plan-only，未打开任何设备）")
    print("=" * 78)
    print(f"输出目录: {args.out}")
    print("  目录必须不存在（采集器用 mkdir(exist_ok=False)）；存在则拒绝开跑（exit 2）。")
    print(f"设备: SLM #{args.slm_number} + {args.camera} cam {args.cam_id}（独占）")
    print("  激光不受本脚本控制：沿用当前出光状态，不开、不关、不调功率。")
    print("  开跑前 wait_until_idle，整段持 DeviceLock，finally 必释放并写释放时刻。")
    print()
    print("[曝光协议]")
    print(
        f"  种子 {args.exposure_ms:g} ms → exposure_adapt 定到峰值 fraction≈"
        f"{EXPOSURE_TARGET_FRACTION:.2f}，落带 {EXPOSURE_PREFERRED_MS} ms，整段冻结。"
    )
    print(
        f"  ceiling = min(相机上限, configured_daheng_exposure_limit(), "
        f"{EXPOSURE_PREFERRED_MS[1]:g})；floor = max(相机下限, {EXPOSURE_PREFERRED_MS[0]:g})。"
    )
    print(
        f"  禁用 {EXPOSURE_FORBIDDEN_MS:g} ms 档（该档 probe 已达 91% 满量程、出现压缩）；"
        f"verify_light 只走 {list(VERIFY_LIGHT_RUNGS_MS)} ms 两档。"
    )
    print(
        "  每帧核对回读 vs 冻结值，断言 |回读 − 冻结| ≤ "
        f"{EXPOSURE_READBACK_TOL_MS * 1000:.1f} µs。"
    )
    print(
        f"  冻结后若锚帧峰值 ≥ {NEAR_SATURATION:.0%} 满量程，按一次乘性下调压到 ~60%，"
        "且不越出曝光带；下调事件写入 retry_recapture_record.json。"
    )
    print()
    print("[帧序列]")
    print(
        f"  {'#':>2}  {'label':22s} {'role':10s} {'burst':>5s} {'axis':5s} {'phase':8s} "
        f"{'frames':>6s}  exposure"
    )
    for index, step in enumerate(sequence, start=1):
        phase = step.get("phase", "-")
        axis = step.get("axis") or "-"
        exposure = (
            "冻结值" if step["kind"] == "frames" else f"{list(VERIFY_LIGHT_RUNGS_MS)} ms"
        )
        print(
            f"  {index:>2}  {step['label']:22s} {step['role']:10s} "
            f"{step['burst']:>5d} {axis:5s} {phase:8s} {step['frames']:>6d}  {exposure}"
        )
    print(
        f"\n  合计: zero 帧 {counts['zero_frames']} + 锚帧 {counts['anchor_frames']} "
        f"= {counts['total_frames']} 帧；verify_light {counts['verify_checks']} 次"
        f"（其中 1 次预热不入光强门）；npz 块 {counts['blocks']} 个。"
    )
    print(
        f"  另含 {DIAGNOSTIC_READS} 帧诊断读数（锚帧饱和度预检、零相位信噪比），"
        f"不进入 manifest；相机总读数 {counts['total_frames'] + DIAGNOSTIC_READS}。"
    )
    print("  每个零帧与每个锚帧同一曝光，逐帧落 manifest（含曝光回读与时间戳）。")
    print()
    print("[采集期光强前置门（硬门）]")
    print(
        f"  ① 预热读数（{GATE_WARMUP_LABEL}）排除后，verify_light 首末差 ≤"
        f"{GATE_VERIFY_START_END_REL:.0%}。"
    )
    print(
        f"  ② 首检之后相邻两次 verify_light 差 ≤{GATE_VERIFY_ADJACENT_REL:.0%}"
        "（逐检即时判）。"
    )
    print(
        f"  ③ 每 burst 的 {ZERO_FRAMES_PER_BURST} 个零帧组内相对极差 "
        f"``(max−min)/min`` ≤{GATE_INTRA_BURST_REL:.0%}（burst 结束时判）。"
    )
    print(
        "  读数方式: verify_light 用 counts_per_ms（曝光无关）；零帧用 peak/exposure。"
    )
    print(
        "  任一不达门 → 立即中止，status=aborted_light_gate，保留已落盘数据，"
        "释放设备，exit 5。"
    )
    print()
    print("[占用估计]")
    print(
        f"  SLM + CCD 独占约 {duration['typical_s']:.0f} s（典型），"
        f"最坏约 {duration['worst_case_s']:.0f} s（曝光阶梯重试）。"
    )
    print(
        f"  明细: 打开 SDK/设备 {OPEN_SDK_S:.0f}s + verify_light "
        f"{counts['verify_checks']}×{duration['verify_light_per_check_s']:.0f}s + "
        f"adapt {duration['adapt_exposure_s']:.0f}s + 块 settle "
        f"{counts['blocks']}×{duration['settle_per_block_s']:.1f}s + 取帧 "
        f"{counts['total_frames'] + DIAGNOSTIC_READS}×{duration['frame_read_s']:.2f}s + 落盘 "
        f"{counts['blocks']}×{NPZ_SAVE_S:.1f}s + 释放 {RELEASE_S:.0f}s。"
    )
    print()
    print("[异常中止与释放路径]")
    print("  ① verify_light 判无光 → OpticalPathInvalid，保留数据，释放设备，exit 3。")
    print("  ② 光强门不达（首末/相邻/组内）→ aborted_light_gate，释放设备，exit 5。")
    print("  ③ 曝光阶梯不收敛 / 回读不符 / 落带外 → 保留数据，释放设备，exit 5。")
    print("  ④ Ctrl+C / 任意异常 → finally 释放锁与设备，写 abort 记录，非零退出。")
    print("  ⑤ 全量成功 → 核对实际帧数 == 计划帧数后写 retry_recapture_record.json。")
    print()
    print(f"Re-run with --execute to open hardware: {Path(sys.argv[0]).name} --execute")
    print("=" * 78)


def run_capture(args: argparse.Namespace, sequence: list[dict[str, Any]]) -> int:
    from ao_shaping.drivers.ccd.common import (
        create_camera,
        get_camera_exposure_ms,
        get_camera_exposure_range,
    )
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.slm.panel.exposure_adapt import robust_peak
    from ao_shaping.tools.slm.panel.focus_probe import adapt_exposure
    from ao_shaping.tools.slm.transfer import capture as cap
    from ao_shaping.tools.slm.transfer.hardware import opened_device
    from ao_shaping.utils.image.exposure_control import configured_daheng_exposure_limit
    from ao_shaping.utils.slm.phase_display import display_phase as display_phase_on_slm

    record = build_record(args, sequence)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "plan.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest: list[dict[str, Any]] = []
    captured: list[dict[str, Any]] = []
    acquired_frames = 0
    diagnostic_reads = DIAGNOSTIC_READS
    lock = None
    lock_info: dict[str, Any] = {"status": "skipped"}
    started_utc = _utcnow()
    abort: dict[str, Any] | None = None
    exposure: float | None = None
    exposure_guard: dict[str, Any] = {"anchor_guard": None, "zero_peak_fraction": None}
    gated_checks: list[dict[str, Any]] = []
    zero_rates: dict[int, list[float]] = {b: [] for b in range(1, BURST_COUNT + 1)}
    gate_evidence: dict[str, Any] = {"zero_dispersion_per_burst": {}}
    lock_started_ns: int | None = None

    def write_manifest() -> None:
        (args.out / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def gate_summary(*, passed: bool | None) -> dict[str, Any]:
        return {
            "limits": {
                "verify_light_start_end_rel": GATE_VERIFY_START_END_REL,
                "verify_light_adjacent_rel": GATE_VERIFY_ADJACENT_REL,
                "intra_burst_zero_rel": GATE_INTRA_BURST_REL,
            },
            "warmup_label": GATE_WARMUP_LABEL,
            "verify_light": [
                {
                    "label": check["label"],
                    "counts_per_ms": round(float(check["counts_per_ms"]), 4),
                    "peak_counts": round(float(check["peak_counts"]), 2),
                    "exposure_ms": float(check["exposure_ms"]),
                }
                for check in gated_checks
            ],
            **gate_evidence,
            "passed": passed,
        }

    try:
        _prepare_camera(args)
        lock, lock_info = _acquire_lock(args)
        lock_started_ns = time.monotonic_ns()
        with opened_device(
            create_camera(
                args.camera,
                args.cam_id,
                exposure_time_ms=float(args.exposure_ms),
                bit_depth=BIT_DEPTH,
            )
        ) as cam:
            full_scale = _verify_full_scale(cam, BIT_DEPTH)
            with opened_device(
                Santec(slm_number=args.slm_number, wavelength=1064, video_mode=0)
            ) as slm:
                slm.set_phase_overlay(None)
                floor, ceiling = get_camera_exposure_range(cam)
                limit = (
                    configured_daheng_exposure_limit()
                    if args.camera == "daheng"
                    else 0.0
                )
                band_floor, band_ceil = EXPOSURE_PREFERRED_MS
                exposure_floor = max(float(floor), band_floor)
                exposure_ceiling = min(float(ceiling), band_ceil)
                if limit > 0:
                    exposure_ceiling = min(exposure_ceiling, float(limit))
                if exposure_floor >= exposure_ceiling:
                    raise RuntimeError(
                        f"曝光带不可用: floor={exposure_floor:g} ms ≥ "
                        f"ceiling={exposure_ceiling:g} ms"
                    )
                if exposure_ceiling >= EXPOSURE_FORBIDDEN_MS:
                    raise RuntimeError(
                        f"曝光 ceiling {exposure_ceiling:g} ms 触及禁用档 "
                        f"{EXPOSURE_FORBIDDEN_MS:g} ms"
                    )

                def read() -> np.ndarray:
                    raw = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
                    if raw.ndim != 2:
                        raise ValueError(f"预期单通道二维帧，实际 {raw.shape}")
                    return raw

                def display(
                    kind: str, axis: str | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                    grid = _phase_grid(kind, axis)
                    panel = cap.to_panel(grid)
                    gray = slm.create_phase_from_array(panel)
                    # 与 probe_optical_path_validity 同一显示入口（含内存槽轮换）。
                    display_phase_on_slm(slm, panel, SETTLE_S)
                    return grid, panel, gray

                def verify_check(label: str, index: int) -> dict[str, Any]:
                    check = cap.verify_light(
                        read,
                        cap.exposure_setter(cam),
                        floor_ms=exposure_floor,
                        ceiling_ms=exposure_ceiling,
                        label=label,
                        exposures_ms=VERIFY_LIGHT_RUNGS_MS,
                    )
                    (args.out / f"light_check_{index}_{label}.json").write_text(
                        json.dumps(
                            {**check, **cap.clock()},
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    # verify_light 会改曝光档位；立刻恢复冻结值。
                    cap.exposure_setter(cam)(float(exposure))
                    if abs(float(get_camera_exposure_ms(cam)) - float(exposure)) > (
                        EXPOSURE_READBACK_TOL_MS
                    ):
                        raise RuntimeError(f"{label}: verify_light 后恢复冻结曝光失败")
                    return check

                # 起始平面相位 + 预热光检 + 曝光定档。
                display("zero")
                warmup = cap.verify_light(
                    read,
                    cap.exposure_setter(cam),
                    floor_ms=exposure_floor,
                    ceiling_ms=exposure_ceiling,
                    label=GATE_WARMUP_LABEL,
                    exposures_ms=VERIFY_LIGHT_RUNGS_MS,
                )
                (args.out / f"light_check_1_{GATE_WARMUP_LABEL}.json").write_text(
                    json.dumps({**warmup, **cap.clock()}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                setting = adapt_exposure(
                    cap.exposure_setter(cam),
                    read,
                    start_ms=max(exposure_floor, float(args.exposure_ms)),
                    floor_ms=exposure_floor,
                    ceiling_ms=exposure_ceiling,
                    full_scale=full_scale,
                    target=EXPOSURE_TARGET_FRACTION,
                    on_step=cap.LightGuard(label=f"zero_phase_recapture_retry {args.out.name}").observe,
                )
                exposure = float(get_camera_exposure_ms(cam))
                exposure_requested = float(setting.exposure_ms)
                if abs(exposure - exposure_requested) > EXPOSURE_READBACK_TOL_MS:
                    raise RuntimeError(
                        f"曝光回读 {exposure:g} ms 与请求 {exposure_requested:g} ms "
                        f"相差超过 {EXPOSURE_READBACK_TOL_MS * 1000:.1f} µs"
                    )
                if setting.status != "ok":
                    raise RuntimeError(
                        f"曝光阶梯未收住: status={setting.status} "
                        f"peak={setting.peak:.1f} fraction={setting.fraction:.3f}"
                    )
                exposure_guard = {
                    "anchor_guard": None,
                    "zero_peak_fraction": setting.fraction,
                }
                if not (exposure_floor <= exposure <= exposure_ceiling):
                    raise RuntimeError(
                        f"生效曝光 {exposure:g} ms 越出带 "
                        f"[{exposure_floor:g}, {exposure_ceiling:g}] ms"
                    )
                if exposure >= EXPOSURE_FORBIDDEN_MS:
                    raise RuntimeError(
                        f"生效曝光 {exposure:g} ms 触及禁用档 {EXPOSURE_FORBIDDEN_MS:g} ms"
                    )

                # 锚帧预检：ramp 级次可能比零级更集中；近饱和则乘性下调并重新冻结。
                display("anchor", "x")
                anchor_fraction = float(robust_peak(read())) / full_scale
                exposure_guard["anchor_peak_fraction_before_guard"] = anchor_fraction
                if anchor_fraction >= NEAR_SATURATION:
                    factor = 0.60 / anchor_fraction
                    requested = max(exposure_floor, exposure * factor)
                    exposure = float(cap.exposure_setter(cam)(requested))
                    exposure_requested = requested
                    exposure_guard["anchor_guard"] = {
                        "reason": "anchor near saturation",
                        "before_fraction": anchor_fraction,
                        "requested_ms": requested,
                        "readback_ms": exposure,
                        "applied_factor": factor,
                    }
                    if abs(exposure - requested) > EXPOSURE_READBACK_TOL_MS:
                        raise RuntimeError(
                            f"锚帧下调后回读 {exposure:g} ms ≠ 请求 {requested:g} ms"
                        )
                    if not (exposure_floor <= exposure <= exposure_ceiling):
                        raise RuntimeError(
                            f"锚帧下调后曝光 {exposure:g} ms 越出带"
                        )
                    diagnostic_reads += 1
                    anchor_after = float(robust_peak(read())) / full_scale
                    exposure_guard["anchor_peak_fraction_after_guard"] = anchor_after
                    if anchor_after >= NEAR_SATURATION:
                        raise RuntimeError(
                            f"锚帧下调后仍近饱和: {anchor_after:.2%} 满量程"
                        )

                # 零相位信噪比预检（诊断读数，不入 manifest）。
                display("zero")
                zero_fraction = float(robust_peak(read())) / full_scale
                exposure_guard["zero_peak_fraction"] = zero_fraction
                if zero_fraction < 0.20:
                    exposure_guard["zero_peak_warning"] = (
                        f"零相位峰值仅 {zero_fraction:.2%} 满量程，信噪比偏低"
                    )

                config = {
                    "schema": SCHEMA,
                    **{key: value for key, value in vars(args).items() if key != "out"},
                    "out": str(args.out),
                    "full_scale": full_scale,
                    "bit_depth": BIT_DEPTH,
                    "exposure_ms": exposure,
                    "exposure_requested_ms": exposure_requested,
                    "exposure_floor_ms": exposure_floor,
                    "exposure_ceiling_ms": exposure_ceiling,
                    "configured_daheng_exposure_limit_ms": limit,
                    "exposure_guard": exposure_guard,
                    "gate_limits": record["gate_limits"],
                    "tool_freeze": {
                        "capture_sha256": _sha256(Path(cap.__file__).resolve()),
                        "script_sha256": _sha256(Path(__file__).resolve()),
                    },
                    **cap.clock(),
                }
                (args.out / "config.json").write_text(
                    json.dumps(config, default=str, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                # ---- 按计划逐块采集 ------------------------------------- #
                verify_index = 1  # 预热已用掉第 1 次
                for burst in range(1, BURST_COUNT + 1):
                    for step in [s for s in sequence if s["burst"] == burst]:
                        if step["kind"] == "verify_light":
                            if step.get("warmup"):
                                continue  # 开头这一次已用于曝光定档
                            verify_index += 1
                            check = verify_check(step["label"], verify_index)
                            gated_checks.append(
                                {
                                    "label": step["label"],
                                    "counts_per_ms": float(check["counts_per_ms"]),
                                    "peak_counts": float(check["peak_counts"]),
                                    "exposure_ms": float(check["exposure_ms"]),
                                }
                            )
                            _verify_light_gate(gated_checks, final=False)
                            continue

                        grid, panel, gray = display(step["phase"], step.get("axis"))
                        model = _model_phase(grid)
                        raw: list[np.ndarray] = []
                        per_frame: list[dict[str, Any]] = []
                        probe_clocks: list[dict[str, Any]] = []
                        for _ in range(int(step["frames"])):
                            exposure_readback = float(get_camera_exposure_ms(cam))
                            if abs(exposure_readback - exposure) > (
                                EXPOSURE_READBACK_TOL_MS
                            ):
                                raise RuntimeError(
                                    f"{step['label']}: 回读 {exposure_readback:g} ms ≠ "
                                    f"冻结 {exposure:g} ms"
                                )
                            t0 = cap.clock()
                            frame = read()
                            t1 = cap.clock()
                            raw.append(np.asarray(frame).copy())
                            probe_clocks.append(
                                {**t0, "exposure_ms": exposure_readback}
                            )
                            per_frame.append(
                                {
                                    "timestamp_utc": t0["timestamp_utc"],
                                    "monotonic_ns": t0["monotonic_ns"],
                                    "end_monotonic_ns": t1["monotonic_ns"],
                                    "exposure_ms": exposure_readback,
                                }
                            )
                        stacked = np.stack(raw)
                        meta = _save_block(
                            args.out,
                            label=step["label"],
                            model_phase=model,
                            panel_phase=panel,
                            panel_gray=gray,
                            raw=stacked,
                            row_meta={
                                "exposure_ms": exposure,
                                "frames": per_frame,
                                "exposure_probe_clocks": probe_clocks,
                            },
                        )
                        rows_peaks = [
                            float(robust_peak(frame)) / full_scale for frame in stacked
                        ]
                        captured.append(
                            {
                                "label": step["label"],
                                "role": step["role"],
                                "axis": step.get("axis"),
                                "burst": step["burst"],
                                "file": meta["file"],
                                "frames": int(step["frames"]),
                                "peak_fraction": [round(value, 6) for value in rows_peaks],
                            }
                        )
                        if step["role"] == "zero":
                            for frame in stacked:
                                zero_rates[burst].append(
                                    float(robust_peak(frame)) / exposure
                                )
                        manifest.append(
                            _manifest_row(
                                step=step,
                                file=meta["file"],
                                exposure_ms=exposure,
                                per_frame=per_frame,
                                probe_clocks=probe_clocks,
                            )
                        )
                        acquired_frames += int(step["frames"])
                        write_manifest()

                    rates = zero_rates[burst]
                    dispersion = _zero_dispersion(rates)
                    gate_evidence["zero_dispersion_per_burst"][str(burst)] = {
                        "frames": len(rates),
                        "relative_range": round(dispersion, 6),
                        "limit": GATE_INTRA_BURST_REL,
                        "peak_per_ms": [round(rate, 4) for rate in rates],
                    }
                    if dispersion > GATE_INTRA_BURST_REL:
                        raise LightGateViolation(
                            "intra_burst_zero", gate_evidence["zero_dispersion_per_burst"][str(burst)]
                        )

                gate_evidence.update(_verify_light_gate(gated_checks, final=True))
                gate_evidence["passed"] = True
        record.update(
            {
                "status": "completed",
                "started_utc": started_utc,
                "finished_utc": _utcnow(),
                "lock": lock_info,
                "exposure_ms": exposure,
                "exposure_guard": exposure_guard,
                "light_gate": gate_summary(passed=True),
                "captured": captured,
                "acquired_frames": acquired_frames,
                "diagnostic_reads": diagnostic_reads,
                "total_camera_reads": acquired_frames + diagnostic_reads,
                "dry_run_equivalence": {
                    "planned_frames": count_plan(sequence)["total_frames"],
                    "acquired_frames": acquired_frames,
                    "match": acquired_frames == count_plan(sequence)["total_frames"],
                },
            }
        )
        if acquired_frames != count_plan(sequence)["total_frames"]:
            raise RuntimeError(
                f"实际帧数 {acquired_frames} ≠ 计划 {count_plan(sequence)['total_frames']}"
            )
        print(
            f"完成: {acquired_frames} 帧, 曝光 {exposure:.5f} ms, 目录 {args.out}"
        )
        return 0
    except BaseException as exc:  # policy: 中止路径必须留记录并释放设备
        abort = {
            "type": type(exc).__name__,
            "message": str(exc),
            "utc": _utcnow(),
            "frames_acquired": acquired_frames,
            "gate": getattr(exc, "gate", None),
        }
        record.update(
            {
                "status": (
                    "aborted_light_gate"
                    if isinstance(exc, LightGateViolation)
                    else "aborted"
                ),
                "started_utc": started_utc,
                "finished_utc": _utcnow(),
                "lock": lock_info,
                "abort": abort,
                "light_gate": gate_summary(
                    passed=False if isinstance(exc, LightGateViolation) else None
                ),
                "acquired_frames": acquired_frames,
                "captured": captured,
                **(
                    {"exposure_ms": exposure, "exposure_guard": exposure_guard}
                    if exposure is not None
                    else {}
                ),
            }
        )
        raise
    finally:
        if lock is not None:
            lock.release()
            record["lock_released_utc"] = _utcnow()
            if lock_started_ns is not None:
                record["lock_held_s"] = round(
                    (time.monotonic_ns() - lock_started_ns) / 1e9, 3
                )
        if args.out.exists():
            (args.out / "retry_recapture_record.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )


def self_check(args: argparse.Namespace) -> int:
    """离线自检：合成 manifest、相位重建、帧数对表、光强门判定，不打开设备。"""
    from ao_shaping.tools.slm.transfer import capture as cap

    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        mark = "PASS" if cond else "FAIL"
        print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))
        if not cond:
            failures.append(name)

    print("=" * 78)
    print("离线自检（不打开设备、不读相机、不显示相位）")
    print("=" * 78)
    sequence = build_sequence()
    counts = count_plan(sequence)

    print("[1] 帧数对表")
    expected = {
        "bursts": 3,
        "blocks": 24,
        "zero_frames": 21,
        "anchor_frames": 18,
        "total_frames": 39,
        "verify_checks": 6,
        "verify_checks_gated": 5,
    }
    for key, value in expected.items():
        check(f"counts.{key} = {value}", counts[key] == value, f"实际 {counts[key]}")
    for burst in range(1, BURST_COUNT + 1):
        steps = [s for s in sequence if s["burst"] == burst]
        zero = sum(s["frames"] for s in steps if s["role"] == "zero")
        anchor = sum(s["frames"] for s in steps if s["role"] == "anchor")
        print(
            f"       burst {burst}: zero {zero} 帧 + 锚帧 {anchor} 帧 = "
            f"{zero + anchor} 帧，npz 块 {len([s for s in steps if s['kind'] == 'frames'])}"
        )
        check(f"burst {burst} 帧数 13", zero + anchor == 13, f"实际 {zero + anchor}")
    check(
        "零帧 4+3 两段",
        [
            s["frames"]
            for s in sequence
            if s["role"] == "zero" and s["burst"] == 1
        ]
        == [4, 3],
        str([s["frames"] for s in sequence if s["role"] == "zero" and s["burst"] == 1]),
    )

    print("[2] 相位定义与重建（128 控制网格 → to_panel 15 px 台阶）")
    anchor_x = _anchor_grid("x")
    anchor_y = _anchor_grid("y")
    panel_pitch = 1920 // ANCHOR_GRID
    control_scaled = np.mgrid[:ANCHOR_GRID, :ANCHOR_GRID] * (1920 / ANCHOR_GRID)
    check("anchor_x shape 128×128", anchor_x.shape == (ANCHOR_GRID, ANCHOR_GRID))
    check("anchor_y shape 128×128", anchor_y.shape == (ANCHOR_GRID, ANCHOR_GRID))
    check(
        "anchor_x = 2π·xx*15/64（与 probes.ramp_x_64_1 同定义）",
        np.allclose(
            anchor_x, 2 * np.pi * control_scaled[1] / ANCHOR_PERIOD, atol=1e-6
        ),
    )
    check(
        "anchor_y = 2π·yy*15/64（与 probes.ramp_y_64_1 同定义）",
        np.allclose(
            anchor_y, 2 * np.pi * control_scaled[0] / ANCHOR_PERIOD, atol=1e-6
        ),
    )
    check(
        "anchor_x 沿行不变、沿列升",
        np.allclose(anchor_x, np.broadcast_to(anchor_x[0:1, :], anchor_x.shape))
        and anchor_x[0, 1] > anchor_x[0, 0],
    )
    check(
        "anchor_y 沿列不变、沿行升",
        np.allclose(anchor_y, np.broadcast_to(anchor_y[:, 0:1], anchor_y.shape))
        and anchor_y[1, 0] > anchor_y[0, 0],
    )
    model_x = _model_phase(anchor_x)
    model_y = _model_phase(anchor_y)
    check("model_phase 128×128", model_x.shape == (MODEL_GRID, MODEL_GRID))
    check(
        "model_phase 就是控制网格（未抽样、未块均值）",
        bool(np.array_equal(model_x, anchor_x) and np.array_equal(model_y, anchor_y)),
    )
    panel_x = cap.to_panel(anchor_x)
    check("panel_phase 1920×1200", panel_x.shape == (1200, 1920))
    check(
        "panel == repeat(model, 15)[:1200]（判据脚本交叉校验）",
        bool(
            np.array_equal(
                panel_x,
                np.repeat(
                    np.repeat(model_x, panel_pitch, 0), panel_pitch, 1
                )[:1200],
            )
        ),
    )
    check(
        "to_panel 15 px 台阶（块内同值、块间差一步）",
        bool(
            np.all(panel_x[0:panel_pitch, 0:panel_pitch] == anchor_x[0, 0])
            and panel_x[panel_pitch, 0] == anchor_x[1, 0]
        ),
    )
    check(
        "相邻控制格相位差 = 2π·15/64",
        bool(np.isclose(anchor_x[0, 1] - anchor_x[0, 0], 2 * np.pi * panel_pitch / 64)),
    )
    check("零相位 model_phase 全零", bool(np.all(_model_phase(_phase_grid("zero")) == 0)))

    print("[3] 合成 manifest 与数据契约")
    rows: list[dict[str, Any]] = []
    for index, step in enumerate(
        [s for s in sequence if s["kind"] == "frames"]
    ):
        probe_clocks = [
            {
                "timestamp_utc": _utcnow(),
                "monotonic_ns": 1000 + index,
                "exposure_ms": EXPOSURE_SEED_MS,
            }
            for _ in range(int(step["frames"]))
        ]
        per_frame = [
            {
                "timestamp_utc": clock["timestamp_utc"],
                "monotonic_ns": clock["monotonic_ns"],
                "end_monotonic_ns": clock["monotonic_ns"] + 1000,
                "exposure_ms": clock["exposure_ms"],
            }
            for clock in probe_clocks
        ]
        rows.append(
            _manifest_row(
                step=step,
                file=f"sample_{index:04d}.npz",
                exposure_ms=EXPOSURE_SEED_MS,
                per_frame=per_frame,
                probe_clocks=probe_clocks,
            )
        )
    check("manifest 行数 == npz 块数 24", len(rows) == 24, str(len(rows)))
    for row in rows:
        expected_keys = set(MANIFEST_BASE_KEYS)
        if row["kind"] == "anchor":
            expected_keys |= {"axis", "phase_kind"}
        check(
            f"{row['label']} 键集合符合契约",
            set(row) == expected_keys,
            str(sorted(set(row) ^ expected_keys)),
        )
        in_band = EXPOSURE_PREFERRED_MS[0] <= row["exposure_ms"] <= EXPOSURE_PREFERRED_MS[1]
        check(f"{row['label']} 曝光落带", in_band)
        if row["kind"] == "anchor":
            check(f"{row['label']} axis 属 {ANCHOR_AXES}", row["axis"] in ANCHOR_AXES)
        planned_frames = int(
            next(s["frames"] for s in sequence if s["label"] == row["label"])
        )
        check(
            f"{row['label']} 帧数/时钟数/计划一致",
            len(row["frames"]) == len(row["exposure_probe_clocks"]) == planned_frames,
        )
    check(
        "manifest 帧总和 == 39",
        sum(len(row["frames"]) for row in rows) == 39,
        str(sum(len(row["frames"]) for row in rows)),
    )
    check(
        "manifest 文件唯一",
        len({row["file"] for row in rows}) == len(rows),
    )
    check(
        "零帧行无 axis/phase_kind",
        all("axis" not in row and "phase_kind" not in row for row in rows if row["kind"] == "zero"),
    )

    print("[4] 光强门判定（合成读数）")
    good = [
        {"label": f"check_{i}", "counts_per_ms": value, "peak_counts": value * 0.05, "exposure_ms": 0.05}
        for i, value in enumerate((1200.0, 1230.0, 1190.0, 1215.0, 1195.0))
    ]
    bad = [
        {"label": f"check_{i}", "counts_per_ms": value, "peak_counts": value * 0.05, "exposure_ms": 0.05}
        for i, value in enumerate((1200.0, 1250.0, 1400.0))
    ]
    summary = _verify_light_gate(good, final=True)
    check("稳定读数组通过首末/相邻门", summary.get("passed") is True, str(summary))
    raised = False
    try:
        _verify_light_gate(bad, final=False)
    except LightGateViolation as exc:
        raised = True
        check("漂移读数组触发相邻门", exc.gate == "verify_light_adjacent", exc.gate)
    check("漂移组抛出 LightGateViolation", raised)
    check("零帧相对极差 4% 通过", _zero_dispersion([100.0, 104.0, 102.0]) <= GATE_INTRA_BURST_REL)
    check("零帧相对极差 15% 不通过", _zero_dispersion([100.0, 115.0, 101.0]) > GATE_INTRA_BURST_REL)
    check(
        "禁用档 0.16 ms 在带外",
        not (EXPOSURE_PREFERRED_MS[0] <= EXPOSURE_FORBIDDEN_MS <= EXPOSURE_PREFERRED_MS[1]),
    )
    check(
        "预检两档都在 0.05–0.07 带内",
        all(EXPOSURE_PREFERRED_MS[0] <= value <= EXPOSURE_PREFERRED_MS[1] for value in VERIFY_LIGHT_RUNGS_MS),
        str(VERIFY_LIGHT_RUNGS_MS),
    )
    check("回读容差 = 0.5 µs", abs(EXPOSURE_READBACK_TOL_MS - 0.0005) < 1e-12)

    print("[5] 占用估计")
    duration = estimate_duration(sequence)
    check(
        "典型占用 < 3 min",
        duration["typical_s"] < 180.0,
        f"{duration['typical_s']:.0f} s（最坏 {duration['worst_case_s']:.0f} s）",
    )
    print(f"       计划帧数 {counts['total_frames']}，相机总读数 {counts['total_frames'] + DIAGNOSTIC_READS}")
    print(f"       输出目录（--execute 时才创建）: {args.out}")

    print("=" * 78)
    if failures:
        print(f"自检失败 {len(failures)} 项: {failures}")
        return 5
    print("自检通过：0 项失败")
    print("=" * 78)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--camera", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument(
        "--exposure-ms",
        type=float,
        default=EXPOSURE_SEED_MS,
        help="曝光阶梯种子（ms）；最终值由 exposure_adapt 定到 fraction≈0.45",
    )
    parser.add_argument(
        "--wait-until-idle",
        type=float,
        default=120.0,
        help="等设备空闲的预算（s）；0 = 不等也不加锁",
    )
    args = parser.parse_args()
    args.out = Path(args.out)

    if not EXPOSURE_PREFERRED_MS[0] <= args.exposure_ms <= EXPOSURE_PREFERRED_MS[1]:
        parser.error(
            f"--exposure-ms 种子必须落在 {EXPOSURE_PREFERRED_MS} ms 带内"
        )
    if args.self_check:
        return self_check(args)
    sequence = build_sequence()
    if not args.execute:
        print_plan(args, sequence)
        return 0
    if args.out.exists():
        print(
            f"输出目录已存在，拒绝覆盖: {args.out}（请换 --out 或先人工确认清空）",
            file=sys.stderr,
        )
        return 2
    try:
        return run_capture(args, sequence)
    except KeyboardInterrupt:
        print("中止: 用户中断；数据已保留，设备已释放。", file=sys.stderr)
        return 130
    except Exception as exc:  # policy: 硬件中止统一映射退出码，并提示数据已保留
        from ao_shaping.tools.slm.transfer.capture import OpticalPathInvalid

        if isinstance(exc, OpticalPathInvalid):
            print(f"中止（光路无光）: {exc}", file=sys.stderr)
            return 3
        if isinstance(exc, LightGateViolation):
            print(
                f"中止（光强门 {exc.gate} 不达）: {exc}；数据已保留: {args.out}",
                file=sys.stderr,
            )
            return 5
        print(f"中止: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"数据已保留: {args.out}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
