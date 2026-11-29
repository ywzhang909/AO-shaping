"""零相位参考帧补采执行器（2026-11-27；默认只打印实验清单）。

依据 ``data/debug/model_refit_20261127/zero_phase_exposure_diag_20261127.json``
的 ``verdict.recapture_plan``：判据 1 的 +44.1% 残余可乘性分解为光强漂移
（1.355）× 峰型（1.069），曝光记录错误已排除；现有 22 样本里没有与零相位参考帧
同一时刻的光强锚点，所以判据 1 无法干净重判。补采协议只补零相位参考帧：

* 3 组平面相位 burst（起始 / 中段 / 末尾），每组 ≥5 帧；
* 按 ``anchor → zero burst → anchor`` 与 ramp 锚帧交错，每组前后各一次
  ``verify_light``，避免光强漂移只落在参考帧一侧；
* 用一次 ``exposure_adapt`` 把峰值定到 fraction≈0.45（当前光强下约 0.06 ms，
  落在 0.05–0.07 ms；绝不回到 0.16 ms —— 该档 probe 已达 91% 满量程、出现压缩），
  随后整段冻结；
* 记录请求值 vs 相机回读曝光，并断言 |回读 − 请求| ≤ 0.5 µs。

本脚本默认 **plan-only**：只打印帧序列、曝光协议、设备锁/释放路径与占用估计，
不打开任何设备。``--execute`` 才等设备、持整把 ``DeviceLock``、采集并落盘。

硬件流程全部复用生产原语，不重新实现：
``transfer.capture`` 的 ``to_panel`` / ``verify_light`` / ``exposure_setter`` /
``LightGuard``、``panel.focus_probe.adapt_exposure``、``kernels.device_mutex`` 的
``wait_until_idle`` / ``DeviceLock``。本脚本不修改这些模块。

输出目录必须不存在（与 ``transfer.capture.capture`` 的
``mkdir(exist_ok=False)`` 约定一致），布局沿用该模块：``manifest.json``（逐行
探针/块记录，含 ``full_scale=4095``）、``sample_XXXX.npz``（``raw_frames`` /
``model_phase`` / ``panel_phase`` / ``panel_gray`` / ``frame`` /
``exposure_probe_frames``）、``config.json``、``light_check_*.json``，另写
``recapture_record.json``（设备占用与释放时刻、工具冻结哈希、计划 vs 实际帧数）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "zero_phase_recapture_1"
)

SCHEMA = "ao_shaping.model_refit.zero_phase_recapture/1"

# 协议常量：与 recapture_plan 逐条对应，改这些等于改协议，必须同步 JSON。
BURST_COUNT = 3
FRAMES_PER_BURST = 5
ANCHOR_FRAMES = 2
ANCHOR_PERIOD = 64
ANCHOR_AXIS = "x"
EXPOSURE_SEED_MS = 0.06
EXPOSURE_TARGET_FRACTION = 0.45
EXPOSURE_PREFERRED_MS = (0.05, 0.07)
EXPOSURE_FORBIDDEN_MS = 0.16
EXPOSURE_FLOOR_MS = 0.02
EXPOSURE_READBACK_TOL_MS = 0.0005  # 0.5 µs
GRID = 128
BIT_DEPTH = 12
FULL_SCALE_EXPECTED = 4095.0
NEAR_SATURATION = 0.90
SETTLE_S = 0.6

# 占用估计用的固定开销（秒）；实测于 2026-11-27 的 model_refit 采集会话量级。
OPEN_SDK_S = 8.0
VERIFY_LIGHT_S = 6.0
ADAPT_EXPOSURE_S = 20.0
FRAME_READ_S = 0.12
NPZ_SAVE_S = 0.8
RELEASE_S = 2.0
DIAGNOSTIC_READS = 2  # 锚帧饱和度预检 + 零相位信噪比；不计入 manifest 帧数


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


def _anchor_grid(size: int) -> np.ndarray:
    """与 ``transfer.capture.probes`` 的 ``ramp_x_64_1`` 完全同一条相位定义。"""
    yy, xx = np.mgrid[:size, :size] * (1920 / size)
    del yy
    return np.float32(2 * np.pi * xx / ANCHOR_PERIOD)


def _zero_grid(size: int) -> np.ndarray:
    return np.zeros((size, size), np.float32)


def _phase_grid(kind: str, size: int) -> np.ndarray:
    if kind == "zero":
        return _zero_grid(size)
    if kind == "anchor":
        return _anchor_grid(size)
    raise ValueError(f"unknown phase kind: {kind}")


def build_sequence(
    bursts: int, frames_per_burst: int, anchor_frames: int
) -> list[dict[str, Any]]:
    """构造帧序列：verify → anchor → zero burst → anchor → verify，×bursts。"""
    sequence: list[dict[str, Any]] = []
    for burst in range(1, bursts + 1):
        sequence.append(
            {
                "kind": "verify_light",
                "role": "pre",
                "burst": burst,
                "label": f"verify_light_{burst}_pre",
                "frames": 0,
            }
        )
        sequence.append(
            {
                "kind": "frames",
                "role": "anchor",
                "side": "pre",
                "burst": burst,
                "label": f"anchor_{burst}_pre",
                "phase": "anchor",
                "frames": anchor_frames,
            }
        )
        sequence.append(
            {
                "kind": "frames",
                "role": "zero",
                "side": "mid",
                "burst": burst,
                "label": f"zero_{burst}",
                "phase": "zero",
                "frames": frames_per_burst,
            }
        )
        sequence.append(
            {
                "kind": "frames",
                "role": "anchor",
                "side": "post",
                "burst": burst,
                "label": f"anchor_{burst}_post",
                "phase": "anchor",
                "frames": anchor_frames,
            }
        )
        sequence.append(
            {
                "kind": "verify_light",
                "role": "post",
                "burst": burst,
                "label": f"verify_light_{burst}_post",
                "frames": 0,
            }
        )
    return sequence


def count_plan(sequence: list[dict[str, Any]]) -> dict[str, int]:
    zero_frames = sum(s["frames"] for s in sequence if s["role"] == "zero")
    anchor_frames = sum(s["frames"] for s in sequence if s["role"] == "anchor")
    verify_checks = sum(1 for s in sequence if s["kind"] == "verify_light")
    blocks = sum(1 for s in sequence if s["kind"] == "frames")
    return {
        "blocks": blocks,
        "zero_frames": zero_frames,
        "anchor_frames": anchor_frames,
        "total_frames": zero_frames + anchor_frames,
        "verify_checks": verify_checks,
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


def print_plan(args: argparse.Namespace, sequence: list[dict[str, Any]]) -> None:
    counts = count_plan(sequence)
    duration = estimate_duration(sequence)
    print("=" * 78)
    print("零相位参考帧补采 · 实验清单（plan-only，未打开任何设备）")
    print("=" * 78)
    print(f"输出目录: {args.out}")
    print("  目录必须不存在（采集器用 mkdir(exist_ok=False)）；存在则拒绝开跑。")
    print("设备: SLM #" f"{args.slm_number} + {args.camera} cam {args.cam_id}（独占）")
    print("  激光不受本脚本控制：沿用当前出光状态，不开、不关、不调功率。")
    print()
    print("[曝光协议]")
    print(
        f"  种子 {EXPOSURE_SEED_MS:g} ms → exposure_adapt 定到峰值 fraction≈"
        f"{EXPOSURE_TARGET_FRACTION:.2f}，落带 {EXPOSURE_PREFERRED_MS} ms，"
        "随后整段冻结。"
    )
    print(
        f"  禁用 {EXPOSURE_FORBIDDEN_MS:g} ms 档（该档 probe 已到 91% 满量程、出现压缩）。"
    )
    print(
        f"  每帧记录请求值 vs 相机回读值，断言 |回读 − 请求| ≤ "
        f"{EXPOSURE_READBACK_TOL_MS * 1000:.1f} µs。"
    )
    print(
        "  冻结后若锚帧峰值 ≥ "
        f"{NEAR_SATURATION:.0%} 满量程，按一次乘性下调把锚帧压到 ~60% 并重新冻结"
        "（下调事件写入 recapture_record.json）。"
    )
    print()
    print("[帧序列]")
    print(
        f"  {'#':>2}  {'label':22s} {'role':10s} {'burst':>5s} {'phase':8s} "
        f"{'frames':>6s}  exposure"
    )
    for index, step in enumerate(sequence, start=1):
        phase = step.get("phase", "-")
        exposure = "冻结值" if step["kind"] == "frames" else "0.05/0.4/3.2 ms"
        print(
            f"  {index:>2}  {step['label']:22s} {step['role']:10s} "
            f"{step['burst']:>5d} {phase:8s} {step['frames']:>6d}  {exposure}"
        )
    print(
        f"\n  合计: zero burst {counts['zero_frames']} 帧 + ramp 锚帧 "
        f"{counts['anchor_frames']} 帧 = {counts['total_frames']} 帧；"
        f"verify_light {counts['verify_checks']} 次。"
    )
    print(
        f"  另含 {DIAGNOSTIC_READS} 帧诊断读数（锚帧饱和度预检、零相位信噪比），"
        "不进入 manifest 帧数。"
    )
    print("  组内 1 帧作本组参考、其余 4 帧作重复测量（用组内离散判定，不用单帧）。")
    print()
    print("[设备锁与释放]")
    print(
        f"  开跑前 wait_until_idle(--wait-until-idle {args.wait_until_idle:g}s) 等设备；"
    )
    print("  budget=0 同时关闭等待与加锁（仅限本会话确认无人使用时）。")
    print("  拿到锁后在整个采集期间持有，finally 必释放；释放时刻与耗时写入记录。")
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
    print("  ① verify_light 判无光 → OpticalPathInvalid，保留已落盘数据，释放设备，exit 3。")
    print("  ② 曝光阶梯不收敛 / 回读不符 / 锚帧仍近饱和 → 保留已有数据，释放设备，exit 5。")
    print("  ③ Ctrl+C / 任意异常 → finally 释放锁与两类设备，写 abort 记录，非零退出。")
    print("  ④ 全量成功后写 recapture_record.json，并核对实际帧数 == 计划帧数。")
    print()
    print(f"Re-run with --execute to open hardware: {Path(sys.argv[0]).name} --execute")
    print("=" * 78)


def build_record(args: argparse.Namespace, sequence: list[dict[str, Any]]) -> dict[str, Any]:
    counts = count_plan(sequence)
    return {
        "schema": SCHEMA,
        "created_utc": _utcnow(),
        "git_head": _git_head(),
        "script": str(Path(__file__).resolve()),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "cross_checked_with": (
            "data/debug/model_refit_20261127/zero_phase_exposure_diag_20261127.json"
        ),
        "out": str(args.out),
        "grid_size": GRID,
        "bit_depth": BIT_DEPTH,
        "full_scale": FULL_SCALE_EXPECTED,
        "camera": args.camera,
        "cam_id": args.cam_id,
        "slm_number": args.slm_number,
        "protocol": {
            "burst_count": args.bursts,
            "frames_per_burst": args.frames_per_burst,
            "anchor_frames": args.anchor_frames,
            "anchor_phase": f"ramp_{ANCHOR_AXIS}_{ANCHOR_PERIOD}_1",
            "interleave": "anchor -> zero -> anchor，每组前后各一次 verify_light",
            "exposure_seed_ms": args.exposure_ms,
            "exposure_target_fraction": EXPOSURE_TARGET_FRACTION,
            "exposure_preferred_ms": list(EXPOSURE_PREFERRED_MS),
            "exposure_forbidden_ms": EXPOSURE_FORBIDDEN_MS,
            "exposure_readback_tol_ms": EXPOSURE_READBACK_TOL_MS,
        },
        "plan": sequence,
        "counts": counts,
        "diagnostic_reads": DIAGNOSTIC_READS,
        "total_camera_reads": counts["total_frames"] + DIAGNOSTIC_READS,
        "duration_estimate": estimate_duration(sequence),
        "wait_until_idle_s": args.wait_until_idle,
        "status": "planned",
        "abort": None,
    }


def _prepare_camera(args: argparse.Namespace) -> Any:
    from ao_shaping.tools.slm.transfer.hardware import prepare_camera_sdk

    prepare_camera_sdk(args.camera)


def _verify_full_scale(cam: Any, requested_bit_depth: int) -> float:
    """与 ``transfer.capture._verify_capture_bit_depth`` 同语义：位深不符直接拒绝。"""
    actual = getattr(cam, "bit_depth", None)
    if actual is not None and int(actual) != int(requested_bit_depth):
        raise RuntimeError(
            f"请求位深 {requested_bit_depth}，相机回报 {actual}；"
            "拒绝用错满量程采集"
        )
    full_scale_fn = getattr(cam, "_full_scale", None)
    if full_scale_fn is None:
        return 255.0
    full_scale = float(full_scale_fn())
    if abs(full_scale - FULL_SCALE_EXPECTED) > 1.0:
        raise RuntimeError(
            f"满量程 {full_scale} 与协议 {FULL_SCALE_EXPECTED} 不符"
            "（12-bit 采集才能与 fit 口径一致）"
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


def _save_block(
    out: Path,
    *,
    label: str,
    phase_grid: np.ndarray,
    panel_phase: np.ndarray,
    panel_gray: np.ndarray,
    raw: np.ndarray,
    row_meta: dict[str, Any],
) -> dict[str, Any]:
    name = f"sample_{len(list(out.glob('sample_*.npz'))):04d}.npz"
    frame = np.asarray(raw, dtype=np.float64).mean(0)
    image_meta = {
        "file": name,
        "label": label,
        "exposure_ms": float(row_meta["exposure_ms"]),
        "spot_xy": row_meta.get("spot_xy"),
        "frames": row_meta["frames"],
        "exposure_probe_clocks": row_meta["exposure_probe_clocks"],
        "full_scale": FULL_SCALE_EXPECTED,
        "bit_depth": BIT_DEPTH,
    }
    np.savez_compressed(
        out / name,
        raw_frames=raw,
        frame=frame,
        model_phase=np.asarray(phase_grid, dtype=np.float32),
        panel_phase=np.asarray(panel_phase, dtype=np.float32),
        panel_gray=np.asarray(panel_gray),
        exposure_probe_frames=np.stack(raw).astype(np.uint16),
    )
    return image_meta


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
    acquired_frames = 0
    lock = None
    lock_info: dict[str, Any] = {"status": "skipped"}
    started_utc = _utcnow()
    abort: dict[str, Any] | None = None

    def write_manifest() -> None:
        (args.out / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    try:
        _prepare_camera(args)
        lock, lock_info = _acquire_lock(args)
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
                if limit > 0:
                    ceiling = min(ceiling, limit)

                def read() -> np.ndarray:
                    raw = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
                    if raw.ndim != 2:
                        raise ValueError(f"预期单通道二维帧，实际 {raw.shape}")
                    return raw

                def display(kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                    grid = _phase_grid(kind, GRID)
                    panel = cap.to_panel(grid)
                    gray = slm.create_phase_from_array(panel)
                    # 与 probe_optical_path_validity 同一显示入口（含内存槽轮换）。
                    display_phase_on_slm(slm, panel, SETTLE_S)
                    return grid, panel, gray

                # 起始平面相位 + 曝光定档（先显示零相位，再 verify_light/adapt）。
                grid, panel, gray = display("zero")
                light = cap.verify_light(
                    read,
                    cap.exposure_setter(cam),
                    floor_ms=floor,
                    ceiling_ms=ceiling,
                    label=f"zero_phase_recapture {args.out.name}",
                )
                (args.out / "light_check_1_pre.json").write_text(
                    json.dumps({**light, **cap.clock()}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                setting = adapt_exposure(
                    cap.exposure_setter(cam),
                    read,
                    start_ms=max(floor, float(args.exposure_ms)),
                    floor_ms=floor,
                    ceiling_ms=ceiling,
                    full_scale=full_scale,
                    target=EXPOSURE_TARGET_FRACTION,
                    on_step=cap.LightGuard(
                        label=f"zero_phase_recapture {args.out.name}"
                    ).observe,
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
                exposure_guard = {"anchor_guard": None, "zero_peak_fraction": setting.fraction}
                in_preferred = EXPOSURE_PREFERRED_MS[0] <= exposure <= EXPOSURE_PREFERRED_MS[1]
                if not in_preferred:
                    exposure_guard["preferred_band_warning"] = (
                        f"生效曝光 {exposure:g} ms 不在 {EXPOSURE_PREFERRED_MS} ms 带内"
                    )
                if exposure >= EXPOSURE_FORBIDDEN_MS:
                    raise RuntimeError(
                        f"生效曝光 {exposure:g} ms 触及禁用档 {EXPOSURE_FORBIDDEN_MS:g} ms"
                    )

                # 锚帧预检：ramp 级次可能比零级更集中；近饱和则乘性下调并重新冻结。
                grid, panel, gray = display("anchor")
                anchor_preview = read()
                anchor_fraction = float(robust_peak(anchor_preview)) / full_scale
                exposure_guard["anchor_peak_fraction_before_guard"] = anchor_fraction
                if anchor_fraction >= NEAR_SATURATION:
                    target = 0.60 / anchor_fraction
                    requested = exposure * target
                    exposure = float(cap.exposure_setter(cam)(requested))
                    exposure_requested = requested
                    exposure_guard["anchor_guard"] = {
                        "reason": "anchor near saturation",
                        "before_fraction": anchor_fraction,
                        "requested_ms": requested,
                        "readback_ms": exposure,
                        "applied_factor": target,
                    }
                    if abs(exposure - requested) > EXPOSURE_READBACK_TOL_MS:
                        raise RuntimeError(
                            f"锚帧下调后回读 {exposure:g} ms ≠ 请求 {requested:g} ms"
                        )
                    if exposure >= EXPOSURE_FORBIDDEN_MS:
                        raise RuntimeError(
                            f"锚帧下调后曝光 {exposure:g} ms 仍在禁用档"
                        )
                if abs(float(get_camera_exposure_ms(cam)) - exposure) > EXPOSURE_READBACK_TOL_MS:
                    raise RuntimeError("锚帧下调后曝光回读不一致")
                zero_grid, _, _ = display("zero")
                zero_fraction = float(robust_peak(read())) / full_scale
                exposure_guard["zero_peak_fraction"] = zero_fraction
                if zero_fraction < 0.20:
                    exposure_guard["zero_peak_warning"] = (
                        f"零相位峰值仅 {zero_fraction:.2%} 满量程，信噪比偏低"
                    )
                zero_grid, _, _ = display("zero")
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
                    "exposure_guard": exposure_guard,
                    "tool_freeze": {
                        "capture_sha256": _sha256(
                            Path(cap.__file__).resolve()
                        ),
                    },
                    **cap.clock(),
                }
                (args.out / "config.json").write_text(
                    json.dumps(config, default=str, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                # ---- 按计划逐块采集 ------------------------------------- #
                verify_index = 1
                for step in sequence:
                    if step["kind"] == "verify_light":
                        if step["label"] == "verify_light_1_pre":
                            continue  # 开头的这一次已用于曝光定档
                        verify_index += 1
                        check = cap.verify_light(
                            read,
                            cap.exposure_setter(cam),
                            floor_ms=floor,
                            ceiling_ms=ceiling,
                            label=step["label"],
                        )
                        sidecar = args.out / f"light_check_{verify_index}_{step['label']}.json"
                        sidecar.write_text(
                            json.dumps(
                                {**check, **cap.clock()},
                                ensure_ascii=False,
                                indent=2,
                            ),
                            encoding="utf-8",
                        )
                        # verify_light 会改曝光档位；立刻恢复冻结值。
                        cap.exposure_setter(cam)(exposure)
                        if abs(float(get_camera_exposure_ms(cam)) - exposure) > (
                            EXPOSURE_READBACK_TOL_MS
                        ):
                            raise RuntimeError("verify_light 后恢复冻结曝光失败")
                        continue

                    grid, panel, gray = display(step["phase"])
                    raw = []
                    frames_meta = []
                    clocks = []
                    for _ in range(int(step["frames"])):
                        exposure_readback = float(get_camera_exposure_ms(cam))
                        if abs(exposure_readback - exposure) > EXPOSURE_READBACK_TOL_MS:
                            raise RuntimeError(
                                f"{step['label']}: 回读 {exposure_readback:g} ms ≠ "
                                f"冻结 {exposure:g} ms"
                            )
                        t0 = cap.clock()
                        frame = read()
                        t1 = cap.clock()
                        raw.append(frame.copy())
                        clocks.append({**t0, "exposure_ms": exposure_readback})
                        frames_meta.append(
                            {
                                "timestamp_utc": t0["timestamp_utc"],
                                "monotonic_ns": t0["monotonic_ns"],
                                "end_monotonic_ns": t1["monotonic_ns"],
                                "exposure_ms": exposure_readback,
                            }
                        )
                    stacked = np.stack(raw)
                    mean_frame = np.asarray(stacked, dtype=np.float64).mean(0)
                    spot_xy = cap.locate(mean_frame)
                    meta = _save_block(
                        args.out,
                        label=step["label"],
                        phase_grid=grid,
                        panel_phase=panel,
                        panel_gray=gray,
                        raw=stacked,
                        row_meta={
                            "exposure_ms": exposure,
                            "spot_xy": list(spot_xy),
                            "frames": frames_meta,
                            "exposure_probe_clocks": clocks,
                        },
                    )
                    manifest.append(
                        {
                            **meta,
                            "kind": step["role"],
                            "burst": step["burst"],
                            "side": step.get("side"),
                            "phase_kind": step["phase"],
                            "split": "calibration",
                        }
                    )
                    acquired_frames += int(step["frames"])
                    write_manifest()
        record.update(
            {
                "status": "completed",
                "started_utc": started_utc,
                "finished_utc": _utcnow(),
                "lock": lock_info,
                "exposure_ms": exposure,
                "exposure_guard": exposure_guard,
                "acquired_frames": acquired_frames,
                "diagnostic_reads": DIAGNOSTIC_READS,
                "total_camera_reads": acquired_frames + DIAGNOSTIC_READS,
                "dry_run_equivalence": {
                    "planned_frames": count_plan(sequence)["total_frames"],
                    "acquired_frames": acquired_frames,
                    "match": acquired_frames == count_plan(sequence)["total_frames"],
                    "planned_total_camera_reads": count_plan(sequence)["total_frames"]
                    + DIAGNOSTIC_READS,
                },
            }
        )
        if acquired_frames != count_plan(sequence)["total_frames"]:
            raise RuntimeError(
                f"实际帧数 {acquired_frames} ≠ 计划 {count_plan(sequence)['total_frames']}"
            )
        print(
            f"完成: {acquired_frames} 帧, 曝光 {exposure:.5f} ms, "
            f"目录 {args.out}"
        )
        return 0
    except BaseException as exc:  # policy: 中止路径必须留记录并释放设备
        abort = {
            "type": type(exc).__name__,
            "message": str(exc),
            "utc": _utcnow(),
            "frames_acquired": acquired_frames,
        }
        record.update(
            {
                "status": "aborted",
                "started_utc": started_utc,
                "finished_utc": _utcnow(),
                "lock": lock_info,
                "abort": abort,
                "acquired_frames": acquired_frames,
            }
        )
        raise
    finally:
        if lock is not None:
            lock.release()
            record["lock_released_utc"] = _utcnow()
        if args.out.exists():
            (args.out / "recapture_record.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--camera", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--bursts", type=int, default=BURST_COUNT)
    parser.add_argument("--frames-per-burst", type=int, default=FRAMES_PER_BURST)
    parser.add_argument("--anchor-frames", type=int, default=ANCHOR_FRAMES)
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

    if args.bursts < 1:
        parser.error("--bursts 必须 ≥ 1")
    if args.frames_per_burst < 5:
        parser.error("--frames-per-burst 必须 ≥ 5（协议要求每组 ≥5 帧）")
    if args.anchor_frames < 1:
        parser.error("--anchor-frames 必须 ≥ 1")
    if args.exposure_ms >= EXPOSURE_FORBIDDEN_MS:
        parser.error(f"种子曝光不能触及禁用档 {EXPOSURE_FORBIDDEN_MS:g} ms")

    args.out = Path(args.out)
    sequence = build_sequence(
        args.bursts, args.frames_per_burst, args.anchor_frames
    )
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
        print(f"中止: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"数据已保留: {args.out}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
