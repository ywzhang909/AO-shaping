"""纯倾斜定性验证：确认零级光斑能否被引出分析窗口。

背景
----
第三次上机（``session_20261201_045625``）离线判读：实测场对命令相位几乎不响应
（帧间互相关 ≥0.988），peak/mean 恒 2.5（目标矩形 4.57），窗口能量仅占全幅
0.35%。假设零级光斑/弥散背景淹没整形图案。本脚本在控制网格上写纯线性斜坡，
扫描幅度，验证零级峰是否能被引出分析窗口、窗口内是否出现可整形的对比度。

为什么用大幅值（不要改成 0.001）
--------------------------------
``create_phase_from_array`` 对弧度做 mod 2π，线性斜坡因此就是**闪耀光栅**；
多圈绕回不是 bug，而是把光引到 +1 级的正常方式。按 2f 光路 f=125 mm、
λ=1064 nm、面板间距 8 µm、CCD 像元 2.2 µm 估算，远场位移
``Δx_px ≈ 1203 * alpha``（alpha 单位 rad/控制像素）：
``0.02 → 24 px``、``0.05 → 60 px``、``0.1 → 120 px``，均大于窗口半宽 12 px。
0.001–0.005 只移动 1–6 px，无法把零级引出窗口，验证会失效。

轴向（2026-12-01 实测）
-----------------------
相位斜坡写在控制网格的 +x（列增大），但远场 +1 级位移出现在 CCD 的 **−y**
（行减小）：实测 22/59/118 px，与上式 24/60/120 px 的量级一致、方向正交。
这与 ``src/ao_shaping/drivers/slm/AGENTS.md`` 记录的「SLM 轴 ↔ 相机轴存在
90° 交换」相符；判读时按 -y 找衍射级，不要按 +x 找不到就误判「相位没进光束」。
注意：零级峰本身不动（闪耀光栅把能量分到 ±1 级，零级位置不变），动的是衍射级。

模式
----
* 默认（不带 ``--execute``）：**plan-only**。打印采集计划 JSON，不导入驱动、
  不占设备。
* ``--self-check``：离线自检（合成帧峰值定位、窗口统计、FAULT 判定、倾斜范围）。
* ``--execute``：真实采集。先拿 ``DeviceLock``，整场只开关设备一次：
  零相位参考帧 → 扫描 N 个倾斜幅度 → 每帧落盘 → 关设备 → 释放锁。

设备纪律
--------
* 每步停留 ``--settle-s``（默认 0.2 s），与既有上机一致；
* 每次 SLM 下发对应一次 CCD 采集并写 ``phases/`` + ``frames/`` + ``records.jsonl``；
* SLM 状态异常（error/closed）或相邻温度跳变 >2 °C 立即 FAULT 中止；
* 不控制激光；停止时保留最后下发的相位（不做归零复位）。

落盘
----
``phases/*.npy``（控制网格弧度）、``frames/*.npy``（原始帧）、
``records.jsonl``（逐次下发/帧/状态）、``summary.json``、``config.json``、
``release.json``（锁释放记录）。
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

# 与第三次上机保持一致的参数
CENTRE_X = 1226.0
CENTRE_Y = 1105.0
SPAN = 12
EXPOSURE_MS = 0.05
GRID_SIZE = 640
DEFAULT_TILT_SWEEP = "0.02,0.05,0.1"
DEFAULT_OUT = "data/debug/tilt_verification_20261201"

# 2f 光路估算：Δx_px ≈ f·(λ/2π)·(alpha/pitch) / ccd_pixel
FOCAL_M = 0.125
LAMBDA_M = 1064e-9
SLM_PITCH_M = 8e-6
CCD_PIXEL_M = 2.2e-6
EXPECTED_SHIFT_PX_PER_RAD_PER_PX = (
    FOCAL_M * LAMBDA_M / (2.0 * np.pi) / SLM_PITCH_M / CCD_PIXEL_M
)


class _Fault(RuntimeError):
    """设备状态异常或温度跳变，须立即中止。"""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def build_tilt_phase(alpha: float, grid_size: int = GRID_SIZE) -> np.ndarray:
    """在控制网格上生成沿 +x 方向的纯倾斜相位（弧度，未包裹）。

    ``P[y, x] = alpha * (x - cx)``，``alpha`` 单位 rad/控制像素。
    ``create_phase_from_array`` 负责 mod 2π、转灰度、按面板重采样。
    """
    centre = (grid_size - 1) / 2.0
    x = np.arange(grid_size, dtype=np.float32) - centre
    return np.tile(alpha * x, (grid_size, 1)).astype(np.float32)


def analyse_frame(frame: np.ndarray, grid: np.ndarray) -> dict[str, float]:
    """统计一帧的峰值位置、窗口能量与对比度。

    零级峰中心用正式判据口径 ``zero_order_center_by_method(..., "ellipse")``
    （半高连通域二阶矩中心），argmax 只作历史对照记录。
    """
    from ao_shaping.gui.slm.closed_loop_shaping import sample_on_grid
    from ao_shaping.gui.slm.continuous_shaping import measured_frame_bias
    from ao_shaping.utils.image.zero_order import zero_order_center_by_method

    full_peak = float(frame.max())
    full_mean = float(frame.mean())
    # 正式判据口径：椭圆中心（半高连通域二阶矩中心），返回 (x, y)
    peak_x, peak_y = zero_order_center_by_method(frame, "ellipse")
    # 历史对照：全局 argmax
    iy_arg, ix_arg = np.unravel_index(int(np.argmax(frame)), frame.shape)

    field = sample_on_grid(frame, grid)
    bias = float(measured_frame_bias(frame))
    field = np.clip(field - bias, 0.0, None)

    win_peak = float(field.max())
    win_mean = float(field.mean())
    win_cv = float(field.std() / field.mean()) if win_mean > 0 else 0.0
    win_peak_to_mean = float(win_peak / win_mean) if win_mean > 0 else 0.0

    full_sum = float(frame.sum())
    win_sum = float(field.sum())
    win_frac = float(win_sum / full_sum) if full_sum > 0 else 0.0
    full_scale = float(np.iinfo(frame.dtype).max) if np.issubdtype(frame.dtype, np.integer) else 255.0

    return {
        "full_peak": full_peak,
        "full_mean": full_mean,
        "full_scale": full_scale,
        "saturated_fraction": float(np.mean(frame >= full_scale)),
        # 椭圆中心（正式判据口径）
        "peak_row": int(peak_y),
        "peak_col": int(peak_x),
        # argmax 对照
        "peak_row_argmax": int(iy_arg),
        "peak_col_argmax": int(ix_arg),
        "window_peak": win_peak,
        "window_mean": win_mean,
        "window_cv": win_cv,
        "window_peak_to_mean": win_peak_to_mean,
        "window_energy_fraction": win_frac,
        "measured_bias": bias,
    }


def _temperature_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    values = value if isinstance(value, (list, tuple)) else [value]
    try:
        return [float(v) for v in values]
    except (TypeError, ValueError):
        return None


def sample_state(
    raw: dict[str, Any], last_temps: tuple[float, ...] | None, tag: str
) -> tuple[dict[str, Any], tuple[float, ...] | None]:
    """按项目契约判读 SLM 状态：error/closed → FAULT；相邻跳变 >2 °C → FAULT。"""
    status = str(raw.get("status", "unavailable"))
    error = None if raw.get("error") is None else str(raw.get("error"))
    payload: dict[str, Any] = {
        "tag": tag,
        "utc": utc_now(),
        "status": status,
        "temperature_c": raw.get("temperature_c"),
        "error": error,
    }
    if status in {"closed", "error"}:
        raise _Fault(f"SLM 状态异常（{tag}）：{error or status}")

    temps_raw = _temperature_list(raw.get("temperature_c"))
    if temps_raw is not None and last_temps is not None:
        shared = min(len(temps_raw), len(last_temps))
        worst = max(
            (abs(temps_raw[i] - last_temps[i]) for i in range(shared)),
            default=0.0,
        )
        if worst > 2.0:
            raise _Fault(
                f"SLM 温度跳变 {worst:.1f} °C > 2.0 °C（{tag}：{last_temps} → {temps_raw}）"
            )
    temps = tuple(temps_raw) if temps_raw is not None else last_temps
    return payload, temps


def self_check() -> int:
    """离线自检：合成帧峰值定位、窗口统计、FAULT 判定、倾斜范围。"""
    from ao_shaping.gui.slm.closed_loop_shaping import analysis_grid
    from scipy.ndimage import gaussian_filter

    grid = analysis_grid((CENTRE_X, CENTRE_Y), SPAN)

    # 合成帧：尺寸覆盖分析窗口，已知位置放高斯峰
    h, w = 1250, 1260
    peak_row, peak_col = int(CENTRE_Y), int(CENTRE_X)
    yy, xx = np.mgrid[0:h, 0:w]
    delta = np.where((yy == peak_row) & (xx == peak_col), 200.0, 0.0)
    synthetic = gaussian_filter(delta, sigma=5.0) + 10.0

    stats = analyse_frame(synthetic.astype(np.float32), grid)
    assert abs(stats["peak_row"] - peak_row) <= 1, stats
    assert abs(stats["peak_col"] - peak_col) <= 1, stats
    assert stats["window_peak_to_mean"] > 1.0, stats
    assert stats["window_cv"] > 0.0, stats
    assert 0.0 <= stats["window_energy_fraction"] <= 1.0, stats

    # 倾斜相位：单调、float32、总跨度 = alpha*(N-1)
    small_grid = 32
    alpha = 0.02
    phase = build_tilt_phase(alpha, grid_size=small_grid)
    assert phase.shape == (small_grid, small_grid), phase.shape
    assert phase.dtype == np.float32, phase.dtype
    assert np.all(np.diff(phase[0]) > 0), "phase must be monotonic"
    expected_range = alpha * (small_grid - 1)
    actual_range = float(phase[0, -1] - phase[0, 0])
    assert abs(actual_range - expected_range) < 1e-4, (actual_range, expected_range)

    # FAULT 判定：状态异常、温度跳变 >2 °C；unavailable 不误报
    for bad in ({"status": "error", "error": "x"}, {"status": "closed"}):
        try:
            sample_state(bad, (30.0, 40.0), "test")
        except _Fault:
            pass
        else:
            raise AssertionError(f"expected fault for {bad}")
    try:
        sample_state({"status": "ok", "temperature_c": [30.0, 42.5]}, (30.0, 40.0), "test")
    except _Fault:
        pass
    else:
        raise AssertionError("expected fault for temperature jump")
    payload, temps = sample_state(
        {"status": "unavailable", "temperature_c": [30.0, 40.1], "error": "no probe"},
        (30.0, 40.0),
        "test",
    )
    assert payload["status"] == "unavailable" and temps == (30.0, 40.1), (payload, temps)

    print("self-check PASS: 峰值定位、窗口统计、倾斜范围、FAULT 判定均正确")
    return 0


def plan_only(args: argparse.Namespace) -> int:
    """打印采集计划 JSON，不导入驱动、不占设备。"""
    shifts = {str(a): round(EXPECTED_SHIFT_PX_PER_RAD_PER_PX * a, 1) for a in args.tilt_sweep}
    plan = {
        "centre": [CENTRE_X, CENTRE_Y],
        "span": SPAN,
        "exposure_ms": EXPOSURE_MS,
        "grid_size": GRID_SIZE,
        "settle_s": args.settle_s,
        "tilt_sweep_rad_per_control_px": args.tilt_sweep,
        "expected_far_field_shift_px": shifts,
        "total_frames": 1 + len(args.tilt_sweep),
        "out_dir": str(args.out),
        "note": "零相位参考帧 + N 个倾斜幅度；整场只开关设备一次，每帧落盘",
    }
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0


def execute(args: argparse.Namespace) -> int:
    """真实采集：开设备 → 零相位参考 → 扫描倾斜 → 落盘 → 关设备 → 释放锁。"""
    from ao_shaping.gui.slm.closed_loop_shaping import analysis_grid
    from ao_shaping.gui.slm.continuous_shaping_bench import SessionHardwareBench
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    grid = analysis_grid((CENTRE_X, CENTRE_Y), SPAN)
    session_dir = Path(args.out) / f"session_{datetime.now(UTC):%Y%m%d_%H%M%S}"
    phases_dir = session_dir / "phases"
    frames_dir = session_dir / "frames"
    phases_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    lock = DeviceLock.default()
    deadline = time.monotonic() + max(0.0, float(args.wait_until_idle))
    while True:
        if lock.acquire(timeout=0.0):
            break
        if time.monotonic() >= deadline:
            logger.error("设备锁未空出，未占用任何设备")
            return 2
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    acquired_utc = utc_now()
    if float(args.post_acquire_delay_s) > 0:
        time.sleep(float(args.post_acquire_delay_s))

    bench = SessionHardwareBench(
        slm_number=1,
        wavelength=1064,
        camera_type="daheng",
        cam_id=0,
        exposure_ms=EXPOSURE_MS,
        settle_s=float(args.settle_s),
        discard_frames=3,
    )
    records: list[dict[str, Any]] = []
    device_info: dict[str, Any] = {}
    last_temps: tuple[float, ...] | None = None
    exit_code = 1
    try:
        bench.open()
        device_info = bench.describe()
        logger.info("设备已打开：{}", device_info)

        def push(label: str, phase: np.ndarray, alpha: float | None) -> None:
            nonlocal last_temps
            slot = bench.apply_phase(phase)
            captured = bench.capture()
            frame = np.asarray(captured.frame)
            name = f"{len(records) + 1:05d}_{label}"
            np.save(phases_dir / f"{name}.npy", phase)
            np.save(frames_dir / f"{name}.npy", frame)

            state, last_temps = sample_state(bench.read_slm_state(), last_temps, label)
            stats = analyse_frame(frame, grid)
            stats.update(
                {
                    "label": label,
                    "alpha": alpha,
                    "slot": slot,
                    "frame_id": captured.frame_id,
                    "frame_monotonic_ns": captured.monotonic_ns,
                    "frame_exposure_ms": captured.exposure_ms,
                    "frame_full_scale": captured.full_scale,
                    "utc": utc_now(),
                    "slm_state": state,
                }
            )
            records.append(stats)
            logger.info(
                "{}: peak={:.0f} @({}, {}) window_peak/mean={:.2f} shift_px≈{}",
                label,
                stats["full_peak"],
                stats["peak_col"],
                stats["peak_row"],
                stats["window_peak_to_mean"],
                "" if alpha is None else round(EXPECTED_SHIFT_PX_PER_RAD_PER_PX * alpha, 1),
            )

        push("zero_phase", np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32), None)
        for alpha in args.tilt_sweep:
            push(f"tilt_{alpha:.4f}", build_tilt_phase(alpha), alpha)

        # 峰值位移（相对零相位）
        if records:
            ref_row, ref_col = records[0]["peak_row"], records[0]["peak_col"]
            for rec in records[1:]:
                rec["peak_delta_row"] = int(rec["peak_row"] - ref_row)
                rec["peak_delta_col"] = int(rec["peak_col"] - ref_col)

        exit_code = 0
    except _Fault as exc:
        logger.error("FAULT：{}", exc)
        (session_dir / "fault.txt").write_text(str(exc), encoding="utf-8")
    except Exception:
        logger.exception("采集异常")
    finally:
        try:
            bench.close()
            logger.info("设备已关闭")
        except Exception:
            logger.exception("关闭设备异常")
        try:
            lock.release()
            released = True
        except Exception:
            logger.exception("释放设备锁异常")
            released = False
        (session_dir / "release.json").write_text(
            json.dumps(
                {
                    "acquired_utc": acquired_utc,
                    "released_utc": utc_now(),
                    "released": released,
                    "exit_code": exit_code,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    (session_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    summary = {
        "session_utc": utc_now(),
        "centre": [CENTRE_X, CENTRE_Y],
        "span": SPAN,
        "exposure_ms": EXPOSURE_MS,
        "grid_size": GRID_SIZE,
        "settle_s": float(args.settle_s),
        "device_info": device_info,
        "expected_shift_px_per_rad_per_px": float(EXPECTED_SHIFT_PX_PER_RAD_PER_PX),
        "results": records,
    }
    (session_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (session_dir / "config.json").write_text(
        json.dumps(
            {
                "centre": [CENTRE_X, CENTRE_Y],
                "span": SPAN,
                "exposure_ms": EXPOSURE_MS,
                "grid_size": GRID_SIZE,
                "settle_s": float(args.settle_s),
                "tilt_sweep": args.tilt_sweep,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    logger.info("采集结束：{} 帧（1 零相位 + {} 倾斜），exit={}", len(records), len(args.tilt_sweep), exit_code)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="纯倾斜定性验证")
    parser.add_argument("--execute", action="store_true", help="真实采集（占设备）")
    parser.add_argument("--self-check", action="store_true", help="离线自检")
    parser.add_argument(
        "--tilt-sweep",
        type=str,
        default=DEFAULT_TILT_SWEEP,
        help="倾斜幅度扫描（rad/控制像素），逗号分隔",
    )
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT), help="输出目录")
    parser.add_argument("--settle-s", type=float, default=0.2, help="每步停留秒数")
    parser.add_argument("--wait-until-idle", type=float, default=0.0, help="等待设备锁秒数")
    parser.add_argument(
        "--post-acquire-delay-s", type=float, default=0.0,
        help="拿到锁后持锁空等秒数（背对背 open/close 场景填 210）",
    )
    args = parser.parse_args(argv)
    args.tilt_sweep = [float(x) for x in args.tilt_sweep.split(",")]

    if args.self_check:
        return self_check()
    if args.execute:
        return execute(args)
    return plan_only(args)


if __name__ == "__main__":
    raise SystemExit(main())
