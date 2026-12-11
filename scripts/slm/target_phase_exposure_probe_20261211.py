# -*- coding: utf-8 -*-
"""三档 flat gray0 曝光线性探针（第 1 步上机门，绝不自动进目标对照）。

背景
----
上一轮曝光上限估计被噪声底毒化，给出 ~2.093 ms 的假上限。本探针只做一件事：
用 **flat gray0 全帧** 在三个曝光档（默认 0.2 / 2 / 20 ms）各采一帧原生 uint16
整幅图，判断「峰值是否真的随曝光上升」，从而区分「激光已出光」与「只有 ~40
counts 的噪声平台」。

判据（写死在本文件，也写进 manifest 的 ``criteria``）
-----------------------------------------------------
* ``strong_saturated``（pass）：最低档已饱和，或全部档饱和 —— 光强到连最低档都
  过曝，直接确认出光。
* ``constant``（stop）：非饱和档峰值极差 ``<= max(3, 0.1 * 中位峰值)`` —— 典型
  就是 ~40 counts 的噪声平台（上一轮假上限的形态）。
* ``approx_linear``（pass）：非饱和档峰值随曝光单调上升；信号（峰值 - 中位背景）
  高于噪声余量；整体 log-log 斜率 ``alpha in [0.30, 1.70]``；最高档信号
  ``>= 5%`` 满量程。
* ``inconclusive``（stop）：其余情况。**弱均值上涨**因最高档信号/斜率不足，不判
  pass。

0.2 ms 若已饱和，按 ``--strong-low-ms``（默认 0.05）改采低档并记录
``strong_light_branch``，同时停止更高档以免无意义饱和。

设备纪律
--------
* 构造相机 **之前** 显式设 ``AO_DAHENG_MAX_EXPOSURE_MS=300``，并核对设备实际曝光
  量程与每档读回；结束恢复原环境值。
* 先查占用相机的 Python 采集进程（MCP 服务不算），再原子取得仓库根 ``bench.lock``；
  取锁后持锁空等 ``--post-acquire-delay-s``（默认 210 s）再复查占用。
* 设备 ``-10002 / 未找到USB设备`` 只判一次即停，不重试。
* 结束顺序固定：SLM gray0 复位 → SLM close → 相机 close → repo 锁释放；每步失败
  只记录，不覆盖主错误。

用法（仓库根，项目 .venv）::

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_exposure_probe_20261211.py --dry-run

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_exposure_probe_20261211.py \\
        --out-dir data/debug/target_phase_tool_20261211/exposure_probe_live \\
        --wait-until-idle 900 --post-acquire-delay-s 210
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from scripts.slm import target_phase_tool_capture_20261211 as tool
from ao_shaping.utils.slm.bench_constants import SLM_PANEL_H, SLM_PANEL_W

SELF_PATH = Path(__file__).resolve()
DEFAULT_OUT = REPO_ROOT / "data/debug/target_phase_tool_20261211/exposure_probe_live"

#: 本台上机硬约束（与采集入口同源）。
EXPECTED_CAM_TYPE = tool.EXPECTED_CAM_TYPE
EXPECTED_CAM_ID = tool.EXPECTED_CAM_ID
EXPECTED_CAM_IP = tool.EXPECTED_CAM_IP
EXPECTED_CAM_BIT_DEPTH = tool.EXPECTED_CAM_BIT_DEPTH
EXPECTED_CAM_FULL_SHAPE_WH = tool.EXPECTED_CAM_FULL_SHAPE_WH
EXPECTED_SLM_NUMBER = tool.EXPECTED_SLM_NUMBER
EXPECTED_SLM_WAVELENGTH_NM = tool.EXPECTED_SLM_WAVELENGTH_NM
EXPECTED_SLM_DRIVE_BOARD = tool.EXPECTED_SLM_DRIVE_BOARD

#: 构造相机前显式设置的曝光安全上限（ms）。它只约束估计器，不钳制设备量程。
EXPOSURE_LIMIT_ENV = "AO_DAHENG_MAX_EXPOSURE_MS"
EXPOSURE_LIMIT_ENV_VALUE = "300"

DEFAULT_EXPOSURES = (0.2, 2.0, 20.0)
DEFAULT_STRONG_LOW_MS = 0.05

#: 判据常数（显式写出，便于复现与调参）。
CONST_ABS_COUNTS = 3.0
CONST_REL = 0.10
NOISE_MARGIN_MIN = 5.0
NOISE_MARGIN_FRAC = 0.02
ALPHA_MIN = 0.30
ALPHA_MAX = 1.70
TOP_SIGNAL_FRAC = 0.05

LINEAR_CRITERION = (
    "strong_saturated: 最低档或全部档饱和(saturated_px>0) => pass; "
    "constant: 非饱和档峰值极差 <= max(3, 0.1*中位峰值) => stop(~40 噪声平台); "
    "approx_linear: 非饱和档峰值随曝光单调上升, 信号(峰值-中位背景)>噪声余量, "
    f"整体 log-log 斜率 alpha in [{ALPHA_MIN}, {ALPHA_MAX}], 且最高档信号 >= "
    f"{TOP_SIGNAL_FRAC:.0%} 满量程 => pass; "
    "其余 inconclusive => stop. 弱均值上涨不判 pass."
)


# --------------------------------------------------------------------------- #
# 判据
# --------------------------------------------------------------------------- #
def _resolve_full_scale(cam: Any, frame: np.ndarray, bit_depth: int) -> float:
    """优先按相机生效位深取满量程；不可用则按请求位深兜底。"""
    try:
        return float(cam.effective_full_scale(frame))
    except Exception:
        return float(2 ** int(bit_depth) - 1)


def classify_ladder(rows: list[dict[str, Any]], full_scale: float) -> dict[str, Any]:
    """按本文件顶部判据给三档/多档结果。纯函数，不碰硬件。"""
    result: dict[str, Any] = {
        "verdict": "inconclusive",
        "pass": False,
        "reason": "",
        "alpha": None,
        "noise_margin": None,
        "signals": None,
        "top_signal_frac": None,
    }
    if not rows:
        result["reason"] = "没有采集到任何帧"
        return result

    def mark(verdict: str, passed: bool, reason: str) -> dict[str, Any]:
        result["verdict"] = verdict
        result["pass"] = passed
        result["reason"] = reason
        return result

    peaks = [float(r["peak"]) for r in rows]
    sats = [int(r["saturated_px"]) for r in rows]
    non_sat = [r for r in rows if int(r["saturated_px"]) == 0]

    # 1) 最低档已饱和，或全部饱和 —— 光强到连最低档都过曝。
    if sats[0] > 0 or not non_sat:
        return mark("strong_saturated", True,
                    "最低档已饱和或全部档饱和（光强足以确认出光）")

    ns_peaks = [float(r["peak"]) for r in non_sat]
    if len(non_sat) < 2:
        # 只有一档非饱和：若存在饱和档则光强足以饱和；否则无法判线性。
        if any(sats):
            return mark("strong_saturated", True,
                        "仅一档非饱和但存在饱和档（光强足以饱和）")
        return mark("inconclusive", False, "非饱和档不足 2 个，无法判线性")

    spread = max(ns_peaks) - min(ns_peaks)
    tol = max(CONST_ABS_COUNTS, CONST_REL * float(np.median(ns_peaks)))
    if spread <= tol:
        return mark("constant", False,
                    (f"非饱和档峰值极差 {spread:.1f} <= {tol:.1f} "
                     f"(中位 {float(np.median(ns_peaks)):.1f})，判为噪声平台"))

    margin = max(NOISE_MARGIN_MIN, NOISE_MARGIN_FRAC * float(full_scale))
    signals = [float(r["peak"]) - float(r["median"]) for r in non_sat]
    result["noise_margin"] = margin
    result["signals"] = signals

    valid = [(r, s) for r, s in zip(non_sat, signals) if s > margin]
    if len(valid) < 2:
        return mark("inconclusive", False,
                    f"高于噪声余量 {margin:.1f} 的信号点不足 2 个")

    exps = [float(r["exposure_ms_readback"]) for r, _ in valid]
    sig = [s for _, s in valid]
    if any(sig[i + 1] <= sig[i] for i in range(len(sig) - 1)):
        return mark("inconclusive", False, "峰值非单调上升")
    if exps[-1] <= exps[0]:
        return mark("inconclusive", False, "有效曝光未递增")

    alpha = math.log(sig[-1] / sig[0]) / math.log(exps[-1] / exps[0])
    result["alpha"] = alpha
    if not (ALPHA_MIN <= alpha <= ALPHA_MAX):
        return mark("inconclusive", False,
                    f"log-log 斜率 {alpha:.3f} 不在 [{ALPHA_MIN}, {ALPHA_MAX}]")

    top_frac = sig[-1] / float(full_scale)
    result["top_signal_frac"] = top_frac
    if top_frac < TOP_SIGNAL_FRAC:
        return mark("inconclusive", False,
                    (f"最高档信号占满量程 {top_frac:.3f} < {TOP_SIGNAL_FRAC:.3f}，"
                     "弱均值上涨不判 pass"))

    return mark("approx_linear", True,
                (f"单调上升且 log-log 斜率 {alpha:.3f}，"
                 f"最高档信号 {top_frac:.3f} 满量程"))


# --------------------------------------------------------------------------- #
# 采集
# --------------------------------------------------------------------------- #
def _clamp_exposure(value: float, exp_range: tuple[float, float]) -> float:
    lo, hi = float(exp_range[0]), float(exp_range[1])
    return float(min(max(float(value), lo), hi))


def _capture_level(cam: Any, slm: Any, rec: legacy.Recorder, exposure_ms: float, *,
                   idx: int, gray: np.ndarray, gray_sha: str, settle_s: float,
                   full_scale: float | None, bit_depth: int,
                   sleep: Any) -> tuple[dict[str, Any], float]:
    """改曝光(触发驱动排空旧帧) → 下发 gray0 → 整幅取帧 → 落盘。"""
    requested = float(exposure_ms)
    readback = float(legacy._set_exposure(cam, requested))
    delta = readback - requested
    if abs(delta) > 1e-3:
        logger.warning("[exposure] 请求 {} ms，设备读回 {} ms（差 {:+.4f} ms，"
                       "可能被量程或整数 µs 量化钳制）", requested, readback, delta)
    slm.display_data(gray)
    sleep(float(settle_s))
    frame = legacy._read_frame(cam)
    if full_scale is None:
        full_scale = _resolve_full_scale(cam, frame, bit_depth)

    peak = int(frame.max())
    mean = float(frame.mean())
    median = float(np.median(frame))
    saturated_px = int(legacy._saturation_count(frame, full_scale))
    row = rec.save_frame(
        frame,
        rel_path=f"exposure/level_{idx:02d}_{requested:g}ms.npy",
        label=f"exposure_level_{idx:02d}",
        role="zero",
        extra={
            "requested_ms": requested,
            "exposure_ms_readback": readback,
            "readback_delta_ms": float(delta),
            "peak": peak,
            "mean": mean,
            "median": median,
            "saturated_px": saturated_px,
            "full_scale": float(full_scale),
            "gray_path": "phases/gray0_flat.npy",
            "gray_sha256": gray_sha,
        },
    )
    return row, float(full_scale)


def _capture_ladder(cam: Any, slm: Any, rec: legacy.Recorder, *,
                    exposures: list[float], strong_low_ms: float,
                    settle_s: float, bit_depth: int, warmup_frames: int = 1,
                    sleep: Any = time.sleep
                    ) -> tuple[list[dict[str, Any]], float | None, bool, bool]:
    """三档 flat gray0 采集；0.2 饱和则改采低档并停高档。"""
    gray = np.zeros((int(SLM_PANEL_H), int(SLM_PANEL_W)), dtype=np.uint16)
    rec.save_phase(gray, rel_path="phases/gray0_flat.npy", label="gray0_flat",
                   phase_rad=gray.astype(np.float64))
    gray_sha = legacy._sha256_array(gray)

    # 打开后先丢 warmup 帧，保证第一档不是流水线里的陈旧帧。
    for _ in range(max(0, int(warmup_frames))):
        legacy._read_frame(cam)

    rows: list[dict[str, Any]] = []
    full_scale: float | None = None
    strong_light = False
    high_levels_stopped = False

    row, full_scale = _capture_level(
        cam, slm, rec, exposures[0], idx=1, gray=gray, gray_sha=gray_sha,
        settle_s=settle_s, full_scale=full_scale, bit_depth=bit_depth, sleep=sleep)
    rows.append(row)

    if int(row["saturated_px"]) > 0:
        # 最低档已饱和：改采低档，并停止更高档以免无意义饱和。
        strong_light = True
        row, full_scale = _capture_level(
            cam, slm, rec, strong_low_ms, idx=2, gray=gray, gray_sha=gray_sha,
            settle_s=settle_s, full_scale=full_scale, bit_depth=bit_depth,
            sleep=sleep)
        rows.append(row)
        high_levels_stopped = True
    else:
        for idx, exposure in enumerate(exposures[1:], start=2):
            row, full_scale = _capture_level(
                cam, slm, rec, exposure, idx=idx, gray=gray, gray_sha=gray_sha,
                settle_s=settle_s, full_scale=full_scale, bit_depth=bit_depth,
                sleep=sleep)
            rows.append(row)

    return rows, full_scale, strong_light, high_levels_stopped


# --------------------------------------------------------------------------- #
# 设备构造（测试可替换）
# --------------------------------------------------------------------------- #
def _create_camera(ns: argparse.Namespace, exposure_ms: float) -> Any:
    from ao_shaping.drivers.ccd.common import create_camera

    return create_camera(ns.cam_type, ns.cam_id,
                         exposure_time_ms=float(exposure_ms),
                         bit_depth=int(ns.bit_depth))


def _create_slm(ns: argparse.Namespace) -> Any:
    from ao_shaping.drivers.slm.santec import Santec

    return Santec(slm_number=int(ns.slm_number),
                  wavelength=int(ns.slm_wavelength), video_mode=0)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _live_command(ns: argparse.Namespace) -> str:
    argv = [
        sys.executable, str(SELF_PATH),
        "--out-dir", str(Path(ns.out_dir).resolve()),
        "--exposures", *[f"{float(e):g}" for e in ns.exposures],
        "--strong-low-ms", f"{float(ns.strong_low_ms):g}",
        "--wait-until-idle", f"{float(ns.wait_until_idle):g}",
        "--post-acquire-delay-s", f"{float(ns.post_acquire_delay_s):g}",
    ]
    return subprocess.list2cmdline(argv)


def _dry_run(ns: argparse.Namespace) -> int:
    exposures = [float(e) for e in ns.exposures]
    logger.info("[dry-run] 未开硬件、未取锁、未写输出")
    logger.info("[env] {}={}（构造相机前设置，结束恢复原值）",
                EXPOSURE_LIMIT_ENV, EXPOSURE_LIMIT_ENV_VALUE)
    logger.info("[plan] 三档 flat gray0 全帧采集: {} ms；0.2 饱和则改采 {} ms 并停高档",
                exposures, float(ns.strong_low_ms))
    logger.info("[criteria] {}", LINEAR_CRITERION)
    logger.info("[identity] 期望 cam_type={} cam_id={} ip={} bit_depth={} "
                "full_shape_wh={} | slm #{} wavelength={}nm drive_board={}",
                EXPECTED_CAM_TYPE, EXPECTED_CAM_ID, EXPECTED_CAM_IP,
                EXPECTED_CAM_BIT_DEPTH, list(EXPECTED_CAM_FULL_SHAPE_WH),
                EXPECTED_SLM_NUMBER, EXPECTED_SLM_WAVELENGTH_NM,
                EXPECTED_SLM_DRIVE_BOARD)
    logger.info("[out] {}", Path(ns.out_dir).resolve())
    logger.info("[note] 本入口绝不自动进入目标对照；通过后由主会话决定下一步")
    logger.info("[command] {}", _live_command(ns))
    return 0


def _run_live(ns: argparse.Namespace) -> int:
    out_dir = Path(ns.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        logger.error("[out] {} 非空，拒绝覆盖已有采集", out_dir)
        return 3
    out_dir.mkdir(parents=True, exist_ok=True)

    deadline = time.monotonic() + max(0.0, float(ns.wait_until_idle))
    hits = tool._wait_for_camera_idle(deadline)
    if hits:
        logger.error("[camera] 等待 {:.0f}s 后仍有 {} 个占用相机的 Python 进程，停手：",
                     float(ns.wait_until_idle), len(hits))
        for proc in hits:
            logger.error("  pid={} ppid={} {}", proc.pid, proc.ppid, proc.cmdline)
        return 3

    lock = None
    try:
        lock = tool.RepoBenchLock.acquire(
            tool.REPO_BENCH_LOCK, wait_s=max(0.0, deadline - time.monotonic()),
            note="target_phase_exposure_probe_20261211")
    except OSError as exc:
        logger.exception("[lock] 取锁失败: {}", exc)
        return 3
    if lock is None:
        return 3

    cam = slm = None
    cam_opened = False
    slm_opened = False
    slm_usable = False
    rec: legacy.Recorder | None = None
    manifest: dict[str, Any] = {}
    close_errors: list[str] = []
    previous_env = os.environ.get(EXPOSURE_LIMIT_ENV)
    try:
        if float(ns.post_acquire_delay_s) > 0:
            logger.info("[lock] 持锁空等 {:.1f}s（SLM 两次开关间隔 >200s）",
                        float(ns.post_acquire_delay_s))
            time.sleep(float(ns.post_acquire_delay_s))
        hits = tool._camera_occupiers()
        if hits:
            raise tool.CameraBusyStop(
                f"持锁 {float(ns.post_acquire_delay_s):.0f}s 后仍有 {len(hits)} 个"
                " Python 进程占用相机")

        # 🔴 构造相机之前显式设曝光安全上限。
        os.environ[EXPOSURE_LIMIT_ENV] = EXPOSURE_LIMIT_ENV_VALUE

        manifest = {
            "task": "target_phase_exposure_probe_20261211",
            "generated_at_utc": tool._utc_now(),
            "git_head": legacy._git_head(),
            "mode": "live",
            "args": {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in vars(ns).items()},
            "device": {
                "slm_number": int(ns.slm_number),
                "cam_type": ns.cam_type,
                "cam_id": int(ns.cam_id),
                "bit_depth": int(ns.bit_depth),
                "panel_shape": [int(SLM_PANEL_H), int(SLM_PANEL_W)],
                "exposure_limit_env": {
                    "name": EXPOSURE_LIMIT_ENV,
                    "value": EXPOSURE_LIMIT_ENV_VALUE,
                    "previous": previous_env,
                },
            },
            "criteria": LINEAR_CRITERION,
            "exposures_requested": [float(e) for e in ns.exposures],
            "captures": [],
            "full_scale": None,
            "verdict": None,
            "strong_light_branch": False,
            "high_levels_stopped": False,
            "capture_complete": False,
            "stop_reason": None,
        }
        rec = legacy.Recorder(out_dir, manifest)

        cam = _create_camera(ns, float(ns.exposures[0]))
        tool._open_once(cam, "相机")
        cam_opened = True

        exp_range = tuple(cam.get_exposure_range())
        manifest["device"]["exposure_range_ms"] = [float(exp_range[0]),
                                                   float(exp_range[1])]
        exposures_eff = [_clamp_exposure(e, exp_range) for e in ns.exposures]
        strong_low_eff = _clamp_exposure(float(ns.strong_low_ms), exp_range)
        for requested, effective in zip(ns.exposures, exposures_eff):
            if abs(float(requested) - float(effective)) > 1e-9:
                logger.warning("[exposure] 请求 {} ms 超出设备量程，钳到 {} ms",
                               float(requested), float(effective))
        manifest["exposures_effective"] = exposures_eff
        manifest["strong_low_ms_effective"] = strong_low_eff
        logger.info("[exposure] 设备量程 {}–{} ms；生效档 {} ms（低档备用 {} ms）",
                    exp_range[0], exp_range[1], exposures_eff, strong_low_eff)

        slm = _create_slm(ns)
        tool._open_once(slm, "SLM")
        slm_opened = True
        slm.require_drive_board()
        slm_usable = True
        wavelength_info = list(slm.get_wavelength_info())
        manifest["device"]["wavelength_info"] = wavelength_info
        logger.info("[device] 相机与 SLM 已打开（一次 open）")

        identity = tool._verify_device_identity(cam, slm, ns, wavelength_info)
        manifest["device"]["identity"] = identity
        logger.info("[identity] pass={} mismatches={} unavailable={}",
                    identity["pass"], identity["mismatches"],
                    sorted(identity["unavailable"]))
        if not identity["pass"]:
            raise tool.DeviceIdentityError(
                "已打开句柄身份核对不符（未新增 open）: "
                + ", ".join(identity["mismatches"]))

        rows, full_scale, strong_light, high_stopped = _capture_ladder(
            cam, slm, rec, exposures=exposures_eff, strong_low_ms=strong_low_eff,
            settle_s=float(ns.settle_s), bit_depth=int(ns.bit_depth),
            warmup_frames=int(ns.warmup_frames), sleep=time.sleep)
        manifest["captures"] = rows
        manifest["full_scale"] = full_scale
        manifest["strong_light_branch"] = bool(strong_light)
        manifest["high_levels_stopped"] = bool(high_stopped)

        verdict = classify_ladder(rows, float(full_scale))
        manifest["verdict"] = verdict
        manifest["capture_complete"] = True
        rec.flush()
        logger.info("[verdict] {} pass={} reason={}", verdict["verdict"],
                    verdict["pass"], verdict["reason"])
        if verdict["pass"]:
            logger.info("[done] 曝光判据通过（第 1 步门）；本入口不进目标对照，"
                        "由主会话决定下一步。输出 {}", out_dir)
            return 0
        manifest["stop_reason"] = f"exposure verdict={verdict['verdict']}: {verdict['reason']}"
        logger.error("[stop] 曝光判据未通过：{}", manifest["stop_reason"])
        rec.flush()
        return 2

    except tool.DeviceAbsentHardStop as exc:
        manifest["stop_reason"] = str(exc)
        logger.error("[device] {}", exc)
        if rec is not None:
            rec.flush()
        return 4
    except tool.CameraBusyStop as exc:
        manifest["stop_reason"] = str(exc)
        logger.error("[camera] {}", exc)
        if rec is not None:
            rec.flush()
        return 3
    except tool.DeviceIdentityError as exc:
        manifest["stop_reason"] = str(exc)
        logger.error("[identity] {}", exc)
        if rec is not None:
            rec.flush()
        return 5
    except Exception as exc:
        manifest["stop_reason"] = repr(exc)
        if tool._looks_absent(f"{type(exc).__name__}: {exc}"):
            logger.error("[device] -10002/未找到USB设备，只判一次不重试: {!r}", exc)
            if rec is not None:
                rec.flush()
            return 4
        logger.exception("[fail] 采集异常")
        if rec is not None:
            rec.flush()
        return 1
    finally:
        shutdown = tool._shutdown_sequence(
            cam, slm,
            cam_opened=cam_opened, slm_opened=slm_opened,
            slm_reset_enabled=slm_usable,
            panel_shape=(int(SLM_PANEL_H), int(SLM_PANEL_W)),
            lock=lock, close_errors=close_errors)
        if previous_env is None:
            os.environ.pop(EXPOSURE_LIMIT_ENV, None)
        else:
            os.environ[EXPOSURE_LIMIT_ENV] = previous_env
        released_at = shutdown["lock_release"]["at_utc"] or tool._utc_now()
        release_record = {
            "released_at_utc": released_at,
            "release_sequence": ("SLM gray0 -> SLM close -> camera close -> "
                                 "bench.lock release"),
            "shutdown": shutdown,
            "devices": {
                "slm": {"number": int(ns.slm_number),
                        "wavelength_nm": int(ns.slm_wavelength),
                        **shutdown["devices"]["slm"]},
                "camera": {"type": ns.cam_type, "cam_id": int(ns.cam_id),
                           **shutdown["devices"]["camera"]},
            },
            "closed_normally": shutdown["closed_normally"],
            "close_errors": close_errors,
            "lock_path": str(tool.REPO_BENCH_LOCK),
            "lock_token": lock.token if lock is not None else None,
            "lock_released": shutdown["lock_release"]["released"],
            "lock_released_at_utc": shutdown["lock_release"]["at_utc"],
            "capture_complete": bool(manifest.get("capture_complete", False)),
            "stop_reason": manifest.get("stop_reason"),
        }
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "device_release.json").write_text(
                json.dumps(release_record, ensure_ascii=False, indent=2),
                encoding="utf-8")
        except OSError:
            logger.exception("[release] 写释放记录失败")
        logger.info("[release] at={} gray0={} slm_closed={} camera_closed={} "
                    "lock_released={} capture_complete={}", released_at,
                    shutdown["slm_flat_gray0"]["ok"],
                    shutdown["devices"]["slm"]["closed"],
                    shutdown["devices"]["camera"]["closed"],
                    shutdown["lock_release"]["released"],
                    release_record["capture_complete"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="三档 flat gray0 曝光线性探针（第 1 步上机门）")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--exposures", type=float, nargs="+",
                        default=list(DEFAULT_EXPOSURES),
                        help="三档曝光 (ms)，默认 0.2 2 20")
    parser.add_argument("--strong-low-ms", type=float,
                        default=DEFAULT_STRONG_LOW_MS,
                        help="0.2 饱和时改采的低档 (ms)，默认 0.05")
    parser.add_argument("--cam-type", default=EXPECTED_CAM_TYPE)
    parser.add_argument("--cam-id", type=int, default=EXPECTED_CAM_ID)
    parser.add_argument("--slm-number", type=int, default=EXPECTED_SLM_NUMBER)
    parser.add_argument("--slm-wavelength", type=int,
                        default=EXPECTED_SLM_WAVELENGTH_NM)
    parser.add_argument("--bit-depth", type=int, default=EXPECTED_CAM_BIT_DEPTH)
    parser.add_argument("--settle-s", type=float, default=0.05)
    parser.add_argument("--warmup-frames", type=int, default=1)
    parser.add_argument("--wait-until-idle", type=float, default=900.0)
    parser.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印计划，不开硬件、不取锁、不写输出")
    return parser


def main(argv: list[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    if len(ns.exposures) < 2:
        logger.error("[args] 至少需要两档曝光，收到 {}", ns.exposures)
        return 1
    if ns.dry_run:
        return _dry_run(ns)
    return _run_live(ns)


if __name__ == "__main__":
    raise SystemExit(main())
