# -*- coding: utf-8 -*-
"""单进程台架采集：探针调制验证 → 计划 B 光瞳两扫 → 冻结分母 → 计划 A 42 帧。

设计要点
--------
* **一次 open**：SLM #1 与相机只在会话开始时打开一次（厂家控制器背对背
  open/close <200 s 会假死，``ReadSU=-1000`` 只能手动重启），全程 fail-fast。
* **锁与并发**：以 ``DeviceLock.default("bench")`` 为**权威锁**，take→全程持有→
  每阶段前复核；仓库根 ``bench.lock`` 属他车道文件，**不删不抢**，只作为并发哨兵
  记录 ``mtime`` + ``sha256``，采集期间若变化即停手、释放锁、回报。
* **证据口径**：每帧原始 CCD 独立 ``.npy``（相机原始 dtype、全帧尺寸，不量化/
  裁剪/归一化）；相位命令 ``.npy``（驱动实际下发的面板灰度，10-bit 存 uint16，
  见下方说明）；``target``/``core`` 复用 pilot 冻结网格；派生指标进小 JSON。
* **冻结分母**：EE_ROI 与核心区 CV 的分母在采集**前**写入
  ``capture_manifest.json`` 的 ``frozen_denominators``，采集过程不改。
* **停止条件**：仅数据质量门——门控预检失败、台架忙/设备错误、饱和=0 与曝光
  窗口、逐帧相位互异校验失败、漂移参考超出范围。EE_ROI≥0.5 / 核心 CV≤1.5 等
  绝对判线已按用户裁定 C（相对指标口径）从停止条件移除，仅作诊断参照；判定
  改为相对指标（成形帧 vs 0 相位 / vs 同曝光 blaze transfer 基线）。度量不可行
  逐帧标注 ``metric_infeasible``，保留数据，不硬停整轮。

相位灰度 dtype 说明：Santec SLM-200 为 10-bit（0–1023），
``create_phase_from_array`` 输出 uint16。冻结计划里的「uint8 面板灰度」会丢掉
2 bit，故本脚本存**实际下发的 uint16 灰度**并在此声明该偏离，不做 8-bit 量化。

``--dry-run`` 用 stub 设备（无硬件、无锁）跑通全流程并打印计划。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger("target_phase_bench_capture")

TASK_DIR = REPO_ROOT / "data/debug/target_phase_bench_capture_20261209"
DEFAULT_PHASES = TASK_DIR / "phases"
REPO_BENCH_LOCK = REPO_ROOT / "bench.lock"

SEEN_SHAPES = ("square", "triangle", "circle", "star")
ALL_SHAPES = (*SEEN_SHAPES, "cross")
VARIANTS = ("seed", "final")

#: 预声明 core 半径敏感性档位（计划 B）。
SENSITIVITY_RADII = (240.0, 250.0, 262.0, 270.0)
#: 历史 ratio-band 阈值。
RATIO_BAND = 1.10
#: 3% onset 阈值（与 beam_extent 一致）。
ONSET_DROP = 0.03

#: 诊断参照阈值（**非停止条件**）。用户裁定 C（相对指标口径）：EE≥0.5 / CV≤1.5
#: 等绝对判线已从停止条件移除，仅作诊断表参照值记录，不得作硬停依据。
EE_ROI_MIN = 0.5
CORE_CV_MAX = 1.5
ZERO_ORDER_MAX = 0.8
PEARSON_MIN = 0.5
#: target-box 分母下的物理 EE_ROI 上限（agent_notes_20261208 §4，诊断参照）。
PHYSICAL_EE_CAP = {"square": 0.694, "triangle": 0.482, "circle": 0.665, "star": 0.451}
#: 漂移参考数据质量门：零相位帧质心相对 flat_pre 基线的最大允许偏移（CCD px）。
#: 上一轮实测最大质心偏移 1.93 px（offline_hardstop_rootcause.json checks），
#: 15 px 为充裕余量；属操作性数据质量门，非冻结验收判据。
DRIFT_MAX_PX = 15.0
#: 证据曝光数据质量门（用户裁定 C：停止条件只保留数据质量门）：冻结分母/成形帧所用
#: 曝光下，全帧峰值须落在 [2000, 3600] counts 且饱和像素数 = 0。本线自有全帧窗口口径，
#: 取代旧满量程梯（不引用他车道 0.05 ms ~900）。采集前由脚本从 --exposure-a 起点收敛。
EXPOSURE_PEAK_MIN = 2000.0
EXPOSURE_PEAK_MAX = 3600.0
EXPOSURE_MAX_ATTEMPTS = 8


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
            text=True, check=True,
        ).stdout.strip()
    except Exception:  # pragma: no cover - best effort provenance
        return "unknown"


def _repo_lock_state() -> dict[str, Any] | None:
    if not REPO_BENCH_LOCK.exists():
        return None
    st = REPO_BENCH_LOCK.stat()
    return {
        "path": str(REPO_BENCH_LOCK),
        "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
        "size": int(st.st_size),
        "sha256": _sha256_file(REPO_BENCH_LOCK),
        "content": REPO_BENCH_LOCK.read_text(encoding="utf-8", errors="replace").strip(),
    }


def _energy_in_disc(frame: np.ndarray, cx: float, cy: float, radius: float) -> float:
    h, w = frame.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    return float(np.asarray(frame, dtype=np.float64)[disc].sum())


def _sample_window(frame: np.ndarray, camera_xy: np.ndarray) -> np.ndarray:
    """把 CCD 全帧按冻结 ``camera_xy`` 采样成 (H, W) 目标窗口。"""
    xi = camera_xy[..., 0].astype(int)
    yi = camera_xy[..., 1].astype(int)
    if xi.min() < 0 or yi.min() < 0 or xi.max() >= frame.shape[1] or yi.max() >= frame.shape[0]:
        raise RuntimeError(
            f"camera_xy 越界: x[{xi.min()},{xi.max()}] y[{yi.min()},{yi.max()}] "
            f"frame={frame.shape}"
        )
    return frame[yi, xi]


def _second_moment_radius(frame: np.ndarray, cx: float, cy: float) -> float:
    h, w = frame.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.asarray(frame, dtype=np.float64)
    tot = img.sum()
    if tot <= 0:
        return float("nan")
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return float(np.sqrt((img * r2).sum() / tot))


# --------------------------------------------------------------------------- #
# Plan B 判边规则（与 pupil_recompute_benchcalib_20261208.py 并列，不择一）
# --------------------------------------------------------------------------- #
def _rule_argmin(positions: list[int], rel: list[float]) -> dict[str, Any]:
    """全局 argmin 远边 + 3% onset 近边（与 pupil_recompute_benchcalib 一致）。

    有效动态范围（flat - floor）不足时剖面无法定位近边，标记 ``radius_px=None``，
    不伪造 0。
    """
    pos = np.asarray(positions, dtype=float)
    resp = np.asarray(rel, dtype=float)
    floor = float(resp.min())
    flat_ref = float(resp.max())
    dyn = flat_ref - floor
    edge_idx = int(np.argmin(resp))
    edge = int(pos[edge_idx])
    onset = 0
    for i, v in enumerate(resp):
        if v < 1.0 - ONSET_DROP:
            onset = i
            break
    fall_lo = int(pos[onset])
    fall_hi = edge
    radius = (fall_hi - fall_lo) / 2.0
    if radius <= 0.0:
        return {
            "rule": "decide_profile_argmin",
            "floor_rel": floor,
            "flat_ref": flat_ref,
            "effective_dynamic_range": dyn,
            "onset_px": fall_lo,
            "edge_px": fall_hi,
            "fall_width_px": fall_hi - fall_lo,
            "radius_px": None,
            "note": (
                "onset >= edge (radius=%.1f <= 0): profile has no clear "
                "flat-top-then-fall structure; rule inapplicable" % radius
            ),
        }
    return {
        "rule": "decide_profile_argmin",
        "floor_rel": floor,
        "flat_ref": flat_ref,
        "onset_px": fall_lo,
        "edge_px": fall_hi,
        "fall_width_px": fall_hi - fall_lo,
        "radius_px": radius,
        "effective_dynamic_range": dyn,
    }


def _rule_ratio_band(positions: list[int], rel: list[float]) -> dict[str, Any]:
    """历史 ratio-band 规则：首次跌破 ``floor * 1.10`` 为远边。

    若 ``floor * 1.10 >= flat_ref``，整个剖面落入 band，规则无法定位远边，
    标记 ``radius_px=None``，不输出负半径。
    """
    pos = np.asarray(positions, dtype=float)
    resp = np.asarray(rel, dtype=float)
    floor = float(resp.min())
    flat_ref = float(resp.max())
    dyn = flat_ref - floor
    onset = 0
    for i, v in enumerate(resp):
        if v < 1.0 - ONSET_DROP:
            onset = i
            break
    fall_lo = int(pos[onset])
    if floor * RATIO_BAND >= flat_ref:
        return {
            "rule": "ratio_band",
            "floor_rel": floor,
            "flat_ref": flat_ref,
            "effective_dynamic_range": dyn,
            "onset_px": fall_lo,
            "edge_px": None,
            "band": RATIO_BAND,
            "radius_px": None,
            "note": "floor*band >= flat_ref: entire profile inside band; rule cannot locate far edge",
        }
    edge = int(pos[-1])
    for i in range(onset, len(resp)):
        if resp[i] <= floor * RATIO_BAND:
            edge = int(pos[i])
            break
    radius = (edge - fall_lo) / 2.0
    if radius <= 0.0:
        return {
            "rule": "ratio_band",
            "floor_rel": floor,
            "flat_ref": flat_ref,
            "effective_dynamic_range": dyn,
            "onset_px": fall_lo,
            "edge_px": edge,
            "fall_width_px": edge - fall_lo,
            "band": RATIO_BAND,
            "radius_px": None,
            "note": (
                "band edge %d <= onset %d (radius=%.1f <= 0): ratio band "
                "fires before the 3%% onset; rule inapplicable" % (edge, fall_lo, radius)
            ),
        }
    return {
        "rule": "ratio_band",
        "floor_rel": floor,
        "flat_ref": flat_ref,
        "onset_px": fall_lo,
        "edge_px": edge,
        "fall_width_px": edge - fall_lo,
        "radius_px": radius,
        "effective_dynamic_range": dyn,
    }


# --------------------------------------------------------------------------- #
# 记录器
# --------------------------------------------------------------------------- #
@dataclass
class Recorder:
    root: Path
    manifest: dict[str, Any]

    def __post_init__(self) -> None:
        self.frames: list[dict[str, Any]] = []
        self.raw_files: list[dict[str, Any]] = []

    def save_frame(
        self,
        frame: np.ndarray,
        *,
        rel_path: str,
        label: str,
        role: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.ascontiguousarray(frame)
        np.save(path, arr, allow_pickle=False)
        sha = _sha256_file(path)
        row = {
            "path": rel_path,
            "bytes": int(path.stat().st_size),
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "sha256": sha,
            "label": label,
            "role": role,
        }
        if extra:
            row.update(extra)
        self.frames.append(row)
        self.raw_files.append(
            {"path": rel_path, "bytes": row["bytes"], "sha256": sha,
             "dtype": row["dtype"], "shape": row["shape"], "label": label, "role": role}
        )
        return row

    def save_phase(self, gray: np.ndarray, rel_path: str, label: str,
                   phase_rad: np.ndarray) -> dict[str, Any]:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.ascontiguousarray(gray)
        np.save(path, arr, allow_pickle=False)
        row = {
            "path": rel_path,
            "bytes": int(path.stat().st_size),
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "sha256": _sha256_file(path),
            "label": label,
            "role": "phase_command",
            "phase_rad_sha256": _sha256_array(np.asarray(phase_rad, dtype=np.float64)),
            "gray_min": int(arr.min()),
            "gray_max": int(arr.max()),
        }
        self.frames.append(row)
        self.raw_files.append(
            {"path": rel_path, "bytes": row["bytes"], "sha256": row["sha256"],
             "dtype": row["dtype"], "shape": row["shape"], "label": label,
             "role": "phase_command"}
        )
        return row

    def flush(self) -> None:
        self.manifest["frames"] = self.frames
        _atomic_json(self.root / "capture_manifest.json", self.manifest)
        _atomic_json(self.root / "raw_manifest.json", {"raw_files": self.raw_files})


# --------------------------------------------------------------------------- #
# 并发哨兵
# --------------------------------------------------------------------------- #
class SentinelError(RuntimeError):
    """并发哨兵发现他车道占用。"""


class CaptureHardStop(RuntimeError):
    """计划 A 任一「非口径冲突」停止条件触发（任一触发即停手回报）。"""


class Concurrency:
    def __init__(self, lock: Any, baseline: dict[str, Any] | None) -> None:
        self.lock = lock
        self.baseline = baseline
        self.records: list[dict[str, Any]] = []

    def check(self, stage: str) -> None:
        held = bool(self.lock is None or self.lock.is_held_by_me())
        current = _repo_lock_state()
        changed = _repo_lock_changed(self.baseline, current)
        rec = {
            "stage": stage,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "authoritative_lock_held_by_me": held,
            "repo_root_bench_lock": current,
            "repo_root_bench_lock_changed": changed,
        }
        self.records.append(rec)
        logger.info(
            "哨兵[%s] 权威锁持有=%s 仓库根 bench.lock 变化=%s", stage, held, changed
        )
        if not held:
            raise SentinelError(f"权威锁不再由本进程持有（阶段 {stage}）")
        if changed:
            raise SentinelError(f"仓库根 bench.lock 在采集期间变化（阶段 {stage}）")


def _repo_lock_changed(base: dict[str, Any] | None, cur: dict[str, Any] | None) -> bool:
    if base is None and cur is None:
        return False
    if base is None or cur is None:
        return True
    return (base.get("sha256") != cur.get("sha256") or
            base.get("mtime_utc") != cur.get("mtime_utc"))


# --------------------------------------------------------------------------- #
# 设备
# --------------------------------------------------------------------------- #
def _set_exposure(cam: Any, ms: float) -> float:
    ms = float(ms)
    if hasattr(cam, "reset_exposure_time"):
        cam.reset_exposure_time(ms)
    elif hasattr(cam, "set_exposure_time"):
        cam.set_exposure_time(ms)
    else:  # pragma: no cover
        raise RuntimeError("相机不支持设置曝光")
    got = float(cam.get_exposure_time_ms())
    return got


def _read_frame(cam: Any) -> np.ndarray:
    return np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False)).copy()


def _display_and_grab(cam: Any, slm: Any, phase_rad: np.ndarray,
                      settle_s: float) -> tuple[np.ndarray, np.ndarray]:
    gray = np.ascontiguousarray(slm.create_phase_from_array(np.asarray(phase_rad, dtype=np.float64)))
    slm.display_data(gray)
    time.sleep(float(settle_s))
    frame = _read_frame(cam)
    return frame, np.asarray(gray)


def _saturation_count(frame: np.ndarray, full_scale: float) -> int:
    """饱和像素数（达到/超过满量程）。"""
    return int((np.asarray(frame) >= full_scale).sum())


def _determine_exposure_window(cam: Any, slm: Any, args: Any, settle_s: float
                               ) -> tuple[float, np.ndarray, dict[str, Any]]:
    """确定证据曝光：令 0 相位平场全帧峰值落入 [2000, 3600] 且饱和=0。

    用户裁定 C 的数据质量门之一。从 ``args.exposure_a`` 起点按峰值反馈升降曝光，
    满足窗口即返回该帧用于冻结分母；``EXPOSURE_MAX_ATTEMPTS`` 次仍不满足 →
    ``CaptureHardStop``（数据质量门，非形状度量判据）。返回 (exposure_ms, flat, diag)。
    """
    full_scale = float(2 ** int(args.bit_depth) - 1)
    panel = np.zeros((int(args.panel_h), int(args.panel_w)), dtype=np.float64)
    exposure = float(args.exposure_a)
    diag: dict[str, Any] = {"target_peak": [EXPOSURE_PEAK_MIN, EXPOSURE_PEAK_MAX],
                            "full_scale": full_scale, "attempts": []}
    last: tuple[float, np.ndarray, float, int] | None = None
    for attempt in range(EXPOSURE_MAX_ATTEMPTS):
        exposure = _set_exposure(cam, exposure)
        flat, _ = _display_and_grab(cam, slm, panel, settle_s)
        peak = float(flat.max())
        sat = _saturation_count(flat, full_scale)
        diag["attempts"].append({"attempt": attempt, "exposure_ms": exposure,
                                 "peak": peak, "saturation_px": sat})
        last = (exposure, flat, peak, sat)
        if sat == 0 and EXPOSURE_PEAK_MIN <= peak <= EXPOSURE_PEAK_MAX:
            diag.update({"exposure_ms": exposure, "peak": peak, "saturation_px": sat,
                         "converged": True})
            logger.info("证据曝光收敛: exposure=%.4fms peak=%.0f sat=0（窗口 %.0f–%.0f）",
                        exposure, peak, EXPOSURE_PEAK_MIN, EXPOSURE_PEAK_MAX)
            return exposure, flat, diag
        if sat > 0 or peak > EXPOSURE_PEAK_MAX:
            exposure *= 0.6
        elif peak < EXPOSURE_PEAK_MIN:
            exposure *= 1.5
    diag["converged"] = False
    assert last is not None
    raise CaptureHardStop(
        f"曝光窗口/饱和门未收敛: 最后 exposure={last[0]:.4f}ms peak={last[2]:.0f} "
        f"saturation_px={last[3]}，目标峰值 [{EXPOSURE_PEAK_MIN:.0f}, {EXPOSURE_PEAK_MAX:.0f}] 且饱和=0"
    )


# --------------------------------------------------------------------------- #
# 各阶段
# --------------------------------------------------------------------------- #
def _stage_probe(cam, slm, rec: Recorder, args) -> dict[str, Any]:
    panel_shape = (int(args.panel_h), int(args.panel_w))
    zeros = np.zeros(panel_shape, dtype=np.float64)
    settle = float(args.settle_s)

    # 暗场：无软件快门/激光控制，只能取最短曝光的下限帧，并如实标注 beam_blocked=false。
    exp_min = _set_exposure(cam, args.exposure_dark)
    dark, dark_gray = _display_and_grab(cam, slm, zeros, settle)
    rec.save_frame(dark, rel_path="probe/00_dark_pedestal.npy", label="probe_dark",
                   role="dark",
                   extra={"exposure_ms": exp_min, "beam_blocked": False,
                          "note": "无软件挡光，最短曝光下限帧，非验证暗场"})
    rec.save_phase(dark_gray, "phases/probe/00_dark_zero_gray.npy", "probe_dark", zeros)

    # 平场（0 相位）自适应曝光。
    ladder_down = [0.15, 0.10, 0.07, 0.05]
    ladder_up = [0.15, 0.20, 0.30]
    full_scale = float(2 ** int(args.bit_depth) - 1)
    exposure = float(args.exposure_probe)
    flat = dark
    peak = 0.0
    for attempt in range(5):
        exposure = _set_exposure(cam, exposure)
        flat, flat_gray = _display_and_grab(cam, slm, zeros, settle)
        peak = float(flat.max())
        logger.info("平场 attempt=%d exposure=%.3fms peak=%.0f/%.0f", attempt, exposure, peak, full_scale)
        if peak >= 0.95 * full_scale:
            smaller = [e for e in ladder_down if e < exposure - 1e-6]
            if not smaller:
                break
            exposure = smaller[min(2, len(smaller) - 1)]
        elif peak <= 0.30 * full_scale:
            bigger = [e for e in ladder_up if e > exposure + 1e-6]
            if not bigger:
                break
            exposure = bigger[0]
        else:
            break
    exposure = _set_exposure(cam, exposure)
    flat, flat_gray = _display_and_grab(cam, slm, zeros, settle)
    peak = float(flat.max())
    rec.save_frame(flat, rel_path="probe/01_flat.npy", label="probe_flat", role="flat",
                   extra={"exposure_ms": exposure, "peak": peak, "full_scale": full_scale,
                          "written_phase_sha256": _sha256_array(zeros)})
    rec.save_phase(flat_gray, "phases/probe/01_flat_zero_gray.npy", "probe_flat", zeros)

    spot_flat = _measure_spot(flat)

    # 已知探针相位：Z4 离焦 A=1.0 rad（Noll (2,0)）。
    from ao_shaping.tools.kernels.bench_kernels import zernike_panel

    probe_phase = zernike_panel(
        {(2, 0): float(args.probe_amplitude)}, int(args.probe_radius),
        (int(args.probe_center[0]), int(args.probe_center[1])), panel_shape,
    )
    z4, z4_gray = _display_and_grab(cam, slm, probe_phase, settle)
    rec.save_frame(z4, rel_path="probe/02_z4_defocus.npy", label="probe_z4", role="probe",
                   extra={"exposure_ms": exposure, "probe_rad": float(args.probe_amplitude),
                          "probe_radius_px": int(args.probe_radius),
                          "written_phase_sha256": _sha256_array(np.asarray(probe_phase, dtype=np.float64))})
    rec.save_phase(z4_gray, "phases/probe/02_z4_gray.npy", "probe_z4", probe_phase)

    # 44 帧方案：探针只取 dark/flat/Z4 三帧；回位基线由 plan_a 各 _0_zero 覆盖。
    s_flat, s_z4 = _measure_spot(flat), _measure_spot(z4)
    centroid_delta = float(np.hypot(s_z4.centroid_x - s_flat.centroid_x,
                                    s_z4.centroid_y - s_flat.centroid_y))
    peak_ratio = float(z4.max() / max(float(flat.max()), 1.0))
    w0 = _second_moment_radius(flat, s_flat.centroid_x, s_flat.centroid_y)
    wz = _second_moment_radius(z4, s_z4.centroid_x, s_z4.centroid_y)
    width_ratio = float(wz / w0) if w0 and np.isfinite(w0) and w0 > 0 else float("nan")
    measurable = bool(
        centroid_delta > 1.0 or peak_ratio < 0.97 or
        (np.isfinite(width_ratio) and abs(width_ratio - 1.0) > 0.05)
    )
    return {
        "exposure_ms": exposure,
        "peak": peak,
        "full_scale": full_scale,
        "beam_blocked": False,
        "probe_phase": {"family": "zernike", "noll": [2, 0],
                        "amplitude_rad": float(args.probe_amplitude),
                        "radius_px": int(args.probe_radius)},
        "frames": ["probe/00_dark_pedestal.npy", "probe/01_flat.npy", "probe/02_z4_defocus.npy"],
        "flat_centroid_xy": [float(spot_flat.centroid_x), float(spot_flat.centroid_y)],
        "centroid_delta_px": centroid_delta,
        "peak_ratio": peak_ratio,
        "second_moment_width_ratio": width_ratio,
        "metric": {"centroid_delta_px": centroid_delta, "peak_ratio": peak_ratio,
                   "width_ratio": width_ratio},
        "pass": measurable,
        "note": "44 帧方案：探针 dark/flat/Z4 三帧；回位基线由 plan_a 各 _0_zero 覆盖。无软件快门/激光控制，暗场为最短曝光下限帧（beam_blocked=false）",
    }


def _measure_spot(frame: np.ndarray):
    from ao_shaping.utils.image.frame_analysis import measure_spot

    return measure_spot(frame)


def _stage_plan_b(cam, slm, rec: Recorder, args, camera_xy) -> dict[str, Any]:
    from ao_shaping.tools.kernels.bench_kernels import (
        display_and_average, measure_flat_reference, random_phase,
    )
    from ao_shaping.tools.slm.panel.probe_policy import probe_policy
    from ao_shaping.utils.image.frame_analysis import core_fraction

    panel = (int(args.panel_h), int(args.panel_w))
    policy = probe_policy(int(args.pb_frames))
    yy, xx = np.mgrid[0:panel[0], 0:panel[1]]
    results: dict[str, Any] = {"sweeps": []}
    for exposure in (float(args.exposure_b_low), float(args.exposure_b_high)):
        got = _set_exposure(cam, exposure)
        ref, spot = measure_flat_reference(
            cam, slm, n_frames=int(args.pb_frames), panel_shape=panel,
            policy=policy, wait_time_s=None,
        )
        f0 = core_fraction(ref, spot.centroid_x, spot.centroid_y, float(args.core_radius))
        sens = {
            f"R{r:g}": core_fraction(ref, spot.centroid_x, spot.centroid_y, r)
            for r in SENSITIVITY_RADII
        }
        logger.info("PlanB exposure=%.3f f0=%.4f sensitivity=%s", got, f0, sens)
        if f0 <= 0:
            raise RuntimeError("PlanB 平场核心份额为 0，光束未到相机")
        for axis in ("x", "y"):
            span = panel[1] if axis == "x" else panel[0]
            positions = np.linspace(0, span, int(args.pb_steps) + 1)[1:]
            base_rand = random_phase(panel, seed=int(args.seed))
            rows: list[tuple[int, float]] = []
            for t in positions:
                mask = (xx < t) if axis == "x" else (yy < t)
                phase = np.where(mask, base_rand, 0.0)
                img = display_and_average(
                    cam, slm, phase, n_frames=int(args.pb_frames),
                    policy=policy, wait_time_s=None,
                )
                cf = core_fraction(img, spot.centroid_x, spot.centroid_y, float(args.core_radius))
                rows.append((int(t), float(cf)))
            rel = [c / f0 for _, c in rows]
            pos_list = [p for p, _ in rows]
            argmin = _rule_argmin(pos_list, rel)
            ratio = _rule_ratio_band(pos_list, rel)
            ra, rr = argmin.get("radius_px"), ratio.get("radius_px")
            disagree = (ra is not None and rr is not None and
                        abs(ra - rr) / max(ra, rr, 1e-9) > 0.15)
            results["sweeps"].append({
                "exposure_ms": got,
                "axis": axis,
                "positions_px": pos_list,
                "profile_rel": rel,
                "flat_centroid_xy": [float(spot.centroid_x), float(spot.centroid_y)],
                "core_fraction_flat": f0,
                "sensitivity_core_fraction": sens,
                "argmin": argmin,
                "ratio_band": ratio,
                "rules_disagree_gt15pct": bool(disagree),
                "verdict": "未收敛" if disagree else "两规则一致",
            })
            logger.info(
                "PlanB axis=%s exposure=%.3f argmin_R=%s ratio_R=%s disagree=%s",
                axis, got, ra, rr, disagree,
            )
    return results


def _freeze_denominators(flat_frame, camera_xy, spot, args) -> dict[str, Any]:
    total = float(np.asarray(flat_frame, dtype=np.float64).sum())
    cx, cy = float(spot.centroid_x), float(spot.centroid_y)
    zero = _energy_in_disc(flat_frame, cx, cy, float(args.zero_order_radius))
    sampled = _sample_window(flat_frame, camera_xy)
    # 按各形状 objective.core 口径计算平场核心区均值（与 image_metrics 的 CV 分母一致）
    from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective

    flat_core_mean_by_shape: dict[str, float] = {}
    for shape in ALL_SHAPES:
        npz = args.phases_dir / f"{shape}_seed.npz"
        if npz.exists():
            z = np.load(npz, allow_pickle=True)
            target = np.asarray(z["target"], dtype=np.float32)
            obj = ShapeObjective(target)
            core_vals = sampled[obj.core]
            if core_vals.size > 0:
                flat_core_mean_by_shape[shape] = float(core_vals.mean())
    return {
        "total_energy": total,
        "ee_roi_denominator": total,
        "core_cv_denominator": "core_mean_per_shape",
        "zero_order_energy": zero,
        "zero_order_radius_px": float(args.zero_order_radius),
        "zero_order_fraction": (zero / total) if total > 0 else 0.0,
        "flat_centroid_xy": [cx, cy],
        "flat_core_mean": float(sampled.mean()),
        "flat_core_mean_by_shape": flat_core_mean_by_shape,
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "EE_ROI 分母=全帧总能量；零级光占比分子=以平场质心为心、半径 zero_order_radius 的盘内能量；核心 CV 分母=各形状 objective.core 掩膜内平场均值（flat_core_mean_by_shape）；flat_core_mean 保留全窗均值仅作参考",
    }


def _evaluate_stop(shape: str, metrics: dict[str, Any], pearson_two_phase: float | None,
                   frozen: dict[str, Any]) -> dict[str, Any]:
    """逐帧评估：诊断字面量 + 度量可行性标注（**非停止条件**）。

    用户裁定 C（相对指标口径）：EE_ROI≥0.5 / 核心 CV≤1.5 等绝对判线已从停止
    条件移除，本函数只记录诊断字面量与度量可行性，不触发硬停。真正的停止条件
    为数据质量门（预检/设备/饱和曝光/相位互异/漂移），在各自阶段处理。
    """
    ee = metrics.get("ee_roi")
    cv = metrics.get("cv")
    zof = metrics.get("zero_order_fraction")
    literal: dict[str, bool] = {}
    notes: list[str] = []
    # 诊断字面量（仅记录，不作停止依据）。
    literal["ee_roi_lt_0.5"] = bool(ee is not None and ee < EE_ROI_MIN)
    literal["core_cv_gt_1.5"] = bool(cv is not None and cv > CORE_CV_MAX)
    literal["zero_order_gt_0.8"] = bool(zof is not None and zof > ZERO_ORDER_MAX)
    literal["pearson_lt_0.5"] = bool(pearson_two_phase is not None and pearson_two_phase < PEARSON_MIN)
    # 度量可行性：冻结全帧分母下指标不可算（None/NaN）→ 逐帧标注 metric_infeasible，
    # 保留数据，不静默丢弃、不硬停整轮。
    def _bad(x: Any) -> bool:
        return x is None or (isinstance(x, float) and math.isnan(x))
    infeasible = bool(_bad(ee) or _bad(cv))
    if infeasible:
        notes.append(
            f"{shape} 在冻结全帧 E(0) 分母下 EE_ROI/CV 不可算（ee={ee}, cv={cv}）；"
            f"判为度量不可行(metric_infeasible)，保留数据，非设备故障"
        )
    return {
        "diagnostic_literal": literal,
        "metric_infeasible": infeasible,
        "notes": notes,
        "thresholds": {"ee_roi_min": EE_ROI_MIN, "core_cv_max": CORE_CV_MAX,
                       "zero_order_max": ZERO_ORDER_MAX, "pearson_min": PEARSON_MIN},
    }


def _compute_relative(r0: dict[str, Any], r1: dict[str, Any],
                      r2: dict[str, Any], r3: dict[str, Any]) -> dict[str, Any]:
    """相对指标（用户裁定 C）：成形帧 vs 0 相位 / vs 同曝光 blaze transfer。

    零相位(r0)与 transfer(r3) 帧仅作参考基线，不参与浓度增益判定；成形帧
    (self=r1, other=r2) 的相对指标：
      - ``{key}_ee_vs_zero``：EE_ROI 相对 0 相位的增益（正=更集中）
      - ``{key}_cv_vs_zero``：核心 CV 相对 0 相位的改善（正=更均匀）
      - ``{key}_ee_vs_transfer``：EE_ROI 相对 blaze transfer 基线的差（正=优于基线）
      - ``{key}_cv_vs_transfer``：核心 CV 相对 blaze transfer 基线的差（正=优于基线）
    指标不可算时返回 None（配合 ``metric_infeasible`` 标注，不静默丢弃）。
    """
    def _ee(r: dict[str, Any]) -> float | None:
        v = r["metrics"].get("ee_roi")
        return float(v) if isinstance(v, (int, float)) and not math.isnan(v) else None

    def _cv(r: dict[str, Any]) -> float | None:
        v = r["metrics"].get("cv")
        return float(v) if isinstance(v, (int, float)) and not math.isnan(v) else None

    out: dict[str, Any] = {}
    for key, sr in (("self", r1), ("other", r2)):
        ee_s, ee_z, ee_t = _ee(sr), _ee(r0), _ee(r3)
        cv_s, cv_z, cv_t = _cv(sr), _cv(r0), _cv(r3)
        out[f"{key}_ee_vs_zero"] = (ee_s - ee_z) if (ee_s is not None and ee_z is not None) else None
        out[f"{key}_cv_vs_zero"] = (cv_z - cv_s) if (cv_s is not None and cv_z is not None) else None
        out[f"{key}_ee_vs_transfer"] = (ee_s - ee_t) if (ee_s is not None and ee_t is not None) else None
        out[f"{key}_cv_vs_transfer"] = (cv_t - cv_s) if (cv_s is not None and cv_t is not None) else None
    return out


def _group_metrics(frame, camera_xy, objective, frozen, shape: str) -> dict[str, Any]:
    from ao_shaping.algorithm.signal_processing.multishape_objective import image_metrics

    sampled = _sample_window(frame, camera_xy)
    m = image_metrics(sampled, objective)
    total = float(np.asarray(frame, dtype=np.float64).sum())
    frozen_e0 = float(frozen["total_energy"])
    box_energy = float(np.asarray(sampled, dtype=np.float64)[objective.box].sum())
    cx, cy = frozen["flat_centroid_xy"]
    zero = _energy_in_disc(frame, cx, cy, float(frozen["zero_order_radius_px"]))
    return {
        "cv": m["cv"], "mean": m["mean"],
        # 冻结口径：EE_ROI 分母 = 采集开始时全帧总能量 E(0)，不是窗内能量。
        "ee_roi": (box_energy / frozen_e0) if frozen_e0 > 0 else 0.0,
        # 诊断值（旧窗内分母口径），仅入诊断表，不参与判定。
        "ee_roi_window_denom": m["ee_roi"],
        "target_peak": m["target_peak"], "target_pearson": m["target_pearson"],
        "zero_order_fraction": (zero / total) if total > 0 else 0.0,
    }


def _frame_correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    """两帧（同窗口网格）的 Pearson 相关；任一退化则返回 None。

    用户裁定 C：同形状两相位 Pearson 已从停止条件降为诊断参照（非硬停依据），
    记录于 manifest 供审查，但**不是**浓度增益判定的一部分。
    """
    fa = np.asarray(a, dtype=np.float64).ravel()
    fb = np.asarray(b, dtype=np.float64).ravel()
    if fa.size < 2 or fa.std() == 0 or fb.std() == 0:
        return None
    return float(np.corrcoef(fa, fb)[0, 1])


def _blaze_phase(panel_shape: tuple[int, int], period: int = 32) -> np.ndarray:
    """全屏水平 blaze 相位（周期 ``period`` 像素），作互异 transfer 几何对照。

    与 0 相位**互异**（非退化重复）：``2π·((x mod P)/P)`` 锯齿，理论一阶位移
    ≈ 231 px（period 32，见报告 §10.1）；只作 transfer 基线，不作形状判据。
    """
    h, w = int(panel_shape[0]), int(panel_shape[1])
    period = int(period)
    xx = np.arange(w, dtype=np.float64)[None, :].repeat(h, axis=0)
    return (2.0 * np.pi * ((xx % period) / period)).astype(np.float64)


def _stage_plan_a(cam, slm, rec: Recorder, args, camera_xy, frozen) -> dict[str, Any]:
    from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective

    panel = (int(args.panel_h), int(args.panel_w))
    zeros = np.zeros(panel, dtype=np.float64)
    blaze = _blaze_phase(panel, 32)  # 互异 transfer 几何对照（非 0 相位）
    settle = float(args.settle_s)
    _set_exposure(cam, float(args.exposure_a))

    def capture(phase_rad, rel, label, role, shape, variant, phase_index, objective):
        phase_sha = _sha256_array(np.asarray(phase_rad, dtype=np.float64))
        frame, gray = _display_and_grab(cam, slm, phase_rad, settle)
        rec.save_frame(frame, rel_path=rel, label=label, role=role,
                       extra={"shape": shape, "variant": variant,
                              "phase_index": phase_index,
                              "written_phase_sha256": phase_sha,
                              "exposure_ms": float(cam.get_exposure_time_ms()),
                              "peak": int(frame.max())})
        phase_rel = rel.replace(".npy", "").replace("/", "_")
        rec.save_phase(gray, f"phases/plan_a/{phase_rel}_gray.npy", label, phase_rad)
        spot = _measure_spot(frame)
        m = _group_metrics(frame, camera_xy, objective, frozen, shape)
        return frame, {
            "rel_path": rel,
            "label": label,
            "role": role,
            "shape": shape,
            "variant": variant,
            "phase_index": phase_index,
            "written_phase_sha256": phase_sha,
            "centroid_xy": [float(spot.centroid_x), float(spot.centroid_y)],
            "peak": int(frame.max()),
            "metrics": m,
        }

    pre_flat, pre_gray = _display_and_grab(cam, slm, zeros, settle)
    rec.save_frame(pre_flat, rel_path="flat_pre.npy", label="flat_pre", role="flat",
                   extra={"exposure_ms": float(cam.get_exposure_time_ms())})
    rec.save_phase(pre_gray, "phases/flat_pre_gray.npy", "flat_pre", zeros)
    flat_pre_spot = _measure_spot(pre_flat)
    flat_pre_cx = float(flat_pre_spot.centroid_x)
    flat_pre_cy = float(flat_pre_spot.centroid_y)

    groups: list[dict[str, Any]] = []
    recorded: list[dict[str, Any]] = []
    for shape in ALL_SHAPES:
        npz = args.phases_dir / f"{shape}_seed.npz"
        if not npz.exists():
            raise FileNotFoundError(f"缺少相位组 {npz}；先运行生成脚本")
        z = np.load(npz, allow_pickle=True)
        target = np.asarray(z["target"], dtype=np.float32)
        objective = ShapeObjective(target)
        phases: dict[str, np.ndarray] = {}
        for variant in VARIANTS:
            pz = np.load(args.phases_dir / f"{shape}_{variant}.npz", allow_pickle=True)
            phases[variant] = np.asarray(pz["panel_phase"], dtype=np.float64)

        for variant in VARIANTS:
            other = "final" if variant == "seed" else "seed"
            grp: dict[str, Any] = {"shape": shape, "variant": variant,
                                   "other_variant": other, "frames": []}
            # 组前 0 相位参考
            f0, r0 = capture(zeros, f"plan_a/{shape}_{variant}_0_zero.npy",
                             f"{shape}_{variant}_zero", "zero", shape, variant, 0, objective)
            # 本变体 / 另一变体
            f1, r1 = capture(phases[variant], f"plan_a/{shape}_{variant}_1_self.npy",
                             f"{shape}_{variant}_self", "self", shape, variant, 1, objective)
            f2, r2 = capture(phases[other], f"plan_a/{shape}_{variant}_2_other.npy",
                             f"{shape}_{variant}_other", "other", shape, variant, 2, objective)
            # 组后：同曝光**互异 blaze** 相位（transfer 几何基线；非 0 相位）
            f3, r3 = capture(blaze, f"plan_a/{shape}_{variant}_3_transfer.npy",
                             f"{shape}_{variant}_transfer", "transfer", shape, variant, 3, objective)

            # 逐帧校验：transfer(blaze) 与同组 zero(全 0) 相位必须互异（防退化重复）
            if r0["written_phase_sha256"] == r3["written_phase_sha256"]:
                raise CaptureHardStop(
                    f"transfer 帧相位与 zero 帧相同（退化）：{shape}_{variant} "
                    f"sha={r3['written_phase_sha256'][:12]}")

            # 漂移参考（数据质量门）：零相位帧质心相对 flat_pre 基线的偏移
            drift_px = float(np.hypot(r0["centroid_xy"][0] - flat_pre_cx,
                                      r0["centroid_xy"][1] - flat_pre_cy))
            if drift_px > DRIFT_MAX_PX:
                raise CaptureHardStop(
                    f"漂移参考超出范围: {shape}_{variant}_zero 质心偏移 {drift_px:.2f}px "
                    f"> {DRIFT_MAX_PX:.1f}px（相对 flat_pre 基线）")

            pear = _frame_correlation(
                _sample_window(f1, camera_xy), _sample_window(f2, camera_xy)
            )
            for r in (r0, r1, r2, r3):
                r["stop"] = _evaluate_stop(shape, r["metrics"], None, frozen)
            # 同形状两相位 Pearson，挂在本变体(self)与另一变体(other)帧上
            r1["two_phase_pearson"] = pear
            r2["two_phase_pearson"] = pear
            r1["stop"] = _evaluate_stop(shape, r1["metrics"], pear, frozen)
            r2["stop"] = _evaluate_stop(shape, r2["metrics"], pear, frozen)
            # 相对指标（用户裁定 C）：成形帧 vs 0 相位 / vs 同曝光 blaze transfer
            grp["relative"] = _compute_relative(r0, r1, r2, r3)
            grp["two_phase_pearson"] = pear
            grp["drift_pre_to_transfer_px"] = float(
                np.hypot(r3["centroid_xy"][0] - r0["centroid_xy"][0],
                         r3["centroid_xy"][1] - r0["centroid_xy"][1])
            )
            grp["drift_zero_to_flatpre_px"] = drift_px
            grp["frames"] = [r0["rel_path"], r1["rel_path"], r2["rel_path"], r3["rel_path"]]
            grp["metric_rows"] = [r0, r1, r2, r3]
            groups.append(grp)
            recorded.extend([r0, r1, r2, r3])
            rec.flush()

    infeasible_rows = [
        {"shape": r["shape"], "variant": r["variant"], "role": r["role"],
         "diagnostic_literal": r["stop"]["diagnostic_literal"],
         "metric_infeasible": r["stop"]["metric_infeasible"],
         "notes": r["stop"]["notes"]}
        for r in recorded if r["stop"]["metric_infeasible"]
    ]
    # 44 帧方案：4 参考帧（probe dark/flat/z4 + flat_pre）+ 40 形状帧。
    # 无 flat_post；drift 参考由各组 _0_zero 承担（见计划 §1 帧序列）。
    return {"groups": groups, "frame_count": len(recorded),
            "metric_infeasible_rows": infeasible_rows,
            "flat_pre": "flat_pre.npy"}


# --------------------------------------------------------------------------- #
# dry-run stub 设备
# --------------------------------------------------------------------------- #
class _FakeSLM:
    def __init__(self, cam: "_FakeCam") -> None:
        self.cam = cam

    def create_phase_from_array(self, phase: np.ndarray) -> np.ndarray:
        wrapped = np.mod(np.asarray(phase, dtype=np.float64) + np.pi, 2 * np.pi) - np.pi
        return ((wrapped + np.pi) / (2 * np.pi) * 1023).astype(np.uint16)

    def display_data(self, gray: np.ndarray, wait_time_s: float | None = None) -> None:
        self.cam._rms = float(np.std(np.asarray(gray, dtype=np.float64))) / 1023.0 * 2 * np.pi


class _FakeCam:
    def __init__(self) -> None:
        self.exposure = 0.15
        self._rms = 0.0

    def reset_exposure_time(self, ms: float) -> None:
        self.exposure = float(ms)

    def get_exposure_time_ms(self) -> float:
        return self.exposure

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        h, w = 1944, 2592
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = 1227.0, 1103.0
        sigma = 20.0 + 55.0 * self._rms
        img = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2))
        peak = min(3200.0, 2600.0 * self.exposure / 0.2 * (1.0 / (1.0 + 2.0 * self._rms)))
        noise = np.random.default_rng(int(self.exposure * 1e4) + int(self._rms * 1e3)).normal(0, 3, (h, w))
        return np.clip(img * peak + noise, 0, 65535).astype(np.uint16)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phases-dir", type=Path, default=DEFAULT_PHASES)
    p.add_argument("--out-dir", type=Path, default=None,
                   help="默认 data/debug/target_phase_bench_capture_20261209/run_<UTC>")
    p.add_argument("--cam-type", default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--bit-depth", type=int, default=12)
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--slm-wavelength", type=int, default=1064)
    p.add_argument("--panel-h", type=int, default=1200)
    p.add_argument("--panel-w", type=int, default=1920)
    p.add_argument("--settle-s", type=float, default=0.5)
    p.add_argument("--exposure-dark", type=float, default=0.02)
    p.add_argument("--exposure-probe", type=float, default=0.15)
    p.add_argument("--probe-amplitude", type=float, default=1.0)
    p.add_argument("--probe-radius", type=int, default=240)
    p.add_argument("--probe-center", type=float, nargs=2, default=[960.0, 600.0])
    p.add_argument("--exposure-b-low", type=float, default=0.05)
    p.add_argument("--exposure-b-high", type=float, default=0.15)
    p.add_argument("--exposure-a", type=float, default=0.2)
    p.add_argument("--pb-steps", type=int, default=32)
    p.add_argument("--pb-frames", type=int, default=3)
    p.add_argument("--core-radius", type=float, default=120.0)
    p.add_argument("--zero-order-radius", type=float, default=40.0)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--lock-timeout", type=float, default=600.0)
    p.add_argument("--skip-plan-b", action="store_true",
                   help="跳过计划B敏感度 sweep（非 44 帧证据内容，仅诊断；证据采集默认跳过以缩短 SLM 操作时长）")
    p.add_argument("--dry-run", action="store_true", help="stub 设备，无硬件无锁")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_dir = args.out_dir or (TASK_DIR / f"run_{stamp}")
    out_dir = Path(out_dir)
    if not args.dry_run and not args.phases_dir.is_dir():
        raise FileNotFoundError(f"phases 目录不存在: {args.phases_dir}（先运行生成脚本）")

    camera_xy_path = args.phases_dir / "camera_xy.npy"
    if not args.dry_run and not camera_xy_path.exists():
        raise FileNotFoundError(camera_xy_path)
    if args.dry_run:
        camera_xy = np.load(camera_xy_path) if camera_xy_path.exists() else _fake_xy()
    else:
        camera_xy = np.asarray(np.load(camera_xy_path), dtype=np.float64)

    manifest: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": _git_head(),
        "mode": "dry_run" if args.dry_run else "live",
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "device": {"slm_number": args.slm_number, "cam_type": args.cam_type,
                   "cam_id": args.cam_id, "bit_depth": args.bit_depth,
                   "panel_shape": [args.panel_h, args.panel_w]},
        "info_items": {
            "identity.display_info": "见 slm_precheck（display number not resolved）",
            "state.displayed_memory_number": "见 slm_precheck（status=1，值 null）",
            "note": "信息项不阻断，但不得当作预检通过；仅记录",
        },
    }

    lock = None
    baseline_lock = _repo_lock_state()
    manifest["concurrency"] = {
        "repo_root_bench_lock_baseline": baseline_lock,
        "note": "仓库根 bench.lock 属他车道文件，不删不抢，仅作并发哨兵基线",
    }

    rec = Recorder(out_dir, manifest)
    concurrency: Concurrency | None = None

    try:
        if not args.dry_run:
            from ao_shaping.tools.kernels.device_mutex import DeviceLock

            lock = DeviceLock.default("bench")
            if not lock.acquire(timeout=float(args.lock_timeout)):
                raise RuntimeError(f"权威锁获取失败: {lock.holder()}")
            logger.info("已取得权威锁 %s", lock.path)
        concurrency = Concurrency(lock, baseline_lock)

        if args.dry_run:
            cam = _FakeCam()
            slm = _FakeSLM(cam)
            stack = None
        else:
            from contextlib import ExitStack

            from ao_shaping.drivers.ccd.common import create_camera
            from ao_shaping.drivers.slm.santec import Santec
            from ao_shaping.tools.slm.transfer.hardware import opened_device

            stack = ExitStack()
            cam = stack.enter_context(opened_device(create_camera(
                args.cam_type, args.cam_id, exposure_time_ms=args.exposure_probe,
                bit_depth=args.bit_depth), attempts=3, delay_seconds=1.0))
            slm = stack.enter_context(opened_device(Santec(
                slm_number=args.slm_number, wavelength=args.slm_wavelength, video_mode=0),
                attempts=1))
            logger.info("相机与 SLM 已打开（单进程一次 open）")

        # 阶段 1：探针调制验证
        concurrency.check("probe")
        probe = _stage_probe(cam, slm, rec, args)
        manifest["probe"] = probe
        _atomic_json(out_dir / "optical_path_record.json", {
            "generated_at_utc": manifest["generated_at_utc"],
            "gate_items": "见 slm_precheck/20261209T011406Z（本轮只读预检全过）",
            "info_items": manifest["info_items"],
            "probe": probe,
        })
        rec.flush()
        logger.info("探针调制验证: pass=%s centroid_delta=%.2fpx peak_ratio=%.3f",
                    probe["pass"], probe["centroid_delta_px"], probe["peak_ratio"])
        if not probe["pass"]:
            raise RuntimeError("探针两帧远场无可测差异 → 停手")

        # 阶段 2：计划 B（敏感度 sweep，非 44 帧证据内容；--skip-plan-b 时跳过）
        if args.skip_plan_b:
            logger.info("跳过计划B敏感度 sweep（--skip-plan-b）：非证据内容，仅诊断")
            manifest["plan_b"] = {"skipped": True, "reason": "--skip-plan-b"}
            rec.flush()
        else:
            concurrency.check("plan_b")
            plan_b = _stage_plan_b(cam, slm, rec, args, camera_xy)
            manifest["plan_b"] = plan_b
            rec.flush()

        # 阶段 3：定曝光 + 冻结分母（数据质量门：全帧峰值 2000–3600，饱和=0）
        concurrency.check("freeze")
        exposure_a, zeros_flat, exp_diag = _determine_exposure_window(
            cam, slm, args, float(args.settle_s))
        args.exposure_a = exposure_a  # 计划A沿用收敛后的证据曝光
        manifest["exposure_window"] = exp_diag
        spot_flat = _measure_spot(zeros_flat)
        frozen = _freeze_denominators(zeros_flat, camera_xy, spot_flat, args)
        manifest["frozen_denominators"] = frozen
        logger.info("冻结分母: total=%.3e zero_frac=%.3f", frozen["total_energy"],
                    frozen["zero_order_fraction"])
        rec.flush()

        # 阶段 4：计划 A
        concurrency.check("plan_a")
        plan_a = _stage_plan_a(cam, slm, rec, args, camera_xy, frozen)
        manifest["plan_a"] = plan_a
        rec.flush()

        concurrency.check("final")
        manifest["concurrency"]["sentinels"] = concurrency.records
        rec.flush()
        logger.info("采集完成: 计划A帧数=%d 文件数=%d", plan_a["frame_count"], len(rec.frames))
        return 0
    except CaptureHardStop as exc:
        logger.error("计划A硬停: %s", exc)
        manifest["hard_stop"] = {"reason": str(exc), "frame_count": len(rec.frames)}
        try:
            rec.flush()
        except Exception as flush_exc:  # pragma: no cover
            logger.warning("硬停后落盘失败: %s", flush_exc)
        return 2
    finally:
        if lock is not None:
            try:
                lock.release()
                logger.info("权威锁已释放")
            except Exception as exc:  # pragma: no cover
                logger.warning("释放权威锁失败: %s", exc)
        if concurrency is not None:
            manifest.setdefault("concurrency", {})["sentinels"] = concurrency.records


def _fake_xy() -> np.ndarray:
    count = 60
    off = np.arange(-count, count + 1) * 2.0
    xs = 1227.67 + off
    ys = 1103.73 + off
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    return np.stack([xx, yy], axis=-1)


if __name__ == "__main__":
    raise SystemExit(main())
