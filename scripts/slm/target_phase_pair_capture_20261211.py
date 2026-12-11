# -*- coding: utf-8 -*-
"""第 2 步：flat + 4 盘各自曝光门禁 → 每形状共同曝光成对重采 + 同曝光 flat 冻结分母。

背景
----
第 1 步 flat gray0 曝光探针已 ``strong_saturated`` 通过（0.05 ms 即 peak 2951 /
sat 0），确认光确实到达相机。本入口只做第 2 步上机采集，**绝不**自动扩展其它步骤。

流程（全部判据/分母显式，无跨曝光混用）
--------------------------------------
0. **开相机前防撞（只读）**：取锁前、以及持锁空等后开相机前，各做一次
   ``data/debug`` 两次快照扫描（间隔 2–3 s，排除本次 out-dir）；仅以「两快照间
   持续写入/新文件/活锁写入」判阻塞，静态旧成功目录不算。命中即退出 3（未 open），
   不自动等待抢机。-8/-1005/-10002 视为物理层停点，只判一次不重试。
1. **逐盘曝光门禁**：对 flat(gray0)、cross 反演、cross 迁移 final、
   star 反演、star 迁移 final 五个盘，各自从 ``--exposure-start``（默认 0.05 ms）
   起跑标准门禁（峰值 2000–3600、饱和 0、最多 16 次的比例受限搜索，含峰信号
   单调性检查），**每次尝试都保存原生 uint16 整帧**与下发灰度；记录每盘收敛曝光/窗峰/饱和。
2. **每形状共同曝光**：复用 step1 的相机创建/曝光读回；以两侧个体合规曝光的
   线性可行区间中点作种子，做 ≤16 次比例受限搜索，要求**同一曝光**下两侧同时
   满足 2000–3600 且饱和 0。找不到共同曝光 → ``matched=False``，保存两侧真实个体
   曝光并**停止后续**，绝不拿不同曝光冒充同曝光对照。
3. **同曝光重采 + 逐形状冻结分母**：在共同曝光下重新采集该形状的 flat(gray0)，
   核验 2000–3600/饱和 0；**只用该形状同曝光 flat** 冻结 E0=全帧总能量、
   flat_core_mean=该形状核心均值（不得混用不同曝光 flat 作分母）；若该 flat 不合规
   立即门禁停并写明原因。漂移用既有冻结方式（``measure_spot`` 质心 + 欧氏距离）
   对照第 1 阶段 flat 质心，``<= 15 px``。
4. **指标（仅未扣减为唯一口径）**：三指标 EE_ROI / 核心区 CV / 目标 Pearson 全部
   取未扣减值（``ee_roi``、``cv``、``target_pearson``，不用 ``*_dark_estimated``）；
   联合判定 = EE_ROI↑ 且 core CV↓ 且 target Pearson↑（反演 vs 迁移 final，同曝光）。

复用
----
* 相位盘/灰度/hash/几何校验：``target_phase_tool_capture_20261211.load_plates``
* gray993 直接下发、锁、占用、open、身份核对、收尾：同上模块私有 helper
* 相机创建/曝光读回：``target_phase_exposure_probe_20261211``（第 1 步）
* Recorder / 取帧 / 饱和计数 / 冻结分母 / 共用指标：旧采集器模块
* 不修改、不重构任何已提交冻结实现；不重做第 1 步三档探针。

用法（仓库根，项目 .venv）::

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_pair_capture_20261211.py --dry-run

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_pair_capture_20261211.py ^
        --plates-dir data/debug/target_phase_tool_20261211/phases ^
        --out-dir data/debug/target_phase_tool_20261211/pair_capture_converged_retry ^
        --wait-until-idle 900 --post-acquire-delay-s 210
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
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

from scripts.slm import target_phase_exposure_probe_20261211 as step1
from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from scripts.slm import target_phase_tool_capture_20261211 as tool

SELF_PATH = Path(__file__).resolve()
DEFAULT_PLATES = REPO_ROOT / "data/debug/target_phase_tool_20261211/phases"
DEFAULT_OUT = REPO_ROOT / "data/debug/target_phase_tool_20261211/pair_capture_converged_retry"

#: 曝光门禁参数（与旧采集器冻结口径一致）。
PEAK_MIN = float(legacy.EXPOSURE_PEAK_MIN)      # 2000
PEAK_MAX = float(legacy.EXPOSURE_PEAK_MAX)      # 3600
MAX_ATTEMPTS = max(16, int(legacy.EXPOSURE_MAX_ATTEMPTS))  # 16（≥16；保留 ×1.4/×0.7）
DRIFT_MAX_PX = float(legacy.DRIFT_MAX_PX)       # 15
RATIO_DOWN = 0.7
RATIO_UP = 1.4
PEAK_TREND_TOL = 0.10   # 峰信号单调性检查的相对噪声容差（不放宽 2000–3600/饱和=0）

#: 逐盘门禁顺序：label -> (shape, variant)。flat 用 gray0 全零相位。
GATE_PLATES: tuple[tuple[str, str | None, str | None], ...] = (
    ("flat_gray0", None, None),
    ("cross_inversion", "cross", "inversion"),
    ("cross_transfer_final", "cross", "transfer"),
    ("star_inversion", "star", "inversion"),
    ("star_transfer_final", "star", "transfer"),
)

#: 每形状成对对照：反演盘 vs 迁移 final 盘（final 与 transfer 内容同一 hash）。
PAIR_SIDES = (("inversion", "inversion"), ("transfer_final", "transfer"))

JOINT_CRITERION = "EE_ROI↑ AND core CV↓ AND target Pearson↑（反演 vs 迁移 final，同曝光；仅未扣减）"

#: 开相机前「防撞」只读扫描（见 ``_scan_debug_activity``）。
DEBUG_ACTIVITY_ROOT = REPO_ROOT / "data/debug"
ACTIVITY_WINDOW_S = 2.5      # 两次快照间隔（秒）
ACTIVITY_RECENT_S = 600.0    # 只看最近 10 min 有过写(mtime)的候选，控制扫描量
ACTIVITY_SUFFIXES = (".npy", ".npz", ".json", ".jsonl", ".log", ".csv", ".txt")
ACTIVITY_NAMES = ("run_success", "manifest.json", "capture_manifest.json")

#: 设备物理层错误：-10002 未找到USB设备 / -8 AccessException / -1005；均只判一次不重试。
_PHYSICAL_STOP_RE = re.compile(r"(?<!\d)-8(?!\d)|(?<!\d)-1005(?!\d)|AccessException")


# --------------------------------------------------------------------------- #
# 判据小工具（纯函数，不碰硬件）
# --------------------------------------------------------------------------- #
def _clamp_exposure(value: float, exp_range: tuple[float, float],
                    limit_ms: float) -> float:
    """设备真实量程 ∩ 显式上限。"""
    lo, hi = float(exp_range[0]), float(exp_range[1])
    hi = min(hi, float(limit_ms))
    if hi < lo:
        hi = lo
    return float(min(max(float(value), lo), hi))


def _seed_common_exposure(e_inv: float, p_inv: float,
                          e_tr: float, p_tr: float) -> float:
    """用两侧个体合规曝光/峰值估线性可行区间中点作共同曝光种子。

    峰值近似与曝光成正比：单侧可行曝光区间 ``[e*2000/p, e*3600/p]``；两侧交集
    非空则取中点，否则退回几何均值让比例搜索去验证（绝不据此声称可行）。
    """
    lo_inv, hi_inv = e_inv * PEAK_MIN / p_inv, e_inv * PEAK_MAX / p_inv
    lo_tr, hi_tr = e_tr * PEAK_MIN / p_tr, e_tr * PEAK_MAX / p_tr
    lo, hi = max(lo_inv, lo_tr), min(hi_inv, hi_tr)
    if lo <= hi:
        return 0.5 * (lo + hi)
    return math.sqrt(e_inv * e_tr)


def _delta_and_verdict(inv: dict[str, Any], tr: dict[str, Any]) -> dict[str, Any]:
    """三指标同曝光对比；只用未扣减的 ``ee_roi`` / ``cv`` / ``target_pearson``。

    ``d_cv = inv.cv - tr.cv``：反演侧 CV 更低（更好）时为负，符合「core CV↓」。
    """
    d_ee = float(inv["ee_roi"]) - float(tr["ee_roi"])
    cv_i, cv_t = inv.get("cv"), tr.get("cv")
    d_cv = (float(cv_i) - float(cv_t)) if (cv_i is not None and cv_t is not None) else None
    d_p = float(inv["target_pearson"]) - float(tr["target_pearson"])
    wins = bool(d_ee > 0 and d_cv is not None and d_cv < 0 and d_p > 0)
    return {
        "d_ee_roi": d_ee,
        "d_cv": d_cv,
        "d_target_pearson": d_p,
        "d_cv_definition": "inv.cv - tr.cv (negative = inversion CV lower = better)",
        "inversion_wins": wins,
        "criteria": JOINT_CRITERION,
        "metric_sources": {
            "ee_roi": "box_energy / shape_same_exposure_flat_total (un-subtracted)",
            "cv": "core_std / shape_same_exposure_flat_core_mean (un-subtracted)",
            "target_pearson": "raw frame/original target (un-subtracted)",
        },
    }


# --------------------------------------------------------------------------- #
# 开相机前防撞：data/debug 只读活动扫描（不抢机）
# --------------------------------------------------------------------------- #
def _is_activity_artifact(name: str) -> bool:
    """采集产物/锁/完成标记才计入候选，避免把无关小文件当活动。"""
    low = name.lower()
    if low.endswith(".lock") or low == "lock":
        return True
    if low in ACTIVITY_NAMES:
        return True
    return low.endswith(ACTIVITY_SUFFIXES)


def _is_under(path: Path, roots: tuple[Path, ...]) -> bool:
    try:
        p = path.resolve()
    except OSError:
        return False
    return any(p == r or r in p.parents for r in roots)


def _snapshot_activity(root: Path, excluded: tuple[Path, ...],
                       cutoff_s: float) -> dict[str, tuple[int, int]]:
    """只读遍历 ``root``，返回候选文件 -> (size, mtime_ns)。

    仅收 mtime >= cutoff 的候选以控制扫描量；新出现的文件必然是新 mtime，
    因此不影响「两快照间新建」的判定。
    """
    snap: dict[str, tuple[int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root, onerror=lambda exc: None):
        d = Path(dirpath)
        if _is_under(d, excluded):
            dirnames[:] = []
            continue
        dirnames[:] = [n for n in dirnames if not _is_under(d / n, excluded)]
        for fn in filenames:
            if not _is_activity_artifact(fn):
                continue
            fp = d / fn
            try:
                st = fp.stat()
            except OSError:
                continue
            if st.st_mtime < cutoff_s:
                continue
            rel = str(fp.relative_to(root)).replace("\\", "/")
            snap[rel] = (int(st.st_size), int(st.st_mtime_ns))
    return snap


def _scan_debug_activity(root: Path, *, exclude: list[Path],
                         window_s: float = ACTIVITY_WINDOW_S,
                         recent_s: float = ACTIVITY_RECENT_S,
                         sleep: Any = time.sleep) -> dict[str, Any]:
    """两次只读快照，判定 data/debug 是否有别的采集正在写。

    **阻塞证据**只取「两快照间：(a) 文件 size/mtime 变化、(b) 新文件出现、
    (c) 活锁/run_success 被写入」。静态的旧成功目录（run_success/manifest 均未
    变化）不计入阻塞，避免把刚收尾的静态结果误判成正在采集。

    局限（如实标注）：共享文件系统上这一判定是**时间窗内**的尽力而为，无法
    原子区分「持有但不写」的锁；但对进行中的采集（持续写 npy/journal）有效。
    """
    root = Path(root)
    excl = tuple(Path(p).resolve() for p in exclude)
    cutoff1 = time.time() - float(recent_s)
    first = _snapshot_activity(root, excl, cutoff1)
    first_utc = tool._utc_now()
    sleep(float(window_s))
    cutoff2 = time.time() - float(recent_s)
    second = _snapshot_activity(root, excl, cutoff2)
    second_utc = tool._utc_now()

    active: dict[str, set[str]] = {}

    def _mark(rel: str, reason: str) -> None:
        active.setdefault(rel, set()).add(reason)

    for rel, sig2 in second.items():
        if rel in first:
            if first[rel] != sig2:
                _mark(rel, "两快照间 size/mtime 变化（持续写入）")
        else:
            _mark(rel, "两快照间新出现（正在写入/新建）")
        low = rel.rsplit("/", 1)[-1].lower()
        is_lock = low.endswith(".lock") or low == "lock"
        is_done = low == "run_success"
        if (is_lock or is_done) and (rel not in first or first[rel] != sig2):
            _mark(rel, "活锁/完成标记在两快照间写入")

    active_list = [
        {"path": rel,
         "dir": str((root / rel).parent.relative_to(root)).replace("\\", "/") or ".",
         "reasons": sorted(rs)}
        for rel, rs in sorted(active.items())
    ]
    dirs = sorted({a["dir"] for a in active_list})
    blocking = bool(active_list)
    return {
        "root": str(root.resolve()),
        "excluded": [str(e) for e in excl],
        "window_s": float(window_s),
        "recent_window_s": float(recent_s),
        "snapshot_first_utc": first_utc,
        "snapshot_second_utc": second_utc,
        "candidate_files": len(second),
        "active": active_list,
        "active_dirs": dirs,
        "blocking": blocking,
        "reason": (("data/debug 检测到其它采集正在写: " + ", ".join(dirs))
                   if blocking else None),
        "note": ("只读时间窗快照：共享 fs 无法原子判定『持有但不写』的锁，"
                 "仅以两快照间持续写入/新文件/活锁写入为阻塞证据"),
    }


def _looks_physical_stop(text: str) -> bool:
    """设备物理层错误：-10002 / -8 AccessException / -1005，均只判一次不重试。"""
    return tool._looks_absent(text) or bool(_PHYSICAL_STOP_RE.search(text))


def _peak_trend_ok(attempts: list[dict[str, Any]],
                   *, tol: float = PEAK_TREND_TOL) -> dict[str, Any]:
    """同一盘不同曝光的峰信号应随曝光同向变化（带噪声容差）。

    以**实际读回曝光**与峰值为准；允许 ``tol``（相对峰值）的抖动，避免对正常
    少量噪声苛刻。仅作一致性记录/告警，**不放宽**最终 2000–3600 / 饱和=0 硬门禁。
    """
    violations: list[dict[str, Any]] = []
    for prev, cur in zip(attempts, attempts[1:]):
        de = float(cur["exposure_ms"]) - float(prev["exposure_ms"])
        if abs(de) <= 1e-12:
            continue
        p0, p1 = float(prev["peak"]), float(cur["peak"])
        slack = float(tol) * max(1.0, abs(p0), abs(p1))
        if de > 0 and p1 < p0 - slack:
            violations.append({
                "from_attempt": prev["attempt"], "to_attempt": cur["attempt"],
                "de_exposure_ms": de, "d_peak": p1 - p0,
                "reason": "曝光升高但峰值显著下降"})
        elif de < 0 and p1 > p0 + slack:
            violations.append({
                "from_attempt": prev["attempt"], "to_attempt": cur["attempt"],
                "de_exposure_ms": de, "d_peak": p1 - p0,
                "reason": "曝光降低但峰值显著升高"})
    return {"monotonic_ok": not violations, "tolerance": float(tol),
            "violations": violations}


def _log_peak_trend(trend: dict[str, Any], label: str) -> None:
    if not trend.get("monotonic_ok", True):
        logger.warning("[gate/{}] 峰信号单调性异常（容差 {}）: {}",
                       label, trend.get("tolerance"), trend.get("violations", [])[:2])


# --------------------------------------------------------------------------- #
# 逐盘曝光门禁
# --------------------------------------------------------------------------- #
def _gate_plate(cam: Any, slm: Any, rec: legacy.Recorder, phase_rad: np.ndarray,
                label: str, *, start: float, exp_range: tuple[float, float],
                limit_ms: float, bit_depth: int, settle: float,
                full_scale: float | None) -> tuple[dict[str, Any], np.ndarray | None,
                                                   float | None]:
    """单盘从 ``start`` 起做比例受限曝光搜索；每次尝试整帧+灰度落盘。"""
    candidate = _clamp_exposure(start, exp_range, limit_ms)
    attempts: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "label": label, "target_peak": [PEAK_MIN, PEAK_MAX],
        "converged": False, "exposure_ms": None, "peak": None,
        "saturated_px": None, "attempts": attempts,
    }
    frame: np.ndarray | None = None
    for attempt in range(MAX_ATTEMPTS):
        exposure = legacy._set_exposure(cam, candidate)
        frame, gray = tool._display_and_grab(cam, slm, phase_rad, settle)
        if full_scale is None:
            full_scale = step1._resolve_full_scale(cam, frame, bit_depth)
        peak = int(frame.max())
        sat = int(legacy._saturation_count(frame, full_scale))
        rec.save_frame(
            frame, rel_path=f"gate/{label}/attempt_{attempt:02d}_frame.npy",
            label=f"{label}_attempt_{attempt:02d}", role="gate",
            extra={"attempt": attempt, "requested_ms": float(candidate),
                   "exposure_ms_readback": exposure, "peak": peak,
                   "saturated_px": sat})
        rec.save_phase(gray, f"gate/{label}/attempt_{attempt:02d}_gray.npy",
                       f"{label}_attempt_{attempt:02d}", phase_rad)
        rec.flush()
        attempts.append({"attempt": attempt, "exposure_ms": exposure,
                         "peak": peak, "saturated_px": sat})
        result.update(exposure_ms=exposure, peak=peak, saturated_px=sat)
        if PEAK_MIN <= peak <= PEAK_MAX and sat == 0:
            result["converged"] = True
            result["peak_trend"] = _peak_trend_ok(attempts)
            _log_peak_trend(result["peak_trend"], label)
            return result, frame, full_scale
        if sat > 0 or peak > PEAK_MAX:
            candidate = _clamp_exposure(candidate * RATIO_DOWN, exp_range, limit_ms)
        elif peak < PEAK_MIN:
            candidate = _clamp_exposure(candidate * RATIO_UP, exp_range, limit_ms)
    result["peak_trend"] = _peak_trend_ok(attempts)
    _log_peak_trend(result["peak_trend"], label)
    return result, frame, full_scale


# --------------------------------------------------------------------------- #
# 每形状共同曝光成对门禁
# --------------------------------------------------------------------------- #
def _gate_pair(cam: Any, slm: Any, rec: legacy.Recorder,
               phase_inv: np.ndarray, phase_tr: np.ndarray, shape: str, *,
               start: float, exp_range: tuple[float, float], limit_ms: float,
               bit_depth: int, settle: float, full_scale: float | None
               ) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None,
                          float | None]:
    """同一曝光下两侧同时合规才算 matched；每次尝试两侧整帧都落盘。"""
    candidate = _clamp_exposure(start, exp_range, limit_ms)
    attempts: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "shape": shape, "matched": False, "reason": None, "exposure_ms": None,
        "target_peak": [PEAK_MIN, PEAK_MAX], "attempts": attempts,
    }

    def _finalize() -> None:
        result["peak_trend"] = {
            "inversion": _peak_trend_ok([
                {"attempt": a["attempt"], "exposure_ms": a["exposure_ms"],
                 "peak": a["inversion"]["peak"]} for a in attempts]),
            "transfer": _peak_trend_ok([
                {"attempt": a["attempt"], "exposure_ms": a["exposure_ms"],
                 "peak": a["transfer"]["peak"]} for a in attempts]),
        }
        _log_peak_trend(result["peak_trend"]["inversion"], f"{shape}/inversion")
        _log_peak_trend(result["peak_trend"]["transfer"], f"{shape}/transfer")

    fi = ft = None
    for attempt in range(MAX_ATTEMPTS):
        exposure = legacy._set_exposure(cam, candidate)
        fi, gi = tool._display_and_grab(cam, slm, phase_inv, settle)
        if full_scale is None:
            full_scale = step1._resolve_full_scale(cam, fi, bit_depth)
        pi = int(fi.max())
        si = int(legacy._saturation_count(fi, full_scale))
        ft, gt = tool._display_and_grab(cam, slm, phase_tr, settle)
        pt = int(ft.max())
        st = int(legacy._saturation_count(ft, full_scale))
        rec.save_frame(
            fi, rel_path=f"shapes/{shape}/pair_attempt_{attempt:02d}_inversion.npy",
            label=f"{shape}_pair_attempt_{attempt:02d}_inversion", role="inversion",
            extra={"attempt": attempt, "exposure_ms_readback": exposure,
                   "peak": pi, "saturated_px": si, "target_shape": shape})
        rec.save_frame(
            ft,
            rel_path=f"shapes/{shape}/pair_attempt_{attempt:02d}_transfer.npy",
            label=f"{shape}_pair_attempt_{attempt:02d}_transfer",
            role="transfer_final",
            extra={"attempt": attempt, "exposure_ms_readback": exposure,
                   "peak": pt, "saturated_px": st, "target_shape": shape})
        rec.save_phase(gi, f"shapes/{shape}/pair_attempt_{attempt:02d}_inv_gray.npy",
                       f"{shape}_pair_attempt_{attempt:02d}_inversion", phase_inv)
        rec.save_phase(gt, f"shapes/{shape}/pair_attempt_{attempt:02d}_tr_gray.npy",
                       f"{shape}_pair_attempt_{attempt:02d}_transfer", phase_tr)
        rec.flush()
        inv_ok = PEAK_MIN <= pi <= PEAK_MAX and si == 0
        tr_ok = PEAK_MIN <= pt <= PEAK_MAX and st == 0
        attempts.append({
            "attempt": attempt, "exposure_ms": exposure,
            "inversion": {"peak": pi, "saturated_px": si, "in_window": inv_ok},
            "transfer": {"peak": pt, "saturated_px": st, "in_window": tr_ok}})
        if inv_ok and tr_ok:
            result.update(matched=True, reason="ok", exposure_ms=exposure)
            _finalize()
            return result, fi, ft, full_scale
        inv_over = si > 0 or pi > PEAK_MAX
        tr_over = st > 0 or pt > PEAK_MAX
        inv_under = pi < PEAK_MIN
        tr_under = pt < PEAK_MIN
        if (inv_over and tr_under) or (tr_over and inv_under):
            result["reason"] = ("一侧过曝另一侧欠曝：单一共同曝光不可行，"
                                "拒绝用不同曝光冒充同曝光对照")
            _finalize()
            return result, fi, ft, full_scale
        if inv_over or tr_over:
            candidate = _clamp_exposure(candidate * RATIO_DOWN, exp_range, limit_ms)
        elif inv_under or tr_under:
            candidate = _clamp_exposure(candidate * RATIO_UP, exp_range, limit_ms)
    result["reason"] = f"共同曝光未在 {MAX_ATTEMPTS} 次比例搜索内收敛"
    _finalize()
    return result, fi, ft, full_scale


def _capture_flat_at(cam: Any, slm: Any, rec: legacy.Recorder, shape: str,
                     exposure_ms: float, *, panel_shape: tuple[int, int],
                     full_scale: float, settle: float
                     ) -> tuple[np.ndarray, float, int, int, dict[str, Any]]:
    """在该形状共同曝光下重采 gray0 flat（同曝光冻结分母的唯一来源）。"""
    zeros = np.zeros((int(panel_shape[0]), int(panel_shape[1])), dtype=np.float64)
    exposure = legacy._set_exposure(cam, exposure_ms)
    frame, gray = tool._display_and_grab(cam, slm, zeros, settle)
    peak = int(frame.max())
    sat = int(legacy._saturation_count(frame, full_scale))
    row = rec.save_frame(
        frame, rel_path=f"shapes/{shape}/flat_common.npy",
        label=f"{shape}_flat_common", role="zero",
        extra={"exposure_ms_readback": exposure, "peak": peak,
               "saturated_px": sat, "target_shape": shape})
    rec.save_phase(gray, f"shapes/{shape}/flat_common_gray.npy",
                   f"{shape}_flat_common", zeros)
    rec.flush()
    return frame, exposure, peak, sat, row


# --------------------------------------------------------------------------- #
# 设备构造包装（测试可替换；复用 step1 创建）
# --------------------------------------------------------------------------- #
def _create_camera(ns: argparse.Namespace, exposure_ms: float) -> Any:
    return step1._create_camera(ns, exposure_ms)


def _create_slm(ns: argparse.Namespace) -> Any:
    return step1._create_slm(ns)


def _gate_phase(gate: tuple[str, str | None, str | None],
                plate_set: tool.PlateSet) -> np.ndarray:
    _, shape, variant = gate
    if shape is None or variant is None:
        return np.zeros((int(plate_set.panel_shape[0]),
                         int(plate_set.panel_shape[1])), dtype=np.float64)
    return np.asarray(plate_set.plates[shape][variant], dtype=np.float64)


# --------------------------------------------------------------------------- #
# 计划/命令
# --------------------------------------------------------------------------- #
def _live_command(ns: argparse.Namespace) -> str:
    argv = [
        sys.executable, str(SELF_PATH),
        "--plates-dir", str(Path(ns.plates_dir).resolve()),
        "--out-dir", str(Path(ns.out_dir).resolve()),
        "--exposure-start", f"{float(ns.exposure_start):g}",
        "--exposure-limit-ms", f"{float(ns.exposure_limit_ms):g}",
        "--wait-until-idle", f"{float(ns.wait_until_idle):g}",
        "--post-acquire-delay-s", f"{float(ns.post_acquire_delay_s):g}",
    ]
    return subprocess.list2cmdline(argv)


def _dry_run(plate_set: tool.PlateSet, ns: argparse.Namespace) -> int:
    logger.info("[dry-run] 未开硬件、未取锁、未写输出")
    logger.info("[env] {}={}（构造相机前设置，结束恢复原值）",
                step1.EXPOSURE_LIMIT_ENV, step1.EXPOSURE_LIMIT_ENV_VALUE)
    logger.info("[plan] 逐盘门禁起点 {} ms，上限 {} ms，最多 {} 次比例搜索 "
                "(down×{}, up×{})；门 {}–{}，饱和 0",
                float(ns.exposure_start), float(ns.exposure_limit_ms),
                MAX_ATTEMPTS, RATIO_DOWN, RATIO_UP, PEAK_MIN, PEAK_MAX)
    logger.info("[plates] 待门禁盘: {}", [g[0] for g in GATE_PLATES])
    logger.info("[pair] 每形状共同曝光成对重采，同曝光 flat 逐形状冻结分母；"
                "无共同曝光则 matched=False 并停后续")
    logger.info("[drift] <= {} px（既有冻结方式：measure_spot 质心欧氏距离，"
                "参照第 1 阶段 flat）", DRIFT_MAX_PX)
    logger.info("[guard] 取锁前与开相机前各一次 data/debug 只读两次快照扫描"
                "（间隔 {}s，排除 out-dir）；仅持续写入/新文件/活锁写入判阻塞，"
                "命中退出 3 不抢机", ACTIVITY_WINDOW_S)
    logger.info("[criteria] {}", JOINT_CRITERION)
    logger.info("[identity] 期望 cam_type={} cam_id={} ip={} bit_depth={} "
                "full_shape_wh={} | slm #{} wavelength={}nm drive_board={}",
                tool.EXPECTED_CAM_TYPE, tool.EXPECTED_CAM_ID, tool.EXPECTED_CAM_IP,
                tool.EXPECTED_CAM_BIT_DEPTH, list(tool.EXPECTED_CAM_FULL_SHAPE_WH),
                tool.EXPECTED_SLM_NUMBER, tool.EXPECTED_SLM_WAVELENGTH_NM,
                tool.EXPECTED_SLM_DRIVE_BOARD)
    logger.info("[out] {}", Path(ns.out_dir).resolve())
    logger.info("[note] 不重做三档探针；通过逐盘门禁后进入同曝光目标对照")
    logger.info("[command] {}", _live_command(ns))
    return 0


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _run_live(plate_set: tool.PlateSet, ns: argparse.Namespace) -> int:
    out_dir = Path(ns.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        logger.error("[out] {} 非空，拒绝覆盖已有采集", out_dir)
        return 3
    out_dir.mkdir(parents=True, exist_ok=True)

    # 🔴 取锁前防撞：data/debug 只读活动扫描（排除本次 out-dir），不抢机。
    activity_before_lock = _scan_debug_activity(
        DEBUG_ACTIVITY_ROOT, exclude=[out_dir])
    if activity_before_lock["blocking"]:
        logger.error("[guard] 取锁前 data/debug 有其它采集在写 {}；不抢机，退出 3",
                     activity_before_lock["active_dirs"])
        try:
            (out_dir / "activity_preflight.json").write_text(
                json.dumps({"stage": "before_lock", **activity_before_lock},
                           ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            logger.exception("[guard] 写 activity_preflight 失败")
        return 3
    logger.info("[guard] 取锁前 data/debug 无持续写入（候选 {} 个）",
                activity_before_lock["candidate_files"])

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
            note="target_phase_pair_capture_20261211")
    except OSError as exc:
        logger.exception("[lock] 取锁失败: {}", exc)
        return 3
    if lock is None:
        return 3

    cam = slm = None
    cam_opened = slm_opened = slm_usable = False
    rec: legacy.Recorder | None = None
    manifest: dict[str, Any] = {}
    close_errors: list[str] = []
    previous_env = os.environ.get(step1.EXPOSURE_LIMIT_ENV)
    settle = float(ns.settle_s)
    bit_depth = int(ns.bit_depth)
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

        # 🔴 构造相机之前显式设曝光安全上限（第 1 步同款）。
        os.environ[step1.EXPOSURE_LIMIT_ENV] = step1.EXPOSURE_LIMIT_ENV_VALUE

        manifest = {
            "task": "target_phase_pair_capture_20261211",
            "generated_at_utc": tool._utc_now(),
            "git_head": legacy._git_head(),
            "mode": "live",
            "args": {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in vars(ns).items()},
            "device": {
                "slm_number": int(ns.slm_number), "cam_type": ns.cam_type,
                "cam_id": int(ns.cam_id), "bit_depth": bit_depth,
                "panel_shape": list(plate_set.panel_shape),
                "exposure_limit_env": {
                    "name": step1.EXPOSURE_LIMIT_ENV,
                    "value": step1.EXPOSURE_LIMIT_ENV_VALUE,
                    "previous": previous_env},
            },
            "plates_dir": str(Path(ns.plates_dir).resolve()),
            "plates_manifest_sha256": plate_set.manifest_sha256,
            "plates_manifest": plate_set.manifest,
            "gray_display": {
                "encoding": plate_set.manifest["gray_encoding"],
                "path": "display_data(gray993) direct; no 1023 radian re-encoding"},
            "geometry_preflight": plate_set.geometry,
            "activity_checks": {"before_lock": activity_before_lock},
            "criteria": {"joint": JOINT_CRITERION,
                         "metric_scope": "un-subtracted only"},
            "exposure_gate": {},
            "shapes": {},
            "capture_complete": False,
            "stop_reason": None,
        }
        rec = legacy.Recorder(out_dir, manifest)
        tool._preload_gray_lookup(plate_set)

        # 🔴 持锁且空等后、开相机前二次防撞：只读扫描；发现持续写入即停（未 open）。
        activity_before_camera = _scan_debug_activity(
            DEBUG_ACTIVITY_ROOT, exclude=[out_dir])
        manifest["activity_checks"]["before_camera_open"] = activity_before_camera
        rec.flush()
        if activity_before_camera["blocking"]:
            raise tool.CameraBusyStop(
                "持锁后 data/debug 检测到其它采集在写 "
                + ", ".join(activity_before_camera["active_dirs"])
                + "；不抢机，未 open 相机")
        logger.info("[guard] 开相机前 data/debug 无持续写入（候选 {} 个）",
                    activity_before_camera["candidate_files"])

        cam = _create_camera(ns, float(ns.exposure_start))
        tool._open_once(cam, "相机")
        cam_opened = True
        exp_range_raw = cam.get_exposure_range()
        exp_range = (float(exp_range_raw[0]), float(exp_range_raw[1]))
        manifest["device"]["exposure_range_ms"] = [exp_range[0], exp_range[1]]
        manifest["device"]["exposure_limit_ms_effective"] = min(
            exp_range[1], float(ns.exposure_limit_ms))
        logger.info("[exposure] 设备量程 {}–{} ms；显式上限 min= {} ms",
                    exp_range[0], exp_range[1],
                    min(exp_range[1], float(ns.exposure_limit_ms)))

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

        # ---- 阶段 A：逐盘曝光门禁（起点 0.05 ms） ----
        full_scale: float | None = None
        gate_results: dict[str, dict[str, Any]] = {}
        flat_gate_frame: np.ndarray | None = None
        for gate in GATE_PLATES:
            label = gate[0]
            phase_rad = _gate_phase(gate, plate_set)
            gate_res, frame, full_scale = _gate_plate(
                cam, slm, rec, phase_rad, label,
                start=float(ns.exposure_start), exp_range=exp_range,
                limit_ms=float(ns.exposure_limit_ms), bit_depth=bit_depth,
                settle=settle, full_scale=full_scale)
            gate_results[label] = gate_res
            manifest["exposure_gate"][label] = {k: v for k, v in gate_res.items()
                                                if k != "frame"}
            logger.info("[gate/{}] converged={} exposure={} peak={} sat={}",
                        label, gate_res["converged"], gate_res["exposure_ms"],
                        gate_res["peak"], gate_res["saturated_px"])
            if label == "flat_gray0":
                flat_gate_frame = frame
            if not gate_res["converged"]:
                raise legacy.CaptureHardStop(
                    f"逐盘门禁失败 {label}: {MAX_ATTEMPTS} 次未收敛 "
                    f"(last peak={gate_res['peak']} sat={gate_res['saturated_px']})")
        if full_scale is None or flat_gate_frame is None:
            raise legacy.CaptureHardStop("flat 门禁未产出可用帧/满量程")
        ref_spot = legacy._measure_spot(flat_gate_frame)
        ref_centroid = (float(ref_spot.centroid_x), float(ref_spot.centroid_y))

        # ---- 阶段 B + C：每形状共同曝光重采 + 同曝光 flat 冻结分母 ----
        for shape in legacy.TARGET_SHAPES:
            e_inv = float(gate_results[f"{shape}_inversion"]["exposure_ms"])
            p_inv = float(gate_results[f"{shape}_inversion"]["peak"])
            e_tr = float(gate_results[f"{shape}_transfer_final"]["exposure_ms"])
            p_tr = float(gate_results[f"{shape}_transfer_final"]["peak"])
            seed = _seed_common_exposure(e_inv, p_inv, e_tr, p_tr)
            phase_inv = np.asarray(plate_set.plates[shape]["inversion"], dtype=np.float64)
            phase_tr = np.asarray(plate_set.plates[shape]["transfer"], dtype=np.float64)
            pair_res, f_inv, f_tr, full_scale = _gate_pair(
                cam, slm, rec, phase_inv, phase_tr, shape,
                start=seed, exp_range=exp_range,
                limit_ms=float(ns.exposure_limit_ms), bit_depth=bit_depth,
                settle=settle, full_scale=full_scale)
            shape_result: dict[str, Any] = {
                "individual_exposures": {"inversion": e_inv, "transfer_final": e_tr},
                "individual_peaks": {"inversion": p_inv, "transfer_final": p_tr},
                "seed_exposure_ms": seed,
                "pair_gate": pair_res,
                "matched": bool(pair_res["matched"]),
                "common_exposure_ms": pair_res["exposure_ms"],
            }
            if not pair_res["matched"]:
                shape_result["joint_verdict"] = {
                    "comparable": False,
                    "reason": "无单一共同曝光，两侧仅个体曝光，拒绝冒充同曝光对照"}
                manifest["shapes"][shape] = shape_result
                rec.flush()
                raise legacy.CaptureHardStop(
                    f"{shape}: 无共同曝光（matched=False）: {pair_res['reason']}；"
                    f"保存个体曝光 inversion={e_inv} transfer={e_tr}，停后续")

            E_s = float(pair_res["exposure_ms"])
            flat_frame, flat_exp, flat_peak, flat_sat, flat_row = _capture_flat_at(
                cam, slm, rec, shape, E_s, panel_shape=plate_set.panel_shape,
                full_scale=float(full_scale), settle=settle)
            shape_result["flat_common"] = {
                "rel_path": flat_row["path"], "exposure_ms_readback": flat_exp,
                "peak": flat_peak, "saturated_px": flat_sat,
                "in_window": bool(PEAK_MIN <= flat_peak <= PEAK_MAX and flat_sat == 0)}
            if not (PEAK_MIN <= flat_peak <= PEAK_MAX and flat_sat == 0):
                manifest["shapes"][shape] = shape_result
                rec.flush()
                raise legacy.CaptureHardStop(
                    f"{shape}: 同曝光 {E_s:.6f} ms 的 flat 不合规 "
                    f"(peak={flat_peak} sat={flat_sat})，门禁停")

            spot = legacy._measure_spot(flat_frame)
            drift = float(math.hypot(spot.centroid_x - ref_centroid[0],
                                     spot.centroid_y - ref_centroid[1]))
            shape_result["drift_px"] = drift
            shape_result["drift_ok"] = bool(drift <= DRIFT_MAX_PX)
            if drift > DRIFT_MAX_PX:
                manifest["shapes"][shape] = shape_result
                rec.flush()
                raise legacy.CaptureHardStop(
                    f"{shape}: 漂移 {drift:.3f} px > {DRIFT_MAX_PX} px，门禁停")

            # 只用该形状同曝光 flat 冻结 E0 与 flat_core_mean（不混用不同曝光 flat）。
            frozen = legacy._freeze_denominators(
                flat_frame, plate_set.camera_xy, legacy._measure_spot(flat_frame),
                tool.build_args(plate_set, ns))
            shape_result["frozen_denominators"] = {
                "ee_roi_denominator_total_energy": float(frozen["total_energy"]),
                "flat_core_mean_by_shape": frozen["flat_core_mean_by_shape"],
                "flat_core_mean_for_shape": float(
                    frozen["flat_core_mean_by_shape"][shape]),
                "zero_order_radius_px": frozen["zero_order_radius_px"],
                "flat_centroid_xy": frozen["flat_centroid_xy"],
                "flat_common_exposure_ms": E_s,
                "source": "shape same-exposure flat_common frame (per shape)"}
            objective = legacy._load_target_objective(shape, Path(ns.plates_dir))
            m_inv = legacy._group_metrics(f_inv, plate_set.camera_xy, objective,
                                          frozen, shape)
            m_tr = legacy._group_metrics(f_tr, plate_set.camera_xy, objective,
                                         frozen, shape)
            shape_result["metrics"] = {"inversion": m_inv, "transfer_final": m_tr}
            shape_result["delta"] = _delta_and_verdict(m_inv, m_tr)
            shape_result["joint_verdict"] = {
                "comparable": True,
                "inversion_wins": shape_result["delta"]["inversion_wins"],
                "criteria": JOINT_CRITERION}
            manifest["shapes"][shape] = shape_result
            rec.flush()
            logger.info("[shape/{}] E_common={} ee_roi(inv/tr)={}/{} "
                        "cv={}/{} pearson={}/{} wins={}", shape, E_s,
                        m_inv["ee_roi"], m_tr["ee_roi"],
                        f"{m_inv['cv']:.4f}" if m_inv["cv"] is not None else "None",
                        f"{m_tr['cv']:.4f}" if m_tr["cv"] is not None else "None",
                        m_inv["target_pearson"], m_tr["target_pearson"],
                        shape_result["delta"]["inversion_wins"])

        manifest["capture_complete"] = True
        rec.flush()
        logger.info("[done] 成对采集完成，输出 {}", out_dir)
        return 0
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
    except (legacy.CaptureHardStop, legacy.SentinelError) as exc:
        manifest["stop_reason"] = str(exc)
        logger.error("[gate] {}", exc)
        if rec is not None:
            rec.flush()
        return 2
    except Exception as exc:
        manifest["stop_reason"] = repr(exc)
        text = f"{type(exc).__name__}: {exc}"
        if _looks_physical_stop(text):
            logger.error("[device] 物理层停点(-10002/-8/-1005)，只判一次不重试: {!r}",
                         exc)
            if rec is not None:
                rec.flush()
            return 4
        logger.exception("[fail] 采集异常")
        if rec is not None:
            rec.flush()
        return 1
    finally:
        shutdown = tool._shutdown_sequence(
            cam, slm, cam_opened=cam_opened, slm_opened=slm_opened,
            slm_reset_enabled=slm_usable,
            panel_shape=(int(plate_set.panel_shape[0]),
                         int(plate_set.panel_shape[1])),
            lock=lock, close_errors=close_errors)
        if previous_env is None:
            os.environ.pop(step1.EXPOSURE_LIMIT_ENV, None)
        else:
            os.environ[step1.EXPOSURE_LIMIT_ENV] = previous_env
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
            "identity": {
                "checked_on_open_handle": True, "extra_probe_open": False,
                "pass": (manifest.get("device", {}).get("identity") or {}).get("pass"),
                "mismatches": (manifest.get("device", {}).get("identity") or {}).get("mismatches"),
            },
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="第 2 步成对采集：逐盘曝光门禁 + 每形状共同曝光重采 + "
                    "同曝光 flat 逐形状冻结分母")
    parser.add_argument("--plates-dir", type=Path, default=DEFAULT_PLATES,
                        help="相位盘目录（含 manifest.json 与相位/灰度盘）")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cam-type", default=tool.EXPECTED_CAM_TYPE)
    parser.add_argument("--cam-id", type=int, default=tool.EXPECTED_CAM_ID)
    parser.add_argument("--bit-depth", type=int, default=tool.EXPECTED_CAM_BIT_DEPTH)
    parser.add_argument("--slm-number", type=int, default=tool.EXPECTED_SLM_NUMBER)
    parser.add_argument("--slm-wavelength", type=int,
                        default=tool.EXPECTED_SLM_WAVELENGTH_NM)
    parser.add_argument("--settle-s", type=float, default=0.05)
    parser.add_argument("--exposure-dark", type=float, default=0.02)
    parser.add_argument("--exposure-probe", type=float, default=0.05)
    parser.add_argument("--exposure-a", type=float, default=0.05)
    parser.add_argument("--exposure-start", type=float, default=0.05,
                        help="逐盘曝光门禁起点 (ms)")
    parser.add_argument("--exposure-limit-ms", type=float, default=300.0,
                        help="显式曝光上限 (ms)；与设备真实量程取交集")
    parser.add_argument("--core-radius", type=float, default=120.0)
    parser.add_argument("--probe-amplitude", type=float, default=1.0)
    parser.add_argument("--probe-radius", type=int, default=240)
    parser.add_argument("--wait-until-idle", type=float, default=900.0)
    parser.add_argument("--post-acquire-delay-s", type=float, default=210.0,
                        help="拿到锁后持锁空等秒数（SLM 背对背 open 保护）")
    parser.add_argument("--dry-run", action="store_true",
                        help="离线校验相位盘/灰度/哈希并打印上机命令，不开硬件")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    ns = parser.parse_args(argv)

    logger.remove()
    logger.add(sys.stderr, level="INFO",
               format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}")

    try:
        plate_set = tool.load_plates(Path(ns.plates_dir))
    except (tool.PlateValidationError, OSError, ValueError) as exc:
        logger.error("[plates] {}", exc)
        return 1

    if ns.dry_run:
        return _dry_run(plate_set, ns)
    return _run_live(plate_set, ns)


if __name__ == "__main__":
    raise SystemExit(main())
