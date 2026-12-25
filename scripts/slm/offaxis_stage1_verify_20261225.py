#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""离轴整形拓展 · 阶段1：方形单形状逐档验证（半宽 75→100→125→150 px，A-B-B-A，同一曝光，固定 0.08 ms）。

前置：阶段0（offaxis_stage0_calib_20261225.py，ladderH）已实跑通过并给出曝光推荐档；
本脚本从阶段0/Stage1 记录自动选择工作曝光与 +1 级硬件 ROI，逐档执行
「开环（物理初值单帧）↔ 闭环（CITL-IFTA 逐轮 push→grab→重求解）」的 A-B-B-A 对照采集，
按冻结门禁（成形门 ∧ 均匀度门）判定，任一档失败即停并保留失败记录。

冻结门禁：
- 成形门：零饱和 ∧ Pearson≥0.75 ∧ 核心CV≤0.35 ∧ EE≥0.35 ∧ 核心信噪比≥10（passes_gate）
- 均匀度门：闭环核心CV 相对开环降幅≥15%
- 几何：validate_target_geometry（512 ROI 上限 214 px，零级间隙≥24 px）

证据落盘（不覆盖旧目录）：
  record.json / config.json / events.jsonl / run.log / REPORT.md / SHA256SUMS /
  frames/*.npy（执行模式为全幅 2592×1944 uint16 不裁剪）/ phases/*.csv

设备纪律：单次 DeviceLock.default("bench")；--wait-until-idle 3600；--post-acquire-delay-s ≥210；
结束顺序 slm归零→关SLM→关相机→释放锁；身份不符/饱和/几何越界/门禁失败即停不重试。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _sp in ("src", "libs", "libs/OOPAO"):
    _abs = str(ROOT / _sp)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import OffAxisPhysicalShaper
from ao_shaping.utils.image.offaxis_roi import (
    FULL_SCALE,
    DynamicShapingMetrics,
    TargetSpec,
    max_target_half_px,
    roi_border_bg_stats,
    validate_target_geometry,
)
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration

# ---------------------------------------------------------------------------
# 冻结常量
# ---------------------------------------------------------------------------
CAMERA_BIT_DEPTH = 12          # 阶段0/阶段1 全链路 12 bit，满量程 4095
FULL_W, FULL_H = 2592, 1944    # 相机全幅（证据帧尺寸，不裁剪）
WORK_EXPOSURE_MS = 0.080       # 预期工作曝光（阶段0 推荐档；选择逻辑见 select_work_exposure）
EXPOSURE_GRID_TOL_MS = 0.005   # 相机曝光网格步进 0.02 ms，回读与请求允许偏差
SHAPE = "square"
ABBA_FRAMES_PER_VARIANT = 3
MAX_CLOSED_LOOP_ROUNDS = 8
CITL_GAIN = 0.58               # CITL 预补偿增益（与 WSOPMPCSession 冻结默认一致）
CITL_SMOOTH_SIGMA = 3.0
ADAM_BETA1, ADAM_BETA2 = 0.85, 0.98
MIN_LR_RATIO = 0.18
PEARSON_GATE, CV_GATE = 0.75, 0.35
SNR_GATE, EE_GATE = 10.0, 0.35
CV_DROP_MIN = 0.15             # 均匀度门：闭环CV相对开环降幅下限
ZERO_ORDER_MARGIN_PX = 24.0
PREFERRED_PEAK_RANGE = (2000.0, 3600.0)  # 工作曝光全帧峰建议窗（12bit ADU）
SLM_WAVELENGTH_NM = 1064
SLM_NUMBER = 1

STAGE0_DEFAULT = ROOT / "data/debug/offaxis_stage0_verify_20261225/stage0_20261225T_ladderH/record.json"
STAGE1_DEFAULT = ROOT / "data/debug/dynamic_closed_loop_20261223/stage01_20261223T124749Z/record.json"
OUT_DEFAULT = ROOT / "data/debug/offaxis_stage1_verify_20261225/stage1_20261225T_squareABBA"
STAGE0_SCRIPT = ROOT / "scripts/slm/offaxis_stage0_calib_20261225.py"
STAGE0_SCRIPT_SHA_EXPECTED = "cd0587c09aa13e6a718d7eb422548abd4d052f80b1082900df8d05a265efec65"

METRIC_KEYS = (
    "bg_median",
    "bg_sigma",
    "peak",
    "saturated_px",
    "total_excess",
    "ee_window",
    "target_pearson_roi",
    "core_mean_bgsub",
    "core_cv_bgsub",
    "roi_snr",
    "rel_l2",
)

LOG_LINES: list[str] = []


class TierHardStop(RuntimeError):
    """档位硬停（几何越界/饱和/门禁失败），停止后续档位并保留失败记录。"""


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _iso_full() -> str:
    return _utc_now().strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _log(msg: str) -> None:
    line = f"[{_iso_full()}] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _r(v: Any, n: int = 4) -> Any:
    if isinstance(v, bool) or v is None:
        return v if v is None else bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), n)
    return v


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def _git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=20
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def abba_order(variants: list[str], per_variant: int = ABBA_FRAMES_PER_VARIANT) -> list[str]:
    """同曝光交错 A–B–B–A（每变体 3 帧）；两路时 A B B A A B（与 collect_stage2 冻结口径一致）。"""
    n = int(per_variant)
    _require(n == 3, "当前仅实现每变体 3 帧交错")
    if len(variants) == 2:
        a, b = variants
        return [a, b, b, a, a, b]
    if len(variants) == 1:
        return [variants[0]] * n
    a, b, c = variants
    return [a, b, b, a, c, a, c, b, c]


def _event(jsonl, name: str, **fields: Any) -> None:
    row = {"event": name, "utc": _iso_full()}
    row.update(fields)
    jsonl.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    jsonl.flush()


def _mround(m: DynamicShapingMetrics) -> dict[str, Any]:
    out = {k: _r(getattr(m, k)) for k in METRIC_KEYS}
    out["box_excess"] = _r(m.ee_window * m.total_excess)
    return out


def _mean_metrics(ms: list[DynamicShapingMetrics]) -> dict[str, Any]:
    mean_keys = [k for k in METRIC_KEYS if k != "saturated_px"]
    out: dict[str, Any] = {}
    for k in mean_keys:
        vals = [getattr(m, k) for m in ms if getattr(m, k) is not None]
        out[k] = _r(float(np.mean(vals))) if vals else None
    out["saturated_px_max"] = int(max((int(getattr(m, "saturated_px", 0)) for m in ms), default=0))
    return out


# ---------------------------------------------------------------------------
# 曝光选择（阶段0 依据）
# ---------------------------------------------------------------------------
def select_work_exposure(stage0_rec: dict[str, Any], override_ms: float | None) -> dict[str, Any]:
    ladder = stage0_rec.get("exposure_ladder", []) or []
    steps = [s for s in ladder if s.get("error") is None]
    in_window = [
        s
        for s in steps
        if s.get("within_recommended_window") is True
        and s.get("saturated") is False
        and s.get("peak_raw") is not None
    ]
    preferred = [
        s for s in in_window if PREFERRED_PEAK_RANGE[0] <= float(s["peak_raw"]) <= PREFERRED_PEAK_RANGE[1]
    ]
    candidates = preferred or in_window
    result: dict[str, Any] = {
        "rule": (
            "从阶段0曝光阶梯取 within_recommended_window 且未饱和、峰值∈[2000,3600]（12bit ADU）的档位，"
            "优先选 0.080 ms 档（阶段0 预期：全帧峰 2766.8∈[2000,3600]、repeat_std=13.18、within=true）"
        ),
        "recommended_exposure_ms": stage0_rec.get("ladder_analysis", {}).get("recommended_exposure_ms"),
        "ladder_steps": [
            {
                "exposure_ms": s.get("exposure_ms"),
                "effective_exposure_ms": s.get("effective_exposure_ms"),
                "peak_raw": s.get("peak_raw"),
                "within_recommended_window": s.get("within_recommended_window"),
                "saturated": s.get("saturated"),
                "repeat_peak_std_raw": s.get("repeat_peak_std_raw"),
                "repeat_peaks_raw": s.get("repeat_peaks_raw"),
            }
            for s in steps
        ],
        "in_window_candidates": [
            {"exposure_ms": s.get("exposure_ms"), "peak_raw": s.get("peak_raw")} for s in candidates
        ],
    }
    if override_ms is not None:
        result["chosen_ms"] = float(override_ms)
        result["override"] = True
        result["rationale"] = f"显式 --exposure-ms={override_ms} 覆盖自动选择"
        return result
    if not candidates:
        raise RuntimeError("阶段0 无可用工作曝光档（无 within_recommended_window 且未饱和档），停止。")
    chosen = next(
        (s for s in sorted(candidates, key=lambda s: float(s["exposure_ms"]), reverse=True)
         if abs(float(s["exposure_ms"]) - WORK_EXPOSURE_MS) <= 1e-6),
        None,
    )
    if chosen is None:
        chosen = max(candidates, key=lambda s: float(s["exposure_ms"]))
    result["chosen_ms"] = float(chosen["exposure_ms"])
    result["chosen_peak_raw"] = chosen.get("peak_raw")
    result["chosen_repeat_std_raw"] = chosen.get("repeat_peak_std_raw")
    result["rationale"] = (
        f"从 {len(candidates)} 个在窗档中选中 {float(chosen['exposure_ms'])} ms"
        f"（峰值 {chosen.get('peak_raw')}，repeat_std {chosen.get('repeat_peak_std_raw')}）"
    )
    return result


# ---------------------------------------------------------------------------
# 帧采集与评估
# ---------------------------------------------------------------------------
def _roi_of(frame: np.ndarray, cal: Stage1Calibration) -> np.ndarray:
    """从全幅帧切出 ROI（相机 ROI 语义 center=(x,y)、size=(w,h)）；ROI 帧原样返回。"""
    arr = np.asarray(frame, dtype=np.uint16)
    h, w = arr.shape
    rw, rh = int(cal.roi_size[0]), int(cal.roi_size[1])
    if (h, w) == (rh, rw):
        return arr
    cx, cy = int(cal.roi_center[0]), int(cal.roi_center[1])
    x0, y0 = cx - rw // 2, cy - rh // 2
    _require(x0 >= 0 and y0 >= 0 and x0 + rw <= w and y0 + rh <= h,
             f"ROI ({rw}x{rh}@{cx},{cy}) 越出全幅 {w}x{h}")
    return arr[y0:y0 + rh, x0:x0 + rw]


def _save_frame(
    out: Path,
    record_frames: list[dict[str, Any]],
    jsonl,
    label: str,
    arr: np.ndarray,
    *,
    exposure_ms: float,
    phase_ref: str,
    variant: str | None = None,
    abba_index: int | None = None,
) -> None:
    arr = np.ascontiguousarray(arr)
    rel = f"frames/{label}.npy"
    path = out / rel
    np.save(path, arr, allow_pickle=False)
    row = {
        "label": label,
        "utc": _iso_full(),
        "path": rel,
        "bytes": int(path.stat().st_size),
        "sha256": _sha256_file(path),
        "array_sha256": _sha256_array(arr),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "exposure_ms": float(exposure_ms),
        "phase_ref": phase_ref,
    }
    if variant is not None:
        row["variant"] = variant
    if abba_index is not None:
        row["abba_index"] = int(abba_index)
    record_frames.append(row)
    jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")
    jsonl.flush()


def _grab_and_eval(
    bench,
    shaper: OffAxisPhysicalShaper,
    ctx,
    cal: Stage1Calibration,
    out: Path,
    record_frames: list[dict[str, Any]],
    jsonl,
    label: str,
    gray: np.ndarray,
    *,
    phase_ref: str,
    variant: str | None = None,
    abba_index: int | None = None,
    n_avg: int | None = None,
    save_npy: bool = True,
) -> tuple[np.ndarray, DynamicShapingMetrics, int, torch.Tensor]:
    fr = bench.push_and_grab(
        gray,
        settle_s=_G_ARGS.settle_s,
        discard_frames=_G_ARGS.discard_frames,
        n_avg=int(n_avg if n_avg is not None else _G_ARGS.n_avg),
    )
    roi = _roi_of(fr, cal)
    m, excess, _ = shaper.evaluate_roi_gpu(roi, ctx, need_preview=False)
    full_sat = int(np.count_nonzero(np.asarray(fr) >= FULL_SCALE))
    if save_npy:
        _save_frame(
            out, record_frames, jsonl, label, fr,
            exposure_ms=float(bench.exposure_ms), phase_ref=phase_ref,
            variant=variant, abba_index=abba_index,
        )
    return fr, m, full_sat, excess


# 全局运行参数（供 _grab_and_eval 使用；进入主流程前赋值）
class _RunArgs:
    settle_s = 0.20
    discard_frames = 1
    n_avg = 1


_G_ARGS = _RunArgs()


# ---------------------------------------------------------------------------
# 载波对准（复用 WSOPMPCSession._align_carrier_spot 口径，但不改曝光）
# ---------------------------------------------------------------------------
def _align_carrier(
    bench, shaper: OffAxisPhysicalShaper, cal: Stage1Calibration,
    record_frames: list[dict[str, Any]], jsonl, out: Path,
) -> dict[str, Any]:
    zero_ctrl = torch.zeros(
        (shaper.ctrl_grid, shaper.ctrl_grid), dtype=torch.float32, device=shaper.device
    )
    carrier_gray, _ = shaper.compose_panel_gray(zero_ctrl)
    fr = bench.push_and_grab(carrier_gray, settle_s=0.2, discard_frames=1, n_avg=2)
    _save_frame(out, record_frames, jsonl, "align_carrier", fr,
                exposure_ms=float(bench.exposure_ms), phase_ref="carrier_align")
    roi = _roi_of(fr, cal)
    bg, _ = roi_border_bg_stats(roi)
    ex = np.maximum(roi.astype(np.float64) - bg, 0.0)
    py, px = np.unravel_index(int(np.argmax(ex)), ex.shape)
    x0, x1 = max(0, px - 25), min(ex.shape[1], px + 26)
    y0, y1 = max(0, py - 25), min(ex.shape[0], py + 26)
    sub = ex[y0:y1, x0:x1]
    m_sub = sub >= 0.25 * float(sub.max())
    ys, xs = np.mgrid[y0:y1, x0:x1]
    cx = float((xs[m_sub] * sub[m_sub]).sum() / max(float(sub[m_sub].sum()), 1e-9))
    cy = float((ys[m_sub] * sub[m_sub]).sum() / max(float(sub[m_sub].sum()), 1e-9))
    dx = cx - roi.shape[1] / 2.0
    dy = cy - roi.shape[0] / 2.0
    shaper.set_spot_shift(dx, dy)
    shaper.reset_online_bench_model()
    return {
        "peak_roi_xy": [int(px), int(py)],
        "centroid_roi_xy": [_r(cx), _r(cy)],
        "shift_px": [_r(dx, 3), _r(dy, 3)],
        "spot_ccd_xy": [_r(cal.roi_center[0] + dx, 3), _r(cal.roi_center[1] + dy, 3)],
        "exposure_ms": float(bench.exposure_ms),
    }


# ---------------------------------------------------------------------------
# 单档执行
# ---------------------------------------------------------------------------
def _run_single_tier(
    args, cal: Stage1Calibration, bench, shaper: OffAxisPhysicalShaper,
    half: float, record: dict[str, Any], out: Path, jsonl,
) -> dict[str, Any]:
    record_frames = record["frames"]
    spec = TargetSpec(shape=SHAPE, half_w_px=half, half_h_px=half, offset_x_px=0.0, offset_y_px=0.0)
    tier: dict[str, Any] = {
        "half_w_px": float(half),
        "shape": SHAPE,
        "geometry": {"roi_size": list(cal.roi_size), "roi_center_xy": list(cal.roi_center)},
    }
    record["tiers"].append(tier)
    _log(f"--- 档位 {half:g} px 开始（形状={SHAPE}）---")
    # 几何校验
    tier["geometry"]["max_half_px"] = _r(max_target_half_px(cal.roi_size), 3)
    zero_checks: list[tuple[str, tuple[float, float]]] = [("stage01_zero", tuple(cal.zero_xy_ccd))]
    if record.get("stage0_zero_order_mean"):
        zero_checks.append(("stage0_zero", tuple(record["stage0_zero_order_mean"])))
    for label, zero in zero_checks:
        try:
            validate_target_geometry(
                spec, cal.roi_size,
                zero_xy_ccd=zero, roi_center_xy=cal.roi_center,
                zero_order_margin_px=ZERO_ORDER_MARGIN_PX,
            )
            tier["geometry"][f"{label}_clearance_ok"] = True
        except ValueError as exc:
            tier["geometry"][f"{label}_clearance_ok"] = False
            tier["geometry"]["error"] = str(exc)
            raise TierHardStop(f"档位 {half:g}px 几何越界（{label}）: {exc}")
    _log(f"档位 {half:g}px 几何校验通过（上限 {tier['geometry']['max_half_px']}px）")

    ctx = shaper.prepare_target_context(spec, int(cal.roi_size[1]), int(cal.roi_size[0]))

    # ---- 开环：物理初值单帧 ----
    init_phase = shaper.smooth_quadratic_init(spec)
    p0, solve0 = shaper.optimize_phase(
        ctx.target_np, ctx.core_np, init_phase,
        steps=args.solve_steps, lr=args.lr, min_lr_ratio=MIN_LR_RATIO,
        beta1=ADAM_BETA1, beta2=ADAM_BETA2,
        core_128_cached=(ctx.core_128_f_t, ctx.core_128_count_t),
    )
    g0, comp0 = shaper.compose_panel_gray(p0)
    g0 = np.array(g0, dtype=np.uint16, copy=True)  # 双缓冲别名保护：后续 compose 会改写同一缓冲
    _log(f"档位 {half:g}px 开环求解完成（solve={solve0:.1f}ms, compose={comp0:.1f}ms）")
    _, m0, sat0, ex0 = _grab_and_eval(
        bench, shaper, ctx, cal, out, record_frames, jsonl,
        f"open_h{half:g}", g0, phase_ref="open",
    )
    if sat0 > 0 or m0.saturated_px > 0:
        raise TierHardStop(f"档位 {half:g}px 开环帧饱和（roi={m0.saturated_px}, full={sat0}）")
    tier["open_init"] = _mround(m0)
    _log(f"档位 {half:g}px 开环: Pearson={m0.target_pearson_roi:.3f} CV={m0.core_cv_bgsub:.3f} "
         f"SNR={m0.roi_snr:.1f} EE={m0.ee_window:.3f} peak={m0.peak:g}")

    # ---- 闭环：CITL 逐轮 push→grab→更新→重求解 ----
    cur_eff = ctx.target_t.clone()
    cur_phase = p0
    last_excess = ex0
    best = (p0, g0, m0)
    rounds_mets: list[dict[str, Any]] = []
    for r in range(int(args.max_rounds)):
        cur_eff = shaper.update_effective_target_citl_gpu(
            cur_eff, ctx, last_excess, gain=CITL_GAIN, smooth_sigma=CITL_SMOOTH_SIGMA
        )
        p, _ = shaper.optimize_phase(
            cur_eff, ctx.core_f_t, cur_phase,
            steps=args.refine_steps, lr=args.lr, min_lr_ratio=MIN_LR_RATIO,
            beta1=ADAM_BETA1, beta2=ADAM_BETA2,
            core_128_cached=(ctx.core_128_f_t, ctx.core_128_count_t),
        )
        g, _ = shaper.compose_panel_gray(p)
        _, m, sat, ex = _grab_and_eval(
            bench, shaper, ctx, cal, out, record_frames, jsonl,
            f"closed_h{half:g}_r{r}", g, phase_ref="closed_round",
            n_avg=int(args.n_avg),
        )
        if sat > 0 or m.saturated_px > 0:
            raise TierHardStop(f"档位 {half:g}px 闭环第 {r} 轮饱和（roi={m.saturated_px}, full={sat}）")
        improved = (m.saturated_px == 0) and (m.composite_score() > best[2].composite_score())
        if improved:
            best = (p, np.array(g, dtype=np.uint16, copy=True), m)  # 双缓冲别名保护：compose 复用同一缓冲
        rounds_mets.append({"round": r, "metrics": _mround(m)})
        last_excess = ex
        cur_phase = p
        if best[2].passes_gate(PEARSON_GATE, CV_GATE) or (r + 1 >= int(args.max_rounds)):
            break
    _, best_gray, best_metrics = best
    tier["rounds_completed"] = len(rounds_mets)
    tier["rounds"] = rounds_mets
    tier["closed_best"] = _mround(best_metrics)
    _log(f"档位 {half:g}px 闭环{len(rounds_mets)}轮: Pearson={best_metrics.target_pearson_roi:.3f} "
         f"CV={best_metrics.core_cv_bgsub:.3f} SNR={best_metrics.roi_snr:.1f} EE={best_metrics.ee_window:.3f}")

    # ---- A-B-B-A 对照（同一曝光，每变体 3 帧） ----
    order = abba_order(["A", "B"])
    tier["abba_order"] = order
    abba_metrics: list[DynamicShapingMetrics] = []
    abba_sats: list[tuple[int, int]] = []
    for idx, key in enumerate(order):
        gray = g0 if key == "A" else best_gray
        _, m, sat, _ = _grab_and_eval(
            bench, shaper, ctx, cal, out, record_frames, jsonl,
            f"abba_h{half:g}_{key}{idx}", gray,
            phase_ref=f"abba_{key}", variant=key, abba_index=idx,
            n_avg=1,
        )
        abba_metrics.append(m)
        abba_sats.append((int(m.saturated_px), int(sat)))

    a_ms = [m for i, m in enumerate(abba_metrics) if order[i] == "A"]
    b_ms = [m for i, m in enumerate(abba_metrics) if order[i] == "B"]
    tier["open_mean"] = _mean_metrics(a_ms)
    tier["closed_mean"] = _mean_metrics(b_ms)

    # 均匀度门：闭环CV相对开环降幅
    open_cv = float(np.mean([m.core_cv_bgsub for m in a_ms])) if a_ms else None
    closed_cv = float(np.mean([m.core_cv_bgsub for m in b_ms])) if b_ms else None
    drop = (open_cv - closed_cv) / max(open_cv, 1e-12) if open_cv and closed_cv is not None else None
    tier["open_cv_mean"] = _r(open_cv) if open_cv is not None else None
    tier["closed_cv_mean"] = _r(closed_cv) if closed_cv is not None else None
    tier["cv_drop_ratio"] = _r(drop, 6) if drop is not None else None

    # 零饱和：ABBA 六帧 ROI 与全幅均零饱和
    zero_sat = all(r_sat == 0 and f_sat == 0 for (r_sat, f_sat) in abba_sats)
    tier["zero_saturated"] = bool(zero_sat)
    tier["abba_saturated"] = [[r_sat, f_sat] for (r_sat, f_sat) in abba_sats]

    # 成形门：闭环 B 帧全体过冻结门禁 ∧ 零饱和
    shaping_gate = bool(zero_sat) and all(m.passes_gate(PEARSON_GATE, CV_GATE) for m in b_ms)
    uniformity_gate = bool(drop is not None and drop >= CV_DROP_MIN)
    tier["shaping_gate"] = shaping_gate
    tier["uniformity_gate"] = uniformity_gate
    tier["tier_pass"] = bool(shaping_gate and uniformity_gate)

    # 相面导出
    bench.push_phase(g0)
    bench.save_current_phase(out / f"phases/phase_h{half:g}_open.csv")
    bench.push_phase(best_gray)
    bench.save_current_phase(out / f"phases/phase_h{half:g}_closed.csv")

    _log(f"档位 {half:g}px 结果: 开环CV={tier['open_cv_mean']} 闭环CV={tier['closed_cv_mean']} "
         f"CV降幅={tier['cv_drop_ratio'] * 100:.1f}% 成形门={shaping_gate} 均匀度门={uniformity_gate} "
         f"总体={'通过' if tier['tier_pass'] else '失败'}")
    _event(jsonl, "tier_done",
           half_w_px=float(half), abba_order=order,
           shaping_gate=shaping_gate, uniformity_gate=uniformity_gate, tier_pass=tier["tier_pass"],
           closed_objective=_r(best_metrics.composite_score(), 6))
    return tier


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _read_identity(bench) -> dict[str, Any]:
    cam = bench._cam
    slm = bench._slm
    drive = option = None
    try:
        drive = slm.require_drive_board()
    except Exception:
        pass
    try:
        ssource = slm.serial_source() if callable(getattr(slm, "serial_source", None)) else None
    except Exception:
        ssource = None
    try:
        option = getattr(slm, "option_board", None)
    except Exception:
        option = None
    return {
        "camera_serial": getattr(cam, "serial_number", None),
        "camera_model": getattr(cam, "model_name", None),  # 与阶段0口径一致（cam.model_name）
        "bit_depth": getattr(cam, "bit_depth", None),
        "slm_serial": getattr(slm, "serial_number", None),
        "slm_drive_board": drive,
        "slm_option_board": option,
        "slm_serial_source": ssource,
    }


def _execute_tiers(
    args, stage0_rec: dict[str, Any], cal: Stage1Calibration,
    bench, shaper: OffAxisPhysicalShaper,
    record: dict[str, Any], out: Path, jsonl, state: dict[str, Any],
) -> None:
    dry = not args.execute
    bench.open()

    if not dry:
        lock = getattr(bench, "_lock", None)
        if lock is not None:
            state["lock_path"] = str(lock.path)
            record["lock"] = {
                "path": state["lock_path"],
                "acquired": True,
                "held": bool(lock.is_held_by_me()),
            }
            _log(f"台架锁已获取: {state['lock_path']}")
            # 写 bench.lock 哨兵（与阶段0口径一致）
            sentinel = ROOT / "data/debug/bench.lock"
            sentinel.write_text(
                json.dumps(
                    {
                        "holder": "offaxis_stage1_verify_20261225",
                        "acquired_at": _iso_full(),
                        "pid": os.getpid(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            record["lock"]["sentinel_path"] = str(sentinel)
            _log(f"bench.lock 哨兵已写入: {sentinel}")
        # ---- 身份门禁 ----
        ident = _read_identity(bench)
        record["identity"] = ident
        expected_cam = stage0_rec.get("camera", {}).get("serial")
        expected_slm = stage0_rec.get("slm", {}).get("serial")
        _require(
            ident["camera_serial"] == expected_cam,
            f"相机身份不符（实测 {ident['camera_serial']} != 阶段0 {expected_cam}），停止。",
        )
        _require(
            ident["slm_serial"] == expected_slm,
            f"SLM 身份不符（实测 {ident['slm_serial']} != 阶段0 {expected_slm}），停止。",
        )
        _require(
            ident["bit_depth"] == CAMERA_BIT_DEPTH,
            f"相机位深不符（实测 {ident['bit_depth']} != {CAMERA_BIT_DEPTH}），停止。",
        )
        ident["passed"] = True
        _log(f"身份门禁通过: 相机 {ident['camera_serial']} / SLM {ident['slm_serial']} / "
             f"位深 {ident['bit_depth']}bit / drive_board {ident['slm_drive_board']}")
    else:
        record["identity"] = {"mode": "dry-run", "checked": False}
        record["lock"] = {"mode": "dry-run", "acquired": False}

    # ---- 固定工作曝光（全程不改） ----
    expo = float(record["exposure"]["selection"]["chosen_ms"])
    actual = bench.set_exposure_ms(expo)
    record["exposure"]["actual_ms"] = float(actual)
    _log(f"工作曝光固定 {expo} ms，设备回读 {actual} ms")
    _require(
        abs(actual - expo) <= EXPOSURE_GRID_TOL_MS,
        f"曝光回读与请求不符（actual={actual}, request={expo}），停止。",
    )

    # ---- 全幅窗口（执行模式取证） ----
    if not dry:
        cam = bench._cam
        full_size, full_center = cam.reset_window(
            center=(FULL_W // 2, FULL_H // 2), size=(FULL_W, FULL_H)
        )
        _require(tuple(full_size) == (FULL_W, FULL_H), f"全幅回读异常: {full_size}")
        record["window"] = {
            "full_frame_size": list(full_size),
            "full_frame_center": list(full_center),
            "note": "证据帧全幅 2592×1944 不裁剪；指标评估取 ROI 切片",
        }
        _log(f"相机窗口已置全幅 {list(full_size)}")

    # ---- 载波对准 ----
    align = _align_carrier(bench, shaper, cal, record["frames"], jsonl, out)
    record["alignment"] = align
    _log(f"载波对准: shift=({align['shift_px'][0]},{align['shift_px'][1]}) px, "
         f"实测 +1 级 CCD=({align['spot_ccd_xy'][0]},{align['spot_ccd_xy'][1]})")

    # ---- 逐档 A-B-B-A ----
    halfs = [float(h) for h in args.half_widths]
    stop_reason: str | None = None
    try:
        for half in halfs:
            _run_single_tier(args, cal, bench, shaper, half, record, out, jsonl)
            tier = record["tiers"][-1]
            if not tier["tier_pass"] and not dry:
                stop_reason = (
                    f"档位 {half:g}px 门禁失败（成形门={tier['shaping_gate']}, "
                    f"均匀度门={tier['uniformity_gate']}）→ 停止后续档位"
                )
                record["pass_summary"]["stop_reason"] = stop_reason
                record["pass_summary"]["first_failed_half_px"] = float(half)
                _log(stop_reason)
            _atomic_json(out / "record.json", record)  # 逐档增量落盘（含失败停点）
            if stop_reason is not None:
                break
    except TierHardStop as exc:
        if record["tiers"]:
            record["tiers"][-1]["tier_pass"] = False
            record["tiers"][-1].setdefault("hard_stop", str(exc))
        stop_reason = str(exc)
        record["pass_summary"]["stop_reason"] = stop_reason
        _log(f"档位硬停: {stop_reason}")

    record["pass_summary"]["tiers_run"] = len(record["tiers"])
    record["pass_summary"]["all_tiers_passed"] = (
        stop_reason is None and bool(record["tiers"])
        and all(t.get("tier_pass", False) for t in record["tiers"])
    )
    _event(jsonl, "run_done", summary=record["pass_summary"])


def _close_bench(state: dict[str, Any], record: dict[str, Any]) -> None:
    bench = state.get("bench")
    if bench is None or state.get("closed"):
        return
    try:
        bench.close()
    except Exception as exc:  # 关闭失败亦须完成证据落盘
        record["errors"].append(f"台架关闭异常: {exc}")
    finally:
        state["closed"] = True
    # 清理 bench.lock 哨兵（锁已在 bench.close() 内释放；哨兵仅供取证）
    sentinel = ROOT / "data/debug/bench.lock"
    if sentinel.exists():
        try:
            sentinel.unlink()
        except Exception as exc:
            record["errors"].append(f"无法删除哨兵 {sentinel}: {type(exc).__name__}: {exc}")
    lp = state.get("lock_path")
    lock_free = None
    if lp:
        try:
            lock_free = not Path(lp).exists()
        except Exception:
            lock_free = False
    record["release_evidence"] = {
        "phase": "slm归零(flat)→关SLM→关相机→释放锁→清理哨兵（RealWSOPMPCBench.close 顺序）",
        "lock_path": lp,
        "lock_free_after": lock_free,
        "bench_lock_sentinel_absent": not sentinel.exists(),
        "mode": "dry-run" if record.get("dry_run") else "execute",
    }
    _log("台架已关闭，释放证据已记录")


def _build_report(record: dict[str, Any], args) -> str:
    dry = bool(record.get("dry_run"))
    mode = "离线推断（SimulatedWSOPMPCBench 离屏仿真，非真机）" if dry else "真机实测"
    L: list[str] = []
    L.append("# 离轴整形拓展 · 阶段1 方形单形状逐档验证 — REPORT\n")
    L.append(f"- 性质：{mode}")
    L.append(f"- 时间（UTC）：{record.get('timestamp_utc')}")
    L.append(f"- 命令：`{' '.join(record.get('command', []))}`")
    L.append(f"- 退出码：{record.get('exit_code')}   git_head：{record.get('git_head')}")
    L.append(f"- 脚本 sha256：`{record.get('script_sha256')}`")
    L.append(f"- 证据目录：`{record.get('out_dir')}`\n")

    L.append("## 0. 冻结判据")
    L.append(
        "- 成形门：零饱和 ∧ Pearson≥0.75 ∧ 核心CV≤0.35 ∧ EE≥0.35 ∧ 核心信噪比≥10"
        "（闭环 B 帧全体 passes_gate）"
    )
    L.append("- 均匀度门：闭环核心CV 相对开环降幅 ≥15%")
    L.append("- 任一档零饱和/几何越界/门禁失败即停后续档位并保留失败记录\n")

    L.append("## 1. 工作曝光选择（阶段0 依据）")
    exp = record.get("exposure", {}).get("selection") or {}  # 早停路径 selection 可能为 None
    L.append(f"- 规则：{exp.get('rule')}")
    L.append(f"- 推荐档：{exp.get('recommended_exposure_ms')}；选择：**{exp.get('chosen_ms')} ms**")
    L.append(f"- 依据：{exp.get('rationale')}")
    L.append(f"- 设备回读生效值：{record.get('exposure', {}).get('actual_ms')} ms"
             f"（后续全程不再改动曝光）")
    if exp.get("ladder_steps"):
        L.append("\n| 曝光(ms) | 生效(ms) | 峰值ADU | 在窗 | 饱和 | repeat_std |")
        L.append("|---|---|---|---|---|---|")
        for s in exp["ladder_steps"]:
            L.append(
                f"| {s.get('exposure_ms')} | {s.get('effective_exposure_ms')} | {s.get('peak_raw')} "
                f"| {s.get('within_recommended_window')} | {s.get('saturated')} "
                f"| {s.get('repeat_peak_std_raw')} |"
            )
    L.append("")

    L.append("## 2. 几何与 ROI")
    geo = record.get("geometry", {})
    L.append(f"- 阶段1 标定 record：`{record.get('stage1_record_path')}`")
    L.append(f"- ROI：{geo.get('roi_size')} @ center {geo.get('roi_center_xy')}（+1 级中心，沿用标定 record）")
    L.append(f"- 阶段0 新零级均值：{record.get('stage0_zero_order_mean')}；推得 +1 级 ≈ {geo.get('predicted_plus1_ccd')}")
    L.append(f"- 几何上限（512 ROI）：{geo.get('max_half_px')} px；零级间隙门禁 24 px\n")

    L.append("## 3. 逐档结果")
    L.append("| 半宽(px) | 开环CV | 闭环CV | CV降幅 | 闭环Pearson | 闭环SNR | 闭环EE | 闭环峰值 | 成形门 | 均匀度门 | 总体 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for t in record.get("tiers", []):
        cm = t.get("closed_mean", {})
        drop = t.get("cv_drop_ratio")
        L.append(
            f"| {t.get('half_w_px'):g} | {t.get('open_cv_mean')} | {t.get('closed_cv_mean')} "
            f"| {'{:.1%}'.format(drop) if drop is not None else 'N/A'} "
            f"| {cm.get('target_pearson_roi')} | {cm.get('roi_snr')} | {cm.get('ee_window')} "
            f"| {cm.get('peak')} | {t.get('shaping_gate')} | {t.get('uniformity_gate')} "
            f"| {'通过' if t.get('tier_pass') else '失败'} |"
        )
    L.append("")
    ps = record.get("pass_summary", {})
    L.append(f"- 已跑档位：{ps.get('tiers_run')}；全部通过：**{ps.get('all_tiers_passed')}**")
    if ps.get("stop_reason"):
        L.append(f"- **停点：{ps.get('stop_reason')}**")
    L.append("")

    L.append("## 4. 设备身份与释放")
    ident = record.get("identity", {})
    if ident.get("mode") == "dry-run":
        L.append("- 身份：dry-run 未读取设备")
    else:
        L.append(
            f"- 相机 {ident.get('camera_model')} / {ident.get('camera_serial')} / "
            f"{ident.get('bit_depth')}bit；SLM {ident.get('slm_serial')} / "
            f"drive_board {ident.get('slm_drive_board')}；身份门禁：{ident.get('passed')}"
        )
    rel = record.get("release_evidence", {})
    L.append(f"- 释放顺序：{rel.get('phase')}；锁路径 {rel.get('lock_path')}；释放后锁文件仍存在：{rel.get('lock_free_after')}")
    L.append(f"- bench.lock 哨兵文件已清除：{rel.get('bench_lock_sentinel_absent')}\n")

    if record.get("errors"):
        L.append("## 5. 错误")
        for e in record["errors"]:
            L.append(f"- {e}")
        L.append("")
    L.append("## 6. 未解决事项")
    L.append("- 本阶段仅验证方形单形状逐档；四形状/300s 保持段属阶段2，不在本脚本范围。")
    L.append("- 各档失败原因、几何余量与曝光裕度的跨台架推断见档位明细与 frames/ 帧。")
    L.append("")
    return "\n".join(L)


def _write_sha256sums(out: Path) -> Path:
    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            lines.append(f"{_sha256_file(p)}  {p.relative_to(out).as_posix()}")
    dst = out / "SHA256SUMS"
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst


def _new_record(args, out: Path) -> dict[str, Any]:
    return {
        "purpose": "离轴整形阶段1：方形单形状逐档验证（75→100→125→150 px，A-B-B-A，同一曝光，固定 0.08 ms）",
        "command": list(sys.argv),
        "execute": bool(args.execute),
        "dry_run": not bool(args.execute),
        "out_dir": str(out),
        "git_head": _git_head(),
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "timestamp_utc": _iso_full(),
        "timestamp_local": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "stage0_record_path": str(Path(args.stage0_record)),
        "stage0_script_sha256": _sha256_file(STAGE0_SCRIPT) if STAGE0_SCRIPT.exists() else None,
        "stage1_record_path": str(Path(args.stage1_record)),
        "stage0_zero_order_mean": None,
        "geometry": {},
        "exposure": {"selection": None, "actual_ms": None},
        "identity": {},
        "lock": {},
        "window": {},
        "alignment": {},
        "tiers": [],
        "frames": [],
        "pass_summary": {
            "tiers_run": 0,
            "all_tiers_passed": None,
            "first_failed_half_px": None,
            "stop_reason": None,
        },
        "release_evidence": None,
        "errors": [],
        "exit_code": None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="离轴整形阶段1：方形逐档验证（75→150 px，A-B-B-A，固定曝光）")
    ap.add_argument("--execute", action="store_true", help="打开设备实测（缺省为 dry-run 仿真）")
    ap.add_argument("--dry-run", action="store_true", help="离屏仿真自检（不触设备）")
    ap.add_argument("--out", type=Path, required=True, help="证据落盘目录（须不存在或为空）")
    ap.add_argument("--stage0-record", type=Path, default=STAGE0_DEFAULT, help="阶段0 record.json")
    ap.add_argument("--stage1-record", type=Path, default=STAGE1_DEFAULT, help="Stage1 标定 record.json")
    ap.add_argument("--exposure-ms", type=float, default=None, help="覆盖工作曝光(ms)，缺省自动选择")
    ap.add_argument("--half-widths", type=str, default="75,100,125,150", help="半宽档位(px,逗号分隔)")
    ap.add_argument("--slm-number", type=int, default=SLM_NUMBER, help="SLM 编号")
    ap.add_argument("--cam-type", type=str, default="daheng", help="相机类型")
    ap.add_argument("--cam-id", type=int, default=0, help="相机下标")
    ap.add_argument("--bit-depth", type=int, default=CAMERA_BIT_DEPTH, help="相机位深(回读不符即停)")
    ap.add_argument("--wait-until-idle", type=int, default=3600, help="等待台架锁空闲超时(s)")
    ap.add_argument("--post-acquire-delay-s", type=int, default=210, help="持锁后冷却(s)，须≥210")
    ap.add_argument("--settle-s", type=float, default=0.20, help="相位下发后稳定时间(s)")
    ap.add_argument("--discard-frames", type=int, default=1, help="每抓前丢弃帧数")
    ap.add_argument("--n-avg", type=int, default=1, help="闭环轮帧平均帧数")
    ap.add_argument("--solve-steps", type=int, default=24, help="开环求解步数")
    ap.add_argument("--refine-steps", type=int, default=12, help="闭环重求解步数（对齐 session.py 分支 C refine_steps=12）")
    ap.add_argument("--lr", type=float, default=0.35, help="Wirtinger 学习率")
    ap.add_argument("--max-rounds", type=int, default=MAX_CLOSED_LOOP_ROUNDS, help="闭环最大轮数")
    ap.add_argument("--seed", type=int, default=20261225, help="仿真随机种子")
    ap.add_argument("--device", type=str, default=None, help="torch 设备（缺省自动）")
    args = ap.parse_args(argv)
    _require(not (args.execute and args.dry_run), "不能同时指定 --execute 与 --dry-run")
    _require(args.post_acquire_delay_s >= 210, "--post-acquire-delay-s 须 ≥210（SLM 驱动板开关间隔保护）")
    halfs = [float(x) for x in args.half_widths.split(",") if x.strip()]
    _require(len(halfs) >= 1, "--half-widths 至少 1 档")
    args.half_widths = halfs
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _G_ARGS.settle_s = float(args.settle_s)
    _G_ARGS.discard_frames = int(args.discard_frames)
    _G_ARGS.n_avg = int(args.n_avg)
    dry = not bool(args.execute)
    _log(f"阶段1 方形逐档验证启动 mode={'dry-run(离线仿真)' if dry else 'execute(真机)'} out={args.out}")

    out = Path(args.out).resolve()
    record = _new_record(args, out)
    _require(
        bool(record.get("stage0_script_sha256"))
        and record["stage0_script_sha256"] == STAGE0_SCRIPT_SHA_EXPECTED,
        f"阶段0 脚本 sha256 与冻结值不符（实测 {record.get('stage0_script_sha256')}，"
        f"期望 {STAGE0_SCRIPT_SHA_EXPECTED}），停止。",
    )
    exit_code = 0
    out_owned = False  # 仅本进程创建的目录才写入证据（防覆盖旧目录/旧帧）
    try:
        if out.exists() and any(out.iterdir()):
            raise RuntimeError(f"证据目录已存在且非空，拒绝覆盖: {out}")
        out.mkdir(parents=True, exist_ok=True)
        out_owned = True
        (out / "frames").mkdir(exist_ok=True)
        (out / "phases").mkdir(exist_ok=True)
        jsonl = (out / "events.jsonl").open("w", encoding="utf-8")
        state: dict[str, Any] = {}
        try:
            stage0_path = Path(args.stage0_record)
            _require(stage0_path.exists(), f"阶段0 record 不存在: {stage0_path}")
            stage0_rec = json.loads(stage0_path.read_text(encoding="utf-8"))
            record["stage0_record_sha256"] = _sha256_file(stage0_path)
            _require(
                stage0_rec.get("pass_conditions", {}).get("all_pass") is True,
                "阶段0 未全部通过（all_pass!=true），拒绝进入阶段1",
            )
            cal_path = Path(args.stage1_record)
            _require(cal_path.exists(), f"Stage1 标定 record 不存在: {cal_path}")
            cal = Stage1Calibration.from_record_file(cal_path)
            record["stage1_record_sha256"] = _sha256_file(cal_path)

            zero_mean = stage0_rec.get("zero_order", {}).get("mean")
            record["stage0_zero_order_mean"] = list(zero_mean) if zero_mean else None
            # 由阶段0新零级推算 +1 级（记录选择依据；ROI 中心仍沿用标定 record）
            if zero_mean:
                dx_c = cal.roi_center[0] - int(cal.zero_xy_ccd[0])
                dy_c = cal.roi_center[1] - int(cal.zero_xy_ccd[1])
                record["geometry"]["predicted_plus1_ccd"] = [
                    _r(zero_mean[0] + dx_c, 3), _r(zero_mean[1] + dy_c, 3)
                ]
                record["geometry"]["roi_center_choice"] = (
                    "沿用 stage01 标定 record 的 +1 级中心 "
                    f"{list(cal.roi_center)}（推算 +1 级 {record['geometry']['predicted_plus1_ccd']} "
                    "距其 ~15 px，512 ROI 余量充足，靠载波对准 set_spot_shift 补偿残差）"
                )
            record["geometry"]["roi_size"] = list(cal.roi_size)
            record["geometry"]["roi_center_xy"] = list(cal.roi_center)
            record["geometry"]["max_half_px"] = _r(max_target_half_px(cal.roi_size), 3)

            # 曝光选择
            sel = select_work_exposure(stage0_rec, args.exposure_ms)
            record["exposure"]["selection"] = sel
            _log(f"工作曝光选择: {sel['chosen_ms']} ms（{sel['rationale']}）")

            # 求解器与台架
            shaper = OffAxisPhysicalShaper(
                cal, ctrl_grid=256, fft_size=512, device=args.device,
                patch_slm_px=None, psf_sigma_px=1.5,
            )
            if dry:
                from ao_shaping.tools.slm.ws_opmpc.bench import SimulatedWSOPMPCBench
                bench = SimulatedWSOPMPCBench(cal, seed=int(args.seed), device=args.device)
            else:
                from ao_shaping.tools.slm.ws_opmpc.bench import RealWSOPMPCBench
                bench = RealWSOPMPCBench(
                    cal,
                    slm_number=int(args.slm_number),
                    cam_id=int(args.cam_id),
                    wavelength_nm=SLM_WAVELENGTH_NM,
                    post_acquire_delay_s=int(args.post_acquire_delay_s),
                    lock_timeout_s=int(args.wait_until_idle),
                    roi_size=cal.roi_size,
                )
            state["bench"] = bench
            _execute_tiers(args, stage0_rec, cal, bench, shaper, record, out, jsonl, state)
        finally:
            jsonl.close()
            _close_bench(state, record)
    except Exception as exc:
        record["errors"].append(f"{type(exc).__name__}: {exc}")
        _log(f"异常终止: {exc}")
        exit_code = 2

    # 失败停点退出码：门禁失败/硬停（保留失败记录非零退出）→ 1；异常 → 2；全过 → 0
    if exit_code == 0 and record.get("pass_summary", {}).get("all_tiers_passed") is not True:
        exit_code = 1

    record["exit_code"] = exit_code
    if not out_owned:
        _log("证据目录非本进程创建，跳过证据落盘（防覆盖旧目录/旧帧）")
    else:
        try:
            config_obj = {
                "args": {
                    k: (v if not isinstance(v, Path) else str(v))
                    for k, v in vars(args).items()
                },
                "constants": {
                    "CAMERA_BIT_DEPTH": CAMERA_BIT_DEPTH,
                    "FULL_W": FULL_W, "FULL_H": FULL_H,
                    "SHAPE": SHAPE, "ABBA_FRAMES_PER_VARIANT": ABBA_FRAMES_PER_VARIANT,
                    "MAX_CLOSED_LOOP_ROUNDS": MAX_CLOSED_LOOP_ROUNDS,
                    "CITL_GAIN": CITL_GAIN, "CITL_SMOOTH_SIGMA": CITL_SMOOTH_SIGMA,
                    "PEARSON_GATE": PEARSON_GATE, "CV_GATE": CV_GATE,
                    "SNR_GATE": SNR_GATE, "EE_GATE": EE_GATE,
                    "CV_DROP_MIN": CV_DROP_MIN, "ZERO_ORDER_MARGIN_PX": ZERO_ORDER_MARGIN_PX,
                    "ADAM_BETA1": ADAM_BETA1, "ADAM_BETA2": ADAM_BETA2, "MIN_LR_RATIO": MIN_LR_RATIO,
                },
            }
            _atomic_json(out / "config.json", config_obj)
            _atomic_json(out / "record.json", record)
            (out / "run.log").write_text("\n".join(LOG_LINES) + "\n", encoding="utf-8")
            (out / "REPORT.md").write_text(_build_report(record, args), encoding="utf-8")
            _write_sha256sums(out)
        except Exception as exc:  # 证据落盘失败仍上报
            _log(f"证据落盘失败: {exc}")
            if out.exists():
                try:
                    _atomic_json(out / "record.json", record)
                except Exception:
                    pass

    summary = record.get("pass_summary", {})
    _log(
        f"阶段1 结束 exit_code={exit_code} 已跑档位={summary.get('tiers_run')} "
        f"全部通过={summary.get('all_tiers_passed')} 停点={summary.get('stop_reason')} "
        f"证据={out} 错误数={len(record.get('errors', []))}"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
