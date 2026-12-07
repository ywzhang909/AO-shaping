#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W1130 #247 方向判据（A/B/C）的离线判读器（只读归档帧，不碰设备）。

判据在采集前冻结于 ``docs/dev/hw_window_20261130_direction_freeze_prereg.md``
§2（A 六方向单门 2/2、B 十方向 α/β、C blaze2d 冻结门），本脚本只把该表的
简写翻译成可审计的数值判据，**不新增门、不按数据放松阈值**。

输入（三者均可独立缺省，缺哪项就把对应判据记 ``not_assessable``）：

* ``--r1`` / ``--r2``：六方向两遍采集目录（各含 ``frames/*.npy``）；
* ``--full``：15 图样全量采集目录（含 4 条 ``blaze2d_*``）。

输出只写 ``--out``：``direction_verdict.json`` 与 ``direction_verdict.md``；
输入目录只读，本脚本绝不向采集目录写任何文件。

判据来源与逐项数值：

* A：``docs/dev/hw_window_20261130_direction_freeze_prereg.md`` §2 A 行；
  参考角/夹角用 ``issue247_axis_map_solve_20261121.py:170`` 的
  ``angle_between``（已做 ±180° 环绕），``15.0°`` 写在 ``DEG_TOL_DEG``。
* B：同上 §2 B 行；列向角沿用 ``issue247_axis_map_solve_20261121.py:219``
  ``column_angles_deg`` 的约定（``angle_deg = atan2(dr, dc)``），夹角容差
  ``ANGLE_TOL_DEG = 2.0`` 照抄 ``FREEZE_RULES``（``:62-68``）。
* C：直接复用 ``solve`` 的纯函数（``fit_affine`` / ``affine_metrics`` /
  ``blaze2d_ids`` / ``PROBES`` / ``FREEZE_RULES``），不调用会写采集目录的
  ``main()``。

退出码：0 = 三个判据全部通过；1 = 任一判据 FAIL 或 ``not_assessable``；
2 = 已给出的输入目录不可读。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "hw-window-20261130-direction-verdict/v1"
SOLVER_PATH = ROOT / "scripts/slm/issue247_axis_map_solve_20261121.py"

# ---------------------------------------------------------------------------
# Pre-registered thresholds (verbatim; NOT CLI knobs)
# ---------------------------------------------------------------------------
#: 单条探针主级方向与其参考/标称方向的夹角上限（预注册 §2 A）。
DEG_TOL_DEG = 15.0
#: 两列夹角与 88.544° 的容差（solver ``FREEZE_RULES["axis_separation_tol_deg"]``）。
ANGLE_TOL_DEG = 2.0
#: 面板 x/y 两轴在 CCD 上的预注册夹角（solver ``FREEZE_RULES``）。
AXIS_SEPARATION_EXPECTED_DEG = 88.544
#: 主级位移 / 期望位移 的冻结窗口（预注册 §2 A，照抄冻结规则）。
PITCH_RATIO_RANGE: tuple[float, float] = (0.98, 1.05)
#: 周期 128 px 光栅的主级位移参考（px），取自 11-28 归档同窗 pitch：
#: ``data/debug/issue247_panel_20261128/analysis.json`` → pitch_mean_px=58.878
#: （8 帧 58.622–59.105），即本窗口 f·λ/(P·d) 的实测量。其它周期按
#: ``expected = PITCH_REF_PX_128 * 128 / period`` 换算（周期来自 PROBES 表，
#: 非实测）。tilt_y 因 1200 行面板被 clamp 到 120 px（见
#: ``issue247_geometry_capture_20261120.py:338-350``），故必须换算后再比。
PITCH_REF_PX_128 = 58.878

SIX_DIRECTION_IDS: tuple[str, ...] = (
    "grating_x_p128",
    "grating_y_p128",
    "tilt_x_plus",
    "tilt_x_minus",
    "tilt_y_plus",
    "tilt_y_minus",
)

#: 预注册参考角（度，``angle_deg = atan2(dr, dc)`` 约定；0°=+col，90°=+row）。
SIX_REFERENCE_DEG: dict[str, float] = {
    "grating_x_p128": 0.0,
    "grating_y_p128": 90.0,
    "tilt_x_plus": 0.0,
    "tilt_x_minus": 180.0,
    "tilt_y_plus": 90.0,
    "tilt_y_minus": 270.0,
}

#: A 判据的参考角口径。``prereg_col`` = 预注册 §2「参考角」原样（panel-x → 0°/+col），
#: 默认值，保证冻结判据可逐位复现；``p0b_row`` = 同一张表 P0-b 行要求的口径
#: （``axes_seen == ["row"]``，panel-x → CCD row），即把 ``PROBES`` 的
#: ``(k_row, k_col)`` 按 ``(dr, dc) ∝ (-k_col, +k_row)`` 读——面板 x 轴频率落
#: CCD row（沿 -row 一侧），面板 y 轴频率落 CCD col。
#: 符号取自无简并的 ``tilt_*`` 四探针（blazed 单级，落点确定）；``grating_*``
#: 的 ±1 级等亮、主级在哪一侧由数据决定，故只在 ``grating_axis_mode`` 下按轴判。
#: 两者口径相差 90°，2026-12-01 登记为预注册缺陷 #2（预注册 §11.3/§11.4）。
REFERENCE_CONVENTIONS: tuple[str, ...] = ("prereg_col", "p0b_row")


def reference_deg(pid: str, convention: str = "prereg_col") -> float:
    """某探针在给定口径下的参考角（度，``atan2(dr, dc)`` 约定）。"""
    if convention == "prereg_col":
        return SIX_REFERENCE_DEG[pid]
    if convention == "p0b_row":
        _, k_row, k_col = probe_table()[pid]
        return angle_mod_360(-k_col, k_row)
    raise ValueError(f"unknown reference convention: {convention!r}")


def is_grating(pid: str) -> bool:
    """``grating_*`` 是 0/π 二元光栅：±1 级等亮，主级落在哪一侧由数据决定。"""
    return probe_table()[pid][0] == "grating"


# ---------------------------------------------------------------------------
# reuse of the frozen solver (pure functions only)
# ---------------------------------------------------------------------------
def load_solver(path: Path = SOLVER_PATH) -> ModuleType:
    """Import ``issue247_axis_map_solve_20261121.py`` without running ``main()``."""
    spec = importlib.util.spec_from_file_location(
        "issue247_axis_map_solve_20261121_reuse", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load solver module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_SOLVER: ModuleType | None = None


def solver() -> ModuleType:
    global _SOLVER
    if _SOLVER is None:
        _SOLVER = load_solver()
    return _SOLVER


def probe_table() -> dict[str, tuple[str, float, float]]:
    """``PROBES`` as ``{id: (kind, k_row, k_col)}`` (panel cycles / panel-pixel)."""
    return {pid: (kind, kr, kc) for pid, kind, kr, kc in solver().PROBES}


def probe_period_px(pid: str) -> float:
    """Panel period (px) of a 1-D probe, from its PROBES spatial frequency."""
    _, kr, kc = probe_table()[pid]
    magnitude = math.hypot(kr, kc)
    if magnitude <= 0.0:
        raise ValueError(f"probe {pid!r} has no panel spatial frequency")
    return 1.0 / magnitude


def expected_pitch_px(period_px: float) -> float:
    """Expected principal-spot displacement for a panel period (px)."""
    return PITCH_REF_PX_128 * 128.0 / float(period_px)


# ---------------------------------------------------------------------------
# frame access (all reads; no writes)
# ---------------------------------------------------------------------------
def frames_dir(capture_dir: Path) -> Path:
    return Path(capture_dir) / "frames"


def has_frames(capture_dir: Path | None) -> bool:
    return capture_dir is not None and frames_dir(capture_dir).is_dir()


def frame_count(capture_dir: Path) -> int:
    return sum(1 for _ in frames_dir(capture_dir).glob("*.npy"))


def zero_order_px(capture_dir: Path) -> tuple[float, float] | None:
    """0 级参考：``flat`` 均值帧最亮的局部极大（子像素质心）。

    ``find_spots`` 已按峰值降序排序，0 级是平相位帧里最亮的斑。缺 ``flat``
    帧时返回 ``None``（判据随即 ``not_assessable``，不猜中心）。
    """
    try:
        flat = solver().load("flat", frames_dir(capture_dir))
    except FileNotFoundError:
        return None
    spots = solver().find_spots(flat)
    if not spots:
        return None
    return (float(spots[0]["row"]), float(spots[0]["col"]))


def principal_of(capture_dir: Path, pid: str, zero: tuple[float, float]) -> dict | None:
    """该 id 全部帧的均值帧 → ``principal()`` 主级斑（相对 0 级）。"""
    frame = solver().load(pid, frames_dir(capture_dir))
    return solver().principal(frame, zero)


# ---------------------------------------------------------------------------
# angle helpers (reuse solver; do not change its sign convention)
# ---------------------------------------------------------------------------
def reference_vector(deg: float) -> tuple[float, float]:
    """Unit vector in ``(dr, dc)`` whose ``angle_deg`` equals ``deg``."""
    rad = math.radians(deg)
    return (math.sin(rad), math.cos(rad))


def angle_gap_deg(measured: tuple[float, float], reference_deg: float) -> float:
    """Unsigned angle between a measured displacement and a reference angle."""
    return solver().angle_between(measured, reference_vector(reference_deg))


def angle_mod_360(dr: float, dc: float) -> float:
    return float(solver().angle_deg(dr, dc) % 360.0)


def signed_angle_diff_deg(measured: float, reference: float) -> float:
    """``measured - reference`` wrapped into (-180, 180]."""
    return (measured - reference + 180.0) % 360.0 - 180.0


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(float(value), digits)


# ---------------------------------------------------------------------------
# Criterion A: six-direction 2/2
# ---------------------------------------------------------------------------
def assess_six_round(
    capture_dir: Path,
    convention: str = "prereg_col",
    grating_axis: bool = False,
) -> dict:
    """One round: six probes, each angle + pitch ratio + locatability.

    ``convention``：参考角口径（见 ``REFERENCE_CONVENTIONS``）。
    ``grating_axis``：为 True 时，``grating_*`` 只按轴（mod 180°）判定，
    因其 ±1 级等亮、带符号角无意义（预注册缺陷 #2 的第二处，§11.3）。
    """
    zero = zero_order_px(capture_dir)
    entry: dict = {
        "reference_convention": convention,
        "grating_axis_mode": bool(grating_axis),
        "capture_dir": str(Path(capture_dir)),
        "n_frames": frame_count(capture_dir),
        "zero_order_px": None
        if zero is None
        else {"row": _round(zero[0]), "col": _round(zero[1])},
        "per_probe": [],
        "not_assessable": [],
        "passed": False,
    }
    if zero is None:
        entry["not_assessable"].append("no flat frames -> no 0th-order reference")
        entry["status"] = "not_assessable"
        for pid in SIX_DIRECTION_IDS:
            entry["per_probe"].append({"id": pid, "status": "not_assessable"})
        return entry

    lo, hi = PITCH_RATIO_RANGE
    all_ok = True
    for pid in SIX_DIRECTION_IDS:
        ref_deg = reference_deg(pid, convention)
        period = probe_period_px(pid)
        expected = expected_pitch_px(period)
        row: dict = {
            "id": pid,
            "reference_deg": ref_deg,
            "panel_period_px": _round(period),
            "expected_dist_px": _round(expected),
            "status": "ok",
        }
        try:
            spot = principal_of(capture_dir, pid, zero)
        except FileNotFoundError:
            row["status"] = "not_assessable"
            row["reason"] = "no frames for pattern"
            entry["not_assessable"].append(f"{pid}: no frames")
            all_ok = False
            entry["per_probe"].append(row)
            continue
        if spot is None:
            row["status"] = "not_assessable"
            row["reason"] = "principal order not locatable"
            entry["not_assessable"].append(f"{pid}: principal order not locatable")
            all_ok = False
            entry["per_probe"].append(row)
            continue

        measured = (float(spot["dr"]), float(spot["dc"]))
        gap = angle_gap_deg(measured, ref_deg)
        if grating_axis and is_grating(pid):
            gap = min(gap, 180.0 - gap)  # 轴判定：mod 180°
        ratio = float(spot["dist"]) / expected
        ratio_vs_128 = float(spot["dist"]) / PITCH_REF_PX_128
        passed = gap <= DEG_TOL_DEG and lo <= ratio <= hi
        row.update(
            {
                "dr": _round(spot["dr"]),
                "dc": _round(spot["dc"]),
                "dist_px": _round(spot["dist"]),
                "angle_deg": _round(angle_mod_360(*measured)),
                "angle_gap_deg": _round(gap),
                "axis_gap_deg": _round(min(gap, 180.0 - gap)),
                "angle_pass": bool(gap <= DEG_TOL_DEG),
                "pitch_ratio": _round(ratio),
                "pitch_ratio_pass": bool(lo <= ratio <= hi),
                "pitch_ratio_vs_128px_ref": _round(ratio_vs_128),
                "peak": _round(spot["peak"]),
                "pass": bool(passed),
            }
        )
        all_ok = all_ok and passed
        entry["per_probe"].append(row)

    entry["passed"] = bool(all_ok)
    entry["status"] = "pass" if all_ok else "fail"
    return entry


def six_direction_info_shift(r1: dict, r2: dict) -> list[dict]:
    """Information only: same-id principal shift between the two rounds."""
    by_id_r1 = {row["id"]: row for row in r1.get("per_probe", [])}
    by_id_r2 = {row["id"]: row for row in r2.get("per_probe", [])}
    rows: list[dict] = []
    for pid in SIX_DIRECTION_IDS:
        a, b = by_id_r1.get(pid, {}), by_id_r2.get(pid, {})
        if {"dr", "dc"} <= a.keys() and {"dr", "dc"} <= b.keys():
            dr = float(b["dr"]) - float(a["dr"])
            dc = float(b["dc"]) - float(a["dc"])
            rows.append(
                {
                    "id": pid,
                    "dr_r2_minus_r1": _round(dr),
                    "dc_r2_minus_r1": _round(dc),
                    "euclid_px": _round(math.hypot(dr, dc)),
                    "le_1_0_px": bool(math.hypot(dr, dc) <= 1.0),
                    "note": "G1 信息项：不进判据",
                }
            )
    return rows


def assess_six_direction(
    r1: Path | None,
    r2: Path | None,
    convention: str = "prereg_col",
    grating_axis: bool = False,
) -> dict:
    result: dict = {
        "name": "six_direction_2of2",
        "value": None,
        "status": "not_assessable",
        "not_assessable": [],
        "rounds": {},
        "same_id_shift_between_rounds": [],
    }
    rounds = {"r1": r1, "r2": r2}
    for label, capture in rounds.items():
        if capture is None:
            result["not_assessable"].append(f"{label}: capture not provided")
            continue
        if not has_frames(capture):
            result["not_assessable"].append(f"{label}: no frames directory")
            continue
        result["rounds"][label] = assess_six_round(
            capture, convention=convention, grating_axis=grating_axis
        )
        result["not_assessable"].extend(
            f"{label}: {reason}" for reason in result["rounds"][label]["not_assessable"]
        )
    if "r1" in result["rounds"] and "r2" in result["rounds"]:
        result["same_id_shift_between_rounds"] = six_direction_info_shift(
            result["rounds"]["r1"], result["rounds"]["r2"]
        )
    if "r1" in result["rounds"] and "r2" in result["rounds"]:
        passed = result["rounds"]["r1"]["passed"] and result["rounds"]["r2"]["passed"]
        result["value"] = bool(passed)
        result["status"] = "pass" if passed else "fail"
    return result


# ---------------------------------------------------------------------------
# Criterion B: ten-direction alpha/beta
# ---------------------------------------------------------------------------
def ten_probe_ids() -> tuple[str, ...]:
    return tuple(pid for pid, kind, _, _ in solver().PROBES if kind != "blaze2d")


def assess_ten_direction(full: Path | None) -> dict:
    result: dict = {
        "name": "ten_direction_alpha_beta",
        "value": None,
        "status": "not_assessable",
        "not_assessable": [],
        "per_probe": [],
    }
    if full is None:
        result["not_assessable"].append("full: capture not provided")
        return result
    if not has_frames(full):
        result["not_assessable"].append("full: no frames directory")
        return result
    zero = zero_order_px(full)
    result["capture_dir"] = str(Path(full))
    result["n_frames"] = frame_count(full)
    result["zero_order_px"] = (
        None if zero is None else {"row": _round(zero[0]), "col": _round(zero[1])}
    )
    if zero is None:
        result["not_assessable"].append("no flat frames -> no 0th-order reference")
        return result

    ids = ten_probe_ids()
    table = probe_table()
    vectors: dict[str, tuple[float, float]] = {}
    located_all = True
    for pid in ids:
        _, kr, kc = table[pid]
        nominal = angle_mod_360(kr, kc)
        row: dict = {"id": pid, "nominal_deg": _round(nominal), "status": "ok"}
        try:
            spot = principal_of(full, pid, zero)
        except FileNotFoundError:
            row["status"] = "not_assessable"
            row["reason"] = "no frames for pattern"
            result["not_assessable"].append(f"{pid}: no frames")
            located_all = False
            result["per_probe"].append(row)
            continue
        if spot is None:
            row["status"] = "not_assessable"
            row["reason"] = "principal order not locatable"
            result["not_assessable"].append(f"{pid}: principal order not locatable")
            located_all = False
            result["per_probe"].append(row)
            continue
        vector = (float(spot["dr"]), float(spot["dc"]))
        vectors[pid] = vector
        gap = angle_gap_deg(vector, nominal)
        row.update(
            {
                "dr": _round(vector[0]),
                "dc": _round(vector[1]),
                "dist_px": _round(spot["dist"]),
                "angle_deg": _round(angle_mod_360(*vector)),
                "angle_gap_deg": _round(gap),
                "within_15deg": bool(gap <= DEG_TOL_DEG),
            }
        )
        result["per_probe"].append(row)

    columns = {}
    for column, pid, ideal in (
        ("fy", "grating_y_p128", 90.0),
        ("fx", "grating_x_p128", 0.0),
    ):
        vector = vectors.get(pid)
        if vector is None:
            continue
        measured_angle = angle_mod_360(*vector)
        columns[column] = {
            "source_probe": pid,
            "vector": [_round(vector[0]), _round(vector[1])],
            "angle_deg": _round(measured_angle),
            "ideal_deg": ideal,
            "deviation_deg": _round(signed_angle_diff_deg(measured_angle, ideal)),
        }
    result["column_angles_deg"] = columns

    if "fy" not in columns or "fx" not in columns:
        result["not_assessable"].append(
            "column directions need grating_x_p128 and grating_y_p128"
        )
        return result

    separation = float(
        solver().angle_between(columns["fy"]["vector"], columns["fx"]["vector"])
    )
    deviation = separation - AXIS_SEPARATION_EXPECTED_DEG
    result["column_separation_deg"] = _round(separation)
    result["separation_minus_expected_deg"] = _round(deviation)
    result["angle_tol_deg"] = ANGLE_TOL_DEG
    result["separation_pass"] = bool(abs(deviation) <= ANGLE_TOL_DEG)
    passed = located_all and result["separation_pass"]
    result["value"] = bool(passed)
    result["status"] = "pass" if passed else "fail"
    return result


# ---------------------------------------------------------------------------
# Criterion C: blaze2d freeze gate (reuse pure solver functions)
# ---------------------------------------------------------------------------
def assess_blaze2d_frozen(full: Path | None) -> dict:
    result: dict = {
        "name": "blaze2d_frozen",
        "value": None,
        "status": "not_assessable",
        "not_assessable": [],
        "conditions": [],
        "per_point": [],
    }
    if full is None:
        result["not_assessable"].append("full: capture not provided")
        return result
    if not has_frames(full):
        result["not_assessable"].append("full: no frames directory")
        return result
    zero = zero_order_px(full)
    result["capture_dir"] = str(Path(full))
    result["zero_order_px"] = (
        None if zero is None else {"row": _round(zero[0]), "col": _round(zero[1])}
    )
    if zero is None:
        result["not_assessable"].append("no flat frames -> no 0th-order reference")
        return result

    table = probe_table()
    listed = solver().blaze2d_ids(Path(full))
    result["ids_listed"] = list(listed)
    points: list[tuple[float, float, float, float]] = []
    measured_ids: list[str] = []
    for pid in listed:
        if pid not in table or table[pid][0] != "blaze2d":
            result["not_assessable"].append(f"{pid}: unknown blaze2d id (ignored)")
            continue
        try:
            spot = principal_of(full, pid, zero)
        except FileNotFoundError:
            result["not_assessable"].append(f"{pid}: no frames")
            continue
        if spot is None:
            result["not_assessable"].append(f"{pid}: principal order not locatable")
            continue
        _, kr, kc = table[pid]
        points.append((float(kr), float(kc), float(spot["dr"]), float(spot["dc"])))
        measured_ids.append(pid)
    result["ids_used"] = measured_ids
    if len(points) < 4:
        result["not_assessable"].append(
            f"blaze2d freeze rule needs 4 points, got {len(points)}"
        )
        return result

    matrix, predicted, residual = solver().fit_affine(points)
    metrics = solver().affine_metrics(points, matrix, residual)
    rules = solver().FREEZE_RULES
    result["A_matrix"] = [[_round(v, 4) for v in row] for row in matrix.tolist()]
    result["singular_values"] = [_round(v, 4) for v in metrics["singular_values"]]
    result["condition_number"] = _round(metrics["condition_number"], 4)
    result["column_separation_deg"] = _round(metrics["column_separation_deg"])
    separation_dev = abs(
        float(metrics["column_separation_deg"])
        - float(rules["axis_separation_expected_deg"])
    )

    conditions = [
        {
            "name": "residual_rms_px",
            "observed": _round(metrics["residual_rms_px"]),
            "limit": float(rules["residual_rms_max_px"]),
            "comparison": "<=",
            "pass": bool(metrics["residual_rms_px"] <= rules["residual_rms_max_px"]),
        },
        {
            "name": "max_rel_err",
            "observed": _round(metrics["max_rel_err"], 5),
            "limit": float(rules["max_rel_err_max"]),
            "comparison": "<=",
            "pass": bool(metrics["max_rel_err"] <= rules["max_rel_err_max"]),
        },
        {
            "name": "axis_separation_deg",
            "observed": _round(metrics["column_separation_deg"]),
            "limit": (
                f"{rules['axis_separation_expected_deg']:.3f} "
                f"+- {rules['axis_separation_tol_deg']:.3f}"
            ),
            "comparison": "|delta| <=",
            "deviation": _round(separation_dev),
            "pass": bool(separation_dev <= rules["axis_separation_tol_deg"]),
        },
        {
            "name": "rank_guard",
            "observed": _round(metrics["rank_guard"], 5),
            "limit": float(rules["rank_guard_min"]),
            "comparison": ">=",
            "pass": bool(metrics["rank_guard"] >= rules["rank_guard_min"]),
        },
    ]
    result["conditions"] = conditions

    residuals = np.asarray(metrics["residual_norm_px"], dtype=np.float64)
    for i, pid in enumerate(measured_ids):
        fy, fx, dr, dc = points[i]
        result["per_point"].append(
            {
                "id": pid,
                "fy": _round(fy, 6),
                "fx": _round(fx, 6),
                "measured_dr": _round(dr),
                "measured_dc": _round(dc),
                "predicted_dr": _round(float(predicted[i][0])),
                "predicted_dc": _round(float(predicted[i][1])),
                "residual_px": _round(float(residuals[i])),
            }
        )

    passed = (
        all(condition["pass"] for condition in conditions)
        and not result["not_assessable"]
    )
    result["value"] = bool(passed)
    result["status"] = "pass" if passed else "fail"
    return result


# ---------------------------------------------------------------------------
# report rendering
# ---------------------------------------------------------------------------
def _json_clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(item) for item in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _verdict_text(value: Any) -> str:
    if value is True:
        return "PASS"
    if value is False:
        return "FAIL"
    return "not_assessable"


def render_markdown(report: dict) -> str:
    # 数据值可含裸 `|`（如 `|delta| <=`），转义是 test_markdown_table_rows_never_write_more_cells_than_declared 的前提。
    from scripts._common import escape_md_cell as cell

    lines: list[str] = [
        "# W1130 #247 方向判据判读（自动生成）",
        "",
        f"- schema：`{report['schema']}`",
        f"- 生成时间：`{report['generated_at_utc']}`",
        f"- 总判 `direction_freeze_pass`：**{_verdict_text(report['direction_freeze_pass'])}**",
        "",
        "## 判据版本",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| A 参考角口径 `reference_convention` | `{report['criteria_revision']['reference_convention']}` |",
        f"| `grating_*` 轴判定 `grating_axis_mode` | {report['criteria_revision']['grating_axis_mode']} |",
        f"| 是否预注册原判据 | {report['criteria_revision']['default_is_prereg']} |",
        "",
        "口径说明：`prereg_col` = 预注册 §2「参考角」原样（panel-x → 0°）；"
        "`p0b_row` = 同一表 P0-b 行口径（panel-x → CCD row，`(dr,dc) ∝ (+k_col,+k_row)`）。"
        "两者相差 90°，属预注册缺陷 #2（`docs/dev/hw_window_20261130_direction_freeze_prereg.md` §11.3），"
        "阈值、容差、参考位移均未改动。`grating_axis_mode=true` 时 `grating_*` 只按轴（"
        "mod 180°）判定，因其 ±1 级等亮、带符号角无意义。",
        "",
        "## 输入与阈值",
        "",
        "| 项 | 值 |",
        "|---|---|",
    ]
    for label, path in report["inputs"].items():
        lines.append(f"| {label} | `{path}` |" if path else f"| {label} | （缺省） |")
    lines += [
        "",
        "| 阈值 | 值 | 来源 |",
        "|---|---|---|",
        f"| 单探针夹角容差 `DEG_TOL_DEG` | {DEG_TOL_DEG:.1f}° | "
        "`docs/dev/hw_window_20261130_direction_freeze_prereg.md` §2 A 行 |",
        f"| 两列夹角容差 `ANGLE_TOL_DEG` | {ANGLE_TOL_DEG:.1f}° | "
        "`issue247_axis_map_solve_20261121.py:62-68` `FREEZE_RULES`；预注册 §2 B |",
        f"| 两轴期望夹角 | {AXIS_SEPARATION_EXPECTED_DEG:.3f}° | 同上 |",
        f"| pitch 比窗口 | [{PITCH_RATIO_RANGE[0]:.2f}, {PITCH_RATIO_RANGE[1]:.2f}] | "
        "预注册 §2 A（照抄冻结规则） |",
        f"| 参考位移 `PITCH_REF_PX_128` | {PITCH_REF_PX_128:.3f} px | "
        "`data/debug/issue247_panel_20261128/analysis.json`（pitch_mean_px，8 帧） |",
        f"| blaze2d 残差 RMS 上限 | {report['thresholds']['blaze2d_residual_rms_max_px']:.2f} px | "
        "`FREEZE_RULES['residual_rms_max_px']` |",
        "",
    ]

    six = report["six_direction_2of2"]
    lines += [
        "## 判据 A：六方向单门 2/2",
        "",
        f"- `six_direction_2of2` = **{_verdict_text(six['value'])}**",
        f"- r1 = {_verdict_text(six['rounds'].get('r1', {}).get('passed')) if six['rounds'].get('r1') else 'not_assessable'}"
        f"，r2 = {_verdict_text(six['rounds'].get('r2', {}).get('passed')) if six['rounds'].get('r2') else 'not_assessable'}",
        "",
    ]
    for label in ("r1", "r2"):
        round_data = six["rounds"].get(label)
        if not round_data:
            continue
        lines += [
            f"### {label}（`{round_data['capture_dir']}`，{round_data['n_frames']} 帧）",
            "",
        ]
        zero = round_data.get("zero_order_px")
        if zero:
            lines += [f"- 0 级参考：row={zero['row']}, col={zero['col']}", ""]
        lines += [
            "| id | 参考角 | 实测角 | 夹角 | 轴夹角* | dist px | 期望 px | pitch 比 | 判定 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for row in round_data["per_probe"]:
            if row.get("status") != "ok":
                lines.append(
                    f"| {row['id']} | - | - | - | - | - | - | - | {row['status']} |"
                )
                continue
            lines.append(
                f"| {row['id']} | {row['reference_deg']:.0f}° | {row['angle_deg']:.2f}° | "
                f"{row['angle_gap_deg']:.2f}° | {row['axis_gap_deg']:.2f}° | "
                f"{row['dist_px']:.2f} | "
                f"{row['expected_dist_px']:.2f} | {row['pitch_ratio']:.4f} | "
                f"{'PASS' if row['pass'] else 'FAIL'} |"
            )
        lines += [
            "",
            "\\* 轴夹角 = min(夹角, 180°−夹角)，不进判据"
            "（0/π 二元光栅的 ±1 级等亮，落点在哪一侧由数据决定）。"
            + (
                " 本轮 `grating_axis_mode=true`，`grating_*` 的判定用的是轴夹角。"
                if round_data.get("grating_axis_mode")
                else ""
            ),
        ]
        lines.append("")

    if six["same_id_shift_between_rounds"]:
        lines += [
            "### 信息项：同 id 两遍主级位移差（G1，不进判据）",
            "",
            "| id | Δdr | Δdc | 欧氏 px | ≤1.0 px |",
            "|---|---|---|---|---|",
        ]
        for row in six["same_id_shift_between_rounds"]:
            lines.append(
                f"| {row['id']} | {row['dr_r2_minus_r1']:+.3f} | {row['dc_r2_minus_r1']:+.3f} | "
                f"{row['euclid_px']:.3f} | {'是' if row['le_1_0_px'] else '否'} |"
            )
        lines.append("")

    ten = report["ten_direction_alpha_beta"]
    lines += [
        "## 判据 B：十方向 α/β",
        "",
        f"- `ten_direction_alpha_beta` = **{_verdict_text(ten['value'])}**",
    ]
    if ten.get("column_separation_deg") is not None:
        lines += [
            f"- 两列夹角 = {ten['column_separation_deg']:.3f}°"
            f"（与 {AXIS_SEPARATION_EXPECTED_DEG:.3f}° 差 "
            f"{ten['separation_minus_expected_deg']:+.3f}°，容差 ±{ANGLE_TOL_DEG:.1f}°）",
        ]
    lines.append("")
    if ten.get("column_angles_deg"):
        lines += [
            "| 列 | 来源探针 | 实测角 | 理想角 | 偏差 |",
            "|---|---|---|---|---|",
        ]
        for name, column in ten["column_angles_deg"].items():
            lines.append(
                f"| {name} | {column['source_probe']} | {column['angle_deg']:.3f}° | "
                f"{column['ideal_deg']:.1f}° | {column['deviation_deg']:+.3f}° |"
            )
        lines.append("")
    if ten["per_probe"]:
        lines += [
            "### 信息项：十条探针逐条方向（±15° 为信息项）",
            "",
            "| id | 标称角 | 实测角 | 夹角 | 15° 内 |",
            "|---|---|---|---|---|",
        ]
        for row in ten["per_probe"]:
            if row.get("status") != "ok":
                lines.append(f"| {row['id']} | - | - | - | {row['status']} |")
                continue
            lines.append(
                f"| {row['id']} | {row['nominal_deg']:.0f}° | {row['angle_deg']:.2f}° | "
                f"{row['angle_gap_deg']:.2f}° | {'是' if row['within_15deg'] else '否'} |"
            )
        lines.append("")

    blaze = report["blaze2d_frozen"]
    lines += [
        "## 判据 C：blaze2d 冻结门",
        "",
        f"- `blaze2d_frozen` = **{_verdict_text(blaze['value'])}**",
        "",
    ]
    if blaze.get("A_matrix"):
        a = blaze["A_matrix"]
        lines += [
            "```",
            f"A = [[{a[0][0]:+10.3f}, {a[0][1]:+10.3f}],   # dr per (fy, fx)",
            f"     [{a[1][0]:+10.3f}, {a[1][1]:+10.3f}]]   # dc per (fy, fx)",
            "```",
            "",
        ]
    if blaze["conditions"]:
        lines += [
            "| 条件 | 观测 | 限值 | 判定 |",
            "|---|---|---|---|",
        ]
        for condition in blaze["conditions"]:
            limit = condition["limit"]
            limit_text = f"{limit:.4f}" if isinstance(limit, float) else str(limit)
            observed = condition["observed"]
            observed_text = (
                f"{observed:.4f}" if isinstance(observed, float) else str(observed)
            )
            comparison_text = f"{condition['comparison']} {limit_text}"
            lines.append(
                f"| {cell(condition['name'])} | {cell(observed_text)} | "
                f"{cell(comparison_text)} | "
                f"{'PASS' if condition['pass'] else 'FAIL'} |"
            )
        lines.append("")
    if blaze["per_point"]:
        lines += [
            "### blaze2d 逐点残差",
            "",
            "| id | 实测 (dr, dc) | 预测 (dr, dc) | 残差 px |",
            "|---|---|---|---|",
        ]
        for row in blaze["per_point"]:
            lines.append(
                f"| {row['id']} | ({row['measured_dr']:+.2f}, {row['measured_dc']:+.2f}) | "
                f"({row['predicted_dr']:+.2f}, {row['predicted_dc']:+.2f}) | "
                f"{row['residual_px']:.3f} |"
            )
        lines.append("")

    lines += ["## 数据边界与 not_assessable", ""]
    if report["not_assessable"]:
        for item in report["not_assessable"]:
            lines.append(f"- {item}")
    else:
        lines.append("- 无（三个判据均已评估）")
    lines += [
        "",
        "### 口径说明（判读前必读）",
        "",
        "1. 参考位移按各探针自身的面板周期换算："
        f"`expected = {PITCH_REF_PX_128:.3f} * 128 / period`；"
        "tilt_y 在 1200 行面板被 clamp 到 120 px"
        "（`issue247_geometry_capture_20261120.py:338-350`），故其期望位移为 "
        f"{expected_pitch_px(120.0):.3f} px。表内同时记录按 128 px 参考的未换算比值"
        "`pitch_ratio_vs_128px_ref`，供审计。",
        "2. `grating_x/y` 是 0/π 二元光栅，±1 级理论上等亮；`principal()` 取较亮的一级，"
        "故其落点在哪一侧由数据决定。预注册参考角（0°/90°）按原文执行，若实测落点相反，"
        "A 记 FAIL，这是判据本身的性质，不在此处放宽。",
        "3. 本判读器不写任何采集目录，不做自动 accept，不改写 issue 状态。",
        "",
        "---",
        "",
        "Generated by `scripts/slm/hw_window_20261130_direction_verdict.py`.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_report(
    r1: Path | None,
    r2: Path | None,
    full: Path | None,
    convention: str = "prereg_col",
    grating_axis: bool = False,
) -> dict:
    six = assess_six_direction(
        r1, r2, convention=convention, grating_axis=grating_axis
    )
    ten = assess_ten_direction(full)
    blaze = assess_blaze2d_frozen(full)

    not_assessable: list[str] = []
    for criterion in (six, ten, blaze):
        not_assessable.extend(
            f"{criterion['name']}: {reason}" for reason in criterion["not_assessable"]
        )

    values = [six["value"], ten["value"], blaze["value"]]
    freeze_pass = all(value is True for value in values)
    return {
        "schema": SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "criteria_revision": {
            "reference_convention": convention,
            "grating_axis_mode": bool(grating_axis),
            "default_is_prereg": convention == "prereg_col" and not grating_axis,
        },
        "inputs": {
            "r1": None if r1 is None else str(Path(r1)),
            "r2": None if r2 is None else str(Path(r2)),
            "full": None if full is None else str(Path(full)),
        },
        "thresholds": {
            "deg_tol_deg": DEG_TOL_DEG,
            "angle_tol_deg": ANGLE_TOL_DEG,
            "axis_separation_expected_deg": AXIS_SEPARATION_EXPECTED_DEG,
            "pitch_ratio_range": list(PITCH_RATIO_RANGE),
            "pitch_ref_px_128": PITCH_REF_PX_128,
            "blaze2d_residual_rms_max_px": float(
                solver().FREEZE_RULES["residual_rms_max_px"]
            ),
            "blaze2d_max_rel_err_max": float(solver().FREEZE_RULES["max_rel_err_max"]),
            "blaze2d_rank_guard_min": float(solver().FREEZE_RULES["rank_guard_min"]),
        },
        "six_direction_2of2": six,
        "ten_direction_alpha_beta": ten,
        "blaze2d_frozen": blaze,
        "direction_freeze_pass": bool(freeze_pass),
        "not_assessable": not_assessable,
    }


def _unreadable_inputs(paths: dict[str, Path | None]) -> list[str]:
    bad: list[str] = []
    for label, path in paths.items():
        if path is None:
            continue
        if not Path(path).is_dir():
            bad.append(f"{label}: directory not found: {path}")
        elif not frames_dir(Path(path)).is_dir():
            bad.append(f"{label}: no frames directory: {frames_dir(Path(path))}")
    return bad


def _with_provenance(text: str, md_path: Path) -> str:
    """按 ``report/AGENTS.md`` 给报告正文补溯源块（登记缺失时原样返回）。

    ``--out`` 在仓库外（合成测试）时 ``key`` 不入 registry，``insert_header``
    原样返回，不产生副作用。
    """
    repo_root = Path(__file__).resolve().parents[2]
    try:
        key = Path(md_path).resolve().relative_to(repo_root).as_posix()
    except ValueError:
        return text
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from scripts._common.provenance import insert_header
    except Exception as exc:  # pragma: no cover - 缺 registry 时不阻断判读
        logger.warning(f"provenance 渲染跳过：{exc}")
        return text
    try:
        return insert_header(text, key)
    except Exception as exc:  # pragma: no cover - 同上
        logger.warning(f"provenance 渲染失败：{exc}")
        return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="W1130 #247 方向判据 A/B/C 离线判读（只读帧，只写 --out）。"
    )
    parser.add_argument("--r1", type=Path, default=None, help="六方向第 1 遍采集目录")
    parser.add_argument("--r2", type=Path, default=None, help="六方向第 2 遍采集目录")
    parser.add_argument("--full", type=Path, default=None, help="15 图样全量采集目录")
    parser.add_argument(
        "--out", type=Path, required=True, help="输出目录（唯一可写位置）"
    )
    parser.add_argument(
        "--convention",
        choices=REFERENCE_CONVENTIONS,
        default="prereg_col",
        help="A 参考角口径；默认 prereg_col 复现原冻结判读，p0b_row 为缺陷 #2 修正口径",
    )
    parser.add_argument(
        "--grating-axis",
        action="store_true",
        help="grating_* 按轴（mod 180°）判定（缺陷 #2 修正，需签字后使用）",
    )
    args = parser.parse_args(argv)

    bad = _unreadable_inputs({"r1": args.r1, "r2": args.r2, "full": args.full})
    if bad:
        for reason in bad:
            logger.error(reason)
        return 2

    report = build_report(
        args.r1,
        args.r2,
        args.full,
        convention=args.convention,
        grating_axis=args.grating_axis,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "direction_verdict.json"
    md_path = out / "direction_verdict.md"
    json_path.write_text(
        json.dumps(_json_clean(report), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    md_path.write_text(
        _with_provenance(render_markdown(report), md_path), encoding="utf-8", newline="\n"
    )

    six, ten, blaze = (
        report["six_direction_2of2"],
        report["ten_direction_alpha_beta"],
        report["blaze2d_frozen"],
    )
    print(
        "direction_freeze_pass={} A={} B={} C={} not_assessable={} out={}".format(
            str(report["direction_freeze_pass"]).lower(),
            _verdict_text(six["value"]),
            _verdict_text(ten["value"]),
            _verdict_text(blaze["value"]),
            len(report["not_assessable"]),
            out,
        )
    )
    return 0 if report["direction_freeze_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
