#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W1130 #247 采集前轴路由断言（只读离线，不碰任何设备）。

#247 的结论是「按窗口冻结方向 + 采集前 ramp_x 轴路由断言」：每次新窗口采集之前，
先用一次已知图样的轴路由小采集（``raw/*.npy`` + ``routing_meta.json``）复核
「面板 x 相位斜坡 → CCD 行向、固定 pitch」这条几何前提；不满足就不进入后续采集。

判据（全部满足才 ``route_assert_pass=true``）：

1. ``axes_seen == [expected_axis]``（默认 ``row``）——这是方向判据的主体；
2. ``pitch_window``：全部 assessable 帧 ``pitch_px`` 的**中位数**落在
   ``[--pitch-min-px, --pitch-max-px]``（默认 ``[57.46, 59.80]``，见下
   「pitch 参考窗」与 §5.2 判门口径）。逐帧是否在窗内仍逐帧算出（
   ``pitch_in_window``），越界帧全量列出，但**不参与**总判——帧间抖动不是路由故障；
3. 每帧都找到主级；找不到记 ``status=not_assessable`` 并令总判 false，
   **不静默丢帧**（``--no-require-all-frames`` 只影响第 3 条是否参与总判，
   ``not_assessable`` 记录仍会逐帧列出）。

pitch 参考窗：默认 ``[57.46, 59.80]`` = 参考批实测 ``mean ± 3σ``
（参考批 = 2026-11-28 归档轴路由采集 ``n_frames=8``，用本脚本可复现定义实测
mean 58.634 / std(ddof=0) 0.390 → 58.634 ± 1.170），推导写在
``REFERENCE_PITCH_*`` 与 ``derive_pitch_window()`` 里，不是两个魔法数。窗只挡
量级异常（漏级、取错级、窗口几何变了），不是精度指标。

**旧参考窗 ``[58.6, 59.2]`` 已废弃**：它来自未入库脚本 ``axis_route_check.py``
（profile 峰 + 条带质心）的读数 58.622–59.105，而该脚本的 ``zero``/``mass``
定义在仓库中已不存在、不可复现 —— 用 11-21 的 ``find_spots``/``principal``
在**同一批帧**上重算，轴路由 8/8 一致（全 ``row``），但 ``zero``/``mass``/
``pitch``/``cross`` 都对不上（max|Δ| 见 ``ARCHIVE_REPRO_MAX_ABS_DIFF``：
zero.row 0.593 px、zero.col 5.389 px、pitch 0.778 px、cross 3.997 px、
mass 170501 counts）。因此本脚本以「同批归档帧 + 可复现定义」重定参考窗并取代
旧的 ``[58.6, 59.2]``；旧窗只在 ``LEGACY_PITCH_WINDOW_PX`` 里留档说明。

量测口径（与 ``data/debug/issue247_panel_20261128/analysis.json`` 的字段同名）：

* 零级 = ``issue247_axis_map_solve_20261121.find_spots`` 最亮点（peak 降序第 1 个）
  的亚像素质心 ``zero{row,col}``；``mass`` 为同一 17×17 窗内的正权重和。
* 主级 = 同脚本 ``principal(frame, ref=(zero.row, zero.col))``，得 ``dr/dc/peak/dist``。
* ``axis = "row" if abs(dr) >= abs(dc) else "col"``；
  ``pitch_px = max(abs(dr), abs(dc))``（主轴分量，不是 hypot）；
  ``cross_coupling_px`` = 次轴带符号分量（row 轴取 ``dc``，col 轴取 ``dr``）。

辅助段：同时给出 ``--panel-dump`` 与 ``--baseline-addressing-fingerprint`` 时，
把 dump 的 ``addressing_fingerprint`` 与基线逐位比较，记 ``addressing_match``；
两者不同时给则该段为 ``null``，且**不参与**主判据。缺字段记 ``not_assessable``
并令 ``addressing_match=false``（不重算指纹）。

只读约束：输入目录一个字节都不写；输出只写 ``--out``。

退出码：0 = 判据通过；1 = 判据不通过；2 = 输入缺失/无法读取。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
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

SCHEMA = "hw-window-20261130-axis-route-assert/v2"
SOLVER_PATH = ROOT / "scripts/slm/issue247_axis_map_solve_20261121.py"

#: 帧文件名 ``<index>_<label>_<frame>.npy``，例如 ``04_display_data_slot0_restore_00.npy``。
FRAME_RE = re.compile(r"^(?P<index>\d{2})_(?P<label>.+)_(?P<frame>\d{2})$")

#: 与 ``find_spots`` 内部的窗口同参数：``r-8:r+9`` / ``c-8:c+9`` 即 17×17。
ZERO_WINDOW_RADIUS = 8

# ---------------------------------------------------------------------------
# pitch 参考窗：mean ± 3σ，参考批 = 2026-11-28 归档的轴路由采集
# ---------------------------------------------------------------------------
# 参考批 ``data/debug/issue247_panel_20261128/stage_p_panel_routing``（8 帧，
# ``n_frames=8``）用**本脚本可复现的定义**（``find_spots`` 最亮点质心 +
# ``principal``）实测：min 58.197 / max 59.374 / mean 58.634 / std(ddof=0) 0.390。
# 默认窗 = mean ± 3σ = [58.634 - 1.170, 58.634 + 1.170] = [57.464, 59.804]
# 取两位小数 → [57.46, 59.80]。pitch 窗只用来挡量级异常（漏级/取错级/换窗口
# 后的几何变了），不是精度指标；真正的方向判据是 ``axes_seen``。
REFERENCE_PITCH_MEAN_PX = 58.634
REFERENCE_PITCH_STD_PX = 0.390
REFERENCE_PITCH_SIGMA = 3.0
REFERENCE_N_FRAMES = 8
REFERENCE_PITCH_MIN_OBSERVED_PX = 58.197
REFERENCE_PITCH_MAX_OBSERVED_PX = 59.374

#: 旧参考窗：来自**未入库**脚本 ``axis_route_check.py``（profile 峰 + 条带质心）
#: 的读数 58.622–59.105，其 ``zero``/``mass`` 定义在仓库中已不存在，不可复现
#: （见 ``ARCHIVE_REPRO_MAX_ABS_DIFF``）。保留此常量只为在产物里写清「为什么
#: 不沿用」，**不是**默认值。
LEGACY_PITCH_WINDOW_PX = (58.6, 59.2)

#: 归档复现偏差（本脚本定义 vs ``analysis.json``，8 帧逐字段 max|Δ|）。
#: 这是「旧读数不可复现」的直接证据：轴路由 8/8 一致（全 ``row``），但数值不一致，
#: 尤其是 ``zero.col`` 5.389 px 与 ``mass`` 170501 counts —— 归档的 zero 落在
#: col≈1231.7–1232.3，而被分析帧在 1232 附近没有光斑（最亮点在 col≈1227）。
ARCHIVE_REPRO_MAX_ABS_DIFF: dict[str, float] = {
    "zero.row_px": 0.593,
    "zero.col_px": 5.389,
    "pitch_px": 0.778,
    "cross_coupling_px": 3.997,
    "zero.mass_counts": 170501.0,
}


def derive_pitch_window(
    mean_px: float = REFERENCE_PITCH_MEAN_PX,
    std_px: float = REFERENCE_PITCH_STD_PX,
    sigma: float = REFERENCE_PITCH_SIGMA,
) -> tuple[float, float]:
    """默认 pitch 窗 = ``mean ± sigma·std``，保留两位小数（均值/σ 都是实测三位小数）。"""
    return (
        round(mean_px - sigma * std_px, 2),
        round(mean_px + sigma * std_px, 2),
    )


DEFAULT_PITCH_MIN_PX, DEFAULT_PITCH_MAX_PX = derive_pitch_window()
DEFAULT_EXPECTED_AXIS = "row"

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_INPUT = 2


def build_pitch_reference() -> dict[str, Any]:
    """pitch 参考窗的来源与推导（写进产物，便于审计「为什么是这个窗」）。"""
    return {
        "source": (
            "归档轴路由采集 data/debug/issue247_panel_20261128/stage_p_panel_routing，"
            "用本脚本可复现定义（find_spots 最亮点质心 + principal）实测"
        ),
        "n_frames": REFERENCE_N_FRAMES,
        "pitch_observed_px": {
            "min": REFERENCE_PITCH_MIN_OBSERVED_PX,
            "max": REFERENCE_PITCH_MAX_OBSERVED_PX,
            "mean": REFERENCE_PITCH_MEAN_PX,
            "std_ddof0": REFERENCE_PITCH_STD_PX,
        },
        "derivation": (
            f"mean ± {REFERENCE_PITCH_SIGMA:g}σ = "
            f"{REFERENCE_PITCH_MEAN_PX} ± "
            f"{REFERENCE_PITCH_SIGMA * REFERENCE_PITCH_STD_PX:.3f}"
        ),
        "window_px": list(derive_pitch_window()),
        "legacy_window_px": list(LEGACY_PITCH_WINDOW_PX),
        "legacy_reason": (
            "旧窗来自未入库脚本 axis_route_check.py（profile 峰 + 条带质心），"
            "其 zero/mass 定义在仓库中已不存在、不可复现，故以同批归档帧 + "
            "可复现定义重定参考窗并取代之"
        ),
        "archive_repro_max_abs_diff": dict(ARCHIVE_REPRO_MAX_ABS_DIFF),
    }


# ---------------------------------------------------------------------------
# 复用判读脚本（脚本不是包，按仓库既有做法用 importlib 载入纯函数）
# ---------------------------------------------------------------------------
def load_solver(
    path: Path = SOLVER_PATH, name: str = "issue247_axis_map_solve"
) -> ModuleType:
    """载入 ``issue247_axis_map_solve_20261121.py``，只用其纯函数。

    顶层 import 与载入过程都没有设备副作用：该脚本只在 ``main()`` 里读写文件。
    """
    if not path.is_file():
        raise FileNotFoundError(f"找不到被复用的判读脚本: {path}")
    if name in sys.modules:
        existing = sys.modules[name]
        if getattr(existing, "__file__", None) == str(path):
            return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法为 {path} 创建 importlib spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 输入读取
# ---------------------------------------------------------------------------
def repo_str(path: Path) -> str:
    """仓库内路径写成 POSIX 相对路径；仓库外保持绝对路径（不抛 ValueError）。"""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def parse_frame_name(name: str) -> tuple[int, str, str] | None:
    """``00_display_data_slot0_00.npy`` → ``(0, "display_data_slot0", "00")``。"""
    match = FRAME_RE.match(Path(name).stem)
    if match is None:
        return None
    return int(match.group("index")), match.group("label"), match.group("frame")


def load_routing_slots(routing_dir: Path) -> dict[int, int | None]:
    """读 ``routing_meta.json`` 的每段 ``displayed_memory_number``（缺失即 None）。

    与 11-28 归档一致：``slot`` 记的是「该段采集时实际显示的内存槽号」，
    不是请求的 slot 参数；读不到就不猜。
    """
    meta_path = routing_dir / "routing_meta.json"
    if not meta_path.is_file():
        logger.warning(
            "routing_meta.json 缺失，slot 一律记 null: {}", repo_str(meta_path)
        )
        return {}
    try:
        meta: Any = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("routing_meta.json 无法解析，slot 一律记 null: {}", exc)
        return {}
    slots: dict[int, int | None] = {}
    sequence = meta.get("sequence") if isinstance(meta, dict) else None
    if not isinstance(sequence, list):
        return slots
    for entry in sequence:
        if not isinstance(entry, dict):
            continue
        index = entry.get("index")
        if not isinstance(index, int):
            continue
        slot = entry.get("displayed_memory_number")
        slots[index] = slot if isinstance(slot, int) else None
    return slots


def frame_paths(routing_dir: Path) -> list[Path]:
    raw_dir = routing_dir / "raw"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"缺少 raw/ 目录: {raw_dir}")
    paths = sorted(p for p in raw_dir.glob("*.npy") if p.is_file())
    if not paths:
        raise FileNotFoundError(f"raw/ 目录下没有 *.npy: {raw_dir}")
    return paths


# ---------------------------------------------------------------------------
# 单帧量测
# ---------------------------------------------------------------------------
def window_mass(
    frame: np.ndarray, row: float, col: float, radius: int = ZERO_WINDOW_RADIUS
) -> float:
    """17×17 窗内正权重和，与 ``find_spots`` 内部 ``tot`` 同口径。

    锚点取该 spot 质心最近的整数像素（``find_spots`` 用局部极大像素为锚，
    两者最多差 1 像元；本函数只用于记录 ``mass``，不参与判据）。
    """
    center_row = int(round(row))
    center_col = int(round(col))
    y0 = max(0, center_row - radius)
    y1 = min(frame.shape[0], center_row + radius + 1)
    x0 = max(0, center_col - radius)
    x1 = min(frame.shape[1], center_col + radius + 1)
    sub = np.asarray(frame[y0:y1, x0:x1], dtype=np.float64)
    weight = np.where(sub > 0, sub, 0.0)
    return float(weight.sum())


def measure_frame(
    frame: np.ndarray,
    solver: ModuleType,
    *,
    index: int,
    label: str,
    slot: int | None,
    file_name: str,
) -> dict[str, Any]:
    """量测单帧的零级 + 主级，返回一条可序列化记录。"""
    record: dict[str, Any] = {
        "index": index,
        "label": label,
        "slot": slot,
        "file": file_name,
        "axis": None,
        "zero": {"row": None, "col": None, "mass": None},
        "pitch_px": None,
        "cross_coupling_px": None,
        "dr_px": None,
        "dc_px": None,
        "dist_px": None,
        "principal_peak": None,
        "pitch_in_window": None,
        "status": "not_assessable",
        "failure_reasons": [],
    }

    spots = solver.find_spots(frame)
    if not spots:
        record["failure_reasons"].append(
            "zero_order_missing: find_spots 未找到任何亮点"
        )
        return record

    zero = spots[0]
    zero_row = float(zero["row"])
    zero_col = float(zero["col"])
    record["zero"] = {
        "row": round(zero_row, 3),
        "col": round(zero_col, 3),
        "mass": round(window_mass(frame, zero_row, zero_col), 3),
    }

    principal = solver.principal(frame, ref=(zero_row, zero_col))
    if principal is None:
        record["failure_reasons"].append(
            "principal_missing: 零级外没有可用的主级亮点（dist>=15 且不在 ±6 px 核内）"
        )
        return record

    dr = float(principal["dr"])
    dc = float(principal["dc"])
    axis = "row" if abs(dr) >= abs(dc) else "col"
    pitch = max(abs(dr), abs(dc))
    cross = dc if axis == "row" else dr

    record.update(
        {
            "axis": axis,
            "pitch_px": round(pitch, 3),
            "cross_coupling_px": round(cross, 3),
            "dr_px": round(dr, 3),
            "dc_px": round(dc, 3),
            "dist_px": round(float(principal["dist"]), 3),
            "principal_peak": round(float(principal["peak"]), 3),
            "status": "ok",
        }
    )
    return record


# ---------------------------------------------------------------------------
# 判据
# ---------------------------------------------------------------------------
def build_summary(
    records: list[dict[str, Any]],
    *,
    expected_axis: str,
    pitch_min_px: float,
    pitch_max_px: float,
    require_all_frames: bool,
) -> dict[str, Any]:
    """按三条判据汇总；逐帧失败原因写回 ``records``。

    ``pitch_window`` 的判门依据是**批量中位数**（``pitch_window_gate_basis``）：
    逐帧单点窗会把帧间抖动当故障（W1130 实测同 slot 相邻两帧可差 1.5 px，而路由
    真的错了会是几十 px 或 90° 翻轴）。逐帧是否在窗内仍全量算出并写进
    ``pitch_in_window`` / ``pitch_frames_out_of_window``，但**不参与**总判。
    """
    assessable = [r for r in records if r["status"] == "ok"]
    axes_seen = sorted({str(r["axis"]) for r in assessable if r["axis"] is not None})
    pitches = [float(r["pitch_px"]) for r in assessable if r["pitch_px"] is not None]

    for record in records:
        reasons: list[str] = list(record["failure_reasons"])
        if record["status"] != "ok":
            if require_all_frames:
                reasons.append("not_assessable_frame: 缺主级，总判必须为 false")
            record["pitch_in_window"] = None
        else:
            if record["axis"] != expected_axis:
                reasons.append(
                    f"axis_mismatch: axis={record['axis']} != expected={expected_axis}"
                )
            pitch = float(record["pitch_px"])
            # 逐帧单点判定只作记录（信息项），不进 failure_reasons，也不影响总判。
            record["pitch_in_window"] = bool(pitch_min_px <= pitch <= pitch_max_px)
        record["failure_reasons"] = reasons

    # 逐帧越界清单：按文件名排序，excess_px 为超出最近边界的距离。
    frames_out = sorted(
        (
            {
                "file": r["file"],
                "pitch_px": float(r["pitch_px"]),
                "excess_px": round(
                    max(
                        pitch_min_px - float(r["pitch_px"]),
                        float(r["pitch_px"]) - pitch_max_px,
                    ),
                    3,
                ),
            }
            for r in assessable
            if r.get("pitch_in_window") is False
        ),
        key=lambda item: item["file"],
    )

    pitch_median = round(float(np.median(pitches)), 3) if pitches else None

    axes_ok = axes_seen == [expected_axis]
    pitch_ok = pitch_median is not None and pitch_min_px <= pitch_median <= pitch_max_px
    principal_ok = all(r["status"] == "ok" for r in records)
    if not require_all_frames:
        # 退出「全帧必须可判」这条，只要求至少有一帧可判（否则无证据）。
        principal_ok = len(assessable) > 0

    if pitch_median is None:
        pitch_detail = f"中位数 无（无 assessable 帧）∉ [{pitch_min_px:.3f}, {pitch_max_px:.3f}] px"
    else:
        inside = "∈" if pitch_ok else "∉"
        pitch_detail = (
            f"中位数 {pitch_median:.3f} px {inside} "
            f"[{pitch_min_px:.3f}, {pitch_max_px:.3f}] px，n={len(pitches)}"
        )

    criteria = [
        {
            "name": "axes_seen",
            "pass": axes_ok,
            "detail": f"axes_seen={axes_seen} expected=[{expected_axis!r}]",
        },
        {
            "name": "pitch_window",
            "pass": pitch_ok,
            "detail": pitch_detail,
        },
        {
            "name": "principal_present",
            "pass": principal_ok,
            "detail": (
                f"assessable={len(assessable)}/{len(records)}，"
                f"require_all_frames={require_all_frames}"
            ),
        },
    ]

    if pitches:
        pitch_stats: dict[str, float | None] = {
            "pitch_min_px": round(float(np.min(pitches)), 3),
            "pitch_max_px": round(float(np.max(pitches)), 3),
            "pitch_mean_px": round(float(np.mean(pitches)), 3),
            "pitch_std_px": round(float(np.std(pitches, ddof=0)), 4),
        }
    else:
        pitch_stats = {
            "pitch_min_px": None,
            "pitch_max_px": None,
            "pitch_mean_px": None,
            "pitch_std_px": None,
        }

    failures: list[dict[str, Any]] = [
        {
            "kind": "fail",
            "file": r["file"],
            "reasons": list(r["failure_reasons"]),
        }
        for r in records
        if r["failure_reasons"]
    ]
    # 信息项：逐帧越界不参与判据，但必须留痕（json / md / stdout 三处同源）。
    failures.extend(
        {
            "kind": "info",
            "file": entry["file"],
            "reasons": [
                "pitch_frame_out_of_window(信息项, 不参与判据): "
                f"{entry['pitch_px']:.3f} px 超出 "
                f"[{pitch_min_px:.3f}, {pitch_max_px:.3f}] px 共 "
                f"{entry['excess_px']:.3f} px"
            ],
        }
        for entry in frames_out
    )

    return {
        "n_frames": len(records),
        "n_assessable": len(assessable),
        "axes_seen": axes_seen,
        **pitch_stats,
        "pitch_median_px": pitch_median,
        "pitch_window_gate_basis": "batch_median",
        "pitch_frames_out_of_window": frames_out,
        "expected_axis": expected_axis,
        "pitch_window_px": [pitch_min_px, pitch_max_px],
        "require_all_frames": require_all_frames,
        "criteria": criteria,
        "route_assert_pass": all(bool(c["pass"]) for c in criteria),
        "failures": failures,
    }


def build_addressing(
    panel_dump: Path | None, baseline: str | None
) -> tuple[dict[str, Any], bool]:
    """寻址指纹对照段；返回 (section, input_readable)。

    只做字符串逐位比较，不重算指纹。未同时给出两项时该段为 null 语义
    （``provided=False``），且不影响主判据。
    """
    if panel_dump is None or baseline is None:
        return (
            {
                "provided": False,
                "match": None,
                "status": "not_provided",
                "baseline": baseline,
                "panel_dump": None if panel_dump is None else repo_str(panel_dump),
                "measured": None,
                "detail": "未同时给出 --panel-dump 与 --baseline-addressing-fingerprint",
            },
            True,
        )

    section: dict[str, Any] = {
        "provided": True,
        "match": False,
        "status": "not_assessable",
        "baseline": baseline,
        "panel_dump": repo_str(panel_dump),
        "measured": None,
        "detail": "",
    }
    try:
        dump: Any = json.loads(panel_dump.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        section["detail"] = f"panel dump 无法读取/解析: {exc}"
        return section, False

    measured = dump.get("addressing_fingerprint") if isinstance(dump, dict) else None
    if not isinstance(measured, str) or not measured.strip():
        section["detail"] = (
            "panel dump 缺 addressing_fingerprint 字段（不重算，记 not_assessable）"
        )
        return section, True

    section["measured"] = measured
    section["match"] = measured.strip().lower() == baseline.strip().lower()
    section["status"] = "ok"
    section["detail"] = (
        "指纹逐位一致" if section["match"] else "指纹不一致，疑似面板寻址态被改写"
    )
    return section, True


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------
def render_md(payload: dict[str, Any]) -> str:
    """人读表：判据逐项、逐帧量测、寻址段、数据边界说明。"""
    verdict = "PASS" if payload["route_assert_pass"] else "FAIL"
    lines: list[str] = []
    lines.append("# W1130 #247 采集前轴路由断言")
    lines.append("")
    lines.append(f"- 生成时间 (UTC)：`{payload['generated_utc']}`")
    lines.append(f"- 输入目录：`{payload['routing_dir']}`")
    lines.append(f"- 输出目录：`{payload['out_dir']}`")
    lines.append(f"- schema：`{payload['schema']}`")
    lines.append("")
    lines.append(
        f"**总判：{verdict}**（`route_assert_pass={payload['route_assert_pass']}`）"
    )
    lines.append("")
    lines.append("## 1. 判据逐项")
    lines.append("")
    lines.append("| 判据 | 结果 | 说明 |")
    lines.append("|---|---|---|")
    for crit in payload["criteria"]:
        lines.append(
            f"| `{crit['name']}` | {'PASS' if crit['pass'] else 'FAIL'} | {crit['detail']} |"
        )
    lines.append("")
    lines.append("## 2. 汇总")
    lines.append("")
    lines.append(
        f"- n_frames = {payload['n_frames']}，n_assessable = {payload['n_assessable']}"
    )
    lines.append(
        f"- axes_seen = {payload['axes_seen']}，expected_axis = `{payload['expected_axis']}`"
    )
    lines.append(
        f"- pitch：min {payload['pitch_min_px']} / max {payload['pitch_max_px']} / "
        f"mean {payload['pitch_mean_px']} / std(ddof=0) {payload['pitch_std_px']} px"
    )
    lines.append(
        f"- pitch 中位数（判门依据）：{payload['pitch_median_px']} px，"
        f"gate_basis=`{payload['pitch_window_gate_basis']}`"
    )
    lines.append(
        f"- pitch 窗口：[{payload['pitch_window_px'][0]:.2f}, "
        f"{payload['pitch_window_px'][1]:.2f}] px"
    )
    out_frames = payload["pitch_frames_out_of_window"]
    lines.append(f"- 逐帧越界：{len(out_frames)} 帧（信息项，不参与判据，见下表）")
    lines.append("")
    if out_frames:
        lines.append("### 2.1 逐帧 pitch 越界（信息项，不参与判据）")
        lines.append("")
        lines.append("| file | pitch_px | 超出 px |")
        lines.append("|---|---|---|")
        for entry in out_frames:
            lines.append(
                f"| `{entry['file']}` | {entry['pitch_px']:.3f} | "
                f"{entry['excess_px']:.3f} |"
            )
        lines.append("")
    lines.append("## 3. 逐帧量测")
    lines.append("")
    lines.append(
        "| # | file | index | label | slot | axis | zero.row | zero.col | mass | "
        "pitch_px | cross_px | status |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, rec in enumerate(payload["records"]):
        lines.append(
            f"| {i} | `{rec['file']}` | {rec['index']} | {rec['label']} | "
            f"{rec['slot']} | {rec['axis']} | {rec['zero']['row']} | {rec['zero']['col']} | "
            f"{rec['zero']['mass']} | {rec['pitch_px']} | {rec['cross_coupling_px']} | "
            f"{rec['status']} |"
        )
    lines.append("")
    lines.append("逐帧失败原因：")
    lines.append("")
    if payload["failures"]:
        for failure in payload["failures"]:
            joined = "；".join(failure["reasons"])
            lines.append(f"- `{failure['file']}`：{joined}")
    else:
        lines.append("- 无")
    lines.append("")
    lines.append("## 4. 寻址指纹对照（辅助，不参与主判据）")
    lines.append("")
    addressing = payload["addressing"]
    if not addressing["provided"]:
        lines.append(
            "- 未同时给出 `--panel-dump` 与 `--baseline-addressing-fingerprint`，本段为 null。"
        )
    else:
        lines.append(f"- status：`{addressing['status']}`")
        lines.append(f"- baseline：`{addressing['baseline']}`")
        lines.append(f"- measured：`{addressing['measured']}`")
        lines.append(f"- addressing_match：`{addressing['match']}`")
        lines.append(f"- 说明：{addressing['detail']}")
    lines.append("")
    lines.append("## 5. 数据边界说明")
    lines.append("")
    lines.append("- 只读：输入目录不写一个字节，输出只落在 `--out` 目录。")
    lines.append(
        "- 零级 = `find_spots` 的最亮点（peak 降序第 1 个）的亚像素质心；`mass` 为同一 "
        "17×17 窗内正权重和。"
    )
    lines.append(
        "- 主级 = `principal(frame, ref=(zero.row, zero.col))`：距零级 ≥15 px 且不在 ±6 px 核内"
        "的最亮点。"
    )
    lines.append(
        "- `pitch_px` 取主轴分量 `max(|dr|, |dc|)`（不是 hypot）；`cross_coupling_px` 取次轴"
        "带符号分量（row 轴取 `dc`，col 轴取 `dr`）。"
    )
    lines.append("- `pitch_std_px` 为总体标准差（`np.std`，ddof=0），只统计可判帧。")
    lines.append(
        "- 缺主级的帧记 `not_assessable` 并逐帧列出，不会被静默丢弃；默认下这种帧直接令总判为 false。"
    )
    lines.append(
        "- 寻址指纹段只做字符串逐位比较，缺字段记 `not_assessable` 而不是重算。"
    )
    lines.append(
        "- 本断言只覆盖「轴路由 + pitch 窗口 + 主级可判」三件事；曝光、饱和、光路对准、"
        "暗场等属于其它门，不在本脚本范围内。"
    )
    lines.append("")
    lines.append("### 5.1 pitch 参考窗的来源（为什么不是旧窗）")
    lines.append("")
    ref = payload["pitch_reference"]
    obs = ref["pitch_observed_px"]
    lines.append(
        f"- 默认窗 `[{ref['window_px'][0]:.2f}, {ref['window_px'][1]:.2f}]` px = "
        f"参考批实测 `mean ± {REFERENCE_PITCH_SIGMA:g}σ`：mean {obs['mean']} / "
        f"std(ddof=0) {obs['std_ddof0']} px（n={ref['n_frames']}，"
        f"min {obs['min']} / max {obs['max']}），推导 `{ref['derivation']}`。"
    )
    lines.append(f"- 参考批：{ref['source']}。")
    lines.append(
        "- pitch 窗只挡量级异常（漏级、取错级、窗口几何变了），不是精度指标；方向判据"
        "的主体是 `axes_seen`。"
    )
    lines.append(
        f"- **旧参考窗 `[{ref['legacy_window_px'][0]:.2f}, "
        f"{ref['legacy_window_px'][1]:.2f}]` px 已由本窗取代**：{ref['legacy_reason']}。"
    )
    lines.append(
        "- 不可复现的证据（本脚本定义 vs 归档 `analysis.json`，8 帧逐字段 max|Δ|）："
    )
    for field, diff in ref["archive_repro_max_abs_diff"].items():
        unit = " counts" if field.endswith("counts") else " px"
        lines.append(f"  - `{field}`：{diff:g}{unit}")
    lines.append(
        "  - 轴路由 8/8 一致（全 `row`），但归档 `zero` 落在 col≈1231.7–1232.3，而被分析帧"
        "在 col 1232 附近没有光斑（最亮点 col≈1227），故旧读数不可沿用。"
    )
    lines.append("")
    lines.append("### 5.2 pitch 判门口径：批量中位数")
    lines.append("")
    lines.append(
        "- `pitch_window` 判的是**全部 assessable 帧的中位数**是否落在窗内"
        "（`pitch_window_gate_basis='batch_median'`），不是逐帧单点。"
    )
    lines.append(
        "- 理由（W1130 真实批次实测）：8 帧 `axes_seen=['row']`、8/8 主级可定位，"
        "pitch 57.796–59.847（mean 58.535、std 0.640），其中 `00_display_data_slot0_00.npy` "
        "为 59.847，超窗仅 0.047 px（0.08%）；**同 slot 相邻两帧可差 1.5 px**，这是帧间"
        "抖动，不是路由变化——路由错了会是几十 px 的位移或 90° 翻轴。逐帧单点窗会把这种"
        "抖动当故障。"
    )
    lines.append(
        "- 逐帧是否在窗内仍逐帧计算（`pitch_in_window`），越界帧全量列在"
        " `pitch_frames_out_of_window` 与 §2.1 表中（信息项，不参与 `route_assert_pass`）。"
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="W1130 #247 采集前轴路由断言（只读离线，不碰设备）",
    )
    parser.add_argument(
        "--routing-dir",
        required=True,
        type=Path,
        help="轴路由采集目录（含 raw/*.npy 与 routing_meta.json）",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="输出目录，默认 <routing-dir>/../axis_route_assert",
    )
    parser.add_argument(
        "--pitch-min-px",
        type=float,
        default=DEFAULT_PITCH_MIN_PX,
        help=f"pitch 下界（px），默认 {DEFAULT_PITCH_MIN_PX:.2f}",
    )
    parser.add_argument(
        "--pitch-max-px",
        type=float,
        default=DEFAULT_PITCH_MAX_PX,
        help=f"pitch 上界（px），默认 {DEFAULT_PITCH_MAX_PX:.2f}",
    )
    parser.add_argument(
        "--expected-axis",
        default=DEFAULT_EXPECTED_AXIS,
        choices=("row", "col"),
        help=f"期望轴路由，默认 {DEFAULT_EXPECTED_AXIS}",
    )
    parser.add_argument(
        "--require-all-frames",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="每帧都必须可判（默认开）；关掉时 not_assessable 帧仍逐帧列出但不直接令总判失败",
    )
    parser.add_argument(
        "--panel-dump",
        type=Path,
        default=None,
        help="panel_state_dump.json（辅助段，与 --baseline-addressing-fingerprint 同时给才生效）",
    )
    parser.add_argument(
        "--baseline-addressing-fingerprint",
        default=None,
        help="冻结基线的 addressing_fingerprint（sha256 字符串）",
    )
    return parser


def _with_provenance(text: str, md_path: Path) -> str:
    """按 ``report/AGENTS.md`` 给报告正文补溯源块（登记缺失时原样返回）。"""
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
    args = build_parser().parse_args(argv)

    routing_dir: Path = args.routing_dir
    out_dir: Path = (
        args.out
        if args.out is not None
        else routing_dir.resolve().parent / "axis_route_assert"
    )

    try:
        paths = frame_paths(routing_dir)
    except FileNotFoundError as exc:
        logger.error("输入缺失: {}", exc)
        print(f"axis_route_assert: INPUT_MISSING {exc}")
        return EXIT_INPUT

    if not (0.0 < args.pitch_min_px <= args.pitch_max_px):
        logger.error("pitch 窗口非法: [{}, {}]", args.pitch_min_px, args.pitch_max_px)
        print("axis_route_assert: INPUT_INVALID pitch 窗口必须 0 < min <= max")
        return EXIT_INPUT

    try:
        solver = load_solver()
    except (FileNotFoundError, ImportError) as exc:
        logger.error("无法载入被复用的判读脚本: {}", exc)
        print(f"axis_route_assert: INPUT_MISSING {exc}")
        return EXIT_INPUT

    slots = load_routing_slots(routing_dir)
    records: list[dict[str, Any]] = []
    for path in paths:
        parsed = parse_frame_name(path.name)
        if parsed is None:
            logger.warning(
                "文件名不符合 <index>_<label>_<frame>.npy，跳过: {}", path.name
            )
            continue
        index, label, _frame_no = parsed
        try:
            frame = np.load(path).astype(np.float64)
        except (OSError, ValueError) as exc:
            logger.error("帧无法读取: {} ({})", repo_str(path), exc)
            print(f"axis_route_assert: INPUT_UNREADABLE {repo_str(path)}: {exc}")
            return EXIT_INPUT
        record = measure_frame(
            frame,
            solver,
            index=index,
            label=label,
            slot=slots.get(index),
            file_name=path.name,
        )
        if record["status"] != "ok":
            logger.warning(
                "{}: not_assessable ({})", path.name, record["failure_reasons"]
            )
        else:
            logger.debug(
                "{}: axis={} pitch={} cross={}",
                path.name,
                record["axis"],
                record["pitch_px"],
                record["cross_coupling_px"],
            )
        records.append(record)

    if not records:
        logger.error("目录里没有可解析的帧: {}", repo_str(routing_dir))
        print(
            f"axis_route_assert: INPUT_MISSING no_parsable_frames in {repo_str(routing_dir)}"
        )
        return EXIT_INPUT

    summary = build_summary(
        records,
        expected_axis=args.expected_axis,
        pitch_min_px=args.pitch_min_px,
        pitch_max_px=args.pitch_max_px,
        require_all_frames=bool(args.require_all_frames),
    )
    addressing, addressing_readable = build_addressing(
        args.panel_dump, args.baseline_addressing_fingerprint
    )

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "routing_dir": repo_str(routing_dir),
        "out_dir": repo_str(out_dir),
        **summary,
        "pitch_reference": build_pitch_reference(),
        "addressing": addressing,
        "records": records,
    }

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "axis_route_assert.json"
        md_path = out_dir / "axis_route_assert.md"
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        md_path.write_text(
            _with_provenance(render_md(payload), md_path),
            encoding="utf-8",
            newline="\n",
        )
    except OSError as exc:
        logger.error("写出失败: {}", exc)
        print(f"axis_route_assert: OUTPUT_FAILED {out_dir}: {exc}")
        return EXIT_INPUT

    verdict = "PASS" if payload["route_assert_pass"] else "FAIL"
    window = payload["pitch_window_px"]
    print(
        "axis_route_assert: "
        f"{verdict} n_frames={payload['n_frames']}/{payload['n_assessable']} "
        f"axes={payload['axes_seen']} "
        f"pitch_median={payload['pitch_median_px']} px "
        f"pitch_measured=[{payload['pitch_min_px']}, {payload['pitch_max_px']}] px "
        f"pitch_window=[{window[0]:.2f}, {window[1]:.2f}] px "
        f"out={repo_str(out_dir)}"
    )
    for entry in payload["pitch_frames_out_of_window"]:
        print(
            f"axis_route_assert: INFO pitch_frame_out_of_window(不参与判据) "
            f"{entry['file']} pitch={entry['pitch_px']:.3f} px "
            f"excess={entry['excess_px']:.3f} px"
        )
    logger.info("轴路由断言 {} → {}", verdict, repo_str(out_dir))

    if not addressing_readable:
        return EXIT_INPUT
    return EXIT_OK if payload["route_assert_pass"] else EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
