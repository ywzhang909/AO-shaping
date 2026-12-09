# -*- coding: utf-8 -*-
"""nuisance 重采 C1–C4 采集编排（2026-12-08）。

依据 ``docs/dev/nuisance_prereg_20261208.md`` §6 冻结的四段采集规格。本脚本**默认
不碰设备**，且所有设备入口 (``--preverify-only`` / ``--execute``) 都必须先过
``--r3-release-marker`` 指向的释放确认文件，再由 lead 明确下达启动指令。

四段
----
========  ================================================  ==============================
段       内容                                              预算（默认）
========  ================================================  ==============================
C1       平坦参考：no-phase / flat-phase 两态，镜像 ABBA     2 态 × 2 块 × 4 = 16，20 帧/探针
C2       单方向已知注入：E1/E2/E3 × 0.03/0.06/0.09           冻结 86 状态，逐探针帧数取 run7
         ABBA ≥2 块（**正确模板**，复现冻结方向设计）            blocks.csv 的 SNR6 需求
C3       低阶像差锚定：Z5–Z11 × 3 档相位 RMS，ABBA 2 块        7 × 3 × 2 × 4 = 168 探针
         （每档 2 块，先小后大）                                37 帧/探针，参考 20 帧
C4       漂移参考长序列：固定相位，覆盖一次完整 ABBA 周期      86 态 × 20 帧（与 C2 同时长）
========  ================================================  ==============================

复用（不复制）的两份冻结脚本
----------------------------
* ``direction_amplitude_abba_capture_20261201.py``：``iterate_plan`` 负责设备锁、
  排队空等、面板双读门、``capture.capture`` 与释放证据；``build_probe_plan`` 构造
  C2 的冻结计划；``direction_phase`` 合成 E1/E2/E3 注入相位。
* ``run8_e1e2e3_capture_20261208.py``：``verify_camera_serial`` / ``preverify_camera``
  做 SN 唯一枚举 + ``open_device_by_sn`` 打开→关；``resolve_frame_budget`` 给 C2
  逐探针帧数预算。``cam_id`` / IP 只作枚举下标，**不作身份依据**。

探针相位只经 ``capture.capture`` 的既有管线（``panel_for_display`` →
``create_phase_from_array``）上屏；设备物理 2π 灰度由 ``capture.capture`` 在 SLM
打开时经 ``Santec.get_wavelength_info()[1]`` 写入 ``config.json`` 与 manifest 行，
本脚本不读、不冻结它（计划里只记来源与期望区间 993/994）。

模式
----
* ``--plan-only``（默认）：只构造 + 自检四段计划，可写 ``probe_plan.json``；不 import
  相机/SLM SDK、不加设备锁、不建采集目录、不碰设备。
* ``--preflight``：纯离线清单 —— 校验设计/预算/释放标记输入、记 SHA-256 只读证据、
  ``--out/preflight.json`` 落点，打印 stop-and-report 顺序；不碰设备。
* ``--preverify-only``：仅 SN 枚举 + 按 SN 开关相机一次（**碰相机**，须 r3 释放标记）。
* ``--execute --segment C1|C2|C3|C4``：单段采集；每段结束打印停止汇报点并返回，
  **绝不自动串到下一段**（下一段须重新调用并再次核对释放标记）。

用法::

    # 本轮只允许这些离线命令
    python scripts/slm/nuisance_recapture_c1_c4_20261208.py --plan-only --out data/analysis/nuisance_recapture_c1_c4_20261208/plans
    python scripts/slm/nuisance_recapture_c1_c4_20261208.py --preflight --out data/analysis/nuisance_recapture_c1_c4_20261208
    python scripts/slm/nuisance_recapture_c1_c4_20261208.py --self-test

    # r3 释放 + lead 启动指令之后（本轮不执行）
    python scripts/slm/nuisance_recapture_c1_c4_20261208.py --preverify-only --r3-release-marker <file>
    python scripts/slm/nuisance_recapture_c1_c4_20261208.py --execute --segment C1 --out data/capture/nuisance_c1_flat_20261208T000000Z --r3-release-marker <file>
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent

SCHEMA = "nuisance_recapture_c1_c4/1"
SEGMENTS = ("C1", "C2", "C3", "C4")
SEGMENT_TITLE = {
    "C1": "平坦参考：no-phase / flat-phase 两态",
    "C2": "单方向已知注入：E1/E2/E3 × 0.03/0.06/0.09 ABBA",
    "C3": "低阶像差锚定：Z5–Z11 × 相位 RMS 分级 ABBA",
    "C4": "漂移参考长序列：固定相位覆盖一次完整 ABBA 周期",
}
SEGMENT_SUBDIR = {
    "C1": "nuisance_c1_flat",
    "C2": "nuisance_c2_direction",
    "C3": "nuisance_c3_aberration",
    "C4": "nuisance_c4_driftref",
}

DESIGN_DEFAULT = "report/shape_trials/direction_abba_20261201/direction_design.json"
BLOCKS_CSV_DEFAULT = "data/analysis/run7_e1_failure_attribution_20261207/blocks.csv"
EXPECTED_CAMERA_SERIAL = "FJB24112232"
FORBIDDEN_CAMERA_IP = "169.254.32.101"

#: 与 run8/run7 可比的冻结口径（只作计划记录；实际值由 capture.capture 写 manifest）
EXPOSURE_LOCK_MS = 0.08
SETTLE = {
    "enabled": True,
    "n_stable": 3,
    "stable_tol": 0.02,
    "max_wait_s": 15.0,
    "n_discard": 3,
    "min_wait_s": 0.3,
}
TWO_PI_GRAY = {
    "source": "Santec.get_wavelength_info()[1]（capture.capture 在 SLM 打开时读取）",
    "expected_range": [993, 994],
    "note": "设备动态读数，只作诊断/上报；不冻结为常量，也不参与 rad→gray 编码标度（1023）",
}

#: 各段预算（见模块 docstring 的表格）
C1_FRAMES = 20
C1_BLOCKS = 2
C1_FLAT_PHASE_RAD = math.pi  # 平坦相位 = 均匀 π rad（piston），经 create_phase_from_array 上屏
C2_AMPS = (0.03, 0.06, 0.09)
C2_BLOCKS = 2
C2_REFERENCES = 4
C3_NOLL_MODES = tuple(range(5, 12))  # Z5..Z11
C3_RMS_LEVELS = (0.03, 0.06, 0.09)  # 相位 RMS（rad），先小后大
C3_BLOCKS = 2
C3_FRAMES = 37
C3_REF_FRAMES = 20
C4_STATES = 86  # 与 C2 默认 86 状态同时长，覆盖一次完整 ABBA 周期
C4_FRAMES = 20

SIGN_PATTERN = (1, -1, -1, 1)  # ABBA 回文（块内顺序不打乱）
PLAN_NAME = "probe_plan.json"
PREFLIGHT_NAME = "preflight.json"


# ---------------------------------------------------------------------------
# 冻结模块按路径加载（与 run8 的做法一致；不污染 sys.path，不 eager 载入 SDK）
# ---------------------------------------------------------------------------
def _load_module(name: str, filename: str) -> Any:
    path = _HERE / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"无法加载冻结模块: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def frozen() -> Any:
    """``direction_amplitude_abba_capture_20261201`` 冻结模块。"""
    return _load_module("nuisance_c1c4_frozen_abba", "direction_amplitude_abba_capture_20261201.py")


def run8() -> Any:
    """``run8_e1e2e3_capture_20261208`` 冻结模块（SN 预验 + 帧预算）。"""
    return _load_module("nuisance_c1c4_frozen_run8", "run8_e1e2e3_capture_20261208.py")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_budget(items: list[dict[str, Any]], fallback: int, ref_frames: int) -> dict[str, int]:
    """按 kind 生成逐探针帧数：reference 用 ``ref_frames``，其余用 ``fallback``。"""
    return {
        str(item["label"]): (
            int(ref_frames) if str(item["kind"]) == "reference" else int(fallback)
        )
        for item in items
    }


def _plan_shell(
    segment: str,
    items: list[dict[str, Any]],
    *,
    design_path: Path,
    design_doc: dict[str, Any],
    frames_budget: dict[str, int],
    frames_budget_source: dict[str, Any],
    baseline_frames: int,
    directions: list[dict[str, Any]] | None = None,
    amps: list[float] | None = None,
    blocks: int = 0,
    reference_count: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """四段计划共用的元数据：SN 身份、窗口/曝光/灰度来源、停止汇报点。"""
    counts: dict[str, Any] = {
        "states": len(items),
        "frames": sum(frames_budget.values()),
        "by_kind": {},
    }
    for item in items:
        kind = str(item["kind"])
        counts["by_kind"][kind] = int(counts["by_kind"].get(kind, 0)) + 1
    if len(frames_budget) != len(items):
        raise SystemExit(
            f"{segment}: 帧预算覆盖 {len(frames_budget)} 项，探针 {len(items)} 项，拒绝继续"
        )
    return {
        "schema": SCHEMA,
        "segment": segment,
        "title": SEGMENT_TITLE[segment],
        "generated_at_utc": _utc_now(),
        "design_path": str(design_path),
        "design_sha256": _sha256(design_path),
        "window": {
            "crop_origin_xy": list(design_doc["crop_origin_xy"]),
            "crop": int(design_doc["crop"]),
        },
        "exposure_lock_ms": EXPOSURE_LOCK_MS,
        "settle": dict(SETTLE),
        "slm_physical_two_pi_gray": dict(TWO_PI_GRAY),
        "expected_sn": EXPECTED_CAMERA_SERIAL,
        "identity_basis": "SN（cam_id 只是大恒枚举下标，不作身份依据）",
        "forbidden_camera_ip": FORBIDDEN_CAMERA_IP,
        "items": items,
        "directions": directions or [],
        "amps": list(amps or []),
        "blocks": int(blocks),
        "reference_count": int(reference_count),
        "frames": int(baseline_frames),
        "seed": int(seed),
        "counts": counts,
        "frames_by_label": frames_budget,
        "frames_budget_source": frames_budget_source,
        "stop_and_report": (
            f"{segment} 段采集完成后立即停止，写 config.json/manifest.json/"
            "device_lock.json/panel_gate.json，核对物理 2π 灰度后再决定是否启动下一段；"
            "下一段须重新调用本脚本并再次核对 r3 释放标记。"
        ),
    }


def build_c1_plan(
    design_path: Path, design_doc: dict[str, Any], *, seed: int = 0
) -> dict[str, Any]:
    """C1：两态镜像 ABBA —— ``no-phase`` 与 ``flat-phase`` 交替，抵消线性漂移。"""
    items: list[dict[str, Any]] = [
        {
            "kind": "reference",
            "label": "reference_start",
            "split": "calibration",
            "role": "start",
        }
    ]
    states = (
        ("c1_nophase", 0.0, "no-phase：零控制网格"),
        ("c1_flatphase", C1_FLAT_PHASE_RAD, "flat-phase：均匀 π rad（piston）"),
    )
    for block in range(1, C1_BLOCKS + 1):
        # 镜像回文 A B B A：块内顺序不打乱（与 ABBA 同一配对口径）。
        for step, state_index in enumerate((0, 1, 1, 0)):
            name, phase_rad, desc = states[state_index]
            items.append(
                {
                    "kind": "flat",
                    "label": f"{name}_b{block:02d}_p{step}",
                    "split": "test",
                    "block": int(block),
                    "step": int(step),
                    "phase_rad": float(phase_rad),
                    "description": desc,
                }
            )
    items.append(
        {
            "kind": "reference",
            "label": "reference_end",
            "split": "calibration",
            "role": "end",
        }
    )
    budget = _frame_budget(items, C1_FRAMES, C1_FRAMES)
    return _plan_shell(
        "C1",
        items,
        design_path=design_path,
        design_doc=design_doc,
        frames_budget=budget,
        frames_budget_source={
            "kind": "fixed",
            "value": C1_FRAMES,
            "rationale": "C1 为平坦参考，每态 20 帧（≥ run8 参考探针 20 帧）",
        },
        baseline_frames=C1_FRAMES,
        blocks=C1_BLOCKS,
        reference_count=2,
        seed=seed,
    )


def build_c2_plan(
    design_doc: dict[str, Any],
    directions: list[dict[str, Any]],
    *,
    blocks: int,
    references: int,
    frames: int,
    seed: int,
    budget_csv: Path,
    design_path: Path,
) -> dict[str, Any]:
    """C2：复用冻结 ``build_probe_plan`` + run8 逐探针帧预算（与 run8 同口径）。"""
    fz, r8 = frozen(), run8()
    doc_for_plan = dict(design_doc)
    doc_for_plan["directions"] = directions
    base = fz.build_probe_plan(
        doc_for_plan,
        directions,
        list(C2_AMPS),
        blocks=blocks,
        references=references,
        frames=frames,
        seed=seed,
    )
    by_label, source = r8.resolve_frame_budget(base, budget_csv, frames)
    plan = fz.build_probe_plan(
        doc_for_plan,
        directions,
        list(C2_AMPS),
        blocks=blocks,
        references=references,
        frames=frames,
        seed=seed,
        frames_by_label=by_label,
        frames_budget_source=source,
    )
    by_kind: dict[str, int] = {}
    for item in plan["items"]:
        kind = str(item["kind"])
        by_kind[kind] = int(by_kind.get(kind, 0)) + 1
    plan.update(
        {
            "schema": SCHEMA,
            "segment": "C2",
            "title": SEGMENT_TITLE["C2"],
            "generated_at_utc": _utc_now(),
            "design_path": str(design_path),
            "design_sha256": _sha256(design_path),
            "counts": {**plan["counts"], "by_kind": by_kind},
            "window": {
                "crop_origin_xy": list(design_doc["crop_origin_xy"]),
                "crop": int(design_doc["crop"]),
            },
            "exposure_lock_ms": EXPOSURE_LOCK_MS,
            "settle": dict(SETTLE),
            "slm_physical_two_pi_gray": dict(TWO_PI_GRAY),
            "expected_sn": EXPECTED_CAMERA_SERIAL,
            "identity_basis": "SN（cam_id 只是大恒枚举下标，不作身份依据）",
            "forbidden_camera_ip": FORBIDDEN_CAMERA_IP,
            "stop_and_report": (
                "C2 段采集完成后立即停止，写 config.json/manifest.json/"
                "device_lock.json/panel_gate.json，核对物理 2π 灰度与逐探针帧数后再决定是否启动下一段；"
                "下一段须重新调用本脚本并再次核对 r3 释放标记。"
            ),
        }
    )
    return plan


def _zernike_unit_rms(noll: int, size: int) -> float:
    """单位系数下单 Zernike 模式在光瞳内的相位 RMS（rad）。"""
    from ao_shaping.utils.wavefront.zernike_utils import generate_zernike_phase

    phase = np.asarray(generate_zernike_phase({int(noll): 1.0}, (size, size)), dtype=np.float64)
    valid = np.isfinite(phase)
    if not np.any(valid):
        raise SystemExit(f"Z{noll}: generate_zernike_phase 没有有效光瞳像素")
    value = float(np.sqrt(np.mean(phase[valid] ** 2)))
    if not math.isfinite(value) or value <= 0.0:
        raise SystemExit(f"Z{noll}: 单位相位 RMS 非正或非有限: {value}")
    return value


def build_c3_plan(
    design_path: Path, design_doc: dict[str, Any], *, grid: int, seed: int = 0
) -> dict[str, Any]:
    """C3：Z5–Z11 逐个注入，按相位 RMS 分级（0.03→0.06→0.09），每级 2 块 ABBA。"""
    # 系数按单位 RMS 归一化：coefficient = 目标 RMS / 单位 RMS。
    unit_rms = {noll: _zernike_unit_rms(noll, int(grid)) for noll in C3_NOLL_MODES}
    directions: list[dict[str, Any]] = []
    for noll in C3_NOLL_MODES:
        for rms in C3_RMS_LEVELS:
            coefficient = float(rms) / unit_rms[noll]
            directions.append(
                {
                    "name": f"Z{noll}_rms{rms:.3f}",
                    "kind": "single_zernike",
                    "noll": int(noll),
                    "rms_rad": float(rms),
                    "coefficient_rad": coefficient,
                }
            )

    order = list(range(len(directions)))
    np.random.default_rng(int(seed)).shuffle(order)

    items: list[dict[str, Any]] = [
        {
            "kind": "reference",
            "label": "reference_start",
            "split": "calibration",
            "role": "start",
        }
    ]
    for block in range(1, C3_BLOCKS + 1):
        for position in order:
            direction = directions[position]
            for step, sign in enumerate(SIGN_PATTERN):
                items.append(
                    {
                        "kind": "zernike",
                        "label": (
                            f"{direction['name']}_b{block:02d}_p{step}_"
                            f"{'+' if sign > 0 else '-'}"
                        ),
                        "split": "test",
                        "noll": int(direction["noll"]),
                        "coefficient_rad": float(direction["coefficient_rad"]),
                        "rms_rad": float(direction["rms_rad"]),
                        "block": int(block),
                        "step": int(step),
                        "sign": int(sign),
                    }
                )
    items.append(
        {
            "kind": "reference",
            "label": "reference_end",
            "split": "calibration",
            "role": "end",
        }
    )
    budget = _frame_budget(items, C3_FRAMES, C3_REF_FRAMES)
    return _plan_shell(
        "C3",
        items,
        design_path=design_path,
        design_doc=design_doc,
        frames_budget=budget,
        frames_budget_source={
            "kind": "fixed",
            "value": C3_FRAMES,
            "reference_frames": C3_REF_FRAMES,
            "rationale": "单 Zernike 注入按 run7 SNR6 上限 37 帧/探针，参考 20 帧",
        },
        baseline_frames=C3_FRAMES,
        directions=directions,
        blocks=C3_BLOCKS,
        reference_count=2,
        seed=seed,
    )


def build_c4_plan(
    design_path: Path, design_doc: dict[str, Any], *, seed: int = 0
) -> dict[str, Any]:
    """C4：86 个连续零相位态（与 C2 默认状态数/时长一致），供 G3 留一参考验证。"""
    items: list[dict[str, Any]] = [
        {
            "kind": "reference",
            "label": "reference_start",
            "split": "calibration",
            "role": "start",
        }
    ]
    for index in range(C4_STATES):
        items.append(
            {
                "kind": "reference",
                "label": f"c4_driftref_{index:03d}",
                "split": "calibration",
                "role": "mid",
                "index": int(index),
            }
        )
    items.append(
        {
            "kind": "reference",
            "label": "reference_end",
            "split": "calibration",
            "role": "end",
        }
    )
    budget = _frame_budget(items, C4_FRAMES, C4_FRAMES)
    return _plan_shell(
        "C4",
        items,
        design_path=design_path,
        design_doc=design_doc,
        frames_budget=budget,
        frames_budget_source={
            "kind": "fixed",
            "value": C4_FRAMES,
            "rationale": (
                f"C4 为漂移参考长序列：{C4_STATES} 个零相位态 × {C4_FRAMES} 帧，"
                "覆盖一次完整 ABBA 周期（与 C2 默认 86 状态同时长）"
            ),
        },
        baseline_frames=C4_FRAMES,
        reference_count=C4_STATES + 2,
        seed=seed,
    )


def build_all_plans(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """构造四段计划；设计文件只读，SHA-256 记入每段计划。"""
    fz = frozen()
    design_path = args.design.resolve()
    design_doc = fz.load_design(design_path)
    directions = fz.choose_directions(design_doc, list(args.names))
    return {
        "C1": build_c1_plan(design_path, design_doc, seed=int(args.seed)),
        "C2": build_c2_plan(
            design_doc,
            directions,
            blocks=int(args.blocks),
            references=int(args.references),
            frames=int(args.frames),
            seed=int(args.seed),
            budget_csv=args.blocks_budget_csv.resolve(),
            design_path=design_path,
        ),
        "C3": build_c3_plan(design_path, design_doc, grid=int(args.grid), seed=int(args.seed)),
        "C4": build_c4_plan(design_path, design_doc, seed=int(args.seed)),
    }


# ---------------------------------------------------------------------------
# 探针生成器：在冻结 iterate_plan 的 patch 点上替换 capture.probes
# ---------------------------------------------------------------------------
def make_probes(plan: dict[str, Any]):
    """固定计划探针生成器；支持 reference / flat / ramp / direction / zernike。

    ``capture.capture`` 会以 5 个位置参数调用（第 5 个是 ``best_phase_grid``），
    这里显式收下并丢弃 —— 计划固定，无自适应。
    """
    fz = frozen()
    directions = {str(item["name"]): item for item in plan.get("directions", [])}

    def probes(
        size: int,
        count: int,
        seed: int,
        periods=(64, 128),
        best_phase_grid: Any = None,
    ):
        del count, seed, periods, best_phase_grid
        yy, xx = np.mgrid[:size, :size] * (1920.0 / size)
        for item in plan["items"]:
            kind = str(item["kind"])
            if kind == "reference":
                yield str(item["label"]), "calibration", np.zeros((size, size), np.float32)
                continue
            if kind == "flat":
                phase = np.full((size, size), float(item["phase_rad"]), np.float32)
                yield str(item["label"]), "test", phase
                continue
            if kind == "ramp":
                coord = xx if item["axis"] == "x" else yy
                phase = int(item["sign"]) * 2.0 * np.pi * coord / float(item["period"])
                yield str(item["label"]), "calibration", phase.astype(np.float32)
                continue
            if kind == "zernike":
                from ao_shaping.utils.wavefront.zernike_utils import generate_zernike_phase

                unit = np.asarray(
                    generate_zernike_phase({int(item["noll"]): 1.0}, (size, size)),
                    dtype=np.float32,
                )
                phase = float(item["coefficient_rad"]) * unit
                phase = np.nan_to_num(phase, nan=0.0)
                yield str(item["label"]), "test", phase if int(item["sign"]) > 0 else -phase
                continue
            direction = directions[str(item["name"])]
            phase = fz.direction_phase(direction, float(item["amp"]), size)
            yield str(item["label"]), "test", phase if int(item["sign"]) > 0 else -phase

    return probes


def validate_plan(plan: dict[str, Any]) -> None:
    """离线自检：标签唯一、帧预算覆盖、SN/灰度/窗口元数据齐全。"""
    items = plan["items"]
    labels = [str(item["label"]) for item in items]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise SystemExit(f"{plan['segment']}: 探针标签重复: {duplicates}")
    counts = plan["counts"]
    if int(counts["states"]) != len(items):
        raise SystemExit(f"{plan['segment']}: counts.states 与 items 不符")
    if int(counts["frames"]) != sum(int(v) for v in plan["frames_by_label"].values()):
        raise SystemExit(f"{plan['segment']}: counts.frames 与逐探针帧数之和不符")
    for key in ("expected_sn", "identity_basis", "window", "exposure_lock_ms", "slm_physical_two_pi_gray"):
        if key not in plan:
            raise SystemExit(f"{plan['segment']}: 计划缺少必需元数据 {key}")
    if plan["expected_sn"] != EXPECTED_CAMERA_SERIAL:
        raise SystemExit(f"{plan['segment']}: expected_sn 不是冻结 SN")
    if plan["forbidden_camera_ip"] != FORBIDDEN_CAMERA_IP:
        raise SystemExit(f"{plan['segment']}: forbidden_camera_ip 与冻结值不符")


# ---------------------------------------------------------------------------
# 设备入口（须 r3 释放标记 + lead 启动指令；本轮不调用）
# ---------------------------------------------------------------------------
def check_release_marker(path: Path | None) -> dict[str, Any]:
    """检查 r3 释放标记文件存在且内容声明已释放；不存在/不合法一律拒绝。"""
    if path is None:
        return {"ok": False, "reason": "未提供 --r3-release-marker"}
    if not path.is_file():
        return {"ok": False, "reason": f"释放标记文件不存在: {path}"}
    text = path.read_text(encoding="utf-8")
    ok = "r3" in text.lower() and ("released" in text.lower() or "释放" in text)
    return {
        "ok": bool(ok),
        "reason": "r3 释放确认存在" if ok else "释放标记未声明 r3 已释放",
        "path": str(path),
        "sha256": _sha256(path),
    }


def run_preverify(args: argparse.Namespace, release: dict[str, Any]) -> int:
    """只枚举 + 按 SN 开关相机一次（碰相机；不打开 SLM/激光，不采集）。"""
    if not release["ok"]:
        print(f"REFUSE: {release['reason']}；未接触设备", file=sys.stderr)
        return 2
    r8 = run8()
    report = r8.verify_camera_serial(EXPECTED_CAMERA_SERIAL, int(args.bit_depth))
    ok = bool(report.get("ok"))
    print(
        f"sn_preverify ok={ok} unique={report.get('unique')} "
        f"sn_match={report.get('sn_match')} indexed_sn_match={report.get('indexed_sn_match')} "
        f"bit_depth={report.get('bit_depth')} device_count={report.get('device_count')}"
    )
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "camera_serial_preverify.json").write_text(
            json.dumps({**report, "r3_release": release}, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
    return 0 if ok else 2


def build_segment_args(base: argparse.Namespace, out_dir: Path) -> argparse.Namespace:
    """把编排参数投影成冻结 ``iterate_plan`` 需要的 namespace。"""
    return SimpleNamespace(
        out=out_dir,
        wait_until_idle=float(base.wait_until_idle),
        post_acquire_delay_s=float(base.post_acquire_delay_s),
        slm_number=int(base.slm_number),
        cam_id=int(base.cam_id),
        camera=str(base.camera),
        bit_depth=int(base.bit_depth),
        grid=int(base.grid),
        frames=int(base.frames),
        seed=int(base.seed),
        exposure_max_steps=int(base.exposure_max_steps),
        exposure_ms=None if base.exposure_ms is None else float(base.exposure_ms),
        exposure_lock_ms=float(base.exposure_lock_ms),
        settle_n_stable=SETTLE["n_stable"],
        settle_tol=SETTLE["stable_tol"],
        settle_max_wait_s=SETTLE["max_wait_s"],
        settle_discard=SETTLE["n_discard"],
        dataset_workers=int(base.dataset_workers),
        dataset_compresslevel=int(base.dataset_compresslevel),
    )


def execute_segment(
    args: argparse.Namespace, plan: dict[str, Any], release: dict[str, Any]
) -> int:
    """单段设备采集；结束后打印停止汇报点并返回，绝不自动串到下一段。"""
    if not release["ok"]:
        print(f"REFUSE: {release['reason']}；未接触设备", file=sys.stderr)
        return 2
    if args.segment is None:
        print("REFUSE: --execute 须指定 --segment", file=sys.stderr)
        return 2
    if args.out is None:
        print("REFUSE: --execute 须指定全新 --out", file=sys.stderr)
        return 2
    segment = str(args.segment)
    if segment not in SEGMENTS:
        print(f"REFUSE: 未知段 {segment}（应为 {', '.join(SEGMENTS)}）", file=sys.stderr)
        return 2
    out_dir = args.out.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"REFUSE: 输出目录非空，拒绝覆盖: {out_dir}", file=sys.stderr)
        return 2

    r8 = run8()
    sn_report = r8.verify_camera_serial(EXPECTED_CAMERA_SERIAL, int(args.bit_depth))
    if not bool(sn_report.get("ok")):
        print(
            f"REFUSE: SN 唯一枚举/按 SN 开关失败（ok={sn_report.get('ok')}）；未进入采集",
            file=sys.stderr,
        )
        return 2

    fz = frozen()
    # 在冻结 iterate_plan 的 patch 点替换探针生成器（不改冻结脚本源码）。
    fz.make_probes = make_probes  # type: ignore[attr-defined]
    segment_args = build_segment_args(args, out_dir)
    print(
        f"start segment {segment}: {SEGMENT_TITLE[segment]} -> {out_dir} "
        f"(states={plan['counts']['states']}, frames={plan['counts']['frames']})"
    )
    status = int(fz.iterate_plan(plan, segment_args))
    print(f"STOP-AND-REPORT {segment}: status={status} out={out_dir}")
    print(plan["stop_and_report"])
    return status


# ---------------------------------------------------------------------------
# 离线模式：plan-only / preflight / self-test
# ---------------------------------------------------------------------------
def run_plan_only(args: argparse.Namespace, plans: dict[str, dict[str, Any]]) -> int:
    for segment, plan in plans.items():
        validate_plan(plan)
        print(
            f"{segment}: {plan['title']} | states={plan['counts']['states']} "
            f"frames={plan['counts']['frames']} by_kind={plan['counts']['by_kind']} "
            f"window={plan['window']} exposure_lock_ms={plan['exposure_lock_ms']}"
        )
        if args.out is not None:
            target = args.out.resolve() / segment / PLAN_NAME
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"  wrote {target}")
    print("plan-only 完成：未 import 相机/SLM SDK、未加设备锁、未建采集目录、未碰设备")
    return 0


def run_preflight(args: argparse.Namespace) -> int:
    """纯离线清单：输入只读哈希、设备前提、目录命名、每段停止汇报点。"""
    release = check_release_marker(args.r3_release_marker)
    inputs: dict[str, Any] = {}
    for label, path in (
        ("design", args.design.resolve()),
        ("blocks_budget_csv", args.blocks_budget_csv.resolve()),
    ):
        if path.is_file():
            inputs[label] = {"path": str(path), "sha256": _sha256(path), "read_only": True}
        else:
            inputs[label] = {"path": str(path), "sha256": None, "read_only": None, "missing": True}
    source_run8 = _ROOT / "data/capture/run8_e1e2e3_20261207T130948Z/manifest.json"
    inputs["run8_manifest_reference"] = (
        {"path": str(source_run8), "sha256": _sha256(source_run8), "read_only": True}
        if source_run8.is_file()
        else {"path": str(source_run8), "sha256": None, "read_only": None, "missing": True}
    )

    document = {
        "schema": f"{SCHEMA}/preflight",
        "generated_at_utc": _utc_now(),
        "r3_release": release,
        "inputs": inputs,
        "checks": [
            "r3 同参重采已释放设备，且 lead 已明确下达启动指令（两者缺一不可）",
            "SLM #1 相邻 open/close 间隔 ≥200 s（排队场景 --post-acquire-delay-s 210）",
            "设备锁已获取，面板双读门通过后再开采集设备",
            "每段输出目录为全新路径（默认 <run_root>/<SEGMENT_SUBDIR>），绝不覆盖旧目录",
            "设计/预算/manifest 输入只读，SHA-256 已记入本文件",
            "曝光锁 0.08 ms，与 run8/run7 同窗口同曝光；物理 2π 灰度由设备动态读取",
            "每段采集后立即 stop-and-report：先跑 raw_frozen，补偿只作 diagnostic_only",
            "失败处置：-1000/-10002 立即中止不重试，交人工复位（见 hardware_discipline.md）",
        ],
        "segment_order": [
            {
                "segment": segment,
                "subdirectory": SEGMENT_SUBDIR[segment],
                "title": SEGMENT_TITLE[segment],
                "stop_after": True,
            }
            for segment in SEGMENTS
        ],
        "device_touched": False,
    }
    if args.out is not None:
        target = args.out.resolve() / PREFLIGHT_NAME
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"wrote {target}")
    for check in document["checks"]:
        print(f"preflight: {check}")
    print(f"preflight: r3_release_ok={release['ok']}（{release['reason']}）")
    print("preflight 完成：纯离线，未碰设备")
    return 0


def self_test(args: argparse.Namespace) -> int:
    """离线原语自检：四段计划可构造、探针生成器覆盖全部 kind、Zernike RMS 归一。"""
    plans = build_all_plans(args)
    for segment, plan in plans.items():
        validate_plan(plan)
        generator = make_probes(plan)
        grid = 8
        rows = list(generator(grid, 0, int(args.seed), (64, 128), None))
        if len(rows) != len(plan["items"]):
            raise SystemExit(f"{segment}: 探针生成器产出 {len(rows)} 项与计划不符")
        labels = [row[0] for row in rows]
        if labels != [str(item["label"]) for item in plan["items"]]:
            raise SystemExit(f"{segment}: 探针标签顺序与计划不符")
        for _, _, phase in rows:
            array = np.asarray(phase)
            if array.shape != (grid, grid) or not np.all(np.isfinite(array)):
                raise SystemExit(f"{segment}: 探针相位非有限或形状错误")
    # ±符号逐像素相反（zernike 与 direction 共用的契约）
    c3 = plans["C3"]
    positive = next(item for item in c3["items"] if item.get("kind") == "zernike" and item.get("sign") == 1)
    negative = next(
        item
        for item in c3["items"]
        if str(item["label"]) == str(positive["label"]).replace("_p0_+", "_p1_-")
    )
    rows = list(make_probes(c3)(8, 0, int(args.seed), (64, 128), None))
    by_label = {row[0]: np.asarray(row[2]) for row in rows}
    np.testing.assert_allclose(by_label[negative["label"]], -by_label[positive["label"]])
    print("self-test PASS: 4 段计划 + 全 kind 探针生成 + Zernike ±相位逐像素相反")
    print("self-test 完成：未 import 相机/SLM SDK、未碰设备")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true", help="默认：只构造+自检计划")
    mode.add_argument("--preflight", action="store_true", help="纯离线清单 + 输入哈希")
    mode.add_argument("--preverify-only", action="store_true", help="只做 SN 枚举+开关（碰相机）")
    mode.add_argument("--execute", action="store_true", help="执行单段采集（碰设备）")
    mode.add_argument("--self-test", action="store_true", help="离线原语自检")

    parser.add_argument("--segment", choices=SEGMENTS, help="--execute 的段（C1/C2/C3/C4）")
    parser.add_argument("--out", type=Path, help="输出根目录（plan-only/preflight 可写元数据）")
    parser.add_argument("--design", type=Path, default=Path(DESIGN_DEFAULT), help="方向设计 JSON")
    parser.add_argument(
        "--blocks-budget-csv", type=Path, default=Path(BLOCKS_CSV_DEFAULT), help="C2 逐探针帧预算"
    )
    parser.add_argument("--names", nargs="+", default=["E1", "E2", "E3"], metavar="NAME")
    parser.add_argument("--blocks", type=int, default=C2_BLOCKS, help="C2 ABBA 块数")
    parser.add_argument("--references", type=int, default=C2_REFERENCES, help="C2 会话内参考数")
    parser.add_argument("--frames", type=int, default=37, help="C2 统一基线帧数（预算 CSV 缺失时兜底）")
    parser.add_argument("--grid", type=int, default=128, help="控制网格尺寸")
    parser.add_argument("--seed", type=int, default=120122)
    parser.add_argument("--camera", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0, help="枚举下标（不作身份依据）")
    parser.add_argument("--bit-depth", type=int, default=12)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--exposure-max-steps", type=int, default=6)
    parser.add_argument("--exposure-ms", type=float, default=None)
    parser.add_argument("--exposure-lock-ms", type=float, default=EXPOSURE_LOCK_MS)
    parser.add_argument("--dataset-workers", type=int, default=1)
    parser.add_argument("--dataset-compresslevel", type=int, default=6)
    parser.add_argument("--wait-until-idle", type=float, default=0.0)
    parser.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    parser.add_argument(
        "--r3-release-marker", type=Path, default=None,
        help="r3 同参重采释放确认文件（preverify-only/execute 必须提供且声明已释放）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not (
        args.plan_only or args.preflight or args.preverify_only or args.execute or args.self_test
    ):
        args.plan_only = True

    if args.preflight:
        return run_preflight(args)
    if args.preverify_only:
        return run_preverify(args, check_release_marker(args.r3_release_marker))
    if args.execute:
        release = check_release_marker(args.r3_release_marker)
        if not release["ok"]:
            print(f"REFUSE: {release['reason']}；未接触设备", file=sys.stderr)
            return 2
        plans = build_all_plans(args)
        segment = str(args.segment)
        if segment not in plans:
            print(f"REFUSE: 未知段 {segment}", file=sys.stderr)
            return 2
        return execute_segment(args, plans[segment], release)

    # plan-only / self-test：构造全部计划（纯离线）
    plans = build_all_plans(args)
    if args.self_test:
        return self_test(args)
    return run_plan_only(args, plans)


if __name__ == "__main__":
    raise SystemExit(main())
