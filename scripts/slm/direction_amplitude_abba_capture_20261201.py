# -*- coding: utf-8 -*-
"""同方向多幅值 ABBA 采集（2026-12-01）：E1/E2/E3 × 3 档幅值 × 2 块 × (+ - - +)。

为什么这样采
------------
复核文本 §6 E1 要求回答「同一方向在不同幅值上的差分响应是否仍与模型同向、同尺度」。
``direction_abba_20261201`` 只采了**单幅值**（每方向按设计幅值 ``amp_rad`` 定一个
工作点），因此 ``β`` 只有一个点，无法判断「幅值变化时 β 是否漂移」；也无法把
「模型线性预测能不能外推到更大步长」与「器件在更大步长上饱和/串扰」分开。

本脚本固定**方向基**（``zernike_coefficients`` 为单位化方向），只扫幅值：
每个方向 × 每个幅值采 2 块，每块按 ABBA 回文 ``(+ - - +)`` 紧邻交替，块间配对
按回文抵消慢漂移。幅值点默认 ``0.03 / 0.06 / 0.09 rad``，覆盖设计
``amp_bounds_rad=[0.03, 0.10]`` 的下半段到中段——**不**外推到 ``>0.10``：超出
设计验证区间的点即使算出来也不得写进结论。

探针预算（默认配置，**总数固定**）
----------------------------------
====================  ====  ==========
段                    状态  帧（×5）
====================  ====  ==========
reference_start          1       5
signed ramp（4×2）        8      40
方向主体 3×3×2×4        72     360
会话内 flat 参考          4      20
reference_end            1       5
**合计**              **86**  **430**
====================  ====  ==========

18 个「方向 × 幅值 × 块」单元的先后顺序用 ``--seed``（默认 ``120122``）打乱，
**块内 4 位顺序不打乱**（ABBA 回文是配对口径的一部分，打乱就破坏配对）。

暗场
----
本脚本**不采暗场**。暗场须由操作员遮挡光路后另跑::

    python scripts/slm/capture_dark_flat_baselines.py --condition dark

且必须与本次采集**同一曝光档**。逐探针曝光阶梯会让曝光跨探针漂移
（2026-12-01 run1 就混了 0.066/0.141/0.074 ms），一个暗场只能覆盖其中一档；
要「一个暗场覆盖全部探针」，采集时加 ``--exposure-lock-ms auto``（在
``reference_start`` 落定后全会话锁死同一曝光，``manifest.json`` 的
``exposure_lock`` 块给出锁值），暗场再按该锁值采一次即可。没有同曝光暗场时，
离线判读的能量段一律 ``available=false``，
不得套用历史批次的值（``docs/dev/unified_shaping_measurement_standard_20261201.md``
§3.3）。

设备纪律
--------
默认 plan-only：不 import 相机/SLM SDK、不加设备锁、不建输出目录。``--execute``
才打开设备，且**一次会话只 open/close 一次**（由 ``capture.capture`` 负责）。

* 取不到设备锁 → 打印「未接触设备」并以 ``2`` 退出；
* 相机/SLM 返回 ``-10002``（未找到 USB 设备）或 ``-1000`` → **立即中止、不自动
  重试**（反复 open 会继续压驱动板），按 ``docs/dev/hardware_discipline.md`` 交人工复位；
* 排队接在别的硬件会话后面时，``--wait-until-idle`` 只保证「拿到锁再开设备」，
  不保证两次 SLM open/close 的间隔；SLM #1 背靠背间隔 <200 s 会假死，故排队场景
  必须再加 ``--post-acquire-delay-s 210``（持锁空等）。采集前的面板双读门本身
  也要 open/close 一次（只读），所以该空等在**门前后各做一次**（探针→门、
  门→采集各一个 ≥200 s 边界），总等待 ≈ 2 × 设定值。

用法::

    python scripts/slm/direction_amplitude_abba_capture_20261201.py \
        --design report/shape_trials/direction_abba_20261201/direction_design.json
    python scripts/slm/direction_amplitude_abba_capture_20261201.py --design <json> --out <dir> --execute
    python scripts/slm/direction_amplitude_abba_capture_20261201.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ao_shaping.tools.slm.transfer import capture
from ao_shaping.utils.wavefront.zernike_utils import generate_zernike_phase

PLAN_NAME = "probe_plan.json"
LOCK_EVIDENCE_NAME = "device_lock.json"
PANEL_GATE_NAME = "panel_gate.json"
SCHEMA = "direction_amplitude_abba_capture/1"

#: 采集前的面板双读门（``scripts/slm/panel_double_read_gate_20261204.py``）。
#: 默认**常开**：判据 = 同一次 open 会话内连续两次只读面板态都 ``ok`` 且
#: ``addressing_fingerprint`` 逐位等于冻结基线（2026-11-28 基线）。
#: 不提供关闭开关 —— 门是预注册判据，不是可调阈值。
PANEL_GATE_SCRIPT = "panel_double_read_gate_20261204.py"
PANEL_GATE_BASELINE = (
    "c1a9af4154973dea5b9d30bb7fea25b8d8e52344818e40bdf29ee0a644117152"
)

#: ABBA 回文：块内 4 个探针紧邻交替。
SIGN_PATTERN: tuple[int, ...] = (1, -1, -1, 1)

#: 方向段默认值；``--names`` / ``--amps`` 可改。
DEFAULT_NAMES: tuple[str, ...] = ("E1", "E2", "E3")
DEFAULT_AMPS: tuple[float, ...] = (0.03, 0.06, 0.09)
DEFAULT_SEED = 120122
DEFAULT_REFERENCES = 4

#: 标定段的带符号斜坡：与 ``capture.probes`` 的构造逐项一致。
RAMP_AXES: tuple[str, ...] = ("x", "y")
RAMP_PERIODS: tuple[int, ...] = (64, 128)
RAMP_SIGNS: tuple[int, ...] = (-1, 1)

#: 设计文件里的幅值验证区间；超出时 plan 打 WARNING，``--execute`` 需显式放行。
DEFAULT_AMP_BOUNDS: tuple[float, float] = (0.03, 0.10)


def _utc_now() -> str:
    """返回微秒精度的 UTC 时间戳字符串。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def load_design(path: Path) -> dict[str, Any]:
    """读入方向设计 JSON，并校验采集与判读所需的字段。"""
    if not path.is_file():
        raise SystemExit(f"设计文件不存在: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"设计文件无法解析: {path} ({exc})") from exc
    directions = doc.get("directions")
    if not isinstance(directions, list) or not directions:
        raise SystemExit(f"{path}: 缺少非空 directions")
    for direction in directions:
        coefficients = direction.get("zernike_coefficients")
        if not isinstance(coefficients, list) or len(coefficients) != 7:
            raise SystemExit(
                f"{path}: {direction.get('name')} 的 zernike_coefficients 必须是 7 项"
            )
        if float(direction.get("amp_rad", 0.0)) <= 0.0:
            raise SystemExit(f"{path}: {direction.get('name')} 的 amp_rad 必须为正")
    if "crop_origin_xy" not in doc or "crop" not in doc:
        raise SystemExit(f"{path}: 缺少 crop_origin_xy / crop")
    if not path.with_suffix(".npz").is_file():
        raise SystemExit(f"{path}: 同名 .npz（predicted_diff）不存在")
    return doc


def choose_directions(
    doc: dict[str, Any], names: list[str] | None
) -> list[dict[str, Any]]:
    """按 ``--names`` 过滤方向；默认取设计里的全部方向。"""
    directions = [dict(item) for item in doc["directions"]]
    if not names:
        return directions
    wanted = [name.strip() for name in names if name.strip()]
    by_name = {str(item["name"]): item for item in directions}
    missing = [name for name in wanted if name not in by_name]
    if missing:
        raise SystemExit(f"设计中找不到方向: {missing}")
    return [by_name[name] for name in wanted]


def amp_tag(amp: float) -> str:
    """幅值在标签里的固定写法：``0.030``（3 位小数，含前导 ``amp`` 分隔）。"""
    return f"{float(amp):.3f}"


def direction_phase(
    direction: dict[str, Any], amp_rad: float, grid: int
) -> np.ndarray:
    """把方向基 Zernike 系数乘上幅值，合成为 ``grid × grid`` 相位图。

    ``amp_rad`` 可正可负：``-amp`` 给出的相位是 ``+amp`` 的逐像素相反数
    （线性叠加，无 nan 项时精确成立）。
    """
    coefficients = {
        int(index) + 5: float(amp_rad) * float(value)
        for index, value in enumerate(direction["zernike_coefficients"])
    }
    phase = generate_zernike_phase(coefficients, (grid, grid))
    return np.nan_to_num(np.asarray(phase, dtype=np.float32), nan=0.0)


def block_label(name: str, amp: float, block: int, step: int, sign: int) -> str:
    """主体探针标签：``a{E1}_amp0.030_b01_p0_+``。

    ``p{step}`` 是块内位次（0..3）；ABBA 回文里符号会重复（``+ - - +``），
    只靠 ``(方向, 幅值, 块, 符号)`` 不足以唯一标识探针。
    """
    return (
        f"a{name}_amp{amp_tag(amp)}_b{block:02d}_p{step}_"
        f"{'+' if sign > 0 else '-'}"
    )


def block_labels(name: str, amp: float, block: int) -> list[str]:
    """某方向某幅值某块的 4 个标签（顺序即 ``SIGN_PATTERN``）。"""
    return [
        block_label(name, amp, block, step, sign)
        for step, sign in enumerate(SIGN_PATTERN)
    ]


def cell_key(name: str, amp: float, block: int) -> str:
    """18 个「方向 × 幅值 × 块」单元的稳定标识（仅用于打乱与记录）。"""
    return f"{name}@{amp_tag(amp)}#b{block:02d}"


def amplitude_out_of_range(
    doc: dict[str, Any], amps: list[float]
) -> list[float]:
    """返回超出设计 ``amp_bounds_rad`` 的幅值（默认 ``[0.03, 0.10]``）。"""
    bounds = doc.get("amp_bounds_rad", list(DEFAULT_AMP_BOUNDS))
    low, high = float(bounds[0]), float(bounds[1])
    return [float(amp) for amp in amps if not low <= float(amp) <= high]


def _calibration_items() -> list[dict[str, Any]]:
    """``reference_start`` + 8 个带符号斜坡（照抄 ``capture.probes`` 的构造）。"""
    items: list[dict[str, Any]] = [
        {
            "kind": "reference",
            "label": "reference_start",
            "split": "calibration",
            "role": "start",
        }
    ]
    for axis in RAMP_AXES:
        for period in RAMP_PERIODS:
            for sign in RAMP_SIGNS:
                items.append(
                    {
                        "kind": "ramp",
                        "label": f"ramp_{axis}_{period}_{sign}",
                        "split": "calibration",
                        "axis": axis,
                        "period": int(period),
                        "sign": int(sign),
                    }
                )
    return items


def build_probe_plan(
    doc: dict[str, Any],
    directions: list[dict[str, Any]],
    amps: list[float],
    *,
    blocks: int = 2,
    references: int = DEFAULT_REFERENCES,
    frames: int = 5,
    seed: int = DEFAULT_SEED,
    frames_by_label: dict[str, int] | None = None,
    frames_budget_source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造完整的固定探针计划（含打乱后的单元顺序与会话内参考）。

    顺序：``reference_start`` → 8 ramp → 主体 72 状态（18 单元按 ``seed`` 打乱，
    ``references`` 个 flat 参考按等距插入）→ ``reference_end``。块内 4 位顺序
    **不**打乱。

    ``frames_by_label`` 为**可选**逐探针帧数预算（label → 帧数）：不传时行为与
    历史完全一致（每个探针统一 ``frames`` 帧，计划里不出现 ``frames_by_label``）；
    传了则给每个探针写 ``frames`` 字段，并要求**覆盖全部探针标签**（缺项直接报错，
    不静默回落成统一帧数）。``frames_budget_source`` 是预算出处（来源文件与取值
    口径），只进计划与 config，供审计回溯。
    """
    if blocks < 2:
        raise SystemExit("--blocks 至少为 2（两块一致性判据需要）")
    if frames < 2:
        raise SystemExit("--frames 至少为 2（噪声需帧间散布）")
    if references < 0:
        raise SystemExit("--references 不能为负")
    if not directions:
        raise SystemExit("没有可采方向")
    if not amps:
        raise SystemExit("--amps 不能为空")

    cells = [
        (str(direction["name"]), float(amp), block)
        for direction in directions
        for amp in amps
        for block in range(1, blocks + 1)
    ]
    order = list(range(len(cells)))
    np.random.default_rng(int(seed)).shuffle(order)

    # 等距插入会话内 flat 参考：第 k 个参考落在 ceil((k+1)*C/(R+1)) 个单元之后。
    insert_after: dict[int, list[int]] = {}
    n_cells = len(cells)
    for index in range(1, references + 1):
        position = int(round(index * n_cells / (references + 1)))
        position = max(0, min(n_cells, position))
        insert_after.setdefault(position, []).append(index)

    items: list[dict[str, Any]] = _calibration_items()
    for position in range(n_cells + 1):
        for reference_index in insert_after.get(position, []):
            items.append(
                {
                    "kind": "reference",
                    "label": f"reference_mid{reference_index:02d}",
                    "split": "calibration",
                    "role": "mid",
                }
            )
        if position == n_cells:
            break
        name, amp, block = cells[order[position]]
        for step, sign in enumerate(SIGN_PATTERN):
            items.append(
                {
                    "kind": "direction",
                    "label": block_label(name, amp, block, step, sign),
                    "split": "test",
                    "name": name,
                    "amp": float(amp),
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

    labels = [str(item["label"]) for item in items]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise SystemExit(f"探针标签重复: {duplicates}")

    states = len(items)

    # 逐探针帧数预算（可选）：不传 = 历史统一 ``frames``；传了必须覆盖全部标签。
    if frames_by_label is not None:
        wanted = {str(item["label"]) for item in items}
        have = {str(key) for key in frames_by_label}
        missing = sorted(wanted - have)
        if missing:
            raise SystemExit(
                f"帧数预算未覆盖这些探针标签（共 {len(missing)} 个）: {missing[:8]}"
            )
        for item in items:
            item["frames"] = int(frames_by_label[str(item["label"])])
    total_frames = sum(int(item.get("frames", frames)) for item in items)

    result = {
        "schema": SCHEMA,
        "directions": [
            {
                "name": str(direction["name"]),
                "kind": str(direction.get("kind", "")),
                "design_amp_rad": float(direction["amp_rad"]),
                # make_probes 只拿得到 plan，因此把 7 项基系数一并写进计划，
                # 保证「计划文件自洽」——不依赖重新读设计文件。
                "zernike_coefficients": [
                    float(value) for value in direction["zernike_coefficients"]
                ],
            }
            for direction in directions
        ],
        "amps": [float(amp) for amp in amps],
        "blocks": int(blocks),
        "frames": int(frames),
        "seed": int(seed),
        "reference_count": int(references),
        "cell_order": [
            cell_key(*cells[index]) for index in order
        ],
        "insert_after": {str(key): value for key, value in insert_after.items()},
        "items": items,
        "counts": {
            "states": states,
            # 有逐探针预算时等于各探针帧数之和，否则就是 states×frames。
            "frames": total_frames,
            "direction_states": len(cells) * len(SIGN_PATTERN),
            "calibration_states": states - len(cells) * len(SIGN_PATTERN),
        },
        "amp_bounds_rad": [
            float(value)
            for value in doc.get("amp_bounds_rad", list(DEFAULT_AMP_BOUNDS))
        ],
        "outside_range_amps": amplitude_out_of_range(doc, [float(a) for a in amps]),
        "dark_field": {
            "captured_here": False,
            "reason": "暗场另走 scripts/slm/capture_dark_flat_baselines.py --condition dark",
            "requirement": "必须与本次采集同一曝光档；无同曝光暗场时能量段不可判定",
        },
    }

    # 逐探针预算只在真正给了预算时才进计划：无预算时计划里**没有**这两个键，
    # 与 HEAD 行为逐字节一致。
    if frames_by_label is not None:
        result["frames_by_label"] = {
            str(item["label"]): int(item["frames"]) for item in items
        }
        result["frames_budget_source"] = frames_budget_source
    return result


def validate_counts(plan: dict[str, Any], frames: int) -> None:
    """打印并断言探针预算。

    无逐探针预算时：``counts.frames`` 必须等于 ``states × frames``（历史口径）。
    有预算时：``counts.frames`` 必须等于各探针 ``frames`` 之和，``frames`` 参数
    只作统一基线，不再参与断言。
    """
    counts = plan["counts"]
    states = int(counts["states"])
    total_frames = int(counts["frames"])
    if states != len(plan["items"]):
        raise SystemExit(
            f"plan 自检 FAIL: counts.states={states} 与 items 长度 {len(plan['items'])} 不符"
        )
    per_state = [
        int(item["frames"]) for item in plan["items"] if "frames" in item
    ]
    expected = sum(per_state) if per_state else states * int(frames)
    if total_frames != expected:
        raise SystemExit(
            f"plan 自检 FAIL: counts.frames={total_frames} 与探针帧数之和 {expected} 不符"
        )
    if per_state:
        print(
            f"states={states} frames={total_frames} "
            f"frames_per_state min={min(per_state)} max={max(per_state)} "
            f"distinct={sorted(set(per_state))}"
        )
    else:
        print(
            f"states={states} frames={total_frames} frames_per_state={int(frames)}"
        )
    canonical = (
        tuple(plan["amps"]) == DEFAULT_AMPS
        and len(plan["directions"]) == 3
        and int(plan["blocks"]) == 2
        and int(plan["reference_count"]) == DEFAULT_REFERENCES
        and int(plan["frames"]) == 5
    )
    if canonical:
        if states != 86 or total_frames != 430:
            raise SystemExit(
                f"plan 自检 FAIL: 默认配置应为 86 状态 / 430 帧，实得 {states} / {total_frames}"
            )
        print("plan 自检 OK: 1+8+72+4+1 = 86 个有光状态，×5 帧 = 430 帧")


def make_probes(plan: dict[str, Any]):
    """返回替换 ``capture.probes`` 的生成器工厂（固定计划，无自适应）。"""
    directions = {str(item["name"]): item for item in plan["directions"]}

    def probes(size: int, count: int, seed: int, periods=(64, 128)):
        del count, seed, periods  # 计划由本生成器决定
        yy, xx = np.mgrid[:size, :size] * (1920.0 / size)
        for item in plan["items"]:
            kind = str(item["kind"])
            if kind == "reference":
                yield item["label"], "calibration", np.zeros((size, size), np.float32)
                continue
            if kind == "ramp":
                coord = xx if item["axis"] == "x" else yy
                phase = int(item["sign"]) * 2.0 * np.pi * coord / float(item["period"])
                yield item["label"], "calibration", phase.astype(np.float32)
                continue
            direction = directions[str(item["name"])]
            phase = direction_phase(direction, float(item["amp"]), size)
            yield item["label"], "test", phase if int(item["sign"]) > 0 else -phase

    return probes


def _load_probe_arrays(
    out_dir: Path, row: dict[str, Any], origin: tuple[int, int], crop: int
) -> tuple[np.ndarray, np.ndarray]:
    """返回（单位曝光均值图, 均值图的逐像素方差图）。"""
    with np.load(out_dir / str(row["file"])) as state:
        raw = np.asarray(state["raw_frames"], dtype=np.float64)
    y0, x0 = int(origin[1]), int(origin[0])
    box = raw[:, y0 : y0 + crop, x0 : x0 + crop] / float(row["exposure_ms"])
    mean = box.mean(axis=0)
    if box.shape[0] > 1:
        var_of_mean = box.var(axis=0, ddof=1) / box.shape[0]
    else:
        var_of_mean = np.zeros_like(mean)
    return mean, var_of_mean


def measure_block(
    out_dir: Path,
    rows: list[dict[str, Any]],
    labels: list[str],
    predicted: np.ndarray,
    origin: tuple[int, int],
    crop: int,
) -> dict[str, Any]:
    """用 4 个已落盘探针算一块的差分 RMS / 噪声 / SNR / 与预测的余弦。

    差分 = 两个 ``+`` 的均值 − 两个 ``-`` 的均值，全部按 ``exposure_ms`` 归一成
    ``counts / ms``。噪声取 4 个探针「均值图的逐像素方差」（逐帧方差 / 帧数）的
    平均后开方取 RMS——这正是 ABBA 差分的严格传播（``(1/4)Σv``），不比差分噪声
    乐观 ``sqrt(2)``。在线判读与离线判读共用这一口径。
    """
    by_label = {str(row.get("label")): row for row in rows}
    picked = [by_label[label] for label in labels if label in by_label]
    if len(picked) != len(labels):
        return {"status": "incomplete", "found": len(picked), "expected": len(labels)}
    images: list[np.ndarray] = []
    variances: list[np.ndarray] = []
    for row in picked:
        mean, var_of_mean = _load_probe_arrays(out_dir, row, origin, crop)
        images.append(mean)
        variances.append(var_of_mean)
    signs = np.asarray([1.0 if label.endswith("+") else -1.0 for label in labels])
    plus = np.mean([img for img, sign in zip(images, signs) if sign > 0], axis=0)
    minus = np.mean([img for img, sign in zip(images, signs) if sign < 0], axis=0)
    diff = plus - minus
    diff_var = np.mean(variances, axis=0)
    diff_rms = float(np.sqrt(np.mean(diff**2)))
    noise_rms = float(np.sqrt(np.mean(diff_var)))
    snr = diff_rms / noise_rms if noise_rms > 0 else float("inf")
    pred = np.asarray(predicted, dtype=np.float64).reshape(diff.shape)
    denom = float(np.linalg.norm(diff) * np.linalg.norm(pred))
    cosine = float(diff.ravel() @ pred.ravel() / denom) if denom > 0 else float("nan")
    return {
        "status": "ok",
        "diff_rms": diff_rms,
        "noise_rms": noise_rms,
        "diff_snr": snr,
        "cosine_vs_predicted": cosine,
        "probe_labels": list(labels),
        "probe_files": [str(row["file"]) for row in picked],
        "exposure_ms": [float(row["exposure_ms"]) for row in picked],
        "measured_at_utc": _utc_now(),
    }


def _load_design_predicted(path: Path) -> dict[str, np.ndarray]:
    """读同名 ``.npz``，返回按方向名索引的预测差分（counts/ms，设计幅值下）。"""
    bundle_path = path.with_suffix(".npz")
    with np.load(bundle_path) as state:
        names = [str(value) for value in state["direction_names"]]
        stack = np.asarray(state["predicted_diff"], dtype=np.float64)
    if stack.shape[0] != len(names):
        raise SystemExit(f"{bundle_path}: predicted_diff 与 direction_names 数量不符")
    return {name: stack[index] for index, name in enumerate(names)}


def residual_processes(module_name: str = "SLMFunc.dll") -> dict[str, Any]:
    """检查是否仍有**其他**进程装载 ``SLMFunc.dll``（排除本进程）。"""
    try:
        completed = subprocess.run(
            ["tasklist", "/m", module_name, "/fo", "csv", "/nh"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception as exc:  # pragma: no cover - 依赖外部命令
        return {"count": None, "processes": [], "error": f"{type(exc).__name__}: {exc}"}
    if completed.returncode != 0:
        return {
            "count": None,
            "processes": [],
            "error": f"tasklist exit {completed.returncode}: {completed.stderr.strip()}",
        }
    processes: list[dict[str, Any]] = []
    for row in csv.reader(completed.stdout.splitlines()):
        if len(row) < 2:
            continue
        try:
            pid = int(row[1])
        except ValueError:
            continue
        if pid != os.getpid():
            processes.append({"image": row[0], "pid": pid})
    return {"count": len(processes), "processes": processes, "error": None}


def report_release(module_name: str = "SLMFunc.dll") -> dict[str, Any]:
    """结束后报告 ``slm_released`` 与 ``residual_processes``。

    ``capture.capture`` 在自身 ``finally`` 关闭设备；本脚本以「除本进程外无进程
    装载 ``SLMFunc.dll``」作为 released 的证据（与 ``panel_state_dump_20261128``
    同口径）。``count`` 取不到时为 ``None``，不伪造成 ``True``。
    """
    residual = residual_processes(module_name)
    count = residual.get("count")
    slm_released = None if count is None else int(count) == 0
    print(f"slm_released={slm_released}")
    print(f"residual_processes={count}")
    return {"slm_released": slm_released, "residual_processes": residual}


def _abort_is_device_unreachable(exc: BaseException) -> bool:
    """``-10002``（未找到 USB 设备）或 ``-1000`` 一律判为设备层故障，不重试。"""
    message = str(exc)
    return "-10002" in message or "-1000" in message


def _write_lock_evidence(
    out_dir: Path,
    *,
    wait_budget_s: float,
    device_wait: dict[str, object],
    lock_record: dict[str, object],
    release: dict[str, Any] | None,
) -> None:
    """写 ``device_lock.json``：等待、持有、释放与残留进程证据。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "schema": f"{SCHEMA}/device_lock/1",
        "generated_at_utc": _utc_now(),
        "wait_budget_s": float(wait_budget_s),
        "device_wait": device_wait,
        "lock": lock_record,
        "release": release,
    }
    (out_dir / LOCK_EVIDENCE_NAME).write_text(
        json.dumps(document, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def _load_panel_gate_module() -> Any:
    """加载面板双读门模块（按路径加载，避免 ``scripts`` 包不在 sys.path 时失效）。"""
    spec = importlib.util.spec_from_file_location(
        "_direction_abba_panel_gate",
        Path(__file__).resolve().with_name(PANEL_GATE_SCRIPT),
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {PANEL_GATE_SCRIPT!r}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_panel_gate(
    *,
    slm_number: int,
    wait_until_idle_s: float,
) -> tuple[dict[str, Any], int]:
    """跑面板双读门；返回 ``(门文档, 退出码)``（**不**写盘，由调用方决定落点）。

    门**常开**（无关闭开关）：同一次 open 会话内连续两次只读面板态都须
    ``overall_status == "ok"`` 且 ``addressing_fingerprint`` 逐位等于冻结基线。
    门失败 ⇒ 采集中止（调用方负责释放设备锁并落证据）。

    只读：门复用 ``panel_state_dump_20261128`` 的只读原语，不写面板。
    """
    gate = _load_panel_gate_module()
    document, exit_code = gate.run_gate(
        slm_number=int(slm_number),
        max_table=gate.FROZEN_MAX_TABLE,
        wait_until_idle_s=float(wait_until_idle_s),
        gap_s=gate.DEFAULT_GAP_S,
        baseline=PANEL_GATE_BASELINE,
    )
    return document, int(exit_code)


def _write_panel_gate_evidence(out_dir: Path, document: dict[str, Any]) -> None:
    """写 ``panel_gate.json``（与 ``device_lock.json`` 并列）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / PANEL_GATE_NAME).write_text(
        json.dumps(document, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def iterate_plan(plan: dict[str, Any], args: argparse.Namespace) -> int:
    """``--execute`` 路径：设备锁 → 排队空等 → 打补丁采集 → 释放与报告。"""
    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.kernels.device_mutex import wait_until_idle as wait_devices

    lock = None
    device_wait: dict[str, object] = {
        "budget_s": 0.0,
        "status": "skipped",
        "waited_s": 0.0,
        "own_process_tree": False,
        "holder_pid": None,
        "holder_cmdline": None,
        "detail": "waiting disabled (--wait-until-idle 0)",
        "remedy": "",
    }
    verdict = None
    if args.wait_until_idle > 0:
        wait_kwargs: dict[str, object] = {
            "slm_number": args.slm_number,
            "cam_id": args.cam_id,
            "cam_type": args.camera,
            "own_paths": [Path(__file__).resolve()],
        }
        if args.exposure_ms is not None:
            wait_kwargs["exposure_ms"] = float(args.exposure_ms)
        verdict = wait_devices(args.wait_until_idle, **wait_kwargs)
        device_wait = {
            "budget_s": float(args.wait_until_idle),
            "status": verdict.status,
            "waited_s": round(verdict.waited_s, 3),
            "own_process_tree": verdict.holder_is_me,
            "holder_pid": verdict.holder.pid if verdict.holder is not None else None,
            "holder_cmdline": (
                verdict.holder.cmdline if verdict.holder is not None else None
            ),
            "detail": getattr(verdict, "detail", ""),
            "remedy": getattr(verdict, "remedy", ""),
        }

    try:
        # wait_until_idle 放行时已持锁, 直接复用 (新建对象会因同进程
        # _LOCAL_HOLDERS 注册而被判「被占」); 未走 wait 时才新建抢锁。
        if (
            verdict is not None
            and verdict.ok
            and getattr(verdict, "lock", None) is not None
        ):
            lock = verdict.lock
        else:
            lock = DeviceLock.default()
            if not lock.acquire(timeout=0.0):
                print(
                    "未接触设备: device lock could not be acquired right after the idle wait"
                )
                report_release()
                return 2
    except Exception as exc:  # pragma: no cover - 面向操作者的保护
        print(f"未接触设备: 设备锁获取失败 ({type(exc).__name__}: {exc})")
        report_release()
        return 2

    lock_record: dict[str, object] = {
        "path": str(lock.path) if lock is not None else None,
        "held": lock.is_locked() if lock is not None else False,
        "acquired_utc": _utc_now(),
        "held_s": None,
        "released": None,
        "release_error": None,
    }

    def release_lock() -> None:
        """释放设备锁，并把持有/释放结果写进证据记录。"""
        if lock_record["acquired_utc"] is not None:
            lock_record["held_s"] = round(
                (
                    datetime.now(timezone.utc)
                    - datetime.fromisoformat(str(lock_record["acquired_utc"]))
                ).total_seconds(),
                3,
            )
        try:
            lock.release()
            lock_record["released"] = True
        except Exception as exc:  # pragma: no cover - 面向操作者的保护
            lock_record["release_error"] = repr(exc)
            print(f"WARNING: device lock release failed: {repr(exc)}", file=sys.stderr)
        finally:
            lock_record["released_utc"] = _utc_now()

    # 硬件纪律（相邻 SLM open/close 间隔 ≥200 s）：``wait_until_idle`` 的内置
    # 探针刚 open/close 过 SLM #1，门自己还要 open/close 一次 —— 门**前后**各
    # 有一个「相邻 open」边界。``--post-acquire-delay-s`` 因此要在这两处各空等
    # 一次（门后那一次见下面既有代码），否则探针→门或门→采集会背靠背开设备，
    # 把驱动板打到假死。``--wait-until-idle 0`` 时没有探针，门前不必空等。
    if args.wait_until_idle > 0 and args.post_acquire_delay_s > 0:
        print(
            f"持锁空等 {args.post_acquire_delay_s:.1f}s 再跑面板双读门"
            "（等待探针刚 close SLM：SLM #1 背靠背 open/close <200 s 会假死）"
        )
        time.sleep(float(args.post_acquire_delay_s))

    # 面板双读门（常开）：在采集第一次开设备之前复核面板寻址态。
    # 门失败 ⇒ 中止采集，落 ``panel_gate.json`` 后释放设备锁退出。
    try:
        gate_document, gate_exit = run_panel_gate(
            slm_number=int(args.slm_number),
            wait_until_idle_s=float(args.wait_until_idle),
        )
    except Exception as exc:  # pragma: no cover - 面向操作者的保护
        print(
            f"ABORT: 面板双读门异常 ({type(exc).__name__}: {exc})；本次未开采集设备",
            file=sys.stderr,
        )
        release_lock()
        report_release()
        return 2

    if gate_exit != 0:
        print(
            f"ABORT: 面板双读门未通过（exit={gate_exit}, "
            f"detail={gate_document.get('detail')}）；本次不进入采集",
            file=sys.stderr,
        )
        _write_panel_gate_evidence(args.out, gate_document)
        release_lock()
        release = report_release()
        _write_lock_evidence(
            args.out,
            wait_budget_s=args.wait_until_idle,
            device_wait=device_wait,
            lock_record=lock_record,
            release=release,
        )
        (args.out / PLAN_NAME).write_text(
            json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return gate_exit

    print("面板双读门通过（readout_1/2 指纹与冻结基线逐位一致）")

    if args.post_acquire_delay_s > 0:
        print(
            f"持锁空等 {args.post_acquire_delay_s:.1f}s 再开采集设备"
            "（门刚 close SLM：SLM #1 背靠背 open/close 间隔 <200 s 会假死）"
        )
        time.sleep(float(args.post_acquire_delay_s))

    namespace = SimpleNamespace(
        out=args.out,
        execute=True,
        camera=args.camera,
        cam_id=args.cam_id,
        bit_depth=args.bit_depth,
        slm_number=args.slm_number,
        grid=args.grid,
        ramp_periods=(64, 128),
        count=0,
        frames=args.frames,
        seed=args.seed,
        exposure_max_steps=args.exposure_max_steps,
        exposure_ms=args.exposure_ms,
        exposure_lock_ms=args.exposure_lock_ms,
        # 冻结稳定门 (判据 §3.1/§3.3): 默认开, 取冻结默认值; 稳定门只增丢弃帧,
        # 不改这边离线定好的 86×5 探针计划行数。``getattr`` 兜底让不携带这些
        # 字段的 namespace (历史调用方/测试替身) 行为与原来逐字节一致; 编排脚本
        # 可以注入, 但只允许**延长等待**, 不允许关掉或收紧判据。
        settle_gate=True,
        settle_n_stable=int(getattr(args, "settle_n_stable", capture.SETTLE_N_STABLE)),
        settle_tol=float(getattr(args, "settle_tol", capture.SETTLE_TOL)),
        settle_max_wait_s=float(
            getattr(args, "settle_max_wait_s", capture.SETTLE_MAX_WAIT_S)
        ),
        settle_discard=int(getattr(args, "settle_discard", capture.SETTLE_DISCARD)),
        save_dataset=True,
        dataset_workers=args.dataset_workers,
        dataset_compresslevel=args.dataset_compresslevel,
        device=None,
        checkpoint=None,
    )

    # 逐探针帧数预算（run8 编排用）：只有 plan 真带了预算才注入，否则 namespace 里
    # 根本没有这两个键 —— 历史调用方（无预算）的 config.json 与行为逐字节不变。
    if plan.get("frames_by_label") is not None:
        namespace.frames_by_label = plan["frames_by_label"]
        namespace.frames_budget_source = plan.get("frames_budget_source")

    release: dict[str, Any] | None = None
    status = 0
    try:
        with patch.object(capture, "probes", make_probes(plan)):
            capture.capture(namespace)
    except BaseException as exc:
        if _abort_is_device_unreachable(exc):
            print(
                f"ABORT: 设备层错误，立即中止且不重试: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            print(
                "按 docs/dev/hardware_discipline.md：停手、报给用户、人工复位"
                "（断电重上电 → 换 USB 口 → 等枚举 → 先跑只读 panel_state_dump）。",
                file=sys.stderr,
            )
            status = 2
        else:
            print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
            status = 1
    finally:
        release_lock()
        release = report_release()
        _write_lock_evidence(
            args.out,
            wait_budget_s=args.wait_until_idle,
            device_wait=device_wait,
            lock_record=lock_record,
            release=release,
        )
        _write_panel_gate_evidence(args.out, gate_document)
        (args.out / PLAN_NAME).write_text(
            json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return status


def self_test() -> int:
    """合成计划与探针，校验计数、标签、打乱稳定性、±相位与噪声解析值。

    不 import 相机/SLM SDK，不碰设备：只用 ``numpy`` 与设计文件的合成替身。
    """
    checks: list[str] = []
    grid = 32  # 32 足够验证相位正负与形状，且比 128 快得多
    rng = np.random.default_rng(20261201)
    coefficients = rng.normal(size=7)
    coefficients /= np.linalg.norm(coefficients)
    doc = {
        "directions": [
            {
                "name": name,
                "kind": "empirical_svd",
                "zernike_coefficients": (coefficients * (index + 1)).tolist(),
                "amp_rad": 0.03 + 0.01 * index,
            }
            for index, name in enumerate(DEFAULT_NAMES)
        ],
        "crop_origin_xy": [1164, 1040],
        "crop": 128,
        "amp_bounds_rad": [0.03, 0.10],
    }
    directions = choose_directions(doc, None)

    plan = build_probe_plan(
        doc,
        directions,
        list(DEFAULT_AMPS),
        blocks=2,
        references=DEFAULT_REFERENCES,
        frames=5,
        seed=DEFAULT_SEED,
    )
    validate_counts(plan, 5)
    assert plan["counts"]["states"] == 86, plan["counts"]
    assert plan["counts"]["frames"] == 430, plan["counts"]
    checks.append("计划计数：86 状态 / 430 帧；1+8+72+4+1")

    body = [item for item in plan["items"] if item["kind"] == "direction"]
    assert len(body) == 72, len(body)
    labels = [str(item["label"]) for item in body]
    assert len(set(labels)) == 72, "主体标签不唯一"
    cells: dict[tuple[str, float, int], list[int]] = {}
    for item in body:
        key = (str(item["name"]), float(item["amp"]), int(item["block"]))
        cells.setdefault(key, []).append(int(item["sign"]))
    assert len(cells) == 18, len(cells)
    for key, signs in cells.items():
        assert tuple(signs) == SIGN_PATTERN, (key, signs)
    checks.append("主体标签：72 个唯一；18 个单元各 4 个，块内符号 + - - +")

    plan_same = build_probe_plan(
        doc,
        directions,
        list(DEFAULT_AMPS),
        blocks=2,
        references=DEFAULT_REFERENCES,
        frames=5,
        seed=DEFAULT_SEED,
    )
    assert plan_same["cell_order"] == plan["cell_order"], "同 seed 打乱顺序不稳定"
    plan_other = build_probe_plan(
        doc,
        directions,
        list(DEFAULT_AMPS),
        blocks=2,
        references=DEFAULT_REFERENCES,
        frames=5,
        seed=DEFAULT_SEED + 1,
    )
    assert plan_other["cell_order"] != plan["cell_order"], "换 seed 顺序未变"
    assert sorted(plan_other["cell_order"]) == sorted(plan["cell_order"])
    checks.append("打乱：同 seed 逐项相同；换 seed 顺序不同但集合相同")

    for direction in directions:
        plus = direction_phase(direction, 0.06, grid)
        minus = direction_phase(direction, -0.06, grid)
        if float(np.abs(plus + minus).max()) != 0.0:
            raise SystemExit(
                f"self-test FAIL: {direction['name']} 的 ± 相位不互为负"
            )
    checks.append("相位：amp 与 -amp 的相位逐像素互为负")

    # 采集真正走的是 make_probes(plan)：这里必须真的调用一次生成器，
    # 否则「计划里缺 zernike_coefficients」这类缺陷只会在上机时才爆。
    generated = list(make_probes(plan)(grid, 0, 0))
    assert len(generated) == len(plan["items"]), (len(generated), len(plan["items"]))
    assert [row[0] for row in generated] == [
        str(item["label"]) for item in plan["items"]
    ], "生成器标签顺序与计划不一致"
    splits = [str(row[1]) for row in generated]
    assert splits.count("test") == 72, splits.count("test")
    assert splits.count("calibration") == len(generated) - 72
    first_block = [
        row for row in generated if str(row[0]).startswith("aE1_amp0.030_b01_p")
    ]
    assert len(first_block) == 4, len(first_block)
    if float(np.abs(first_block[0][2] + first_block[1][2]).max()) != 0.0:
        raise SystemExit("self-test FAIL: 生成器 +/− 位相位不互为负")
    checks.append(
        "探针生成器：86 状态、标签顺序与计划一致、split 72 test / 14 calibration"
    )

    # 噪声解析值：σ=2、5 帧、差分期望 100 → noise=sqrt(4/5)，SNR=100/0.894。
    with tempfile.TemporaryDirectory(prefix="amp_abba_capture_selftest_") as tmp:
        out_dir = Path(tmp)
        source_labels = block_labels("E1", 0.03, 1)
        rows: list[dict[str, Any]] = []
        for index, label in enumerate(source_labels):
            sign = 1.0 if label.endswith("+") else -1.0
            base = np.full((134, 134), 1000.0) + sign * 50.0
            raw = np.repeat(base[None], 5, axis=0) + rng.normal(
                0.0, 2.0, size=(5, 134, 134)
            )
            np.savez_compressed(
                out_dir / f"sample_{index:04d}.npz",
                raw_frames=raw.astype(np.uint16),
            )
            rows.append(
                {
                    "label": label,
                    "file": f"sample_{index:04d}.npz",
                    "exposure_ms": 1.0,
                    "spot_xy": [60.0, 60.0],
                }
            )
        metric = measure_block(
            out_dir,
            rows,
            source_labels,
            np.full((128, 128), 100.0),
            (3, 3),
            128,
        )
    expected_noise = math.sqrt(4.0 / 5.0)
    if metric.get("status") != "ok":
        raise SystemExit(f"self-test FAIL: 合成块判读失败 {metric}")
    if abs(float(metric["diff_rms"]) - 100.0) > 6.0:
        raise SystemExit(f"self-test FAIL: diff_rms 偏离 100: {metric['diff_rms']}")
    if abs(float(metric["noise_rms"]) - expected_noise) / expected_noise > 0.35:
        raise SystemExit(
            f"self-test FAIL: noise_rms 偏离解析值 {expected_noise}: "
            f"{metric['noise_rms']}"
        )
    if (
        abs(float(metric["diff_snr"]) - 100.0 / expected_noise)
        / (100.0 / expected_noise)
        > 0.35
    ):
        raise SystemExit(f"self-test FAIL: SNR 偏离解析值: {metric['diff_snr']}")
    checks.append(
        f"噪声传播：diff_rms={metric['diff_rms']:.2f}、"
        f"noise_rms={metric['noise_rms']:.3f}（解析 {expected_noise:.3f}）、"
        f"SNR={metric['diff_snr']:.1f}"
    )

    for line in checks:
        print(f"self-test PASS: {line}")
    print("self-test 全部通过")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """CLI 定义；默认 plan-only，``--execute`` 才打开硬件。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", type=Path, help="方向设计 JSON（--self-test 之外必填）")
    parser.add_argument("--out", type=Path, help="采集输出目录（--execute 时须不存在）")
    parser.add_argument(
        "--names",
        nargs="+",
        default=list(DEFAULT_NAMES),
        metavar="NAME",
        help="只采这些方向（默认 E1 E2 E3）",
    )
    parser.add_argument(
        "--amps",
        nargs="+",
        type=float,
        default=list(DEFAULT_AMPS),
        metavar="RAD",
        help="幅值档位（默认 0.03 0.06 0.09）",
    )
    parser.add_argument("--blocks", type=int, default=2, help="每档幅值的 ABBA 块数")
    parser.add_argument("--frames", type=int, default=5, help="每探针帧数")
    parser.add_argument(
        "--dataset-workers",
        type=int,
        default=1,
        help="npz 后台写盘线程数（默认 1）",
    )
    parser.add_argument(
        "--dataset-compresslevel",
        type=int,
        default=6,
        help="npz 压缩级别（默认 6；1 写盘快约 6×，文件仅大 0.7%%）",
    )
    # 稳定门可延长 (run8: run7 里 84/86 探针 settle=timeout@6.0 s)。
    # 四个默认值都等于冻结常量, 不传这些参数时 CLI 行为与历史逐字节一致;
    # 只允许把上限调大, 不允许关掉门或放宽判据 (关闭需 --settle-max-wait-s 之外的
    # 显式改动, 本脚本不提供)。
    parser.add_argument(
        "--settle-n-stable",
        type=int,
        default=capture.SETTLE_N_STABLE,
        help="稳定门: 连续一致读数帧数（默认取冻结值）",
    )
    parser.add_argument(
        "--settle-tol",
        type=float,
        default=capture.SETTLE_TOL,
        help="稳定门: 一致性容差（默认取冻结值）",
    )
    parser.add_argument(
        "--settle-max-wait-s",
        type=float,
        default=capture.SETTLE_MAX_WAIT_S,
        help="稳定门: 等待上限秒数（只建议调大，默认取冻结值）",
    )
    parser.add_argument(
        "--settle-discard",
        type=int,
        default=capture.SETTLE_DISCARD,
        help="稳定门: 首次探测前丢弃帧数（默认取冻结值）",
    )
    parser.add_argument("--grid", type=int, default=128, help="SLM 相位网格")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="单元打乱种子")
    parser.add_argument(
        "--references",
        type=int,
        default=DEFAULT_REFERENCES,
        help="会话内 flat 参考个数（另加 start/end 各一）",
    )
    parser.add_argument(
        "--bit-depth", type=int, default=12, choices=(8, 12, 16), metavar="BITS"
    )
    parser.add_argument("--camera", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--exposure-ms", type=float, default=None)
    parser.add_argument("--exposure-max-steps", type=int, default=6)
    parser.add_argument(
        "--exposure-lock-ms",
        type=capture.parse_exposure_lock,
        default=None,
        metavar="MS|auto",
        help="把所有探针锁在同一曝光: 'auto' 在 reference_start 用常规阶梯落定后"
        "全会话沿用同一值；正数则全部锁死在该值且不跑阶梯。缺省 = 每探针各自阶梯"
        "（曝光会跨探针漂移，暗场无法一一对应）",
    )
    parser.add_argument(
        "--post-acquire-delay-s",
        type=float,
        default=0.0,
        metavar="S",
        help="拿到锁后持锁空等再开设备（排队场景给 210）。面板双读门常开，"
        "该值在门前后各空等一次（探针→门、门→采集各一个 ≥200 s 边界）",
    )
    parser.add_argument("--wait-until-idle", type=float, default=120.0, metavar="S")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--allow-out-of-range",
        action="store_true",
        help="允许采设计 amp_bounds_rad 之外的幅值（结果须单列，不得写进结论）",
    )
    parser.add_argument("--self-test", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 入口：plan-only 打印预算，``--execute`` 才打开 SLM/CCD。"""
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if args.design is None:
        print("REFUSE: 需要 --design（或用 --self-test）", file=sys.stderr)
        return 2

    doc = load_design(args.design)
    directions = choose_directions(doc, args.names)
    plan = build_probe_plan(
        doc,
        directions,
        [float(amp) for amp in args.amps],
        blocks=int(args.blocks),
        references=int(args.references),
        frames=int(args.frames),
        seed=int(args.seed),
    )
    plan["design_path"] = str(args.design)
    plan["generated_at_utc"] = _utc_now()
    plan["panel_gate"] = {
        "enabled": True,
        "script": PANEL_GATE_SCRIPT,
        "baseline_addressing_fingerprint": PANEL_GATE_BASELINE,
        "readouts": 2,
        "abort_on_failure": True,
    }

    print(
        f"directions={[str(item['name']) for item in directions]} "
        f"amps={[float(amp) for amp in args.amps]} "
        f"blocks={args.blocks} frames={args.frames} seed={args.seed}"
    )
    validate_counts(plan, int(args.frames))
    print(f"cell_order={plan['cell_order']}")

    outside = plan["outside_range_amps"]
    if outside:
        bounds = plan["amp_bounds_rad"]
        print(
            f"WARNING: 幅值 {outside} 超出设计 amp_bounds_rad={bounds}；"
            "这些点即使算出来也不得写进结论"
        )
        if args.execute and not args.allow_out_of_range:
            print(
                "REFUSE: --execute 采超范围幅值需要显式 --allow-out-of-range",
                file=sys.stderr,
            )
            return 2

    print(
        "dark field: 本脚本不采暗场；须遮挡光路后另跑 "
        "scripts/slm/capture_dark_flat_baselines.py --condition dark，"
        "并与本次采集同一曝光档"
    )

    if not args.execute:
        print(f"Resolved --out: {args.out}")
        print(
            "NOTE: --execute requires a fresh --out directory "
            "(capture uses exist_ok=False)."
        )
        return 0

    if args.out is None:
        print("REFUSE: --execute 需要 --out", file=sys.stderr)
        return 2
    if args.out.exists():
        print(f"REFUSE: --out 已存在，capture 需要新目录: {args.out}", file=sys.stderr)
        return 2
    return iterate_plan(plan, args)


if __name__ == "__main__":
    sys.exit(main())
