# -*- coding: utf-8 -*-
"""方向自适应 ABBA 采集的离线判读（2026-12-01）。

为什么需要它
------------
采集脚本 ``direction_abba_capture_20261201.py`` 在**采集过程中**判读每一块
（``diff_snr`` 决定是否补块，见 ``measure_block``），它必须当场给结论，因此只
算「够不够继续采」。本脚本用独立实现复算同一批探针，用于：

* 核对在线判读没有算错（逐块字段与 ``adaptive_log.json`` 对差）；
* 把一个方向的多个块合并，给出可引用的 ``snr_pooled`` 与 β；
* 检验「经验去相关方向 E1..E3 实测互相关 ≈ 0」这一设计前提；
* 与 B-1 的均匀逐模式方案对比探针预算与可测信息。

判读口径（与采集期一致，便于对差）
----------------------------------
逐探针按 ``exposure_ms`` 归一成 ``counts / exposure_ms``；每个探针的逐像素噪声
方差取**帧间方差 / 帧数**（``raw_frames.var(ddof=1) / n_frames``）。一块的差分是
两个 ``+`` 探针均值减两个 ``-`` 探针均值，噪声取 4 个探针的逐像素方差平均后开方
的 RMS——注意这个口径是「单探针均值噪声」，不含差分把噪声放大 ``sqrt(2)`` 的因子，
所以同一份数据上它比严格差分噪声乐观 ``sqrt(2)`` 倍（采集期就用这一口径判阈值，
这里不改，否则无法对差）。

β（响应比）复用 ``single_mode_response_ratio_20261130.two_term_fit``：::

    measured  = 合并差分（counts/ms）
    predicted = 设计里的 predicted_diff（counts/ms，已含振幅）
    common    = (plus + minus) / 2 的块均值（照度 / 曝光漂移落在这里）
    pair_var  = 合并差分的逐像素方差图（逐像素噪声传播用）

两参数最小二乘 ``m ≈ α·c + β·p``，β ≈ 1 表示实测差分与模型线性预测同尺度。

只读已落盘数据，不打开 SLM / CCD / 激光 / DeviceLock。

用法::

    python scripts/slm/direction_abba_analysis_20261201.py \
        --run data/debug/slm_transfer/direction_abba_20261201 \
        --design report/shape_trials/direction_abba_20261201/direction_design.json
    python scripts/slm/direction_abba_analysis_20261201.py --self-test

``manifest.json`` 兼容两种形态：``capture.capture`` 实际写出的是**裸列表**，
早期文档与采集脚本的自检则用 ``{"samples": [...]}``；两者都读。

现场参考值（2026-12-01 一次真实采集，**仅用于人工交叉核对，不参与任何计算**）
--------------------------------------------------------------------------
crop origin ``[1164, 1040]``、窗口 128、曝光 0.066 ms 时，逐块判读（采集期在线
口径）为：:

    E1  diff_snr 4.73  cosine 0.944
    E2  diff_snr 6.20  cosine 0.805
    E3  diff_snr 5.83  cosine 0.268
    M2  diff_snr 10.49 cosine 0.977

这几行只是「拿同一批数据跑本脚本，应当看到差不多的量级」的对照，数值没有写进
计算路径。注意该次采集的 ``adaptive_log.json`` 把四个方向都判成
``stopped_by=incomplete_block``（采集期 ``read_manifest_rows`` 只认
``{"samples": [...]}`` 而 manifest 实为裸列表，已修复）；本脚本对这类目录给出
降级说明而不是崩溃——离线复算只依赖 manifest 与 npz。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.slm.single_mode_response_ratio_20261130 import two_term_fit

from ao_shaping.utils.image.direction_metrics import (
    block_merge,
    cosine,
    relative_l2,
)

SCHEMA = "direction_abba_analysis/1"
ADAPTIVE_LOG_NAME = "adaptive_log.json"
OUT_JSON_NAME = "direction_abba_analysis.json"

#: ABBA 回文：块内位次 0..3 的符号，与采集脚本 ``SIGN_PATTERN`` 一致。
SIGN_PATTERN: tuple[int, ...] = (1, -1, -1, 1)

#: 探针标签 ``d{name}_b{block:02d}_p{step}_{+|-}``。
LABEL_RE = re.compile(r"^d(?P<name>.+?)_b(?P<block>\d+)_p(?P<step>\d+)_(?P<sign>[+-])$")

#: 判读门限：``snr_pooled`` 达到它才算「可测方向」。
TARGET_SNR = 6.0

OLD_ANALYSIS = ROOT / "report/shape_trials/single_mode_abba_20261130/abba_analysis.json"
OLD_DESIGN = (
    ROOT / "report/shape_trials/single_mode_abba_20261130/abba_sampling_design.json"
)

#: 在线判读与本脚本复算对比的字段。
BLOCK_FIELDS = ("diff_rms", "noise_rms", "diff_snr", "cosine_vs_predicted")


class AnalysisError(RuntimeError):
    """数据不匹配、缺文件或窗口越界；由 CLI 转成清晰错误信息而不是 traceback。"""


@dataclass
class Probe:
    """一个探针的窗口（已按曝光归一）。"""

    label: str
    file: str
    mean: np.ndarray
    var_of_mean: np.ndarray
    n_frames: int
    exposure_ms: float


@dataclass
class BlockData:
    """一块的中间量（不直接落盘，供合并与 β 使用）。"""

    name: str
    block: int
    diff: np.ndarray
    diff_var: np.ndarray
    common: np.ndarray
    n_probes: int
    n_frames: int
    labels: list[str]


def _utc_now() -> str:
    """返回微秒精度的 UTC 时间戳。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def jsonable(value: Any) -> Any:
    """把 numpy 标量 / NaN 转成严格 JSON：非有限浮点写成 ``null``。"""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def parse_label(label: str) -> dict[str, Any] | None:
    """解析 ``dE1_b01_p0_+``；不是方向探针时返回 ``None``。"""
    match = LABEL_RE.match(str(label))
    if match is None:
        return None
    return {
        "name": match.group("name"),
        "block": int(match.group("block")),
        "step": int(match.group("step")),
        "sign": 1 if match.group("sign") == "+" else -1,
    }


def load_design(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """读方向设计 JSON 与同名 ``.npz``，返回（文档，按方向名索引的预测差分）。"""
    if not path.is_file():
        raise AnalysisError(f"设计文件不存在: {path}")
    try:
        design = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"设计文件无法解析: {path} ({exc})") from exc

    directions = design.get("directions")
    if not isinstance(directions, list) or not directions:
        raise AnalysisError(f"{path}: 缺少非空 directions 列表")
    for direction in directions:
        if not isinstance(direction, dict) or not direction.get("name"):
            raise AnalysisError(f"{path}: directions 的条目缺少 name")

    crop_origin = design.get("crop_origin_xy")
    if not (isinstance(crop_origin, list) and len(crop_origin) == 2):
        raise AnalysisError(f"{path}: crop_origin_xy 必须是 [x0, y0] 两个整数")
    if int(design.get("crop", 0)) <= 0:
        raise AnalysisError(f"{path}: crop 必须是正整数")

    npz_path = path.with_suffix(".npz")
    if not npz_path.is_file():
        raise AnalysisError(f"设计数组不存在: {npz_path}")
    predicted: dict[str, np.ndarray] = {}
    with np.load(npz_path) as bundle:
        if (
            "predicted_diff" not in bundle.files
            or "direction_names" not in bundle.files
        ):
            raise AnalysisError(f"{npz_path}: 缺少 predicted_diff / direction_names")
        stack = np.asarray(bundle["predicted_diff"], dtype=np.float64)
        names = [str(name) for name in np.asarray(bundle["direction_names"]).tolist()]
    if stack.shape[0] != len(names):
        raise AnalysisError(
            f"{npz_path}: predicted_diff 与 direction_names 数量不符 "
            f"({stack.shape[0]} vs {len(names)})"
        )
    for index, name in enumerate(names):
        predicted[name] = stack[index]

    missing = [
        str(item["name"]) for item in directions if str(item["name"]) not in predicted
    ]
    if missing:
        raise AnalysisError(f"{npz_path}: 缺少方向预测 {missing}")
    return design, predicted


def load_manifest(run_dir: Path) -> list[dict[str, Any]]:
    """读采集目录的 ``manifest.json``；兼容「裸列表」与 ``{"samples": [...]}``。"""
    if not run_dir.is_dir():
        raise AnalysisError(f"采集目录不存在: {run_dir}")
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise AnalysisError(f"采集目录缺少 manifest.json: {manifest_path}")
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"manifest.json 无法解析: {manifest_path} ({exc})") from exc
    rows = document.get("samples") if isinstance(document, dict) else document
    if not isinstance(rows, list) or not rows:
        raise AnalysisError(f"manifest.json 没有样本行: {manifest_path}")
    return [row for row in rows if isinstance(row, dict)]


def collect_blocks(
    rows: list[dict[str, Any]],
) -> tuple[dict[tuple[str, int], dict[int, dict[str, Any]]], list[str]]:
    """把样本行按（方向, 块, 块内位次）归组，返回（分组，无法解析的标签样例）。"""
    blocks: dict[tuple[str, int], dict[int, dict[str, Any]]] = {}
    foreign: list[str] = []
    for row in rows:
        label = str(row.get("label", ""))
        parsed = parse_label(label)
        if parsed is None:
            if label:
                foreign.append(label)
            continue
        key = (str(parsed["name"]), int(parsed["block"]))
        blocks.setdefault(key, {})[int(parsed["step"])] = row
    return blocks, foreign


def load_probe(
    run_dir: Path, row: dict[str, Any], origin_xy: tuple[int, int], crop: int
) -> Probe:
    """读一个探针的 128×128 窗口，按曝光归一，并算出均值图的逐像素方差。"""
    file_name = str(row.get("file", ""))
    if not file_name:
        raise AnalysisError(f"manifest 行缺少 file: label={row.get('label')!r}")
    path = run_dir / file_name
    if not path.is_file():
        raise AnalysisError(f"探针文件不存在: {path}")
    with np.load(path) as state:
        if "raw_frames" not in state.files:
            raise AnalysisError(f"{path}: 缺少 raw_frames")
        raw = np.asarray(state["raw_frames"], dtype=np.float64)
    if raw.ndim != 3:
        raise AnalysisError(
            f"{path}: raw_frames 维度应为 (frames, H, W)，实得 {raw.shape}"
        )

    x0, y0 = int(origin_xy[0]), int(origin_xy[1])
    if raw.shape[1] < y0 + crop or raw.shape[2] < x0 + crop:
        raise AnalysisError(
            f"{path}: 窗口越界 crop_origin_xy=({x0}, {y0}) crop={crop} "
            f"超出 frame shape={raw.shape[1:]}"
        )
    try:
        exposure_ms = float(row.get("exposure_ms", 0.0))
    except (TypeError, ValueError) as exc:
        raise AnalysisError(
            f"manifest 行 exposure_ms 非法: {row.get('exposure_ms')!r}"
        ) from exc
    if not math.isfinite(exposure_ms) or exposure_ms <= 0.0:
        raise AnalysisError(f"manifest 行 exposure_ms 必须为正: {exposure_ms}")

    box = raw[:, y0 : y0 + crop, x0 : x0 + crop] / exposure_ms
    mean = box.mean(axis=0)
    var_of_mean = (
        box.var(axis=0, ddof=1) / box.shape[0]
        if box.shape[0] > 1
        else np.zeros_like(mean)
    )
    return Probe(
        label=str(row.get("label", "")),
        file=file_name,
        mean=mean,
        var_of_mean=np.asarray(var_of_mean, dtype=np.float64),
        n_frames=int(box.shape[0]),
        exposure_ms=exposure_ms,
    )


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    """保留脚本名；两个同形数组任一为零向量时返回 NaN。"""
    return cosine(left, right)


def _finite(value: Any) -> float | None:
    """把可能缺失或为 NaN 的量转成有限浮点；否则返回 ``None``。"""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def block_metric(
    run_dir: Path,
    name: str,
    block: int,
    steps: dict[int, dict[str, Any]],
    predicted: np.ndarray,
    origin_xy: tuple[int, int],
    crop: int,
) -> tuple[dict[str, Any], BlockData | None]:
    """复算一块的差分 / 噪声 / SNR / 余弦；块不完整或符号错位时返回状态而非抛错。"""
    expected_steps = list(range(len(SIGN_PATTERN)))
    if sorted(steps) != expected_steps:
        return (
            {
                "direction": name,
                "block": block,
                "status": "incomplete_block",
                "steps_present": sorted(int(step) for step in steps),
                "steps_expected": expected_steps,
            },
            None,
        )

    probes = [
        load_probe(run_dir, steps[step], origin_xy, crop) for step in expected_steps
    ]
    bad_sign = [
        probe.label
        for probe, sign in zip(probes, SIGN_PATTERN)
        if not probe.label.endswith("+" if sign > 0 else "-")
    ]
    if bad_sign:
        return (
            {
                "direction": name,
                "block": block,
                "status": "sign_pattern_mismatch",
                "labels": [probe.label for probe in probes],
                "expected_signs": list(SIGN_PATTERN),
            },
            None,
        )

    plus = np.mean(
        [probe.mean for probe in probes if probe.label.endswith("+")], axis=0
    )
    minus = np.mean(
        [probe.mean for probe in probes if probe.label.endswith("-")], axis=0
    )
    diff = plus - minus
    diff_var = np.mean([probe.var_of_mean for probe in probes], axis=0)
    common = 0.5 * (plus + minus)

    diff_rms = float(np.sqrt(np.mean(diff**2)))
    noise_rms = float(np.sqrt(np.mean(diff_var)))
    snr = diff_rms / noise_rms if noise_rms > 0.0 else float("nan")
    pred = np.asarray(predicted, dtype=np.float64)
    try:
        pred = pred.reshape(diff.shape)
    except ValueError as exc:
        raise AnalysisError(
            f"方向 {name}: predicted_diff 形状 {predicted.shape} 与窗口 {diff.shape} 不符"
        ) from exc

    metric = {
        "direction": name,
        "block": block,
        "status": "ok",
        "probe_labels": [probe.label for probe in probes],
        "probe_files": [probe.file for probe in probes],
        "frames": int(sum(probe.n_frames for probe in probes)),
        "probe_frame_counts": sorted({int(probe.n_frames) for probe in probes}),
        "exposure_ms": [probe.exposure_ms for probe in probes],
        "diff_rms": diff_rms,
        "noise_rms": noise_rms,
        "diff_snr": snr,
        "cosine_vs_predicted": _cosine(diff, pred),
        "predicted_diff_rms": float(np.sqrt(np.mean(pred**2))),
    }
    data = BlockData(
        name=name,
        block=block,
        diff=diff,
        diff_var=diff_var,
        common=common,
        n_probes=len(probes),
        n_frames=int(sum(probe.n_frames for probe in probes)),
        labels=[probe.label for probe in probes],
    )
    return metric, data


def summarise_direction(
    name: str,
    direction_cfg: dict[str, Any],
    blocks: list[BlockData],
    predicted: np.ndarray,
    stopped_by: str | None,
) -> dict[str, Any]:
    """合并一个方向的所有存活块：等权平均差分，噪声按 ``1/sqrt(n)`` 传播。"""
    diffs = np.stack([block.diff for block in blocks], axis=0)
    variances = np.stack([block.diff_var for block in blocks], axis=0)
    commons = np.stack([block.common for block in blocks], axis=0)
    n_blocks = int(diffs.shape[0])

    merged = block_merge(diffs, variances)
    pooled_diff = merged["difference"]
    pooled_var = merged["analytic_variance"]
    pooled_common = commons.mean(axis=0)

    diff_rms = float(np.sqrt(np.mean(pooled_diff**2)))
    noise_rms = float(np.sqrt(np.mean(pooled_var)))
    pred = np.asarray(predicted, dtype=np.float64)
    try:
        pred = pred.reshape(pooled_diff.shape)
    except ValueError as exc:
        raise AnalysisError(
            f"方向 {name}: predicted_diff 形状 {predicted.shape} 与合并窗口 {pooled_diff.shape} 不符"
        ) from exc

    summary: dict[str, Any] = {
        "name": name,
        "kind": str(direction_cfg.get("kind", "")),
        "amp_rad": float(direction_cfg.get("amp_rad", float("nan"))),
        "n_blocks": n_blocks,
        "n_probes": int(sum(block.n_probes for block in blocks)),
        "frames": int(sum(block.n_frames for block in blocks)),
        "blocks": [block.block for block in blocks],
        "stopped_by": stopped_by,
        "diff_rms": diff_rms,
        "noise_rms": noise_rms,
        "snr_pooled": diff_rms / noise_rms if noise_rms > 0.0 else float("nan"),
        "cosine_vs_predicted": _cosine(pooled_diff, pred),
        "relative_l2_vs_predicted": relative_l2(pred, pooled_diff),
        "predicted_diff_rms": float(np.sqrt(np.mean(pred**2))),
    }
    summary["beta"] = _beta_block(name, pooled_diff, pred, pooled_common, pooled_var)
    return summary


def _beta_block(
    name: str,
    measured: np.ndarray,
    predicted: np.ndarray,
    common: np.ndarray,
    pair_var: np.ndarray,
) -> dict[str, Any]:
    """两参数拟合 β（measured ≈ α·common + β·predicted）；退化时给原因。"""
    try:
        fit = two_term_fit(measured, predicted, common, pair_var)
    except ValueError as exc:
        return {"status": "degenerate", "reason": str(exc), "direction": name}
    sigma = max(float(fit["sigma_stat"]), float(fit["sigma_resid"]))
    out: dict[str, Any] = {
        "status": "ok",
        "definition": "measured ≈ α·common + β·predicted（counts/ms，均含振幅）",
        "beta": float(fit["beta"]),
        "alpha": float(fit["alpha"]),
        "sigma_stat": float(fit["sigma_stat"]),
        "sigma_resid": float(fit["sigma_resid"]),
        "sigma_used": sigma,
        "ci95": [float(fit["beta"]) - 1.96 * sigma, float(fit["beta"]) + 1.96 * sigma],
        "r2_two_param": float(fit["r2_two_param"]),
        "collinearity": float(fit["collinearity"]),
        "common_mode_rms": float(fit["common_mode_rms"]),
        "residual_rms": float(fit["residual_rms"]),
        "ci95_note": "正态近似：σ 取 max(sigma_stat, sigma_resid)，β ± 1.96σ",
    }
    return out


def compare_online(
    recomputed: list[dict[str, Any]], log_blocks: dict[tuple[str, int], dict[str, Any]]
) -> dict[str, Any]:
    """逐块把复算字段与采集期在线判读对差，返回最大绝对偏差。"""
    deviations = {field: [] for field in BLOCK_FIELDS}
    matched = 0
    missing_online: list[str] = []
    status_mismatch: list[str] = []
    for entry in recomputed:
        if entry.get("status") != "ok":
            continue
        key = (str(entry["direction"]), int(entry["block"]))
        online = log_blocks.get(key)
        if online is None:
            missing_online.append(f"{key[0]} b{key[1]:02d}")
            continue
        matched += 1
        entry["online"] = {
            field: online.get(field) for field in BLOCK_FIELDS if field in online
        }
        if online.get("status") not in (None, "ok"):
            status_mismatch.append(f"{key[0]} b{key[1]:02d}: {online.get('status')}")
        deltas: dict[str, float] = {}
        for field in BLOCK_FIELDS:
            left, right = entry.get(field), online.get(field)
            if left is None or right is None:
                continue
            try:
                delta = abs(float(left) - float(right))
            except (TypeError, ValueError):
                continue
            deviations[field].append(delta)
            deltas[field] = delta
        entry["deviation"] = deltas

    return {
        "matched_blocks": matched,
        "missing_online": missing_online,
        "unmatched_online": [],
        "status_mismatch": status_mismatch,
        "max_abs_deviation": {
            field: (max(values) if values else None)
            for field, values in deviations.items()
        },
        "n_compared": {field: len(values) for field, values in deviations.items()},
    }


def read_adaptive_log(
    run_dir: Path,
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, Any]]:
    """读 ``adaptive_log.json``，返回（按（方向, 块）索引的块记录，方向状态）。"""
    path = run_dir / ADAPTIVE_LOG_NAME
    if not path.is_file():
        return {}, {"found": False}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, {"found": True, "error": str(exc)}

    records: dict[tuple[str, int], dict[str, Any]] = {}
    for entry in document.get("blocks", []):
        if not isinstance(entry, dict):
            continue
        try:
            key = (str(entry["direction"]), int(entry["block"]))
        except (KeyError, TypeError, ValueError):
            continue
        records[key] = entry

    states: dict[str, Any] = {"found": True, "screen_snr": document.get("screen_snr")}
    states["directions"] = {}
    for entry in document.get("directions", []):
        if isinstance(entry, dict) and entry.get("name"):
            states["directions"][str(entry["name"])] = entry.get("stopped_by")
            for block in entry.get("blocks", []):
                if isinstance(block, dict) and "block" in block:
                    key = (str(entry["name"]), int(block["block"]))
                    records.setdefault(key, {"direction": key[0], **block})
    return records, states


def decorrelation(
    measured: dict[str, np.ndarray],
    design: dict[str, Any],
    names: list[str],
) -> dict[str, Any]:
    """实测方向两两余弦，并与设计预期余弦对照。"""
    empirical = [name for name in names if name.startswith("E") and name in measured]
    bridge = [name for name in names if name not in empirical and name in measured]
    design_names = [str(item["name"]) for item in design.get("directions", [])]
    expected = design.get("direction_expected_cosines")

    pairs: list[dict[str, Any]] = []
    for index, left in enumerate(empirical):
        for right in empirical[index + 1 :]:
            expected_value: float | None = None
            if (
                isinstance(expected, list)
                and left in design_names
                and right in design_names
            ):
                expected_value = float(
                    expected[design_names.index(left)][design_names.index(right)]
                )
            pairs.append(
                {
                    "pair": f"{left}_{right}",
                    "measured": _cosine(measured[left], measured[right]),
                    "design": expected_value,
                }
            )

    bridge_pairs: list[dict[str, Any]] = []
    for name in bridge:
        for direction in empirical:
            expected_value = None
            if (
                isinstance(expected, list)
                and name in design_names
                and direction in design_names
            ):
                expected_value = float(
                    expected[design_names.index(name)][design_names.index(direction)]
                )
            bridge_pairs.append(
                {
                    "pair": f"{name}_{direction}",
                    "measured": _cosine(measured[name], measured[direction]),
                    "design": expected_value,
                }
            )

    empirical_values = [
        abs(pair["measured"])
        for pair in pairs
        if math.isfinite(float(pair["measured"]))
    ]
    return {
        "empirical_pairs": pairs,
        "bridge_pairs": bridge_pairs,
        "empirical_abs_max": max(empirical_values) if empirical_values else None,
        "note": "经验方向实测余弦应接近 0；design 一列是设计阶段的模型预测余弦。",
    }


def compare_with_uniform(
    directions: list[dict[str, Any]], old_analysis: Path, old_design: Path
) -> dict[str, Any]:
    """与 B-1 均匀逐模式方案对比预算与可测信息（数字全部读既有 JSON）。"""
    new_probes = int(sum(item.get("n_probes", 0) for item in directions))
    new_frames = int(sum(item.get("frames", 0) for item in directions))
    measurable = [
        value
        for value in (_finite(item.get("snr_pooled")) for item in directions)
        if value is not None
    ]
    new_measurable = int(sum(1 for value in measurable if value >= TARGET_SNR))
    new_cosines = [
        value
        for value in (_finite(item.get("cosine_vs_predicted")) for item in directions)
        if value is not None
    ]
    new_info = [
        float(item["snr_pooled"]) ** 2 / max(int(item.get("n_probes", 0)), 1)
        for item in directions
        if _finite(item.get("snr_pooled")) is not None
        and int(item.get("n_probes", 0)) > 0
    ]

    old: dict[str, Any] = {"available": False}
    old_median = None
    old_info = None
    if old_analysis.is_file():
        document = json.loads(old_analysis.read_text(encoding="utf-8"))
        per_mode = document.get("per_mode", {})
        old_snrs = [
            float(mode["diff_snr_median"])
            for mode in per_mode.values()
            if isinstance(mode, dict) and mode.get("diff_snr_median") is not None
        ]
        old_probes = int(document.get("n_probes", 0))
        old_frames = int(
            sum(int(entry.get("n_frames", 0)) for entry in document.get("entries", []))
        )
        old_median = document.get("direction_corr_median")
        old_info = (
            float(np.median(old_snrs)) ** 2 / old_probes
            if old_probes and old_snrs
            else None
        )
        old = {
            "available": True,
            "path": str(old_analysis),
            "n_probes": old_probes,
            "frames": old_frames,
            "n_directions": len(per_mode),
            "measurable_directions": int(
                sum(1 for value in old_snrs if value >= TARGET_SNR)
            ),
            "direction_corr_median": old_median,
            "snr_median": float(np.median(old_snrs)) if old_snrs else None,
            "info_per_probe": old_info,
            "schema": document.get("schema"),
        }
    else:
        old["note"] = f"原方案判读缺失: {old_analysis}"

    design_available = old_design.is_file()
    if design_available:
        old["design_path"] = str(old_design)

    rows = [
        {
            "metric": "探针数",
            "new": new_probes,
            "old": old.get("n_probes"),
            "note": "方向块 × 4 探针",
        },
        {
            "metric": "帧数",
            "new": new_frames,
            "old": old.get("frames"),
            "note": "探针数 × 每探针帧数",
        },
        {
            "metric": "可测方向数（SNR≥6）",
            "new": new_measurable,
            "old": old.get("measurable_directions"),
            "note": "新方案用 snr_pooled；原方案用 per_mode 的 diff_snr_median",
        },
        {
            "metric": "方向一致性（实测余弦）",
            "new": float(np.median(new_cosines)) if new_cosines else None,
            "old": old_median,
            "note": "新方案是合并差分 vs 设计预测的余弦中位；原方案是 direction_corr_median",
        },
        {
            "metric": "每探针平均可测信息（SNR²/探针数，启发式）",
            "new": float(np.mean(new_info)) if new_info else None,
            "old": old_info,
            "note": "启发式指标：不是严格统计量，只用于比较同等探针预算下的分辨力",
        },
    ]

    return {
        "target_snr": TARGET_SNR,
        "new": {
            "n_probes": new_probes,
            "frames": new_frames,
            "measurable_directions": new_measurable,
            "cosine_median": float(np.median(new_cosines)) if new_cosines else None,
            "cosine_abs_median": float(np.median(np.abs(new_cosines)))
            if new_cosines
            else None,
            "info_per_probe": float(np.mean(new_info)) if new_info else None,
            "n_directions": len(directions),
        },
        "old": old,
        "rows": rows,
        "info_metric_note": "每探针可测信息 = snr²/探针数，启发式，未做统计检验。",
    }


def analyse(
    run_dir: Path,
    design_path: Path,
    old_analysis: Path,
    old_design: Path,
) -> dict[str, Any]:
    """跑完整离线判读，返回可落盘的文档。"""
    design, predicted = load_design(design_path)
    rows = load_manifest(run_dir)
    crop = int(design["crop"])
    origin_xy = (int(design["crop_origin_xy"][0]), int(design["crop_origin_xy"][1]))

    blocks, foreign = collect_blocks(rows)
    if not blocks:
        probes_like = [label for label in foreign if re.match(r"^p\d", label)]
        sample = ", ".join(repr(label) for label in (probes_like or foreign)[:5])
        raise AnalysisError(
            f"{run_dir} 里没有方向探针（标签应形如 'dE1_b01_p0_+'）；"
            f"共 {len(rows)} 条样本，其中 {len(foreign)} 条不是方向探针"
            f"{'，样例: ' + sample if sample else ''}"
        )

    online_records, online_state = read_adaptive_log(run_dir)

    directions_cfg = {str(item["name"]): item for item in design.get("directions", [])}
    order = [str(item["name"]) for item in design.get("directions", [])]
    present = [
        name for name in order if any(key_name == name for key_name, _ in blocks)
    ]
    unexpected = sorted({key_name for key_name, _ in blocks} - set(order))
    if not present:
        raise AnalysisError(
            f"采集目录里的方向 {sorted({key_name for key_name, _ in blocks})} "
            f"与设计的 {order} 不一致（标签名拼写不同？）"
        )

    metric_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    pooled: dict[str, np.ndarray] = {}
    skipped: dict[str, list[str]] = {}

    for name in present:
        block_numbers = sorted(block for key_name, block in blocks if key_name == name)
        contiguous: list[int] = []
        for expected in range(1, (max(block_numbers) if block_numbers else 0) + 1):
            if expected in block_numbers:
                contiguous.append(expected)
            else:
                break
        if len(contiguous) != len(block_numbers):
            skipped[name] = [
                f"b{number:02d}" for number in block_numbers if number not in contiguous
            ]
            if contiguous:
                logger.warning(
                    f"{name}: 块号从 b{contiguous[0]:02d} 起连续 {len(contiguous)} 块；"
                    f"忽略 {skipped[name]}"
                )
            else:
                logger.warning(
                    f"{name}: 缺 b01，自适应顺序无法解释，忽略全部块 {skipped[name]}"
                )

        datas: list[BlockData] = []
        errors: list[str] = []
        for number in contiguous:
            try:
                metric, data = block_metric(
                    run_dir,
                    name,
                    number,
                    blocks[(name, number)],
                    predicted[name],
                    origin_xy,
                    crop,
                )
            except AnalysisError as exc:
                metric = {
                    "direction": name,
                    "block": number,
                    "status": "missing_data",
                    "error": str(exc),
                }
                data = None
                errors.append(str(exc))
            metric_rows.append(metric)
            if data is not None:
                datas.append(data)

        if not datas:
            summaries.append(
                {
                    "name": name,
                    "kind": str(directions_cfg[name].get("kind", "")),
                    "status": "no_complete_block",
                    "n_blocks": 0,
                    "n_probes": 0,
                    "stopped_by": online_state.get("directions", {}).get(name),
                    "errors": errors,
                }
            )
            continue

        summary = summarise_direction(
            name,
            directions_cfg[name],
            datas,
            predicted[name],
            online_state.get("directions", {}).get(name),
        )
        summary["status"] = "ok"
        if errors:
            summary["errors"] = errors
        summaries.append(summary)
        pooled[name] = np.mean([data.diff for data in datas], axis=0)

    for name in order:
        if name not in present:
            summaries.append(
                {
                    "name": name,
                    "kind": str(directions_cfg[name].get("kind", "")),
                    "status": "absent",
                    "n_blocks": 0,
                    "n_probes": 0,
                    "stopped_by": None,
                    "note": "设计里有该方向，但采集目录里没有它的探针",
                }
            )

    if not any(item.get("status") == "ok" for item in summaries):
        raise AnalysisError(
            f"{run_dir}: 没有任何方向凑齐完整的 4 探针块（逐块状态见 blocks），无法判读；"
            "采集可能中断，或 adaptive_log 的 incomplete_block 确实对应缺帧。"
        )

    online = compare_online(metric_rows, online_records)
    online["unmatched_online"] = sorted(
        f"{key[0]} b{key[1]:02d}"
        for key in online_records.keys()
        if key not in {(row["direction"], row["block"]) for row in metric_rows}
    )
    online["log_state"] = online_state

    stopped_by = dict(online_state.get("directions") or {})
    incomplete_online = [
        name for name, reason in stopped_by.items() if reason == "incomplete_block"
    ]
    verdict: dict[str, Any] = {
        "log_found": bool(online_state.get("found")),
        "stopped_by": stopped_by,
        "online_incomplete_directions": incomplete_online,
        "degraded": bool(incomplete_online),
    }
    if incomplete_online:
        verdict["note"] = (
            "adaptive_log.json 把下列方向判为 incomplete_block（采集期在线判读认为块不完整，"
            "自适应补块规则没有生效）。离线复算只依赖 manifest 与 npz，因此仍按实际探针"
            "逐块给出结果；stopped_by 只作历史记录，不代表数据不可用。"
        )
        logger.warning(
            f"在线判读把 {incomplete_online} 判为 incomplete_block；按离线复算继续（降级说明）"
        )

    analysed = [item for item in summaries if item.get("status") == "ok"]
    absent = [item["name"] for item in summaries if item.get("status") == "absent"]
    warnings = [f"有 {len(foreign)} 条样本不是方向探针（含标定帧）"] if foreign else []
    if absent:
        warnings.append(f"设计方向未采集: {absent}")
    if incomplete_online:
        warnings.append(f"在线判读停于 incomplete_block 的方向: {incomplete_online}")
    if online["status_mismatch"]:
        warnings.append(
            f"在线块状态与离线复算不一致: {len(online['status_mismatch'])} 块"
            f"（{online['status_mismatch']}）"
        )
    return {
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "run_dir": str(run_dir),
        "design_path": str(design_path),
        "design_npz": str(design_path.with_suffix(".npz")),
        "crop": crop,
        "crop_origin_xy": list(origin_xy),
        "crop_origin_note": "顺序为 [x0, y0]；窗口 raw[:, y0:y0+crop, x0:x0+crop]",
        "n_manifest_rows": len(rows),
        "foreign_labels": {
            "count": len(foreign),
            "examples": foreign[:10],
        },
        "unexpected_directions": unexpected,
        "skipped_blocks": skipped,
        "noise_convention": (
            "单探针均值噪声：帧间方差/帧数，4 探针平均后开方取 RMS；"
            "不含差分 sqrt(2) 放大（与采集期在线判读同口径）"
        ),
        "target_snr": TARGET_SNR,
        "blocks": metric_rows,
        "online_comparison": online,
        "adaptive_log_verdict": verdict,
        "directions": summaries,
        "decorrelation": decorrelation(
            pooled,
            design,
            [name for name in order if name in pooled],
        ),
        "comparison_with_uniform": compare_with_uniform(
            analysed, old_analysis, old_design
        ),
        "warnings": warnings,
    }


def render_markdown(document: dict[str, Any]) -> str:
    """极简 Markdown 表（正式中文报告由主 agent 另写）。"""
    lines = [
        "# 方向自适应 ABBA 离线判读（自动生成）",
        "",
        f"- 采集目录：`{document['run_dir']}`",
        f"- 设计：`{document['design_path']}`",
        f"- 窗口：crop={document['crop']}，origin_xy={document['crop_origin_xy']}",
        "",
    ]
    verdict = document.get("adaptive_log_verdict") or {}
    if verdict.get("degraded"):
        lines += [
            f"> 降级说明：在线判读停于 `incomplete_block` 的方向 "
            f"{verdict.get('online_incomplete_directions')}；"
            "下表全部来自离线复算（manifest + npz），`stopped_by` 仅作历史记录。",
            "",
        ]
    lines += [
        "## 逐方向",
        "",
        "| 方向 | 块 | 探针 | frames | diff_rms | noise_rms | snr_pooled | cos | β | ci95 | stopped_by |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in document.get("directions", []):
        beta = item.get("beta") or {}
        ci = beta.get("ci95")
        lines.append(
            "| {name} | {n_blocks} | {n_probes} | {frames} | {diff_rms} | {noise_rms} | "
            "{snr_pooled} | {cos} | {beta} | {ci} | {stopped} |".format(
                name=item.get("name"),
                n_blocks=_fmt(item.get("n_blocks")),
                n_probes=_fmt(item.get("n_probes")),
                frames=_fmt(item.get("frames")),
                diff_rms=_fmt(item.get("diff_rms")),
                noise_rms=_fmt(item.get("noise_rms")),
                snr_pooled=_fmt(item.get("snr_pooled")),
                cos=_fmt(item.get("cosine_vs_predicted")),
                beta=_fmt(beta.get("beta")),
                ci=f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if isinstance(ci, list) else "-",
                stopped=item.get("stopped_by") or "-",
            )
        )

    lines += [
        "",
        "## 逐块对差（复算 − 在线）",
        "",
        "| 方向 | 块 | diff_rms | noise_rms | diff_snr | cos |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for entry in document.get("blocks", []):
        if entry.get("status") != "ok":
            continue
        deviation = entry.get("deviation", {})
        lines.append(
            "| {d} | b{b:02d} | {r} | {n} | {s} | {c} |".format(
                d=entry.get("direction"),
                b=int(entry.get("block", 0)),
                r=_fmt(deviation.get("diff_rms")),
                n=_fmt(deviation.get("noise_rms")),
                s=_fmt(deviation.get("diff_snr")),
                c=_fmt(deviation.get("cosine_vs_predicted")),
            )
        )

    pair_rows = document.get("decorrelation", {}).get("empirical_pairs", [])
    bridge_rows = document.get("decorrelation", {}).get("bridge_pairs", [])
    lines += [
        "",
        "## 去相关核验",
        "",
        "| 对 | 实测余弦 | 设计余弦 |",
        "| --- | --- | --- |",
    ]
    for pair in [*pair_rows, *bridge_rows]:
        lines.append(
            f"| {pair['pair']} | {_fmt(pair['measured'])} | {_fmt(pair['design'])} |"
        )

    lines += [
        "",
        "## 与均匀逐模式方案对比",
        "",
        "| 指标 | 方向方案 | 均匀方案 | 说明 |",
        "| --- | --- | --- | --- |",
    ]
    for row in document.get("comparison_with_uniform", {}).get("rows", []):
        lines.append(
            f"| {row['metric']} | {_fmt(row['new'])} | {_fmt(row['old'])} | {row['note']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    """数字格式化：None/NaN 显示 ``-``，浮点 4 位有效数字。"""
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "-"
    return f"{number:.4g}"


def _write_synthetic(
    run_dir: Path,
    directions: tuple[str, ...],
    blocks: int,
    manifest_style: str = "list",
) -> tuple[dict[str, Any], dict[str, float]]:
    """造一份纯线性合成采集（默认 2 方向 × 2 块），返回（设计文档, 解析预期）。

    ``manifest_style`` 控制 ``manifest.json`` 的落盘形态：

    * ``"list"``（默认）——裸 JSON 列表，与 ``capture.capture`` 真实落盘一致；
    * ``"dict"``——``{"samples": [...]}``，覆盖旧文档 / 采集脚本自检的兼容分支。
    """
    crop = 64
    n_frames = 4
    sigma = 30.0
    exposure_ms = 1.0
    base = 1000.0
    amplitude = 400.0 * math.sqrt(2.0)  # 余弦基 rms = a/sqrt2 = 400

    axis = np.arange(crop, dtype=np.float64)
    patterns = {
        "E1": amplitude
        * np.cos(2.0 * math.pi * axis / crop)[None, :]
        * np.ones((crop, 1)),
        "E2": amplitude
        * np.cos(2.0 * math.pi * axis / crop)[:, None]
        * np.ones((1, crop)),
    }
    rng = np.random.default_rng(20261201)
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    for name in directions:
        pattern = patterns[name]
        for block in range(1, blocks + 1):
            for step, sign in enumerate(SIGN_PATTERN):
                label = f"d{name}_b{block:02d}_p{step}_{'+' if sign > 0 else '-'}"
                frames = (
                    base
                    + 0.5 * sign * pattern
                    + rng.normal(0.0, sigma, size=(n_frames, crop, crop))
                )
                raw = np.clip(np.round(frames), 0, 65535).astype(np.uint16)
                file_name = f"sample_{len(manifest):04d}.npz"
                np.savez_compressed(run_dir / file_name, raw_frames=raw)
                manifest.append(
                    {
                        "file": file_name,
                        "label": label,
                        "exposure_ms": exposure_ms,
                        "spot_xy": [crop / 2, crop / 2],
                    }
                )

    if manifest_style not in {"list", "dict"}:
        raise AnalysisError(
            f"未知 manifest_style: {manifest_style!r}（只支持 list / dict）"
        )
    manifest_payload: Any = (
        manifest if manifest_style == "list" else {"samples": manifest}
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, indent=2), encoding="utf-8"
    )

    n_directions = len(directions)
    design = {
        "schema": "direction_abba_design/1",
        "crop": crop,
        "crop_origin_xy": [0, 0],
        "directions": [
            {"name": name, "kind": "synthetic", "amp_rad": 0.05} for name in directions
        ],
        "direction_expected_cosines": [
            [1.0 if row == column else 0.0 for column in range(n_directions)]
            for row in range(n_directions)
        ],
    }
    design_path = run_dir.parent / "direction_design.json"
    design_path.write_text(json.dumps(design, indent=2), encoding="utf-8")
    np.savez_compressed(
        design_path.with_suffix(".npz"),
        predicted_diff=np.stack([patterns[name] for name in directions]),
        direction_names=np.asarray(list(directions)),
    )

    # 在线判读日志：写入解析预期值，用于打通「与日志对差」的代码路径。
    log_blocks = []
    for name in directions:
        for block in range(1, blocks + 1):
            log_blocks.append(
                {
                    "direction": name,
                    "block": block,
                    "status": "ok",
                    "diff_rms": 400.0,
                    "noise_rms": sigma / math.sqrt(n_frames),
                    "diff_snr": 400.0 / (sigma / math.sqrt(n_frames)),
                    "cosine_vs_predicted": 1.0,
                }
            )
    (run_dir / ADAPTIVE_LOG_NAME).write_text(
        json.dumps(
            {
                "schema": "direction_abba_capture/1",
                "screen_snr": 2.0,
                "target_snr": 6.0,
                "blocks": log_blocks,
                "directions": [
                    {"name": name, "stopped_by": "target_reached"}
                    for name in directions
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    expected = {
        "diff_rms": 400.0,
        "noise_rms": sigma / math.sqrt(n_frames),
        "diff_snr": 400.0 / (sigma / math.sqrt(n_frames)),
    }
    return design, expected


def self_test() -> int:
    """合成纯线性采集，校验标签解析、SNR、噪声传播、β、两种 manifest 形态与降级说明。"""
    checks: list[str] = []
    with tempfile.TemporaryDirectory(prefix="direction_abba_selftest_") as tmp:
        root = Path(tmp)
        run_dir = root / "run"
        design, expected = _write_synthetic(run_dir, ("E1", "E2"), 2)

        parsed = parse_label("dE1_b03_p2_-")
        assert parsed == {"name": "E1", "block": 3, "step": 2, "sign": -1}, parsed
        assert parse_label("p01_Z5_+0.10") is None
        checks.append("标签解析：dE1_b03_p2_- → (E1, 3, 2, -)，B-1 标签返回 None")

        document = analyse(
            run_dir, run_dir.parent / "direction_design.json", OLD_ANALYSIS, OLD_DESIGN
        )
        blocks = [entry for entry in document["blocks"] if entry["status"] == "ok"]
        assert len(blocks) == 4, [entry["status"] for entry in document["blocks"]]

        worst = 0.0
        for entry in blocks:
            relative = (
                abs(float(entry["diff_snr"]) - expected["diff_snr"])
                / expected["diff_snr"]
            )
            worst = max(worst, relative)
        assert worst <= 0.35, f"逐块 SNR 偏差 {worst:.3f} 超过 35%"
        checks.append(
            f"逐块 SNR：{len(blocks)} 块，最大偏差 {worst * 100:.1f}%（容差 35%）"
        )

        for summary in document["directions"]:
            block_noises = [
                float(entry["noise_rms"])
                for entry in document["blocks"]
                if entry["status"] == "ok" and entry["direction"] == summary["name"]
            ]
            propagated = math.sqrt(
                sum(value**2 for value in block_noises)
                / len(block_noises)
                / len(block_noises)
            )
            gap = abs(float(summary["noise_rms"]) - propagated)
            assert gap <= 1e-9 * max(propagated, 1.0), (
                summary["noise_rms"],
                propagated,
            )
            assert float(summary["noise_rms"]) < min(block_noises), "合并噪声应低于单块"
        checks.append("合并噪声：noise_pooled = sqrt(mean(noise_block²))，低于任一单块")

        for summary in document["directions"]:
            beta = float(summary["beta"]["beta"])
            assert abs(beta - 1.0) <= 0.05, (
                f"{summary['name']} β={beta:.4f} 偏离 1 超 5%"
            )
        checks.append("β：纯线性合成上两个方向均落在 1±0.05")

        online = document["online_comparison"]
        assert online["matched_blocks"] == 4, online
        assert all(
            value is not None for value in online["max_abs_deviation"].values()
        ), online
        checks.append("在线对差：4 块全部匹配，最大绝对偏差已给出")

        pairs = document["decorrelation"]["empirical_pairs"]
        assert len(pairs) == 1 and abs(pairs[0]["measured"]) < 0.05, pairs
        checks.append(
            f"去相关核验：E1_E2 实测余弦 {pairs[0]['measured']:.4f}（合成基正交）"
        )

        raw_manifest = json.loads(
            (run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        assert isinstance(raw_manifest, list), type(raw_manifest).__name__
        assert len(raw_manifest) == 16, len(raw_manifest)
        checks.append(
            "manifest 形态：主 fixture 落盘为裸 JSON 列表（与 capture.capture 一致）"
        )

        dict_dir = root / "dict_run"
        _write_synthetic(dict_dir, ("E1",), 1, manifest_style="dict")
        dict_rows = load_manifest(dict_dir)
        dict_document = analyse(
            dict_dir,
            dict_dir.parent / "direction_design.json",
            OLD_ANALYSIS,
            OLD_DESIGN,
        )
        assert [entry["status"] for entry in dict_document["blocks"]] == ["ok"]
        assert dict_document["directions"][0]["n_blocks"] == 1
        assert abs(float(dict_document["directions"][0]["beta"]["beta"]) - 1.0) <= 0.05
        manifest_path = dict_dir / "manifest.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))["samples"]
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        list_rows = load_manifest(dict_dir)
        assert list_rows == dict_rows, "同一批行写成两种形态时应读出完全相同"
        checks.append(
            "manifest 兼容：dict 形态可完整判读（1 方向 1 块），改写为裸 list 后行完全一致"
        )

        log_path = run_dir / "adaptive_log.json"
        log_doc = json.loads(log_path.read_text(encoding="utf-8"))
        for entry in log_doc["directions"]:
            entry["stopped_by"] = "incomplete_block"
            entry["blocks"] = [
                {"block": 1, "status": "incomplete", "found": 0, "expected": 4}
            ]
        log_doc["blocks"] = [
            {
                "direction": entry["name"],
                "block": 1,
                "status": "incomplete",
                "found": 0,
                "expected": 4,
            }
            for entry in log_doc["directions"]
        ]
        log_path.write_text(json.dumps(log_doc, indent=2), encoding="utf-8")
        degraded_document = analyse(
            run_dir, run_dir.parent / "direction_design.json", OLD_ANALYSIS, OLD_DESIGN
        )
        degraded_verdict = degraded_document["adaptive_log_verdict"]
        assert degraded_verdict["degraded"] is True, degraded_verdict
        assert degraded_verdict["online_incomplete_directions"] == ["E1", "E2"]
        assert all(entry["status"] == "ok" for entry in degraded_document["directions"])
        checks.append(
            "incomplete_block 降级：在线判为 incomplete 时给出说明，离线仍输出 2 方向结果"
        )

    for line in checks:
        logger.info(f"self-test PASS: {line}")
    logger.info("self-test 全部通过，临时目录已删除")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """命令行：``--run``/``--design`` 为主路径，``--self-test`` 独立运行。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="采集目录（含 manifest.json）")
    parser.add_argument(
        "--design", type=Path, help="方向设计 JSON（同名 .npz 必须存在）"
    )
    parser.add_argument(
        "--out-json", type=Path, default=None, help="默认写到 --run 目录"
    )
    parser.add_argument(
        "--out-md", type=Path, default=None, help="可选：极简 Markdown 表"
    )
    parser.add_argument(
        "--old-analysis",
        type=Path,
        default=OLD_ANALYSIS,
        help="原均匀方案判读 JSON（只读）",
    )
    parser.add_argument(
        "--old-design",
        type=Path,
        default=OLD_DESIGN,
        help="原均匀方案采样设计 JSON（只读）",
    )
    parser.add_argument("--self-test", action="store_true", help="用合成数据自检")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 入口；数据不匹配时返回 2 并给出一句清晰的错误。"""
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if args.run is None or args.design is None:
        logger.error("需要 --run 与 --design（或用 --self-test）")
        return 2

    try:
        document = analyse(args.run, args.design, args.old_analysis, args.old_design)
    except AnalysisError as exc:
        logger.error(str(exc))
        return 2

    out_json = (
        Path(args.out_json) if args.out_json is not None else args.run / OUT_JSON_NAME
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(jsonable(document), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(f"判读结果已写入 {out_json}")

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown(document), encoding="utf-8")
        logger.info(f"Markdown 已写入 {args.out_md}")

    for item in document["directions"]:
        if item.get("status") == "ok":
            logger.info(
                f"{item['name']}: blocks={item['n_blocks']} snr={item['snr_pooled']:.2f} "
                f"cos={item['cosine_vs_predicted']:.3f}"
            )
        else:
            logger.warning(f"{item['name']}: {item.get('status')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
