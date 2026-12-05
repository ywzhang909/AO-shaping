# -*- coding: utf-8 -*-
"""train 划分采集的离线索引核对（plan-only，只读）。

把 ``docs/dev/train_split_capture_checklist_20261203.md`` §5 的前几项人工检查
落成可重复的离线核对，供 ``refit_transfer_forward.py --dry-run`` 解封前出具证据。
**不实现重拟合**，只在结果 JSON 里给出 train 行的指针与计数。

核对项（每项给出 ``PASS`` / ``FAIL`` / ``SKIP`` / ``ERROR`` 与证据数字）
--------------------------------------------------------------------
1. ``.capture_done`` 存在且 ``early_stopped=false``（默认要求，可用
   ``--no-require-early-stop-clean`` 放宽为 SKIP），并核对探针总数。
2. ``manifest.json`` 总行数 = train + calibration；split 计数分别对齐计划。
3. train 行 label 正则、Z5..Z11 全覆盖、每 ``repeat × mode`` 的 ``+ - - +``
   ABBA 顺序与每 ``mode × repeat × sign`` 计数表。
4. ``config.json`` 的 ``cam_id`` / ``slm_number`` 与 ``split``（split 字段缺失时
   回落到 ``probe_plan.json``）。
5. 记录在 ``config.json`` 的脚本 hash 与当前工作树文件对比。注意：
   ``capture.py`` 写进 config 的 ``script_sha256`` 是**采集管线模块**
   ``src/ao_shaping/tools/slm/transfer/capture.py`` 的 SHA256，不是 CLI 脚本的；
   本项同时打印 CLI 脚本 ``scripts/slm/single_mode_abba_capture_20261130.py``
   的当前 SHA256 供对照。
6. ``sample_*.npz`` 与 manifest 行一一对应、编号连续、可读且含 ``raw_frames``，
   帧数与该行 ``frames`` 长度一致。
7. 相机位置索引（仅只读枚举）：index 1 == 光路相机、index 0 == 另一台。
   **只调用大恒 SDK 的 ``update_device_list()``，绝不 ``open()`` / ``start grab``**。
   SDK 不可导入或相机不在线时本项 SKIP，并提示按清单 §2 人工核对；
   ``--skip-camera-index`` 可显式跳过。

退出码
------
0 = 没有 FAIL / ERROR（SKIP 允许）；1 = 有 FAIL 或 ERROR；2 = 参数 / 输入错误
（目录不存在、``--data-dir`` 不是目录等）。

用法::

    python scripts/slm/verify_train_split_capture_20261203.py \
        --data-dir data/debug/slm_transfer/b1_single_mode_train_20261203
    python scripts/slm/verify_train_split_capture_20261203.py \
        --data-dir <dir> --skip-camera-index --out <dir>
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]

#: 采集 CLI 脚本（其 ``build_plan`` 生成 train 探针）。
CAPTURE_SCRIPT = ROOT / "scripts/slm/single_mode_abba_capture_20261130.py"
#: 真正写 ``config.json['script_sha256']`` 的采集管线模块。
CAPTURE_PIPELINE = ROOT / "src/ao_shaping/tools/slm/transfer/capture.py"

DEFAULT_MODES = tuple(range(5, 12))
DEFAULT_REPEATS = 6
DEFAULT_SIGN_PATTERN = (1, -1, -1, 1)
DEFAULT_FRAMES = 5
DEFAULT_CALIBRATION_LABELS = (
    "reference_start",
    "ramp_x_64_-1",
    "ramp_x_64_1",
    "ramp_x_128_-1",
    "ramp_x_128_1",
    "ramp_y_64_-1",
    "ramp_y_64_1",
    "ramp_y_128_-1",
    "ramp_y_128_1",
    "reference_end",
)

TRAIN_LABEL_RE = re.compile(
    r"^p(?P<repeat>\d{2})_Z(?P<mode>\d+)_(?P<sign>[+-])(?P<amp>\d\.\d{2})$"
)

#: 光路相机与另一台相机的序列号（可用 CLI 覆盖，见 ``--expect-index-*-sn``）。
EXPECT_INDEX_0_SN = "FJB24112219"
EXPECT_INDEX_1_SN = "FJB24112232"

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"
ERROR = "ERROR"

_SCHEMA = "verify_train_split_capture_20261203/1"


@dataclass
class CheckResult:
    """单项核对结果。"""

    check_id: str
    name: str
    verdict: str
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.check_id,
            "name": self.name,
            "verdict": self.verdict,
            "detail": self.detail,
            "evidence": self.evidence,
        }


@dataclass
class BatchContext:
    """一个批次目录的原始内容与加载错误。"""

    data_dir: Path
    manifest_path: Path
    config_path: Path
    plan_path: Path
    capture_done_path: Path
    manifest: list[dict[str, Any]] | None = None
    config: dict[str, Any] | None = None
    plan: dict[str, Any] | None = None
    capture_done: dict[str, Any] | None = None
    load_errors: dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 通用读取
# --------------------------------------------------------------------------- #


def sha256_file(path: Path) -> str | None:
    """文件 SHA256；文件不存在或不可读返回 ``None``。"""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def sha256_prefix(path: Path, length: int = 16) -> str | None:
    """SHA256 前 ``length`` 位，方便日志里并排比较。"""
    digest = sha256_file(path)
    return None if digest is None else digest[:length]


def git_head_sha256(relative: str) -> str | None:
    """``HEAD:<relative>`` 的 SHA256；非 git 仓库 / 路径不在 HEAD 时返回 ``None``。"""
    try:
        blob = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"HEAD:{relative}"],
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return hashlib.sha256(blob).hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    """读 ``manifest.json``：本仓库是 JSON 数组；也容忍 ``{"rows": [...]}``。"""
    payload = _read_json(path)
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        return [row for row in payload["rows"] if isinstance(row, dict)]
    raise ValueError("manifest.json 既不是行数组，也不是 {'rows': [...]}")


def _load_context(data_dir: Path) -> BatchContext:
    ctx = BatchContext(
        data_dir=data_dir,
        manifest_path=data_dir / "manifest.json",
        config_path=data_dir / "config.json",
        plan_path=data_dir / "probe_plan.json",
        capture_done_path=data_dir / ".capture_done",
    )
    try:
        ctx.manifest = _load_manifest(ctx.manifest_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        ctx.load_errors["manifest"] = f"{type(exc).__name__}: {exc}"
    try:
        ctx.config = _read_json(ctx.config_path)
        if not isinstance(ctx.config, dict):
            raise ValueError("config.json 顶层不是对象")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        ctx.config = None
        ctx.load_errors["config"] = f"{type(exc).__name__}: {exc}"
    if ctx.plan_path.is_file():
        try:
            ctx.plan = _read_json(ctx.plan_path)
            if not isinstance(ctx.plan, dict):
                raise ValueError("probe_plan.json 顶层不是对象")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            ctx.plan = None
            ctx.load_errors["probe_plan"] = f"{type(exc).__name__}: {exc}"
    if ctx.capture_done_path.is_file():
        try:
            ctx.capture_done = _read_json(ctx.capture_done_path)
            if not isinstance(ctx.capture_done, dict):
                raise ValueError(".capture_done 顶层不是对象")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            ctx.capture_done = None
            ctx.load_errors["capture_done"] = f"{type(exc).__name__}: {exc}"
    return ctx


# --------------------------------------------------------------------------- #
# 结构与期望
# --------------------------------------------------------------------------- #


def row_split(row: dict[str, Any]) -> str:
    """行的划分：优先显式 ``split``，缺失时按 label 形态推断。"""
    raw = row.get("split")
    if isinstance(raw, str) and raw:
        return raw
    label = row.get("label")
    if isinstance(label, str) and label.startswith("p"):
        return "train"
    return "calibration"


def _expected_structure(
    plan: dict[str, Any] | None,
    train_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """从 ``probe_plan.json`` 推期望；无计划文件时按 train 行自描述。"""
    if plan is not None:
        modes = [int(mode) for mode in plan.get("modes", DEFAULT_MODES)]
        repeats = int(plan.get("repeats", DEFAULT_REPEATS))
        sign_pattern = [int(sign) for sign in plan.get("sign_pattern", DEFAULT_SIGN_PATTERN)]
        n_train = plan.get("n_probes")
        n_train = (
            int(n_train)
            if isinstance(n_train, int) and n_train > 0
            else len(modes) * repeats * len(sign_pattern)
        )
        calibration_labels = plan.get("calibration_labels")
        if not isinstance(calibration_labels, list) or not calibration_labels:
            calibration_labels = list(DEFAULT_CALIBRATION_LABELS)
        source = "probe_plan.json"
    else:
        parsed = [TRAIN_LABEL_RE.fullmatch(str(row.get("label", ""))) for row in train_rows]
        modes = sorted(
            {int(match.group("mode")) for match in parsed if match is not None} or DEFAULT_MODES
        )
        repeats = max(
            (int(match.group("repeat")) for match in parsed if match is not None),
            default=DEFAULT_REPEATS,
        )
        sign_pattern = list(DEFAULT_SIGN_PATTERN)
        n_train = len(modes) * repeats * len(sign_pattern)
        calibration_labels = list(DEFAULT_CALIBRATION_LABELS)
        source = "manifest(train rows)+默认参数"
    return {
        "modes": modes,
        "repeats": repeats,
        "sign_pattern": sign_pattern,
        "n_train": n_train,
        "calibration_labels": [str(label) for label in calibration_labels],
        "n_calibration": len(calibration_labels),
        "n_total": n_train + len(calibration_labels),
        "source": source,
    }


def _parse_train_labels(train_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """解析 train label，返回 ``(parsed, bad_labels)``。"""
    parsed: list[dict[str, Any]] = []
    bad: list[str] = []
    for row in train_rows:
        label = str(row.get("label", ""))
        match = TRAIN_LABEL_RE.fullmatch(label)
        if match is None:
            bad.append(label)
            continue
        parsed.append(
            {
                "label": label,
                "repeat": int(match.group("repeat")),
                "mode": int(match.group("mode")),
                "sign": match.group("sign"),
                "amp": float(match.group("amp")),
            }
        )
    return parsed, bad


# --------------------------------------------------------------------------- #
# 各项核对
# --------------------------------------------------------------------------- #


def _check_capture_done(
    ctx: BatchContext,
    expected: dict[str, Any],
    require_clean: bool,
) -> CheckResult:
    name = ".capture_done 完整且未早停"
    evidence: dict[str, Any] = {
        "path": str(ctx.capture_done_path),
        "exists": ctx.capture_done_path.is_file(),
        "expected_probes": expected["n_total"],
        "load_error": ctx.load_errors.get("capture_done"),
    }
    if not ctx.capture_done_path.is_file():
        verdict = FAIL if require_clean else SKIP
        return CheckResult(
            "capture_done",
            name,
            verdict,
            "缺少 .capture_done，无法确认采集正常结束" if require_clean else "缺少 .capture_done（已放宽为 SKIP）",
            evidence,
        )
    if ctx.capture_done is None:
        return CheckResult(
            "capture_done", name, FAIL, ".capture_done 不是可解析的 JSON 对象", evidence
        )
    evidence["early_stopped"] = ctx.capture_done.get("early_stopped")
    evidence["probes"] = ctx.capture_done.get("probes")
    early = ctx.capture_done.get("early_stopped")
    issues: list[str] = []
    if early is True:
        issues.append("early_stopped=true")
    elif early is not False and require_clean:
        issues.append(f"early_stopped 不是显式 false（{early!r}）")
    probes = ctx.capture_done.get("probes")
    if isinstance(probes, int) and probes != expected["n_total"]:
        issues.append(f"probes={probes} != 期望 {expected['n_total']}")
    if issues:
        verdict = FAIL if (require_clean or early is False) else SKIP
        return CheckResult("capture_done", name, verdict, "；".join(issues), evidence)
    return CheckResult(
        "capture_done", name, PASS, "early_stopped=false 且探针数对齐", evidence
    )


def _check_manifest_rows(
    ctx: BatchContext,
    expected: dict[str, Any],
) -> CheckResult:
    name = "manifest.json 行数与 split 计数"
    evidence: dict[str, Any] = {
        "expected_total": expected["n_total"],
        "expected_train": expected["n_train"],
        "expected_calibration": expected["n_calibration"],
        "expected_source": expected["source"],
    }
    if ctx.manifest is None:
        return CheckResult(
            "manifest_rows",
            name,
            ERROR,
            f"无法读取 manifest.json：{ctx.load_errors.get('manifest')}",
            evidence,
        )
    split_counts: Counter[str] = Counter(row_split(row) for row in ctx.manifest)
    total = len(ctx.manifest)
    evidence.update(
        total_rows=total,
        split_counts=dict(split_counts),
    )
    other = {split: count for split, count in split_counts.items() if split not in {"train", "calibration"}}
    issues: list[str] = []
    if total != expected["n_total"]:
        issues.append(f"总行数 {total} != 期望 {expected['n_total']}")
    if split_counts.get("train", 0) != expected["n_train"]:
        issues.append(
            f"train 行 {split_counts.get('train', 0)} != 期望 {expected['n_train']}"
        )
    if split_counts.get("calibration", 0) != expected["n_calibration"]:
        issues.append(
            f"calibration 行 {split_counts.get('calibration', 0)} != 期望 {expected['n_calibration']}"
        )
    if other:
        issues.append(f"出现其它 split：{other}")
    if issues:
        return CheckResult("manifest_rows", name, FAIL, "；".join(issues), evidence)
    return CheckResult("manifest_rows", name, PASS, "行数与 split 计数对齐计划", evidence)


def _check_manifest_modes_abba(
    ctx: BatchContext,
    expected: dict[str, Any],
) -> CheckResult:
    name = "Z5..Z11 覆盖与 ABBA 结构"
    evidence: dict[str, Any] = {
        "expected_modes": expected["modes"],
        "expected_repeats": expected["repeats"],
        "expected_sign_pattern": expected["sign_pattern"],
    }
    if ctx.manifest is None:
        return CheckResult(
            "manifest_modes_abba",
            name,
            ERROR,
            f"无法读取 manifest.json：{ctx.load_errors.get('manifest')}",
            evidence,
        )
    train_rows = [row for row in ctx.manifest if row_split(row) == "train"]
    parsed, bad_labels = _parse_train_labels(train_rows)
    evidence["bad_label_count"] = len(bad_labels)
    evidence["bad_labels"] = bad_labels[:10]

    issues: list[str] = []
    if bad_labels:
        issues.append(f"{len(bad_labels)} 个 train label 不匹配 p??_Z?_[+-]0.10")

    observed_modes = sorted({item["mode"] for item in parsed})
    evidence["observed_modes"] = observed_modes
    if observed_modes != sorted(expected["modes"]):
        issues.append(f"模式覆盖 {observed_modes} != 期望 {sorted(expected['modes'])}")

    # 每个 (repeat, mode) 的连续符号块必须是计划里的 ABBA 回文。
    groups: dict[tuple[int, int], list[str]] = {}
    for item in parsed:
        groups.setdefault((item["repeat"], item["mode"]), []).append(item["sign"])
    expected_signs = ["+" if sign > 0 else "-" for sign in expected["sign_pattern"]]
    expected_cells = {
        (repeat, mode)
        for repeat in range(1, expected["repeats"] + 1)
        for mode in expected["modes"]
    }
    observed_cells = set(groups)
    evidence["expected_block_count"] = len(expected_cells)
    evidence["observed_block_count"] = len(observed_cells)
    bad_blocks = {
        f"p{repeat:02d}_Z{mode}": signs
        for (repeat, mode), signs in groups.items()
        if signs != expected_signs
    }
    if bad_blocks:
        issues.append(f"{len(bad_blocks)} 个 repeat×mode 块不是 {expected_signs}（示例 {list(bad_blocks.items())[:3]}）")
    if observed_cells != expected_cells:
        issues.append(
            "repeat×mode 组合不完整：缺 "
            f"{sorted(expected_cells - observed_cells)[:5]}，多 {sorted(observed_cells - expected_cells)[:5]}"
        )

    per_sign = Counter(item["sign"] for item in parsed)
    sign_matrix: dict[str, dict[str, dict[str, int]]] = {}
    cell_counts: Counter[tuple[int, int, str]] = Counter(
        (item["mode"], item["repeat"], item["sign"]) for item in parsed
    )
    bad_cells: list[dict[str, Any]] = []
    for mode in expected["modes"]:
        mode_key = f"Z{mode}"
        sign_matrix[mode_key] = {}
        for repeat in range(1, expected["repeats"] + 1):
            repeat_key = f"p{repeat:02d}"
            mode_sign_counts: dict[str, int] = {}
            for sign in ("+", "-"):
                count = cell_counts.get((mode, repeat, sign), 0)
                mode_sign_counts[sign] = count
                if count != expected_signs.count(sign):
                    bad_cells.append(
                        {"mode": mode, "repeat": repeat, "sign": sign, "count": count,
                         "expected": expected_signs.count(sign)}
                    )
            sign_matrix[mode_key][repeat_key] = mode_sign_counts
    evidence["sign_total"] = dict(per_sign)
    evidence["sign_matrix"] = sign_matrix
    evidence["bad_cells"] = bad_cells[:10]
    if bad_cells:
        issues.append(f"{len(bad_cells)} 个 mode×repeat×sign 计数不符（示例 {bad_cells[:3]}）")

    # 与 probe_plan.json 的行序、mode、符号双重核对。
    if ctx.plan is None:
        evidence["plan_crosscheck"] = None
        evidence["plan_note"] = "无 probe_plan.json，跳过计划交叉核对"
    else:
        plan_rows = ctx.plan.get("plan")
        plan_rows = plan_rows if isinstance(plan_rows, list) else []
        mismatches: list[dict[str, Any]] = []
        if len(plan_rows) != len(train_rows):
            issues.append(f"probe_plan plan 长度 {len(plan_rows)} != train 行 {len(train_rows)}")
        for index, (row, plan_row) in enumerate(zip(train_rows, plan_rows)):
            plan_label = plan_row.get("label")
            if row.get("label") != plan_label:
                mismatches.append({"index": index, "manifest": row.get("label"), "plan": plan_label})
                continue
            plan_mode = plan_row.get("mode")
            if plan_mode is not None and int(plan_mode) != int(TRAIN_LABEL_RE.fullmatch(str(plan_label)).group("mode")):
                mismatches.append({"index": index, "plan_mode": plan_mode, "label": plan_label})
            amp = plan_row.get("amp_rad")
            if amp is not None:
                expected_sign = "+" if float(amp) > 0 else "-"
                # label 形如 p01_Z5_+0.10，符号在最后一段的首位。
                label_sign = str(plan_label).split("_")[-1][:1]
                if label_sign != expected_sign:
                    mismatches.append({"index": index, "amp_rad": amp, "label": plan_label})
        evidence["plan_crosscheck"] = {"plan_rows": len(plan_rows), "mismatches": mismatches[:10]}
        if mismatches:
            issues.append(f"probe_plan 交叉核对 {len(mismatches)} 处不符")

    if issues:
        return CheckResult("manifest_modes_abba", name, FAIL, "；".join(issues), evidence)
    return CheckResult(
        "manifest_modes_abba",
        name,
        PASS,
        f"{len(expected['modes'])} 模覆盖、ABBA 顺序与计数均对齐",
        evidence,
    )


def _first_present(mapping: dict[str, Any], names: tuple[str, ...]) -> tuple[str | None, Any]:
    for name in names:
        if name in mapping:
            return name, mapping[name]
    return None, None


def _check_config_identity(ctx: BatchContext) -> CheckResult:
    name = "config.json 身份字段（cam_id / slm_number / split）"
    evidence: dict[str, Any] = {}
    if ctx.config is None:
        return CheckResult(
            "config_identity",
            name,
            ERROR,
            f"无法读取 config.json：{ctx.load_errors.get('config')}",
            evidence,
        )
    issues: list[str] = []

    cam_field, cam_value = _first_present(ctx.config, ("cam_id", "camera_index", "camera_id", "cam_index"))
    evidence["cam_field"] = cam_field
    evidence["cam_value"] = cam_value
    if cam_field is None:
        issues.append("缺少 cam_id/camera_index 字段")
    elif cam_value != 1:
        issues.append(f"{cam_field}={cam_value!r} != 1（index 1 才是光路相机）")

    slm_field, slm_value = _first_present(ctx.config, ("slm_number", "slm_id", "slm_index"))
    evidence["slm_field"] = slm_field
    evidence["slm_value"] = slm_value
    if slm_field is None:
        issues.append("缺少 slm_number/slm_id 字段")
    elif slm_value != 1:
        issues.append(f"{slm_field}={slm_value!r} != 1")

    config_split = ctx.config.get("split")
    split_source = "config.json"
    if config_split is None and ctx.plan is not None:
        config_split = ctx.plan.get("split")
        split_source = "probe_plan.json"
    evidence["split_source"] = split_source
    evidence["split"] = config_split
    if config_split is None:
        issues.append("config.json 与 probe_plan.json 都没有 split 字段")
    elif str(config_split) != "train":
        issues.append(f"split={config_split!r} != 'train'")

    evidence["note"] = (
        "本仓库 config.json 不写 split；该行从 probe_plan.json 取证"
        if split_source == "probe_plan.json"
        else ""
    )
    if issues:
        return CheckResult("config_identity", name, FAIL, "；".join(issues), evidence)
    return CheckResult(
        "config_identity",
        name,
        PASS,
        f"cam_id=1、slm_number=1、split=train（来源 {split_source}）",
        evidence,
    )


def _check_script_hash(ctx: BatchContext) -> CheckResult:
    name = "config 记录的脚本 hash 可复现（工作树 / HEAD）"
    pipeline_rel = CAPTURE_PIPELINE.relative_to(ROOT).as_posix()
    cli_rel = CAPTURE_SCRIPT.relative_to(ROOT).as_posix()
    pipeline_worktree = sha256_file(CAPTURE_PIPELINE)
    pipeline_head = git_head_sha256(pipeline_rel)
    cli_worktree = sha256_file(CAPTURE_SCRIPT)
    cli_head = git_head_sha256(cli_rel)
    evidence: dict[str, Any] = {
        "hash_fields_checked": ["script_sha256", "script_hash", "capture_script_sha256"],
        "pipeline_path": str(CAPTURE_PIPELINE),
        "cli_path": str(CAPTURE_SCRIPT),
        "pipeline_worktree_sha256": pipeline_worktree,
        "pipeline_head_sha256": pipeline_head,
        "cli_worktree_sha256": cli_worktree,
        "cli_head_sha256": cli_head,
        "pipeline_worktree_prefix16": pipeline_worktree[:16] if pipeline_worktree else None,
        "pipeline_head_prefix16": pipeline_head[:16] if pipeline_head else None,
        "cli_worktree_prefix16": cli_worktree[:16] if cli_worktree else None,
        "cli_head_prefix16": cli_head[:16] if cli_head else None,
        "cli_worktree_equals_head": (
            None if cli_head is None or cli_worktree is None else cli_worktree == cli_head
        ),
        "note": (
            "capture.py 写进 config 的 script_sha256 是采集管线模块的 SHA256，"
            "不是 CLI 脚本；本项同时核对 CLI 脚本工作树是否等于 HEAD。"
        ),
    }
    if ctx.config is None:
        return CheckResult(
            "script_hash",
            name,
            ERROR,
            f"无法读取 config.json：{ctx.load_errors.get('config')}",
            evidence,
        )
    hash_field, recorded = _first_present(
        ctx.config, ("script_sha256", "script_hash", "capture_script_sha256")
    )
    evidence["hash_field"] = hash_field
    evidence["recorded_sha256"] = recorded
    recorded_norm = str(recorded).lower() if isinstance(recorded, str) else None
    evidence["recorded_prefix16"] = recorded_norm[:16] if recorded_norm else None
    if not recorded_norm:
        return CheckResult(
            "script_hash",
            name,
            FAIL,
            "config.json 没有可用的脚本 hash 字段",
            evidence,
        )
    candidates = {
        "pipeline_worktree": pipeline_worktree,
        "pipeline_head": pipeline_head,
        "cli_worktree": cli_worktree,
        "cli_head": cli_head,
    }
    matched = [
        key
        for key, digest in candidates.items()
        if isinstance(digest, str) and digest.lower() == recorded_norm
    ]
    evidence["matched"] = matched
    if not matched:
        message = (
            f"记录 {evidence['recorded_prefix16']} 与 pipeline 工作树 "
            f"{evidence['pipeline_worktree_prefix16']} / HEAD "
            f"{evidence['pipeline_head_prefix16']}、cli 工作树 "
            f"{evidence['cli_worktree_prefix16']} / HEAD "
            f"{evidence['cli_head_prefix16']} 均不符"
        )
        if evidence["cli_worktree_equals_head"]:
            message += "（CLI 脚本工作树=HEAD，问题在 config 记录的管线 hash 不可复现）"
        return CheckResult("script_hash", name, FAIL, message, evidence)
    cli_note = (
        "；CLI 脚本工作树与 HEAD 一致"
        if evidence["cli_worktree_equals_head"]
        else "；CLI 脚本工作树与 HEAD 不一致"
    )
    return CheckResult(
        "script_hash",
        name,
        PASS,
        f"记录 hash 命中 {matched[0]}（前 16 位 {evidence['recorded_prefix16']}）{cli_note}",
        evidence,
    )


def _npz_member_shape(path: Path, key: str) -> tuple[tuple[int, ...], str] | None:
    """从 ``.npz``（zip）里只读 ``<key>.npy`` 头部，取 shape/dtype，不加载数据。"""
    member = f"{key}.npy"
    try:
        with zipfile.ZipFile(path) as archive:
            if member not in archive.namelist():
                return None
            with archive.open(member) as handle:
                preamble = handle.read(8)
                if preamble[:6] != b"\x93NUMPY":
                    return None
                major = preamble[6]
                if major == 1:
                    header_len = int.from_bytes(handle.read(2), "little")
                elif major in (2, 3):
                    header_len = int.from_bytes(handle.read(4), "little")
                else:
                    return None
                header = handle.read(header_len).decode("utf-8")
        meta = ast.literal_eval(header)
        if not isinstance(meta, dict):
            return None
        shape = tuple(int(size) for size in meta["shape"])
        dtype = str(meta["descr"])
        return shape, dtype
    except (OSError, ValueError, KeyError, SyntaxError, zipfile.BadZipFile):
        return None


def _check_npz_integrity(
    ctx: BatchContext,
    expected: dict[str, Any],
) -> CheckResult:
    name = "sample_*.npz 与 manifest 一一对应且可读"
    evidence: dict[str, Any] = {"expected_npz": expected["n_total"]}
    if ctx.manifest is None:
        return CheckResult(
            "npz_integrity",
            name,
            ERROR,
            f"无法读取 manifest.json：{ctx.load_errors.get('manifest')}",
            evidence,
        )
    rows = ctx.manifest
    referenced = [str(row.get("file", "")) for row in rows]
    evidence["referenced_rows"] = len(referenced)
    evidence["unique_referenced"] = len(set(referenced))
    dupes = [name for name, count in Counter(referenced).items() if count > 1 and name]
    evidence["duplicate_references"] = dupes[:10]

    config_frames = None
    if isinstance(ctx.config, dict) and isinstance(ctx.config.get("frames"), int):
        config_frames = int(ctx.config["frames"])

    missing: list[str] = []
    unreadable: list[dict[str, Any]] = []
    wrong_shape: list[dict[str, Any]] = []
    npz_bytes = 0
    first_summary: dict[str, Any] | None = None
    for index, row in enumerate(rows):
        relative = str(row.get("file", ""))
        path = ctx.data_dir / relative
        if not relative or not path.is_file():
            missing.append(relative or f"<row {index} 无 file>")
            continue
        npz_bytes += path.stat().st_size
        shape_info = _npz_member_shape(path, "raw_frames")
        if shape_info is None:
            unreadable.append({"file": relative, "reason": "不是含 raw_frames 的可读 npz"})
            continue
        shape, dtype = shape_info
        frame_list = row.get("frames")
        expected_frames = (
            len(frame_list)
            if isinstance(frame_list, list) and frame_list
            else config_frames
        )
        if first_summary is None:
            first_summary = {
                "file": relative,
                "raw_frames_shape": list(shape),
                "raw_frames_dtype": dtype,
            }
        if expected_frames is not None and (len(shape) != 3 or shape[0] != expected_frames):
            wrong_shape.append(
                {
                    "file": relative,
                    "raw_frames_shape": list(shape),
                    "expected_frames": expected_frames,
                }
            )

    on_disk = sorted(path.name for path in ctx.data_dir.glob("sample_*.npz"))
    referenced_names = sorted({name for name in referenced if name})
    extras_on_disk = sorted(set(on_disk) - set(referenced_names))
    absent_from_disk = sorted(set(referenced_names) - set(on_disk))

    parsed_indices: list[int] = []
    name_pattern = re.compile(r"^sample_(\d{4})\.npz$")
    for referenced_name in referenced_names:
        match = name_pattern.fullmatch(referenced_name)
        if match is not None:
            parsed_indices.append(int(match.group(1)))
    sequence_issue: str | None = None
    if parsed_indices and len(parsed_indices) == len(referenced_names):
        expected_indices = list(range(len(referenced_names)))
        if sorted(parsed_indices) != expected_indices:
            sequence_issue = (
                f"编号不连续：{min(parsed_indices)}..{max(parsed_indices)}，"
                f"应为 0..{len(referenced_names) - 1}"
            )
        for index, row in enumerate(rows):
            file_name = str(row.get("file", ""))
            row_match = name_pattern.fullmatch(file_name)
            if row_match is not None and int(row_match.group(1)) != index:
                sequence_issue = f"行序与文件名不一致：第 {index} 行引用 {file_name}"
                break
    evidence.update(
        on_disk_npz=len(on_disk),
        npz_total_bytes=npz_bytes,
        npz_total_mb=round(npz_bytes / (1024 * 1024), 3),
        missing=missing[:10],
        missing_count=len(missing),
        unreadable=unreadable[:10],
        wrong_shape=wrong_shape[:10],
        wrong_shape_count=len(wrong_shape),
        extras_on_disk=extras_on_disk[:10],
        absent_from_disk=absent_from_disk[:10],
        sequence_issue=sequence_issue,
        first_npz=first_summary,
        expected_frames=config_frames,
    )

    other_files: dict[str, int] = {}
    for path in sorted(ctx.data_dir.iterdir()):
        if path.is_file() and path.suffix == ".npz" and path.name.startswith("sample_"):
            continue
        if path.is_file():
            other_files[path.name] = path.stat().st_size
    evidence["other_files"] = other_files
    evidence["total_files"] = len([p for p in ctx.data_dir.iterdir() if p.is_file()])

    issues: list[str] = []
    if missing:
        issues.append(f"{len(missing)} 个 manifest 引用的 npz 缺失")
    if unreadable:
        issues.append(f"{len(unreadable)} 个 npz 不可读或缺 raw_frames")
    if wrong_shape:
        issues.append(f"{len(wrong_shape)} 个 npz 的 raw_frames 帧数与 manifest 不符")
    if dupes:
        issues.append(f"{len(dupes)} 个 npz 被多行引用")
    if extras_on_disk or absent_from_disk:
        issues.append(
            f"npz 集合不一致：磁盘多 {len(extras_on_disk)}、缺 {len(absent_from_disk)}"
        )
    if sequence_issue:
        issues.append(sequence_issue)
    if issues:
        return CheckResult("npz_integrity", name, FAIL, "；".join(issues), evidence)
    return CheckResult(
        "npz_integrity",
        name,
        PASS,
        f"{len(referenced)} 个 npz 全部可读且与行序一致",
        evidence,
    )


def _default_camera_probe() -> Any:
    """只读枚举：调用 SDK ``update_device_list()``，不 ``open()``。"""
    from ao_shaping.drivers.ccd.daheng.discovery import enumerate_devices

    return enumerate_devices()


def _device_sn(device: Any) -> str | None:
    if isinstance(device, dict):
        for key in ("sn", "serial", "serial_number", "SerialNumber"):
            value = device.get(key)
            if value not in (None, ""):
                return str(value)
        return None
    for attribute in ("sn", "serial", "serial_number"):
        value = getattr(device, attribute, None)
        if value not in (None, ""):
            return str(value)
    return None


def _check_camera_index(
    skipped: bool,
    expected_index_0: str,
    expected_index_1: str,
    probe: Callable[[], Any] | None,
) -> CheckResult:
    name = "相机位置索引（只读枚举，不 open）"
    evidence: dict[str, Any] = {
        "only_enumerate_not_open": True,
        "expected_index_0_sn": expected_index_0,
        "expected_index_1_sn": expected_index_1,
        "method": "Daheng SDK update_device_list()（只枚举，未 open / 未 start grab）",
    }
    if skipped:
        return CheckResult(
            "camera_index",
            name,
            SKIP,
            "按 --skip-camera-index 跳过；请按清单 §2 人工核对索引 0/1",
            evidence,
        )
    probe_fn = probe or _default_camera_probe
    try:
        discovery = probe_fn()
    except Exception as exc:  # SDK/驱动异常不升级为 ERROR：按硬件纪律 SKIP 并提示人工核对
        evidence["exception"] = f"{type(exc).__name__}: {exc}"
        return CheckResult(
            "camera_index",
            name,
            SKIP,
            f"相机枚举不可用（{type(exc).__name__}），按清单 §2 人工核对",
            evidence,
        )

    sdk_ready = bool(getattr(discovery, "sdk_ready", False))
    online = bool(getattr(discovery, "online", False))
    error = getattr(discovery, "error", None)
    evidence.update(sdk_ready=sdk_ready, online=online, error=error)
    if not sdk_ready:
        return CheckResult(
            "camera_index",
            name,
            SKIP,
            f"大恒 SDK 不可导入（{error or '未提供原因'}），按清单 §2 人工核对",
            evidence,
        )
    if not online:
        return CheckResult(
            "camera_index",
            name,
            SKIP,
            f"SDK 可用但枚举不到相机（{error or '在线=False'}），按清单 §2 人工核对",
            evidence,
        )

    devices = list(getattr(discovery, "devices", []) or [])
    serials = [_device_sn(device) for device in devices]
    user_ids = [
        device.get("user_id") if isinstance(device, dict) else None for device in devices
    ]
    evidence.update(device_count=len(devices), serials=serials, user_ids=user_ids)
    if len(devices) < 2:
        return CheckResult(
            "camera_index",
            name,
            FAIL,
            f"只枚举到 {len(devices)} 台相机，期望至少 2 台",
            evidence,
        )
    sn0_ok = serials[0] is not None and (
        expected_index_0 in serials[0] or serials[0] in expected_index_0
    )
    sn1_ok = serials[1] is not None and (
        expected_index_1 in serials[1] or serials[1] in expected_index_1
    )
    evidence["index_0_matches"] = sn0_ok
    evidence["index_1_matches"] = sn1_ok
    if not sn0_ok or not sn1_ok:
        return CheckResult(
            "camera_index",
            name,
            FAIL,
            f"索引不符：index0={serials[0]!r} index1={serials[1]!r}",
            evidence,
        )
    return CheckResult(
        "camera_index",
        name,
        PASS,
        f"index0={serials[0]}、index1={serials[1]}（只枚举未 open）",
        evidence,
    )


# --------------------------------------------------------------------------- #
# 汇总与入口
# --------------------------------------------------------------------------- #


def _build_summary(ctx: BatchContext, checks: list[CheckResult], expected: dict[str, Any]) -> dict[str, Any]:
    """汇总数字与「供 refit 使用的 train 行指针」。"""
    manifest = ctx.manifest or []
    train_rows = sum(1 for row in manifest if row_split(row) == "train")
    calibration_rows = sum(1 for row in manifest if row_split(row) == "calibration")
    npz_count = len(list(ctx.data_dir.glob("sample_*.npz")))
    npz_bytes = sum(path.stat().st_size for path in ctx.data_dir.glob("sample_*.npz"))
    file_count = len([path for path in ctx.data_dir.iterdir() if path.is_file()])
    parsed, _bad = _parse_train_labels(
        [row for row in manifest if row_split(row) == "train"]
    )
    mode_counts = Counter(item["mode"] for item in parsed)
    matrix: dict[str, dict[str, dict[str, int]]] = {}
    for item in parsed:
        matrix.setdefault(f"Z{item['mode']}", {}).setdefault(f"p{item['repeat']:02d}", {})
        cell = matrix[f"Z{item['mode']}"][f"p{item['repeat']:02d}"]
        cell[item["sign"]] = cell.get(item["sign"], 0) + 1
    return {
        "train_rows": train_rows,
        "calibration_rows": calibration_rows,
        "total_manifest_rows": len(manifest),
        "expected": expected,
        "npz_count": npz_count,
        "npz_total_bytes": npz_bytes,
        "npz_total_mb": round(npz_bytes / (1024 * 1024), 3),
        "files_total": file_count,
        "mode_counts": {f"Z{mode}": count for mode, count in sorted(mode_counts.items())},
        "mode_repeat_sign_matrix": matrix,
        "checks_verdict": {check.check_id: check.verdict for check in checks},
    }


def verify_batch(
    data_dir: Path | str,
    *,
    skip_camera_index: bool = False,
    require_early_stop_clean: bool = True,
    expect_index_0_sn: str = EXPECT_INDEX_0_SN,
    expect_index_1_sn: str = EXPECT_INDEX_1_SN,
    camera_probe: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """对一个批次目录做全部离线核对，返回 JSON 就绪的结果字典。"""
    data_dir_path = Path(data_dir)
    ctx = _load_context(data_dir_path)
    train_rows = [
        row for row in (ctx.manifest or []) if row_split(row) == "train"
    ]
    expected = _expected_structure(ctx.plan, train_rows)

    checks = [
        _check_capture_done(ctx, expected, require_early_stop_clean),
        _check_manifest_rows(ctx, expected),
        _check_manifest_modes_abba(ctx, expected),
        _check_config_identity(ctx),
        _check_script_hash(ctx),
        _check_npz_integrity(ctx, expected),
        _check_camera_index(
            skip_camera_index,
            expect_index_0_sn,
            expect_index_1_sn,
            camera_probe,
        ),
    ]
    summary = _build_summary(ctx, checks, expected)
    failed = [check.check_id for check in checks if check.verdict in {FAIL, ERROR}]
    skipped = [check.check_id for check in checks if check.verdict == SKIP]
    exit_code = 1 if failed else 0
    report = {
        "schema": _SCHEMA,
        "plan_only": True,
        "data_dir": str(data_dir_path),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "checks": [check.to_dict() for check in checks],
        "summary": summary,
        "failed_checks": failed,
        "skipped_checks": skipped,
        "exit_code": exit_code,
        "refit_pointer": {
            "note": (
                "本脚本不执行重拟合；refit_transfer_forward.py 只应读取 "
                "split=='train' 的 manifest 行。"
            ),
            "data_dir": str(data_dir_path),
            "manifest_path": str(ctx.manifest_path),
            "train_row_count": summary["train_rows"],
            "train_selector": "manifest 行 split == 'train'",
        },
        "hardware_note": "计划模式：不打开 SLM/CCD/激光；相机索引子项只做 SDK 只读枚举。",
    }
    return report


def write_report(report: dict[str, Any], out_dir: Path | str) -> Path:
    """把报告写成 ``<out>/<data_dir 名>.verify.json``，返回落盘路径。"""
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    data_name = Path(str(report["data_dir"]).rstrip("/\\")).name or "batch"
    target = out_dir_path / f"{data_name}.verify.json"
    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def _print_report(report: dict[str, Any], json_path: Path | None) -> None:
    print(f"批次：{report['data_dir']}")
    for check in report["checks"]:
        print(f"[{check['verdict']:5s}] {check['id']}: {check['name']}")
        if check["verdict"] in {FAIL, ERROR, SKIP} and check["detail"]:
            print(f"        {check['detail']}")
    summary = report["summary"]
    print(
        "行数：train={train_rows} calibration={calibration_rows} total={total_manifest_rows}".format(
            **summary
        )
    )
    print(
        "npz：{npz_count} 个 / {npz_total_mb} MB；文件总数 {files_total}".format(**summary)
    )
    print("mode_counts：{}".format(summary["mode_counts"]))
    print("refit 指针：{}（split == 'train' 行）".format(report["refit_pointer"]["train_row_count"]))
    if json_path is not None:
        print(f"结果 JSON：{json_path}")
    print(f"exit_code={report['exit_code']}")


def main(argv: list[str] | None = None) -> int:
    """CLI 入口；默认只读核对，不打开任何设备。"""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=(
            "默认 plan-only：只读文件；不打开 SLM/CCD/激光。"
            "相机索引子项仅调用大恒 SDK update_device_list() 做只读枚举，"
            "SDK 不可用或枚举不到相机时该项 SKIP（按清单 §2 人工核对）。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="采集批次目录，如 data/debug/slm_transfer/b1_single_mode_train_20261203",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="结果 JSON 输出目录；默认 = --data-dir 的父目录",
    )
    parser.add_argument(
        "--skip-camera-index",
        action="store_true",
        help="跳过相机索引只读枚举子项（该项 verdict=SKIP）",
    )
    parser.add_argument(
        "--require-early-stop-clean",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="要求 .capture_done 存在且 early_stopped=false（默认 True）",
    )
    parser.add_argument(
        "--expect-index-0-sn",
        default=EXPECT_INDEX_0_SN,
        help="index 0 期望序列号（默认另一台相机）",
    )
    parser.add_argument(
        "--expect-index-1-sn",
        default=EXPECT_INDEX_1_SN,
        help="index 1 期望序列号（默认光路相机）",
    )
    args = parser.parse_args(argv)

    data_dir = args.data_dir
    if not data_dir.is_dir():
        print(f"--data-dir 不是目录：{data_dir}", file=sys.stderr)
        return 2
    for required in ("manifest.json", "config.json"):
        if not (data_dir / required).is_file():
            print(f"批次目录缺少 {required}：{data_dir}", file=sys.stderr)
            return 2

    report = verify_batch(
        data_dir,
        skip_camera_index=args.skip_camera_index,
        require_early_stop_clean=args.require_early_stop_clean,
        expect_index_0_sn=args.expect_index_0_sn,
        expect_index_1_sn=args.expect_index_1_sn,
    )
    out_dir = args.out if args.out is not None else data_dir.parent
    json_path = write_report(report, out_dir)
    _print_report(report, json_path)
    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
