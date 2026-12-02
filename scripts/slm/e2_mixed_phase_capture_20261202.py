# -*- coding: utf-8 -*-
"""E2 混合相位采集（2026-12-02）：24 训练 + 8 验证混合相位、第二会话 12 最终测试相位。

为什么有本脚本
--------------
``forward_model_review_20261201.md`` §6 的 E2/E3 要求用**混合相位**（而非轴向扫描）
判断「多个方向同时激励时，模型能否预测叠加响应」。E1（同方向多幅值 ABBA）已执行且
三方向均 ``gradient_usable=false``、参考质心漂移 1.07–1.30 px 超过 1.0 px 容限，
因此 **E2 的合法前置条件尚未满足**：本脚本默认 ``--dry-run``，只有显式
``--execute`` 且提供通过的 ``--e1-evidence`` JSON 才允许进入设备采集分支。

计划内容
--------
* 局部方向子空间取自 E1 的方向设计（``direction_design.json``，默认 E1/E2/E3 三个
  单位化 Zernike 方向）。混合相位 ``φ = φ₀ + Σₖ aₖ·vₖ``，系数向量覆盖
  **中心**（沿单个方向、小半径）、**边界**（子空间球面边界、大幅值）、
  **混合方向**（两个及以上方向同时非零）三类，不只轴向扫描。
* 会话一：24 训练 + 8 验证；会话二：12 最终测试相位。split/种子/目标窗口/剔除规则
  冻结并写入 manifest；最终测试相位清单单独落盘（``final_test_phases.json``），
  在 manifest 中标记「E3 模型选择完成前禁止用于训练/调参/选基/调阈值」。
* 每会话预算：8 ramp + 6 参考（start/end + 4 会话内）+ ≥20 暗场帧；有光状态
  会话一 32、会话二 12，每状态 5 帧 → 220 帧。

E3 晋级判据
-----------
``E3_PROMOTION_CRITERIA`` 是**只读预注册常量**（相对最强简单基线 relative-L2 改善
≥10%、按相位分组配对 bootstrap 95% CI 下界 >0、差分一致性与能量不恶化），只写进
manifest，本脚本不做模型选择或阈值调整。

设备纪律
--------
默认 plan-only：不 import 相机/SLM SDK、不加设备锁、不建输出目录（除非显式给
``--out`` 落盘计划）。``--execute`` 才打开设备，每会话一次 open/close（由
``capture.capture`` 负责）：

* E1 证据校验失败 → 打印「E1 未通过：禁止 E2 采集，先重标定参考漂移」并以 2 退出；
* 取不到设备锁 → 打印「未接触设备」并以 2 退出；
* 相机/SLM 返回 ``-10002`` 或 ``-1000`` → 立即中止、不自动重试，记 no_success；
* ``--post-acquire-delay-s`` 默认 210（SLM #1 背对背 open/close 间隔 <200 s 会假死）。

本文件编写阶段未占用 SLM、CCD 或激光。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(ROOT), str(ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _entry not in sys.path:  # pragma: no cover - 直接运行脚本时
        sys.path.insert(0, _entry)

from ao_shaping.utils.wavefront.zernike_utils import generate_zernike_phase

SCHEMA = "e2_mixed_phase_capture/1"
PLAN_NAME = "probe_plan.json"
MANIFEST_NAME = "manifest.json"
TEST_LIST_NAME = "final_test_phases.json"

DEFAULT_SEED = 120202
DEFAULT_GRID = 128
DEFAULT_FRAMES = 5
DEFAULT_RAMP = 8
DEFAULT_REFERENCES = 6
DEFAULT_DARK_FRAMES = 20
DEFAULT_TRAIN = 24
DEFAULT_VALID = 8
DEFAULT_TEST = 12
DEFAULT_DESIGN = (
    ROOT / "report" / "shape_trials" / "direction_abba_20261201" / "direction_design.json"
)
DEFAULT_OUT = ROOT / "report" / "shape_trials" / "e2_mixed_phase_20261202"

#: 混合相位采样半径（rad，方向基系数向量的 L2 范数）。中心小、边界大，
#: 均落在 E1 设计验证区间 [0.03, 0.10] 内，不外推。
CENTER_RADIUS_RAD = 0.03
EDGE_RADIUS_RAD = 0.09
MIXED_RADIUS_RANGE_RAD: tuple[float, float] = (0.04, 0.09)

#: 目标窗口与剔除规则（冻结，写进 manifest；窗口单位 = CCD 像素）。
TARGET_WINDOW: dict[str, Any] = {
    "unit": "ccd_pixel",
    "crop": 128,
    "crop_origin_xy": [1164, 1040],
    "zero_order_exclude_radius_px": 60.0,
    "energy_denominator": "F0",
    "note": "F0/M0/S0 三种分母不可互换；无同曝光暗场时净能量判读 available=false",
}
EXCLUSION_RULES: dict[str, Any] = {
    "saturation": "任一帧触及满量程即剔除该相位（不截断后使用）",
    "reference_drift_px": 1.0,
    "reference_drift_action": "参考质心漂移 >1.0 px 时停止该段并重标定，不让模型吸收漂移",
    "duplicate": "重复帧/同一相位复测归属同一数据分组，不计新的独立相位",
    "resample": "异常重采另记，不占用最低诊断预算",
}

#: E3 晋级判据：只读预注册常量。任何调用点不得改写；写进 manifest 的只是副本。
E3_PROMOTION_CRITERIA: MappingProxyType[str, Any] = MappingProxyType(
    {
        "primary_metric": "relative_l2_per_independent_phase",
        "min_mean_improvement_vs_best_simple_baseline": 0.10,
        "paired_bootstrap": {
            "grouping": "independent_phase",
            "confidence": 0.95,
            "ci_lower_bound_must_exceed": 0.0,
        },
        "non_regression": ["differential_consistency", "net_energy"],
        "baselines": ["A", "B", "C", "D", "E"],
        "rule": "E 不优于 C/D 则保留简单残差，不因使用网络而晋级",
        "offline_note": "离线合成数据对照只是仿真证据，不触发晋级，也不用于调整上述阈值",
        "read_only": True,
    }
)

TEST_USAGE_BAN = "E3 模型选择完成前禁止用于训练/调参/选基/调阈值"

E1_REFUSAL = "E1 未通过：禁止 E2 采集，先重标定参考漂移"
E1_DRIFT_LIMIT_PX = 1.0


def _utc_now() -> str:
    """返回微秒精度的 UTC 时间戳字符串。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def sha256_file(path: Path) -> str:
    """输入源 SHA256（字节级，不做换行转换）。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_commit(root: Path = ROOT) -> str:
    """``git rev-parse HEAD``；失败时返回 ``unknown`` 而不是伪造提交号。"""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def load_design(path: Path) -> dict[str, Any]:
    """读入方向设计 JSON（与 E1 同一格式），校验方向基字段。"""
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
    return doc


def direction_basis(doc: dict[str, Any]) -> tuple[list[str], np.ndarray]:
    """返回方向名与单位化的方向基矩阵（K×7）；方向指标口径见 direction_metrics。"""
    names = [str(item["name"]) for item in doc["directions"]]
    basis = np.asarray(
        [item["zernike_coefficients"] for item in doc["directions"]], dtype=np.float64
    )
    norms = np.linalg.norm(basis, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise SystemExit("方向基含零向量，无法归一化")
    return names, basis / norms


def _mix_coefficients(
    rng: np.random.Generator, basis: np.ndarray, family: str, index: int
) -> np.ndarray:
    """生成一条混合相位在方向基上的系数（长度 K）。

    * ``center``：沿单个方向（正负交替），半径 ``CENTER_RADIUS_RAD``；
    * ``edge``：球面边界随机方向（允许单轴落点），半径 ``EDGE_RADIUS_RAD``；
    * ``mixed``：随机方向且至少两个方向非零，半径落在
      ``MIXED_RADIUS_RANGE_RAD`` 内均匀采样。
    """
    n_dirs = basis.shape[0]
    vector = np.zeros(n_dirs, dtype=np.float64)
    if family == "center":
        vector[index % n_dirs] = 1.0 if (index // n_dirs) % 2 == 0 else -1.0
        radius = CENTER_RADIUS_RAD
    elif family == "edge":
        vector = rng.normal(size=n_dirs)
        radius = EDGE_RADIUS_RAD
    elif family == "mixed":
        vector = rng.normal(size=n_dirs)
        radius = float(
            rng.uniform(MIXED_RADIUS_RANGE_RAD[0], MIXED_RADIUS_RANGE_RAD[1])
        )
    else:  # pragma: no cover - 内部调用只给三种族
        raise ValueError(f"未知采样族: {family}")
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:  # pragma: no cover - 正态采样几乎不可能
        vector[0] = 1.0
        norm = 1.0
    return radius * vector / norm


def build_phase_plan(
    doc: dict[str, Any],
    *,
    seed: int = DEFAULT_SEED,
    train: int = DEFAULT_TRAIN,
    valid: int = DEFAULT_VALID,
    test: int = DEFAULT_TEST,
) -> dict[str, Any]:
    """生成 24 训练 + 8 验证混合相位与会话二 12 最终测试相位（纯离线）。

    同种子同输出：采样只依赖 ``seed`` 与方向基，与时间/路径无关。
    """
    if min(train, valid, test) < 1:
        raise SystemExit("train/valid/test 计数必须为正")
    names, basis = direction_basis(doc)
    rng = np.random.default_rng(int(seed))
    phases: list[dict[str, Any]] = []
    # 会话一：训练/验证各自按 center → edge → mixed 轮转，保证三类都有覆盖。
    for split, count, session in (
        ("train", train, "session1"),
        ("valid", valid, "session1"),
        ("test", test, "session2"),
    ):
        for index in range(count):
            family = ("center", "edge", "mixed")[index % 3]
            coefficients = _mix_coefficients(rng, basis, family, index)
            phases.append(
                {
                    "id": f"{split}_{index:02d}",
                    "split": split,
                    "session": session,
                    "family": family,
                    "basis_names": list(names),
                    "basis_coefficients": [float(v) for v in coefficients],
                    "radius_rad": float(np.linalg.norm(coefficients)),
                    "zernike_coefficients": [
                        float(v) for v in coefficients @ basis
                    ],
                }
            )
    counts = {
        "train": sum(p["split"] == "train" for p in phases),
        "valid": sum(p["split"] == "valid" for p in phases),
        "test": sum(p["split"] == "test" for p in phases),
        "independent_phases": len(phases),
    }
    return {
        "schema": SCHEMA,
        "seed": int(seed),
        "phase_center": "phi0 = 0（平场相位工作点；实验会话以参考帧为准）",
        "basis_normalization": "每个方向的 7 项 Zernike 系数向量按 L2 归一",
        "amp_bounds_rad": doc.get("amp_bounds_rad", [0.03, 0.10]),
        "center_radius_rad": CENTER_RADIUS_RAD,
        "edge_radius_rad": EDGE_RADIUS_RAD,
        "mixed_radius_range_rad": list(MIXED_RADIUS_RANGE_RAD),
        "counts": counts,
        "phases": phases,
    }


def phase_array(phase: dict[str, Any], grid: int = DEFAULT_GRID) -> np.ndarray:
    """混合相位的 SLM 网格数组（φ₀=0 加方向基线性组合），供采集生成器使用。"""
    return generate_zernike_phase(
        phase["zernike_coefficients"], (int(grid), int(grid))
    )


def _calibration_items(ramp: int, references: int) -> list[dict[str, Any]]:
    """会话标定段：reference_start + 8 ramp（与 capture.probes 同构造）。"""
    if ramp != DEFAULT_RAMP:
        raise SystemExit(f"ramp 数固定为 {DEFAULT_RAMP}（2 轴 × 2 周期 × 2 符号）")
    items: list[dict[str, Any]] = [
        {"kind": "reference", "label": "reference_start", "role": "start"}
    ]
    for axis in ("x", "y"):
        for period in (64, 128):
            for sign in (-1, 1):
                items.append(
                    {
                        "kind": "ramp",
                        "label": f"ramp_{axis}_{period}_{'pos' if sign > 0 else 'neg'}",
                        "axis": axis,
                        "period": period,
                        "sign": sign,
                    }
                )
    if references < DEFAULT_REFERENCES:
        raise SystemExit(f"每会话参考至少 {DEFAULT_REFERENCES} 个（start/end + 4 会话内）")
    return items


def build_session_probes(
    plan: dict[str, Any],
    session: str,
    *,
    frames: int = DEFAULT_FRAMES,
    ramp: int = DEFAULT_RAMP,
    references: int = DEFAULT_REFERENCES,
    dark_frames: int = DEFAULT_DARK_FRAMES,
) -> dict[str, Any]:
    """单会话探针序列：标定段 → 混合相位主体（等距插入会话内 flat 参考）→ reference_end。"""
    if frames < 2:
        raise SystemExit("--frames 至少为 2（噪声需帧间散布）")
    if dark_frames < DEFAULT_DARK_FRAMES:
        raise SystemExit(f"每会话暗场至少 {DEFAULT_DARK_FRAMES} 帧")
    phases = [p for p in plan["phases"] if p["session"] == session]
    if not phases:
        raise SystemExit(f"{session} 没有相位")
    items = _calibration_items(ramp, references)
    mid = references - 2
    insert_after: dict[int, list[int]] = {}
    for index in range(1, mid + 1):
        position = max(0, min(len(phases), round(index * len(phases) / (mid + 1))))
        insert_after.setdefault(position, []).append(index)
    for position in range(len(phases) + 1):
        for reference_index in insert_after.get(position, []):
            items.append(
                {
                    "kind": "reference",
                    "label": f"reference_mid{reference_index:02d}",
                    "role": "mid",
                }
            )
        if position == len(phases):
            break
        phase = phases[position]
        items.append(
            {
                "kind": "mixed_phase",
                "label": f"phase_{phase['id']}",
                "phase_id": phase["id"],
                "split": phase["split"],
                "family": phase["family"],
                "zernike_coefficients": phase["zernike_coefficients"],
            }
        )
    items.append({"kind": "reference", "label": "reference_end", "role": "end"})
    labels = [item["label"] for item in items]
    if len(set(labels)) != len(labels):
        raise SystemExit("探针标签重复")
    phase_states = sum(i["kind"] == "mixed_phase" for i in items)
    return {
        "session": session,
        "frames_per_state": int(frames),
        "ramp": int(ramp),
        "references": int(references),
        "dark_frames": int(dark_frames),
        "counts": {
            # states/frames 只计独立相位（预注册口径：会话一 32 状态/160 帧，
            # 会话二 12 状态/60 帧，合计 44 状态/220 帧）；标定段另记。
            "states": phase_states,
            "frames": phase_states * int(frames),
            "capture_states": len(items),
            "capture_frames": len(items) * int(frames),
            "independent_phases": len(phases),
            "ramp": sum(i["kind"] == "ramp" for i in items),
            "references": sum(i["kind"] == "reference" for i in items),
            "dark_frames": int(dark_frames),
        },
        "items": items,
        "dark_note": "暗场由操作员遮挡光路后另跑 capture_dark_flat_baselines.py，"
        "必须与本次采集同一曝光档",
    }


def build_manifest(
    plan: dict[str, Any],
    sessions: list[dict[str, Any]],
    *,
    design_path: Path,
    code_commit: str,
    optical_path_record: Path | None = None,
    camera: str = "daheng",
    cam_id: int = 0,
    slm_number: int = 1,
    bit_depth: int = 12,
    post_acquire_delay_s: float = 210.0,
) -> dict[str, Any]:
    """冻结 manifest：split/种子/窗口/剔除规则、指纹、提交号、输入源 SHA256、E3 常量。"""
    return {
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "seed": plan["seed"],
        "counts": plan["counts"],
        "sessions": [
            {"session": s["session"], **s["counts"]} for s in sessions
        ],
        "split_frozen": True,
        "target_window": dict(TARGET_WINDOW),
        "exclusion_rules": dict(EXCLUSION_RULES),
        "optical_path_record": {
            "path": str(optical_path_record) if optical_path_record else None,
            "version": (
                "F02" if optical_path_record else "pending: 每次实验会话必须重做六步标定"
            ),
            "required": True,
        },
        "device_fingerprint": {
            "camera": camera,
            "cam_id": int(cam_id),
            "slm_number": int(slm_number),
            "bit_depth": int(bit_depth),
            "crop_origin_xy": TARGET_WINDOW["crop_origin_xy"],
            "dark_reference": "同曝光暗场，逐探针 exposure_ms 对齐",
            "window_unit": TARGET_WINDOW["unit"],
            "post_acquire_delay_s": float(post_acquire_delay_s),
        },
        "model_fingerprint": {
            "forward_model": "契约修正后的物理预测模型 + 固定观测算子（对照 A）",
            "source": "report/shape_trials/forward_model_review_20261201",
        },
        "code_commit": code_commit,
        "inputs": {
            "design": str(design_path),
            "design_sha256": sha256_file(design_path),
        },
        "final_test_list": {
            "file": TEST_LIST_NAME,
            "count": plan["counts"]["test"],
            "usage_ban": TEST_USAGE_BAN,
        },
        "e3_promotion_criteria": json.loads(json.dumps(dict(E3_PROMOTION_CRITERIA))),
        "e3_note": "E3 判据为只读预注册常量；本脚本不做模型选择或阈值调整",
    }


def validate_plan(plan: dict[str, Any], sessions: list[dict[str, Any]]) -> None:
    """预算自检：44 独立相位、220 帧、每会话 8 ramp + 6 参考 + ≥20 暗场。"""
    counts = plan["counts"]
    expected = {"train": DEFAULT_TRAIN, "valid": DEFAULT_VALID, "test": DEFAULT_TEST}
    for key, value in expected.items():
        if counts[key] != value:
            raise SystemExit(f"plan 自检 FAIL: {key}={counts[key]}，应为 {value}")
    if counts["independent_phases"] != 44:
        raise SystemExit("plan 自检 FAIL: 独立相位总数必须为 44")
    total_states = sum(s["counts"]["states"] for s in sessions)
    total_frames = sum(s["counts"]["frames"] for s in sessions)
    if (total_states, total_frames) != (44, 220):
        raise SystemExit(
            f"plan 自检 FAIL: 有光状态/帧数应为 44/220，实得 {total_states}/{total_frames}"
        )
    for session in sessions:
        sc = session["counts"]
        if sc["ramp"] != DEFAULT_RAMP or sc["references"] != DEFAULT_REFERENCES:
            raise SystemExit(f"plan 自检 FAIL: {session['session']} 标定预算不符")
        if sc["dark_frames"] < DEFAULT_DARK_FRAMES:
            raise SystemExit(f"plan 自检 FAIL: {session['session']} 暗场不足 20 帧")
    print(
        "plan 自检 OK: 24 训练 + 8 验证 + 12 测试 = 44 独立相位，"
        "有光状态 ×5 帧 = 220 帧；每会话 8 ramp + 6 参考 + ≥20 暗场"
    )


def load_e1_evidence(path: Path) -> dict[str, Any]:
    """读入 E1 通过证据 JSON。"""
    if not path.is_file():
        raise SystemExit(f"{E1_REFUSAL}\nE1 证据文件不存在: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"{E1_REFUSAL}\nE1 证据无法解析: {exc}") from exc


def check_e1_evidence(
    doc: dict[str, Any], drift_limit_px: float = E1_DRIFT_LIMIT_PX
) -> list[str]:
    """返回未通过原因列表；空列表表示 E1 前置条件满足。

    证据须给出每方向 ``gradient_usable`` 与参考质心漂移（px）。
    接受两种布局：``directions: [{name, gradient_usable, reference_drift_px}]``，
    或顶层 ``gradient_usable`` 字典 + ``reference_drift_px`` 列表。
    """
    problems: list[str] = []
    directions = doc.get("directions")
    entries: list[dict[str, Any]] = []
    if isinstance(directions, list) and directions:
        entries = [d for d in directions if isinstance(d, dict)]
    else:
        usable = doc.get("gradient_usable")
        drifts = doc.get("reference_drift_px")
        if isinstance(usable, dict):
            drift_map = drifts if isinstance(drifts, dict) else {}
            entries = [
                {
                    "name": name,
                    "gradient_usable": flag,
                    "reference_drift_px": drift_map.get(name),
                }
                for name, flag in usable.items()
            ]
    if not entries:
        return ["证据缺少每方向 gradient_usable / reference_drift_px 字段"]
    for entry in entries:
        name = str(entry.get("name", "?"))
        if entry.get("gradient_usable") is not True:
            problems.append(f"{name}: gradient_usable != true")
        drift = entry.get("reference_drift_px")
        if not isinstance(drift, (int, float)) or isinstance(drift, bool):
            problems.append(f"{name}: 缺少参考质心漂移数值")
        elif float(drift) > drift_limit_px:
            problems.append(
                f"{name}: 参考质心漂移 {float(drift):.3f} px > {drift_limit_px} px"
            )
    return problems


def gate_e1(
    path: Path,
    drift_limit_px: float = E1_DRIFT_LIMIT_PX,
    design_path: Path | None = None,
) -> dict[str, Any]:
    """``--execute`` 前置门禁；未通过则明确拒绝并非零退出。

    证据必须绑定当前 design（sha256）且方向集合与 design 一致，
    否则任意合成 JSON 都能放行。
    """
    doc = load_e1_evidence(path)
    problems = check_e1_evidence(doc, drift_limit_px)
    if design_path is not None:
        bound = doc.get("design_sha256")
        if bound != sha256_file(design_path):
            problems.append("证据未绑定当前 design（design_sha256 不一致或缺失）")
        expected = {
            str(d.get("name"))
            for d in json.loads(design_path.read_text(encoding="utf-8")).get(
                "directions", []
            )
            if isinstance(d, dict)
        }
        got = {
            str(d.get("name"))
            for d in (doc.get("directions") or [])
            if isinstance(d, dict)
        }
        if expected and got != expected:
            problems.append(f"证据方向集合 {sorted(got)} 与 design {sorted(expected)} 不一致")
    if problems:
        details = "\n".join(f"  - {p}" for p in problems)
        raise SystemExit(f"{E1_REFUSAL}\n{details}")
    return doc


def write_offline_outputs(
    out: Path,
    plan: dict[str, Any],
    sessions: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    """落盘计划/清单/manifest；最终测试相位清单单独一个文件。"""
    out.mkdir(parents=True, exist_ok=True)
    (out / PLAN_NAME).write_text(
        json.dumps({"plan": plan, "sessions": sessions}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    test_phases = [p for p in plan["phases"] if p["split"] == "test"]
    (out / TEST_LIST_NAME).write_text(
        json.dumps(
            {"usage_ban": TEST_USAGE_BAN, "phases": test_phases},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def make_probes(session: dict[str, Any]):
    """返回替换 ``capture.probes`` 的生成器工厂（固定计划，无自适应）。"""

    def probes(size: int, count: int, seed: int, periods=(64, 128)):
        del count, seed, periods  # 计划由本生成器决定
        yy, xx = np.mgrid[:size, :size] * (1920.0 / size)
        for item in session["items"]:
            kind = str(item["kind"])
            split = str(item.get("split", "calibration"))
            if kind == "reference":
                yield item["label"], split, np.zeros((size, size), dtype=np.float64)
            elif kind == "ramp":
                slope = 2.0 * np.pi * int(item["sign"]) / int(item["period"])
                axis = xx if item["axis"] == "x" else yy
                yield item["label"], split, slope * axis
            else:
                yield item["label"], split, phase_array(item, size)

    return probes


def execute_capture(
    args: argparse.Namespace,
    sessions: list[dict[str, Any]],
) -> int:
    """``--execute`` 路径：E1 门禁 → 设备锁 → 空等 → 打补丁采集 → 释放。

    设备会话单一所有者；每会话只 open/close 一次。USB -10002/-1000 不循环重试，
    立即中止并记 no_success（见 ``ao_shaping.utils.io.run_success``）。
    """
    gate_e1(args.e1_evidence, design_path=args.design)
    from unittest.mock import patch

    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.slm.transfer import capture
    from ao_shaping.utils.io.run_success import SLM_ABSENT_CODE

    for session in sessions:
        out = args.out / session["session"]
        if out.exists():
            print(f"输出目录已存在，拒绝覆盖: {out}", file=sys.stderr)
            return 2
        lock = DeviceLock.default()
        if not lock.acquire(timeout=0.0):
            print("未接触设备: device lock could not be acquired")
            return 2
        try:
            if args.post_acquire_delay_s > 0:
                print(f"持锁空等 {args.post_acquire_delay_s:.1f}s 再开设备")
                time.sleep(float(args.post_acquire_delay_s))
            namespace = SimpleNamespace(
                out=out,
                execute=True,
                camera=args.camera,
                cam_id=args.cam_id,
                slm_number=args.slm_number,
                grid=args.grid,
                count=0,
                frames=args.frames,
                seed=args.seed,
                exposure_max_steps=args.exposure_max_steps,
                exposure_ms=args.exposure_ms,
                save_dataset=True,
                device=None,
                checkpoint=None,
            )
            with patch.object(capture, "probes", make_probes(session)):
                capture.capture(namespace)
        except BaseException as exc:
            message = str(exc)
            if re.search(rf"(?<![\w-]){SLM_ABSENT_CODE}(?![\w])", message) or re.search(
                r"(?<![\w-])-1000(?![\w])", message
            ):
                print(
                    f"ABORT(no_success): 设备层错误，立即中止且不重试: {exc}",
                    file=sys.stderr,
                )
                return 2
            print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        finally:
            lock.release()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """CLI 定义；默认 dry-run，``--execute`` 才打开设备。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="只生成计划/清单/manifest，不触碰设备（默认）",
    )
    mode.add_argument("--execute", action="store_true", help="进入设备采集分支")
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--out", type=Path, default=None, help="计划落盘目录")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--grid", type=int, default=DEFAULT_GRID)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--dark-frames", type=int, default=DEFAULT_DARK_FRAMES)
    parser.add_argument(
        "--e1-evidence",
        type=Path,
        default=None,
        help="E1 通过证据 JSON（每方向 gradient_usable=true 且参考漂移 ≤1.0 px）",
    )
    parser.add_argument("--optical-path-record", type=Path, default=None)
    parser.add_argument("--camera", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--bit-depth", type=int, default=12, choices=(8, 12, 16))
    parser.add_argument("--exposure-ms", type=float, default=None)
    parser.add_argument("--exposure-max-steps", type=int, default=6)
    parser.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 入口：dry-run 打印预算并可落盘；``--execute`` 先过 E1 门禁。"""
    args = build_parser().parse_args(argv)
    if args.execute and args.e1_evidence is None:
        print(E1_REFUSAL, file=sys.stderr)
        print("缺少 --e1-evidence（E1 通过证据 JSON）", file=sys.stderr)
        return 2
    if args.execute and args.out is None:
        print("--execute 需要 --out 采集输出目录", file=sys.stderr)
        return 2

    if args.execute:
        # 在构造任何设备相关对象之前先过门禁；execute_capture 内再复核一次。
        try:
            gate_e1(args.e1_evidence, design_path=args.design)
        except SystemExit as exc:
            if isinstance(exc.code, str):
                print(exc.code, file=sys.stderr)
                return 2
            raise

    doc = load_design(args.design)
    plan = build_phase_plan(doc, seed=args.seed)
    sessions = [
        build_session_probes(
            plan, name, frames=args.frames, dark_frames=args.dark_frames
        )
        for name in ("session1", "session2")
    ]
    validate_plan(plan, sessions)
    for split in ("train", "valid", "test"):
        ids = {p["id"] for p in plan["phases"] if p["split"] == split}
        print(f"{split}: {len(ids)} 相位")
    manifest = build_manifest(
        plan,
        sessions,
        design_path=args.design,
        code_commit=current_commit(),
        optical_path_record=args.optical_path_record,
        camera=args.camera,
        cam_id=args.cam_id,
        slm_number=args.slm_number,
        bit_depth=args.bit_depth,
        post_acquire_delay_s=args.post_acquire_delay_s,
    )

    if not args.execute:
        print("dry-run：未接触设备（未加设备锁、未 import 相机/SLM SDK）")
        print(f"E3 晋级判据（只读预注册）: {json.dumps(manifest['e3_promotion_criteria'], ensure_ascii=False)}")
        print(f"最终测试相位清单标记: {TEST_USAGE_BAN}")
        if args.out is not None:
            write_offline_outputs(args.out, plan, sessions, manifest)
            print(f"计划已落盘: {args.out}")
        else:
            print("未指定 --out：仅打印，不落盘")
        return 0

    return execute_capture(args, sessions)


if __name__ == "__main__":
    raise SystemExit(main())
