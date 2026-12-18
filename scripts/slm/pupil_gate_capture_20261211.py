"""光瞳门控整形数据采集脚本（2026-12-11 预注册 §5 步骤 3）。

本脚本实现 ``pupil_gate_capture_prereg_20261211.md`` §5 步骤 3 的采集动作，
冻结口径来自该预注册 §2，阈值只读，采集后不得回改。

冻结参数（采集前写入 manifest）
------------------------------
- 主变体增益固定 1.0（强度归一化，不引入可学习增益）
- 光瞳半径敏感性扫描点 240 / 262 / 270 px（仅采集后离线重算用，不参与采集参数选择）
- 相位口径：``phase_rad = A_rad * shape_mask + tilt + defocus``（0/1 硬边掩膜 × 幅度，
  再加冻结的倾斜与离焦把能量搬出零级，见 prereg §2）
- 冻结划分：加载 ``data/capture/multishape_20261210/split.json``

门禁（预注册 §1，原文引用）
---------------------------
- G1 光路标定六步与 ``optical_path_record.json``
- G2 光瞳中心与半径当日重测（偏差 > 2 px 则重测并重算）
- G3 同曝光暗场 ≥ 20 帧
- G4 参考质心漂移 ≤ 1.0 px
- G5 参考平场帧：每形状采集前后各 1 帧

运行模式
--------
- ``--dry-run``（默认）：只校验参数与门禁、构造计划并打印，**不打开 SLM / CCD / 激光**
- ``--live``：显式打开设备执行采集（需硬件放行）

设备纪律
--------
任何 ``-10002`` 只做一次 Windows 侧枚举判定，绝不反复 open；``finally`` 一定释放锁并写
``device_release.json``。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from loguru import logger

# --------------------------------------------------------------------------- #
# 常量（冻结口径，来自 prereg §2）
# --------------------------------------------------------------------------- #

SCHEMA = "pupil-gate-capture/1"

PANEL_W: int = 1920
PANEL_H: int = 1200

#: 主变体增益固定 1.0（prereg §2 冻结，不引入可学习增益）
MAIN_VARIANT_GAIN: float = 1.0

#: 光瞳半径敏感性扫描点（prereg §2：仅采集后离线重算用，不参与采集参数选择）
RADIUS_SCAN_POINTS_PX: tuple[int, ...] = (240, 262, 270)

#: 暗场最小帧数（prereg §1 G3）
MIN_DARK_FRAMES: int = 20

#: 参考质心漂移容限（prereg §1 G4）
MAX_REFERENCE_DRIFT_PX: float = 1.0

#: 光瞳中心/半径当日重测偏差容限（prereg §1 G2）
PUPIIL_REMEASURE_DEVIATION_PX: float = 2.0

#: 冻结划分路径
FROZEN_SPLIT_PATH: Path = Path("data/capture/multishape_20261210/split.json")

#: 幅度列表（rad，与 stage3 采集同口径）
AMPLITUDES_RAD: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)

#: 本轮执行形状集合（2026-12-18 裁定：只做 star/cross 两个）。
#: 这是覆盖项，不改任何判据数值：形状集合不是判据，只是采集覆盖面。
SHAPES: tuple[str, ...] = ("star", "cross")

#: 显式排除形状（进 manifest 的 ``excluded`` 字段并写原因，禁止静默过滤）。
#: annular 缺冻结种子与留出登记，硬加会让门限变成未预注册的比较基准，故本轮不执行。
EXCLUDED_SHAPES: dict[str, str] = {
    "annular": (
        "annular 缺冻结种子与留出登记，本轮不执行；硬加会让门限变成未预注册的比较基准，"
        "后续单独预注册后再补采"
    ),
}

#: frozen split 中的全部 holdout 形状（冻结口径，区别于本轮执行集合 ``SHAPES``）
FROZEN_HOLDOUT_SHAPES: tuple[str, ...] = ("star", "cross", "annular")

#: 本轮执行的 holdout 形状（frozen split holdout 与执行集合的交集，照常采集但不进拟合）
HELD_OUT_SHAPES: tuple[str, ...] = tuple(s for s in FROZEN_HOLDOUT_SHAPES if s in SHAPES)

#: 形状外接尺寸（面板 px，与 stage3 同口径）
SHAPE_SIZE_PX: int = 400

#: 受照光瞳权威几何（窗口③ 2026-12-16 两轴扫描实测，唯一来源）。
#: 中心与两轴半径一律从该 JSON 读取，不在代码里另写数值；缺文件或缺字段即报错退出。
GEOMETRY_JSON: Path = (
    Path("data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json")
)


class PupilGeometryError(RuntimeError):
    """窗口③ 权威几何缺失或字段不全。"""


def load_pupil_geometry(path: Path = GEOMETRY_JSON) -> dict[str, Any]:
    """从窗口③ 权威几何读光瞳中心与两轴半径；缺什么都不补数，直接报缺。

    字段映射（两轴扫描各自给出，不取面板几何中心、不把单一半径套到两轴）：
    ``axes.x.centre_px`` / ``axes.x.radius_px`` / ``axes.y.centre_px`` / ``axes.y.radius_px``。
    """
    if not path.exists():
        raise PupilGeometryError(f"窗口③ 权威几何文件缺失：{path}")
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    axes = doc.get("axes")
    if not isinstance(axes, dict):
        raise PupilGeometryError(f"{path} 缺 axes 对象，无法读取两轴中心与半径")
    missing = [
        f"{axis}.{field}"
        for axis in ("x", "y")
        for field in ("centre_px", "radius_px")
        if not isinstance(axes.get(axis), dict) or field not in axes[axis]
    ]
    if missing:
        raise PupilGeometryError(f"{path} 缺字段：{missing}")
    return {
        "path": str(path),
        "centre_panel_px": (
            float(axes["x"]["centre_px"]),
            float(axes["y"]["centre_px"]),
        ),
        "radius_x_px": float(axes["x"]["radius_px"]),
        "radius_y_px": float(axes["y"]["radius_px"]),
        "radius_source": f"{doc.get('created', 'unknown')} axes.x/y.radius_px（两轴扫描实测）",
    }


PUPIL_GEOMETRY: dict[str, Any] = load_pupil_geometry()

#: 形状中心 = 窗口③ 两轴实测中心（不假设面板几何中心）
SHAPE_CENTER_PANEL: tuple[float, float] = PUPIL_GEOMETRY["centre_panel_px"]

#: 受照光瞳两轴半径（面板 px）：x 与 y 分列，来源见 ``PUPIL_GEOMETRY['radius_source']``
PUPIL_RADIUS_X_PX: float = PUPIL_GEOMETRY["radius_x_px"]
PUPIL_RADIUS_Y_PX: float = PUPIL_GEOMETRY["radius_y_px"]

# --- prereg §2 冻结的倾斜/离焦（采集前冻结并写入 manifest）------------------
# Stage-3 纯掩膜相位（无倾斜/离焦）的 48 帧能量全部落在零级光斑，实测结构与
# 模型不匹配（forward_baseline_20261210.md §6.3）。prereg §2 据此把相位口径改为
# ``phase_rad = A_rad * shape_mask + tilt + defocus``，用倾斜 + 离焦把能量搬出
# 零级。两个量在此冻结，采集后不得回改。
#: 倾斜光栅周期（面板 px）。位移模长 = TILT_SHIFT_SCALE / period = 7400/64 = 115.6 相机 px，
#: 远大于平场零级 FWHM（~16×13 px，2026-12-08 实测），足以把整形结构搬离零级光斑。
TILT_PERIOD_PX: int = 64

#: 离焦幅度（rad，Noll 4 阶单位 RMS 归一），在受照光瞳圆盘上叠加。
DEFOCUS_RAD: float = 1.5

#: 离焦所覆盖的受照光瞳半径（面板 px，prereg §2 主口径冻结值）。
#: 2026-12-18 裁定：该值原写作 262，与窗口③ 两轴实测（x 240 / y 225）不同口径；
#: 现取窗口③ 权威几何的保守主轴 y=225。改等价性须在报告中单独裁定，此处不追认旧值。
DEFOCUS_RADIUS_PX: int = int(round(PUPIL_RADIUS_Y_PX))

#: annular 内径比（与 stage3 采集同口径）
ANNULAR_INNER_RATIO: float = 0.6

#: cross 臂宽占比（与 stage3 采集同口径）
CROSS_ARM_WIDTH_FRAC: float = 0.2

#: 段内曝光候选阶梯（ms），从低到高；档位由本段自己的平场读数选取，不接受外部沿用值。
EXPOSURE_LADDER_MS: tuple[float, ...] = (0.05, 0.1, 0.2, 0.5, 1.0)

#: 平场定档目标窗口（counts）：峰值落在该区间视为可用档，且饱和像素必须为 0。
EXPOSURE_TARGET_MIN_COUNTS: int = 1000
EXPOSURE_TARGET_MAX_COUNTS: int = 3600

#: 饱和阈值（counts，≥ 即计饱和）
SATURATION_THRESHOLD: int = 4095

#: 门禁未满足时的非零退出码
GATE_FAIL_EXIT: int = 2

#: 设备不可用时的非零退出码
DEVICE_UNAVAILABLE_EXIT: int = 3

_LOG = logger.bind()


# --------------------------------------------------------------------------- #
# DataClass
# --------------------------------------------------------------------------- #


@dataclass
class GateResult:
    """单条门禁的检查结果。"""

    name: str
    passed: bool
    requirement: str
    action_if_fail: str
    detail: str = ""


@dataclass
class GateReport:
    """全部门禁的汇总报告。"""

    gates: list[GateResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(g.passed for g in self.gates)

    def add(self, gate: GateResult) -> None:
        self.gates.append(gate)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "gates": [
                {
                    "name": g.name,
                    "passed": g.passed,
                    "requirement": g.requirement,
                    "action_if_fail": g.action_if_fail,
                    "detail": g.detail,
                }
                for g in self.gates
            ],
        }


# --------------------------------------------------------------------------- #
# 辅助函数
# --------------------------------------------------------------------------- #


def _iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _utc_now() -> str:
    return _iso()


def _git_head() -> str:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _load_frozen_split(path: Path) -> dict[str, Any]:
    """加载并校验冻结划分文件。"""
    if not path.exists():
        raise FileNotFoundError(f"冻结划分文件不存在: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema") != "split/1":
        raise ValueError(f"冻结划分 schema 不符: 期望 split/1，实际 {raw.get('schema')}")
    holdout = tuple(raw.get("holdout_shapes", []))
    dev = tuple(raw.get("development_shapes", []))
    if not holdout or not dev:
        raise ValueError(f"冻结划分 holdout/development 形状为空: {raw}")
    return raw


def _record_date(record: dict[str, Any]) -> date | None:
    """取 ``optical_path_record.json`` 的 ``date``（``YYYY-MM-DD``）为日期。"""
    raw = record.get("date")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def _check_g1_record_date(
    optical_path_record: Path | None, today: date
) -> tuple[bool, str]:
    """G1：光路记录必须存在，且 ``date`` 等于采集当日。

    只加载 JSON 读 ``date`` 字段，不做任何门限放宽；缺失、坏 JSON、
    无 ``date`` 字段或日期不等于当日一律判 FAIL。
    """
    if optical_path_record is None:
        return False, "文件缺失"
    if not optical_path_record.exists():
        return False, f"文件缺失: {optical_path_record}"
    try:
        record = json.loads(optical_path_record.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"无法读取光路记录 {optical_path_record}: {exc}"
    if not isinstance(record, dict):
        return False, f"光路记录不是 JSON 对象: {optical_path_record}"
    recorded = _record_date(record)
    if recorded is None:
        return False, f"光路记录缺少可解析的 date 字段: {optical_path_record}"
    if recorded != today:
        return (
            False,
            f"光路记录日期 {recorded.isoformat()} 不是采集当日 {today.isoformat()}: "
            f"{optical_path_record}",
        )
    return True, f"{optical_path_record}（date={recorded.isoformat()}）"


def _check_gates(
    *,
    optical_path_record: Path | None,
    pupil_remeasure: dict[str, Any] | None,
    dark_frame_count: int,
    reference_drift_px: float | None,
    has_per_shape_flats: bool,
    today: date | None = None,
) -> GateReport:
    """按预注册 §1 原文逐条校验门禁 G1–G5。"""
    report = GateReport()
    today = date.today() if today is None else today

    # G1 光路标定六步与 optical_path_record.json（必须为采集当日）
    g1_pass, g1_detail = _check_g1_record_date(optical_path_record, today)
    report.add(
        GateResult(
            name="G1",
            passed=g1_pass,
            requirement="每次实验会话必须重做并记录版本",
            action_if_fail="缺失则暂停依赖净能量的判读",
            detail=g1_detail,
        )
    )

    # G2 光瞳中心与半径当日重测（两轴分别核对，偏差 > 容限即不过）
    g2_pass = pupil_remeasure is not None
    g2_detail = ""
    if g2_pass:
        assert pupil_remeasure is not None
        missing = [
            k
            for k in ("center_x", "center_y", "radius_x_px", "radius_y_px")
            if k not in pupil_remeasure
        ]
        if missing:
            g2_pass = False
            g2_detail = f"光瞳重测 JSON 缺字段 {missing}（两轴半径须分别给出，不得只给单一半径）"
        else:
            measured_cx = float(pupil_remeasure["center_x"])
            measured_cy = float(pupil_remeasure["center_y"])
            measured_rx = float(pupil_remeasure["radius_x_px"])
            measured_ry = float(pupil_remeasure["radius_y_px"])
            deviations = {
                "center_x": measured_cx - SHAPE_CENTER_PANEL[0],
                "center_y": measured_cy - SHAPE_CENTER_PANEL[1],
                "radius_x_px": measured_rx - PUPIL_RADIUS_X_PX,
                "radius_y_px": measured_ry - PUPIL_RADIUS_Y_PX,
            }
            worst = max(abs(v) for v in deviations.values())
            g2_pass = worst <= PUPIIL_REMEASURE_DEVIATION_PX
            g2_detail = (
                f"当日实测 中心=({measured_cx:.1f}, {measured_cy:.1f})"
                f" Rx={measured_rx:.1f} Ry={measured_ry:.1f} px；"
                f"窗口③ (2026-12-16) 中心={SHAPE_CENTER_PANEL}"
                f" Rx={PUPIL_RADIUS_X_PX:.1f} Ry={PUPIL_RADIUS_Y_PX:.1f} px；"
                f"最大偏差 {worst:.2f} px（容限 {PUPIIL_REMEASURE_DEVIATION_PX:.1f} px）"
                f"{'' if g2_pass else '，超限须重测并重算'}"
            )
    report.add(
        GateResult(
            name="G2",
            passed=g2_pass,
            requirement="中心与半径在采集当日重新测量，偏差 > 2 px 则重测并重算",
            action_if_fail="不沿用 2026-12-02 的重算候选值",
            detail=g2_detail,
        )
    )

    # G3 同曝光暗场 ≥ 20 帧
    g3_pass = dark_frame_count >= MIN_DARK_FRAMES
    report.add(
        GateResult(
            name="G3",
            passed=g3_pass,
            requirement=f"同曝光暗场 ≥ {MIN_DARK_FRAMES} 帧",
            action_if_fail="无法获得则暂停净能量相关判读",
            detail=f"已采集 {dark_frame_count} 帧",
        )
    )

    # G4 参考质心漂移 ≤ 1.0 px
    if reference_drift_px is None:
        g4_pass = False
        g4_detail = "未提供参考质心漂移"
    else:
        g4_pass = reference_drift_px <= MAX_REFERENCE_DRIFT_PX
        g4_detail = f"参考质心漂移 {reference_drift_px:.3f} px"
    report.add(
        GateResult(
            name="G4",
            passed=g4_pass,
            requirement=f"参考质心漂移 ≤ {MAX_REFERENCE_DRIFT_PX} px",
            action_if_fail="超限则停止该段，重标定参考，不让模型吸收漂移",
            detail=g4_detail,
        )
    )

    # G5 参考平场帧：每形状采集前后各 1 帧
    report.add(
        GateResult(
            name="G5",
            passed=has_per_shape_flats,
            requirement="每形状采集前后各 1 帧参考平场",
            action_if_fail="缺失则该形状判不可判定",
            detail="已声明每形状前后各 1 帧参考平场" if has_per_shape_flats else "未声明",
        )
    )

    return report


def select_exposure_from_flats(
    flat_peaks: dict[float, int],
    flat_sat_pixels: dict[float, int],
) -> dict[str, Any]:
    """按本段平场读数定档：饱和=0 为硬约束，峰值取落在目标窗口内的最低档。

    ``flat_peaks`` / ``flat_sat_pixels`` 的键为阶梯档位（ms），值为该档平场实测峰值与饱和像素数。
    不沿用其它段的曝光值；无可用档即回退到最接近上限的档，并在返回里标注 ``UTILITY_FALLBACK``。
    """
    missing = [e for e in EXPOSURE_LADDER_MS if e not in flat_peaks or e not in flat_sat_pixels]
    if missing:
        raise ValueError(f"平场定档缺少阶梯档位读数：{missing}")
    if not any(s > 0 for s in flat_sat_pixels.values()):
        raise ValueError(
            "平场定档读数无任何非零饱和：可能是阶梯未覆盖饱和边界，须先把阶梯抬到出现饱和再定档"
        )
    steps: list[dict[str, Any]] = []
    for e in EXPOSURE_LADDER_MS:
        peak = int(flat_peaks[e])
        sat = int(flat_sat_pixels[e])
        usable = sat == 0 and EXPOSURE_TARGET_MIN_COUNTS <= peak <= EXPOSURE_TARGET_MAX_COUNTS
        steps.append(
            {"exposure_ms": e, "flat_peak": peak, "saturation_pixels": sat, "usable": usable}
        )
    usable_steps = [s for s in steps if s["usable"]]
    chosen = (
        min(usable_steps, key=lambda s: float(s["exposure_ms"]))
        if usable_steps
        else min(steps, key=lambda s: abs(int(s["flat_peak"]) - EXPOSURE_TARGET_MAX_COUNTS))
    )
    return {
        "rule": (
            "饱和像素=0 为硬约束；在峰值落在 "
            f"[{EXPOSURE_TARGET_MIN_COUNTS}, {EXPOSURE_TARGET_MAX_COUNTS}] counts 的档位里取最低档；"
            "无可用档则取峰值最接近上限的档并标 UTILITY_FALLBACK（须在报告中单列）"
        ),
        "ladder_ms": list(EXPOSURE_LADDER_MS),
        "flat_readings": steps,
        "selected_ms": float(chosen["exposure_ms"]),
        "verdict": "TARGET_WINDOW" if usable_steps else "UTILITY_FALLBACK",
        "source": "本段平场读数（不沿用其它段曝光档）",
    }


def _build_plan() -> list[dict[str, Any]]:
    """构造采集计划：本轮执行形状 × 8 幅度（形状集合见 ``SHAPES``）。"""
    plan: list[dict[str, Any]] = []
    for shape in SHAPES:
        held_out = shape in HELD_OUT_SHAPES
        for amp_idx, amp in enumerate(AMPLITUDES_RAD):
            plan.append(
                {
                    "shape": shape,
                    "amplitude_index": amp_idx,
                    "A_rad": float(amp),
                    "held_out": held_out,
                }
            )
    return plan


def _build_manifest(
    *,
    out_root: Path,
    gate_report: GateReport,
    split: dict[str, Any],
    pupil_remeasure: dict[str, Any] | None,
    exposure_ms: float,
    slm_number: int,
    cam_id: int,
    cam_type: str,
    dry_run: bool,
    exposure_selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造 manifest payload（冻结参数写入，采集后不得回改）。"""
    plan = _build_plan()
    masks_meta: dict[str, Any] = {}
    for shape in SHAPES:
        masks_meta[shape] = {
            "size_px": SHAPE_SIZE_PX,
            "centre_panel_xy": list(SHAPE_CENTER_PANEL),
        }

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "git_head": _git_head(),
        "argv": sys.argv[1:],
        "mode": "dry-run" if dry_run else "live",
        "frozen_params": {
            "phase_encoding": (
                "phase_rad = A_rad * shape_mask + tilt + defocus "
                "(0/1 hard-edge mask; tilt = full-panel ramp period "
                f"{TILT_PERIOD_PX} px, shift {7400.0 / TILT_PERIOD_PX:.1f} cam px; "
                f"defocus = Noll-4 {DEFOCUS_RAD} rad over r={DEFOCUS_RADIUS_PX} px disc; "
                "frozen before capture, moved energy out of the zero order)"
            ),
            "phase_unit": "rad",
            "phase_dtype": "float64",
            "panel_wh": [PANEL_W, PANEL_H],
            "main_variant_gain": MAIN_VARIANT_GAIN,
            "gain_policy": "强度归一化增益，主变体固定 1.0，不引入可学习增益",
            "radius_scan_points_px": list(RADIUS_SCAN_POINTS_PX),
            "radius_scan_usage": "仅采集后离线重算时使用，不参与采集参数选择",
            "shape_size_px": SHAPE_SIZE_PX,
            "shape_center_panel": list(SHAPE_CENTER_PANEL),
            "pupil_geometry": {
                "source_path": PUPIL_GEOMETRY["path"],
                "centre_panel_px": list(PUPIL_GEOMETRY["centre_panel_px"]),
                "radius_x_px": PUPIL_RADIUS_X_PX,
                "radius_y_px": PUPIL_RADIUS_Y_PX,
                "radius_source": PUPIL_GEOMETRY["radius_source"],
                "usage": "形状中心与两轴半径均由此读取；不取面板几何中心，不把单一半径套到两轴",
            },
            "amplitudes_rad": [float(a) for a in AMPLITUDES_RAD],
            "tilt_defocus": {
                "tilt_period_px": TILT_PERIOD_PX,
                "tilt_shift_cam_px": 7400.0 / TILT_PERIOD_PX,
                "defocus_rad": DEFOCUS_RAD,
                "defocus_radius_px": DEFOCUS_RADIUS_PX,
                "defocus_center_panel": list(SHAPE_CENTER_PANEL),
                "note": "prereg §2 冻结，采集前冻结写入 manifest，采集后不得回改；把能量搬出零级",
            },
            "shapes": list(SHAPES),
            "excluded": {
                shape: {
                    "reason": reason,
                    "decided_utc": "2026-12-18",
                    "authority": "用户裁定：本轮光瞳门控整形段形状限定为 star 与 cross",
                }
                for shape, reason in EXCLUDED_SHAPES.items()
            },
            "excluded_shapes": list(EXCLUDED_SHAPES),
            "frozen_holdout_shapes": list(FROZEN_HOLDOUT_SHAPES),
            "frozen_split_path": str(FROZEN_SPLIT_PATH),
            "frozen_split_schema": split.get("schema", ""),
            "frozen_split_holdout_shapes": list(split.get("holdout_shapes", [])),
            "frozen_split_development_shapes": list(split.get("development_shapes", [])),
            "frozen_split_declared_utc": split.get("declared_utc", ""),
        },
        "gates": gate_report.summary_dict(),
        "pupil_remeasure": pupil_remeasure or {},
        "exposure": {
            "requested_ms": exposure_ms,
            "selection": exposure_selection
            or {"verdict": "UNRESOLVED", "reason": "未提供本段平场读数，曝光档未确定"},
        },
        "devices": {
            "slm_number": slm_number,
            "cam_id": cam_id,
            "cam_type": cam_type,
        },
        "references": {
            "per_shape_flat_policy": "每形状采集前后各 1 帧参考平场",
            "dark_frames_min": MIN_DARK_FRAMES,
        },
        "matrix": {
            "n_frames": len(plan),
            "per_shape": {shape: sum(1 for p in plan if p["shape"] == shape) for shape in SHAPES},
            "per_amplitude": {
                f"{a:.2f}": sum(1 for p in plan if p["A_rad"] == a) for a in AMPLITUDES_RAD
            },
            "held_out_shapes": list(HELD_OUT_SHAPES),
            "held_out_frames": sum(1 for p in plan if p["held_out"]),
            "fit_frames": sum(1 for p in plan if not p["held_out"]),
            "order": "shape-major, then amplitude ascending",
        },
        "frames": [],
        "masks_meta": masks_meta,
    }
    return payload


# --------------------------------------------------------------------------- #
# --dry-run（默认，不碰硬件）
# --------------------------------------------------------------------------- #


def _dry_run(args: argparse.Namespace) -> int:
    """校验参数与门禁，构造计划并打印，不打开任何设备。"""
    _LOG.remove()
    _LOG.add(sys.stderr, level="INFO")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1) 加载冻结划分
    split = _load_frozen_split(FROZEN_SPLIT_PATH)
    _LOG.info("冻结划分加载成功: schema={} holdout={} dev={}",
              split["schema"], split["holdout_shapes"], split["development_shapes"])

    # 2) 构造采集计划
    plan = _build_plan()
    _LOG.info("采集计划: {} 帧 ({} 形状 × {} 幅度)",
              len(plan), len(SHAPES), len(AMPLITUDES_RAD))

    # 3) 校验门禁
    # dry-run 时，操作者可通过 CLI 参数提供门禁证据路径
    optical_path_record: Path | None = None
    if args.optical_path_record:
        optical_path_record = Path(args.optical_path_record)

    pupil_remeasure: dict[str, Any] | None = None
    if args.pupil_remeasure_json:
        prj = Path(args.pupil_remeasure_json)
        if prj.exists():
            pupil_remeasure = json.loads(prj.read_text(encoding="utf-8-sig"))

    # 本段曝光：只按预注册方式（本段平场读数定档）确定；未给读数即记 UNRESOLVED，不沿用其它段档位
    exposure_selection: dict[str, Any] | None = None
    if args.exposure_flats_json:
        frj = Path(args.exposure_flats_json)
        if not frj.exists():
            raise FileNotFoundError(f"平场读数证据缺失：{frj}")
        flats = json.loads(frj.read_text(encoding="utf-8-sig"))
        exposure_selection = select_exposure_from_flats(
            {float(e): int(p) for e, p in flats["flat_peaks"].items()},
            {float(e): int(s) for e, s in flats["flat_saturation_pixels"].items()},
        )
        exposure_selection["evidence_path"] = str(frj)
    exposure_ms = (
        float(exposure_selection["selected_ms"])
        if exposure_selection
        else float(args.exposure_ms)
    )

    dark_frame_count = int(args.dark_frame_count)
    reference_drift_px: float | None = (
        float(args.reference_drift_px) if args.reference_drift_px is not None else None
    )
    has_per_shape_flats = bool(args.per_shape_flats)

    gate_report = _check_gates(
        optical_path_record=optical_path_record,
        pupil_remeasure=pupil_remeasure,
        dark_frame_count=dark_frame_count,
        reference_drift_px=reference_drift_px,
        has_per_shape_flats=has_per_shape_flats,
    )

    for g in gate_report.gates:
        status = "PASS" if g.passed else "FAIL"
        _LOG.info("门禁 {} {} — {} ({})", g.name, status, g.requirement, g.detail)

    # 4) 构造 manifest 并写盘
    manifest = _build_manifest(
        out_root=out_root,
        gate_report=gate_report,
        split=split,
        pupil_remeasure=pupil_remeasure,
        exposure_ms=exposure_ms,
        slm_number=int(args.slm_number),
        cam_id=int(args.cam_id),
        cam_type=str(args.cam_type),
        dry_run=True,
        exposure_selection=exposure_selection,
    )
    manifest_path = out_root / "manifest.json"
    _write_json(manifest_path, manifest)
    _LOG.info("manifest 写入: {}", manifest_path)

    # 5) 打印计划动作
    actions = [
        "[dry-run] 不打开 SLM/CCD/激光；仅校验参数与门禁",
        f"[dry-run] 冻结划分: {FROZEN_SPLIT_PATH} (schema={split['schema']})",
        f"[dry-run] 主变体增益固定 {MAIN_VARIANT_GAIN}（不引入可学习增益）",
        f"[dry-run] 半径敏感性扫描点 {RADIUS_SCAN_POINTS_PX}（仅采集后离线重算用）",
        f"[dry-run] 采集计划: {len(plan)} 帧（形状集合 {list(SHAPES)}）",
        f"[dry-run] 排除形状（不执行，已登记原因）: {list(EXCLUDED_SHAPES)}",
        (
            f"[dry-run] 受照光瞳几何: 中心={list(SHAPE_CENTER_PANEL)} "
            f"Rx={PUPIL_RADIUS_X_PX:.1f} Ry={PUPIL_RADIUS_Y_PX:.1f} px；"
            f"来源={PUPIL_GEOMETRY['path']} ({PUPIL_GEOMETRY['radius_source']})"
        ),
        (
            f"[dry-run] 段内曝光: {exposure_ms} ms，来源="
            + (
                f"本段平场定档 {exposure_selection['verdict']}"
                f"（阶梯 {exposure_selection['ladder_ms']}→选定 "
                f"{exposure_selection['selected_ms']} ms）"
                if exposure_selection
                else "UNRESOLVED — 未提供 --exposure-flats-json，曝光档未确定"
            )
        ),
        f"[dry-run] 每形状前后各 1 帧参考平场，同曝光暗场 ≥ {MIN_DARK_FRAMES} 帧",
        f"[dry-run] 门禁汇总: all_passed={gate_report.all_passed}",
    ]
    if not gate_report.all_passed:
        failed = [g.name for g in gate_report.gates if not g.passed]
        actions.append(f"[dry-run] 未通过门禁: {failed}，采集将被拒绝")

    print("\n".join(actions))

    if not gate_report.all_passed:
        _LOG.error("dry-run 门禁未全部通过，实际采集将被拒绝（退出码 {}）", GATE_FAIL_EXIT)
        return GATE_FAIL_EXIT

    _LOG.info("dry-run 通过，门禁全部满足，可进入 --live 采集（需硬件放行）")
    return 0


# --------------------------------------------------------------------------- #
# --live（显式打开设备执行采集）
# --------------------------------------------------------------------------- #


def _run(args: argparse.Namespace) -> int:
    """显式打开 SLM/CCD 执行采集。"""
    # 惰性导入设备驱动（避免 dry-run 时加载）
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    _LOG.remove()
    _LOG.add(sys.stderr, level="INFO")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    _LOG.add(out_root / "pupil_gate_run.log", level="INFO", enqueue=False)

    # 1) 加载冻结划分
    split = _load_frozen_split(FROZEN_SPLIT_PATH)

    # 2) 校验门禁
    optical_path_record: Path | None = Path(args.optical_path_record) if args.optical_path_record else None
    pupil_remeasure: dict[str, Any] | None = None
    if args.pupil_remeasure_json:
        prj = Path(args.pupil_remeasure_json)
        if prj.exists():
            pupil_remeasure = json.loads(prj.read_text(encoding="utf-8-sig"))

    dark_frame_count = int(args.dark_frame_count)
    reference_drift_px: float | None = (
        float(args.reference_drift_px) if args.reference_drift_px is not None else None
    )
    has_per_shape_flats = bool(args.per_shape_flats)

    # 本段曝光：只按预注册方式（本段平场读数定档）确定；未给读数即记 UNRESOLVED
    exposure_selection: dict[str, Any] | None = None
    if args.exposure_flats_json:
        frj = Path(args.exposure_flats_json)
        if not frj.exists():
            raise FileNotFoundError(f"平场读数证据缺失：{frj}")
        flats = json.loads(frj.read_text(encoding="utf-8-sig"))
        exposure_selection = select_exposure_from_flats(
            {float(e): int(p) for e, p in flats["flat_peaks"].items()},
            {float(e): int(s) for e, s in flats["flat_saturation_pixels"].items()},
        )
        exposure_selection["evidence_path"] = str(frj)
    exposure_ms = (
        float(exposure_selection["selected_ms"])
        if exposure_selection
        else float(args.exposure_ms)
    )

    gate_report = _check_gates(
        optical_path_record=optical_path_record,
        pupil_remeasure=pupil_remeasure,
        dark_frame_count=dark_frame_count,
        reference_drift_px=reference_drift_px,
        has_per_shape_flats=has_per_shape_flats,
    )

    manifest = _build_manifest(
        out_root=out_root,
        gate_report=gate_report,
        split=split,
        pupil_remeasure=pupil_remeasure,
        exposure_ms=exposure_ms,
        slm_number=int(args.slm_number),
        cam_id=int(args.cam_id),
        cam_type=str(args.cam_type),
        dry_run=False,
        exposure_selection=exposure_selection,
    )
    manifest_path = out_root / "manifest.json"

    # 门禁未通过则拒绝采集
    if not gate_report.all_passed:
        failed = [g.name for g in gate_report.gates if not g.passed]
        manifest["aborted"] = {"reason": "gates_unmet", "failed": failed, "utc": _utc_now()}
        manifest["finished"] = _utc_now()
        _write_json(manifest_path, manifest)
        _write_json(
            out_root / "device_release.json",
            {
                "schema": "device-release/1",
                "bench_lock": None,
                "released": None,
                "note": "no lock acquired; gates unmet; no device opened",
            },
        )
        _LOG.error("门禁未通过，拒绝采集: {}（退出码 {}）", failed, GATE_FAIL_EXIT)
        return GATE_FAIL_EXIT

    _write_json(manifest_path, manifest)

    # 3) 等设备空闲并拿锁
    verdict = wait_until_idle(
        args.wait_until_idle,
        lock=DeviceLock.default(),
        own_paths=[Path(__file__).resolve()],
        slm_number=int(args.slm_number),
        cam_id=int(args.cam_id),
        cam_type=str(args.cam_type),
        exposure_ms=exposure_ms,
    )
    if not verdict.ok or verdict.lock is None:
        manifest["device_unavailable"] = {
            "reason": "device_not_idle",
            "headline": verdict.headline(),
            "utc": _utc_now(),
        }
        manifest["finished"] = _utc_now()
        _write_json(manifest_path, manifest)
        _write_json(
            out_root / "device_release.json",
            {
                "schema": "device-release/1",
                "bench_lock": None,
                "released": None,
                "note": "device absent at wait_until_idle",
            },
        )
        _LOG.error("设备未空闲，按纪律停手: {}（退出码 {}）", verdict.headline(), DEVICE_UNAVAILABLE_EXIT)
        return DEVICE_UNAVAILABLE_EXIT

    lock = verdict.lock
    manifest["lock"] = {
        "acquired_utc": _utc_now(),
        "path": str(getattr(lock, "path", "")),
        "wait_until_idle_s": float(args.wait_until_idle),
        "released": None,
        "released_utc": None,
    }
    _write_json(manifest_path, manifest)

    if args.post_acquire_delay_s > 0:
        import time

        _LOG.info("持锁空等 {:.0f}s（避免 SLM open 间隔 <200s）", args.post_acquire_delay_s)
        time.sleep(float(args.post_acquire_delay_s))

    # 4) 打开设备
    slm = None
    cam = None
    exit_code = 0
    try:
        cam = create_camera(
            str(args.cam_type),
            int(args.cam_id),
            exposure_time_ms=exposure_ms,
            bit_depth=12,
            skip_sampling=False,
        )
        cam.open()
        try:
            slm = Santec(
                slm_number=int(args.slm_number),
                wavelength=int(args.slm_wavelength),
                video_mode=0,
            )
            slm.open()
        except Exception as exc:
            # -10002 只做一次枚举判定，不反复 open
            manifest["device_unavailable"] = {
                "reason": "slm_open_failed",
                "error": str(exc),
                "utc": _utc_now(),
            }
            manifest["finished"] = _utc_now()
            _write_json(manifest_path, manifest)
            _LOG.error("SLM 打开失败，按纪律停手（不重试 open）: {}", exc)
            return DEVICE_UNAVAILABLE_EXIT

        # 设备信息
        (win_w, win_h), (win_cx, win_cy) = cam.get_window()
        manifest["devices"]["camera"] = {
            "serial_number": str(cam.serial_number),
            "window": [int(win_w), int(win_h)],
            "window_centre": [int(win_cx), int(win_cy)],
            "exposure_range_ms": [float(v) for v in cam.get_exposure_range()],
        }
        manifest["devices"]["slm"] = {
            "slm_number": int(args.slm_number),
            "wavelength_nm": int(args.slm_wavelength),
            "panel_res_wh": [int(v) for v in getattr(slm, "Panel_Res", (0, 0))],
            "encoding_max_grayscale": int(slm.encoding_max_grayscale()),
        }
        _write_json(manifest_path, manifest)
        _LOG.info("设备就绪: cam serial={} win={}x{}; SLM panel={}",
                  cam.serial_number, win_w, win_h, manifest["devices"]["slm"]["panel_res_wh"])

        # 5) 采集暗场（≥20 帧，同曝光）
        enc_scale = int(slm.encoding_max_grayscale())
        slm.display(np.zeros((PANEL_H, PANEL_W), dtype=np.float64))
        import time as _time

        _time.sleep(0.5)
        dark_frames: list[np.ndarray] = []
        for _ in range(max(dark_frame_count, MIN_DARK_FRAMES)):
            frame = cam.grab()
            dark_frames.append(frame)
        dark_mean = np.mean(np.stack(dark_frames), axis=0)
        manifest["dark_frames"] = {
            "count": len(dark_frames),
            "requested": dark_frame_count,
            "mean_sha256": _array_sha256(dark_mean),
        }
        _write_json(manifest_path, manifest)
        _LOG.info("暗场采集完成: {} 帧", len(dark_frames))

        # 6) 按形状采集：每形状前 1 帧参考平场 → 形状帧 → 后 1 帧参考平场
        for shape in SHAPES:
            held_out = shape in HELD_OUT_SHAPES
            shape_frames: list[dict[str, Any]] = []

            # 参考平场（前）
            slm.display(np.zeros((PANEL_H, PANEL_W), dtype=np.float64))
            _time.sleep(0.5)
            flat_before = cam.grab()
            flat_before_meta = {
                "role": "flat_before",
                "shape": shape,
                "sha256": _array_sha256(flat_before),
            }
            shape_frames.append(flat_before_meta)

            # 形状帧（8 幅度）
            off_axis = _build_off_axis_phase()
            for amp_idx, amp in enumerate(AMPLITUDES_RAD):
                mask = _build_shape_mask(shape)
                phase = amp * mask + off_axis
                # 倾斜/离焦可使相位为负或超 2π，先 mod 2π 再按 2π=enc_scale 编码，
                # 不能 clip —— clip 会把负相位削成平顶，在瞳面造出平顶衍射边。
                gray = (np.mod(phase, 2.0 * np.pi) / (2.0 * np.pi)) * enc_scale
                slm.display(np.clip(gray, 0, enc_scale).astype(np.uint16))
                _time.sleep(0.3)
                frame = cam.grab()
                shape_frames.append(
                    {
                        "role": "shape",
                        "shape": shape,
                        "amplitude_index": amp_idx,
                        "A_rad": float(amp),
                        "held_out": held_out,
                        "phase_sha256": _array_sha256(phase),
                        "frame_sha256": _array_sha256(frame),
                    }
                )

            # 参考平场（后）
            slm.display(np.zeros((PANEL_H, PANEL_W), dtype=np.float64))
            _time.sleep(0.5)
            flat_after = cam.grab()
            shape_frames.append(
                {
                    "role": "flat_after",
                    "shape": shape,
                    "sha256": _array_sha256(flat_after),
                }
            )

            manifest["frames"].append(
                {
                    "shape": shape,
                    "held_out": held_out,
                    "n_frames": len(shape_frames),
                    "frames": shape_frames,
                }
            )
            _write_json(manifest_path, manifest)
            _LOG.info("形状 {} 采集完成 ({} 帧)", shape, len(shape_frames))

        manifest["finished"] = _utc_now()
        _write_json(manifest_path, manifest)
        _LOG.info("采集完成: {}", manifest_path)

    finally:
        # 释放设备
        if cam is not None:
            try:
                cam.close()
            except Exception:
                pass
        if slm is not None:
            try:
                slm.close()
            except Exception:
                pass
        if lock is not None:
            try:
                lock.release()
            except Exception:
                pass
        manifest["lock"]["released"] = True
        manifest["lock"]["released_utc"] = _utc_now()
        _write_json(manifest_path, manifest)
        _write_json(
            out_root / "device_release.json",
            {
                "schema": "device-release/1",
                "bench_lock": str(getattr(lock, "path", "")) if lock else None,
                "released": True,
                "released_utc": _utc_now(),
            },
        )

    return exit_code


def shape_kwargs(
    shape: str,
    size_px: float = SHAPE_SIZE_PX,
    grid: tuple[int, int] = (PANEL_H, PANEL_W),
) -> dict[str, float]:
    """尺寸语义 -> ``create_target_shape`` 参数（与 stage3 采集同口径）。"""
    size = float(size_px)
    if not np.isfinite(size) or size <= 0:
        raise ValueError(f"尺寸必须是有限正数, 收到 {size_px!r}")
    if shape == "square":
        return {"side": size}
    if shape in {"circle", "triangle", "star"}:
        return {"radius_ratio": size / float(min(grid))}
    if shape == "annular":
        outer = size / 2.0
        return {"outer_radius": outer, "inner_radius": ANNULAR_INNER_RATIO * outer}
    if shape == "cross":
        arm_half = 0.5 * CROSS_ARM_WIDTH_FRAC * size
        return {"thickness": arm_half / (float(min(grid)) / 2.0)}
    raise ValueError(f"未支持的目标形状: {shape!r}")


def _bbox_inside(centre: tuple[float, float], size: float) -> np.ndarray:
    """以 ``centre`` 为中心、边长 ``size`` 的包围盒（bool, 面板网格）。"""
    yy, xx = np.mgrid[0:PANEL_H, 0:PANEL_W]
    half = 0.5 * float(size)
    return (np.abs(xx - float(centre[0])) <= half) & (np.abs(yy - float(centre[1])) <= half)


def _build_shape_mask(shape: str) -> np.ndarray:
    """构造 0/1 硬边形状掩膜（面板 px，与 stage3 采集同口径）。"""
    from ao_shaping.utils.image.target.patterns import create_target_shape

    raster = create_target_shape(
        shape,  # type: ignore[arg-type]
        (PANEL_H, PANEL_W),
        center=(float(SHAPE_CENTER_PANEL[0]), float(SHAPE_CENTER_PANEL[1])),
        **shape_kwargs(shape),
    )
    mask = (np.asarray(raster) > 0).astype(np.float64)
    if shape == "cross":
        mask = mask * _bbox_inside(SHAPE_CENTER_PANEL, SHAPE_SIZE_PX)
    if not mask.any():
        raise ValueError(f"{shape} 掩膜为空（centre={SHAPE_CENTER_PANEL}, size={SHAPE_SIZE_PX}）")
    return mask


def _build_off_axis_phase() -> np.ndarray:
    """构造冻结的倾斜 + 离焦相位（prereg §2 的 ``tilt + defocus`` 项）。

    返回全面板相位: 倾斜为全面板线性光栅 (``ramp_panel``, 周期
    ``TILT_PERIOD_PX``), 离焦为受照光瞳圆盘上的 Noll-4 Zernike (幅度
    ``DEFOCUS_RAD``, 半径 ``DEFOCUS_RADIUS_PX``, 中心 ``SHAPE_CENTER_PANEL``)。
    两者在采集前冻结 (常量), 用于把整形结构能量搬出零级光斑 (Stage-3 纯掩膜
    相位把 48 帧全部留在零级, 见 forward_baseline_20261210.md §6.3)。
    """
    from ao_shaping.tools.kernels.bench_kernels import ramp_panel, zernike_panel

    tilt = ramp_panel(TILT_PERIOD_PX, axis=1, panel_shape=(PANEL_H, PANEL_W))
    defocus = zernike_panel(
        {(2, 0): float(DEFOCUS_RAD)},
        int(DEFOCUS_RADIUS_PX),
        (int(SHAPE_CENTER_PANEL[0]), int(SHAPE_CENTER_PANEL[1])),
        (PANEL_H, PANEL_W),
    )
    return tilt + defocus


# --------------------------------------------------------------------------- #
# --self-test（不碰硬件）
# --------------------------------------------------------------------------- #


def _self_test(args: argparse.Namespace) -> int:
    """校验冻结参数、计划构造与门禁逻辑，不碰硬件。"""
    checks: dict[str, bool] = {}

    # 冻结划分
    try:
        split = _load_frozen_split(FROZEN_SPLIT_PATH)
        checks["split_schema_is_split1"] = split["schema"] == "split/1"
        checks["split_holdout_is_3_shapes"] = tuple(split["holdout_shapes"]) == FROZEN_HOLDOUT_SHAPES
        checks["split_development_is_3_shapes"] = len(split["development_shapes"]) == 3
    except Exception as exc:
        checks["split_loadable"] = False
        checks["split_error"] = str(exc)  # type: ignore[assignment]

    # 采集计划
    plan = _build_plan()
    keys = [(p["shape"], p["A_rad"]) for p in plan]
    checks["plan_n_frames_is_shapes_x_amplitudes"] = len(plan) == len(SHAPES) * len(AMPLITUDES_RAD)
    checks["plan_frames_unique"] = len(set(keys)) == len(plan)
    checks["plan_shapes_exact"] = tuple(dict.fromkeys(p["shape"] for p in plan)) == SHAPES
    checks["plan_amplitudes_exact"] = tuple(sorted({p["A_rad"] for p in plan})) == tuple(AMPLITUDES_RAD)
    checks["plan_amplitudes_below_2pi"] = max(AMPLITUDES_RAD) < 2.0 * np.pi
    checks["plan_held_out_is_frozen_intersect_shapes"] = {
        p["shape"] for p in plan if p["held_out"]
    } == set(HELD_OUT_SHAPES)
    checks["plan_held_out_frames"] = sum(p["held_out"] for p in plan) == (
        len(HELD_OUT_SHAPES) * len(AMPLITUDES_RAD)
    )
    # 排除必须显式登记且不进计划（不得静默过滤）
    checks["excluded_shapes_disjoint_from_plan"] = not (set(EXCLUDED_SHAPES) & set(SHAPES))
    checks["excluded_shapes_have_reason"] = all(str(r).strip() for r in EXCLUDED_SHAPES.values())

    # 冻结参数
    checks["gain_is_1.0"] = MAIN_VARIANT_GAIN == 1.0
    checks["radius_scan_points_exact"] = tuple(RADIUS_SCAN_POINTS_PX) == (240, 262, 270)
    checks["dark_frames_min_is_20"] = MIN_DARK_FRAMES == 20
    checks["drift_tol_is_1.0"] = MAX_REFERENCE_DRIFT_PX == 1.0

    # 门禁逻辑（G1 需当日记录：这里造一份当日的伪光路记录作为证据，
    # 冻结 split.json 不是光路记录，不能拿来冒充当日证据）
    with tempfile.TemporaryDirectory() as _gs:
        _g1_rec = Path(_gs) / "optical_path_record.json"
        _g1_rec.write_text(json.dumps({"date": date(2026, 12, 18).isoformat()}), encoding="utf-8")
        gr_pass = _check_gates(
            optical_path_record=_g1_rec,
            pupil_remeasure={
                "center_x": PUPIL_GEOMETRY["centre_panel_px"][0],
                "center_y": PUPIL_GEOMETRY["centre_panel_px"][1],
                "radius_x_px": PUPIL_RADIUS_X_PX,
                "radius_y_px": PUPIL_RADIUS_Y_PX,
            },
            dark_frame_count=20,
            reference_drift_px=0.5,
            has_per_shape_flats=True,
            today=date(2026, 12, 18),
        )
    checks["gates_all_pass_when_evidence_ok"] = gr_pass.all_passed

    # 光瞳几何必须来自窗口③ 权威文件，且两轴半径分开保存
    gx = float(PUPIL_GEOMETRY["centre_panel_px"][0])
    gy = float(PUPIL_GEOMETRY["centre_panel_px"][1])
    checks["pupil_geometry_file_exists"] = Path(PUPIL_GEOMETRY["path"]).exists()
    checks["pupil_centre_from_geometry"] = SHAPE_CENTER_PANEL == (gx, gy)
    checks["pupil_centre_not_panel_centre"] = SHAPE_CENTER_PANEL != (PANEL_W / 2, PANEL_H / 2)
    checks["pupil_radius_axes_kept_separate"] = isinstance(PUPIL_RADIUS_X_PX, float) and (
        isinstance(PUPIL_RADIUS_Y_PX, float)
    )
    checks["pupil_radius_has_source"] = bool(str(PUPIL_GEOMETRY["radius_source"]).strip())

    # 单轴半径的 G2 证据必须被拒（不得把单一半径套到两轴）
    gr_single_r = _check_gates(
        optical_path_record=FROZEN_SPLIT_PATH,
        pupil_remeasure={
            "center_x": gx,
            "center_y": gy,
            "radius_px": PUPIL_RADIUS_Y_PX,
        },
        dark_frame_count=20,
        reference_drift_px=0.5,
        has_per_shape_flats=True,
    )
    checks["g2_rejects_single_radius"] = not next(
        g.passed for g in gr_single_r.gates if g.name == "G2"
    )

    # G1 当日日期校验：当日 PASS，过期/缺 date FAIL（不得放宽为“存在即过”）
    _today = _record_date(json.loads(FROZEN_SPLIT_PATH.read_text(encoding="utf-8")))
    _today = _today if _today is not None else date(2026, 12, 18)
    _stale_day = date.fromordinal(_today.toordinal() - 1)
    with tempfile.TemporaryDirectory() as _tmp:
        _today_rec = Path(_tmp) / "today.json"
        _stale_rec = Path(_tmp) / "stale.json"
        _nodate_rec = Path(_tmp) / "nodate.json"
        _today_rec.write_text(
            json.dumps({"date": _today.isoformat()}), encoding="utf-8"
        )
        _stale_rec.write_text(
            json.dumps({"date": _stale_day.isoformat()}), encoding="utf-8"
        )
        _nodate_rec.write_text(json.dumps({"run_id": "x"}), encoding="utf-8")
        checks["g1_accepts_same_day_record"] = _check_g1_record_date(_today_rec, _today)[0]
        checks["g1_rejects_stale_record"] = not _check_g1_record_date(_stale_rec, _today)[0]
        checks["g1_rejects_record_without_date"] = not _check_g1_record_date(
            _nodate_rec, _today
        )[0]
        checks["g1_rejects_missing_record"] = not _check_g1_record_date(
            Path(_tmp) / "absent.json", _today
        )[0]
    # 模板（占位符日期）通过 G1 时必须失败：直接用带占位符的记录再验一次
    with tempfile.TemporaryDirectory() as _tmp2:
        _tpl = Path(_tmp2) / "tmpl.json"
        _tpl.write_text(json.dumps({"date": "__FILL_ME__"}), encoding="utf-8")
        checks["g1_rejects_placeholder_date_value"] = not _check_g1_record_date(
            _tpl, _today
        )[0]

    # 曝光定档：饱和=0 硬约束，取目标窗口内最低档；无可用档标 UTILITY_FALLBACK
    sel = select_exposure_from_flats(
        {0.05: 200, 0.1: 1500, 0.2: 3000, 0.5: 4095, 1.0: 4095},
        {0.05: 0, 0.1: 0, 0.2: 0, 0.5: 12, 1.0: 900},
    )
    checks["exposure_picks_lowest_usable"] = sel["selected_ms"] == 0.1
    checks["exposure_verdict_target_window"] = sel["verdict"] == "TARGET_WINDOW"
    sel_fb = select_exposure_from_flats(
        {0.05: 200, 0.1: 400, 0.2: 4095, 0.5: 500, 1.0: 3600},
        {0.05: 0, 0.1: 0, 0.2: 30, 0.5: 0, 1.0: 12},
    )
    checks["exposure_fallback_flagged"] = sel_fb["verdict"] == "UTILITY_FALLBACK"
    checks["exposure_ladder_never_uses_0p03"] = 0.03 not in EXPOSURE_LADDER_MS
    try:
        select_exposure_from_flats(
            {0.05: 200, 0.1: 400, 0.2: 800, 0.5: 1500, 1.0: 2000},
            {0.05: 0, 0.1: 0, 0.2: 0, 0.5: 0, 1.0: 0},
        )
        checks["exposure_rejects_ladder_without_saturation"] = False
    except ValueError:
        checks["exposure_rejects_ladder_without_saturation"] = True

    gr_fail = _check_gates(
        optical_path_record=None,
        pupil_remeasure=None,
        dark_frame_count=5,
        reference_drift_px=2.0,
        has_per_shape_flats=False,
    )
    checks["gates_fail_when_evidence_missing"] = not gr_fail.all_passed
    checks["gates_g3_fails_below_20"] = any(
        g.name == "G3" and not g.passed for g in gr_fail.gates
    )
    checks["gates_g4_fails_above_1.0"] = any(
        g.name == "G4" and not g.passed for g in gr_fail.gates
    )

    summary = {
        "ok": all(checks.values()),
        "schema": SCHEMA,
        "n_checks": len(checks),
        "checks": checks,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["ok"] else 1


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pupil_gate_capture_20261211.py",
        description=(
            "光瞳门控整形数据采集（prereg 20261211 §5 步骤 3）。"
            "默认 --dry-run 只校验门禁与构造计划；--live 才显式打开 SLM/CCD。"
        ),
    )
    p.add_argument("--out", required=True, help="输出目录")
    p.add_argument("--dry-run", action="store_true", default=True, help="只校验门禁与构造计划，不打开设备（默认）")
    p.add_argument("--live", action="store_true", help="显式打开 SLM/CCD 执行采集（需硬件放行）")
    p.add_argument("--slm-number", type=int, default=1, help="SLM 编号")
    p.add_argument("--slm-wavelength", type=int, default=1064, help="SLM 工作波长 (nm)")
    p.add_argument("--cam-id", type=int, default=0, help="CCD 编号")
    p.add_argument("--cam-type", default="daheng", help="CCD 类型")
    p.add_argument(
        "--exposure-ms",
        type=float,
        default=float("nan"),
        help=(
            "仅当未给 --exposure-flats-json 时使用的回退值；预注册口径要求以本段平场读数定档，"
            "回退值会记入 manifest 的 exposure.selection（UNRESOLVED）"
        ),
    )
    p.add_argument(
        "--exposure-flats-json",
        default="",
        help=(
            "本段平场阶梯读数 JSON（扁平结构：flat_peaks / flat_saturation_pixels，"
            "键为阶梯档位 ms）；给出即按饱和=0 与目标峰值窗口定档并写入 manifest"
        ),
    )
    p.add_argument("--wait-until-idle", type=float, default=300.0, help="等设备空闲的超时 (s)")
    p.add_argument("--post-acquire-delay-s", type=float, default=0.0, help="持锁后空等 (s)")
    # 门禁证据参数（dry-run / live 均接受）
    p.add_argument("--optical-path-record", default="", help="optical_path_record.json 路径（G1 证据）")
    p.add_argument("--pupil-remeasure-json", default="", help="当日光瞳重测结果 JSON（G2 证据）")
    p.add_argument("--dark-frame-count", type=int, default=20, help="已采集暗场帧数（G3 证据）")
    p.add_argument("--reference-drift-px", type=float, default=None, help="参考质心漂移 px（G4 证据）")
    p.add_argument("--per-shape-flats", action="store_true", default=True, help="声明每形状前后各 1 帧参考平场（G5）")
    p.add_argument("--no-per-shape-flats", dest="per_shape_flats", action="store_false", help="不声明 G5")
    p.add_argument("--self-test", action="store_true", help="只构造/校验冻结参数与门禁逻辑（不碰硬件）")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    if args.live:
        return _run(args)

    return _dry_run(args)


if __name__ == "__main__":
    sys.exit(main())
