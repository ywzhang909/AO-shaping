"""合并多段设备实验为一次连续窗口采集的编排脚本（2026-12-17）。

本脚本**只做编排**，不重写任何冻结判据：

- 段 2（#268 零级同曝光配对）委托 ``zero_order_suppression_pair_20261215.py``；
- 段 5（#247 倾斜/离焦补采）委托 ``issue247_capture_tilt_20261117.py``；
- 段 3（光瞳门控采集）委托 ``pupil_gate_capture_20261211.py``；
- 段 4（P4/P5 闭环三路对照 + 曝光标定）委托既有冻结采集脚本。

编排层负责：设备自检、``bench.lock`` 取锁与释放、人工门（阻塞等待操作员确认，
超时即中止并释放设备）、逐段前置守卫、失败即停、逐段清单与
``device_release.json``。段 1（#267 刀口 r2）按用户裁定从本轮剔除，只在计划
里登记为 ``excluded``，不打开任何设备。

用法::

    # 预演（默认，不碰设备）
    .\\.venv\\Scripts\\python.exe scripts/slm/merged_segments_capture_20261217.py

    # 真实连续窗口（需用户 go + 现场操作员）
    .\\.venv\\Scripts\\python.exe scripts/slm/merged_segments_capture_20261217.py --live
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import loguru
import numpy as np

from ao_shaping.tools.kernels.device_mutex import DeviceLock

REPO_ROOT = Path(__file__).resolve().parents[2]
SELF_PATH = Path(__file__).resolve()
LOG = loguru.logger.bind()

#: 设备身份锚点（冻结，采集时逐一校验）
#:
#: 2026-12-21 追加修正：旧值 "73500126" 为 8 位纯数字，从未与相机回读一致
#: （登记笔误，superseded）。现值取自设备枚举与回读（2026-12-20
#: device_smoke.json 的 enum_sn/readback_sn 与 2026-12-21 section-0 枚举一致）。
#: 依据：report/beam-shaping/logs/plans/issue247_tilt_defocus_recapture_prereg_20261217.md 的
#: 「相机序列号锚点追加修正（2026-12-21）」一节。
CAMERA_SN: str = "FJB24112232"
CAMERA_IP: str = "169.254.220.100"
CAMERA_TYPE: str = "daheng"
CAMERA_ID: int = 0
CAMERA_SHAPE: tuple[int, int] = (1944, 2592)
SLM_NUMBER: int = 1
WAVELENGTH_NM: int = 1064
PANEL_SHAPE: tuple[int, int] = (1920, 1200)
#: 2π 灰度（10-bit，255→2π 归一化下的 993）
TWO_PI_GRAY: int = 993
#: 饱和阈值（counts，≥ 即计饱和）
SATURATION_THRESHOLD: int = 4095
#: 光瞳门控段键（多处复用，避免重复字面量）。
PUPIL_GATE_SEGMENT_KEY: str = "s3_pupil_gate_capture"

#: 受照光瞳几何的权威来源（2026-12-16 窗口③ 两轴扫描实测）。
#: 中心与两轴半径**只从这里读**，不得在本脚本里另写一份数字。
GEOMETRY_JSON: Path = REPO_ROOT / "data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json"
#: 段 3 半径敏感性扫描点（预注册冻结，仅采集后离线重算用；不是光瞳几何）
RADIUS_SCAN_POINTS_PX: tuple[float, ...] = (240.0, 262.0, 270.0)
#: 段间 SLM 打开间隔下限（s）：同一 SLM 在短窗口内重复 open 的热/器件风险约束。
#: 已知相邻两段边界都 ≥ 该值，故正常流程只记录实际间隔；短于该值即中止。
SLM_OPEN_SPACING_MIN_S: float = 200.0


def _file_sha256(path: Path) -> str:
    """计算文件 SHA-256（分块读，避免大文件一次性载入）。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    """按 ``np.save(allow_pickle=False)`` 的字节口径计算数组 SHA-256。

    冻结相位盘都是这样写出的；用同一口径重算才能与磁盘文件哈希逐位比对。
    """
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


class PupilGeometryError(RuntimeError):
    """窗口③ 几何证据缺失或结构不符（缺字段即报缺，不补数）。"""


def load_pupil_geometry() -> dict[str, Any]:
    """从窗口③ 权威文件读取中心与两轴半径；缺任何一项都抛错。"""
    if not GEOMETRY_JSON.exists():
        raise PupilGeometryError(f"窗口③ 几何证据不存在：{GEOMETRY_JSON}")
    try:
        doc = json.loads(GEOMETRY_JSON.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PupilGeometryError(f"窗口③ 几何证据无法解析：{GEOMETRY_JSON}：{exc}") from exc
    axes = doc.get("axes")
    if not isinstance(axes, dict) or not isinstance(axes.get("x"), dict) or not isinstance(
        axes.get("y"), dict
    ):
        raise PupilGeometryError("窗口③ 几何证据缺少 axes.x / axes.y 两轴段落")
    try:
        ax, ay = axes["x"], axes["y"]
        centre_x = float(ax["centre_px"])
        centre_y = float(ay["centre_px"])
        radius_x = float(ax["radius_px"])
        radius_y = float(ay["radius_px"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PupilGeometryError(
            f"窗口③ 几何证据缺少可直接读取的 centre_px/radius_px 字段：{exc}"
        ) from exc
    if not (math.isfinite(centre_x) and math.isfinite(centre_y)):
        raise PupilGeometryError("窗口③ 几何证据中心含 NaN/Inf")
    if not (math.isfinite(radius_x) and math.isfinite(radius_y)):
        raise PupilGeometryError("窗口③ 几何证据半径含 NaN/Inf")
    if not (radius_x > 0 and radius_y > 0):
        raise PupilGeometryError(f"窗口③ 几何证据半径非正：Rx={radius_x} Ry={radius_y}")
    return {
        "path": str(GEOMETRY_JSON),
        "sha256": _file_sha256(GEOMETRY_JSON),
        "centre_panel_px": (centre_x, centre_y),
        "radius_x_px": radius_x,
        "radius_y_px": radius_y,
        "radius_source": "axes.x/y.centre_px + axes.x/y.radius_px（2026-12-16 两轴扫描实测）",
    }


PUPIL_GEOMETRY: dict[str, Any] = load_pupil_geometry()
PUPIL_SCAN_CENTRE_PANEL: tuple[float, float] = PUPIL_GEOMETRY["centre_panel_px"]
PUPIL_RADIUS_X_PX: float = PUPIL_GEOMETRY["radius_x_px"]
PUPIL_RADIUS_Y_PX: float = PUPIL_GEOMETRY["radius_y_px"]

#: 段 2 冻结相位盘的 SHA-256 与灰度码路径（冻结值取自
#: ``zero_order_suppression_same_exposure_pair_20261215.md`` §1.3，**不得改动**）
ZERO_ORDER_PLATES: dict[str, dict[str, str]] = {
    "star_net_tto": {
        "gray993_path": "data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy",
        "sha256": "5d05f17af00f064e74a2f9b62891168e8f03805bcf9db2b0466645757076b2bb",
        "source_path": "data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_phase_rad.npy",
        "source_sha256": "af4ef3afb34b2ef5eed598c038690b2ab0e78045c762b069734a3168b449a818",
    },
    "cross_net_tto": {
        "gray993_path": "data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/cross/net_tto_gray993.npy",
        "sha256": "80de947485d7357c39c0a2de933ed08a199e711a67862cb6a50fab4b25c8b799",
        "source_path": "data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/cross/net_tto_phase_rad.npy",
        "source_sha256": "79239983c855d7cfde89eda4921f3fa312520360e80ebd117836c6aa1b9dfc65",
    },
    "star_transfer": {
        "gray993_path": "data/debug/target_phase_tool_20261211/phases/star_transfer_gray993.npy",
        "sha256": "2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085",
        "source_path": "data/debug/target_phase_offzero_20261211/phases/star_transfer_phase_rad.npy",
        "source_sha256": None,
    },
    "cross_transfer": {
        "gray993_path": "data/debug/target_phase_tool_20261211/phases/cross_transfer_gray993.npy",
        "sha256": "25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526",
        "source_path": "data/debug/target_phase_offzero_20261211/phases/cross_transfer_phase_rad.npy",
        "source_sha256": None,
    },
}

#: 冻结解码标度（993 / 2π），与 ``target_phase_predict_20261211.gray993`` 同一公式
GRAY993_QUANTIZATION: float = 993.0

#: 自检里核对方式的显示名：磁盘灰度码盘 / 从源相位盘按冻结量化重算
PLATE_VERIFICATION_LABELS: dict[str, str] = {"gray993": "disk", "derived": "from_source"}

#: 冻结相位盘登记方式：``product`` 登记只读产物路径（灰度码盘 + 源相位盘）；
#: ``derive`` 登记按冻结 ``gray993`` 量化重建（灰度码盘早已不在 data/ 下，重建字节等于冻结值）
PLATE_REGISTRATION_MODES: dict[str, str] = {
    "star_net_tto": "product",
    "cross_net_tto": "product",
    "star_transfer": "derive",
    "cross_transfer": "derive",
}

SCRIPT_ZERO_ORDER: Path = REPO_ROOT / "scripts/slm/zero_order_suppression_pair_20261215.py"
SCRIPT_TILT_DEFOCUS: Path = REPO_ROOT / "scripts/slm/issue247_capture_tilt_20261117.py"
SCRIPT_PUPIL_GATE: Path = REPO_ROOT / "scripts/slm/pupil_gate_capture_20261211.py"

#: 设备自检 / 守卫失败即停
EXCLUDED_SEGMENT_RECORD: dict[str, Any] = {
    "segment": "s1_pupil_knife_recheck",
    "state": "excluded",
    "reason": "#267 的唯一一次冻结重采已于 2026-12-16 执行并结案 DESIGN_GATE_FAILED_V3；本轮不重采、不补采",
    "source_report": "report/shape_trials/pupil_knife_v3_capture_20261216_retry/README.md",
}


class SegmentError(RuntimeError):
    """段前置守卫或段执行失败。"""


class ManualGateTimeout(RuntimeError):
    """人工门等待操作员确认超时。"""


# --------------------------------------------------------------------------- #
# 冻结项自检（离线即可执行，dry-run 也执行）
# --------------------------------------------------------------------------- #


def gray993(phase: np.ndarray) -> np.ndarray:
    """冻结量化：先包裹到 ``[0, 2π)`` 再四舍五入到 0..993 灰度（与生成脚本同式）。"""
    wrapped = np.remainder(np.asarray(phase, dtype=np.float64), 2 * np.pi)
    return np.rint(wrapped * (GRAY993_QUANTIZATION / (2 * np.pi))).astype(np.uint16)


def verify_zero_order_plates() -> list[dict[str, Any]]:
    """校验段 2 四块冻结相位盘：灰度码盘按 SHA-256 直比，缺失时按冻结量化从源盘校验。

    登记路径是只读产物路径，不移动、不另存副本。灰度码盘在 ``data/`` 下属本地产物（不入库），
    会话恢复后可能只留下源相位盘；因此每条登记都分两级核对：

    - ``gray993``：灰度码盘存在且 SHA-256 等于冻结值（首选，``ok = True`` 时直接用）；
    - ``derived``：灰度码盘不存在时，对源相位盘执行冻结 ``gray993`` 量化，并要求得到字节
      与冻结 SHA-256 一致；``derived_sha256`` 与 ``frozen_sha256`` 不同即 ``ok = False``。
    """
    rows: list[dict[str, Any]] = []
    for key, spec in ZERO_ORDER_PLATES.items():
        gray_path = REPO_ROOT / spec["gray993_path"]
        frozen_sha = str(spec["sha256"])
        gray_exists = gray_path.exists()
        gray_sha = _file_sha256(gray_path) if gray_exists else ""
        row: dict[str, Any] = {
            "plate": key,
            "gray993_path": spec["gray993_path"],
            "path": spec["gray993_path"],
            "source_path": spec.get("source_path"),
            "frozen_sha256": frozen_sha,
            "gray993_exists": gray_exists,
            "gray993_sha256": gray_sha,
            "expected_sha256": frozen_sha,
            "verification": "gray993",
            "derived_sha256": "",
            "exists": gray_exists,
            "ok": gray_exists and gray_sha == frozen_sha,
        }
        if not row["ok"] and row["source_path"]:
            source = REPO_ROOT / row["source_path"]
            if source.exists():
                row["verification"] = "derived"
                row["exists"] = True
                try:
                    row["derived_sha256"] = _array_sha256(
                        gray993(np.load(source, allow_pickle=False))
                    )
                except (OSError, ValueError) as exc:
                    row["verification"] = "derived_error"
                    row["derived_error"] = str(exc)
                else:
                    row["ok"] = row["derived_sha256"] == frozen_sha
        row["actual_sha256"] = row["gray993_sha256"] if row["ok"] and gray_exists else (
            row["derived_sha256"] if row["verification"] == "derived" else ""
        )
        rows.append(row)
    return rows


def geometry_record() -> dict[str, Any]:
    """把窗口③ 已读取的几何与证据哈希记进计划（数值来自几何证据，不另写）。"""
    return {
        "path": _repo_display(GEOMETRY_JSON),
        "exists": GEOMETRY_JSON.exists(),
        "sha256": PUPIL_GEOMETRY["sha256"],
        "centre_panel_px": list(PUPIL_SCAN_CENTRE_PANEL),
        "radius_x_px": PUPIL_RADIUS_X_PX,
        "radius_y_px": PUPIL_RADIUS_Y_PX,
        "radius_source": PUPIL_GEOMETRY["radius_source"],
        "radius_scan_points_px": list(RADIUS_SCAN_POINTS_PX),
    }


# --------------------------------------------------------------------------- #
# 段定义
# --------------------------------------------------------------------------- #


def _zero_order_argv(out_dir: Path) -> list[str]:
    return [
        "--out-dir", str(out_dir),
        "--slm-number", str(SLM_NUMBER),
        "--cam-type", CAMERA_TYPE,
        "--cam-id", str(CAMERA_ID),
    ]


def _tilt_argv(out_dir: Path) -> list[str]:
    return [
        "--out", str(out_dir),
        "--execute",
        "--exposure-ms", "0.03",
        "--frames", "5",
        "--settle-s", "0.8",
        "--tilt-period-px", "128.0",
        "--wait-until-idle", "900",
    ]


def _pupil_gate_argv(
    out_dir: Path,
    exposure_flats_json: Path,
    exposure_fallback_ms: float,
    *,
    live: bool,
    optical_path_record: Path | None = None,
    pupil_remeasure_json: Path | None = None,
    reference_drift_px: float | None = None,
) -> list[str]:
    """段 3 用本段平场阶梯定档曝光；``--exposure-ms`` 只是无读数时的回退值。

    门禁证据三件套：G1 当日光路记录、G2 光瞳重测 JSON（顶层四键）、
    G4 参考质心漂移，由编排层从调用参数注入；缺任一即让段脚本按门禁拒绝
    （fail-closed），编排层只在 live 前做存在性预检，不复制段内判定。
    ``--live`` 只在真实窗口注入：预演（dry-run）时必须让段脚本留在
    dry-run 模式（不取锁、不开设备），只过一遍门禁校验。
    """
    argv = [
        "--out", str(out_dir),
        "--slm-number", str(SLM_NUMBER),
        "--slm-wavelength", str(WAVELENGTH_NM),
        "--cam-id", str(CAMERA_ID),
        "--cam-type", CAMERA_TYPE,
        "--exposure-ms", f"{exposure_fallback_ms}",
        "--exposure-flats-json", str(exposure_flats_json),
        "--wait-until-idle", "900",
        "--dark-frame-count", "20",
    ]
    if live:
        argv.append("--live")
    if optical_path_record is not None:
        argv += ["--optical-path-record", str(optical_path_record)]
    if pupil_remeasure_json is not None:
        argv += ["--pupil-remeasure-json", str(pupil_remeasure_json)]
    if reference_drift_px is not None:
        argv += ["--reference-drift-px", f"{reference_drift_px}"]
    return argv


@dataclasses.dataclass(frozen=True)
class Segment:
    """一段设备实验的编排描述。"""

    key: str
    title: str
    script: Path
    exposure_ms: float
    prereg: str
    guards: tuple[str, ...]
    manual_gate_before: bool
    #: ``frozen`` = 预注册冻结曝光；``from_segment_flats`` = 由本段平场阶梯定档
    exposure_rule: str = "frozen"
    #: 操作员在此段之前必须确认的内容（写入日志，带时间戳）
    gate_checklist: tuple[str, ...] = ()


SEGMENTS: tuple[Segment, ...] = (
    Segment(
        key="s2_zero_order_pair",
        title="#268 零级抑制同曝光配对",
        script=SCRIPT_ZERO_ORDER,
        exposure_ms=1.2,
        prereg="report/beam-shaping/logs/plans/zero_order_suppression_same_exposure_pair_20261215.md",
        guards=(
            "四块冻结相位盘 SHA-256 与预注册一致（只校验不生成）",
            "输出目录为空，非空拒绝覆盖",
            "曝光 1.2 ms 真传相机并读回一致",
            "饱和像素 = 0",
        ),
        manual_gate_before=True,
        gate_checklist=(
            "刀片/遮挡已就位且与本段零级抑制口径一致",
            "激光功率与上一轮同档，CCD 无外界杂光",
            "输出目录为空，可以被本段独占写入",
        ),
    ),
    Segment(
        key=PUPIL_GATE_SEGMENT_KEY,
        title="光瞳门控采集（star/cross × 8 幅度 = 16 组；annular 已排除并登记原因）",
        script=SCRIPT_PUPIL_GATE,
        exposure_ms=float("nan"),  # 本段曝光由本段平场阶梯定档，不写死
        exposure_rule="from_segment_flats",
        prereg="report/beam-shaping/logs/plans/pupil_gate_capture_runbook_20261211.md",
        guards=(
            "G1 光路标定六步与 optical_path_record.json 当日重做",
            "G2 光瞳中心与两轴半径以窗口③ 实测值为准（顶层 center_x/center_y/radius_x_px/radius_y_px，偏差 > 2 px 即失败）",
            "G3 同曝光暗场 ≥ 20 帧",
            "G4 参考质心漂移 ≤ 1.0 px",
            "G5 每形状前后各 1 帧参考平场",
            "形状集合固定为 star/cross，annular 在 manifest 中登记为 excluded",
            "曝光由本段平场阶梯定档（饱和=0 硬约束），不用其它段的冻结曝光",
        ),
        manual_gate_before=True,
        gate_checklist=(
            "当日光路标定六步已完成，optical_path_record.json 已产出",
            "光瞳 G2 证据按顶层 center_x/center_y/radius_x_px/radius_y_px 生成，数值与窗口③ 实测一致",
            "本段平场阶梯读数已采集并写成 exposure flats JSON（含饱和档）",
            "G4 参考质心漂移已量得且 ≤ 1.0 px",
        ),
    ),
    Segment(
        key="s5_tilt_defocus_recapture",
        title="#247 倾斜/离焦零级探测补采",
        script=SCRIPT_TILT_DEFOCUS,
        exposure_ms=0.03,
        prereg="report/beam-shaping/logs/plans/issue247_tilt_defocus_recapture_prereg_20261217.md",
        guards=(
            "曝光 0.03 ms 真传相机并读回一致",
            "饱和像素 = 0",
            "序列与 2026-12-12 同口径（13 帧 + 5 重复）",
        ),
        manual_gate_before=True,
        gate_checklist=(
            "0.03 ms 曝光档为本段预注册冻结值，确认相机读回一致",
            "倾斜/离焦序列与 2026-12-12 同口径，输出目录为空",
        ),
    ),
)


def _repo_display(path: Path) -> str:
    """给计划用的路径显示：仓库内用相对路径，仓库外用绝对路径。"""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _derived_pupil_remeasure(out_root: Path) -> Path:
    """从窗口③ 权威几何派生段 2 的 G2 重测 JSON（顶层四键）。

    数值只来自 ``PUPIL_GEOMETRY``（由 ``load_pupil_geometry`` 从窗口③ 权威文件读取），
    不在本脚本里手抄；派生文件写 ``<out-root>/pupil_remeasure.derived.json``，
    文件名带 ``derived`` 标记，与现场真测的 ``pupil_remeasure.json`` 区分。
    预演用它让 G2 按 runbook 通过（预演未通过项应为 G1/G4）；真实窗口必须给
    当日真测文件（``--pupil-remeasure-json`` 或 ``<out-root>/pupil_remeasure.json``），
    见 main 的 live 分支预检。
    """
    path = out_root / "pupil_remeasure.derived.json"
    if not path.exists():
        payload = {
            "center_x": PUPIL_SCAN_CENTRE_PANEL[0],
            "center_y": PUPIL_SCAN_CENTRE_PANEL[1],
            "radius_x_px": PUPIL_RADIUS_X_PX,
            "radius_y_px": PUPIL_RADIUS_Y_PX,
            "pupil_geometry_source": _repo_display(GEOMETRY_JSON),
            "pupil_geometry_sha256": PUPIL_GEOMETRY["sha256"],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def build_plan(
    live: bool,
    out_root: Path,
    exposure_flats_json: Path | None = None,
    exposure_fallback_ms: str = "0.2",
    *,
    optical_path_record: Path | None = None,
    pupil_remeasure_json: Path | None = None,
    reference_drift_px: float | None = None,
) -> dict[str, Any]:
    """构造本轮采集计划（dry-run 与 live 共用同一份结构）。

    门控段的当日证据（G1 光路记录 / G2 光瞳重测 / G4 漂移）由 live 调用传入，
    注入段 2 argv；dry-run 不打开设备，未给证据时段 2 门禁按预期全过不了
    （G1/G4 必 FAIL），计划照常输出。
    """
    plate_rows = verify_zero_order_plates()
    plate_ok = all(r["ok"] for r in plate_rows)
    segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(SEGMENTS, start=1):
        seg_dir = out_root / f"{idx}_{seg.key}"
        argv: list[str]
        if seg.key == "s2_zero_order_pair":
            argv = _zero_order_argv(seg_dir)
        elif seg.key == "s5_tilt_defocus_recapture":
            argv = _tilt_argv(seg_dir)
        elif seg.key == PUPIL_GATE_SEGMENT_KEY:
            flats = exposure_flats_json or (out_root / "exposure_flats_q6.json")
            remeasure = pupil_remeasure_json
            if remeasure is None:
                real = out_root / "pupil_remeasure.json"
                if real.exists():
                    remeasure = real
                else:
                    remeasure = _derived_pupil_remeasure(out_root)
            argv = _pupil_gate_argv(
                seg_dir,
                flats,
                float(exposure_fallback_ms),
                live=live,
                optical_path_record=optical_path_record,
                pupil_remeasure_json=remeasure,
                reference_drift_px=reference_drift_px,
            )
        else:  # pragma: no cover - 防御，正常不会到这里
            argv = []
        segments.append(
            {
                "order": idx,
                "key": seg.key,
                "title": seg.title,
                "script": str(seg.script.relative_to(REPO_ROOT)),
                "argv": argv,
                "exposure_ms": seg.exposure_ms if seg.exposure_rule == "frozen" else None,
                "exposure_rule": seg.exposure_rule,
                "exposure_flats_json": (
                    _repo_display(flats) if seg.exposure_rule == "from_segment_flats" else ""
                ),
                "prereg": seg.prereg,
                "guards": list(seg.guards),
                "manual_gate_before": seg.manual_gate_before,
                "gate_checklist": list(seg.gate_checklist),
                "out_dir": _repo_display(seg_dir),
            }
        )
    return {
        "mode": "live" if live else "dry-run",
        "out_root": _repo_display(out_root) if out_root.is_absolute() else str(out_root),
        "segments": segments,
        "excluded": [EXCLUDED_SEGMENT_RECORD],
        "geometry": geometry_record(),
        "slm_open_spacing_min_s": SLM_OPEN_SPACING_MIN_S,
        "zero_order_plates": plate_rows,
        "zero_order_plates_ok": plate_ok,
        "devices": {
            "camera_sn": CAMERA_SN,
            "camera_ip": CAMERA_IP,
            "camera_type": CAMERA_TYPE,
            "camera_id": CAMERA_ID,
            "camera_shape": list(CAMERA_SHAPE),
            "slm_number": SLM_NUMBER,
            "wavelength_nm": WAVELENGTH_NM,
            "panel_shape": list(PANEL_SHAPE),
            "two_pi_gray": TWO_PI_GRAY,
            "saturation_threshold": SATURATION_THRESHOLD,
        },
    }


# --------------------------------------------------------------------------- #
# 人工门 / 子进程
# --------------------------------------------------------------------------- #


def manual_gate(prompt: str, timeout_s: float) -> str:
    """阻塞等待操作员确认；超时抛 :class:`ManualGateTimeout`。"""

    def _read() -> None:
        try:
            input(prompt)
        except EOFError:
            pass

    worker = threading.Thread(target=_read, daemon=True)
    worker.start()
    worker.join(timeout=max(0.0, timeout_s))
    if worker.is_alive():
        raise ManualGateTimeout(f"人工门等待超时（{timeout_s:.0f}s）：{prompt}")
    return ""


def run_subprocess(script: Path, argv: list[str], log_path: Path, timeout_s: float) -> dict[str, Any]:
    """执行一段采集，返回退出码与耗时；非零退出即抛错。"""
    cmd = [sys.executable, str(script), *argv]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout_s)
    elapsed = time.time() - started
    result = {"cmd": cmd, "returncode": int(proc.returncode), "elapsed_s": round(elapsed, 3)}
    if proc.returncode != 0:
        raise SegmentError(f"段脚本退出码 {proc.returncode}：{script.name}，日志 {log_path}")
    return result


# --------------------------------------------------------------------------- #
# 前置守卫（设备指纹 / 暗场 / 饱和 / 曝光 / 光瞳与面板门禁）
# --------------------------------------------------------------------------- #

#: 每段曝光上限（ms），仅对**预注册冻结曝光**的段生效；门控段的曝光由本段平场定档，
#: 不设写死的上限（硬约束是饱和=0 与定档规则本身）。
EXPOSURE_LIMITS_MS: dict[str, float] = {
    "s2_zero_order_pair": 1.2,
    "s5_tilt_defocus_recapture": 0.03,
}
#: 暗场帧数下限；门控段按 G3 冻结为 20，其余段至少 1 帧同曝光暗场。
DARK_FRAME_MIN: dict[str, int] = {
    "s2_zero_order_pair": 1,
    PUPIL_GATE_SEGMENT_KEY: 20,
    "s5_tilt_defocus_recapture": 1,
}


#: 自检证据里必须与 ``CAMERA_SN`` 逐项相等的相机身份字段（2026-12-21 加严）。
#: 只比 ``camera_sn`` 一项时，「readback==enum、锚点写错」这种错会漏过。
CAMERA_IDENTITY_FIELDS: tuple[str, ...] = (
    "camera_sn",
    "camera_enum_sn",
    "camera_readback_sn",
)


def load_preflight(path: Path | None) -> dict[str, Any]:
    """读取自检证据；缺文件、坏 JSON、结构不对都 fail-closed。

    门控段的 G2 两轴证据若不来自窗口③ 权威文件，或数值与权威值不符，这里就拒绝——
    不得把几何证据文件里的 ``verdict.*`` 结构手抄成顶层字段。
    """
    if path is None:
        raise SegmentError("缺少 --preflight-json：真实采集必须先完成设备自检并写自检证据")
    if not path.exists():
        raise SegmentError(f"自检证据不存在：{path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise SegmentError(f"自检证据无法解析：{path}：{exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("segments"), dict):
        raise SegmentError("自检证据缺少 segments 对象")
    if doc.get(TEMPLATE_FLAG_KEY) is True:
        raise SegmentError(
            "自检证据仍是模板（template=true）：模板里的实测字段是占位符，未经验证不得用于 --live。"
            "请由脚本把现场实测读数写入并清掉 template 标记后再执行。"
        )
    entry = doc["segments"].get(PUPIL_GATE_SEGMENT_KEY)
    if isinstance(entry, dict):
        declared = str(entry.get("pupil_geometry_source", "")).strip()
        if declared:
            try:
                declared_path = Path(declared)
                if not declared_path.is_absolute():
                    declared_path = REPO_ROOT / declared
                resolved = declared_path.resolve()
            except OSError as exc:
                raise SegmentError(f"preflight 光瞳几何来源路径非法：{declared}：{exc}") from exc
            if resolved != GEOMETRY_JSON.resolve():
                raise SegmentError(
                    f"preflight 光瞳几何来源不是窗口③ 权威文件：{resolved} != {GEOMETRY_JSON.resolve()}"
                )
            if str(entry.get("pupil_geometry_sha256", "")).strip() != str(PUPIL_GEOMETRY["sha256"]):
                raise SegmentError("preflight 光瞳几何证据哈希与窗口③ 权威文件当前哈希不一致")
        for k in ("center_x", "center_y", "radius_x_px", "radius_y_px"):
            if k not in entry:
                raise SegmentError(f"preflight 门控段缺少两轴光瞳字段 {k}（不得只给单一 radius_px）")
    return doc


def check_segment_guards(
    seg_doc: dict[str, Any], preflight: dict[str, Any]
) -> dict[str, Any]:
    """逐段校验设备指纹、暗场、饱和、曝光与光瞳/面板门禁；任一失败即抛错。"""
    key = seg_doc["key"]
    entry = preflight["segments"].get(key)
    if not isinstance(entry, dict):
        raise SegmentError(f"自检证据缺少段 {key}")
    if entry.get("camera_sn") != CAMERA_SN:
        raise SegmentError(f"[{key}] 相机序列号与设备锚点不一致：{entry.get('camera_sn')}")
    # 2026-12-21 加严：只比「证据字段 vs 锚点」会放过一种错（2026-12-20 就是
    # readback==enum 已满足、锚点却是错的）。三项都写进证据且必须两两相等。
    for field in CAMERA_IDENTITY_FIELDS:
        if str(entry.get(field, "")).strip() != CAMERA_SN:
            raise SegmentError(
                f"[{key}] 相机身份三比对不一致：{field}={entry.get(field)!r} != "
                f"CAMERA_SN={CAMERA_SN!r}"
            )
    if entry.get("camera_ip") != CAMERA_IP:
        raise SegmentError(f"[{key}] 相机地址与设备锚点不一致：{entry.get('camera_ip')}")
    if entry.get("slm_open_ok") is not True:
        raise SegmentError(f"[{key}] SLM 自检未通过（含打开返回 -10002）")
    if entry.get("saturation_pixels") != 0:
        raise SegmentError(f"[{key}] 饱和像素非 0：{entry.get('saturation_pixels')}")
    dark_min = DARK_FRAME_MIN[key]
    dark = int(entry.get("dark_frame_count", 0))
    if dark < dark_min:
        raise SegmentError(f"[{key}] 同曝光暗场 {dark} 帧 < {dark_min} 帧")
    exposure = float(entry.get("exposure_ms", -1))
    if seg_doc.get("exposure_rule", "frozen") == "from_segment_flats":
        # 门控段：曝光由本段平场阶梯定档，只要求正数且本段自报的定档证据存在
        withheld = entry.get("exposure_from_flats")
        if exposure <= 0 or not isinstance(withheld, dict):
            raise SegmentError(
                f"[{key}] 缺少本段平场定档证据（exposure_from_flats）或曝光值非法：{exposure}"
            )
        if withheld.get("verdict") not in ("TARGET_WINDOW", "UTILITY_FALLBACK"):
            raise SegmentError(f"[{key}] 平场定档 verdict 不可用：{withheld.get('verdict')}")
        if float(withheld.get("selected_ms", -1)) != exposure:
            raise SegmentError(f"[{key}] 曝光 {exposure} ms 与平场定档选定值不一致")
    else:
        if exposure != float(seg_doc["exposure_ms"]) or exposure > EXPOSURE_LIMITS_MS[key]:
            raise SegmentError(f"[{key}] 曝光 {exposure} ms 与冻结值/上限不一致")
    if entry.get("panel_gate_ok") is not True:
        raise SegmentError(f"[{key}] 光瞳中心与面板门禁未通过")
    if key == PUPIL_GATE_SEGMENT_KEY:
        centre_x = entry.get("center_x")
        centre_y = entry.get("center_y")
        radius_x = entry.get("radius_x_px")
        radius_y = entry.get("radius_y_px")
        if any(v is None for v in (centre_x, centre_y, radius_x, radius_y)):
            raise SegmentError(
                f"[{key}] 缺少当日光瞳两轴证据：需要顶层 center_x/center_y/radius_x_px/radius_y_px"
            )
        d_cx = abs(float(centre_x) - PUPIL_SCAN_CENTRE_PANEL[0])
        d_cy = abs(float(centre_y) - PUPIL_SCAN_CENTRE_PANEL[1])
        d_rx = abs(float(radius_x) - PUPIL_RADIUS_X_PX)
        d_ry = abs(float(radius_y) - PUPIL_RADIUS_Y_PX)
        worst = max(d_cx, d_cy, d_rx, d_ry)
        if worst > 2.0:
            raise SegmentError(
                f"[{key}] 当日光瞳中心/两轴半径与窗口③ 实测偏差 > 2 px"
                f"（中心 Δ=({d_cx:.2f},{d_cy:.2f}) px，Rx Δ={d_rx:.2f}，Ry Δ={d_ry:.2f}）"
            )
        return {
            "segment": key,
            "guards_passed": True,
            "dark_frame_count": dark,
            "exposure_ms": exposure,
            "pupil_geometry_check": {
                "source": "window3_authority",
                "expect_centre_panel_px": list(PUPIL_SCAN_CENTRE_PANEL),
                "expect_radius_x_px": PUPIL_RADIUS_X_PX,
                "expect_radius_y_px": PUPIL_RADIUS_Y_PX,
                "observed_centre_panel_px": [float(centre_x), float(centre_y)],
                "observed_radius_x_px": float(radius_x),
                "observed_radius_y_px": float(radius_y),
                "max_abs_delta_px": round(worst, 3),
            },
        }
    return {"segment": key, "guards_passed": True, "dark_frame_count": dark}


# --------------------------------------------------------------------------- #
# 编排
# --------------------------------------------------------------------------- #


def record_wait(
    log_rows: list[dict[str, Any]],
    plan: dict[str, Any],
    out_root: Path,
    prev_end: float | None,
    next_start: float,
    reason: str,
) -> None:
    """记录段间等待：原因 + 实际时长；短于 SLM 打开间隔下限即中止。"""
    waited = next_start - prev_end if prev_end is not None else 0.0
    row = {
        "reason": reason,
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(next_start)),
        "elapsed_s": round(max(0.0, waited), 3),
        "min_required_s": float(plan.get("slm_open_spacing_min_s", SLM_OPEN_SPACING_MIN_S)),
    }
    log_rows.append(row)
    LOG.info("段间等待：{}（实际 {:.1f} s，下限 {:.1f} s）", reason, row["elapsed_s"], row["min_required_s"])
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "wait_log.json").write_text(
        json.dumps(log_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if prev_end is not None and waited < row["min_required_s"]:
        raise SegmentError(
            f"段间 SLM 打开间隔 {waited:.1f} s < {row['min_required_s']:.1f} s：不允许压缩，按失败即停"
        )


def run_live(plan: dict[str, Any], args: argparse.Namespace) -> int:
    """真实连续窗口：自检 → 取锁 → 逐段 → 释放。失败即停。"""
    out_root = REPO_ROOT / plan["out_root"]
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lock = None
    lock_acquired = False
    aborted = ""
    wait_rows: list[dict[str, Any]] = []
    prev_seg_end: float | None = None
    try:
        preflight = load_preflight(getattr(args, "preflight_json", None))
        (out_root / "preflight_pass.json").write_text(
            json.dumps(
                {"source": str(getattr(args, "preflight_json", "")), "preflight": preflight},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        lock = DeviceLock.default()
        if not lock.acquire(timeout=args.wait_until_idle):
            raise SegmentError(f"bench.lock 一直被占: {lock.holder()}")
        lock_acquired = True
        LOG.info("bench.lock 已获取，路径 {}", lock.path)
        if args.post_acquire_delay_s > 0:
            LOG.info("持锁空等 {:.0f} s", args.post_acquire_delay_s)
            time.sleep(args.post_acquire_delay_s)
        for seg_idx, seg_doc in enumerate(plan["segments"]):
            seg_dir = REPO_ROOT / seg_doc["out_dir"]
            guard_result = check_segment_guards(seg_doc, preflight)
            seg_dir.mkdir(parents=True, exist_ok=True)
            (seg_dir / "guards.json").write_text(
                json.dumps(guard_result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if seg_doc["manual_gate_before"]:
                checklist = seg_doc.get("gate_checklist") or []
                prompt = (
                    f"[{seg_doc['key']}] 操作员确认以下各项，确认后回车"
                    f"（超时即中止并释放设备）：\n  - "
                    + "\n  - ".join(checklist)
                    + "\n"
                )
                record_wait(
                    wait_rows,
                    plan,
                    out_root,
                    prev_seg_end,
                    time.time(),
                    f"人工门：段 {seg_idx + 1} {seg_doc['key']} 操作员确认（清单 {len(checklist)} 项）",
                )
                manual_gate(prompt, args.operator_timeout_s)
                gate_row = {
                    "segment": seg_doc["key"],
                    "operator_confirmed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "confirmed_items": list(checklist),
                }
                wait_rows[-1]["manual_gate"] = gate_row
                LOG.info(
                    "人工门已确认：{} @ {}（{} 项）",
                    gate_row["segment"],
                    gate_row["operator_confirmed_utc"],
                    len(checklist),
                )
                (out_root / "gate_log.json").write_text(
                    json.dumps(
                        [r["manual_gate"] for r in wait_rows if "manual_gate" in r],
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            run_subprocess(
                REPO_ROOT / seg_doc["script"],
                seg_doc["argv"],
                seg_dir / "capture.log",
                timeout_s=args.segment_timeout_s,
            )
            prev_seg_end = time.time()
    except (SegmentError, ManualGateTimeout, TimeoutError, subprocess.TimeoutExpired) as exc:
        aborted = str(exc)
        LOG.error("本轮中止：{}", exc)
    finally:
        released = False
        if lock_acquired:
            try:
                lock.release()
                released = True
            except Exception:  # 释放失败也必须落盘
                LOG.exception("bench.lock 释放失败")
        (out_root / "device_release.json").write_text(
            json.dumps(
                {
                    "lock_path": str(lock.path) if lock is not None else "",
                    "lock_released": released,
                    "aborted": aborted,
                    "wait_rows": wait_rows,
                    "released_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return 1 if aborted else 0


def build_preflight_template() -> dict[str, Any]:
    """生成自检证据模板：几何按窗口③ 权威文件预填，实测字段一律占位。

    模板不是可用证据。现场只许用脚本把实测读数写进去（生成方式由脚本完成，
    不允许手改数值），写完后由脚本清掉 ``template`` 标记，``--live`` 才接受。
    """
    geometry_block = {
        "center_x": PUPIL_SCAN_CENTRE_PANEL[0],
        "center_y": PUPIL_SCAN_CENTRE_PANEL[1],
        "radius_x_px": PUPIL_RADIUS_X_PX,
        "radius_y_px": PUPIL_RADIUS_Y_PX,
        "pupil_geometry_source": _repo_display(GEOMETRY_JSON),
        "pupil_geometry_sha256": PUPIL_GEOMETRY["sha256"],
    }
    segments: dict[str, Any] = {}
    for key in list(EXPOSURE_LIMITS_MS) + [PUPIL_GATE_SEGMENT_KEY]:
        segments[key] = {
            "camera_sn": CAMERA_SN,
            # 现场脚本须把枚举 SN 与设备回读 SN 分别写入，两者与 camera_sn 锚点相等；
            # 只回填 camera_sn 一项的证据会被 check_segment_guards 拒绝。
            "camera_enum_sn": TEMPLATE_PLACEHOLDER,
            "camera_readback_sn": TEMPLATE_PLACEHOLDER,
            "camera_ip": CAMERA_IP,
            "slm_open_ok": TEMPLATE_PLACEHOLDER,
            "slm_open_readback": TEMPLATE_PLACEHOLDER,
            "saturation_pixels": TEMPLATE_PLACEHOLDER,
            "dark_frame_count": TEMPLATE_PLACEHOLDER,
            "exposure_ms": TEMPLATE_PLACEHOLDER,
            "exposure_ms_readback": TEMPLATE_PLACEHOLDER,
            "panel_gate_ok": TEMPLATE_PLACEHOLDER,
            "reference_centroid_drift_px": TEMPLATE_PLACEHOLDER,
            "dark_frame_count_min": DARK_FRAME_MIN[key],
        }
        if key == PUPIL_GATE_SEGMENT_KEY:
            segments[key].update(geometry_block)
            segments[key].update(
                {
                    "exposure_from_flats": {
                        "verdict": TEMPLATE_PLACEHOLDER,
                        "selected_ms": TEMPLATE_PLACEHOLDER,
                    },
                    "exposure_flats_json": "<本段平场阶梯读数文件，写入时由脚本填入>",
                }
            )
    return {
        TEMPLATE_FLAG_KEY: True,
        "notice": (
            "这是自检证据模板，不是可用证据：所有现场实测字段仍是占位符，"
            "未经验证不得直接用于 --live。现场由脚本把实测读数写入后清掉 template 标记，"
            "人工不得手改数值。"
        ),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "geometry_authority": {
            "path": _repo_display(GEOMETRY_JSON),
            "sha256": PUPIL_GEOMETRY["sha256"],
            "radius_source": PUPIL_GEOMETRY["radius_source"],
        },
        "devices": {
            "camera_sn": CAMERA_SN,
            "camera_ip": CAMERA_IP,
            "camera_type": CAMERA_TYPE,
            "camera_id": CAMERA_ID,
            "slm_number": SLM_NUMBER,
            "wavelength_nm": WAVELENGTH_NM,
            "panel_shape": list(PANEL_SHAPE),
            "saturation_threshold": SATURATION_THRESHOLD,
        },
        "template_measured_fields": list(TEMPLATE_MEASURED_FIELDS),
        "segments": segments,
    }


# --------------------------------------------------------------------------- #
# 离线自检：段 2 曝光定档预演 + 现场一键自检（都不打开设备、不取锁）
# --------------------------------------------------------------------------- #

#: 窗口③ 权威几何文件的记录哈希。
#: 出处：``report/shape_trials/pupil_geom_rotation_20261216/README.md`` 产物表。
EXPECTED_GEOMETRY_SHA256: str = "96f1997817cb50753c90ba18d98c53cdf7af23b88d7d5eefb009b4f64b27941b"

#: 合成阶梯输入必须带的标记键；真实读数文件没有这个键，故不能被当成模拟输入误用。
SIM_INPUT_FLAG: str = "sim"

#: 合成阶梯场景（全部标注 ``sim=true``）：数值人为构造，不是现场读数，不得喂给 ``--live``。
SIM_EXPOSURE_SCENARIOS: dict[str, dict[str, Any]] = {
    "all_saturated": {
        "description": "阶梯每一档都饱和：没有可用档，只能回退并标 UTILITY_FALLBACK，须重排阶梯",
        "flat_peaks": {0.05: 4095, 0.1: 4095, 0.2: 4095, 0.5: 4095, 1.0: 4095},
        "flat_saturation_pixels": {0.05: 1900, 0.1: 2600, 0.2: 3400, 0.5: 3900, 1.0: 4200},
        "expect_verdict": "UTILITY_FALLBACK",
        "expect_selected_ms": 0.05,
        "expect_usable_steps": 0,
    },
    "no_saturation": {
        "description": "阶梯没有任何一档饱和：判定必须拒绝定档，要求先把阶梯抬到出现饱和",
        "flat_peaks": {0.05: 400, 0.1: 600, 0.2: 800, 0.5: 900, 1.0: 950},
        "flat_saturation_pixels": {0.05: 0, 0.1: 0, 0.2: 0, 0.5: 0, 1.0: 0},
        "expect_error": "无任何非零饱和",
    },
    "single_step_boundary": {
        "description": "只有最后一档饱和：选中目标窗口内的最低未饱和档，饱和=0 硬约束被强制",
        "flat_peaks": {0.05: 600, 0.1: 900, 0.2: 1300, 0.5: 2600, 1.0: 4095},
        "flat_saturation_pixels": {0.05: 0, 0.1: 0, 0.2: 0, 0.5: 0, 1.0: 1200},
        "expect_verdict": "TARGET_WINDOW",
        "expect_selected_ms": 0.2,
        "expect_usable_steps": 2,
        "expect_selected_saturation": 0,
    },
    "missing_flats": {
        "description": "阶梯读数缺档：必须报缺档，不得猜一个曝光值顶替",
        "flat_peaks": {0.05: 600, 0.1: 900},
        "flat_saturation_pixels": {0.05: 0, 0.1: 0},
        "expect_error": "缺少阶梯档位读数",
    },
}

#: 现场专属项：离线自检不覆盖，必须人到台架产生（列出来是为了让操作员知道缺口在哪）。
ONSITE_ONLY_ITEMS: tuple[tuple[str, str], ...] = (
    ("g1_record_date", "optical_path_record.json 的 date 必须等于采集当日（离线只能核对模板）"),
    ("g2_pupil_remeasure", "当日光瞳中心与两轴半径重测，偏差 ≤ 2 px"),
    ("g3_dark_frames", "同曝光暗场 ≥ 20 帧"),
    ("g4_reference_drift", "参考质心漂移 ≤ 1.0 px"),
    ("g5_per_shape_flats", "每形状采集前后各 1 帧参考平场"),
    ("exposure_ladder_readings", "段 2 平场阶梯真实读数（饱和=0 硬约束）"),
    ("device_readback", "相机序列号/地址与 SLM 打开读回"),
    ("saturation_pixels", "各段饱和像素 = 0"),
)


def _load_pupil_gate_module() -> Any:
    """离线加载段 2 脚本，复用其冻结定档实现（只调用，不复制判定逻辑）。

    段脚本的几何路径是仓库相对路径，故加载期间临时切到仓库根；加载完成后立刻切回。
    本函数不打开任何设备。
    """
    module_name = "pupil_gate_capture_20261211_offline"
    if module_name in sys.modules:
        return sys.modules[module_name]
    previous = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PUPIL_GATE)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载段 2 脚本：{SCRIPT_PUPIL_GATE}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    finally:
        os.chdir(previous)
    return module


def _scenario_check(label: str, expected: Any, actual: Any) -> dict[str, Any]:
    return {"check": label, "expected": expected, "actual": actual, "ok": expected == actual}


def _sim_scenario_row(module: Any, name: str, spec: dict[str, Any]) -> dict[str, Any]:
    """跑一个合成场景，逐条断言冻结定档实现的行为。"""
    peaks = {float(k): int(v) for k, v in spec["flat_peaks"].items()}
    sats = {float(k): int(v) for k, v in spec["flat_saturation_pixels"].items()}
    unsaturated = [e for e in peaks if sats.get(e, 0) == 0]
    checks: list[dict[str, Any]] = []
    selection: dict[str, Any] | None = None
    error = ""
    try:
        selection = module.select_exposure_from_flats(peaks, sats)
    except ValueError as exc:  # 冻结实现用 ValueError 报「不可定档」
        error = str(exc)
    if "expect_error" in spec:
        checks.append(_scenario_check("raises_expected_error", True, bool(error)))
        checks.append(_scenario_check("error_mentions", True, spec["expect_error"] in error))
    else:
        checks.append(_scenario_check("selection_returned", True, selection is not None))
        if selection is not None:
            readings = selection["flat_readings"]
            usable = [r for r in readings if r["usable"]]
            checks.append(_scenario_check("verdict", spec["expect_verdict"], selection["verdict"]))
            checks.append(
                _scenario_check("selected_ms", spec["expect_selected_ms"], selection["selected_ms"])
            )
            checks.append(
                _scenario_check("usable_steps", spec["expect_usable_steps"], len(usable))
            )
            if "expect_selected_saturation" in spec:
                chosen = next(
                    r for r in readings if r["exposure_ms"] == selection["selected_ms"]
                )
                checks.append(
                    _scenario_check(
                        "selected_saturation_pixels",
                        spec["expect_selected_saturation"],
                        chosen["saturation_pixels"],
                    )
                )
                checks.append(
                    _scenario_check(
                        "saturation_zero_enforced", True, chosen["saturation_pixels"] == 0
                    )
                )
    return {
        "scenario": name,
        "sim": True,
        "description": spec["description"],
        "ladder_input": [
            {"exposure_ms": e, "flat_peak": peaks[e], "saturation_pixels": sats[e]}
            for e in sorted(peaks)
        ],
        "highest_unsaturated_ms": max(unsaturated) if unsaturated else None,
        "selected_ms": selection["selected_ms"] if selection else None,
        "verdict": selection["verdict"] if selection else None,
        "error": error,
        "checks": checks,
        "ok": all(c["ok"] for c in checks),
    }


def _sim_row_from_file(path: Path) -> dict[str, Any]:
    """读一份显式标注 ``sim=true`` 的合成阶梯文件，只回显定档结果，不做期望断言。"""
    if not path.exists():
        raise FileNotFoundError(f"合成阶梯输入不存在：{path}")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or payload.get(SIM_INPUT_FLAG) is not True:
        raise ValueError(
            f"合成阶梯输入必须自带 \"{SIM_INPUT_FLAG}\": true 标记，避免把现场读数误当模拟输入：{path}"
        )
    module = _load_pupil_gate_module()
    peaks = {float(e): int(p) for e, p in payload["flat_peaks"].items()}
    sats = {float(e): int(s) for e, s in payload["flat_saturation_pixels"].items()}
    unsaturated = [e for e in peaks if sats.get(e, 0) == 0]
    selection: dict[str, Any] | None = None
    error = ""
    try:
        selection = module.select_exposure_from_flats(peaks, sats)
    except ValueError as exc:
        error = str(exc)
    return {
        "scenario": f"provided:{path.name}",
        "sim": True,
        "description": "调用方提供的合成阶梯（无期望值，只回显冻结实现的定档结果）",
        "ladder_input": [
            {"exposure_ms": e, "flat_peak": peaks[e], "saturation_pixels": sats[e]}
            for e in sorted(peaks)
        ],
        "highest_unsaturated_ms": max(unsaturated) if unsaturated else None,
        "selected_ms": selection["selected_ms"] if selection else None,
        "verdict": selection["verdict"] if selection else None,
        "error": error,
        "checks": [],
        "ok": selection is not None or bool(error),
    }


def simulate_exposure_ladder(
    scenarios: list[str] | None = None, sim_input: Path | None = None
) -> dict[str, Any]:
    """无相机条件下把段 2 曝光定档判定跑一遍（合成输入，``sim=true``）。

    只调用段 2 脚本的冻结实现 ``select_exposure_from_flats``，不改动、不复制判定逻辑；
    产物带 ``sim=true`` / ``live_input=false``，且拒绝写成 ``--live`` 读取的默认文件名。
    """
    module = _load_pupil_gate_module()
    names = scenarios or list(SIM_EXPOSURE_SCENARIOS)
    unknown = [n for n in names if n not in SIM_EXPOSURE_SCENARIOS]
    if unknown:
        raise ValueError(
            f"未知合成场景 {unknown}；可用场景：{list(SIM_EXPOSURE_SCENARIOS)}"
        )
    rows = [_sim_scenario_row(module, name, SIM_EXPOSURE_SCENARIOS[name]) for name in names]
    if sim_input is not None:
        rows.append(_sim_row_from_file(sim_input))
    return {
        "sim": True,
        "live_input": False,
        "notice": (
            "合成输入自检：不是现场读数，不得作为 --live 的 exposure_flats_json，"
            "也不得写进任何会被 --live 读取的路径。"
        ),
        "rule_source": (
            "scripts/slm/pupil_gate_capture_20261211.py:select_exposure_from_flats（冻结实现，"
            "本自检只调用不复制）"
        ),
        "ladder_ms": [float(e) for e in module.EXPOSURE_LADDER_MS],
        "target_window_counts": [
            int(module.EXPOSURE_TARGET_MIN_COUNTS),
            int(module.EXPOSURE_TARGET_MAX_COUNTS),
        ],
        "selection_rule_note": (
            "冻结规则是「饱和=0 且在目标窗口内的最低档」，不是「第一个饱和之前的最后一档」；"
            "单峰单调阶梯上两者不同（前者更低、更远离饱和边界），本自检按冻结规则断言，"
            "highest_unsaturated_ms 只作对照。"
        ),
        "scenarios": rows,
        "ok": all(row["ok"] for row in rows),
    }


def write_offline_artifact(path: Path, payload: dict[str, Any]) -> None:
    """写离线自检产物；拒绝写成 ``--live`` 读取的默认平场文件名。"""
    if path.name == "exposure_flats_q6.json":
        raise ValueError(
            "离线自检产物不得写成 --live 读取的默认文件名 exposure_flats_q6.json"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _placeholder_paths(node: Any, prefix: str = "") -> list[str]:
    """递归找出仍是模板占位符的字段路径。"""
    hits: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            hits.extend(_placeholder_paths(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            hits.extend(_placeholder_paths(value, f"{prefix}[{idx}]"))
    elif node == TEMPLATE_PLACEHOLDER:
        hits.append(prefix or "<root>")
    return hits


def run_onsite_check(preflight_json: Path | None = None) -> dict[str, Any]:
    """现场一键自检（离线部分）：只读文件、不打开设备、不取锁。

    覆盖四块盘 SHA、几何来源文件哈希、自检证据是否仍是模板、excluded 清单、段间间隔设置；
    相机读回、暗场、漂移、平场读数等现场专属项单独列出，不在离线自检范围内。
    """
    items: list[dict[str, Any]] = []

    def add(name: str, ok: bool | None, detail: str, requirement: str) -> None:
        items.append(
            {"item": name, "scope": "offline", "ok": ok, "detail": detail, "requirement": requirement}
        )

    plate_rows = verify_zero_order_plates()
    add(
        "zero_order_plates",
        all(r["ok"] for r in plate_rows),
        "；".join(
            f"{r['plate']}={PLATE_VERIFICATION_LABELS.get(r['verification'], r['verification'])}"
            f"({r['actual_sha256'][:12] or 'MISSING'})"
            for r in plate_rows
        ),
        "四块冻结相位盘的灰度码字节与冻结 SHA-256 一致（缺失时按冻结量化从源盘重算比对）",
    )

    geometry_exists = GEOMETRY_JSON.exists()
    geometry_sha = _file_sha256(GEOMETRY_JSON) if geometry_exists else ""
    add(
        "geometry_source_sha256",
        geometry_exists and geometry_sha == EXPECTED_GEOMETRY_SHA256,
        f"实际={(geometry_sha[:12] or 'MISSING')} 期望={EXPECTED_GEOMETRY_SHA256[:12]}",
        "窗口③ 权威几何文件哈希与记录一致",
    )
    geometry_ok = True
    geometry_detail = ""
    try:
        geometry = load_pupil_geometry()
        geometry_detail = (
            f"centre=({geometry['centre_panel_px'][0]}, {geometry['centre_panel_px'][1]}) "
            f"Rx={geometry['radius_x_px']} Ry={geometry['radius_y_px']}"
        )
        geometry_ok = (
            float(geometry["radius_x_px"]) > 0
            and float(geometry["radius_y_px"]) > 0
            and len(geometry["centre_panel_px"]) == 2
        )
    except PupilGeometryError as exc:
        geometry_ok = False
        geometry_detail = str(exc)
    add("geometry_structure", geometry_ok, geometry_detail, "中心与两轴半径四键齐全且为正")

    if preflight_json is None:
        add(
            "preflight_evidence",
            None,
            "未给 --preflight-json：现场生成后重跑本检查",
            "自检证据不得仍是模板、不得残留占位符",
        )
    else:
        try:
            doc = json.loads(preflight_json.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            add("preflight_evidence", False, f"无法读取：{exc}", "自检证据可解析")
        else:
            is_template = doc.get(TEMPLATE_FLAG_KEY) is True if isinstance(doc, dict) else False
            placeholders = _placeholder_paths(doc)
            add(
                "preflight_evidence",
                isinstance(doc, dict) and not is_template and not placeholders,
                f"template={is_template} 占位符字段={len(placeholders)}"
                + (f" 例：{placeholders[:3]}" if placeholders else ""),
                "自检证据不得仍是模板、不得残留占位符",
            )

    module = _load_pupil_gate_module()
    shapes = tuple(module.SHAPES)
    excluded_shapes = dict(module.EXCLUDED_SHAPES)
    excluded_ok = (
        EXCLUDED_SEGMENT_RECORD["state"] == "excluded"
        and set(shapes) == {"star", "cross"}
        and "annular" in excluded_shapes
        and bool(str(excluded_shapes["annular"]).strip())
    )
    add(
        "excluded_list",
        excluded_ok,
        f"本轮剔除={EXCLUDED_SEGMENT_RECORD['segment']}；执行形状={list(shapes)}；"
        f"登记排除={sorted(excluded_shapes)}",
        "段 1 登记 excluded 且带原因；annular 登记排除且带原因；执行形状为 star/cross",
    )

    defaults = parse_args([])
    spacing_ok = (
        SLM_OPEN_SPACING_MIN_S >= 200.0
        and float(defaults.wait_until_idle) >= 60.0
        and float(defaults.post_acquire_delay_s) >= 0.0
        and float(defaults.segment_timeout_s) > 0.0
    )
    add(
        "segment_spacing",
        spacing_ok,
        f"SLM 打开间隔下限={SLM_OPEN_SPACING_MIN_S}s；等待上限={defaults.wait_until_idle}s；"
        f"段后延迟={defaults.post_acquire_delay_s}s；段超时={defaults.segment_timeout_s}s",
        "SLM 打开间隔下限 ≥ 200 s，等待上限 ≥ 60 s，段后延迟 ≥ 0，段超时 > 0",
    )

    offline_failed = [i["item"] for i in items if i["ok"] is False]
    return {
        "scope": "offline",
        "devices_opened": False,
        "bench_lock_taken": False,
        "items": items,
        "onsite_only": [{"item": k, "requirement": v} for k, v in ONSITE_ONLY_ITEMS],
        "failed": offline_failed,
        "ok": not offline_failed,
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true", help="打开设备执行采集（默认只预演）")
    p.add_argument("--dry-run", action="store_true", help="显式预演；与 --live 同时给出时按预演执行")
    p.add_argument("--out-root", type=Path, default=None, help="本轮输出根目录（默认新建时间戳目录）")
    p.add_argument("--wait-until-idle", type=float, default=900.0)
    p.add_argument("--post-acquire-delay-s", type=float, default=0.0)
    p.add_argument("--operator-timeout-s", type=float, default=600.0, help="人工门等待超时")
    p.add_argument("--segment-timeout-s", type=float, default=6 * 3600.0)
    p.add_argument("--preflight-json", type=Path, default=None, help="设备自检证据（--live 必需）")
    p.add_argument(
        "--optical-path-record",
        type=Path,
        default=None,
        metavar="PATH",
        help="当日光路标定六步记录 optical_path_record.json（段 2 G1 证据；--live 必需）",
    )
    p.add_argument(
        "--pupil-remeasure-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="当日光瞳重测 JSON（段 2 G2 证据，顶层 center_x/center_y/radius_x_px/radius_y_px；"
        "缺省从 preflight 的权威几何来源自动派生，不手抄）",
    )
    p.add_argument(
        "--reference-drift-px",
        type=float,
        default=None,
        metavar="PX",
        help="参考质心漂移 px（段 2 G4 证据；--live 必需）",
    )
    p.add_argument(
        "--exposure-flats-json",
        type=Path,
        default=None,
        help="光瞳门控段本段平场阶梯读数 JSON（默认 <out-root>/exposure_flats_q6.json）",
    )
    p.add_argument(
        "--exposure-fallback-ms",
        default="0.2",
        help="门控段无平场读数时的回退曝光（ms）；真实采集必须给读数，回退值会记 UNRESOLVED",
    )
    p.add_argument(
        "--emit-preflight-template",
        type=Path,
        default=None,
        metavar="PATH",
        help="只写自检证据模板（几何按窗口③ 预填、实测字段占位、template=true），不预演也不打开设备",
    )
    p.add_argument(
        "--onsite-check",
        action="store_true",
        help="现场一键自检（离线部分）：四块盘 SHA、几何来源哈希、模板是否被误填、excluded 清单、段间间隔",
    )
    p.add_argument(
        "--onsite-check-out",
        type=Path,
        default=None,
        metavar="PATH",
        help="把 --onsite-check 结果写成 JSON（不写则只打印）",
    )
    p.add_argument(
        "--simulate-exposure-ladder",
        action="store_true",
        help="离线跑段 2 曝光定档判定（合成阶梯，sim=true；不打开设备）",
    )
    p.add_argument(
        "--sim-scenario",
        action="append",
        default=None,
        choices=sorted(SIM_EXPOSURE_SCENARIOS),
        help="只跑指定合成场景（可重复；默认四个场景全跑）",
    )
    p.add_argument(
        "--sim-exposure-flats",
        type=Path,
        default=None,
        metavar="PATH",
        help="显式合成阶梯文件（必须自带 \"sim\": true），只回显定档结果",
    )
    p.add_argument(
        "--sim-out",
        type=Path,
        default=None,
        metavar="PATH",
        help="把合成自检结果写成 JSON（拒绝写成 exposure_flats_q6.json）",
    )
    return p.parse_args(argv)


#: 模板文件里现场实测字段的占位值；出现该值即说明仍是模板。
TEMPLATE_PLACEHOLDER: str = "__FILL_ME__"
#: 模板文件必须带的标记键；``--live`` 见到 ``true`` 直接拒绝。
TEMPLATE_FLAG_KEY: str = "template"
#: 模板里每段「必须现场实测后填写」的字段（几何与设备锚点不在此列）。
TEMPLATE_MEASURED_FIELDS: tuple[str, ...] = (
    "dark_frame_count",
    "saturation_pixels",
    "slm_open_readback",
    "panel_gate_ok",
    "reference_centroid_drift_px",
    "exposure_ms_readback",
)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    if args.emit_preflight_template is not None:
        template = build_preflight_template()
        out = args.emit_preflight_template
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
        LOG.warning("已写自检证据模板：{}（template=true，完成实测后由脚本写入并经校验才可用于 --live）", out)
        print(json.dumps({"template_path": str(out), "template": True}, ensure_ascii=False))
        return 0
    if args.onsite_check or args.simulate_exposure_ladder:
        # 两个离线自检模式都不打开设备、不取锁；与 --live 同时给出即拒绝。
        if args.live:
            raise SystemExit("--onsite-check / --simulate-exposure-ladder 是离线自检，不得与 --live 同时给出")
        if args.onsite_check:
            report = run_onsite_check(args.preflight_json)
            if args.onsite_check_out is not None:
                write_offline_artifact(args.onsite_check_out, report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["ok"] else 1
        sim = simulate_exposure_ladder(args.sim_scenario, args.sim_exposure_flats)
        if args.sim_out is not None:
            write_offline_artifact(args.sim_out, sim)
        print(json.dumps(sim, ensure_ascii=False, indent=2))
        return 0 if sim["ok"] else 1
    if args.dry_run:
        args.live = False
    if args.out_root is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        args.out_root = REPO_ROOT / "data/debug/merged_segments_capture" / stamp
    if args.live:
        # 门控段当日证据 fail-fast：缺任一就不写计划、不取锁、不烧段 1。
        if args.optical_path_record is None or not args.optical_path_record.exists():
            raise SystemExit(
                "缺少当日光路标定记录（--optical-path-record，G1 证据）：对应用户确认后填写路径。"
            )
        if args.reference_drift_px is None:
            raise SystemExit(
                "缺少参考质心漂移（--reference-drift-px，G4 证据）：对应用户确认后填写 px 值。"
            )
        if args.pupil_remeasure_json is None and not (
            args.out_root / "pupil_remeasure.json"
        ).exists():
            raise SystemExit(
                "缺少当日光瞳重测证据（G2）：请给 --pupil-remeasure-json <当日四键文件>，"
                "或把当日真测写为 <out-root>/pupil_remeasure.json；"
                "真实窗口不会静默使用窗口③ 派生值。"
            )
    plan = build_plan(
        live=args.live,
        out_root=args.out_root,
        exposure_flats_json=args.exposure_flats_json,
        exposure_fallback_ms=str(args.exposure_fallback_ms),
        optical_path_record=args.optical_path_record,
        pupil_remeasure_json=args.pupil_remeasure_json,
        reference_drift_px=args.reference_drift_px,
    )
    (args.out_root).mkdir(parents=True, exist_ok=True)
    (args.out_root / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not plan["zero_order_plates_ok"]:
        LOG.warning("段 2 冻结相位盘校验未全部通过：{}", plan["zero_order_plates"])
    if not args.live:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    return run_live(plan, args)


if __name__ == "__main__":
    raise SystemExit(main())
