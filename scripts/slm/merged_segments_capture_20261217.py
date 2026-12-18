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
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import loguru

from ao_shaping.tools.kernels.device_mutex import DeviceLock

REPO_ROOT = Path(__file__).resolve().parents[2]
SELF_PATH = Path(__file__).resolve()
LOG = loguru.logger.bind()

#: 设备身份锚点（冻结，采集时逐一校验）
CAMERA_SN: str = "73500126"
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

#: 段 2 冻结相位盘与 SHA-256（取自 ``zero_order_suppression_same_exposure_pair_20261215.md`` §1.3）
ZERO_ORDER_PLATES: dict[str, dict[str, str]] = {
    "star_net_tto": {
        "path": "data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/star/net_tto_gray993.npy",
        "sha256": "5d05f17af00f064e74a2f9b62891168e8f03805bcf9db2b0466645757076b2bb",
    },
    "cross_net_tto": {
        "path": "data/debug/target_phase_net_machine_20261214/comparison_v4/network_plates_v4/cross/net_tto_gray993.npy",
        "sha256": "80de947485d7357c39c0a2de933ed08a199e711a67862cb6a50fab4b25c8b799",
    },
    "star_transfer": {
        "path": "data/debug/target_phase_tool_20261211/phases/star_transfer_gray993.npy",
        "sha256": "2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085",
    },
    "cross_transfer": {
        "path": "data/debug/target_phase_tool_20261211/phases/cross_transfer_gray993.npy",
        "sha256": "25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526",
    },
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


def verify_zero_order_plates() -> list[dict[str, Any]]:
    """校验段 2 四块冻结相位盘存在且 SHA-256 与预注册一致。"""
    rows: list[dict[str, Any]] = []
    for key, spec in ZERO_ORDER_PLATES.items():
        path = REPO_ROOT / spec["path"]
        rows.append(
            {
                "plate": key,
                "path": spec["path"],
                "expected_sha256": spec["sha256"],
                "actual_sha256": _file_sha256(path) if path.exists() else "",
                "exists": path.exists(),
                "ok": path.exists() and _file_sha256(path) == spec["sha256"],
            }
        )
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


def _pupil_gate_argv(out_dir: Path, exposure_flats_json: Path, exposure_fallback_ms: float) -> list[str]:
    """段 3 用本段平场阶梯定档曝光；``--exposure-ms`` 只是无读数时的回退值。"""
    return [
        "--out", str(out_dir),
        "--live",
        "--slm-number", str(SLM_NUMBER),
        "--slm-wavelength", str(WAVELENGTH_NM),
        "--cam-id", str(CAMERA_ID),
        "--cam-type", CAMERA_TYPE,
        "--exposure-ms", f"{exposure_fallback_ms}",
        "--exposure-flats-json", str(exposure_flats_json),
        "--wait-until-idle", "900",
        "--pupil-remeasure-json", str(GEOMETRY_JSON),
        "--dark-frame-count", "20",
    ]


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
        prereg="docs/dev/plans/zero_order_suppression_same_exposure_pair_20261215.md",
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
        prereg="docs/dev/plans/pupil_gate_capture_runbook_20261211.md",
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
        prereg="docs/dev/plans/issue247_tilt_defocus_recapture_prereg_20261217.md",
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


def build_plan(
    live: bool,
    out_root: Path,
    exposure_flats_json: Path | None = None,
    exposure_fallback_ms: str = "0.2",
) -> dict[str, Any]:
    """构造本轮采集计划（dry-run 与 live 共用同一份结构）。"""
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
            argv = _pupil_gate_argv(seg_dir, flats, float(exposure_fallback_ms))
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
    if args.dry_run:
        args.live = False
    if args.out_root is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        args.out_root = REPO_ROOT / "data/debug/merged_segments_capture" / stamp
    plan = build_plan(
        live=args.live,
        out_root=args.out_root,
        exposure_flats_json=args.exposure_flats_json,
        exposure_fallback_ms=str(args.exposure_fallback_ms),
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
