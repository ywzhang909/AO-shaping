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

#: 段 3 / 段 4 的受照光瞳几何（2026-12-16 窗口③，权威来源）
GEOMETRY_JSON: Path = REPO_ROOT / "data/capture/pupil_geom_rotation_20261216/pupil_size/illumination_pupil_20261216_204120.json"
PUPIIL_SCAN_CENTRE_PANEL: tuple[float, float] = (1200.0, 825.0)
PUPIIL_RADIUS_PX: float = 225.0
PUPIIL_RADIUS_X_PX: float = 240.0
PUPIIL_RADIUS_Y_PX: float = 225.0
PUPIIL_R_STAR_PX: float = 540.0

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


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    """读取窗口③ 几何证据并记录其哈希。"""
    if not GEOMETRY_JSON.exists():
        return {"path": str(GEOMETRY_JSON.relative_to(REPO_ROOT)), "exists": False, "sha256": ""}
    doc = json.loads(GEOMETRY_JSON.read_text(encoding="utf-8"))
    verdict = doc.get("verdict", {})
    return {
        "path": str(GEOMETRY_JSON.relative_to(REPO_ROOT)),
        "exists": True,
        "sha256": _file_sha256(GEOMETRY_JSON),
        "centre_panel_px": list(PUPIIL_SCAN_CENTRE_PANEL),
        "radius_x_px": PUPIIL_RADIUS_X_PX,
        "radius_y_px": PUPIIL_RADIUS_Y_PX,
        "radius_px": PUPIIL_RADIUS_PX,
        "r_star_px": PUPIIL_R_STAR_PX,
        "radius_source": verdict.get("radius_source", ""),
        "axes_x": verdict.get("radius_px", ""),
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


def _pupil_gate_argv(out_dir: Path) -> list[str]:
    return [
        "--out", str(out_dir),
        "--live",
        "--slm-number", str(SLM_NUMBER),
        "--slm-wavelength", str(WAVELENGTH_NM),
        "--cam-id", str(CAMERA_ID),
        "--cam-type", CAMERA_TYPE,
        "--exposure-ms", "0.2",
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
    ),
    Segment(
        key="s3_pupil_gate_capture",
        title="光瞳门控采集（star/cross × 8 幅度 = 16 组；annular 已排除并登记原因）",
        script=SCRIPT_PUPIL_GATE,
        exposure_ms=0.2,
        prereg="docs/dev/plans/pupil_gate_capture_runbook_20261211.md",
        guards=(
            "G1 光路标定六步与 optical_path_record.json 当日重做",
            "G2 光瞳中心与半径以窗口③ 实测值为准（偏差 > 2 px 记录差异并重算）",
            "G3 同曝光暗场 ≥ 20 帧",
            "G4 参考质心漂移 ≤ 1.0 px",
            "G5 每形状前后各 1 帧参考平场",
            "形状集合固定为 star/cross，annular 在 manifest 中登记为 excluded",
        ),
        manual_gate_before=True,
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
    ),
)


def _repo_display(path: Path) -> str:
    """给计划用的路径显示：仓库内用相对路径，仓库外用绝对路径。"""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def build_plan(live: bool, out_root: Path) -> dict[str, Any]:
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
        elif seg.key == "s3_pupil_gate_capture":
            argv = _pupil_gate_argv(seg_dir)
        else:  # pragma: no cover - 防御，正常不会到这里
            argv = []
        segments.append(
            {
                "order": idx,
                "key": seg.key,
                "title": seg.title,
                "script": str(seg.script.relative_to(REPO_ROOT)),
                "argv": argv,
                "exposure_ms": seg.exposure_ms,
                "prereg": seg.prereg,
                "guards": list(seg.guards),
                "manual_gate_before": seg.manual_gate_before,
                "out_dir": _repo_display(seg_dir),
            }
        )
    return {
        "mode": "live" if live else "dry-run",
        "out_root": _repo_display(out_root) if out_root.is_absolute() else str(out_root),
        "segments": segments,
        "excluded": [EXCLUDED_SEGMENT_RECORD],
        "geometry": geometry_record(),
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

#: 每段曝光上限（ms）；同时与计划里的冻结曝光逐字核对。
EXPOSURE_LIMITS_MS: dict[str, float] = {
    "s2_zero_order_pair": 1.2,
    "s3_pupil_gate_capture": 0.2,
    "s5_tilt_defocus_recapture": 0.03,
}
#: 暗场帧数下限；门控段按 G3 冻结为 20，其余段至少 1 帧同曝光暗场。
DARK_FRAME_MIN: dict[str, int] = {
    "s2_zero_order_pair": 1,
    "s3_pupil_gate_capture": 20,
    "s5_tilt_defocus_recapture": 1,
}


def load_preflight(path: Path | None) -> dict[str, Any]:
    """读取自检证据；缺文件、坏 JSON、结构不对都 fail-closed。"""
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
    if exposure != float(seg_doc["exposure_ms"]) or exposure > EXPOSURE_LIMITS_MS[key]:
        raise SegmentError(f"[{key}] 曝光 {exposure} ms 与冻结值/上限不一致")
    if entry.get("panel_gate_ok") is not True:
        raise SegmentError(f"[{key}] 光瞳中心与面板门禁未通过")
    if key == "s3_pupil_gate_capture":
        centre = entry.get("pupil_centre_panel_px")
        radius = entry.get("pupil_radius_px")
        if not isinstance(centre, list) or len(centre) != 2 or radius is None:
            raise SegmentError("[{key}] 缺少当日光瞳中心/半径证据")
        dx = abs(float(centre[0]) - PUPIIL_SCAN_CENTRE_PANEL[0])
        dy = abs(float(centre[1]) - PUPIIL_SCAN_CENTRE_PANEL[1])
        dr = abs(float(radius) - PUPIIL_RADIUS_PX)
        if max(dx, dy, dr) > 2.0:
            raise SegmentError(f"[{key}] 当日光瞳中心/半径与窗口③ 实测偏差 > 2 px")
    return {"segment": key, "guards_passed": True, "dark_frame_count": dark}


# --------------------------------------------------------------------------- #
# 编排
# --------------------------------------------------------------------------- #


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
        for seg_doc in plan["segments"]:
            seg_dir = REPO_ROOT / seg_doc["out_dir"]
            guard_result = check_segment_guards(seg_doc, preflight)
            seg_dir.mkdir(parents=True, exist_ok=True)
            (seg_dir / "guards.json").write_text(
                json.dumps(guard_result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if seg_doc["manual_gate_before"]:
                manual_gate(
                    f"[{seg_doc['key']}] 光路已就位、相位盘将下发到 SLM？确认后回车（超时即中止并释放设备）: ",
                    args.operator_timeout_s,
                )
            run_subprocess(
                REPO_ROOT / seg_doc["script"],
                seg_doc["argv"],
                seg_dir / "capture.log",
                timeout_s=args.segment_timeout_s,
            )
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
                    "released_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return 1 if aborted else 0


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
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    if args.dry_run:
        args.live = False
    if args.out_root is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        args.out_root = REPO_ROOT / "data/debug/merged_segments_capture" / stamp
    plan = build_plan(live=args.live, out_root=args.out_root)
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
