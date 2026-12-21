"""Prepared bench entry for the gradient-descent phase fitting diagnostic (single model).

Scope and safety
----------------
* Offline by default. ``--dry-run`` only validates the frozen configuration and
  writes a plan; it never imports device drivers or opens SLM / USB / camera.
* A device session requires ``--device --device-released --preconditions-met
  --diagnostic-only`` together with a fresh output directory under
  ``data/debug``. The frozen phase-reconstruction gate for this algorithm has
  failed, so the only admissible bench role is diagnostic capture with the real
  transfer shaping final plates as control; no path here can declare the
  algorithm effective or relax the frozen criteria.
* Raw uint16 frames, per-frame exposure read-back, saturation hard stop,
  A-B-B-A ordering, and guaranteed release of SLM, camera and acquisition lock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SELF_PATH = Path(__file__).resolve()
DEFAULT_CONFIG = (
    ROOT / "data" / "debug" / "yan2026_gradient_descent_20261222" / "bench_gate_config.json"
)
PLATE_DIR = ROOT / "data" / "debug" / "target_phase_offzero_20261211" / "phases"
BENCH_ANALYSIS = (
    ROOT / "data" / "debug" / "target_phase_bench_capture_20261210" / "multi_20261210" / "analysis.json"
)
REPRO_REPORT = (
    ROOT / "data" / "debug" / "yan2026_gradient_descent_20261222" / "repro_report.json"
)
PANEL_H, PANEL_W = 1200, 1920
PUPIL_CY, PUPIL_CX, PUPIL_RADIUS = 712.5, 1050.0, 262.0
TWO_PI_GRAY, FULL_SCALE = 1023, 4095


class CaptureHardStop(RuntimeError):
    """Frozen stop rule: save the record, release devices, never retry in-place."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    required = (
        "algorithm",
        "status",
        "frozen_e0",
        "frozen_phase_gate",
        "frozen_shaping_criteria",
        "geometry",
        "slm",
        "control_plates",
        "preconditions",
        "auto_stop_conditions",
        "sequence",
    )
    missing = [key for key in required if key not in cfg]
    if missing:
        raise CaptureHardStop(f"配置缺字段: {missing}")
    if cfg["frozen_shaping_criteria"].get("unreduced_only") is not True:
        raise CaptureHardStop("冻结整形判据必须保持未扣减唯一判定")
    return cfg


def _validate_evidence(cfg: dict[str, Any]) -> dict[str, Any]:
    """Offline validation of control plates, frozen E0 and frozen phase verdict."""
    checks: dict[str, Any] = {"control_plates": {}, "frozen_e0_match": False, "gd_gate_failed": False}
    for name, digest in cfg["control_plates"].items():
        path = PLATE_DIR / name
        actual = _sha256_file(path) if path.exists() else None
        checks["control_plates"][name] = {"expected": digest, "actual": actual, "ok": actual == digest}
        if actual != digest:
            raise CaptureHardStop(f"对照相位盘哈希不匹配: {name}")
    analysis = json.loads(BENCH_ANALYSIS.read_text(encoding="utf-8"))
    checks["frozen_e0_match"] = float(analysis["frozen_e0"]) == float(cfg["frozen_e0"])
    if not checks["frozen_e0_match"]:
        raise CaptureHardStop("冻结 E0 与实测分析不一致")
    if REPRO_REPORT.exists():
        repro = json.loads(REPRO_REPORT.read_text(encoding="utf-8"))
        checks["gd_gate_failed"] = all(
            run["frozen_phase_gate"]["passed"] is False for run in repro["runs"]
        )
    else:
        checks["gd_gate_failed"] = all(
            entry["passed"] is False for entry in cfg["frozen_phase_gate"].values()
            if isinstance(entry, dict) and "passed" in entry
        )
    if not checks["gd_gate_failed"]:
        raise CaptureHardStop("梯度下降冻结相位恢复门状态异常，拒绝生成上机计划")
    return checks


def _panel_config() -> Any:
    from ml.phase_retrieval.base import SLMPanelConfig

    return SLMPanelConfig(
        height=PANEL_H,
        width=PANEL_W,
        pupil_center_y=PUPIL_CY,
        pupil_center_x=PUPIL_CX,
        pupil_radius=PUPIL_RADIUS,
        two_pi_grayscale=TWO_PI_GRAY,
    )


def _gray_from_phase(phase: np.ndarray) -> np.ndarray:
    from ml.phase_retrieval.base import phase_to_slm_grayscale, phase_to_slm_panel

    panel = phase_to_slm_panel(np.asarray(phase, dtype=np.float32), _panel_config())
    return phase_to_slm_grayscale(panel, max_grayscale=TWO_PI_GRAY)


def build_panels(candidate_phase: Path | None = None) -> dict[str, np.ndarray]:
    """Build frozen control and candidate panels, gated to the pupil."""
    panels: dict[str, np.ndarray] = {
        "black": np.zeros((PANEL_H, PANEL_W), dtype=np.uint16),
        "transfer_cross": _gray_from_phase(
            np.load(PLATE_DIR / "cross_final_phase_rad.npy")
        ),
        "transfer_star": _gray_from_phase(np.load(PLATE_DIR / "star_final_phase_rad.npy")),
    }
    if candidate_phase is not None:
        panels["gd_candidate"] = _gray_from_phase(np.load(candidate_phase))
    return panels


def _frame_stats(frame: np.ndarray) -> dict[str, Any]:
    arr = frame.astype(np.float64)
    return {
        "shape": list(frame.shape),
        "dtype": str(frame.dtype),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "saturated_px": int(np.count_nonzero(arr >= FULL_SCALE)),
    }


def _open_slm(slm_number: int) -> Any:
    from ao_shaping.drivers import SantecSLM

    slm = SantecSLM(slm_number)
    slm.open()
    return slm


def _open_camera(cam_type: str, cam_id: int, exposure_ms: float) -> Any:
    from ao_shaping.drivers import DahengCamera, MIICamera

    cam = DahengCamera(cam_id) if cam_type == "daheng" else MIICamera(cam_id)
    cam.open()
    if hasattr(cam, "reset_exposure_time"):
        cam.reset_exposure_time(float(exposure_ms))
    elif hasattr(cam, "set_exposure_time"):
        cam.set_exposure_time(float(exposure_ms))
    else:
        cam.close()
        raise CaptureHardStop("相机不支持设置曝光")
    return cam


def _read_frame(cam: Any) -> np.ndarray:
    frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False)).copy()
    if frame.dtype != np.dtype("uint16"):
        raise CaptureHardStop(f"要求 uint16 原始帧，实际 {frame.dtype}")
    return frame


def _display(cam: Any, slm: Any, panel: np.ndarray, settle_s: float) -> np.ndarray:
    slm.display_data(np.ascontiguousarray(panel))
    time.sleep(float(settle_s))
    return _read_frame(cam)


def _release_all(slm: Any, cam: Any, lock: Any) -> dict[str, Any]:
    status: dict[str, Any] = {
        "slm_closed": False,
        "camera_closed": False,
        "lock_released": False,
        "errors": [],
    }
    try:
        if slm is not None:
            slm.display_data(np.zeros((PANEL_H, PANEL_W), dtype=np.uint16))
            slm.close()
            status["slm_closed"] = True
    except Exception as exc:  # pragma: no cover - device path
        status["errors"].append(f"slm: {exc}")
    try:
        if cam is not None:
            cam.close()
            status["camera_closed"] = True
    except Exception as exc:  # pragma: no cover - device path
        status["errors"].append(f"camera: {exc}")
    try:
        if lock is not None:
            lock.release()
            status["lock_released"] = True
    except Exception as exc:  # pragma: no cover - device path
        status["errors"].append(f"lock: {exc}")
    return status


def run_dry_run(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Validate frozen inputs and write a plan without touching any device."""
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"输出目录非空，拒绝覆盖：{out_dir}", file=sys.stderr)
        return 2
    checks = _validate_evidence(cfg)
    plan = {
        "mode": "dry_run",
        "created_at_utc": _utc_now(),
        "script": SELF_PATH.relative_to(ROOT).as_posix(),
        "config": str(args.config.resolve().relative_to(ROOT)).replace("\\", "/"),
        "algorithm": cfg["algorithm"],
        "diagnostic_only": True,
        "device": False,
        "offline_evidence_checks": checks,
        "preconditions": cfg["preconditions"],
        "auto_stop_conditions": cfg["auto_stop_conditions"],
        "sequence": cfg["sequence"],
        "candidate_phase": None if args.candidate_phase is None else str(args.candidate_phase),
        "out_dir": out_dir.as_posix(),
    }
    _write_json(out_dir / "dry_run.json", plan)
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0


def run_device(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Guarded single-model diagnostic capture; never claims a shaping pass."""
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    if not (args.device_released and args.preconditions_met and args.diagnostic_only):
        print(
            "设备采集需要 --device --device-released --preconditions-met --diagnostic-only 同时给出",
            file=sys.stderr,
        )
        return 2
    if args.candidate_phase is None:
        print("诊断采集必须提供 --candidate-phase（逐样本拟合相位盘）", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"输出目录非空，拒绝覆盖：{out_dir}", file=sys.stderr)
        return 2
    _validate_evidence(cfg)
    panels = build_panels(args.candidate_phase)
    _write_json(out_dir / "config.json", cfg)
    _write_json(
        out_dir / "panel_manifest.json",
        {name: {"sha256": _sha256_array(panel), "max_gray": int(panel.max())} for name, panel in panels.items()},
    )
    frames_dir = out_dir / "raw_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    lock: Any = None
    slm: Any = None
    cam: Any = None
    frames: list[dict[str, Any]] = []
    failure: str | None = None
    started = time.monotonic()
    try:
        wait_until_idle()
        lock = DeviceLock.default("bench")
        slm = _open_slm(int(args.slm_number))
        cam = _open_camera(cfg["camera"]["type"], int(args.cam_id), float(args.exposure_ms))
        for block in cfg["sequence"]:
            label = block["label"]
            if label not in panels:
                raise CaptureHardStop(f"缺少面板: {label}")
            repeats = int(args.frames_per_probe) if block["role"] == "diagnostic" else int(block["repeats"])
            for repeat in range(repeats):
                frame = _display(cam, slm, panels[label], float(args.settle_s))
                exposure = float(cam.get_exposure_time_ms())
                stats = _frame_stats(frame)
                name = f"{label}_{repeat:03d}.npy"
                np.save(frames_dir / name, frame, allow_pickle=False)
                entry = {
                    "label": label,
                    "role": block["role"],
                    "repeat": repeat,
                    "file": f"raw_frames/{name}",
                    "sha256": _sha256_array(frame),
                    "exposure_ms_readback": exposure,
                    "stats": stats,
                }
                frames.append(entry)
                if stats["saturated_px"] > 0:
                    raise CaptureHardStop(f"{label}#{repeat} 饱和像素 {stats['saturated_px']}，拒收该帧")
                if abs(exposure - float(args.exposure_ms)) > 0.05 * float(args.exposure_ms):
                    raise CaptureHardStop(f"{label}#{repeat} 曝光读回偏差超过 5%")
    except Exception as exc:
        failure = str(exc)
    finally:
        status = _release_all(slm, cam, lock)
        _write_json(out_dir / "device_release.json", status)
        manifest = {
            "algorithm": cfg["algorithm"],
            "captured_at_utc": _utc_now(),
            "elapsed_s": float(time.monotonic() - started),
            "operator": args.operator,
            "diagnostic_only": True,
            "frozen_phase_gate_passed": False,
            "frozen_shaping_verdict": "not_evaluated_here",
            "config_sha256": _sha256_file(out_dir / "config.json"),
            "frames": frames,
            "failure": failure,
            "release": status,
        }
        _write_json(out_dir / "capture_manifest.json", manifest)
    if failure is not None:
        print(f"采集硬停：{failure}", file=sys.stderr)
        return 1
    print(json.dumps({"frames": len(frames), "out_dir": out_dir.as_posix()}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepared bench diagnostic entry for GD fitting")
    parser.add_argument("--dry-run", action="store_true", help="validate and write a plan (no device)")
    parser.add_argument("--device", action="store_true", help="actually open SLM and camera")
    parser.add_argument("--device-released", action="store_true")
    parser.add_argument("--preconditions-met", action="store_true")
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--operator", default=None)
    parser.add_argument("--candidate-phase", type=Path, default=None)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--exposure-ms", type=float, default=0.2)
    parser.add_argument("--settle-s", type=float, default=0.4)
    parser.add_argument("--frames-per-probe", type=int, default=3)
    return parser


def main() -> int:
    """Dispatch dry-run or guarded device capture."""
    args = build_parser().parse_args()
    cfg = _load_config(args.config)
    if args.device:
        return run_device(args, cfg)
    return run_dry_run(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
