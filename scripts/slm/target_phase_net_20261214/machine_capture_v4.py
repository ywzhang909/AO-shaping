"""v4 on-site comparison capture (do not touch v3 or frozen modules).

Differences from v3 ``machine_capture.py``:
  * flat exposure is a CLI parameter (v3 hard-coded 0.034 ms);
  * the six-step optical probe is NOT repeated here (done as step 1);
  * the formal flat gate uses exactly 3 frames with a <=10% peak drift gate;
  * the frozen denominator uses E_new / E_flat_new;
  * the metric source is target_phase_inversion_bench_capture_20261211.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.tools.kernels.device_mutex import DeviceLock
from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from scripts.slm import target_phase_tool_capture_20261211 as hardware
from scripts.slm.target_phase_net_20261214 import machine_capture as base

DEFAULT_FLAT_EXPOSURE_MS = 0.022
METRIC_SOURCE = (
    "scripts/slm/target_phase_inversion_bench_capture_20261211.py:"
    "_freeze_denominators/_group_metrics"
)
GEOMETRY_NOTE = (
    "CCD 坐标：目标边长 600 CCD px，中心 (1654.8, 1107.1)，"
    "相对零级中心 (1234, 1106) 离轴约 421 px；不是“600 px 离轴”。"
)


def observe(cam: Any, slm: Any, args: argparse.Namespace, result: dict[str, Any]) -> None:
    gray = np.load(args.probe_gray, allow_pickle=False)
    probe = np.load(args.probe_grid, allow_pickle=False)
    exposure = base.display(cam, slm, gray, float(args.flat_exposure_ms))
    frame, record = base.capture_frame(cam, args.out, "observation", exposure, None)
    result["frames"].append(record)
    base.write_json(args.out / "capture_manifest.json", result)
    # 无目标校准探针不受 2000–3600 门禁约束，但必须非饱和且有信号。
    if record["saturated_px"] or record["full_frame_peak"] <= 100:
        raise legacy.CaptureHardStop("现场校准探针饱和或信噪比不足")
    pair = args.out / "observation_pair.npz"
    np.savez(pair, frame=frame, probe=probe, exposure_ms=np.asarray(exposure))
    result["observation_pair"] = {"path": str(pair), "sha256": base.digest(pair)}
    base.write_json(args.out / "capture_manifest.json", result)


def plan_fields(config: dict[str, Any]) -> tuple[dict[str, float], list[float]]:
    """兼容 v4 六盘冻结配置与单模型四盘入口配置的窗口与曝光阶梯字段。"""
    geometry = config.get("geometry", {})
    bounds = geometry.get("software_window_bounds") or geometry.get("window_bounds_xy")
    if bounds is None:
        raise ValueError("计划缺少软件窗口几何字段")
    acquisition = config.get("acquisition", {})
    exposures = config.get("candidate_exposures_ms") or acquisition.get("candidate_exposures_ms")
    if not exposures:
        raise ValueError("计划缺少候选曝光阶梯")
    return bounds, [float(e) for e in exposures]


def compare(cam: Any, slm: Any, args: argparse.Namespace, result: dict[str, Any]) -> None:
    config = json.loads(args.plan.read_text(encoding="utf-8"))
    result["plan_sha256"] = base.digest(args.plan)
    bounds, candidate_exposures = plan_fields(config)
    plates: dict[str, np.ndarray] = {}
    for label, item in config["plates"].items():
        path = Path(item["gray_path"])
        if base.digest(path) != item["gray_sha256"]:
            raise ValueError(f"相位盘哈希不符：{label}")
        gray = np.load(path, allow_pickle=False)
        if gray.shape != (1200, 1920) or gray.dtype != np.dtype("uint16"):
            raise ValueError(f"相位盘格式不符：{label}")
        plates[label] = gray
    if len(plates) < 2 or len(plates) != len(config["plates"]):
        raise ValueError(f"成形盘数量与计划不符：{len(plates)} != {len(config['plates'])}")

    flat_exposure = float(args.flat_exposure_ms)
    effective_flat = base.display(
        cam, slm, np.zeros((1200, 1920), dtype=np.uint16), flat_exposure
    )
    flat_records = []
    for repeat in range(3):
        _, record = base.capture_frame(
            cam, args.out, f"flat_{repeat:03d}", effective_flat, None
        )
        result["frames"].append(record)
        flat_records.append(record)
        base.write_json(args.out / "capture_manifest.json", result)
        if not record["pass"]:
            raise legacy.CaptureHardStop(f"正式flat门禁失败：{record}")
    peaks = [float(r["window_peak"]) for r in flat_records]
    central = float(np.median(peaks))
    drift = (float(max(peaks)) - float(min(peaks))) / central
    result["flat_gate"] = {
        "exposure_ms": effective_flat,
        "window_peaks": peaks,
        "median_peak": central,
        "peak_drift_fraction": drift,
        "gate": "peak in [2000,3600], sat=0, three-frame drift <= 10%",
        "target_band": "2050-3450",
        "pass": bool(drift <= 0.10),
    }
    base.write_json(args.out / "capture_manifest.json", result)
    if drift > 0.10:
        raise legacy.CaptureHardStop("平场三帧峰值漂移超过10%：光路不稳定，停止")

    # 平场线性检查：外推系数 E_new/E_flat_new 的前提。用扣暗全帧总能量（非峰值），
    # 过原点拟合，记录最大相对残差；超限 => needs-decision，不冻结、不放宽门禁。
    lin_rows = []
    for lin_exp in args.linearity_exposures_ms:
        eff = base.display(cam, slm, np.zeros((1200, 1920), dtype=np.uint16), float(lin_exp))
        frame, record = base.capture_frame(cam, args.out, f"flatlin_{lin_exp:g}", eff, None)
        result["frames"].append(record)
        dark = float(legacy._corner_dark_level(frame))
        net = float(np.asarray(frame, dtype=np.float64).sum()) - dark * frame.size
        lin_rows.append({"exposure_ms": eff, "dark_level": dark, "net_total": net,
                         "saturated_px": record["saturated_px"],
                         "window_peak": record["window_peak"]})
        base.write_json(args.out / "capture_manifest.json", result)
        if record["saturated_px"]:
            raise legacy.CaptureHardStop(f"线性检查帧饱和：{lin_exp} ms")
    x = np.asarray([r["exposure_ms"] for r in lin_rows])
    y = np.asarray([r["net_total"] for r in lin_rows])
    slope = float((x * y).sum() / (x * x).sum())
    resid = (y - slope * x) / (slope * x)
    max_resid = float(np.max(np.abs(resid)))
    result["flat_linearity"] = {
        "rows": lin_rows, "slope_per_ms": slope,
        "relative_residuals": resid.tolist(), "max_abs_relative_residual": max_resid,
        "gate": f"through-origin fit of dark-subtracted total, max|resid| <= {args.linearity_gate}",
        "pass": bool(max_resid <= args.linearity_gate),
    }
    base.write_json(args.out / "capture_manifest.json", result)
    if max_resid > args.linearity_gate:
        raise legacy.CaptureHardStop(
            f"needs-decision: 平场线性残差 {max_resid:.3f} 超限，外推分母不成立")

    rows = []
    for exposure in candidate_exposures:
        for label, gray in plates.items():
            effective = base.display(cam, slm, gray, float(exposure))
            _, record = base.capture_frame(
                cam, args.out, f"ladder_{exposure:g}_{label}", effective, bounds
            )
            record["label"] = label
            record["gate_reason"] = (
                "ok" if record["pass"] else
                "saturated" if record["saturated_px"] else
                "peak<2000" if record["window_peak"] < 2000 else "peak>3600"
            )
            rows.append(record)
            result["ladder"] = rows
            base.write_json(args.out / "capture_manifest.json", result)
    exposure = base.select_exposure(rows, set(plates))
    factor = exposure / flat_exposure
    frozen = {
        **config,
        "frozen_at_utc": hardware._utc_now(),
        "exposure_ms": exposure,
        "flat_exposure_ms": flat_exposure,
        "flat_extrapolation_factor": factor,
        "geometry_note": GEOMETRY_NOTE,
        "metric_source": METRIC_SOURCE,
        "flat_gate": result["flat_gate"],
        "flat_linearity": result["flat_linearity"],
        "selection": f"{len(plates)}盘共同通过，选择距2000/3600最近边界余量最大的候选档",
        "denominator": (
            "full-frame flat at E_flat_new * (E_new / E_flat_new); "
            "分子分母异曝光，分母为线性外推"
        ),
        "group_rule": "各指标先取组中位数，再三指标同时优于transfer",
        "instance_rule": "按重复序号配对，EE↑且CV↓且Pearson↑才计胜",
        "diagnostics_only": "扣台基/扣零级不参与冻结判定",
        "simulation_only": bool(getattr(args, "simulate", False)),
    }
    base.write_json(args.out / "frozen_config.json", frozen)
    result["frozen_config_sha256"] = base.digest(args.out / "frozen_config.json")
    base.write_json(args.out / "capture_manifest.json", result)

    for repeat in range(args.repeats):
        for label, gray in plates.items():
            effective = base.display(cam, slm, gray, exposure)
            _, record = base.capture_frame(
                cam, args.out, f"{label}_{repeat:03d}", effective, bounds
            )
            result["frames"].append(record)
            base.write_json(args.out / "capture_manifest.json", result)
            if not record["pass"]:
                raise legacy.CaptureHardStop(f"正式成形帧门禁失败：{record}")


class SimulatedDevice:
    """无设备流程自测用的合成相机/空间光调制器；输出为合成帧，不构成实测证据。

    仅用于 ``--simulate``：按曝光线性响应生成一张固定高斯斑， shaped 盘按灰度内容
    取 0.020–0.024 的相对增益，用以驱动完整门禁/曝光阶梯/停止条件链路；
    不打开任何 SDK、不获取设备锁、不写设备寄存器。
    """

    def __init__(self, target_centre_xy: tuple[float, float] | list[float]) -> None:
        self.simulated = True
        self._exposure_ms = DEFAULT_FLAT_EXPOSURE_MS
        self._gain = 1.0
        cx, cy = float(target_centre_xy[0]), float(target_centre_xy[1])
        self._dark = 100
        self._y0, self._y1 = max(0, int(cy - 600)), min(1944, int(cy + 600))
        self._x0, self._x1 = max(0, int(cx - 600)), min(2592, int(cx + 600))
        xs = np.arange(self._x0, self._x1, dtype=np.float32)[None, :]
        ys = np.arange(self._y0, self._y1, dtype=np.float32)[:, None]
        self._spot = 2500.0 * np.exp(
            -((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * 200.0 ** 2)
        )

    def set_exposure_time(self, ms: float) -> None:
        self._exposure_ms = float(ms)

    def get_exposure_time_ms(self) -> float:
        return self._exposure_ms

    def display_data(self, gray: np.ndarray) -> None:
        arr = np.asarray(gray)
        if not np.any(arr):
            self._gain = 1.0
        else:
            self._gain = 0.020 + 0.002 * ((int(arr[::97, ::89].sum()) // 997) % 3)

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        scale = self._exposure_ms / DEFAULT_FLAT_EXPOSURE_MS * self._gain
        frame = np.full((1944, 2592), self._dark, dtype=np.uint16)
        patch = self._dark + scale * self._spot
        frame[self._y0:self._y1, self._x0:self._x1] = np.clip(
            np.rint(patch), self._dark, 4095
        ).astype(np.uint16)
        return frame


def run_simulated(args: argparse.Namespace, result: dict[str, Any]) -> int:
    """按同一门禁链路执行纯合成流程，用于验证下一轮入口可执行与自动停止条件。"""
    config: dict[str, Any] = {}
    if args.mode == "compare":
        config = json.loads(args.plan.read_text(encoding="utf-8"))
        result["plan_sha256"] = base.digest(args.plan)
        plan_fields(config)
    centre = config.get("geometry", {}).get("target_centre_xy", [1654.8, 1107.1])
    device = SimulatedDevice(centre)
    result["simulation"] = {
        "enabled": True,
        "data_source": "synthetic",
        "note": "合成帧流程自测，不是设备采集；结果不得作为实测证据",
    }
    try:
        if args.mode == "observe":
            observe(device, device, args, result)
        else:
            compare(device, device, args, result)
        result["status"] = "simulation-ok"
        code = 0
    except legacy.CaptureHardStop as exc:
        result.update(status="simulation-stopped", error=f"{type(exc).__name__}: {exc}")
        code = 3
    finally:
        base.write_json(args.out / "capture_manifest.json", result)
    return code


def dry_run(args: argparse.Namespace, result: dict[str, Any]) -> int:
    """无设备预检：只校验盘哈希、格式、几何与冻结参考，不触碰任何 SDK。

    本轮设备停机，下一轮上机前先用本路径在离线环境确认入口配置自洽：
    相位盘哈希与格式、探针盘、采样网格与目标掩膜哈希、冻结配置哈希、
    观测参考存在性。全部通过写 ``dry_run_manifest.json`` 并返回 0；
    任何一项不符抛 ``ValueError``/``FileNotFoundError``，不进入设备流程。
    """
    checks: list[dict[str, Any]] = []

    def _check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            raise ValueError(f"dry-run 校验失败：{name}（{detail}）")

    # ---- compare 模式：相位盘、几何、冻结参考 ----
    if args.mode == "compare":
        config = json.loads(args.plan.read_text(encoding="utf-8"))
        result["plan_sha256"] = base.digest(args.plan)
        plates = config.get("plates", {})
        _check("相位盘非空", len(plates) >= 2, f"实际 {len(plates)}")
        # 单模型 next 入口为 2 形状 × 2 方法 = 4 盘；v4 六盘为 2×3。
        # dry-run 只校验「每盘哈希/格式正确」与「跨形状方法集合一致」，
        # 具体盘数由上游 plan 决定，不在离线预检里硬编码。
        by_shape: dict[str, set[str]] = {}
        for label, item in plates.items():
            gray_path = Path(item["gray_path"])
            if not gray_path.is_file():
                raise FileNotFoundError(f"相位盘缺失：{label} -> {gray_path}")
            actual = base.digest(gray_path)
            _check(f"盘哈希 {label}", actual == item["gray_sha256"],
                   f"{actual} != {item['gray_sha256']}")
            gray = np.load(gray_path, allow_pickle=False)
            _check(f"盘格式 {label}",
                   gray.shape == (1200, 1920) and gray.dtype == np.dtype("uint16"),
                   f"shape={gray.shape} dtype={gray.dtype}")
            # label 形如 cross_net_tto / star_transfer，形状取首个下划线前缀。
            shape = label.split("_", 1)[0]
            method = label.split("_", 1)[1] if "_" in label else ""
            by_shape.setdefault(shape, set()).add(method)
        if by_shape:
            method_sets = [frozenset(v) for v in by_shape.values()]
            _check("跨形状方法集合一致",
                   all(s == method_sets[0] for s in method_sets),
                   str({k: sorted(v) for k, v in by_shape.items()}))
        geom = config.get("geometry", {})
        for key in ("target_centre_xy", "target_side_px",
                    "zero_order_centre_xy", "zero_order_radius_px",
                    "software_window_bounds" if "software_window_bounds" in geom
                    else "window_bounds_xy"):
            _check(f"几何字段 {key}", key in geom, "缺失")
        bounds, exposures = plan_fields(config)
        _check("候选曝光阶梯", len(exposures) >= 2 and all(e > 0 for e in exposures),
               str(bounds))

        # 冻结参考一致性
        fr = config.get("frozen_reference", {})
        if fr:
            cfg_path = Path(fr["config_path"])
            if not cfg_path.is_file():
                raise FileNotFoundError(f"冻结配置缺失：{cfg_path}")
            _check("冻结配置哈希",
                   base.digest(cfg_path) == fr["sha256"],
                   f"{base.digest(cfg_path)} != {fr['sha256']}")
        if config.get("camera_xy_sha256"):
            xy_path = Path(config["metric_plates_dir"]) / "camera_xy.npy"
            if not xy_path.is_file():
                raise FileNotFoundError(f"采样网格缺失：{xy_path}")
            _check("采样网格哈希",
                   base.digest(xy_path) == config["camera_xy_sha256"],
                   "与登记不符")
        for shape, h in config.get("target_sha256", {}).items():
            tpath = Path(config["metric_plates_dir"]) / f"target_{shape}.npy"
            if not tpath.is_file():
                raise FileNotFoundError(f"目标掩膜缺失：{tpath}")
            _check(f"目标掩膜哈希 {shape}",
                   base.digest(tpath) == h, "与登记不符")

    # ---- observe 模式：探针盘 ----
    if args.mode == "observe":
        for name, path in (("探针灰度", args.probe_gray), ("探针相位", args.probe_grid)):
            if path is None or not Path(path).is_file():
                raise FileNotFoundError(f"{name}缺失：{path}")
            result[f"{name.replace('探针', '')}_sha256"] = base.digest(path)

    # ---- 观测参考存在性（新鲜度由上机现场判定，离线只记不判）----
    cfg_ref: dict[str, Any] = config if args.mode == "compare" else {}
    obs = cfg_ref.get("observation_reference")
    if obs:
        op = Path(obs["path"])
        if not op.is_file():
            raise FileNotFoundError(f"观测参考缺失：{op}")
        actual = base.digest(op)
        _check("观测参考哈希", actual == obs["sha256"], "与登记不符")
        result["observation_reference"] = {
            **obs, "mtime_s": op.stat().st_mtime,
            "note": "新鲜度需上机现场按时间窗口判定，离线仅记哈希与时间戳",
        }

    result["checks"] = checks
    result["status"] = "dry-run-ok"
    base.write_json(args.out / "dry_run_manifest.json", result)
    logger.info("dry-run 通过：{} 项校验，不触碰设备", len(checks))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["observe", "compare"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe-gray", type=Path)
    parser.add_argument("--probe-grid", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--flat-exposure-ms", type=float, default=DEFAULT_FLAT_EXPOSURE_MS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--linearity-exposures-ms", type=float, nargs="+",
                        default=[0.020, 0.022, 0.024, 0.026])
    parser.add_argument("--linearity-gate", type=float, default=0.05)
    parser.add_argument("--wait-until-idle", type=float, default=900)
    parser.add_argument("--post-acquire-delay-s", type=float, default=210)
    parser.add_argument("--dry-run", action="store_true",
                        help="无设备预检：只校验盘哈希/格式/几何/冻结参考，不触碰 SDK")
    parser.add_argument("--simulate", action="store_true",
                        help="无设备流程自测：用合成帧走完整门禁链路，不获取锁、不触碰 SDK")
    args = parser.parse_args(argv)
    if args.dry_run and args.simulate:
        parser.error("--dry-run 与 --simulate 互斥")
    if args.mode == "compare" and args.plan is None:
        parser.error("compare 模式需要 --plan")
    if args.mode == "observe" and (args.probe_gray is None or args.probe_grid is None):
        parser.error("observe 模式需要 --probe-gray 与 --probe-grid")
    args.out.mkdir(parents=True, exist_ok=False)

    result: dict[str, Any] = {
        "command": [str(Path(__file__).resolve()), *(argv if argv else sys.argv[1:])],
        "acquired_at": hardware._utc_now(),
        "status": "pending",
        "frames": [],
        "mode": args.mode,
        "flat_exposure_ms_requested": float(args.flat_exposure_ms),
    }
    if args.dry_run:
        return dry_run(args, result)
    if args.simulate:
        return run_simulated(args, result)

    lock = DeviceLock.default("bench")
    if not lock.acquire(timeout=args.wait_until_idle):
        raise RuntimeError(f"设备被占用：{lock.holder()}")
    cam = slm = None
    cam_open = slm_open = usable = False
    errors: list[str] = []
    code = 3
    try:
        time.sleep(float(args.post_acquire_delay_s))
        if hardware.REPO_BENCH_LOCK.exists() or hardware._camera_occupiers():
            raise legacy.CaptureHardStop("锁后仍有设备占用，未尝试SDK打开")
        from ao_shaping.drivers.ccd.common import create_camera
        from ao_shaping.drivers.slm.santec import Santec

        slm = Santec(slm_number=1, wavelength=1064, video_mode=0)
        hardware._open_once(slm, "SLM")
        slm_open = True
        slm.require_drive_board()
        usable = True
        if list(slm.get_wavelength_info()) != [1064, 993]:
            raise legacy.CaptureHardStop("波长/2π灰度回读不符")
        cam = create_camera(
            "daheng", cam_id=0,
            exposure_time_ms=float(args.flat_exposure_ms), bit_depth=12,
        )
        hardware._open_once(cam, "相机")
        cam_open = True
        if args.mode == "observe":
            observe(cam, slm, args, result)
        else:
            compare(cam, slm, args, result)
        result["status"] = "ok"
        code = 0
    except Exception as exc:
        result.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
        logger.exception("采集停止，不重试SDK或修改门禁")
    finally:
        release = hardware._shutdown_sequence(
            cam, slm,
            cam_opened=cam_open, slm_opened=slm_open,
            slm_reset_enabled=usable,
            panel_shape=(1200, 1920), lock=None, close_errors=errors,
        )
        lock.release()
        release["lock_release"] = {
            "released": not lock.is_locked(), "at_utc": hardware._utc_now(),
        }
        if errors:
            code = 3
        result.update(release=release, released_at=hardware._utc_now(), exit_code=code)
        base.write_json(args.out / "capture_manifest.json", result)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
