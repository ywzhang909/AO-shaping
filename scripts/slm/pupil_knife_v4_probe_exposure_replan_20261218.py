"""v4 刀口复测——低曝光重做实验的设备预检（2026-12-18，需用户书面放行）。

用途
----
用户 2026-12-18 裁定：允许**按新实验、以更低曝光**重做 v4 上机首轮扫描。
冻结门控（G1′/G2–G5/G6′ 与 §3.1 中止条件）**原文不改**，本实验只是把扫描曝光
降下来重做，不是改判据；结果记录在独立的新目录，与 ``device_20261218T012821Z``
（冻结曝光 0.031 ms 下首点中止）分开归档。

本脚本只做**预检**，不做扫描：

1. 进入设备锁（``DeviceLock``），打开 CCD 与单个 SLM（Santec #1）；
2. 在同一会话内按给定曝光序列逐个「设曝光 → 读平场帧 → 记录峰值/饱和」；
3. 用冻结常数的半平面刀口相位在该曝光下读**首点扫描帧**，记录峰值与饱和
   （饱和判定沿用 v3 ``_frame_stats``，阈值 ``FULL_SCALE=4095``）；
4. 读两轴一级峰位移（``MIN_SHIFT_CAM=150`` 下限仍按冻结口径判定）；
5. 全部结果写 ``probe_exposure_plan.json``，并写 ``device_release.json``。

纪律
----
- 不碰任何冻结常数与判据；本脚本产出的任何数字都不构成对新判据的替代。
- 不自动重试：若枚举异常（如 -10002）立即中止并报告，不反复 open。
- 结束释放设备锁并关闭 SLM/CCD，释放记录写入 ``device_release.json``。

用法::

    $env:AO_SKIP_CUBLAS_PRELOAD='1'
    $env:PYTHONPATH='src'
    .venv\\Scripts\\python.exe scripts/slm/pupil_knife_v4_probe_exposure_replan_20261218.py \
        --device-released --out data/debug/pupil_knife_v4_replan_20261218/P1_probe \
        --exposures 0.028,0.026,0.024,0.022
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

WRAPPER_PATH = Path(__file__).resolve()
V3_DEVICE_REL = Path("scripts") / "slm" / "hwverify_pupil_knife_v3_device_ready_20261215.py"
V3_REL = Path("scripts") / "slm" / "hwverify_pupil_knife_v3_20261215.py"
PLAYBOOK = (
    REPO_ROOT / "libs" / "skills" / "slm-mil-transfer" / "playbooks" /
    "P1-v4-replan-lowexposure-20261218.md"
)

# 冻结常数（原样复制自 hwverify_pupil_knife_v4_device_ready_20261217.py，不改动）
V4_HALVES: tuple[int, ...] = (32, 96, 160)
FRAMES_PER_POINT = 64
SWEEP_STEP = 8.0
N_PER_AXIS = 243
NEAR_EDGE_MARGIN = 500.0
FAR_EDGE_MARGIN = 912.0
R_PRIOR = 262.0
S_PRIOR = 40.0
W_DESIGN = 250.0
CENTRE_PRIOR = (1050.0, 712.5)
FROZEN_EXPOSURE_MS = 0.031
FLAT_PEAK_RANGE = (2050.0, 3450.0)
MIN_SHIFT_CAM = 150.0

# 预检曝光序列（默认值会被 --exposures 覆盖）
DEFAULT_EXPOSURES = (0.028, 0.026, 0.024, 0.022)
# 首点扫描帧峰值上限（安全余量 0.78·4095 ≈ 3194）；饱和硬阈值仍是 FULL_SCALE
SCAN_PEAK_SOFT_CAP = 3200.0


def _load(name: str, rel: Path) -> Any:
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


KV3 = _load("ke_v3_replan", V3_REL)
V3W = _load("ke_v3_device_ready_replan", V3_DEVICE_REL)


def _iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def sweep_coords(axis: str) -> np.ndarray:
    """v4 冻结扫描坐标（复制自冻结包装脚本，不改动）。"""
    idx = 0 if axis == "x" else 1
    start = float(CENTRE_PRIOR[idx]) - R_PRIOR - NEAR_EDGE_MARGIN
    return start + SWEEP_STEP * np.arange(N_PER_AXIS, dtype=np.float64)


def _first_order_shift(
    ref_frame: np.ndarray, flat_frame: np.ndarray
) -> dict[str, Any]:
    """按 v3 ``_first_order_peak`` 同口径重算一级峰位移（只读，不改冻结值）。"""
    zero = KV3.S2B1._peak_xy(flat_frame)[:2]
    fo = KV3.S2B1._first_order_peak(ref_frame, zero)
    shift = float(np.hypot(fo["peak_cam"][0] - zero[0], fo["peak_cam"][1] - zero[1]))
    return {
        "zero_peak_cam": [float(zero[0]), float(zero[1])],
        "first_order_peak_cam": [float(fo["peak_cam"][0]), float(fo["peak_cam"][1])],
        "shift_cam": shift,
        "min_shift_cam": MIN_SHIFT_CAM,
        "shift_ok": bool(shift >= MIN_SHIFT_CAM),
    }


def _scan_point_frame(
    cam: Any,
    slm: Any,
    exposure_ms: float,
    axis: str,
    axis_i: int,
    edge: float,
) -> np.ndarray:
    """在给定曝光下读首点扫描帧（曝光由调用方已设置；这里只读一帧）。"""
    phase = KV3.KE.build_halfplane_ramp(
        edge=float(edge),
        period=int(KV3.PERIOD),
        axis=int(axis_i),
        panel_shape=(int(KV3.PANEL_H), int(KV3.PANEL_W)),
    )
    KV3.S2B1._display(slm, phase, int(V3W.ENC_SCALE))
    time.sleep(KV3.DWELL_S)
    frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
    return frame


def run_probe(
    out_root: Path,
    exposures_ms: list[float],
    *,
    slm_number: int,
    cam_type: str,
    cam_id: int,
    wait_until_idle_s: float,
    post_acquire_delay_s: float,
    playbook_ack: bool,
    _tee: Any = None,
) -> int:
    """执行预检并写证据 JSON。任一预检条件不满足立即停手。"""
    if _tee is None:
        def _tee(*parts: Any) -> None:  # 兜底：print
            print(f"[{_iso()}] " + " ".join(str(x) for x in parts), flush=True)
    if not playbook_ack:
        print("拒绝：P1 预检必须显式 --playbook-ack 确认读取了 playbook", file=sys.stderr)
        return 2
    if not PLAYBOOK.is_file():
        print(f"拒绝：playbook 不存在：{PLAYBOOK.relative_to(REPO_ROOT).as_posix()}", file=sys.stderr)
        return 2

    out_root.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": "pupil-knife-v4-probe-exposure-1",
        "started": _iso(),
        "argv": sys.argv[1:],
        "playbook": PLAYBOOK.relative_to(REPO_ROOT).as_posix(),
        "frozen_constants": {
            "exposure_ms_frozen": FROZEN_EXPOSURE_MS,
            "flat_peak_range": list(FLAT_PEAK_RANGE),
            "min_shift_cam": MIN_SHIFT_CAM,
            "halves": list(V4_HALVES),
            "frames_per_point": FRAMES_PER_POINT,
            "sweep_step_px": SWEEP_STEP,
            "n_per_axis": N_PER_AXIS,
            "near_margin_px": NEAR_EDGE_MARGIN,
            "far_margin_px": FAR_EDGE_MARGIN,
            "r_prior_px": R_PRIOR,
            "s_prior_px": S_PRIOR,
            "w_design_px": W_DESIGN,
            "centre_prior_px": list(CENTRE_PRIOR),
        },
        "note": (
            "冻结门控原文不改；本实验只是以更低曝光重做 v4 首轮扫描，"
            "不是改判据。饱和硬阈值仍为 FULL_SCALE=4095。"
        ),
        "exposures_requested": [float(v) for v in exposures_ms],
        "scan_peak_soft_cap": SCAN_PEAK_SOFT_CAP,
        "exposure_rows": [],
        "device_release": {
            "slm_opened": False,
            "slm_closed": False,
            "camera_opened": False,
            "camera_closed": False,
            "lock_acquired": False,
            "lock_released": False,
        },
        "verdict": {"recommand_exposure_ms": None, "reason": None, "stopped": False},
    }
    manifest_path = out_root / "probe_exposure_plan.json"

    deps = V3W._device_deps()
    DeviceLock = deps["DeviceLock"]
    wait_until_idle = deps["wait_until_idle"]
    create_camera = deps["create_camera"]
    Santec = deps["Santec"]
    require_drive_board_entry = deps["require_drive_board_entry"]

    lock = None
    slm = None
    cam = None
    _sess_fp = None  # 本次运行 stdout/stderr 落盘句柄（诊断用）
    try:
        lock_obj = DeviceLock.default()
        verdict = wait_until_idle(
            float(wait_until_idle_s),
            lock=lock_obj,
            own_paths=[WRAPPER_PATH],
            slm_number=int(slm_number),
            cam_id=int(cam_id),
            cam_type=str(cam_type),
            exposure_ms=float(exposures_ms[0]),
        )
        if not verdict.ok or verdict.lock is None:
            raise RuntimeError(f"设备未空闲/获取锁失败：{verdict}")
        lock = verdict.lock
        payload["device_release"]["lock_acquired"] = True
        _tee(f"设备锁已获取，锁路径={getattr(lock, 'path', '')}")
        _write_json(manifest_path, payload)
        # 设备会话内的诊断输出只写文件、不劫持 sys.stdout：
        # 劫持后若设备驱动在本进程内硬崩（无 Python 异常），日志会滞留缓冲区，
        # 证据直接丢失（2026-12-18 P1_probe_v4 实测）。
        _sess_fp = open(out_root / "device_session.log", "a", encoding="utf-8", buffering=1)
        _orig_tee = _tee

        def _tee(*parts: Any) -> None:
            line = f"[{_iso()}] " + " ".join(str(x) for x in parts)
            _orig_tee(line)
            _sess_fp.write(line + "\n")
        if post_acquire_delay_s > 0:
            time.sleep(float(post_acquire_delay_s))

        _tee(f"设备锁已获取：slm={slm_number} cam={cam_type}:{cam_id}；开相机 exposure={exposures_ms[0]} ms")
        cam = create_camera(
            str(cam_type),
            int(cam_id),
            exposure_time_ms=float(exposures_ms[0]),
            bit_depth=12,
            skip_sampling=False,
        )
        cam.open()
        payload["device_release"]["camera_opened"] = True
        slm = Santec(
            slm_number=int(slm_number),
            wavelength=int(V3W.SLM_WAVELENGTH_NM),
            video_mode=0,
        )
        slm.open()
        payload["device_release"]["slm_opened"] = True
        # 驱动板只能在 open() 之后读取，与设备脚本 require_drive_board_entry 同口径；
        # 它在设备脚本里是硬失败，这里必须同为硬失败，否则预检数据无效（2026-12-18
        # 实测：预检时驱动板已不应答，选出的曝光在随后的设备实验里被拒）。
        try:
            require_drive_board_entry(slm)
        except Exception as exc:
            payload["verdict"].update(
                {"reason": f"SLM 驱动板未应答，预检数据无效：{exc}", "stopped": True}
            )
            payload["error"] = repr(exc)
            _write_json(manifest_path, payload)
            raise
        _tee(f"相机与 SLM 已打开；开始逐曝光预检：{exposures_ms}")

        xs_x = sweep_coords("x")
        xs_y = sweep_coords("y")
        first_edge_x = float(xs_x[0])
        first_edge_y = float(xs_y[0])

        flat_phase = np.zeros((int(KV3.PANEL_H), int(KV3.PANEL_W)), dtype=np.float64)

        def _read_flat(exposure_ms: float) -> np.ndarray:
            _tee("  平场相位写入 SLM 并读帧")
            KV3.S2B1._display(slm, flat_phase, int(V3W.ENC_SCALE))
            time.sleep(KV3.DWELL_S)
            return np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))

        # 曝光设置：沿用 v3 设备脚本的 reset_exposure_time（ms 为单位），
        # 与 tune_reference_exposure 内同一路径，返回值即设备实际生效值。
        def _set_exposure(exposure_ms: float) -> float:
            eff = float(cam.reset_exposure_time(float(exposure_ms)))
            time.sleep(KV3.DWELL_S)
            return eff

        picked = None
        for exp in exposures_ms:
            eff_ms = _set_exposure(exp)
            flat = _read_flat(exp)
            flat_stats = KV3.S1B._frame_stats(flat, KV3.FULL_SCALE)
            # 首点扫描帧（X 轴）
            try:
                scan_frame = _scan_point_frame(cam, slm, exp, "x", 1, first_edge_x)
                scan_stats = KV3.S1B._frame_stats(scan_frame, KV3.FULL_SCALE)
                scan_sat = int(scan_stats["saturated_px"])
                scan_peak = float(scan_stats["peak"])
            except Exception as exc:
                scan_stats = {"error": str(exc)}
                scan_sat = None
                scan_peak = None
            row = {
                "exposure_ms_requested": float(exp),
                "exposure_ms_effective": float(eff_ms),
                "flat_peak": float(flat_stats["peak"]),
                "flat_saturated_px": int(flat_stats["saturated_px"]),
                "flat_in_range": bool(FLAT_PEAK_RANGE[0] <= flat_stats["peak"] <= FLAT_PEAK_RANGE[1]),
                "scan_x_first_peak": scan_peak,
                "scan_x_first_saturated_px": scan_sat,
                "scan_x_first_counts": scan_stats,
                "pass": bool(
                    flat_stats["saturated_px"] == 0
                    and FLAT_PEAK_RANGE[0] <= flat_stats["peak"] <= FLAT_PEAK_RANGE[1]
                    and (scan_sat == 0)
                    and (scan_peak is not None and scan_peak <= SCAN_PEAK_SOFT_CAP)
                ),
            }
            _tee("曝光行 " + json.dumps({k: row.get(k) for k in ("exposure_ms_requested","exposure_ms_effective","flat_peak","flat_saturated_px","flat_in_range","scan_x_first_peak","scan_x_first_saturated_px","pass")}, ensure_ascii=False))
            payload["exposure_rows"].append(row)
            _write_json(manifest_path, payload)
            if row["flat_saturated_px"] != 0:
                payload["verdict"].update(
                    {"reason": "平场饱和像素 >0，禁止继续", "stopped": True}
                )
                _write_json(manifest_path, payload)
                break
            if not row["flat_in_range"]:
                payload["verdict"].update(
                    {"reason": "平场峰值超出冻结带 [2050,3450]", "stopped": True}
                )
                _write_json(manifest_path, payload)
                break
            if row["pass"]:
                picked = exp
                break
            if scan_sat is None or scan_peak is None:
                payload["verdict"].update(
                    {"reason": "扫描首点帧读取失败", "stopped": True}
                )
                _write_json(manifest_path, payload)
                break
            # 扫描首点饱和，继续降曝光

        if picked is None and not payload["verdict"]["stopped"]:
            payload["verdict"].update(
                {"reason": "全部候选曝光均未通过（扫描首点仍有饱和或峰值超软上限）",
                 "stopped": True}
            )
        if picked is not None:
            # 选定曝光下重读两轴一级峰位移，确认与 v3 口径一致
            _set_exposure(picked)
            zero_flat = _read_flat(picked)
            ref_x = _read_tilt_ref(slm, cam, 1)
            ref_y = _read_tilt_ref(slm, cam, 0)
            fo_x = _first_order_shift(ref_x, zero_flat)
            fo_y = _first_order_shift(ref_y, zero_flat)
            KV3.S1B._save_npy(out_root / "references" / "flat_at_picked.npy",
                              zero_flat.astype(np.uint16))
            KV3.S1B._save_npy(out_root / "references" / "tilt_reference_x.npy",
                              ref_x.astype(np.uint16))
            KV3.S1B._save_npy(out_root / "references" / "tilt_reference_y.npy",
                              ref_y.astype(np.uint16))
            payload["first_order"] = {"x": fo_x, "y": fo_y}
            payload["verdict"]["recommand_exposure_ms"] = float(picked)
            payload["verdict"]["reason"] = "通过：平场 sat=0、峰值在冻结带内、首点扫描帧 sat=0 且峰值 ≤ 软上限"
        _write_json(manifest_path, payload)
    except Exception as exc:
        payload["verdict"].update({"reason": f"异常中止：{exc}", "stopped": True})
        payload.setdefault("error", repr(exc))
        _write_json(manifest_path, payload)
        rc = 2
    else:
        rc = 0 if payload["verdict"]["recommand_exposure_ms"] is not None else 2
    finally:
        try:
            _sess_fp.close()
        except Exception:
            pass
        if slm is not None:
            try:
                slm.close()
                payload["device_release"]["slm_closed"] = True
            except Exception as exc:
                payload.setdefault("errors", []).append(f"slm_close: {exc!r}")
        if cam is not None:
            try:
                cam.close()
                payload["device_release"]["camera_closed"] = True
            except Exception as exc:
                payload.setdefault("errors", []).append(f"cam_close: {exc!r}")
        if lock is not None:
            try:
                lock.release()
                payload["device_release"]["lock_released"] = True
            except Exception as exc:
                payload.setdefault("errors", []).append(f"lock_release: {exc!r}")
        payload["finished"] = _iso()
        _write_json(manifest_path, payload)
        _write_json(out_root / "device_release.json", payload["device_release"])
    return rc


def _read_tilt_ref(slm: Any, cam: Any, axis_i: int) -> np.ndarray:
    """读倾斜参考相位帧（v3 ``_tilt_reference_phase`` 同口径）。"""
    phase = V3W._tilt_reference_phase(axis_i)
    KV3.S2B1._display(slm, phase, int(V3W.ENC_SCALE))
    time.sleep(KV3.DWELL_S)
    return np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="v4 低曝光重做实验——设备预检（只读不扫描）")
    p.add_argument("--device-released", action="store_true", help="用户已书面放行设备时必须显式给出")
    p.add_argument("--playbook-ack", action="store_true", help="确认已读取 P1 playbook")
    p.add_argument("--out", required=True, help="输出目录（须位于 data/debug 下）")
    p.add_argument("--exposures", type=str, default="0.028,0.026,0.024,0.022",
                   help="逗号分隔的曝光（ms）；按顺序试，第一个通过者即为选定")
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--cam-type", default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--wait-until-idle", type=float, default=900.0)
    p.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    args = p.parse_args(argv)

    if not args.device_released:
        print("拒绝：--device-released 未给出，用户书面放行前不得执行设备预检", file=sys.stderr)
        return 2

    exposures = [float(x) for x in args.exposures.split(",") if x.strip()]
    out_root = Path(args.out)
    resolved = out_root.resolve()
    debug_root = (REPO_ROOT / "data" / "debug").resolve()
    if debug_root not in resolved.parents and resolved != debug_root:
        print(f"拒绝：输出目录必须位于 data/debug/ 下：{resolved}", file=sys.stderr)
        return 2
    if resolved.exists() and any(resolved.iterdir()) and not (resolved / "probe_exposure_plan.json").is_file():
        print(f"拒绝：输出目录非空且不是本脚本先前产物：{resolved}", file=sys.stderr)
        return 2

    out_root.mkdir(parents=True, exist_ok=True)
    _LOG_FP = open(out_root / "probe_runtime.log", "w", encoding="utf-8", buffering=1)

    def _tee(*parts: Any) -> None:
        line = f"[{_iso()}] " + " ".join(str(x) for x in parts)
        print(line, flush=True)
        _LOG_FP.write(line + "\n")

    return run_probe(
        out_root,
        exposures,
        _tee=_tee,
        slm_number=args.slm_number,
        cam_type=args.cam_type,
        cam_id=args.cam_id,
        wait_until_idle_s=args.wait_until_idle,
        post_acquire_delay_s=args.post_acquire_delay_s,
        playbook_ack=args.playbook_ack,
    )


if __name__ == "__main__":
    raise SystemExit(main())
