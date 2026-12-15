"""旋转后调制预检（两遍 F0/F2/F3，判据 P1–P5，中心窗方案 1）。

预注册：docs/dev/plans/modulation_precheck_postrotation_prereg_20261214.md（9b2e22ca 冻结）。
--offline 只对历史帧干跑；--device 在用户放行后按冻结预注册采集（不改判据）。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# ---- 冻结常量（与预注册 §1、§3 一致，勿改）----
PANEL_H, PANEL_W = 1200, 1920
PANEL_CENTRE = (1320.0, 824.5)
PRECHECK_RADIUS = 360.0
EXPOSURE_CAP_MS = 0.1
FULL_SCALE = 4095.0
GATE_LO, GATE_HI = 0.05, 0.95  # P1
REPEAT_TOL = 0.05  # P2
ENERGY_TOL = 0.10  # P3，参考 1.0
BACK_LO, BACK_HI = 0.90, 1.10  # P4
R0_PAIR_TOL_PX = 2.0
CENTROID_HALF = 200
CENTROID_THR = 0.25
CURVE_RADII = (1, 2, 3, 5, 8, 12, 20)  # 方案 3 附录


def _f(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)


def centroid_near(f: np.ndarray, cx: float, cy: float, half: int, thr_frac: float) -> tuple[float, float]:
    """与 hwverify_s1b_discriminators_20261209._centroid_near 同口径。"""
    h, w = f.shape
    thr = thr_frac * f.max()
    y0, y1 = max(0, round(cy) - half), min(h, round(cy) + half + 1)
    x0, x1 = max(0, round(cx) - half), min(w, round(cx) + half + 1)
    sub = f[y0:y1, x0:x1]
    mask = sub >= thr
    if not mask.any():
        return math.nan, math.nan
    yy, xx = np.nonzero(mask)
    wgt = sub[mask]
    return x0 + float((xx * wgt).sum() / wgt.sum()), y0 + float((yy * wgt).sum() / wgt.sum())


def radial_hwhm(f: np.ndarray, x0: float, y0: float, rmax: int = 200) -> float:
    """F0 方位平均径向剖面（去中位数背景）首次降到峰值 50% 的半径。"""
    bg = float(np.median(f))
    h, w = f.shape
    ys, ye = max(0, int(y0) - rmax), min(h, int(y0) + rmax + 1)
    xs, xe = max(0, int(x0) - rmax), min(w, int(x0) + rmax + 1)
    sub = f[ys:ye, xs:xe] - bg
    yy, xx = np.mgrid[ys:ye, xs:xe]
    r = np.hypot(xx - x0, yy - y0)
    rb = np.floor(r).astype(int)
    sel = rb <= rmax
    prof = np.bincount(rb[sel], weights=sub[sel]) / np.maximum(np.bincount(rb[sel]), 1)
    half_level = 0.5 * prof[0]
    for i in range(1, prof.size):
        if prof[i] <= half_level:
            p0, p1 = prof[i - 1], prof[i]
            return float(i - 1 + (p0 - half_level) / (p0 - p1)) if p0 != p1 else float(i)
    return math.nan


def disk_ratio(num: np.ndarray, den: np.ndarray, x0: float, y0: float, r0: float) -> dict[str, float]:
    h, w = den.shape
    yy, xx = np.ogrid[0:h, 0:w]
    m = (xx - x0) ** 2 + (yy - y0) ** 2 <= r0**2
    raw = float(num[m].sum() / max(den[m].sum(), 1e-9))
    nb, db = num - np.median(num), den - np.median(den)
    bgsub = float(nb[m].sum() / max(db[m].sum(), 1e-9))
    return {"raw": raw, "bgsub": bgsub, "n_px": int(m.sum())}


def box_ratio(num: np.ndarray, den: np.ndarray, cx: int, cy: int, r: int) -> float:
    s = (slice(cy - r, cy + r + 1), slice(cx - r, cx + r + 1))
    return float(num[s].mean() / max(den[s].mean(), 1e-9))


def analyze_pass(f0: np.ndarray, f2: np.ndarray, f3: np.ndarray | None, exposure_ms: float | None) -> dict[str, Any]:
    f0, f2 = _f(f0), _f(f2)
    iy, ix = np.unravel_index(int(np.argmax(f0)), f0.shape)
    x0, y0 = centroid_near(f0, ix, iy, CENTROID_HALF, CENTROID_THR)
    r0 = radial_hwhm(f0, x0, y0)
    out: dict[str, Any] = {
        "f0_argmax": [int(ix), int(iy)],
        "centroid": [x0, y0],
        "R0_px": r0,
        "R": disk_ratio(f2, f0, x0, y0, r0),
        "E": float(f2.sum() / f0.sum()),
        "saturated_px": {"f0": int((f0 >= FULL_SCALE - 0.5).sum()), "f2": int((f2 >= FULL_SCALE - 0.5).sum())},
        "exposure_ms": exposure_ms,
        # 方案 2 / 3：只记录，不判定
        "appendix": {
            "scheme2_box_r2_at_argmax": box_ratio(f2, f0, int(ix), int(iy), 2),
            "scheme3_curve": {str(r): box_ratio(f2, f0, int(ix), int(iy), r) for r in CURVE_RADII},
        },
    }
    if f3 is not None:
        f3 = _f(f3)
        out["B"] = disk_ratio(f3, f0, x0, y0, r0)
        out["saturated_px"]["f3"] = int((f3 >= FULL_SCALE - 0.5).sum())
    else:
        out["B"] = None
    return out


def judge(passes: list[dict[str, Any]]) -> dict[str, Any]:
    chk: dict[str, Any] = {}
    rs = [p["R"]["raw"] for p in passes]
    chk["P1"] = all(GATE_LO < r < GATE_HI for r in rs)
    chk["P2"] = abs(rs[0] - rs[1]) <= REPEAT_TOL if len(rs) == 2 else None
    chk["P3"] = all(abs(p["E"] - 1.0) <= ENERGY_TOL for p in passes)
    bs = [p["B"]["raw"] if p["B"] else None for p in passes]
    chk["P4"] = None if None in bs else all(BACK_LO <= b <= BACK_HI for b in bs)
    exp_ok = all(p["exposure_ms"] is not None and p["exposure_ms"] <= EXPOSURE_CAP_MS for p in passes)
    chk["P5"] = exp_ok and all(v == 0 for p in passes for v in p["saturated_px"].values())
    r0s = [p["R0_px"] for p in passes]
    chk["R0_pair"] = abs(r0s[0] - r0s[1]) <= R0_PAIR_TOL_PX if len(r0s) == 2 else None

    if any(r >= GATE_HI for r in rs):
        verdict = "modulation_unconfirmed"
    elif any(v is None for v in chk.values()):
        verdict = "incomplete"  # 离线干跑缺 F3 / 第二遍时
    elif all(chk.values()):
        verdict = "PASS"
    else:
        verdict = "needs_decision"
    res = {"checks": chk, "verdict": verdict}
    if verdict == "PASS":
        res["R_post"] = float(np.mean(rs))
    return res


def offline(refdir: Path, exposure_ms: float | None) -> dict[str, Any]:
    f0 = np.load(refdir / "precheck_f0.npy")
    f2 = np.load(refdir / "precheck_f2.npy")
    f3p = refdir / "precheck_f3.npy"
    f3 = np.load(f3p) if f3p.exists() else None
    p = analyze_pass(f0, f2, f3, exposure_ms)
    return {
        "mode": "offline_dry_run",
        "note": "历史数据只作干跑校验，不作预注册 PASS/FAIL 依据（预注册 §4）",
        "refdir": str(refdir).replace("\\", "/"),
        "passes": [p],
        "judge": judge([p]),
    }


class SaturationStop(RuntimeError):
    """任一帧出现饱和像素：P5 硬门停手，不重试换参。"""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_helper(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load helper {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _save_frame(out_root: Path, rel: str, frame: np.ndarray, s1b: Any) -> dict[str, Any]:
    path = out_root / rel
    arr = np.asarray(frame, dtype=np.uint16)
    s1b._save_npy(path, arr)
    return {
        "file": rel.replace("\\", "/"),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "shape": [int(v) for v in arr.shape],
        "dtype": str(arr.dtype),
    }


def run_device(args: argparse.Namespace) -> int:
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.factory import require_drive_board_entry
    from ao_shaping.drivers.slm.santec import SLMDriveBoardError, Santec, SantecError
    from ao_shaping.tools.kernels.device_mutex import DeviceLock, wait_until_idle

    repo_root = Path(__file__).resolve().parents[2]
    s1b = _load_helper(
        "mp_s1b", repo_root / "scripts" / "slm" / "hwverify_s1b_discriminators_20261209.py"
    )
    s2b1 = _load_helper(
        "mp_s2b1", repo_root / "scripts" / "slm" / "hwverify_s2b_illumination_map_20261210.py"
    )
    hp = _load_helper(
        "mp_halfplane", repo_root / "scripts" / "slm" / "hwverify_halfplane_20261214.py"
    )

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    enc_scale = int(args.enc_scale) or 993
    initial_exposure_ms = float(args.exposure_ms)

    # 采前冻结配置（预注册 §1、§1.1、§3）：此后不修改。
    config: dict[str, Any] = {
        "schema": "modulation-precheck-postrotation-config/1",
        "frozen_at_utc": _utc(),
        "prereg": "docs/dev/plans/modulation_precheck_postrotation_prereg_20261214.md",
        "git_head": s1b._git_head(),
        "panel": [PANEL_H, PANEL_W],
        "panel_centre": list(PANEL_CENTRE),
        "disc_radius_px": PRECHECK_RADIUS,
        "phase": "disk(x>=cx) -> pi, else 0",
        "frame_order": ["F0_flat", "F2_stepped", "F3_flat"],
        "passes": 2,
        "initial_exposure_ms": initial_exposure_ms,
        "exposure_cap_ms": EXPOSURE_CAP_MS,
        "saturated_px_allowed": 0,
        "full_scale": FULL_SCALE,
        "encoding_scale": enc_scale,
        "measurement_window_scheme": 1,
        "centroid_half_px": CENTROID_HALF,
        "centroid_threshold_frac": CENTROID_THR,
        "R0_pair_tol_px": R0_PAIR_TOL_PX,
        "criteria": {
            "P1": f"{GATE_LO} < R < {GATE_HI} (each pass)",
            "P2": f"|R1 - R2| <= {REPEAT_TOL}",
            "P3": f"|E - 1.0| <= {ENERGY_TOL} (each pass)",
            "P4": f"{BACK_LO} <= B <= {BACK_HI} (each pass)",
            "P5": f"exposure <= {EXPOSURE_CAP_MS} ms and saturated_px == 0",
            "R0_pair": f"|R0_1 - R0_2| <= {R0_PAIR_TOL_PX} px",
        },
        "appendix_schemes_recorded_only": ["scheme2_box_r2_at_argmax", "scheme3_curve"],
        "devices": {
            "slm": {"slm_number": int(args.slm_number), "wavelength_nm": int(args.slm_wavelength)},
            "ccd": {"cam_type": str(args.cam_type), "cam_id": int(args.cam_id)},
            "laser_nm": 1064,
            "laser_touched": False,
        },
        "argv": sys.argv[1:],
    }
    s1b._write_json(out_root / "config.json", config)

    manifest: dict[str, Any] = {
        "schema": "modulation-precheck-device/1",
        "started_utc": _utc(),
        "git_head": s1b._git_head(),
        "argv": sys.argv[1:],
        "config": "config.json",
        "devices": {
            "slm": {"slm_number": int(args.slm_number), "wavelength_nm": int(args.slm_wavelength)},
            "ccd": {"cam_type": str(args.cam_type), "cam_id": int(args.cam_id)},
            "laser_nm": 1064,
            "laser_touched": False,
        },
        "occupancy": {},
        "device_lock": {"acquired_utc": None, "released_utc": None, "released": False},
        "passes": {},
        "verdict": None,
        "hard_fail": None,
    }

    lock: Any = None
    cam: Any = None
    slm: Any = None
    hard_fail: dict[str, Any] | None = None
    exit_code = 2

    def _write_manifest() -> None:
        s1b._write_json(out_root / "manifest.json", manifest)

    try:
        verdict = wait_until_idle(
            float(args.wait_until_idle),
            lock=DeviceLock.default(),
            own_paths=[Path(__file__).resolve()],
            slm_number=int(args.slm_number),
            cam_id=int(args.cam_id),
            cam_type=str(args.cam_type),
            exposure_ms=initial_exposure_ms,
        )
        if not verdict.ok or verdict.lock is None:
            hard_fail = {"kind": "device_not_idle", "reason": verdict.headline()}
            raise RuntimeError(f"设备未空闲: {verdict.headline()}")
        lock = verdict.lock
        manifest["device_lock"] = {
            "path": str(getattr(lock, "path", "")),
            "acquired_utc": _utc(),
            "wait_until_idle_s": float(args.wait_until_idle),
            "released_utc": None,
            "released": False,
            "holder": getattr(verdict, "holder", None),
            "verdict_reason": getattr(verdict, "reason", None),
        }
        manifest["occupancy"]["lock_started_utc"] = _utc()
        _write_manifest()

        if float(args.post_acquire_delay_s) > 0:
            print(f"holding lock {float(args.post_acquire_delay_s):.0f}s before opening devices")
            time.sleep(float(args.post_acquire_delay_s))

        cam = create_camera(
            str(args.cam_type),
            int(args.cam_id),
            exposure_time_ms=initial_exposure_ms,
            bit_depth=12,
            skip_sampling=False,
        )
        cam.open()
        manifest["occupancy"]["ccd_started_utc"] = _utc()

        slm = Santec(
            slm_number=int(args.slm_number),
            wavelength=int(args.slm_wavelength),
            video_mode=0,
        )
        try:
            slm.open()
        except SantecError as exc:
            code = getattr(exc, "code", None)
            kind = "physical_layer_stop_-10002" if code == -10002 else "slm_open_failed"
            hard_fail = {"kind": kind, "error_code": code, "error": str(exc)}
            raise
        manifest["occupancy"]["slm_started_utc"] = _utc()

        try:
            db_id = require_drive_board_entry(slm)
            manifest["drive_board"] = {"status": "ok", "drive_board_id": str(db_id)}
        except SLMDriveBoardError as exc:
            hard_fail = {"kind": "drive_board_real_fault", "error": str(exc)}
            raise

        phases = hp.build_precheck_phases(*PANEL_CENTRE, PRECHECK_RADIUS)
        dwell = float(s2b1.DWELL_S)

        # 先显示全平，再按 §1 定曝光（≤0.1 ms 硬上限；换曝光后弃 3 帧）。
        s2b1._display(slm, phases["flat"], enc_scale)
        time.sleep(dwell)
        exp_ms, _, tune = s2b1._tune_exposure(cam, initial_exposure_ms)
        manifest["exposure"] = {
            "initial_ms": initial_exposure_ms,
            "final_ms": float(exp_ms),
            "cap_ms": EXPOSURE_CAP_MS,
            "tune": tune,
        }
        _write_manifest()
        if float(exp_ms) > EXPOSURE_CAP_MS:
            hard_fail = {
                "kind": "exposure_over_cap",
                "exposure_ms": float(exp_ms),
                "cap_ms": EXPOSURE_CAP_MS,
            }
            raise RuntimeError(f"曝光 {exp_ms:.4f} ms 超过冻结上限 {EXPOSURE_CAP_MS} ms")
        for _ in range(3):
            cam.get_numpy_image(n_sample=1, skip_first=False)
        time.sleep(dwell)

        passes_res: list[dict[str, Any]] = []
        for p in (1, 2):
            frames: dict[str, np.ndarray] = {}
            for tag, key in (("f0", "flat"), ("f2", "stepped"), ("f3", "flat")):
                s2b1._display(slm, phases[key], enc_scale)
                time.sleep(dwell)
                frame = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
                rel = f"frames/pass{p}_{tag}.npy"
                meta = _save_frame(out_root, rel, frame, s1b)
                st = s1b._frame_stats(frame, FULL_SCALE)
                meta["peak"] = float(st["peak"])
                meta["saturated_px"] = int(st["saturated_px"])
                meta["exposure_ms"] = float(exp_ms)
                manifest.setdefault("frames", {})[f"pass{p}_{tag}"] = meta
                _write_manifest()
                frames[tag] = np.asarray(frame, dtype=np.float64)
                if int(st["saturated_px"]) != 0:
                    hard_fail = {
                        "kind": "saturation_nonzero",
                        "frame": rel,
                        "saturated_px": int(st["saturated_px"]),
                        "peak": float(st["peak"]),
                    }
                    raise SaturationStop(f"saturated_px={st['saturated_px']} in {rel}")

            res = analyze_pass(frames["f0"], frames["f2"], frames["f3"], float(exp_ms))
            passes_res.append(res)
            manifest["passes"][f"pass{p}"] = res
            _write_manifest()

        judged = judge(passes_res)
        manifest["judge"] = judged
        manifest["verdict"] = judged["verdict"]
        manifest["finished_utc"] = _utc()
        _write_manifest()
        if judged["verdict"] == "PASS":
            manifest["R_post"] = judged["R_post"]
            _write_manifest()
            exit_code = 0
        else:
            exit_code = 1
        return exit_code
    except SaturationStop as exc:
        manifest["hard_fail"] = hard_fail or {"kind": "saturation_nonzero"}
        manifest["error"] = str(exc)
        manifest["verdict"] = "hard_fail"
        _write_manifest()
        return 2
    except Exception as exc:  # noqa: BLE001
        if hard_fail is not None:
            manifest["hard_fail"] = hard_fail
            manifest["verdict"] = "hard_fail"
        else:
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            manifest["verdict"] = "error"
        manifest["finished_utc"] = _utc()
        _write_manifest()
        return exit_code if exit_code == 2 else 2
    finally:
        slm_closed = False
        cam_closed = False
        if slm is not None:
            try:
                slm.close()
                slm_closed = True
            except Exception as exc:  # noqa: BLE001
                manifest.setdefault("cleanup_errors", []).append(f"slm.close: {exc}")
        if cam is not None:
            try:
                cam.close()
                cam_closed = True
            except Exception as exc:  # noqa: BLE001
                manifest.setdefault("cleanup_errors", []).append(f"cam.close: {exc}")
        lock_released = False
        if lock is not None:
            try:
                lock.release()
                held = getattr(lock, "is_locked", None)
                held = held() if callable(held) else held
                lock_released = not bool(held)
            except Exception as exc:  # noqa: BLE001
                manifest.setdefault("cleanup_errors", []).append(f"lock.release: {exc}")
        released_utc = _utc()
        manifest["occupancy"]["released_utc"] = released_utc
        manifest["device_lock"]["released_utc"] = released_utc
        manifest["device_lock"]["released"] = bool(lock_released)
        manifest["cleanup"] = {
            "slm_closed": slm_closed,
            "camera_closed": cam_closed,
            "lock_released": bool(lock_released),
            "closed_normally": bool(slm_closed and cam_closed and lock_released),
        }
        manifest["finished_utc"] = manifest.get("finished_utc") or released_utc
        _write_manifest()
        if lock is not None or slm is not None or cam is not None:
            try:
                s1b._write_json(
                    out_root / "device_release.json",
                    {
                        "schema": "device-release/1",
                        "released_utc": released_utc,
                        "slm_closed": slm_closed,
                        "camera_closed": cam_closed,
                        "lock_released": bool(lock_released),
                        "lock_path": str(getattr(lock, "path", "")),
                        "run": str(out_root).replace("\\", "/"),
                    },
                )
            except Exception:  # noqa: BLE001
                pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", type=Path, default=None, help="含 precheck_f0/f2(/f3).npy 的目录")
    ap.add_argument("--device", action="store_true", help="按冻结预注册上设备采集两遍")
    ap.add_argument("--out", type=Path, default=None, help="上机模式输出目录")
    ap.add_argument("--exposure-ms", type=float, default=0.023)
    ap.add_argument("--enc-scale", type=int, default=0, help="0 => 993")
    ap.add_argument("--slm-number", type=int, default=1)
    ap.add_argument("--slm-wavelength", type=int, default=1064)
    ap.add_argument("--cam-type", type=str, default="daheng")
    ap.add_argument("--cam-id", type=int, default=0)
    ap.add_argument("--wait-until-idle", type=float, default=0.0)
    ap.add_argument("--post-acquire-delay-s", type=float, default=0.0)
    a = ap.parse_args()
    if a.device:
        if a.out is None:
            ap.error("--device requires --out")
        sys.exit(run_device(a))
    if a.offline is None:
        ap.error("either --offline DIR or --device --out DIR is required")
    res = offline(a.offline, a.exposure_ms)
    txt = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
