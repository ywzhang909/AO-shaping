# -*- coding: utf-8 -*-
"""机上公平对照：真实 transfer shaping 基线 vs 反演相位（cross / star，未见形状）。

本脚本只有两个子命令，判据在采集前冻结：

``capture``
    单机一次 open，取权威锁 → 设备序列号确认 → 光路探针 → 曝光窗口 →
    冻结全帧 E(0) → 每个形状显示两块已在建模车道落盘的实际驱动灰度盘
    （transfer = 真实迁移优化器输出，inverted = 反演输出）各采一帧 →
    回位平场漂移复核 → 释放锁。全部原始帧保存相机原始 dtype、全帧尺寸。

``analyse``
    只读 capture 产物：冻结判定（全帧 E(0) 分母 / 核心 CV / 目标 Pearson）
    与扣减诊断（扣台基与零级）并列写出；三指标联合裁定，绝不单看 EE_ROI。

用法（仓库根，项目 .venv）::

    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_bench_verify_20261210.py capture --dry-run
    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_bench_verify_20261210.py capture
    .\\.venv\\Scripts\\python.exe scripts/slm/target_phase_bench_verify_20261210.py analyse --run-dir <dir>

``--dry-run`` 只走 stub 设备，不占设备、不取锁、不写真实测量证据。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

logger = logging.getLogger("target_phase_bench_verify")

TASK_DIR = ROOT / "data/debug/target_phase_bench_capture_20261209"
DEFAULT_PLATES = ROOT / "data/debug/target_phase_inversion_20261210/phases_bench"
DEFAULT_TARGETS = TASK_DIR / "phases"
REPO_BENCH_LOCK = ROOT / "bench.lock"

SHAPES = ("cross", "star")
SIDES = ("transfer", "inverted")
EXPECTED_SLM_SN = "22030108"
EXPECTED_CAM_SN = "FJB24112232"
FULL_SCALE_12BIT = 4095.0
PEAK_MIN = 2000.0
PEAK_MAX = 3600.0
MAX_EXPOSURE_TRIES = 8
ZERO_ORDER_RADIUS_PX = 40.0
DRIFT_LIMIT_PX = 15.0
EXPOSURE_MIN_MS = 0.01
EXPOSURE_MAX_MS = 2.0


class VerifyStop(RuntimeError):
    """数据质量门 / 设备门触发的停手（不是形状质量判据）。"""


# --------------------------------------------------------------------------- #
# 通用小工具
# --------------------------------------------------------------------------- #
def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _set_exposure(cam: Any, ms: float) -> float:
    ms = float(ms)
    if hasattr(cam, "reset_exposure_time"):
        cam.reset_exposure_time(ms)
    elif hasattr(cam, "set_exposure_time"):
        cam.set_exposure_time(ms)
    else:  # pragma: no cover
        raise VerifyStop("相机不支持设置曝光")
    return float(cam.get_exposure_time_ms())


def _read_frame(cam: Any) -> np.ndarray:
    return np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False)).copy()


def _saturation_count(frame: np.ndarray, full_scale: float) -> int:
    return int((np.asarray(frame) >= float(full_scale)).sum())


def _measure_spot(frame: np.ndarray) -> Any:
    from ao_shaping.utils.image.frame_analysis import measure_spot

    return measure_spot(frame)


def _sample_window(frame: np.ndarray, camera_xy: np.ndarray) -> np.ndarray:
    xi = camera_xy[..., 0].astype(int)
    yi = camera_xy[..., 1].astype(int)
    return frame[yi, xi]


def _peak_xy(frame: np.ndarray) -> tuple[float, float]:
    """0 级位置用全局最大值定位，不能用相机几何中心。"""
    iy, ix = np.unravel_index(int(np.argmax(np.asarray(frame))), np.asarray(frame).shape[:2])
    return float(ix), float(iy)


def _sn_of(device: Any) -> str | None:
    for attr in ("serial_number", "_serial_number", "sn", "serial"):
        v = getattr(device, attr, None)
        if v:
            return str(v)
    return None


def _sentinel(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    return {"exists": True, "sha256": _sha256(path), "mtime_utc": _utc()}


def _sentinel_changed(base: dict[str, Any], path: Path) -> bool:
    cur = _sentinel(path)
    if not base.get("exists") and not cur.get("exists"):
        return False
    return base.get("sha256") != cur.get("sha256")


# --------------------------------------------------------------------------- #
# 输入冻结校验
# --------------------------------------------------------------------------- #
def _validate_one_dir(plates_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = plates_dir / "manifest.json"
    if not manifest_path.exists():
        raise VerifyStop(f"缺少相位盘 manifest: {manifest_path}")
    plate_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = plate_manifest.get("files", {})
    plates: dict[str, dict[str, Any]] = {}
    hashes: set[str] = set()
    for shape in SHAPES:
        for side in SIDES:
            name = f"{shape}_{side}_gray993.npy"
            p = plates_dir / name
            if not p.exists():
                raise VerifyStop(f"缺少相位盘: {p}")
            arr = np.load(p, allow_pickle=False)
            expected = entries.get(name, {})
            digest = _sha256(p)
            if expected and expected.get("sha256") and expected["sha256"] != digest:
                raise VerifyStop(f"相位盘 sha256 漂移: {name}")
            if arr.dtype != np.uint16 or arr.shape != (args.panel_h, args.panel_w):
                raise VerifyStop(f"相位盘规格不符: {name} {arr.dtype} {arr.shape}")
            if arr.min() < 0 or arr.max() > 993:
                raise VerifyStop(f"相位盘灰度越界（0..993）: {name} max={arr.max()}")
            if digest in hashes:
                raise VerifyStop(f"相位盘互异校验失败: {name} 与另一盘 sha256 相同")
            hashes.add(digest)
            plates[f"{shape}/{side}"] = {
                "path": str(p), "file": name, "sha256": digest,
                "source": expected.get("source"), "target_shape": expected.get("target_shape"),
                "dtype": str(arr.dtype), "shape": list(arr.shape),
                "gray_min": int(arr.min()), "gray_max": int(arr.max()),
            }

    camera_xy_path = args.targets_dir / "camera_xy.npy"
    if not camera_xy_path.exists():
        raise VerifyStop(f"缺少采样网格: {camera_xy_path}")
    camera_xy = np.load(camera_xy_path, allow_pickle=False)
    targets: dict[str, dict[str, Any]] = {}
    for shape in SHAPES:
        p = args.targets_dir / f"{shape}_seed.npz"
        if not p.exists():
            raise VerifyStop(f"缺少目标掩膜: {p}")
        z = np.load(p, allow_pickle=True)
        target = np.asarray(z["target"], dtype=np.float32)
        if target.shape != camera_xy.shape[:2]:
            raise VerifyStop(f"目标掩膜与采样网格不一致: {shape}")
        targets[shape] = {
            "path": str(p), "sha256": _sha256(p), "target_shape": list(target.shape),
        }
    return {
        "plates": plates, "targets": targets,
        "camera_xy": {"path": str(camera_xy_path), "sha256": _sha256(camera_xy_path),
                      "shape": list(camera_xy.shape)},
        "plate_manifest": str(manifest_path),
    }


def _validate_inputs(args: argparse.Namespace) -> dict[str, Any]:
    """多半径：每个相位盘目录一个 tag；共享目标掩膜与采样网格，只校验一次。"""
    out: dict[str, Any] = {"radii": {}}
    seen: set[str] = set()
    shared: dict[str, Any] | None = None
    for plates_dir in args.plates_dirs:
        tag = plates_dir.name
        if tag in seen:
            raise VerifyStop(f"相位盘目录 tag 重复: {tag}")
        seen.add(tag)
        one = _validate_one_dir(plates_dir, args)
        if shared is None:
            shared = {k: v for k, v in one.items() if k != "plates"}
        out["radii"][tag] = {
            "plates": one["plates"], "plate_manifest": one["plate_manifest"],
            "selected_radius": json.loads(
                (plates_dir / "manifest.json").read_text(encoding="utf-8"))
            .get("meta", {}).get("selected_radius"),
            "directory": str(plates_dir),
        }
    assert shared is not None
    out.update(shared)
    return out


# --------------------------------------------------------------------------- #
# stub 设备（仅 dry-run）
# --------------------------------------------------------------------------- #
class _FakeCam:
    def __init__(self, shape: tuple[int, int] = (1944, 2592)) -> None:
        self.shape = shape
        self._exposure = 0.12
        self.serial_number = EXPECTED_CAM_SN
        self._seed = 0
        self.modulation = 0

    def reset_exposure_time(self, ms: float) -> None:
        self._exposure = float(ms)

    def get_exposure_time_ms(self) -> float:
        return self._exposure

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        self._seed += 1
        rng = np.random.default_rng(1234 + self._seed)
        img = rng.integers(0, 40, size=self.shape, dtype=np.uint16)
        yy, xx = np.mgrid[0:self.shape[0], 0:self.shape[1]]
        offset = 40 if self.modulation else 0
        img[((yy - 1000 - offset) ** 2 + (xx - 1300) ** 2) < 2500] = 2800
        return img


class _FakeSLM:
    def __init__(self, cam: _FakeCam, panel: tuple[int, int]) -> None:
        self.serial_number = EXPECTED_SLM_SN
        self.panel = panel
        self._cam = cam

    def create_phase_from_array(self, phase: np.ndarray) -> np.ndarray:
        # stub：只提供一个非零灰度，让 display_data 把 stub 相机切到「已调制」态。
        return np.full(self.panel, 100, dtype=np.uint16)

    def display_data(self, gray: np.ndarray, *args: Any, **kwargs: Any) -> None:
        self._cam.modulation = int(np.asarray(gray).max())

    def require_drive_board(self) -> None:
        return None


# --------------------------------------------------------------------------- #
# 采集
# --------------------------------------------------------------------------- #
def _determine_exposure(cam: Any, slm: Any, args: argparse.Namespace,
                        gray_zero: np.ndarray) -> tuple[float, np.ndarray, dict[str, Any]]:
    """0 相位平场峰值落 [2000,3600] 且饱和=0，失败即停手。"""
    full_scale = float(2 ** int(args.bit_depth) - 1)
    exposure = float(args.exposure_start)
    diag: dict[str, Any] = {"peak_target": [PEAK_MIN, PEAK_MAX], "full_scale": full_scale,
                            "attempts": []}
    flat: np.ndarray | None = None
    for _ in range(MAX_EXPOSURE_TRIES):
        exposure = min(max(_set_exposure(cam, exposure), EXPOSURE_MIN_MS), EXPOSURE_MAX_MS)
        slm.display_data(gray_zero)
        time.sleep(float(args.settle_s))
        flat = _read_frame(cam)
        peak = float(flat.max())
        sat = _saturation_count(flat, full_scale)
        diag["attempts"].append({"exposure_ms": exposure, "peak": peak, "saturated": sat})
        if sat == 0 and PEAK_MIN <= peak <= PEAK_MAX:
            diag["chosen_ms"] = exposure
            diag["peak"] = peak
            diag["saturated"] = sat
            return exposure, flat, diag
        if peak <= 0:
            raise VerifyStop("平场无光：曝光调整无法收敛")
        ratio = min(max(2500.0 / peak, 0.4), 2.5)
        exposure = min(max(exposure * ratio, EXPOSURE_MIN_MS), EXPOSURE_MAX_MS)
    raise VerifyStop(f"曝光窗口未在 {MAX_EXPOSURE_TRIES} 次内收敛: {diag['attempts']}")


def _freeze_denominators(flat: np.ndarray, camera_xy: np.ndarray,
                         targets_dir: Path) -> dict[str, Any]:
    total = float(np.asarray(flat, dtype=np.float64).sum())
    spot = _measure_spot(flat)
    cx, cy = float(spot.centroid_x), float(spot.centroid_y)
    sampled = _sample_window(flat, camera_xy)
    from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective

    flat_core_mean_by_shape: dict[str, float] = {}
    for shape in SHAPES:
        z = np.load(targets_dir / f"{shape}_seed.npz", allow_pickle=True)
        obj = ShapeObjective(np.asarray(z["target"], dtype=np.float32))
        vals = sampled[obj.core]
        if vals.size == 0:
            raise VerifyStop(f"核心区为空: {shape}")
        flat_core_mean_by_shape[shape] = float(vals.mean())
    yy, xx = np.mgrid[0:flat.shape[0], 0:flat.shape[1]]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= ZERO_ORDER_RADIUS_PX ** 2
    zero = float(np.asarray(flat, dtype=np.float64)[disc].sum())
    return {
        "total_energy": total,
        "ee_roi_denominator": total,
        "core_cv_denominator": "core_mean_per_shape",
        "flat_core_mean_by_shape": flat_core_mean_by_shape,
        "zero_order_energy": zero,
        "zero_order_radius_px": ZERO_ORDER_RADIUS_PX,
        "zero_order_fraction": zero / total if total > 0 else 0.0,
        "flat_centroid_xy": [cx, cy],
        "flat_peak_xy": list(_peak_xy(flat)),
        "frozen_at_utc": _utc(),
        "note": ("EE_ROI 分母=采集开始时冻结的全帧总能量 E(0)，不回退；"
                 "核心 CV 分母=各形状 objective.core 掩膜内平场均值；"
                 "零级盘以冻结平场质心为心、半径 40 px。"),
    }


def _save_frame(frame: np.ndarray, out_dir: Path, rel: str, extra: dict[str, Any],
                manifest: dict[str, Any]) -> None:
    p = out_dir / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, frame, allow_pickle=False)
    manifest["frames"][rel] = {
        "sha256": _sha256(p), "bytes": int(p.stat().st_size),
        "shape": list(frame.shape), "dtype": str(frame.dtype),
        "min": int(frame.min()), "max": int(frame.max()),
        "full_frame_sum": float(np.asarray(frame, dtype=np.float64).sum()),
        **extra,
    }


def _capture(args: argparse.Namespace) -> None:
    inputs = _validate_inputs(args)
    out_dir: Path = args.out_dir or (TASK_DIR / f"verify_{_utc().replace(':', '').replace('-', '')}Z")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "task": "target_phase_bench_verify_20261210",
        "generated_at_utc": _utc(),
        "dry_run": bool(args.dry_run),
        "inputs": inputs,
        "exposure": {}, "frozen_denominators": None, "frames": {},
        "probe": None, "drift": None, "device": {}, "timeline": [],
        "capture_complete": False,
    }
    _atomic_json(out_dir / "capture_manifest.json", manifest)

    lock: Any = None
    if args.dry_run:
        cam: Any = _FakeCam()
        slm: Any = _FakeSLM(cam, (args.panel_h, args.panel_w))
        stack = None
        manifest["device"]["sn"] = {"slm": slm.serial_number, "cam": cam.serial_number,
                                    "status": "stub"}
    else:
        from contextlib import ExitStack

        from ao_shaping.drivers.ccd.common import create_camera
        from ao_shaping.drivers.slm.factory import require_drive_board_entry
        from ao_shaping.drivers.slm.santec import Santec
        from ao_shaping.tools.kernels.device_mutex import DeviceLock
        from ao_shaping.tools.slm.transfer.hardware import opened_device

        lock = DeviceLock.default("bench")
        if not lock.acquire(timeout=float(args.lock_timeout)):
            raise VerifyStop(f"权威台架锁获取失败: {lock.holder()}")
        manifest["timeline"].append({"utc": _utc(), "event": "lock_acquired",
                                     "path": str(lock.path)})
        manifest["device"]["bench_lock_sentinel"] = _sentinel(REPO_BENCH_LOCK)
        if _sentinel_changed(manifest["device"]["bench_lock_sentinel"], REPO_BENCH_LOCK):
            raise VerifyStop("并发哨兵 bench.lock 在锁获取期间变化")
        stack = ExitStack()
        try:
            cam = stack.enter_context(opened_device(create_camera(
                args.cam_type, args.cam_id, exposure_time_ms=float(args.exposure_start),
                bit_depth=int(args.bit_depth)), attempts=3, delay_seconds=1.0))
            slm = stack.enter_context(opened_device(Santec(
                slm_number=int(args.slm_number), wavelength=int(args.slm_wavelength),
                video_mode=0), attempts=1))
            manifest["timeline"].append({"utc": _utc(), "event": "devices_opened_once"})
            sn = {"slm": _sn_of(slm), "cam": _sn_of(cam)}
            manifest["device"]["sn"] = sn
            if sn["slm"] != EXPECTED_SLM_SN or sn["cam"] != EXPECTED_CAM_SN:
                raise VerifyStop(f"设备序列号确认失败: {sn}")
            require_drive_board_entry(slm)
        except Exception:
            if stack is not None:
                stack.close()
            if lock is not None:
                lock.release()
            raise

    try:
        gray_zero = np.zeros((args.panel_h, args.panel_w), dtype=np.uint16)
        full_scale = float(2 ** int(args.bit_depth) - 1)

        # 阶段 1：光路探针（已知离焦相位，验证面板确实调制）。
        dark_exp = _set_exposure(cam, args.exposure_dark)
        dark = _read_frame(cam)
        _save_frame(dark, out_dir, "probe/00_dark_pedestal.npy", {
            "role": "dark", "exposure_ms": dark_exp, "beam_blocked": False,
            "note": "无软件快门/激光控制；最短曝光下限帧，非验证暗场",
        }, manifest)
        exposure, flat_probe, exposure_diag = _determine_exposure(cam, slm, args, gray_zero)
        manifest["exposure"] = exposure_diag
        _save_frame(flat_probe, out_dir, "probe/01_flat.npy", {
            "role": "flat", "exposure_ms": exposure, "peak": float(flat_probe.max()),
            "saturated": _saturation_count(flat_probe, full_scale),
        }, manifest)

        from ao_shaping.tools.kernels.bench_kernels import zernike_panel

        probe_rad = zernike_panel(
            {(2, 0): float(args.probe_amplitude)}, int(args.probe_radius),
            (int(args.panel_w / 2), int(args.panel_h / 2)),
            (args.panel_h, args.panel_w))
        probe_gray = np.ascontiguousarray(slm.create_phase_from_array(
            np.asarray(probe_rad, dtype=np.float64)))
        slm.display_data(probe_gray)
        time.sleep(float(args.settle_s))
        probe_frame = _read_frame(cam)
        _save_frame(probe_frame, out_dir, "probe/02_z4_defocus.npy", {
            "role": "probe", "exposure_ms": exposure,
            "written_phase_sha256": _sha256_array(probe_gray),
            "probe_amplitude_rad": float(args.probe_amplitude),
            "probe_radius_px": int(args.probe_radius),
        }, manifest)
        s_flat, s_probe = _measure_spot(flat_probe), _measure_spot(probe_frame)
        centroid_delta = float(np.hypot(s_probe.centroid_x - s_flat.centroid_x,
                                        s_probe.centroid_y - s_flat.centroid_y))
        peak_ratio = float(probe_frame.max() / max(float(flat_probe.max()), 1.0))
        probe_pass = bool(centroid_delta > 1.0 or peak_ratio < 0.97)
        manifest["probe"] = {
            "centroid_delta_px": centroid_delta, "peak_ratio": peak_ratio,
            "pass": probe_pass,
            "note": "已知离焦相位两帧可分辨即视为面板调制；beam_blocked=false",
        }
        _atomic_json(out_dir / "optical_path_record.json", {
            "generated_at_utc": manifest["generated_at_utc"],
            "device": manifest["device"], "probe": manifest["probe"],
            "exposure": manifest["exposure"],
        })
        if not probe_pass:
            raise VerifyStop("光路探针无可测差异 → 停手")
        manifest["timeline"].append({"utc": _utc(), "event": "probe_pass"})

        # 阶段 2：冻结分母（在任何形状帧之前写入 manifest）。
        camera_xy = np.load(args.targets_dir / "camera_xy.npy", allow_pickle=False)
        _set_exposure(cam, exposure)
        slm.display_data(gray_zero)
        time.sleep(float(args.settle_s))
        e0 = _read_frame(cam)
        _save_frame(e0, out_dir, "flat_e0.npy", {
            "role": "frozen_e0", "exposure_ms": exposure,
            "peak": float(e0.max()), "saturated": _saturation_count(e0, full_scale),
        }, manifest)
        frozen = _freeze_denominators(e0, camera_xy, args.targets_dir)
        manifest["frozen_denominators"] = frozen
        _atomic_json(out_dir / "capture_manifest.json", manifest)
        manifest["timeline"].append({"utc": _utc(), "event": "denominators_frozen"})

        # 阶段 3：多半径 × 形状 × 两侧交错重复。每形状同一目标掩膜、同一曝光。
        radius_tags = list(inputs["radii"])
        for rep in range(int(args.repeats)):
            for tag in radius_tags:
                plates = inputs["radii"][tag]["plates"]
                for shape in SHAPES:
                    for side in SIDES:
                        if manifest["device"].get("bench_lock_sentinel") and _sentinel_changed(
                                manifest["device"]["bench_lock_sentinel"], REPO_BENCH_LOCK):
                            raise VerifyStop("并发哨兵 bench.lock 在采帧期间变化 → 停手")
                        info = plates[f"{shape}/{side}"]
                        gray = np.load(info["path"], allow_pickle=False)
                        slm.display_data(np.ascontiguousarray(gray))
                        time.sleep(float(args.settle_s))
                        frame = _read_frame(cam)
                        rel = f"{tag}_{shape}_{side}_r{rep:02d}.npy"
                        _save_frame(frame, out_dir, rel, {
                            "role": side, "shape": shape, "exposure_ms": exposure,
                            "radius_tag": tag, "repeat_index": rep,
                            "peak": float(frame.max()),
                            "saturated": _saturation_count(frame, full_scale),
                            "written_phase_sha256": info["sha256"],
                            "written_phase_file": info["file"],
                            "written_phase_source": info["source"],
                            "peak_xy": list(_peak_xy(frame)),
                        }, manifest)
                        manifest["timeline"].append({"utc": _utc(), "event": "frame",
                                                     "file": rel, "radius_tag": tag,
                                                     "repeat": rep, "shape": shape, "side": side})
                    if rep == 0:
                        fa = np.asarray(np.load(out_dir / f"{tag}_{shape}_transfer_r00.npy"), dtype=np.float64)
                        fb = np.asarray(np.load(out_dir / f"{tag}_{shape}_inverted_r00.npy"), dtype=np.float64)
                        mad = float(np.abs(fa - fb).mean())
                        distinct = bool(plates[f"{shape}/transfer"]["sha256"] !=
                                        plates[f"{shape}/inverted"]["sha256"])
                        ok = bool(distinct and mad > 1.0)
                        manifest.setdefault("distinctness", {})[f"{tag}/{shape}"] = {
                            "phase_sha256_distinct": distinct,
                            "frame_mean_abs_diff": mad, "pass": ok,
                        }
                        if not ok:
                            raise VerifyStop(f"{tag}/{shape} 两侧相位/帧互异校验失败 mad={mad}")
            _atomic_json(out_dir / "capture_manifest.json", manifest)

        # 阶段 4：回位平场漂移复核（>15px 停手）。
        _set_exposure(cam, exposure)
        slm.display_data(gray_zero)
        time.sleep(float(args.settle_s))
        post = _read_frame(cam)
        _save_frame(post, out_dir, "flat_post.npy", {
            "role": "drift_post", "exposure_ms": exposure,
            "peak": float(post.max()), "saturated": _saturation_count(post, full_scale),
        }, manifest)
        s_post = _measure_spot(post)
        drift = float(np.hypot(s_post.centroid_x - s_flat.centroid_x,
                               s_post.centroid_y - s_flat.centroid_y))
        manifest["drift"] = {"centroid_delta_px": drift, "limit_px": DRIFT_LIMIT_PX,
                             "pass": bool(drift <= DRIFT_LIMIT_PX)}
        if not manifest["drift"]["pass"]:
            raise VerifyStop(f"回位平场漂移 {drift:.2f}px > {DRIFT_LIMIT_PX}px")
        manifest["capture_complete"] = True
        manifest["timeline"].append({"utc": _utc(), "event": "capture_complete"})
    finally:
        if stack is not None:
            stack.close()
        if lock is not None:
            lock.release()
            manifest["timeline"].append({"utc": _utc(), "event": "lock_released"})
        _atomic_json(out_dir / "capture_manifest.json", manifest)

    logger.info("采集完成: %s", out_dir)
    print(json.dumps({"out_dir": str(out_dir), "capture_complete": True,
                      "exposure_ms": exposure}, ensure_ascii=False))


# --------------------------------------------------------------------------- #
# 分析
# --------------------------------------------------------------------------- #
def _metric_row(frame: np.ndarray, camera_xy: np.ndarray, targets_dir: Path,
                shape: str, frozen: dict[str, Any], dark: np.ndarray | None) -> dict[str, Any]:
    from ao_shaping.algorithm.signal_processing.multishape_objective import (
        ShapeObjective, image_metrics,
    )

    z = np.load(targets_dir / f"{shape}_seed.npz", allow_pickle=True)
    obj = ShapeObjective(np.asarray(z["target"], dtype=np.float32))
    sampled = np.asarray(_sample_window(frame, camera_xy), dtype=np.float64)
    m = image_metrics(sampled, obj)
    e0 = float(frozen["ee_roi_denominator"])
    if not np.isfinite(e0) or e0 <= 0:
        raise VerifyStop("冻结全帧 E(0) 缺失或非法，禁止回退")

    # 冻结判定：窗内按冻结全帧 E(0) 归一；CV/Pearson 原样来自 image_metrics。
    verdict = {
        "ee_roi_frozen_e0": float(sampled[obj.box].sum() / e0),
        "ee_roi_frame_own": float(m["ee_roi"]),  # 诊断，不参与判定
        "core_cv": float(m["cv"]) if m["cv"] is not None else None,
        "core_mean": float(m["mean"]),
        "target_pearson": float(m["target_pearson"]) if m["target_pearson"] is not None else None,
    }

    # 扣减诊断（不构成翻案）：扣台基 + 冻结零级盘，仅列在诊断表。
    pedestal = float(np.median(dark)) if dark is not None else float(np.percentile(frame, 1))
    diag_img = sampled - pedestal
    cx, cy = frozen["flat_centroid_xy"]
    # 实际坐标差直接由 camera_xy 提供，避免任何中心假设。
    disc = ((camera_xy[..., 0] - cx) ** 2 + (camera_xy[..., 1] - cy) ** 2 <=
            frozen["zero_order_radius_px"] ** 2)
    diag_img[disc] = 0.0
    diag_img = np.clip(diag_img, 0, None)
    dm = image_metrics(diag_img, obj)
    diagnosis = {
        "pedestal_counts": pedestal,
        "zero_order_radius_px": float(frozen["zero_order_radius_px"]),
        "ee_roi_frozen_e0": float(diag_img[obj.box].sum() / e0),
        "core_cv": float(dm["cv"]) if dm["cv"] is not None else None,
        "target_pearson": float(dm["target_pearson"]) if dm["target_pearson"] is not None else None,
    }

    # 位移：全局峰值 + 扣零级后的质心，禁止原始质心。
    peak_xy = _peak_xy(frame)
    w = np.clip(diag_img, 0, None)
    tot = float(w.sum())
    if tot > 0:
        cx_s = float((w * camera_xy[..., 0]).sum() / tot)
        cy_s = float((w * camera_xy[..., 1]).sum() / tot)
    else:
        cx_s = cy_s = None
    infeasible = [k for k, v in verdict.items() if v is None]
    return {
        "verdict": verdict, "diagnosis": diagnosis,
        "displacement": {"peak_xy": list(peak_xy),
                         "centroid_xy_zero_order_subtracted": [cx_s, cy_s],
                         "note": "位移只用峰值位置或扣零级质心，不用原始质心"},
        "metric_infeasible": infeasible,
    }


def _shape_verdict(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """三指标联合裁定：inverted 相对 transfer 的优劣。"""
    def val(row: dict[str, Any], key: str) -> float | None:
        v = row["verdict"].get(key)
        return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None

    keys = ("ee_roi_frozen_e0", "core_cv", "target_pearson")
    delta: dict[str, float | None] = {}
    for k in keys:
        av, bv = val(a, k), val(b, k)
        delta[k] = (bv - av) if (av is not None and bv is not None) else None
    ee, cv, pear = (delta[k] for k in keys)
    if any(v is None for v in (ee, cv, pear)):
        label = "metric_infeasible"
    elif ee > 0 and cv < 0 and pear > 0:
        label = "inverted_wins_joint"
    elif ee < 0 and cv > 0 and pear < 0:
        label = "transfer_wins_joint"
    else:
        label = "mixed_no_joint_winner"
    return {"delta_inverted_minus_transfer": delta, "verdict": label,
            "rule": "EE_ROI↑ 且 核心CV↓ 且 目标Pearson↑ 才判 inverted 胜；三指标联合，绝不单看 EE_ROI"}


def _analyse(args: argparse.Namespace) -> None:
    run_dir: Path = args.run_dir
    mp = run_dir / "capture_manifest.json"
    if not mp.exists():
        raise VerifyStop(f"缺少采集 manifest: {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if "radii" in manifest.get("inputs", {}):
        return _analyse_multi(args, manifest)
    if not manifest.get("capture_complete"):
        raise VerifyStop("采集未完成（capture_complete=false），拒绝分析")
    frozen = manifest.get("frozen_denominators")
    e0_raw = frozen.get("ee_roi_denominator") if frozen else None
    if not (isinstance(e0_raw, (int, float)) and math.isfinite(float(e0_raw))
            and float(e0_raw) > 0):
        raise VerifyStop("冻结分母缺失或非法，禁止回退到窗内/逐帧分母")

    camera_xy = np.load(args.targets_dir / "camera_xy.npy", allow_pickle=False)
    dark = None
    if "probe/00_dark_pedestal.npy" in manifest["frames"]:
        dark = np.load(run_dir / "probe/00_dark_pedestal.npy", allow_pickle=False)
    out: dict[str, Any] = {
        "run_dir": str(run_dir), "analysed_at_utc": _utc(),
        "frozen_e0": frozen["ee_roi_denominator"],
        "frozen_denominators": frozen,
        "exposure_ms": manifest["exposure"].get("chosen_ms"),
        "shapes": {}, "reference": {},
    }
    verdict_labels: list[str] = []
    for shape in SHAPES:
        a = _metric_row(np.load(run_dir / f"{shape}_transfer.npy"), camera_xy,
                        args.targets_dir, shape, frozen, dark)
        b = _metric_row(np.load(run_dir / f"{shape}_inverted.npy"), camera_xy,
                        args.targets_dir, shape, frozen, dark)
        j = _shape_verdict(a, b)
        # 0 相位参考：证明单看 EE_ROI 会误判（0 相位通常最高）。
        ref = _metric_row(np.load(run_dir / "flat_e0.npy"), camera_xy,
                          args.targets_dir, shape, frozen, dark)
        out["shapes"][shape] = {
            "transfer": a, "inverted": b, "joint": j,
            "settlement": (
                f"冻结判定保持 {j['verdict']}；扣减诊断 EE "
                f"{b['diagnosis']['ee_roi_frozen_e0']:.6f} vs "
                f"{a['diagnosis']['ee_roi_frozen_e0']:.6f}，不构成翻案"),
        }
        out["reference"][shape] = {
            "zero_phase_ee_roi_frozen_e0": ref["verdict"]["ee_roi_frozen_e0"],
            "note": "0 相位帧可作为最高 EE_ROI 的反例，故 EE_ROI 绝不单独判定",
        }
        verdict_labels.append(j["verdict"])

    consistent = (len(set(verdict_labels)) == 1 and
                  verdict_labels[0] in ("inverted_wins_joint", "transfer_wins_joint"))
    out["cross_shape_generalization"] = {
        "per_shape": verdict_labels, "consistent": bool(consistent),
        "note": "一致 = 两个未见形状给出同一联合裁定；mixed / infeasible 均不算一致",
    }
    out["verdict_summary"] = (
        "两种未见形状联合裁定一致: " + verdict_labels[0] if consistent else
        "两种未见形状未给出一致的联合裁定: " + ", ".join(verdict_labels))
    _atomic_json(run_dir / "analysis.json", out)
    _figures(out, run_dir)
    print(json.dumps({"analysis": str(run_dir / "analysis.json"),
                      "verdict_summary": out["verdict_summary"]}, ensure_ascii=False))


METRIC_KEYS = ("ee_roi_frozen_e0", "core_cv", "target_pearson")


def _row_stats(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """逐重复统计：只报实测均值 / 波动 / SEM，不编造 MDE 或显著性。"""
    out: dict[str, dict[str, float | None]] = {}
    for key in METRIC_KEYS:
        vals = [r["verdict"].get(key) for r in rows]
        a = np.asarray([v for v in vals if isinstance(v, (int, float))
                        and np.isfinite(float(v))], dtype=float)
        if a.size == 0:
            out[key] = {"mean": None, "sd": None, "sem": None,
                        "min": None, "max": None, "n": 0}
        else:
            sd = float(a.std(ddof=1)) if a.size > 1 else None
            out[key] = {
                "mean": float(a.mean()), "sd": sd,
                "sem": (sd / math.sqrt(a.size)) if sd is not None else None,
                "min": float(a.min()), "max": float(a.max()), "n": int(a.size),
            }
    return out


def _analyse_multi(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    """多半径 × 交错重复分析：裁定只用重复均值；逐帧差值与波动全部留档。"""
    run_dir: Path = args.run_dir
    if not manifest.get("capture_complete"):
        raise VerifyStop("采集未完成（capture_complete=false），拒绝分析")
    frozen = manifest.get("frozen_denominators")
    e0_raw = frozen.get("ee_roi_denominator") if frozen else None
    if not (isinstance(e0_raw, (int, float)) and math.isfinite(float(e0_raw))
            and float(e0_raw) > 0):
        raise VerifyStop("冻结分母缺失或非法，禁止回退到窗内/逐帧分母")
    camera_xy = np.load(args.targets_dir / "camera_xy.npy", allow_pickle=False)
    dark = None
    if "probe/00_dark_pedestal.npy" in manifest["frames"]:
        dark = np.load(run_dir / "probe/00_dark_pedestal.npy", allow_pickle=False)
    reference = {s: _metric_row(np.load(run_dir / "flat_e0.npy", allow_pickle=False),
                                camera_xy, args.targets_dir, s, frozen, dark)
                 for s in SHAPES}
    out: dict[str, Any] = {
        "run_dir": str(run_dir), "analysed_at_utc": _utc(),
        "analysis_mode": "multi_radius_interleaved_repeats",
        "frozen_e0": frozen["ee_roi_denominator"], "frozen_denominators": frozen,
        "exposure_ms": manifest["exposure"].get("chosen_ms"),
        "radii": {}, "reference": reference,
    }
    all_labels: list[str] = []
    for tag, meta in manifest["inputs"]["radii"].items():
        radius: dict[str, Any] = {
            "selected_radius": meta.get("selected_radius"),
            "directory": meta.get("directory"),
            "plate_manifest": meta.get("plate_manifest"), "shapes": {},
        }
        labels: list[str] = []
        for shape in SHAPES:
            rows: dict[str, list[dict[str, Any]]] = {}
            frames: dict[str, list[str]] = {}
            for side in SIDES:
                keys = sorted(k for k in manifest["frames"]
                              if k.startswith(f"{tag}_{shape}_{side}_r"))
                if not keys:
                    raise VerifyStop(f"缺少重复帧: {tag}/{shape}/{side}")
                frames[side] = keys
                rows[side] = [_metric_row(np.load(run_dir / k, allow_pickle=False),
                                          camera_xy, args.targets_dir, shape, frozen, dark)
                              for k in keys]
            stats = {side: _row_stats(rows[side]) for side in SIDES}
            means = {side: {"verdict": {k: stats[side][k]["mean"] for k in METRIC_KEYS}}
                     for side in SIDES}
            joint = _shape_verdict(means["transfer"], means["inverted"])
            per_repeat = [_shape_verdict(rows["transfer"][i], rows["inverted"][i])["verdict"]
                          for i in range(min(len(rows["transfer"]), len(rows["inverted"])))]
            radius["shapes"][shape] = {
                "frame_keys": frames, "repeat_count": {s: len(rows[s]) for s in SIDES},
                "transfer": rows["transfer"][0], "inverted": rows["inverted"][0],
                "transfer_stats": stats["transfer"], "inverted_stats": stats["inverted"],
                "joint": joint, "per_repeat_verdicts": per_repeat,
                "verdict_counts": {
                    label: sum(1 for v in per_repeat if v == label)
                    for label in ("inverted_wins_joint", "transfer_wins_joint",
                                  "mixed_no_joint_winner", "metric_infeasible")
                },
            }
            labels.append(joint["verdict"])
        consistent = (len(set(labels)) == 1 and
                      labels[0] in ("inverted_wins_joint", "transfer_wins_joint"))
        radius["cross_shape_generalization"] = {
            "per_shape": labels, "consistent": bool(consistent),
            "note": "一致 = 两个未见形状在重复均值上给出同一联合裁定；mixed / infeasible 不算",
        }
        out["radii"][tag] = radius
        all_labels.extend(labels)
    out["verdict_summary"] = (
        "重复均值联合裁定: " + ", ".join(all_labels) if all_labels else "无裁定")
    _atomic_json(run_dir / "analysis.json", out)
    _figures_multi(out, run_dir)
    print(json.dumps({"analysis": str(run_dir / "analysis.json"),
                      "verdict_summary": out["verdict_summary"]}, ensure_ascii=False))


def _figures_multi(out: dict[str, Any], run_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from scripts._common.plot_style import setup_cjk_font

    setup_cjk_font()
    import matplotlib.pyplot as plt

    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    keys = (("ee_roi_frozen_e0", "EE_ROI（冻结 E(0)）"),
            ("core_cv", "核心 CV（越小越均匀）"),
            ("target_pearson", "目标 Pearson（越大越像）"))
    labels = [f"{tag}/{s}" for tag in out["radii"] for s in SHAPES]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (key, title) in zip(axes, keys):
        vals = [out["radii"][tag]["shapes"][s]["joint"]["delta_inverted_minus_transfer"][key]
                for tag in out["radii"] for s in SHAPES]
        ax.bar(labels, [v if v is not None else 0 for v in vals])
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_metrics_delta_by_radius.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for shape in SHAPES:
        vals = [out["radii"][tag]["shapes"][shape]["joint"]["delta_inverted_minus_transfer"]["target_pearson"]
                for tag in out["radii"]]
        ax.plot(list(out["radii"]), vals, marker="o", label=f"{shape}: ΔPearson")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title("重复均值：inverted − transfer（逐半径）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_joint_by_radius.png", dpi=150)
    plt.close(fig)


def _figures(out: dict[str, Any], run_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from scripts._common.plot_style import setup_cjk_font

    setup_cjk_font()
    import matplotlib.pyplot as plt

    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    labels = list(SHAPES)
    keys = (("ee_roi_frozen_e0", "EE_ROI（冻结 E(0)）", 1),
            ("core_cv", "核心 CV（越小越均匀）", -1),
            ("target_pearson", "目标 Pearson（越大越像）", 1))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(len(labels))
    for ax, (key, title, _direction) in zip(axes, keys):
        tr = [out["shapes"][s]["transfer"]["verdict"][key] for s in labels]
        iv = [out["shapes"][s]["inverted"]["verdict"][key] for s in labels]
        ax.bar(x - 0.18, tr, 0.36, label="transfer", color="#4C72B0")
        ax.bar(x + 0.18, iv, 0.36, label="inverted", color="#DD8452")
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.legend(fontsize=8)
    fig.suptitle("冻结判定：真实 transfer shaping 基线 vs 反演相位（未见形状）")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_frozen_metrics.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for s in labels:
        d = out["shapes"][s]["joint"]["delta_inverted_minus_transfer"]
        ax.plot(["EE_ROI", "CV", "Pearson"],
                [d["ee_roi_frozen_e0"], d["core_cv"], d["target_pearson"]],
                marker="o", label=s)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("三指标联合裁定（inverted − transfer）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_joint_verdict.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture", help="机采四帧公平对照")
    c.add_argument("--plates-dir", type=Path, nargs="+", dest="plates_dirs",
                  default=[DEFAULT_PLATES],
                  help="一个或多个相位盘目录（多半径）；目录名作为 manifest tag")
    c.add_argument("--repeats", type=int, default=1,
                  help="每形状每侧重复帧数；采样按 repeat → radius → shape → side 交错")
    c.add_argument("--targets-dir", type=Path, default=DEFAULT_TARGETS)
    c.add_argument("--out-dir", type=Path, default=None)
    c.add_argument("--cam-type", default="daheng")
    c.add_argument("--cam-id", type=int, default=0)
    c.add_argument("--bit-depth", type=int, default=12)
    c.add_argument("--slm-number", type=int, default=1)
    c.add_argument("--slm-wavelength", type=int, default=1064)
    c.add_argument("--panel-h", type=int, default=1200)
    c.add_argument("--panel-w", type=int, default=1920)
    c.add_argument("--exposure-start", type=float, default=0.12)
    c.add_argument("--exposure-dark", type=float, default=0.01)
    c.add_argument("--settle-s", type=float, default=0.35)
    c.add_argument("--probe-amplitude", type=float, default=1.0)
    c.add_argument("--probe-radius", type=int, default=240)
    c.add_argument("--lock-timeout", type=float, default=600.0)
    c.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("analyse", help="只读分析已有采集产物")
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--targets-dir", type=Path, default=DEFAULT_TARGETS)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.command == "capture":
        _capture(args)
    else:
        _analyse(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
