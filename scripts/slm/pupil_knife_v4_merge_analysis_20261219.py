"""v4 刀口复测：旧段 + 缺口补采合并后的完整 243+243 序列离线判定。

背景
----
* 旧段（``data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z``）：
  2026-12-18 晚低曝光重做，X 轴 0..191（192 点），Y 轴 0 点，因 SLM 驱动 USB
  写错误 ``-10032`` 中止。
* 新段（``data/debug/pupil_knife_v4_resume_gap_20261219/device_<utc>``）：
  2026-12-19 用已通过机上等价性验证的 ``capture_axis_sweep_v4_optimized``
  只补采缺口 X 轴 192..242（51 点）与 Y 轴 0..242（243 点）。

本脚本为纯离线分析，**不碰设备、不改任何冻结门控/阈值**，在完整 243+243
序列上调用冻结 ``evaluate_v4`` 判 G1′–G6′ 与 V1–V8。

会话口径（硬约束）
------------------
两批会话的参考帧、一级峰位、零级泄漏与归一尺度分别来自各自会话，**不得跨会话
混用**：

* 旧段：用旧会话 ``manifest.json`` 的 ``tilt_reference_x/y.first_order_peak_cam``
  与 ``references/flat_start.npy`` 计算 ``raw_zero_leak``；用旧段 192 点均值帧
  重建总能量均值 ``mean_total_old``、归一化剖面与零级泄漏扣除。
* 新段：直接用新会话 ``pupil_knife_v4_profiles.json`` 内按新会话自身口径算出
  的剖面、零级泄漏与 ``mean_total``（新会话 X 轴 51 点、Y 轴 243 点）。
* 合并：X 轴 = 旧 0..191 + 新 192..242；Y 轴 = 新 0..242。每个半宽窗的剖面
  由两段各自已扣零级泄漏的 ``E_norm`` 直接拼接，不跨会话重标定。
* V1 参考信息：X 轴同时涉及两批会话，取保守组合（位移取两会话较小值、平场
  零级峰取较大值，均须通过各自阈值）；Y 轴仅新会话。
* 只用均值帧（uint16 标度 16，分析时 /16 还原）；不使用 var 帧。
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

V4_DEVICE_READY_REL = (
    Path("scripts") / "slm" / "hwverify_pupil_knife_v4_device_ready_20261217.py"
)
OLD_RUN_DEFAULT = (
    Path("data")
    / "debug"
    / "pupil_knife_v4_replan_20261218"
    / "device_20261218T190000Z"
)
NEW_RUN_DEFAULT = (
    Path("data")
    / "debug"
    / "pupil_knife_v4_resume_gap_20261219"
    / "device_20261219T074425Z"
)
OUT_JSON_DEFAULT = (
    Path("data")
    / "debug"
    / "pupil_knife_v4_resume_gap_20261219"
    / "merged_full_sequence_analysis.json"
)
PROFILES_JSON_DEFAULT = (
    Path("data")
    / "debug"
    / "pupil_knife_v4_resume_gap_20261219"
    / "merged_full_sequence_profiles.json"
)
SCALE = 16.0  # sweep_*.npy = round(mean_frame * 16)

GAP_X_START = 192
GAP_X_END = 243
GAP_Y_START = 0
GAP_Y_END = 243


def _load(name: str, rel: Path) -> Any:
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


KV4 = _load("kv4_merge_analysis", V4_DEVICE_READY_REL)
V3W = KV4.V3W
KV3 = KV4.KV3
V4_HALVES = tuple(int(h) for h in KV4.V4_HALVES)


def _iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _fo_positions_from_manifest(man: dict[str, Any]) -> dict[str, tuple[float, float]]:
    refs = man.get("references", {})
    out: dict[str, tuple[float, float]] = {}
    for ax in ("x", "y"):
        entry = refs.get(f"tilt_reference_{ax}")
        if not entry or "first_order_peak_cam" not in entry:
            raise RuntimeError(f"manifest 缺少 tilt_reference_{ax}.first_order_peak_cam")
        p = entry["first_order_peak_cam"]
        out[ax] = (float(p[0]), float(p[1]))
    return out


def _reconstruct_old_session(old_run: Path) -> dict[str, Any]:
    """用旧会话自身参考帧/峰位/平场重建 X 轴 0..191 的剖面与统计。"""
    frames_dir = old_run / "frames"
    man = json.loads((old_run / "manifest.json").read_text(encoding="utf-8"))
    for i in range(GAP_X_START):
        p = frames_dir / f"sweep_x_{i:04d}.npy"
        if not p.is_file():
            raise RuntimeError(f"旧段缺 X 帧：{p}")
    for i in range(GAP_X_START, GAP_X_END):
        if (frames_dir / f"sweep_x_{i:04d}.npy").is_file():
            raise RuntimeError(f"旧段不应含缺口 X 帧：{frames_dir / f'sweep_x_{i:04d}.npy'}")
    if any(frames_dir.glob("sweep_y_*.npy")):
        raise RuntimeError("旧段不应含 Y 帧（缺口定义要求 Y 全部补采）")

    fo_positions = _fo_positions_from_manifest(man)
    flat = np.load(old_run / "references" / "flat_start.npy")
    raw_leak = V3W.raw_zero_leak(flat, fo_positions, V4_HALVES)

    e_raw_by_h: dict[int, list[float]] = {h: [] for h in V4_HALVES}
    tot_list: list[float] = []
    stats_list: list[dict[str, Any]] = []
    max_stored = 0
    for i in range(GAP_X_START):
        stored = np.load(frames_dir / f"sweep_x_{i:04d}.npy")
        if stored.dtype != np.uint16:
            raise RuntimeError(f"旧段 X {i} 帧 dtype 非 uint16：{stored.dtype}")
        max_stored = max(max_stored, int(stored.max()))
        mean_frame = stored.astype(np.float64) / SCALE
        tot_list.append(float(mean_frame.sum()))
        st = KV3.S1B._frame_stats(np.rint(mean_frame), KV3.FULL_SCALE)
        stats_list.append({"index": int(i), "mean_frame_scale": SCALE, **dict(st)})
        for h in V4_HALVES:
            w = KV3.S2B1._window_energy(
                mean_frame, float(fo_positions["x"][0]), float(fo_positions["x"][1]), int(h)
            )
            e_raw_by_h[h].append(float(w["E"]))

    tot_arr = np.asarray(tot_list, dtype=np.float64)
    mean_total = float(np.mean(tot_arr))
    # 旧会话无 Y 数据；normalize_zero_leak 的 axes 独立计算，Y 槽位不参与后续合并
    leak_norm_all = V3W.normalize_zero_leak(
        raw_leak, {"x": mean_total, "y": mean_total}, V4_HALVES
    )
    leak_norm_x = {str(h): float(leak_norm_all["axes"]["x"][str(h)]["leak_norm"]) for h in V4_HALVES}
    prof_sub: dict[str, list[float]] = {}
    prof_norm: dict[str, list[float]] = {}
    for h in V4_HALVES:
        e_norm = V3W._profile_from_window_energies(
            np.asarray(e_raw_by_h[h], dtype=np.float64), tot_arr
        )
        e_sub = V3W.subtract_zero_leak(e_norm, float(leak_norm_x[str(h)]))
        prof_norm[str(h)] = [float(v) for v in e_norm]
        prof_sub[str(h)] = [float(v) for v in e_sub]

    refs = man.get("references", {})
    sat_total = int(sum(int(s.get("saturated_px", 0)) for s in stats_list))
    return {
        "run_dir": old_run.resolve().as_posix(),
        "manifest_sha256": KV4._sha256_file(old_run / "manifest.json"),
        "n_points": int(GAP_X_START),
        "global_indices": [0, GAP_X_START - 1],
        "xs": [float(v) for v in np.asarray(KV4.sweep_coords("x"))[:GAP_X_START]],
        "exposure_us": float(man.get("method", {}).get("exposure_us", 0.0)),
        "exposure": man.get("exposure"),
        "fo_positions": {ax: [float(v) for v in fo_positions[ax]] for ax in ("x", "y")},
        "flat_peak": float(refs.get("flat_start", {}).get("peak", 0.0)),
        "shift_from_zero_cam_wrapped": {
            ax: float(refs.get(f"tilt_reference_{ax}", {}).get("shift_from_zero_cam_wrapped", 0.0))
            for ax in ("x", "y")
        },
        "raw_zero_leak": raw_leak,
        "leak_norm_x": leak_norm_x,
        "mean_total_x": mean_total,
        "max_stored_u16": int(max_stored),
        "saturated_px_total": sat_total,
        "stats_x": stats_list,
        "profiles_sub": prof_sub,
        "profiles_norm": prof_norm,
    }


def _load_new_session(new_run: Path) -> dict[str, Any]:
    """读取新会话（缺口补采）自洽口径的剖面、零泄漏与统计。"""
    man = json.loads((new_run / "manifest.json").read_text(encoding="utf-8"))
    rel_path = new_run / "device_release.json"
    if not rel_path.is_file():
        raise RuntimeError(f"新会话缺 device_release.json：{rel_path}")
    rel = json.loads(rel_path.read_text(encoding="utf-8"))
    if not (
        rel.get("slm_closed")
        and rel.get("camera_closed")
        and rel.get("lock_released")
    ):
        raise RuntimeError(f"新会话设备未干净释放：{rel}")

    prof_path = new_run / "pupil_knife_v4_profiles.json"
    postprocess: dict[str, Any] | None = None
    if not man.get("finished") or man.get("error"):
        # 采集帧已全部落盘、设备已干净释放；仅收尾后处理故障时允许按离线重建记录继续
        pp_path = new_run / "postprocess_record.json"
        if not pp_path.is_file():
            raise RuntimeError(
                f"新会话未完成且无 postprocess_record.json：finished={man.get('finished')!r} "
                f"error={man.get('error')!r}"
            )
        postprocess = json.loads(pp_path.read_text(encoding="utf-8"))
        if postprocess.get("schema") != "hwverify-pupil-knife-v4-gap/postprocess-1":
            raise RuntimeError(f"postprocess_record schema 不符：{postprocess.get('schema')!r}")
        if not prof_path.is_file():
            raise RuntimeError(f"新会话缺 profiles（postprocess 记录亦存在但 profiles 缺失）：{prof_path}")
        if postprocess.get("profiles_sha256") != KV4._sha256_file(prof_path):
            raise RuntimeError("profiles 文件 sha256 与 postprocess_record 不一致")
        if postprocess.get("manifest_sha256") != KV4._sha256_file(new_run / "manifest.json"):
            raise RuntimeError("manifest sha256 与 postprocess_record 不一致")
        if postprocess.get("device_release") != rel:
            raise RuntimeError("device_release 与 postprocess_record 不一致")
    elif not prof_path.is_file():
        raise RuntimeError(f"新会话缺 profiles：{prof_path}")
    prof = json.loads(prof_path.read_text(encoding="utf-8"))
    if prof.get("schema") != "hwverify-pupil-knife-v4-gap/profiles-1":
        raise RuntimeError(f"新会话 profiles schema 不符：{prof.get('schema')!r}")
    if prof.get("scope") != "gap_only":
        raise RuntimeError(f"新会话 profiles scope 不符：{prof.get('scope')!r}")
    if tuple(int(h) for h in prof.get("halves", [])) != V4_HALVES:
        raise RuntimeError(f"新会话 halves 不符：{prof.get('halves')}")

    full_x = np.asarray(KV4.sweep_coords("x"), dtype=np.float64)
    full_y = np.asarray(KV4.sweep_coords("y"), dtype=np.float64)
    x_xs = np.asarray(prof["x_xs"], dtype=np.float64)
    y_xs = np.asarray(prof["y_xs"], dtype=np.float64)
    if not np.array_equal(x_xs, full_x[GAP_X_START:GAP_X_END]):
        raise RuntimeError("新会话 x_xs 与冻结缺口坐标不一致")
    if not np.array_equal(y_xs, full_y[GAP_Y_START:GAP_Y_END]):
        raise RuntimeError("新会话 y_xs 与冻结 Y 坐标不一致")

    stats_x = sorted(prof["stats_x"], key=lambda s: int(s["index"]))
    stats_y = sorted(prof["stats_y"], key=lambda s: int(s["index"]))
    if [int(s["index"]) for s in stats_x] != list(range(GAP_X_START, GAP_X_END)):
        raise RuntimeError("新会话 stats_x index 非 192..242 连续")
    if [int(s["index"]) for s in stats_y] != list(range(GAP_Y_START, GAP_Y_END)):
        raise RuntimeError("新会话 stats_y index 非 0..242 连续")

    frames_dir = new_run / "frames"
    for i in range(GAP_X_START, GAP_X_END):
        if not (frames_dir / f"sweep_x_{i:04d}.npy").is_file():
            raise RuntimeError(f"新会话缺全局 X 帧 sweep_x_{i:04d}.npy")
    for i in range(GAP_Y_START, GAP_Y_END):
        if not (frames_dir / f"sweep_y_{i:04d}.npy").is_file():
            raise RuntimeError(f"新会话缺全局 Y 帧 sweep_y_{i:04d}.npy")
    # 局部索引残留检查（X 缺口局部 0..50 不应存在）
    for i in range(0, GAP_X_END - GAP_X_START):
        if (frames_dir / f"sweep_x_{i:04d}.npy").is_file():
            raise RuntimeError(f"新会话存在未重映射的局部 X 帧 sweep_x_{i:04d}.npy")

    fo_positions = _fo_positions_from_manifest(man)
    refs = man.get("references", {})
    flat_peak = float(refs.get("flat_start", {}).get("peak", 0.0))
    shifts = {
        ax: float(refs.get(f"tilt_reference_{ax}", {}).get("shift_from_zero_cam_wrapped", 0.0))
        for ax in ("x", "y")
    }
    sat_x = int(sum(int(s.get("saturated_px", 0)) for s in stats_x))
    sat_y = int(sum(int(s.get("saturated_px", 0)) for s in stats_y))
    return {
        "run_dir": new_run.resolve().as_posix(),
        "manifest_sha256": KV4._sha256_file(new_run / "manifest.json"),
        "profiles_sha256": KV4._sha256_file(prof_path),
        "x_n_points": int(len(x_xs)),
        "y_n_points": int(len(y_xs)),
        "x_global_indices": [GAP_X_START, GAP_X_END - 1],
        "y_global_indices": [GAP_Y_START, GAP_Y_END - 1],
        "x_xs": [float(v) for v in x_xs],
        "y_xs": [float(v) for v in y_xs],
        "exposure_us": float(man.get("method", {}).get("exposure_us", 0.0)),
        "exposure": man.get("exposure"),
        "fo_positions": {ax: [float(v) for v in fo_positions[ax]] for ax in ("x", "y")},
        "flat_peak": flat_peak,
        "shift_from_zero_cam_wrapped": shifts,
        "raw_zero_leak": prof.get("raw_zero_leak"),
        "zero_leak": prof.get("zero_leak"),
        "mean_total": prof.get("mean_total"),
        "saturated_px_total_x": sat_x,
        "saturated_px_total_y": sat_y,
        "stats_x": stats_x,
        "stats_y": stats_y,
        "x_profiles": prof["x_profiles"],
        "y_profiles": prof["y_profiles"],
        "profiles_origin": prof.get("profiles_origin", "capture_in_memory"),
        "postprocess_record": postprocess,
        "device_release": rel,
    }


def run_merge(
    old_run: Path,
    new_run: Path,
    out_json: Path,
    profiles_json: Path | None,
) -> dict[str, Any]:
    old = _reconstruct_old_session(old_run)
    new = _load_new_session(new_run)

    full_x = np.asarray(KV4.sweep_coords("x"), dtype=np.float64)
    full_y = np.asarray(KV4.sweep_coords("y"), dtype=np.float64)
    if old["n_points"] + new["x_n_points"] != KV4.N_PER_AXIS:
        raise RuntimeError(
            f"X 合并点数异常：old {old['n_points']} + new {new['x_n_points']} != {KV4.N_PER_AXIS}"
        )
    if new["y_n_points"] != KV4.N_PER_AXIS:
        raise RuntimeError(f"Y 点数异常：new {new['y_n_points']} != {KV4.N_PER_AXIS}")

    old_xs = np.asarray(old["xs"], dtype=np.float64)
    if not np.array_equal(old_xs, full_x[:GAP_X_START]):
        raise RuntimeError("旧段 xs 与冻结 X 0..191 坐标不一致")
    merged_xs_x = np.concatenate([old_xs, np.asarray(new["x_xs"], dtype=np.float64)])
    if not np.array_equal(merged_xs_x, full_x):
        raise RuntimeError("合并后 X 坐标与冻结 243 点不一致")
    merged_xs_y = np.asarray(new["y_xs"], dtype=np.float64)
    if not np.array_equal(merged_xs_y, full_y):
        raise RuntimeError("合并后 Y 坐标与冻结 243 点不一致")

    stats_x_full = sorted(old["stats_x"] + new["stats_x"], key=lambda s: int(s["index"]))
    stats_y_full = sorted(new["stats_y"], key=lambda s: int(s["index"]))
    if [int(s["index"]) for s in stats_x_full] != list(range(KV4.N_PER_AXIS)):
        raise RuntimeError("合并后 stats_x index 非 0..242 连续")
    if [int(s["index"]) for s in stats_y_full] != list(range(KV4.N_PER_AXIS)):
        raise RuntimeError("合并后 stats_y index 非 0..242 连续")

    wx: list[tuple[str, np.ndarray, np.ndarray]] = []
    wy: list[tuple[str, np.ndarray, np.ndarray]] = []
    for h in V4_HALVES:
        e_old = np.asarray(old["profiles_sub"][str(h)], dtype=np.float64)
        e_new = np.asarray(new["x_profiles"][str(h)], dtype=np.float64)
        e_x = np.concatenate([e_old, e_new])
        wx.append(("x", merged_xs_x, e_x))
        wy.append(("y", merged_xs_y, np.asarray(new["y_profiles"][str(h)], dtype=np.float64)))

    # V1 参考信息：X 轴两批会话均须通过，取保守组合；Y 轴仅新会话
    fo_x = {"shift_from_zero_cam": float(min(old["shift_from_zero_cam_wrapped"]["x"], new["shift_from_zero_cam_wrapped"]["x"]))}
    ref_x = {"zero_peak_counts": float(max(old["flat_peak"], new["flat_peak"]))}
    fo_y = {"shift_from_zero_cam": float(new["shift_from_zero_cam_wrapped"]["y"])}
    ref_y = {"zero_peak_counts": float(new["flat_peak"])}

    exp_us_x = float(new["exposure_us"])
    exp_us_y = float(new["exposure_us"])
    if abs(float(old["exposure_us"]) - exp_us_x) > 1e-9:
        raise RuntimeError(
            f"两批会话曝光不一致：old {old['exposure_us']} us vs new {exp_us_x} us"
        )

    res = KV4.evaluate_v4(
        wx,
        wy,
        stats_x=stats_x_full,
        stats_y=stats_y_full,
        fo_x=fo_x,
        fo_y=fo_y,
        ref_x=ref_x,
        ref_y=ref_y,
        exposure_us_x=exp_us_x,
        exposure_us_y=exp_us_y,
        frame_count_x=int(KV4.FRAMES_PER_POINT),
        frame_count_y=int(KV4.FRAMES_PER_POINT),
        half_widths_x=V4_HALVES,
        half_widths_y=V4_HALVES,
        zero_leak_subtracted=True,
    )

    # 边界诊断：X 191→192 拼接处
    boundary: dict[str, Any] = {}
    for h in V4_HALVES:
        e_old = np.asarray(old["profiles_sub"][str(h)], dtype=np.float64)
        e_new = np.asarray(new["x_profiles"][str(h)], dtype=np.float64)
        boundary[str(h)] = {
            "old_last_idx191": float(e_old[-1]),
            "new_first_idx192": float(e_new[0]),
            "ratio_new_over_old": float(e_new[0] / e_old[-1]) if e_old[-1] != 0 else None,
            "old_mean_191": float(e_old[-50:].mean()),
            "new_mean_51": float(e_new.mean()),
            "ratio_means": float(e_new.mean() / e_old[-50:].mean())
            if e_old[-50:].mean() != 0
            else None,
        }

    payload: dict[str, Any] = {
        "schema": "hwverify-pupil-knife-v4-gap/merged-analysis-1",
        "generated": _iso(),
        "analysis_script": Path(__file__).resolve().relative_to(REPO_ROOT).as_posix(),
        "analysis_script_sha256": KV4._sha256_file(Path(__file__).resolve()),
        "criteria_source": "frozen_evaluate_v4_unchanged",
        "frozen_constants": {
            "V4_HALVES": list(V4_HALVES),
            "FRAMES_PER_POINT": int(KV4.FRAMES_PER_POINT),
            "N_PER_AXIS": int(KV4.N_PER_AXIS),
            "SWEEP_STEP": float(KV4.SWEEP_STEP),
            "EXPOSURE_MS_frozen": float(KV4.EXPOSURE_MS),
            "FLAT_PEAK_RANGE": list(KV4.FLAT_PEAK_RANGE),
            "MIN_SHIFT_CAM": float(KV4.MIN_SHIFT_CAM),
        },
        "inputs": {
            "old_run": old["run_dir"],
            "old_manifest_sha256": old["manifest_sha256"],
            "new_run": new["run_dir"],
            "new_manifest_sha256": new["manifest_sha256"],
            "new_profiles_sha256": new["profiles_sha256"],
        },
        "sessions": {
            "old": {
                "n_points": old["n_points"],
                "global_indices": old["global_indices"],
                "exposure_us": old["exposure_us"],
                "fo_positions": old["fo_positions"],
                "flat_peak": old["flat_peak"],
                "shift_from_zero_cam_wrapped": old["shift_from_zero_cam_wrapped"],
                "raw_zero_leak": old["raw_zero_leak"],
                "leak_norm_x": old["leak_norm_x"],
                "mean_total_x": old["mean_total_x"],
                "max_stored_u16": old["max_stored_u16"],
                "saturated_px_total": old["saturated_px_total"],
            },
            "new": {
                "x_n_points": new["x_n_points"],
                "y_n_points": new["y_n_points"],
                "x_global_indices": new["x_global_indices"],
                "y_global_indices": new["y_global_indices"],
                "exposure_us": new["exposure_us"],
                "fo_positions": new["fo_positions"],
                "flat_peak": new["flat_peak"],
                "shift_from_zero_cam_wrapped": new["shift_from_zero_cam_wrapped"],
                "raw_zero_leak": new["raw_zero_leak"],
                "zero_leak": new["zero_leak"],
                "mean_total": new["mean_total"],
                "saturated_px_total_x": new["saturated_px_total_x"],
                "saturated_px_total_y": new["saturated_px_total_y"],
                "device_release": new["device_release"],
                "profiles_origin": new["profiles_origin"],
            },
        },
        "merge": {
            "x_sequence": "old 0..191 (old session) + new 192..242 (new session)",
            "y_sequence": "new 0..242 (new session)",
            "n_points_x": int(merged_xs_x.size),
            "n_points_y": int(merged_xs_y.size),
            "per_session_caliber": (
                "每批会话分别使用自身参考帧/一级峰位/平场零级泄漏/mean_total；"
                "两段已扣零级泄漏的 E_norm 直接拼接，不跨会话重标定"
            ),
            "v1_reference_combination": {
                "x_shift_from_zero_cam": fo_x["shift_from_zero_cam"],
                "x_zero_peak_counts": ref_x["zero_peak_counts"],
                "rule": "x 取两会话保守值（位移 min、零级峰 max）；y 仅新会话",
                "y_shift_from_zero_cam": fo_y["shift_from_zero_cam"],
                "y_zero_peak_counts": ref_y["zero_peak_counts"],
            },
            "boundary_x_191_192": boundary,
            "mean_total_ratio_new_over_old_x": float(
                new["mean_total"]["x"] / old["mean_total_x"]
            ),
        },
        "result": res,
    }
    _write_json(out_json, payload)

    if profiles_json is not None:
        prof_out = {
            "schema": "hwverify-pupil-knife-v4-gap/merged-profiles-1",
            "generated": _iso(),
            "halves": list(V4_HALVES),
            "x_xs": [float(v) for v in merged_xs_x],
            "y_xs": [float(v) for v in merged_xs_y],
            "x_profiles": {
                str(h): [float(v) for v in wx[i][2]] for i, h in enumerate(V4_HALVES)
            },
            "y_profiles": {
                str(h): [float(v) for v in wy[i][2]] for i, h in enumerate(V4_HALVES)
            },
            "x_profile_sources": {
                "old_range": [0, GAP_X_START - 1],
                "new_range": [GAP_X_START, GAP_X_END - 1],
            },
            "stats_x": stats_x_full,
            "stats_y": stats_y_full,
            "sessions": payload["sessions"],
            "merge": payload["merge"],
            "zero_leak_subtracted": True,
        }
        _write_json(profiles_json, prof_out)

    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--old-run", default=str(OLD_RUN_DEFAULT))
    p.add_argument("--new-run", default=str(NEW_RUN_DEFAULT))
    p.add_argument("--out", default=str(OUT_JSON_DEFAULT))
    p.add_argument("--profiles-out", default=str(PROFILES_JSON_DEFAULT))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    old_run = Path(args.old_run)
    new_run = Path(args.new_run)
    if not old_run.is_absolute():
        old_run = REPO_ROOT / old_run
    if not new_run.is_absolute():
        new_run = REPO_ROOT / new_run
    out_json = Path(args.out)
    if not out_json.is_absolute():
        out_json = REPO_ROOT / out_json
    profiles_json = Path(args.profiles_out) if args.profiles_out else None
    if profiles_json is not None and not profiles_json.is_absolute():
        profiles_json = REPO_ROOT / profiles_json
    payload = run_merge(old_run.resolve(), new_run.resolve(), out_json, profiles_json)
    res = payload["result"]
    print(f"gates: {json.dumps(res.get('gates'), ensure_ascii=False)}")
    print(
        f"design_pass={res.get('design_pass')} criteria_judged={res.get('criteria_judged')} "
        f"verdict={res.get('verdict')} passed={res.get('passed')}"
    )
    if res.get("v2"):
        v2 = res["v2"]
        print(f"v2 verdict={v2.get('verdict')} passed={v2.get('passed')}")
    print(f"wrote: {out_json}")
    if profiles_json is not None:
        print(f"wrote: {profiles_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
