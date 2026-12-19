"""缺口补采会话的离线后处理：从已保存均值帧重建 profiles/零级泄漏/统计。

背景
----
2026-12-19 缺口采集（``device_20261219T074425Z``）的 X 51 点与 Y 243 点
均值帧已全部落盘、设备已干净释放，但在收尾构造 ``pupil_knife_v4_profiles.json``
时，因脚本误把 ``normalize_zero_leak`` 返回的字典当成标量（少取 ``["leak_norm"]``）
抛出 ``TypeError``，``profiles`` 文件未写出（manifest ``finished=null``、含
``error`` 字段）。采集脚本该处已修复；本脚本只做**纯离线后处理**，不碰设备、
不重采、不改冻结判据：

* 逐点读取新会话已保存的均值帧（uint16 标度 16，与冻结实现一致 ``/16`` 还原）；
* 用新会话自身 ``manifest.references`` 的一级峰位与 ``flat_start.npy`` 计算
  ``raw_zero_leak``；用新会话 1040 点的均值总能量算 ``mean_total_x/y``；
* 用冻结 ``V3W`` 函数重建 ``E_norm``、零级泄漏扣除与逐帧 ``stats``；
* 写出 ``pupil_knife_v4_profiles.json``（schema 与列表字段与采集脚本一致）
  与 ``postprocess_record.json``（记录故障、输入哈希与结果哈希）。

与采集脚本内存路径的唯一差别：均值帧经 uint16 标度 16 量化后还原，与旧段离线
重建口径一致（量化误差 << 判据阈值），本脚本不隐藏这一点。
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
NEW_RUN_DEFAULT = (
    Path("data")
    / "debug"
    / "pupil_knife_v4_resume_gap_20261219"
    / "device_20261219T074425Z"
)
SCALE = 16.0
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


KV4 = _load("kv4_gap_postprocess", V4_DEVICE_READY_REL)
V3W = KV4.V3W
KV3 = KV4.KV3
V4_HALVES = tuple(int(h) for h in KV4.V4_HALVES)


def _iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _reconstruct_axis(
    run_dir: Path,
    *,
    axis: str,
    start: int,
    end: int,
    fo_pos: tuple[float, float],
) -> dict[str, Any]:
    frames_dir = run_dir / "frames"
    n = end - start
    raw_e: dict[int, list[float]] = {h: [] for h in V4_HALVES}
    tot_list: list[float] = []
    stats_list: list[dict[str, Any]] = []
    max_stored = 0
    for gi in range(start, end):
        p = frames_dir / f"sweep_{axis}_{gi:04d}.npy"
        if not p.is_file():
            raise RuntimeError(f"缺帧：{p}")
        stored = np.load(p)
        if stored.dtype != np.uint16 or stored.shape != (1944, 2592):
            raise RuntimeError(f"帧格式异常 {p}: dtype={stored.dtype} shape={stored.shape}")
        max_stored = max(max_stored, int(stored.max()))
        mean_frame = stored.astype(np.float64) / SCALE
        tot_list.append(float(mean_frame.sum()))
        st = KV3.S1B._frame_stats(np.rint(mean_frame), KV3.FULL_SCALE)
        stats_list.append({"index": int(gi), "mean_frame_scale": SCALE, **dict(st)})
        for h in V4_HALVES:
            w = KV3.S2B1._window_energy(
                mean_frame, float(fo_pos[0]), float(fo_pos[1]), int(h)
            )
            raw_e[h].append(float(w["E"]))
    tot_arr = np.asarray(tot_list, dtype=np.float64)
    assert tot_arr.size == n
    return {
        "raw_e": raw_e,
        "tot_arr": tot_arr,
        "stats": stats_list,
        "mean_total": float(np.mean(tot_arr)),
        "max_stored": int(max_stored),
    }


def run_postprocess(run_dir: Path, *, force: bool = False) -> dict[str, Any]:
    man_path = run_dir / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if man.get("schema") != "hwverify-pupil-knife-v4-gap/device-1":
        raise RuntimeError(f"manifest schema 不符：{man.get('schema')!r}")
    if man.get("finished") and not force:
        raise RuntimeError("manifest 已标记 finished，无需离线后处理（如确需重算用 --force）")
    if man.get("error") and "not 'dict'" not in str(man.get("error")):
        raise RuntimeError(f"manifest error 不匹配已知后处理故障：{man.get('error')!r}")
    if "not 'dict'" in str(man.get("error")) and "TypeError" not in str(man.get("error")):
        raise RuntimeError(f"manifest error 非 TypeError：{man.get('error')!r}")

    rel_path = run_dir / "device_release.json"
    if not rel_path.is_file():
        raise RuntimeError(f"缺 device_release.json：{rel_path}")
    rel = json.loads(rel_path.read_text(encoding="utf-8"))
    if not (rel.get("slm_closed") and rel.get("camera_closed") and rel.get("lock_released")):
        raise RuntimeError(f"设备未干净释放：{rel}")

    refs = man.get("references", {})
    fo_positions = {}
    for ax in ("x", "y"):
        p = refs[f"tilt_reference_{ax}"]["first_order_peak_cam"]
        fo_positions[ax] = (float(p[0]), float(p[1]))

    cap_x = _reconstruct_axis(
        run_dir, axis="x", start=GAP_X_START, end=GAP_X_END, fo_pos=fo_positions["x"]
    )
    cap_y = _reconstruct_axis(
        run_dir, axis="y", start=GAP_Y_START, end=GAP_Y_END, fo_pos=fo_positions["y"]
    )

    flat = np.load(run_dir / "references" / "flat_start.npy")
    raw_leak = V3W.raw_zero_leak(flat, fo_positions, V4_HALVES)
    leak_norm = V3W.normalize_zero_leak(
        raw_leak,
        {"x": cap_x["mean_total"], "y": cap_y["mean_total"]},
        V4_HALVES,
    )

    prof_x: dict[str, list[float]] = {}
    prof_y: dict[str, list[float]] = {}
    prof_x_raw: dict[str, list[float]] = {}
    prof_y_raw: dict[str, list[float]] = {}
    for h in V4_HALVES:
        e_x_raw = V3W._profile_from_window_energies(
            np.asarray(cap_x["raw_e"][h], dtype=np.float64), cap_x["tot_arr"]
        )
        e_y_raw = V3W._profile_from_window_energies(
            np.asarray(cap_y["raw_e"][h], dtype=np.float64), cap_y["tot_arr"]
        )
        e_x = V3W.subtract_zero_leak(
            e_x_raw, float(leak_norm["axes"]["x"][str(h)]["leak_norm"])
        )
        e_y = V3W.subtract_zero_leak(
            e_y_raw, float(leak_norm["axes"]["y"][str(h)]["leak_norm"])
        )
        prof_x[str(h)] = [float(v) for v in e_x]
        prof_y[str(h)] = [float(v) for v in e_y]
        prof_x_raw[str(h)] = [float(v) for v in e_x_raw]
        prof_y_raw[str(h)] = [float(v) for v in e_y_raw]

    full_x = np.asarray(KV4.sweep_coords("x"), dtype=np.float64)
    full_y = np.asarray(KV4.sweep_coords("y"), dtype=np.float64)
    x_xs = full_x[GAP_X_START:GAP_X_END]
    y_xs = full_y[GAP_Y_START:GAP_Y_END]

    profiles_payload = {
        "schema": "hwverify-pupil-knife-v4-gap/profiles-1",
        "scope": "gap_only",
        "run_dir": run_dir.resolve().as_posix(),
        "capture_impl": "capture_axis_sweep_v4_optimized",
        "profiles_origin": "offline_reconstruction_from_saved_mean_frames",
        "halves": list(V4_HALVES),
        "gap_x_global_indices": [GAP_X_START, GAP_X_END - 1],
        "gap_y_global_indices": [GAP_Y_START, GAP_Y_END - 1],
        "x_xs": [float(v) for v in x_xs],
        "y_xs": [float(v) for v in y_xs],
        "x_profiles": prof_x,
        "y_profiles": prof_y,
        "x_profiles_raw": prof_x_raw,
        "y_profiles_raw": prof_y_raw,
        "zero_leak": leak_norm,
        "raw_zero_leak": raw_leak,
        "mean_total": {
            "x": float(cap_x["mean_total"]),
            "y": float(cap_y["mean_total"]),
        },
        "stats_x": cap_x["stats"],
        "stats_y": cap_y["stats"],
        "timing": None,
        "mean_frame_scale": SCALE,
        "max_stored_u16": {"x": cap_x["max_stored"], "y": cap_y["max_stored"]},
        "criteria_judged": False,
        "note": (
            "缺口段（X 192–242、Y 0–242）单独会话的剖面、零级泄漏与归一尺度；"
            "不得单独用于冻结门判定，须与旧段各自口径合并后在完整 243+243 "
            "序列上统一判定。由保存均值帧离线重建（采集脚本后处理字典取值缺陷已修复）。"
        ),
    }
    profiles_path = run_dir / "pupil_knife_v4_profiles.json"
    _write_json(profiles_path, profiles_payload)

    record = {
        "schema": "hwverify-pupil-knife-v4-gap/postprocess-1",
        "generated": _iso(),
        "postprocess_script": Path(__file__).resolve().relative_to(REPO_ROOT).as_posix(),
        "postprocess_script_sha256": KV4._sha256_file(Path(__file__).resolve()),
        "run_dir": run_dir.resolve().as_posix(),
        "trigger": {
            "manifest_error": man.get("error"),
            "manifest_finished": man.get("finished"),
            "cause": (
                "采集脚本收尾构造 profiles 时把 leak_norm 字典当标量传给 "
                "subtract_zero_leak，抛 TypeError；采集帧已全部落盘、设备已干净释放。"
            ),
            "fix": (
                "pupil_knife_v4_resume_gap_20261219.py 改为取 "
                "leak_norm['axes'][axis][half]['leak_norm']（纯后处理缺陷，"
                "不影响任何采集帧与判据）。"
            ),
        },
        "device_release": rel,
        "device_release_sha256": KV4._sha256_file(rel_path),
        "manifest_sha256": KV4._sha256_file(man_path),
        "profiles_file": profiles_path.name,
        "profiles_sha256": KV4._sha256_file(profiles_path),
        "n_frames_x": GAP_X_END - GAP_X_START,
        "n_frames_y": GAP_Y_END - GAP_Y_START,
        "max_stored_u16": {"x": cap_x["max_stored"], "y": cap_y["max_stored"]},
        "saturated_px_total": {
            "x": int(sum(int(s.get("saturated_px", 0)) for s in cap_x["stats"])),
            "y": int(sum(int(s.get("saturated_px", 0)) for s in cap_y["stats"])),
        },
        "mean_frame_quantization": (
            "mean_frame = stored_u16 / 16（与冻结实现保存/还原口径一致）；"
            "E_norm、leak_norm 扣除与 stats 均在还原后均值帧上计算"
        ),
        "criteria_judged": False,
    }
    record_path = run_dir / "postprocess_record.json"
    _write_json(record_path, record)
    return record


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", default=str(NEW_RUN_DEFAULT))
    p.add_argument("--force", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    rec = run_postprocess(run_dir.resolve(), force=bool(args.force))
    print(
        f"profiles written: {rec['profiles_file']} sha256={rec['profiles_sha256'][:12]} "
        f"x={rec['n_frames_x']} y={rec['n_frames_y']}"
    )
    print(f"sat_total={rec['saturated_px_total']} max_u16={rec['max_stored_u16']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
