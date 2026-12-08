"""Live calibration: 最优相位判比（实测 vs 模型预测）的阈值是否站得住？

要回答的问题
------------
``optical_probe.DEFAULT_MIN_BEST_SIMILARITY = 0.85`` 与
``DEFAULT_MAX_BEST_DRIFT_PX = 40.0`` 曾是**暂定**值，而它们同时也是闭环热启动
``closed_loop_warm_start.judge_warm_start`` 的判据。2026-12-08 真机 24 帧标定
（``data/debug/slm_transfer/20261208_210217_best_phase_similarity_calib_pos/``）
的结论：旧判据对正样本 **0/24 通过**，错相位负样本的 NCC 中位反而更高
（0.872 > 0.833），NCC 不能判相位、二阶矩门与实测标度不相容；已据此把阈值
改为 **0.70 / 12 px**，并去掉预测参照的二阶矩门。本脚本在**当前台面**上取
三簇数据，全部走生产代码判比，不另写一份实现，供换光路后重标定：

* **POS**  —— 同一次设备占用内，同相位重复取帧（同一条光路、同一发相位）；
* **SHAPE_NEG** —— 同一张已测帧，与**另一发相位**的模型预测判比（相位变了）；
* **DRIFT_NEG** —— 已测帧整帧平移 50 px（只平移、不改形状），经
  :func:`ao_shaping.tools.slm.transfer.optical_probe.compare_flat_frames` 判比。

为什么离线数据不够
------------------
``latest/inputs.npz`` 的 ``measured`` 是 **121x121 窗口采样**（步长 2 CCD px），
模型预测也是同一网格；它既没有 ``_optical_probe_best.npz`` 的全幅实测帧，也不含
同一相位的重复帧。离线只能算出「窗口帧 vs 同相位预测」一簇，无法给正负两簇的
间隙定阈值。真实判比链路是 **全幅 CCD 帧 vs 121x121 窗口预测**（``_align_to_reference``
把全幅帧采样到预测网格），本脚本按这条链路取数据。

三个臂（--arm，一个进程一次设备占用）
------------------------------------
* ``pos``   —— 载入 ``latest`` 的相位/预测，下发其中 ``--samples`` 个相位、每个取
  ``--repeats`` 帧，得到 POS 与 SHAPE_NEG 两簇；
* ``drift`` —— 只下发 index 0 的相位，取 1 帧 + 该帧平移的若干变体，得到
  DRIFT_NEG 一簇（用于确认漂移上限在新窗口下的含义）；
* ``merge`` —— 不开设备，合并已有 ``calib.json`` 给出结论（可重复跑）。

设备纪律
--------
一个进程内**一次** SLM #1 + CCD #0 open，退出即关；开场做相位自检。曝光先自适应
到峰值落在满量程 15-85%，逐帧按该曝光取。参考环（AGENTS 纪律要求的「整形段光量
口径」）默认关闭（``--reference-inner-px 0``），因为本光路目前没有「有光且不与 0
级同变」的参考区（2026-12-08 r06 实测环内为本底）。

Outputs
-------
``data/debug/slm_transfer/<YYYYMMDD_HHMMSS>_best_phase_similarity_calib_<arm>/``:

* ``raw_frames.npz`` —— 每帧原始 uint16 帧 + 相位索引 + 曝光 + 平移量；
* ``calib.json``     —— 每对的 similarity / drift / 形状三轴 + 结论。

Keep this script
----------------
阈值已按本脚本结论写进 ``optical_probe.DEFAULT_MIN_BEST_SIMILARITY`` /
``DEFAULT_MAX_BEST_DRIFT_PX`` 的注释；脚本**不删**，换光路或相位库更新后重跑。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from loguru import logger

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

#: 台面最大帧（12-bit 时满量程 4095，8-bit 时 255）；曝光自适应把它压到 15-85%。
EXPOSURE_FLOOR_MS = 0.02
EXPOSURE_CEILING_MS = 20.0
#: 曝光自适应的峰值目标区间（满量程比例）。
PEAK_LOW, PEAK_HIGH = 0.15, 0.85
#: 平移负样本的偏移（CCD px，整帧 roll）。
DRIFT_SHIFTS: tuple[tuple[int, int], ...] = ((-50, 0), (50, 0), (0, -50), (0, 50))


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")


def _latest_dir() -> Path:
    roots = [p for p in (REPO / "data" / "slm_models").glob("*/latest")
             if (p / "inputs.npz").is_file()]
    if not roots:
        raise SystemExit("找不到带 inputs.npz 的 latest 目录")
    # 多台 SLM 的目录并存时按 mtime 取最新（避免手挑错目录）。
    return max(roots, key=lambda p: (p / "inputs.npz").stat().st_mtime)


def _load_latest(latest: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = np.load(latest / "inputs.npz")
    phases = np.asarray(payload["phases"], dtype=np.float32)
    measured = np.asarray(payload["measured"], dtype=np.float64)
    camera_xy = np.asarray(payload["camera_xy"], dtype=np.float64)
    return phases, measured, camera_xy


def _predictions(latest: Path, phases: np.ndarray, camera_xy: np.ndarray) -> np.ndarray:
    """用 latest 的冻结参数+同一相机网格重算预测（与落盘迭代一致，复用生产代码）。"""
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        load_frozen_parameters,
    )

    forward = FrozenDefocusForward(load_frozen_parameters(latest), camera_xy, device="cpu")
    out = []
    with np.errstate(all="ignore"):
        for phase in phases:
            pred = forward.predict(phase)[0].detach().cpu().numpy()
            out.append(np.asarray(pred, dtype=np.float64))
    return np.stack(out)


def _exposure_probe(camera: object, frame_probe) -> tuple[float, dict]:
    """二分式自适应曝光：把峰值压进 (PEAK_LOW, PEAK_HIGH) 满量程。"""
    full = 4095.0 if int(getattr(camera, "bit_depth", 12)) > 8 else 255.0
    lo, hi = EXPOSURE_FLOOR_MS, EXPOSURE_CEILING_MS
    history = []
    best = None
    for _ in range(12):
        mid = float(np.sqrt(lo * hi))
        exposure = float(camera.reset_exposure_time(mid))
        frame = frame_probe()
        peak = float(np.asarray(frame, dtype=np.float64).max())
        frac = peak / full
        history.append({"requested_ms": mid, "actual_ms": exposure, "peak": peak, "fraction": frac})
        if PEAK_LOW <= frac <= PEAK_HIGH:
            best = exposure
            break
        if frac < PEAK_LOW:
            lo = mid
        else:
            hi = mid
        if hi <= lo * 1.02:
            break
    if best is None:
        best = float(history[-1]["actual_ms"])
    return best, {"full_scale": full, "history": history, "chosen_ms": best}


def _grab(camera: object, exposure: float, repeats: int, settle_s: float) -> np.ndarray:
    camera.reset_exposure_time(exposure)
    frames = []
    for _ in range(int(repeats)):
        if settle_s > 0:
            time.sleep(settle_s)
        frames.append(np.asarray(camera.get_numpy_image(n_sample=1, skip_first=False)).copy())
    return np.stack(frames)


def _display(slm: object, phase: np.ndarray) -> None:
    slm.display_data(slm.create_phase_from_array(np.asarray(phase, dtype=np.float64)))


def _sample_on_grid(frame: np.ndarray, camera_xy: np.ndarray) -> np.ndarray:
    """把全幅相机帧按 ``camera_xy`` 的**绝对 CCD 坐标**采到参考网格。

    ``camera_xy`` 来自拟合数据，单位是 CCD 像元；相机帧是 2×2 合并后的
    (1296, 972)，因此采样坐标是 ``xy / 2``（2026-12-08 实测：这样得到的
    121x121 帧与 ``inputs.npz`` 同一相位的 ``measured`` 相关系数 > 0.96）。
    """
    from scipy.ndimage import map_coordinates

    return map_coordinates(
        np.asarray(frame, dtype=np.float64),
        [camera_xy[..., 1] / 2.0, camera_xy[..., 0] / 2.0],
        order=1, mode="nearest",
    )


def _pairs_pos(probe, camera_xy, frames_by_phase: dict[int, list[np.ndarray]],
               predictions: np.ndarray):
    rows = []
    for index, frames in frames_by_phase.items():
        reference = predictions[index]
        for frame in frames:
            current = _sample_on_grid(frame, camera_xy)
            rows.append({
                "kind": "POS", "phase_index": index, "reference_index": index,
                "comparison": _compare(probe, current, reference),
                "rescaled": True,
            })
    return rows


def _compare(probe, current: np.ndarray, reference: np.ndarray):
    comparison = probe.assess_best_phase(np.asarray(current), reference)
    if comparison is None:
        return None
    shape = comparison.shape_comparison
    return {
        "similarity": float(comparison.similarity),
        "drift_px": [float(comparison.drift_px[0]), float(comparison.drift_px[1])],
        "size_ratio": None if shape is None else float(shape.size_ratio),
        "aspect_mismatch": None if shape is None else float(shape.aspect_mismatch),
        "axis_tilt_deg": None if shape is None else float(shape.axis_tilt_deg),
        "angle_significant": None if shape is None else bool(shape.angle_significant),
        "shape_known": None if shape is None else bool(shape.known),
        "ok_full": bool(probe.best_phase_ok(comparison)),
    }


def _compare_aligned(probe, camera_xy, frame, reference, shift: tuple[int, int]):
    shifted = np.roll(np.roll(np.asarray(frame, dtype=np.float64), shift[1], axis=0),
                      shift[0], axis=1)
    return _compare(probe, _sample_on_grid(shifted, camera_xy), reference)


def _summarise(rows: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["kind"], []).append(row["comparison"])
    summary = {}
    for kind, items in groups.items():
        valid = [item for item in items if item is not None]
        sims = np.array([item["similarity"] for item in valid], dtype=float)
        drifts = np.array([max(abs(item["drift_px"][0]), abs(item["drift_px"][1]))
                           for item in valid], dtype=float)
        ratios = np.array([item["size_ratio"] for item in valid
                           if item["size_ratio"] is not None], dtype=float)
        summary[kind] = {
            "n": len(items),
            "n_compared": len(valid),
            "similarity": {
                "min": float(sims.min()) if sims.size else None,
                "median": float(np.median(sims)) if sims.size else None,
                "max": float(sims.max()) if sims.size else None,
                "pass_0.85": int((sims >= 0.85).sum()) if sims.size else 0,
            },
            "drift_px_axis_max": {
                "min": float(drifts.min()) if drifts.size else None,
                "median": float(np.median(drifts)) if drifts.size else None,
                "max": float(drifts.max()) if drifts.size else None,
                "pass_40": int((drifts <= 40.0).sum()) if drifts.size else 0,
            },
            "size_ratio": {
                "min": float(ratios.min()) if ratios.size else None,
                "median": float(np.median(ratios)) if ratios.size else None,
                "max": float(ratios.max()) if ratios.size else None,
                "pass_1.12": int(((1 / 1.12 <= ratios) & (ratios <= 1.12)).sum())
                if ratios.size else 0,
                "n": int(ratios.size),
            },
            "ok_full": int(sum(1 for item in valid if item["ok_full"])),
        }
    return summary


def cmd_run(args: argparse.Namespace) -> int:
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.slm.transfer import optical_probe as probe

    latest = Path(args.latest) if args.latest else _latest_dir()
    phases, _measured, camera_xy = _load_latest(latest)
    predictions = _predictions(latest, phases, camera_xy)
    indices = list(range(min(int(args.samples), phases.shape[0])))

    out = Path(args.out) if args.out else (
        REPO / "data" / "debug" / "slm_transfer" /
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_best_phase_similarity_calib_{args.arm}"
    )
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"输出目录非空：{out}")
    out.mkdir(parents=True, exist_ok=True)

    slm = Santec(slm_number=1, wavelength=1064, video_mode=0)
    camera = create_camera("daheng", cam_id=0, exposure_time_ms=1.0)
    started = _utc()
    rows: list[dict] = []
    exposure_info = None
    try:
        slm.open()
        from ao_shaping.drivers.slm.factory import require_drive_board_entry

        require_drive_board_entry(slm)
        camera.open()
        # 相位自检：开场读回的灰度应为 0（无残留叠加相位）。
        zero_gray = float(np.asarray(slm.create_phase_from_array(np.zeros((1200, 1920)))).max())
        logger.info(f"相位自检: 全零相位灰度最大值 {zero_gray:.0f}")
        _display(slm, phases[indices[0]])
        exposure, exposure_info = _exposure_probe(
            camera, lambda: camera.get_numpy_image(n_sample=1, skip_first=False)
        )
        logger.info(f"曝光自适应选定 {exposure:.4f} ms: {json.dumps(exposure_info['history'])}")

        frames_by_phase: dict[int, list[np.ndarray]] = {}
        raw_store: dict[str, np.ndarray] = {}
        if args.arm in ("pos", "all"):
            for index in indices:
                _display(slm, phases[index])
                frames = _grab(camera, exposure, int(args.repeats), float(args.settle_s))
                frames_by_phase[index] = list(frames)
                raw_store[f"phase_{index:03d}"] = frames
            rows.extend(_pairs_pos(probe, camera_xy, frames_by_phase, predictions))
            # SHAPE_NEG: 同一帧与另一发相位的预测
            for index, frames in frames_by_phase.items():
                other = (index + 3) % phases.shape[0]
                for frame in frames:
                    rows.append({
                        "kind": "SHAPE_NEG", "phase_index": index, "reference_index": other,
                        "comparison": _compare(
                            probe, _sample_on_grid(frame, camera_xy), predictions[other]
                        ),
                        "rescaled": True,
                    })
        if args.arm in ("drift", "all"):
            index = indices[0]
            _display(slm, phases[index])
            frames = _grab(camera, exposure, 1, float(args.settle_s))[0]
            raw_store["drift_base"] = frames[None]
            reference = predictions[index]
            for shift in DRIFT_SHIFTS:
                rows.append({
                    "kind": "DRIFT_NEG", "phase_index": index, "shift": list(shift),
                    "comparison": _compare_aligned(probe, camera_xy, frames, reference, shift),
                    "rescaled": True,
                })
        np.savez_compressed(out / "raw_frames.npz", exposure_ms=exposure, **raw_store)
    finally:
        try:
            _display(slm, np.zeros((1200, 1920)))
        except Exception:  # 复位失败不掩盖主异常
            pass
        try:
            camera.close()
        except Exception:
            pass
        try:
            slm.close()
        except Exception:
            pass

    verdict = {
        "schema": "best-phase-similarity-calib/v1",
        "arm": args.arm,
        "started": started,
        "finished": _utc(),
        "latest": str(latest),
        "exposure": exposure_info,
        "constants": {
            "DEFAULT_MIN_BEST_SIMILARITY": probe.DEFAULT_MIN_BEST_SIMILARITY,
            "DEFAULT_MAX_BEST_DRIFT_PX": probe.DEFAULT_MAX_BEST_DRIFT_PX,
            "DEFAULT_FLAT_HALF_WINDOW": probe.DEFAULT_FLAT_HALF_WINDOW,
            "DEFAULT_MAX_SIZE_RATIO": probe.DEFAULT_MAX_SIZE_RATIO,
        },
        "rows": rows,
        "summary": _summarise(rows),
    }
    (out / "calib.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    logger.info(f"写盘: {out / 'calib.json'}")
    print(json.dumps(verdict["summary"], indent=2, ensure_ascii=False))
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    """把多个 arm 的 calib.json 合起来给结论（不开设备）。"""
    paths = [Path(p) for p in args.input]
    rows = []
    for path in paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        for row in document.get("rows", []):
            row = dict(row)
            row["source"] = str(path)
            rows.append(row)
    summary = _summarise(rows)
    verdict = {"schema": "best-phase-similarity-calib-merged/v1",
               "sources": [str(p) for p in paths], "summary": summary,
               "constants": rows and json.loads(paths[0].read_text(encoding="utf-8")).get("constants")}
    out = Path(args.out) if args.out else paths[0].parent.parent / "merged_calib.json"
    out.write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info(f"合并结论: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="一次设备占用取一个臂的数据")
    run.add_argument("--arm", choices=("pos", "drift", "all"), default="pos")
    run.add_argument("--samples", type=int, default=8, help="下发多少个相位")
    run.add_argument("--repeats", type=int, default=3, help="每个相位取几帧")
    run.add_argument("--settle-s", type=float, default=0.2)
    run.add_argument("--latest", default=None)
    run.add_argument("--out", default=None)
    run.set_defaults(func=cmd_run)
    merge = sub.add_parser("merge", help="合并多个 calib.json")
    merge.add_argument("--input", nargs="+", required=True)
    merge.add_argument("--out", default=None)
    merge.set_defaults(func=cmd_merge)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
