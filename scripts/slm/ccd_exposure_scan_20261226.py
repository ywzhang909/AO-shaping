"""解析初相实验前的同轮全幅曝光扫描。"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (PROJECT, PROJECT / "src", PROJECT / "libs")]

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.tools.kernels.device_mutex import (
    default_lock_path,
    find_device_using_processes,
    format_occupier_lines,
)
from ao_shaping.tools.slm.init_ablation import (
    ROOT,
    SOURCE,
    save,
    scan_config,
    hardware,
    usb_binding,
    check_settings,
)
from ao_shaping.tools.slm.ws_opmpc.bench import RealWSOPMPCBench
from ao_shaping.utils.image.offaxis_roi import TargetSpec
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration

WORK_MS = (0.02, 0.04, 0.06, 0.08, 0.10)
PROBE_MS = (0.20, 0.50, 1.00)
GAIN_DB = 0.0
REPEATS = 5
SATURATION = 4095
Row = dict[str, Any]


def occupancy() -> Row:
    hits = find_device_using_processes(exclude_pids=(os.getpid(), os.getppid()))
    lock = default_lock_path()
    return dict(
        utc=datetime.now(UTC).isoformat(),
        lock=str(lock),
        lock_exists=lock.exists(),
        occupiers=format_occupier_lines(hits),
        pids=[p.pid for p in hits],
    )


def scan(
    bench: RealWSOPMPCBench,
    cal: Stage1Calibration,
    panels: dict[str, np.ndarray],
    out: Path,
    rows: list[Row],
) -> Row:
    x, y = cal.roi_center
    w, h = cal.roi_size
    candidates = []
    for ms in WORK_MS + PROBE_MS:
        level: Row = dict(requested_ms=ms, phases={}, probe=ms in PROBE_MS)
        rows.append(level)
        level["applied_ms"] = bench.set_exposure_ms(ms)
        check_settings(bench._cam, ms, level)
        if not math.isclose(level["applied_ms"], ms, abs_tol=1e-6):
            raise RuntimeError("曝光设置返回值不符")
        for name, panel in panels.items():
            frames: list[Row] = []
            phase: Row = dict(frames=frames)
            level["phases"][name] = phase
            t = bench.push_phase(panel)
            for i in range(REPEATS):
                frame = bench.grab_after_settle(t, settle_s=0.12, discard_frames=1)
                path = f"raw/{name}_{round(ms * 1000)}us_{i}.npy"
                np.save(out / path, frame)
                item: Row = dict(path=path, shape=frame.shape)
                frames.append(item)
                if frame.shape != cal.ccd_size[::-1]:
                    raise RuntimeError("CCD未返回全幅")
                roi = frame[y - h // 2 : y + h // 2, x - w // 2 : x + w // 2]
                item.update(
                    peak=int(frame.max()),
                    saturated_px=int(np.count_nonzero(frame >= SATURATION)),
                    roi_peak=int(roi.max()),
                    roi_median=float(np.median(roi)),
                )
                item["valid"] = (
                    item["saturated_px"] == 0
                    and item["roi_median"] + 5 < item["roi_peak"] < SATURATION
                )
            check_settings(bench._cam, ms, phase)
            peaks = [f["peak"] for f in frames]
            phase.update(
                peak_max=max(peaks),
                peak_min=min(peaks),
                peak_mean=float(np.mean(peaks)),
                peak_std=float(np.std(peaks)),
                valid=all(f["valid"] for f in frames),
            )
        phases = level["phases"].values()
        level["peak"] = max(p["peak_max"] for p in phases)
        level["eligible"] = not level["probe"] and all(p["valid"] for p in phases)
        if level["eligible"]:
            candidates.append(level)
        save(out / "exposure_scan.json", rows)
        if level["peak"] >= SATURATION:
            break
    if not candidates:
        raise RuntimeError("没有两种相位均通过的工作曝光")
    best = min(
        candidates, key=lambda r: (not 2000 <= r["peak"] <= 3600, abs(r["peak"] - 2800))
    )
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--show-usb",
        action="store_true",
        help="仅显示唯一FT601本次连接标识，不打开设备",
    )
    mode.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--confirm-old-only",
        metavar="USB",
        help="已现场核对旧板铭牌与接线，确认仅旧板可达且全程不换线，传入--show-usb完整输出",
    )
    args = parser.parse_args()
    if args.show_usb:
        print(usb_binding())
        return 0
    if not args.confirm_old_only:
        parser.error("需先确认物理隔离并提供--confirm-old-only")
    out = PROJECT / ROOT / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    source = PROJECT / SOURCE
    expected = json.loads(source.read_text(encoding="utf8"))["stage0"]
    camera = expected["camera"]["serial_number"]
    drive = expected["slm"]["drive_board_id"]
    serial = expected["slm"]["serial_number"]
    if not all((camera, drive, serial)):
        raise ValueError("缺少设备身份")
    cal = Stage1Calibration.from_record_file(source)
    record: Row = dict(
        round_id=out.name,
        opened=False,
        close_returned=False,
        source=str(source),
        roi_center=cal.roi_center,
        roi_size=cal.roi_size,
    )

    shaper = OffAxisPhysicalShaper(cal)
    if (
        not shaper.use_cuda_graph
        or shaper._get_or_capture_cuda_graph(24, 0.85, 0.98) is None
    ):
        raise RuntimeError("缺少CUDA Graph")
    square = shaper.smooth_quadratic_init(
        TargetSpec("square", half_w_px=75, half_h_px=75)
    )
    panels = {
        name: shaper.compose_panel_gray(p)[0].copy()
        for name, p in [("zero", torch.zeros_like(shaper.mask_t)), ("square", square)]
    }
    initial = dict(
        drive_id=drive,
        slm_serial=serial,
        ccd_serial=camera,
        ccd_exposure_ms=WORK_MS[0],
        ccd_gain_db=GAIN_DB,
        isolated_usb=args.confirm_old_only,
    )
    (out / "raw").mkdir()
    rows: list[Row] = []
    before = occupancy()
    save(out / "precheck.json", before)
    if before["lock_exists"] or before["pids"]:
        print("等待设备", before, flush=True)
        return 4
    try:
        with hardware(out, cal, initial, scan_record=record) as bench:
            best = scan(bench, cal, panels, out, rows)
            ms = best["requested_ms"]
            bench.set_exposure_ms(ms)
            check_settings(bench._cam, ms, record)
        record["verified_at_utc"] = datetime.now(UTC).isoformat()
    except Exception as exc:
        record["error"] = repr(exc)
        if not record["opened"] and "占用" in str(exc) and "-10002" not in repr(exc):
            print("等待设备", exc, flush=True)
            return 4
        raise
    finally:
        record["after"] = occupancy()
        save(out / "optical_path_record.json", record)
        save(out / "exposure_scan.json", rows)
    cfg = {
        k: record[k]
        for k in (
            "round_id",
            "verified_at_utc",
            "drive_id",
            "ccd_serial",
            "slm_serial",
            "isolated_usb",
            "ccd_exposure_ms",
            "ccd_gain_db",
        )
    }
    cfg.update(camera="daheng", verified=True)
    save(out / "ccd_config.json", cfg)
    scan_config(out / "ccd_config.json")
    print("选定曝光(ms)", ms, "峰值", best["peak"], "释放后", record["after"])
    return 4 if record["after"]["lock_exists"] or record["after"]["pids"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
