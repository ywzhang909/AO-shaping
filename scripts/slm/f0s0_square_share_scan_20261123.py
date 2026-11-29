"""F0/S0 方窗重测：默认仅写计划，离线分析不导入设备驱动。

F0 是固定 r0 平场零级盘暗减积分；S0 是同一方窗平场暗减积分，
只从分子扣除。box_share=S/F0，flat_box_share=S0/F0（不是独立分离
的 0 级），zero_order_share_g0=G0/F0，plus1_share=G1/F0（不是 0 级）。
方框内占比与 0 级占比不可互相代入/换算。积分函数按路径复用预注册分析器。
单帧基准门仅用于本扫描，不修改预注册计划。无单位或分母换算。

执行时必须提供 --phase-dir，其中 side_<边长>.npy 是预先冻结的全幅弧度
相位；脚本不猜测光路映射、不重新优化相位。--target-center 为所有尺寸冻结
的 CCD row/col；默认沿用 efficiency_match 的实测中心。--analyze-dir 只读
输入目录，结果写 --out；支持本脚本 journal 或 efficiency_match 采集格式。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

SLM_SERIAL = "22030108"
CAM_SERIAL = "FJB24112232"
SHARE_NAMES = ("box_share", "flat_box_share", "zero_order_share_g0", "plus1_share")


def load_analyzer() -> Any:
    """按文件路径加载冻结的光度学实现，不导入硬件。"""
    name = "f0s0_registered_analyzer"
    if name not in sys.modules:
        path = Path(__file__).with_name("efficiency_match_analyze_20261123.py")
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def append_row(root: Path, row: dict[str, Any]) -> None:
    with (root / "journal.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prepare_output(root: Path, overwrite: bool) -> None:
    """只允许显式覆盖，不删除目录中其他文件。"""
    if root.exists() and any(root.iterdir()) and not overwrite:
        raise FileExistsError(f"目录非空，拒绝覆盖: {root}; 使用 --overwrite 显式允许")
    root.mkdir(parents=True, exist_ok=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/debug/f0s0_share_scan"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run-plan", "--plan", action="store_true")
    mode.add_argument("--analyze-dir", type=Path)
    mode.add_argument("--self-test", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--sides", nargs="+", type=int, default=[100, 200, 400, 600, 900, 1200])
    p.add_argument("--exposure-ms", type=float, default=0.04)
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--saturation-fraction", type=float, default=0.9)
    p.add_argument("--bracket-flats", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--zero-exclusion-px", type=float, default=48.0)
    p.add_argument("--blaze-period-px", type=float, default=128.0)
    p.add_argument("--blaze-axis", choices=["panel_x", "panel_y"], default="panel_x")
    p.add_argument("--wait-until-idle", type=float, default=0.0, metavar="SECONDS")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--phase-dir", type=Path)
    p.add_argument("--target-center", nargs=2, type=float, default=[1104.8427044240864, 1224.4160271278206])
    p.add_argument("--r0-px", type=float, default=48.0)
    p.add_argument("--r1-px", type=float, default=60.0)
    p.add_argument("--separation-px", type=float, default=59.1)
    p.add_argument("--separation-search-px", type=float, default=25.0)
    return p


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    matrix: list[dict[str, Any]] = []

    def add(role: str, side: int | None = None) -> None:
        matrix.append({"id": f"{len(matrix):04d}_{role}", "role": role, "side_px": side,
                       "order": len(matrix), "exposure_ms_requested": args.exposure_ms,
                       "exposure_ms_readback": None, "raw_uncropped": True})

    add("flat_global_pre")
    for side in args.sides:
        if args.bracket_flats:
            add("flat_pre", side)
        add("shaping_square", side)
        if args.bracket_flats:
            add("flat_post", side)
    add("blaze")
    add("flat_global_post")
    config = {
        "schema": "f0s0_square_share_scan_v1", "sides": args.sides,
        "exposure_ms_requested": args.exposure_ms, "exposure_ms_readback": None,
        "exposure_ms": None, "camera_full_scale": 4095, "seed": args.seed,
        "slm_serial": SLM_SERIAL, "cam_serial": CAM_SERIAL,
        "slm_number": args.slm_number, "cam_id": args.cam_id,
        "slm_wavelength_nm": 1064, "two_pi_gray_planned": 993,
        "camera_model": "Daheng MER2-507-23GM NIR", "pixel_size_um_planned": 2.2,
        "target_center_rc": args.target_center, "dark_source": "camera_library",
        "roi_frozen": {"r0_px": args.r0_px, "r1_px": args.r1_px,
                       "side_px": args.sides[0], "separation_seed_px": args.separation_px,
                       "separation_search_px": args.separation_search_px,
                       "zero_order_exclusion_px": args.zero_exclusion_px,
                       "saturation_fraction": args.saturation_fraction},
        "blaze_period_px": args.blaze_period_px, "blaze_axis": args.blaze_axis,
        "bracket_flats": args.bracket_flats,
    }
    return {"mode": "plan_only", "hardware_calls": 0, "config": config, "matrix": matrix,
            "expected_science_frames": len(matrix), "warmup_discard_frames_per_phase": 3,
            "expected_discard_frames": 3 * (len(matrix) + 1), "cooldown_s": 20,
            "settle_s": 0.5, "preflight_max_steps": 12,
            "preflight": "全平，曝光从请求值开始每次 ×0.5；原始未暗减 max < fraction×4095；最多12档，回读不再下降则失败；失败建议降低激光功率并重采同曝光暗帧，不采科学帧",
            "dark": "BaseCamera.get_dark_frame(readback, allow_nearest=False)，serial-keyed 库；每帧键控同曝光；缺失则停止，不伪造暗场",
            "lock": "DeviceLock.default() 独占；--wait-until-idle 秒内轮询",
            "gates": ["原始帧饱和排除所有积分/均值；shaping 饱和整尺寸 excluded",
                      "相邻有效 flat F0 相对变化 >5% 后一帧 drift，不参与均值",
                      "每尺寸本地可用 flat 少于2: undeterminable/f0_reference_single_frame",
                      "窗口越界、占比越界、缺暗场优先 undeterminable"],
            "phase_source": "--phase-dir/side_<side>.npy 冻结全幅弧度相位，记录 sha256"}


def in_bounds(shape: tuple[int, ...], center: tuple[float, float], radius: float) -> bool:
    return all(c - radius >= 0 and c + radius <= n - 1 for c, n in zip(center, shape, strict=True))


def frames_from_journal(root: Path, journal: list[dict[str, Any]], config: dict[str, Any]) -> list[Any]:
    """支持本脚本任意边长 id 与既有采集目录的冻结 id；不认识的角色跳过。"""
    em = load_analyzer()
    raw_dir = root / "raw"
    frames: list[Any] = []
    role_map = dict(em.ROLE_BY_ID)
    role_map.update({"shaping_square": "shaping", "blaze": "blaze",
                     "flat_global_pre": "flat_global_pre", "flat_global_post": "flat_global_post"})
    for entry in journal:
        if entry.get("event", "frame") not in {"frame", "dark", None}:
            continue
        frame_id = str(entry.get("id", ""))
        role = entry.get("role") or role_map.get(frame_id.removesuffix("_r2"))
        if role is None and entry.get("id") in em.ROLE_BY_ID:
            role = em.ROLE_BY_ID[frame_id]
        if role is None:
            logger.warning("未知帧 {}，跳过", frame_id)
            continue
        raw_file = entry.get("raw_file") or entry.get("dark_file") or entry.get("file")
        path = em._resolve_raw_path(raw_dir, entry, frame_id)
        if path is None and raw_file:
            candidate = raw_dir / Path(raw_file).name
            path = candidate if candidate.is_file() else None
        if path is None:
            logger.warning("帧 {} 缺 raw，跳过", frame_id)
            continue
        exposure = entry.get("exposure_ms_readback") or entry.get("exposure_ms") or config.get("exposure_ms", 0)
        meta = {"side_px": entry.get("side_px")}
        frames.append(em.Frame(frame_id=frame_id, role=role, pass_index=1, path=path,
                               timestamp=em.parse_timestamp(entry.get("timestamp", entry.get("timestamp_utc", 0))),
                               exposure_ms=float(exposure or 0),
                               saturated_count=int(entry.get("saturated_count") or entry.get("saturated_pixels") or 0),
                               phase_hash=entry.get("phase_hash"), meta=meta))
    return frames


def analyze_dir(root: Path) -> dict[str, Any]:
    """复用冻结积分函数；所有门先于占比发布。"""
    em = load_analyzer()
    config = em.read_json(root / "config.json")
    th = em.thresholds_from_config(config)
    journal = em.read_journal(root / "journal.jsonl")
    frames = frames_from_journal(root, journal, config)
    # 保留原 journal 元数据，既有采集 shaping 也支持。
    dark_candidates = [f for f in frames if f.role != "dark" or
                       (not f.saturated_count and
                        not np.any(em.load_image(f) >= th.saturation_fraction * 4095))]
    dark, dark_info = em.resolve_dark(root, dark_candidates, config)
    expected_exposure = float(config.get("exposure_ms_readback") or config.get("exposure_ms") or 0)
    if dark is not None and expected_exposure > 0 and abs(float(dark_info["exposure_ms"] or 0) - expected_exposure) > 0.02 * expected_exposure:
        dark = None
        dark_info["note"] = "暗帧曝光与冻结读回曝光不一致；不换算"
    rows: list[dict[str, Any]] = []
    valid: dict[str, np.ndarray] = {}
    flats: list[tuple[Any, dict[str, Any]]] = []
    center: tuple[float, float] | None = None
    previous_f0: float | None = None
    for frame in frames:
        raw = em.load_image(frame)
        saturated_count = int(np.count_nonzero(raw >= th.saturation_fraction * 4095))
        row = {"id": frame.frame_id, "role": frame.role,
               "side_px": frame.meta.get("side_px"), "saturated": bool(saturated_count or frame.saturated_count),
               "saturated_count": saturated_count, "drift": False, "integrated": False}
        rows.append(row)
        if row["saturated"] or dark is None or frame.role == "dark":
            continue
        if raw.shape != dark.shape:
            row["reason"] = "dark_shape_mismatch"
            continue
        image = np.clip(raw - dark, 0.0, None)
        if frame.role.startswith("flat"):
            if center is None:
                center = em.refine_centroid(image, em.global_peak(image))
            if not in_bounds(image.shape, center, th.r0):
                row["reason"] = "f0_window_out_of_bounds"
                continue
            f0 = em.integrate(image, em.disk_mask(image.shape, center, th.r0))
            drift = previous_f0 is not None and abs(f0 - previous_f0) / max(abs(previous_f0), 1e-12) > 0.05
            previous_f0 = f0
            row.update(f0=f0, drift=drift, integrated=True)
            flats.append((frame, row))
        valid[frame.frame_id] = image
    if "target_center_rc" in config:
        target = tuple(config["target_center_rc"])
    else:
        landing = next((valid[f.frame_id] for f in frames
                        if f.role == "shaping" and f.frame_id in valid), None)
        target = (em.refine_centroid(landing, em.global_peak(landing))
                  if landing is not None else center) or (0.0, 0.0)
    sides = config.get("sides", [th.side])
    results: list[dict[str, Any]] = []
    for side in sides:
        shape_frames = [(f, r) for f, r in zip(frames, rows, strict=True)
                        if f.role in {"shaping", "shaping_square"}
                        and (f.meta.get("side_px") is None or f.meta["side_px"] == side)]
        refs = [(f, r) for f, r in flats if not r["drift"]
                and (f.meta.get("side_px") == side or ("sides" not in config))]
        # 无 bracket 模式显式用首尾全局 flat；有 bracket 时不偷偷用全局补足。
        if config.get("bracket_flats") is False:
            refs = [(f, r) for f, r in flats if not r["drift"] and f.role.startswith("flat_global")]
        item: dict[str, Any] = {"side_px": side, "status": "ok", "reasons": [],
                                "reference_ids": [f.frame_id for f, _ in refs], "shares": {},
                                "eta_s": None, "eta_s_identity_diff": None}
        reasons = item["reasons"]
        if any(r["saturated"] for _, r in shape_frames):
            item["status"] = "excluded"
            reasons.append("shaping_saturated")
        if dark is None:
            reasons.append("dark_missing")
        if len(refs) < 2:
            reasons.append("f0_reference_single_frame")
        usable = [(f, r) for f, r in shape_frames if f.frame_id in valid and not r["saturated"]]
        if not usable:
            reasons.append("shaping_missing")
        blaze = [f for f in frames if f.role == "blaze" and f.frame_id in valid]
        if not blaze:
            reasons.append("blaze_missing_or_saturated")
        all_images = [valid[f.frame_id] for f, _ in refs + usable]
        if any(not in_bounds(im.shape, target, float(side) / 2) for im in all_images):
            reasons.append("square_window_out_of_bounds")
        if reasons:
            if item["status"] != "excluded":
                item["status"] = "undeterminable"
            results.append(item)
            continue
        assert center is not None
        f0 = float(np.mean([r["f0"] for _, r in refs]))
        s0 = float(np.mean([em.integrate(valid[f.frame_id], em.square_mask(valid[f.frame_id].shape, target, side)) for f, _ in refs]))
        s = float(np.mean([em.integrate(valid[f.frame_id], em.square_mask(valid[f.frame_id].shape, target, side)) for f, _ in usable]))
        g0s: list[float] = []
        g1s: list[float] = []
        for f in blaze:
            image = valid[f.frame_id]
            plus, _ = em.find_order_peaks(image, center, th)
            if plus is None or not in_bounds(image.shape, (plus[1], plus[2]), th.r1):
                reasons.append("plus1_not_locatable_or_window_out_of_bounds")
                break
            g0s.append(em.integrate(image, em.disk_mask(image.shape, center, th.r0)))
            g1s.append(em.integrate(image, em.disk_mask(image.shape, (plus[1], plus[2]), th.r1)))
        if reasons or f0 <= 0:
            item.update(status="undeterminable")
            if f0 <= 0:
                reasons.append("f0_nonpositive")
            results.append(item)
            continue
        definitions = {
            "box_share": (s, f"side={side}px", "S/F0；方框内能量占比"),
            "flat_box_share": (s0, f"side={side}px", "S0/F0；平场同方窗基线，不是独立分离的 0 级能量"),
            "zero_order_share_g0": (float(np.mean(g0s)), f"r0={th.r0}px", "G0/F0；blaze 中心 0 级诊断占比"),
            "plus1_share": (float(np.mean(g1s)), f"r1={th.r1}px", "G1/F0；+1 级占比，不是 0 级占比"),
        }
        for name, (numerator, window, definition) in definitions.items():
            item["shares"][name] = {"value": em._ratio(numerator, f0), "numerator": numerator,
                                    "denominator": f"F0：平场固定 r0={th.r0}px 零级盘暗减积分均值；不扣 S0",
                                    "denominator_value": f0, "window": window, "definition": definition}
        item["eta_s"] = em._ratio(s - s0, f0)
        item["eta_s_identity_diff"] = abs(item["eta_s"] - (item["shares"]["box_share"]["value"] - item["shares"]["flat_box_share"]["value"]))
        assert item["eta_s_identity_diff"] <= 1e-9
        if any(not 0 <= v["value"] <= 1 for v in item["shares"].values()) or not 0 <= item["eta_s"] <= 1:
            item.update(status="undeterminable", shares={}, eta_s=None, eta_s_identity_diff=None)
            reasons.append("efficiency_out_of_bounds")
        else:
            for _, row in usable:
                row["integrated"] = True
        results.append(item)
    return {"mode": "offline_analysis", "device_usage": "离线分析，未占用设备", "config": config,
            "dark": dark_info, "frames": rows, "sizes": results,
            "warning": "方框内占比与 0 级占比不可互相代入/换算"}


def write_results(out: Path, result: dict[str, Any]) -> None:
    write_json(out / "summary.json", result)
    fields = ["side_px", "status", "reasons", "metric", "value", "numerator", "denominator",
              "denominator_value", "window", "definition"]
    with (out / "shares.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in result["sizes"]:
            for metric in SHARE_NAMES:
                writer.writerow({"side_px": item["side_px"], "status": item["status"],
                                 "reasons": ";".join(item["reasons"]), "metric": metric,
                                 **item["shares"].get(metric, {})})
    cfg = result["config"]
    exposure_cfg = cfg.get("exposure_ms", cfg.get("exposure"))
    if isinstance(exposure_cfg, dict):  # efficiency_match 采集格式: 嵌套 exposure 段
        exposure = exposure_cfg.get("readback_ms", exposure_cfg.get("requested_ms"))
    else:
        exposure = exposure_cfg
    exposure_requested = cfg.get(
        "exposure_ms_requested",
        exposure_cfg.get("requested_ms") if isinstance(exposure_cfg, dict) else None,
    )
    device_cfg = cfg.get("device") if isinstance(cfg.get("device"), dict) else {}
    slm_cfg = device_cfg.get("slm") if isinstance(device_cfg.get("slm"), dict) else {}
    cam_cfg = device_cfg.get("camera") if isinstance(device_cfg.get("camera"), dict) else {}
    slm_serial = cfg.get("slm_serial", slm_cfg.get("serial"))
    cam_serial = cfg.get("cam_serial", cam_cfg.get("serial"))
    lines = ["# F0/S0 方窗占比重测摘要", "", result["device_usage"],
             f"SLM: {slm_serial}；相机: {cam_serial}",
             f"曝光请求: {exposure_requested} ms；读回: {cfg.get('exposure_ms_readback', exposure)} ms", "",
             "方框内占比与 0 级占比不可互相代入/换算。S0 只从分子扣，不改 F0。",
             "flat_box_share 不是独立分离的 0 级能量；plus1_share 是 +1 级，不是 0 级。", "",
             "| side px | 门状态 | box_share S/F0 | flat_box_share S0/F0 | zero_order_share_g0 G0/F0 | plus1_share G1/F0 | eta_s | 原因 |",
             "|---|---|---|---|---|---|---|---|"]
    for item in result["sizes"]:
        values = [str(item["shares"].get(name, {}).get("value", "—")) for name in SHARE_NAMES]
        lines.append("| " + " | ".join([str(item["side_px"]), item["status"], *values, str(item["eta_s"]), ";".join(item["reasons"])]) + " |")
    lines += ["", "每项 denominator/window/definition 见 summary.json 与 shares.csv；分母均为该尺寸有效平场固定 r0 盘暗减积分均值。",
              "漂移 >5% 的 flat 不入均值；本脚本单帧基准门：有效本地 flat 少于2即不可判定。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def execute(args: argparse.Namespace, plan: dict[str, Any]) -> None:
    """唯一硬件入口；调用者必须显式指定 --execute。"""
    if args.phase_dir is None:
        raise ValueError("--execute 需要 --phase-dir 冻结各尺寸相位")
    phases = {side: np.load(args.phase_dir / f"side_{side}.npy", allow_pickle=False) for side in args.sides}
    from ao_shaping.drivers.ccd.common import create_camera, get_camera_exposure_ms, set_camera_exposure_ms
    from ao_shaping.drivers.slm.factory import require_drive_board_entry
    from ao_shaping.drivers.slm.santec import Santec, SlotRotator
    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.slm.transfer.hardware import prepare_camera_sdk
    from ao_shaping.utils.slm.phase_display import phase_to_slm_grayscale

    lock = DeviceLock.default()
    deadline = time.monotonic() + args.wait_until_idle
    while not lock.acquire(timeout=0.0):
        if time.monotonic() >= deadline:
            raise RuntimeError("设备忙，未取得独占锁")
        time.sleep(1)
    cam = slm = None
    rotator = None
    released: dict[str, Any] = {}
    cfg = plan["config"]
    try:
        logger.warning("占用 SLM #{}、Daheng 相机及光路；不控制激光开关", args.slm_number)
        prepare_camera_sdk("daheng")
        slm = Santec(slm_number=args.slm_number, video_mode=0)
        slm.open()
        require_drive_board_entry(slm)
        panel = (int(slm.Panel_Res[1]), int(slm.Panel_Res[0]))
        wavelength, gray_2pi = slm.get_wavelength_info()
        if str(slm.serial_number) != SLM_SERIAL or float(wavelength) != 1064:
            raise RuntimeError("SLM 身份/波长不符")
        if any(p.shape != panel or not np.isfinite(p).all() for p in phases.values()):
            raise ValueError("冻结相位必须为有限数值且等于全幅 Panel_Res")
        slm.set_phase_overlay(None)
        rotator = SlotRotator(slm)
        cam = create_camera("daheng", args.cam_id, exposure_time_ms=args.exposure_ms, bit_depth=12)
        cam.open()
        if str(cam.serial_number) != CAM_SERIAL or cam.bit_depth != 12:
            raise RuntimeError("相机序列号/12bit 读回不符")
        cfg.update(slm_serial=str(slm.serial_number), cam_serial=str(cam.serial_number),
                   two_pi_gray_readback=int(gray_2pi), pixel_size_um_readback=cam.require_pixel_size_um())
        flat_gray = np.zeros(panel, dtype=np.uint16)
        rotator.display_data(slm, flat_gray, 0.5)
        (args.out / "raw").mkdir(exist_ok=True)
        requested = args.exposure_ms
        exposure = None
        previous_readback: float | None = None
        for step in range(12):
            set_camera_exposure_ms(cam, requested)
            readback = float(get_camera_exposure_ms(cam))
            for _ in range(3):
                cam.get_numpy_image(n_sample=1, skip_first=False)
            raw = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
            path = f"raw/preflight_{step:02d}_raw.npy"
            np.save(args.out / path, raw)
            append_row(args.out, {"event": "preflight", "raw_file": path, "timestamp": now(),
                                  "exposure_ms_requested": requested, "exposure_ms_readback": readback,
                                  "raw_max": float(raw.max()), "saturated_count": int(np.count_nonzero(raw >= args.saturation_fraction * 4095))})
            if float(raw.max()) < args.saturation_fraction * 4095:
                exposure = readback
                break
            if previous_readback is not None and readback >= previous_readback:
                break
            previous_readback = readback
            requested *= 0.5
        if exposure is None:
            raise RuntimeError("曝光预检失败：降低激光功率、检查曝光下限并重采同曝光暗帧；未采科学帧")
        cfg.update(exposure_ms=exposure, exposure_ms_readback=exposure)
        write_json(args.out / "config.json", cfg)
        dark = cam.get_dark_frame(exposure, allow_nearest=False)
        if dark is None:
            raise RuntimeError("serial-keyed 库缺同读回曝光暗帧；请先遮光采暗场")
        np.save(args.out / "raw/dark_raw.npy", dark.mean)
        append_row(args.out, {"id": "dark", "role": "dark", "raw_file": "raw/dark_raw.npy",
                              "exposure_ms": exposure, "timestamp": now(), "cam_serial": cfg["cam_serial"]})
        axis = 1 if args.blaze_axis == "panel_x" else 0
        ramp = np.arange(panel[axis], dtype=np.float64) * (2 * np.pi / args.blaze_period_px)
        blaze = np.broadcast_to(ramp[None, :] if axis == 1 else ramp[:, None], panel).copy()
        for item in plan["matrix"]:
            phase = phases[item["side_px"]] if item["role"] == "shaping_square" else blaze if item["role"] == "blaze" else np.zeros(panel)
            gray = flat_gray if item["role"].startswith("flat") else phase_to_slm_grayscale(phase, slm=slm)
            rotator.display_data(slm, gray, 0.5)
            for _ in range(3):
                cam.get_numpy_image(n_sample=1, skip_first=False)
            readback = float(get_camera_exposure_ms(cam))
            if abs(readback - exposure) > 1e-9:
                raise RuntimeError("曝光读回变化，停止科学采集")
            if cam.get_dark_frame(readback, allow_nearest=False) is None:
                raise RuntimeError("逐帧同曝光暗帧键失效")
            raw = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
            path = f"raw/{item['id']}_raw.npy"
            np.save(args.out / path, raw)
            count = int(np.count_nonzero(raw >= args.saturation_fraction * 4095))
            append_row(args.out, {**item, "event": "frame", "raw_file": path, "timestamp": now(),
                                  "phase_hash": hashlib.sha256(np.ascontiguousarray(phase).tobytes()).hexdigest(),
                                  "exposure_ms_requested": exposure, "exposure_ms_readback": readback,
                                  "exposure_ms": readback, "slm_serial": str(slm.serial_number),
                                  "cam_serial": str(cam.serial_number), "saturated": count > 0,
                                  "saturated_count": count, "dark_key": f"{cam.serial_number}:{readback}ms"})
            rotator.display_data(slm, flat_gray, 0.5)
            start = time.monotonic()
            time.sleep(20)
            append_row(args.out, {"event": "cooldown", "after": item["id"], "actual_s": time.monotonic() - start})
    finally:
        for name, device in (("camera", cam), ("slm", slm)):
            if device is not None:
                try:
                    if name == "slm":
                        rotator.display_data(slm, np.zeros((int(slm.Panel_Res[1]), int(slm.Panel_Res[0])), dtype=np.uint16), 0.5)
                    device.close()
                    released[name] = True
                except Exception as exc:
                    released[name] = str(exc)
        lock.release()
        append_row(args.out, {"event": "release", "timestamp": now(), "closed": released, "lock_released": True})
        logger.warning("设备释放 {}；关闭状态 {}", now(), released)


def synthetic_dataset(root: Path, scenario: str = "normal") -> None:
    """合成包含暗场、flat、整形、blaze 的离线夹具。"""
    root.mkdir(parents=True, exist_ok=True)
    (root / "raw").mkdir(exist_ok=True)
    args = parser().parse_args(["--sides", "6", "--r0-px", "12", "--r1-px", "3", "--separation-px", "24", "--separation-search-px", "3", "--zero-exclusion-px", "8", "--target-center", "32", "32"])
    cfg = build_plan(args)["config"]
    cfg.update(exposure_ms=0.04, exposure_ms_readback=0.04)
    write_json(root / "config.json", cfg)
    em = load_analyzer()
    dark = np.full((65, 65), 15.0)
    spot = 100.0 * np.exp(-((np.ogrid[:65, :65][0] - 32) ** 2 + (np.ogrid[:65, :65][1] - 32) ** 2) / 32.0)
    shaped = spot + em.square_mask(dark.shape, (32, 32), 6) * 3.0
    blaze = spot * 0.2 + em.disk_mask(dark.shape, (32, 56), 2) * 40.0
    records = [("dark", dark, None), ("flat_pre", dark + spot, 6),
               ("shaping_square", dark + shaped, 6), ("flat_post", dark + spot * (1.5 if scenario == "drift" else 1), 6),
               ("blaze", dark + blaze, None)]
    for index, (role, image, side) in enumerate(records):
        if scenario == "saturated" and role == "shaping_square":
            image[0, 0] = 4095
        if scenario == "single" and role == "flat_post":
            image[0, 0] = 4095
        path = f"raw/{index}_{role}_raw.npy"
        np.save(root / path, image)
        append_row(root, {"id": str(index), "role": role, "side_px": side, "raw_file": path, "exposure_ms": 0.04, "timestamp": index})


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="f0s0_") as temp:
        root = Path(temp)
        for scenario in ("normal", "saturated", "drift", "single"):
            synthetic_dataset(root / scenario, scenario)
            result = analyze_dir(root / scenario)
            item = result["sizes"][0]
            if scenario == "normal":
                assert set(item["shares"]) == set(SHARE_NAMES)
                assert item["eta_s_identity_diff"] <= 1e-9
            elif scenario == "saturated":
                assert item["status"] == "excluded" and not item["shares"]
                assert all(not r["integrated"] for r in result["frames"] if r["saturated"])
            else:
                assert "f0_reference_single_frame" in item["reasons"]
        args = parser().parse_args(["--plan", "--out", str(root / "plan")])
        assert build_plan(args)["hardware_calls"] == 0
        assert main(["--plan", "--out", str(root / "plan")]) == 0
    logger.info("F0/S0 self-test passed；未占用设备")


def main(argv: list[str] | None = None) -> int:
    p = parser()
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if (any(s <= 0 for s in args.sides) or len(set(args.sides)) != len(args.sides)
            or args.exposure_ms <= 0 or not 0 < args.saturation_fraction <= 1
            or min(args.r0_px, args.r1_px, args.blaze_period_px) <= 0):
        p.error("尺寸、曝光、半径与周期须正数；尺寸不重复；饱和比例须在 (0,1]")
    try:
        if args.analyze_dir and args.out.resolve() == args.analyze_dir.resolve():
            raise ValueError("离线分析输出必须与输入目录分离")
        prepare_output(args.out, args.overwrite)
        # 只清空本脚本 journal，--overwrite 不删除其他文件。
        (args.out / "journal.jsonl").write_text("", encoding="utf-8")
        if args.analyze_dir:
            result = analyze_dir(args.analyze_dir)
            write_json(args.out / "config.json", result["config"])
            write_json(args.out / "plan.json", {"mode": "offline_analysis", "hardware_calls": 0, "input": str(args.analyze_dir)})
        else:
            plan = build_plan(args)
            write_json(args.out / "plan.json", plan)
            write_json(args.out / "config.json", plan["config"])
            if args.execute:
                execute(args, plan)
                result = analyze_dir(args.out)
                result.update(mode="hardware_capture_analysis", device_usage="采集后设备已释放，关闭状态见 journal release")
            else:
                result = {"mode": "plan_only", "device_usage": "计划模式，未占用设备", "config": plan["config"], "sizes": []}
                logger.info("计划: {} 科学帧；顺序 {}；未占用设备", plan["expected_science_frames"], [r["role"] for r in plan["matrix"]])
        write_results(args.out, result)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("{}", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
