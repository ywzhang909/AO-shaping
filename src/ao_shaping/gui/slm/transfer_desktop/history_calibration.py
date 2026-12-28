"""历史归档光路标定字段提取 (由 ``history_formats.calibration_fields`` 按需调用)。

只读、纯离线; 按归档实际落盘内容提取字段, 缺项不补默认值。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ao_shaping.gui.slm.transfer_desktop.archive_replay import ArchiveEntry
from ao_shaping.gui.slm.transfer_desktop.history_formats import (
    KIND_WS_OPMPC,
    KIND_ZERNIKE_CLOSED_LOOP,
    WS_RECORD_NAME,
    _COLLECTED_FILE_NAMES,
    _is_ws_archive_dir,
    _is_zernike_run_dir,
    _iter_sort_key,
    _read_json,
)
from ao_shaping.utils.io.replay_archive import REPLAY_SCHEMA, SESSION_FILE

__all__ = ["calibration_fields"]


# --------------------------------------------------------------- 标定字段提取
def _fmt_num(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None if value is None else str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return None
        if number.is_integer():
            return str(int(number))
        return f"{number:.6g}"
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _fmt_pair(value: Any, unit: str = "") -> str | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    first = _fmt_num(value[0])
    second = _fmt_num(value[1])
    if first is None or second is None:
        return None
    text = f"({first}, {second})"
    return f"{text} {unit}" if unit else text


def _fmt_size(value: Any) -> str | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return _fmt_pair(value)
    first = _fmt_num(value[0])
    second = _fmt_num(value[1])
    if first is None or second is None:
        return None
    return f"{first}×{second} px"


def _fmt_num_list(values: Any, unit: str = "") -> str | None:
    if not isinstance(values, (list, tuple)) or not values:
        return None
    parts: list[str] = []
    for value in values:
        text = _fmt_num(value)
        if text is None:
            return None
        parts.append(text)
    joined = ", ".join(parts)
    return f"{joined} {unit}" if unit else joined


def _fmt_sign(value: Any) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return f"{int(value):+d}"
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return f"{int(value):+d}"
    if isinstance(value, str):
        text = value.strip()
        if text in ("+", "-"):
            return f"{text}1"
        return text or None
    return None


def _fmt_matrix(value: Any) -> str | None:
    if not isinstance(value, (list, tuple)):
        return None
    rows: list[str] = []
    for row in value:
        if isinstance(row, (list, tuple)):
            nums = [_fmt_num(item) for item in row]
            if any(num is None for num in nums):
                return None
            rows.append("[" + ", ".join(num or "" for num in nums) + "]")
        else:
            num = _fmt_num(row)
            if num is None:
                return None
            rows.append(num)
    return "[" + ", ".join(rows) + "]"


def _put(fields: dict[str, str], key: str, value: Any) -> None:
    if key in fields:
        return
    if value is None:
        return
    text = str(value).strip()
    if text:
        fields[key] = text


def _put_ms(fields: dict[str, str], key: str, value: Any) -> None:
    number = _fmt_num(value)
    if number is not None:
        _put(fields, key, f"{number} ms")


def _put_px(fields: dict[str, str], key: str, value: Any) -> None:
    number = _fmt_num(value)
    if number is not None:
        _put(fields, key, f"{number} px")


def _collect_calibration_dict(cal: Any, fields: dict[str, str]) -> None:
    if not isinstance(cal, dict):
        return
    cx = _fmt_num(cal.get("pupil_cx_slm"))
    cy = _fmt_num(cal.get("pupil_cy_slm"))
    if cx is not None and cy is not None:
        _put(fields, "光瞳中心", f"({cx}, {cy}) SLM px")
    _put_px(fields, "工作门控半径", cal.get("working_gate_radius_px"))
    jac = _fmt_matrix(cal.get("jacobian_2x2"))
    if jac is not None:
        _put(fields, "载波雅可比", f"{jac} CCD px/(cyc·SLM px)")
    _put_px(fields, "载波周期", cal.get("carrier_period_px"))
    if cal.get("carrier_axis") is not None:
        _put(fields, "载波轴", str(cal["carrier_axis"]))
    sign = _fmt_sign(cal.get("carrier_sign"))
    if sign is not None:
        _put(fields, "载波符号", sign)
    fx = _fmt_num(cal.get("carrier_fx_cyc_per_px"))
    fy = _fmt_num(cal.get("carrier_fy_cyc_per_px"))
    if fx is not None and fy is not None:
        _put(fields, "载波频率", f"fx={fx}, fy={fy} cyc/px")
    size = _fmt_size(cal.get("roi_size"))
    if size is not None:
        _put(fields, "ROI 尺寸", size)
    center = _fmt_pair(cal.get("roi_center"), "px")
    if center is not None:
        _put(fields, "ROI 中心", center)
    zero = _fmt_pair(cal.get("zero_xy_ccd"), "px")
    if zero is not None:
        _put(fields, "零级位置", zero)
    _put_ms(fields, "推荐曝光", cal.get("recommended_start_exposure_ms"))
    if cal.get("source_path"):
        _put(fields, "标定来源", cal["source_path"])


def _collect_slm_dict(slm: Any, fields: dict[str, str]) -> None:
    if not isinstance(slm, dict):
        return
    wavelength = _fmt_num(slm.get("wavelength_nm"))
    if wavelength is not None:
        _put(fields, "波长", f"{wavelength} nm")
    sx = _fmt_num(slm.get("shift_x"))
    sy = _fmt_num(slm.get("shift_y"))
    if sx is not None and sy is not None:
        _put(fields, "SLM 位移", f"x={sx}, y={sy} px")


def _collect_devices_dict(devices: Any, fields: dict[str, str]) -> None:
    if not isinstance(devices, dict):
        return
    wave = devices.get("wavelength_gray")
    if isinstance(wave, (list, tuple)) and len(wave) >= 2:
        nm = _fmt_num(wave[0])
        gray = _fmt_num(wave[1])
        if nm is not None:
            _put(fields, "波长", f"{nm} nm" + (f" (2π 灰度 {gray})" if gray else ""))
    rng = devices.get("exposure_range_ms")
    if isinstance(rng, (list, tuple)) and len(rng) >= 2:
        lo, hi = _fmt_num(rng[0]), _fmt_num(rng[1])
        if lo is not None and hi is not None:
            _put(fields, "曝光范围", f"{lo}~{hi} ms")
    bit = _fmt_num(devices.get("bit_depth"))
    if bit is not None:
        _put(fields, "位深", f"{bit} bit")


def _collect_stage1_legacy(data: dict[str, Any], fields: dict[str, str]) -> None:
    s1a = data.get("stage1a_flat")
    if isinstance(s1a, dict):
        zero = _fmt_pair(s1a.get("zero_xy_ccd"), "px")
        if zero is not None:
            _put(fields, "零级位置", zero)
        _put_ms(fields, "曝光", s1a.get("converged_exposure_ms"))
    s1b = data.get("stage1b_pupil")
    if isinstance(s1b, dict):
        pupil = s1b.get("recommended_pupil")
        if isinstance(pupil, dict):
            cx = _fmt_num(pupil.get("centre_x_slm"))
            cy = _fmt_num(pupil.get("centre_y_slm"))
            if cx is not None and cy is not None:
                _put(fields, "光瞳中心", f"({cx}, {cy}) SLM px")
            _put_px(fields, "工作门控半径", pupil.get("working_gate_radius_px"))
            _put_px(fields, "光瞳 80% 半径", pupil.get("disc_r80_px"))
    s1c = data.get("stage1c_carrier_roi")
    if isinstance(s1c, dict):
        size = _fmt_size(s1c.get("roi_actual_size"))
        if size is not None:
            _put(fields, "ROI 尺寸", size)
        center = _fmt_pair(s1c.get("roi_actual_center"), "px")
        if center is not None:
            _put(fields, "ROI 中心", center)
        best = s1c.get("best_carrier")
        if isinstance(best, dict):
            _put_px(fields, "载波周期", best.get("period_px"))
            if best.get("axis") is not None:
                _put(fields, "载波轴", str(best["axis"]))
            sign = _fmt_sign(best.get("sign"))
            if sign is not None:
                _put(fields, "载波符号", sign)
            fx = _fmt_num(best.get("fx_cyc_per_px"))
            fy = _fmt_num(best.get("fy_cyc_per_px"))
            if fx is not None and fy is not None:
                _put(fields, "载波频率", f"fx={fx}, fy={fy} cyc/px")
            shift = _fmt_pair(best.get("first_order_xy_ccd"), "px")
            if shift is not None:
                _put(fields, "一级光斑", shift)
        jac = s1c.get("jacobian")
        if isinstance(jac, dict):
            matrix = _fmt_matrix(jac.get("jacobian_ccd_px_per_cyc_per_slm_px"))
            if matrix is not None:
                _put(fields, "载波雅可比", f"{matrix} CCD px/(cyc·SLM px)")
        ladder = s1c.get("roi_exposure_ladder")
        if isinstance(ladder, list):
            safe = [
                row
                for row in ladder
                if isinstance(row, dict)
                and row.get("saturated_px", 1) == 0
                and isinstance(row.get("peak"), (int, float))
                and row["peak"] <= 3000
            ]
            if safe:
                _put_ms(fields, "推荐曝光", safe[-1].get("exposure_ms"))


def _collect_stage0_new(data: dict[str, Any], fields: dict[str, str]) -> None:
    slm = data.get("slm")
    if isinstance(slm, dict):
        _collect_slm_dict(slm, fields)
    camera = data.get("camera")
    if isinstance(camera, dict):
        shape = _fmt_size(camera.get("sensor_shape"))
        if shape is not None:
            _put(fields, "相机画幅", shape)
        rng = camera.get("exposure_range")
        if isinstance(rng, (list, tuple)) and len(rng) >= 2:
            lo, hi = _fmt_num(rng[0]), _fmt_num(rng[1])
            if lo is not None and hi is not None:
                _put(fields, "曝光范围", f"{lo}~{hi} ms")
    zero = data.get("zero_order")
    if isinstance(zero, dict):
        mean = _fmt_pair(zero.get("mean"), "px")
        if mean is not None:
            _put(fields, "零级位置", mean)
        _put_px(fields, "零级重复性", zero.get("std_px"))
    candidates = data.get("roi_candidates")
    if isinstance(candidates, list) and candidates:
        sizes: list[str] = []
        centers: list[str] = []
        for row in candidates:
            if not isinstance(row, dict):
                continue
            size = _fmt_size(row.get("roi_size"))
            if size is not None and size not in sizes:
                sizes.append(size)
            cx = _fmt_num(row.get("cx"))
            cy = _fmt_num(row.get("cy"))
            if cx is not None and cy is not None:
                center = f"({cx}, {cy}) px"
                if center not in centers:
                    centers.append(center)
        if sizes:
            _put(fields, "候选 ROI 尺寸", "; ".join(sizes))
        if centers:
            _put(fields, "候选 ROI 中心", "; ".join(centers))
    else:
        cands = data.get("candidate_rois")
        if isinstance(cands, list):
            sizes = [text for text in (_fmt_size(v) for v in cands) if text]
            if sizes:
                _put(fields, "候选 ROI 尺寸", "; ".join(sizes))
    ladder = data.get("exposure_ladder")
    if isinstance(ladder, list) and ladder:
        steps = [row.get("exposure_ms") for row in ladder if isinstance(row, dict)]
        text = _fmt_num_list(steps, "ms")
        if text is not None:
            _put(fields, "曝光阶梯", text)
    else:
        text = _fmt_num_list(data.get("exposure_ladder_ms"), "ms")
        if text is not None:
            _put(fields, "曝光阶梯", text)
    analysis = data.get("ladder_analysis")
    if isinstance(analysis, dict):
        text = _fmt_num_list(analysis.get("recommended_exposure_ms"), "ms")
        if text is not None:
            _put(fields, "推荐曝光", text)


def _collect_stage1_new(data: dict[str, Any], fields: dict[str, str]) -> None:
    geometry = data.get("geometry")
    if isinstance(geometry, dict):
        size = _fmt_size(geometry.get("roi_size"))
        if size is not None:
            _put(fields, "ROI 尺寸", size)
        center = _fmt_pair(geometry.get("roi_center_xy"), "px")
        if center is not None:
            _put(fields, "ROI 中心", center)
        predicted = _fmt_pair(geometry.get("predicted_plus1_ccd"), "px")
        if predicted is not None:
            _put(fields, "推算 +1 级", predicted)
        _put_px(fields, "最大半宽", geometry.get("max_half_px"))
    align = data.get("alignment")
    if isinstance(align, dict):
        spot = _fmt_pair(align.get("spot_ccd_xy"), "px")
        if spot is not None:
            _put(fields, "对准光斑", spot)
        residual = _fmt_pair(align.get("shift_px"), "px")
        if residual is not None:
            _put(fields, "对准残差", residual)
        _put_ms(fields, "曝光", align.get("exposure_ms"))
    exposure = data.get("exposure")
    if isinstance(exposure, dict):
        _put_ms(fields, "曝光", exposure.get("actual_ms"))
        selection = exposure.get("selection")
        if isinstance(selection, dict):
            _put_ms(fields, "曝光", selection.get("chosen_ms"))
            rec = selection.get("recommended_exposure_ms")
            if isinstance(rec, (list, tuple)) and rec:
                text = _fmt_num_list(rec, "ms")
                if text is not None:
                    _put(fields, "推荐曝光", text)
    zero = _fmt_pair(data.get("stage0_zero_order_mean"), "px")
    if zero is not None:
        _put(fields, "零级位置", zero)


def _collect_dynamic_record(data: dict[str, Any], fields: dict[str, str]) -> None:
    stage0 = data.get("stage0")
    if isinstance(stage0, dict):
        camera = stage0.get("camera")
        if isinstance(camera, dict):
            size = _fmt_size(camera.get("window_size"))
            if size is not None:
                _put(fields, "相机窗口", size)
            center = _fmt_pair(camera.get("window_center"), "px")
            if center is not None:
                _put(fields, "相机窗口中心", center)
            rng = camera.get("exposure_range_ms")
            if isinstance(rng, (list, tuple)) and len(rng) >= 2:
                lo, hi = _fmt_num(rng[0]), _fmt_num(rng[1])
                if lo is not None and hi is not None:
                    _put(fields, "曝光范围", f"{lo}~{hi} ms")
        slm = stage0.get("slm")
        if isinstance(slm, dict):
            _collect_slm_dict(slm, fields)
            wave = slm.get("wavelength_gray")
            if isinstance(wave, (list, tuple)) and len(wave) >= 2:
                nm = _fmt_num(wave[0])
                gray = _fmt_num(wave[1])
                if nm is not None:
                    _put(fields, "波长", f"{nm} nm" + (f" (2π 灰度 {gray})" if gray else ""))
    static = data.get("stage2_static")
    if isinstance(static, dict):
        _put_ms(fields, "曝光", static.get("shaping_exposure_ms"))
        residual = _fmt_pair(static.get("spot_shift_ccd_xy"), "px")
        if residual is not None:
            _put(fields, "光斑平移", residual)
    _collect_stage1_legacy(data, fields)


def _collect_config_obj(data: dict[str, Any], fields: dict[str, str]) -> None:
    _collect_devices_dict(data.get("devices"), fields)
    _collect_slm_dict(data.get("slm"), fields)
    zero = _fmt_pair(data.get("zero_xy"), "px")
    if zero is not None:
        _put(fields, "零级位置", zero)
    exposure = data.get("exposure")
    if isinstance(exposure, dict):
        _put_ms(fields, "曝光", exposure.get("final_ms"))
    roi = data.get("roi")
    if isinstance(roi, dict):
        eff_size = roi.get("effective_size")
        size = _fmt_size(eff_size if eff_size is not None else roi.get("requested_size"))
        if size is not None:
            _put(fields, "ROI 尺寸", size)
        eff_center = roi.get("effective_center")
        center = _fmt_pair(
            eff_center if eff_center is not None else roi.get("requested_center"), "px"
        )
        if center is not None:
            _put(fields, "ROI 中心", center)
        _put_px(fields, "离零级余量", roi.get("clearance_from_zero_order_px"))
    exposure_roi = data.get("exposure_roi")
    if isinstance(exposure_roi, dict):
        _put_ms(fields, "曝光", exposure_roi.get("ms"))
    nested = data.get("config")
    if isinstance(nested, dict):
        periods = nested.get("carrier_periods")
        if isinstance(periods, list) and periods:
            text = _fmt_num_list(periods, "px")
            if text is not None:
                _put(fields, "载波周期候选", text)
        _put_ms(fields, "曝光", nested.get("entry_exposure_ms"))
    args = data.get("args")
    if isinstance(args, dict):
        _put_ms(fields, "曝光", args.get("exposure_ms"))
    carrier = data.get("carrier")
    if isinstance(carrier, dict):
        _put_ms(fields, "曝光", carrier.get("exposure_ms"))
        zero = _fmt_pair(carrier.get("zero_xy"), "px")
        if zero is not None:
            _put(fields, "零级位置", zero)
        entries = carrier.get("entries")
        if isinstance(entries, list) and entries:
            axes: list[str] = []
            signs: list[str] = []
            periods: list[str] = []
            for row in entries:
                if not isinstance(row, dict):
                    continue
                axis = str(row.get("axis") or "").strip()
                if axis and axis not in axes:
                    axes.append(axis)
                sign = _fmt_sign(row.get("sign"))
                if sign is not None and sign not in signs:
                    signs.append(sign)
                period = _fmt_num(row.get("period"))
                if period is not None and period not in periods:
                    periods.append(period)
            parts: list[str] = []
            if axes:
                parts.append("轴 " + "/".join(axes))
            if signs:
                parts.append("符号 " + "/".join(signs))
            if periods:
                parts.append("周期 " + "/".join(periods) + " px")
            if parts:
                _put(fields, "载波配置", ", ".join(parts))
        pupil = carrier.get("pupil_reference")
        if isinstance(pupil, dict):
            cx = _fmt_num(pupil.get("cx_panel"))
            cy = _fmt_num(pupil.get("cy_panel"))
            if cx is not None and cy is not None:
                _put(fields, "参考光瞳中心", f"({cx}, {cy}) SLM px")
            _put_px(fields, "参考光瞳半径", pupil.get("R_w_mean"))


def _collect_zernike_metrics_obj(data: dict[str, Any], fields: dict[str, str]) -> None:
    shift = _fmt_pair(data.get("slm_shift"), "px")
    if shift is not None:
        _put(fields, "SLM 位移", shift)
    _put_px(fields, "相位半径", data.get("phase_radius"))
    gain = _fmt_num(data.get("gain"))
    if gain is not None:
        _put(fields, "增益", gain)
    leak = _fmt_num(data.get("leak"))
    if leak is not None:
        _put(fields, "泄漏", leak)


def _collect_zernike_report_obj(data: dict[str, Any], fields: dict[str, str]) -> None:
    device = data.get("device")
    if isinstance(device, dict):
        _collect_slm_dict(device.get("slm"), fields)
        wfs = device.get("wfs")
        if isinstance(wfs, dict):
            _put_ms(fields, "WFS 曝光", wfs.get("exposure_time_ms"))
    shift = _fmt_pair(data.get("shift"), "px")
    if shift is not None:
        _put(fields, "SLM 位移", shift)
    if data.get("shift_x") is not None or data.get("shift_y") is not None:
        sx = _fmt_num(data.get("shift_x"))
        sy = _fmt_num(data.get("shift_y"))
        if sx is not None and sy is not None:
            _put(fields, "SLM 位移", f"x={sx}, y={sy} px")
    _put_px(fields, "矩阵半径", data.get("matrix_radius"))
    _put_px(fields, "相位半径", data.get("zernike_radius_px"))
    wavelength = _fmt_num(data.get("wavelength_nm"))
    if wavelength is not None:
        _put(fields, "波长", f"{wavelength} nm")
    closed = data.get("closed_loop")
    if isinstance(closed, dict):
        gain = _fmt_num(closed.get("gain"))
        if gain is not None:
            _put(fields, "增益", gain)
        leak = _fmt_num(closed.get("leak"))
        if leak is not None:
            _put(fields, "泄漏", leak)


def _collect_zernike_run(run_dir: Path, fields: dict[str, str]) -> None:
    if run_dir.is_dir():
        iter_dirs = sorted(
            (
                child
                for child in run_dir.iterdir()
                if child.is_dir()
                and child.name.startswith("iter")
                and (child / "metrics.json").is_file()
            ),
            key=_iter_sort_key,
        )
        for iter_dir in iter_dirs:
            obj = _read_json(iter_dir / "metrics.json")
            if isinstance(obj, dict):
                _collect_zernike_metrics_obj(obj, fields)
    current = run_dir if run_dir.is_dir() else run_dir.parent
    for ancestor in (current, *current.parents[:8]):
        manifest_path = ancestor / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = _read_json(manifest_path)
        if not isinstance(manifest, dict):
            break
        report_name = manifest.get("report")
        if isinstance(report_name, str) and report_name:
            for candidate_root in (ancestor.parent, ancestor):
                report_path = candidate_root / report_name
                if report_path.is_file():
                    report = _read_json(report_path)
                    if isinstance(report, dict):
                        _collect_zernike_report_obj(report, fields)
                    break
            if "标定来源" not in fields:
                _put(fields, "标定来源", report_name)
        break


def _collect_obj(obj: Any, path: Path, fields: dict[str, str]) -> None:
    if not isinstance(obj, dict):
        return
    if obj.get("schema") == "ws_opmpc_history/1" or "calibration" in obj and isinstance(obj.get("calibration"), dict):
        _collect_calibration_dict(obj.get("calibration"), fields)
    if "stage1b_pupil" in obj or "stage1c_carrier_roi" in obj:
        _collect_stage1_legacy(obj, fields)
    if isinstance(obj.get("geometry"), dict) and (
        "roi_size" in obj["geometry"] or "stage0_zero_order_mean" in obj
    ):
        _collect_stage1_new(obj, fields)
    if "roi_candidates" in obj or "exposure_ladder_ms" in obj:
        _collect_stage0_new(obj, fields)
    if "stage0" in obj and isinstance(obj.get("stage0"), dict):
        _collect_dynamic_record(obj, fields)
    elif isinstance(obj.get("stage2_static"), dict):
        _collect_dynamic_record(obj, fields)
    if any(key in obj for key in ("devices", "config", "zero_xy", "carrier", "args")):
        _collect_config_obj(obj, fields)
    if "closed_loop" in obj and any(
        key in obj for key in ("matrix_radius", "chosen_radius", "device")
    ):
        _collect_zernike_report_obj(obj, fields)
    if "zernike_radius_px" in obj or "coefficients_lam" in obj:
        _collect_zernike_report_obj(obj, fields)
    _collect_devices_dict(obj.get("devices"), fields)
    _collect_slm_dict(obj.get("slm"), fields)
    if path.name == "manifest.json" and isinstance(obj.get("report"), str):
        pass


def _collect_ws_manifest(path: Path, fields: dict[str, str]) -> None:
    manifest = _read_json(path)
    if not isinstance(manifest, dict):
        return
    _collect_calibration_dict(manifest.get("calibration"), fields)


def _collect_dir_metadata(directory: Path, fields: dict[str, str]) -> None:
    if not directory.is_dir():
        return
    ws_manifest = directory / WS_RECORD_NAME
    if ws_manifest.is_file():
        _collect_ws_manifest(ws_manifest, fields)
    for name in _COLLECTED_FILE_NAMES:
        candidate = directory / name
        if not candidate.is_file():
            continue
        obj = _read_json(candidate)
        if isinstance(obj, dict):
            _collect_obj(obj, candidate, fields)


def calibration_fields(entry: ArchiveEntry) -> dict[str, str]:
    """按归档实际落盘内容提取光路标定字段 (缺项不补默认值)。

    支持 WS-OPMPC 新/旧归档、Zernike 闭环归档与离轴 JSON 归档; 旧 ``*.pkl``
    条目会尝试读取同目录的 ``record/config/optical_path_record`` 元数据。
    """
    fields: dict[str, str] = {}
    path = Path(entry.path)
    try:
        kind = entry.kind
        if kind == REPLAY_SCHEMA:
            _collect_ws_manifest(path / SESSION_FILE, fields)
            _collect_dir_metadata(path, fields)
        elif kind == KIND_WS_OPMPC or (path.is_dir() and _is_ws_archive_dir(path)):
            directory = path if path.is_dir() else path.parent
            _collect_ws_manifest(directory / WS_RECORD_NAME, fields)
            _collect_dir_metadata(directory, fields)
        elif kind == KIND_ZERNIKE_CLOSED_LOOP or _is_zernike_run_dir(path):
            _collect_zernike_run(path, fields)
            _collect_dir_metadata(path, fields)
        elif path.is_file():
            directory = path.parent
            if path.suffix.lower() == ".json":
                obj = _read_json(path)
                if isinstance(obj, dict):
                    _collect_obj(obj, path, fields)
            elif path.suffix.lower() == ".jsonl":
                _collect_dir_metadata(directory, fields)
            else:
                _collect_dir_metadata(directory, fields)
        elif path.is_dir():
            _collect_dir_metadata(path, fields)
    except (OSError, ValueError, TypeError):
        return fields
    return fields
