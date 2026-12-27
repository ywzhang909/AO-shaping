"""离轴限时闭环的标定与仿真台架几何校验。

只做离线几何自检：标定参数（ROI、零级、雅可比、光瞳、载波）与台架
（ROI、eval/ctrl/fft/patch/psf/曝光）必须自洽且彼此一致。任何不一致
抛出 ``ValueError``；通过时返回可落盘的几何证据字典。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ao_shaping.utils.slm.offaxis_calibration import (
    FULL_H,
    FULL_W,
    PANEL_H,
    PANEL_W,
    Stage1Calibration,
)

__all__ = ["validate_calibration", "validate_geometry"]

_ATOL = 1e-6


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} 必须为正整数: {value!r}")
    out = int(value)
    if out <= 0:
        raise ValueError(f"{name} 必须为正整数: {value!r}")
    return out


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须为有限数值: {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须为有限数值: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} 必须为有限数值: {value!r}")
    return out


def _finite_pair(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (tuple, list, np.ndarray)) or len(value) != 2:
        raise ValueError(f"{name} 必须为二元组: {value!r}")
    return _finite_number(value[0], f"{name}[0]"), _finite_number(value[1], f"{name}[1]")


def _pos_int_pair(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, (tuple, list, np.ndarray)) or len(value) != 2:
        raise ValueError(f"{name} 必须为二元组: {value!r}")
    return _positive_int(value[0], f"{name}[0]"), _positive_int(value[1], f"{name}[1]")


def _close(a: float, b: float, name: str) -> None:
    if abs(float(a) - float(b)) > _ATOL:
        raise ValueError(f"{name} 不一致: {a!r} != {b!r}")


def validate_calibration(cal: Stage1Calibration) -> dict[str, Any]:
    """校验冻结标定的几何自洽性并返回证据字典。"""
    if not hasattr(cal, "roi_size"):
        raise ValueError("缺少标定对象")

    ccd = getattr(cal, "ccd_size", (FULL_W, FULL_H))
    ccd_w, ccd_h = _pos_int_pair(ccd, "ccd_size")
    limit_w = min(ccd_w, FULL_W)
    limit_h = min(ccd_h, FULL_H)

    w, h = _pos_int_pair(cal.roi_size, "roi_size")
    cx, cy = _finite_pair(cal.roi_center, "roi_center")
    if not (
        0 < w <= limit_w
        and 0 < h <= limit_h
        and w / 2 <= cx <= limit_w - w / 2
        and h / 2 <= cy <= limit_h - h / 2
    ):
        raise ValueError("ROI 超出传感器范围")

    zx, zy = _finite_pair(cal.zero_xy_ccd, "zero_xy_ccd")
    if not (0 <= zx <= limit_w and 0 <= zy <= limit_h):
        raise ValueError("零级坐标超出传感器范围")
    zero_dx = max((cx - w / 2) - zx, 0.0, zx - (cx + w / 2))
    zero_dy = max((cy - h / 2) - zy, 0.0, zy - (cy + h / 2))
    zero_clearance = math.hypot(zero_dx, zero_dy)
    if zero_clearance <= 0.0:
        raise ValueError("零级位于 ROI 内，无法保证隔离")

    jac = np.asarray(cal.jacobian_2x2, dtype=np.float64)
    if jac.shape != (2, 2) or not np.isfinite(jac).all():
        raise ValueError("标定雅可比无效")
    if np.linalg.matrix_rank(jac) != 2 or abs(float(np.linalg.det(jac))) <= 1e-9:
        raise ValueError("标定雅可比奇异")

    pupil_cx = _finite_number(cal.pupil_cx_slm, "pupil_cx_slm")
    pupil_cy = _finite_number(cal.pupil_cy_slm, "pupil_cy_slm")
    pupil_r = _finite_number(cal.working_gate_radius_px, "working_gate_radius_px")
    if pupil_r <= 0.0:
        raise ValueError("工作光瞳半径必须为正")
    if not (
        pupil_cx - pupil_r >= 0.0
        and pupil_cx + pupil_r <= PANEL_W
        and pupil_cy - pupil_r >= 0.0
        and pupil_cy + pupil_r <= PANEL_H
    ):
        raise ValueError("光瞳超出 SLM 面板范围")

    period = _positive_int(cal.carrier_period_px, "carrier_period_px")
    axis = str(cal.carrier_axis)
    if axis not in ("x", "y"):
        raise ValueError(f"载波轴无效: {axis!r}")
    sign = int(cal.carrier_sign)
    if sign not in (-1, 1):
        raise ValueError(f"载波方向无效: {cal.carrier_sign!r}")
    fx = _finite_number(cal.carrier_fx_cyc_per_px, "carrier_fx_cyc_per_px")
    fy = _finite_number(cal.carrier_fy_cyc_per_px, "carrier_fy_cyc_per_px")
    expected_fx = sign / period if axis == "x" else 0.0
    expected_fy = sign / period if axis == "y" else 0.0
    _close(fx, expected_fx, "carrier_fx_cyc_per_px")
    _close(fy, expected_fy, "carrier_fy_cyc_per_px")

    return {
        "roi_size": [w, h],
        "roi_center": [cx, cy],
        "ccd_size": [ccd_w, ccd_h],
        "zero_xy_ccd": [zx, zy],
        "zero_roi_clearance_px": zero_clearance,
        "jacobian_rank": 2,
        "pupil": [pupil_cx, pupil_cy, pupil_r],
        "carrier": {
            "axis": axis,
            "sign": sign,
            "period_px": period,
            "fx_cyc_per_px": fx,
            "fy_cyc_per_px": fy,
        },
    }


def _compare_calibration(cal: Stage1Calibration, other: Stage1Calibration) -> None:
    """核对台架内部标定与调用方标定一致（仅比较几何字段）。"""
    w, h = _pos_int_pair(cal.roi_size, "roi_size")
    ow, oh = _pos_int_pair(other.roi_size, "bench.roi_size")
    if (w, h) != (ow, oh):
        raise ValueError(f"台架 ROI 与标定不一致: {(ow, oh)} != {(w, h)}")
    for name in ("roi_center", "zero_xy_ccd"):
        a = _finite_pair(getattr(cal, name), name)
        b = _finite_pair(getattr(other, name), f"bench.{name}")
        _close(a[0], b[0], f"bench.{name}[0]")
        _close(a[1], b[1], f"bench.{name}[1]")
    for name in ("pupil_cx_slm", "pupil_cy_slm", "working_gate_radius_px"):
        _close(
            _finite_number(getattr(cal, name), name),
            _finite_number(getattr(other, name), f"bench.{name}"),
            f"bench.{name}",
        )
    jac = np.asarray(cal.jacobian_2x2, dtype=np.float64)
    other_jac = np.asarray(other.jacobian_2x2, dtype=np.float64)
    if jac.shape != (2, 2) or other_jac.shape != (2, 2):
        raise ValueError("台架雅可比形状无效")
    if not np.allclose(jac, other_jac, rtol=0.0, atol=_ATOL):
        raise ValueError("台架雅可比与标定不一致")
    for name in ("carrier_fx_cyc_per_px", "carrier_fy_cyc_per_px"):
        _close(
            _finite_number(getattr(cal, name), name),
            _finite_number(getattr(other, name), f"bench.{name}"),
            f"bench.{name}",
        )
    checks = (
        ("carrier_period_px", lambda v, n: _positive_int(v, n)),
        ("carrier_sign", lambda v, n: int(v)),
    )
    for name, conv in checks:
        if conv(getattr(cal, name), name) != conv(getattr(other, name), name):
            raise ValueError(f"bench.{name} 与标定不一致")
    if str(cal.carrier_axis) != str(other.carrier_axis):
        raise ValueError("bench.carrier_axis 与标定不一致")


def validate_geometry(cal: Stage1Calibration, bench: Any) -> dict[str, Any]:
    """校验标定与仿真台架几何一致，返回几何证据字典。"""
    evidence = validate_calibration(cal)

    roi = getattr(bench, "roi_size", None)
    if roi is None:
        raise ValueError("台架缺少 roi_size")
    w, h = _pos_int_pair(cal.roi_size, "roi_size")
    bw, bh = _pos_int_pair(roi, "bench.roi_size")
    if (bw, bh) != (w, h):
        raise ValueError(f"台架 ROI 与标定不一致: {(bw, bh)} != {(w, h)}")

    eval_size = _pos_int_pair(getattr(bench, "eval_size", None), "bench.eval_size")
    ctrl_grid = _positive_int(getattr(bench, "ctrl_grid", None), "bench.ctrl_grid")
    fft_size = _positive_int(getattr(bench, "fft_size", None), "bench.fft_size")
    if fft_size < ctrl_grid:
        raise ValueError(f"台架 fft_size 小于 ctrl_grid: {fft_size} < {ctrl_grid}")
    patch_slm_px = _positive_int(
        getattr(bench, "patch_slm_px", None), "bench.patch_slm_px"
    )
    pupil_r = evidence["pupil"][2]
    if patch_slm_px < 2.0 * pupil_r:
        raise ValueError(
            f"台架 patch_slm_px={patch_slm_px} 无法覆盖光瞳直径 {2.0 * pupil_r:.1f}"
        )
    if patch_slm_px > PANEL_W or patch_slm_px > PANEL_H:
        raise ValueError(f"台架 patch_slm_px 超出 SLM 面板: {patch_slm_px}")
    psf_sigma_px = _finite_number(
        getattr(bench, "psf_sigma_px", None), "bench.psf_sigma_px"
    )
    if psf_sigma_px <= 0.0:
        raise ValueError(f"台架 psf_sigma_px 必须为正: {psf_sigma_px}")
    exposure_ms = _finite_number(getattr(bench, "exposure_ms", None), "bench.exposure_ms")
    if exposure_ms <= 0.0:
        raise ValueError(f"台架曝光必须为正: {exposure_ms}")
    write_s = getattr(bench, "_simulated_slm_write_s", None)
    if write_s is not None:
        _finite_number(write_s, "bench._simulated_slm_write_s")
        if float(write_s) < 0.0:
            raise ValueError("台架仿真写屏时间不得为负")

    bench_cal = getattr(bench, "_cal", None)
    if bench_cal is not None:
        _compare_calibration(cal, bench_cal)

    bench_shaper = getattr(bench, "_shaper", None)
    if bench_shaper is not None:
        shaper_cal = getattr(bench_shaper, "calibration", None)
        if shaper_cal is not None:
            _compare_calibration(cal, shaper_cal)
        expected = (
            ("eval_size", eval_size, "eval_w", "eval_h"),
            ("ctrl_grid", ctrl_grid, "ctrl_grid", None),
            ("fft_size", fft_size, "fft_size", None),
            ("patch_slm_px", patch_slm_px, "patch_slm_px", None),
        )
        for label, want, attr0, attr1 in expected:
            if attr1 is None:
                got = getattr(bench_shaper, attr0, None)
                if got is not None and int(got) != (want[0] if isinstance(want, tuple) else want):
                    raise ValueError(f"台架 {label} 与内部求解器不一致: {got!r}")
            else:
                got_pair = (
                    getattr(bench_shaper, attr0, None),
                    getattr(bench_shaper, attr1, None),
                )
                if got_pair[0] is not None and tuple(int(v) for v in got_pair) != want:
                    raise ValueError(
                        f"台架 {label} 与内部求解器不一致: {got_pair!r} != {want!r}"
                    )

    evidence["bench"] = {
        "roi_size": [bw, bh],
        "eval_size": [int(eval_size[0]), int(eval_size[1])],
        "ctrl_grid": ctrl_grid,
        "fft_size": fft_size,
        "patch_slm_px": patch_slm_px,
        "psf_sigma_px": psf_sigma_px,
        "exposure_ms": exposure_ms,
    }
    return evidence
