"""用 calibration 零相位帧估计实测静态 PSF 的高斯 sigma（CCD px，2026-11-27）。

参数来源限定为 ``split == "calibration"`` 的 ``reference_start`` / ``reference_end``
两个零相位帧；train / validation 帧不参与估计，避免事后在验证相位上调参。

采样几何：拟合窗口每 1 个采样点 = 2 个物理 CCD px（``fit.load_dataset`` 的
``mgrid[-span:span+1:2]``，provenance 的 ``window_step_px = 2``），并且
``FrozenDefocusForward._build_blaze_kernel`` 以 ``sigma_ccd_px / 2`` 作为采样点单位的
高斯宽度，因此本脚本直接输出 CCD px。

纯离线：只读采集产物，不打开 SLM / CCD / 任何设备。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "short_chain_1_fit"
DEFAULT_OUT = REPO_ROOT / "data" / "debug" / "model_refit_20261127" / "zero_phase_sigma_20261127.json"
SCHEMA = "ao_shaping.model_refit.zero_phase_sigma/1"
WINDOW_STEP_PX = 2
SPAN = 160
SIDE = 61
EPS = 1e-12


def _window(centre: np.ndarray, span: int = SPAN) -> np.ndarray:
    yy, xx = np.mgrid[-span : span + 1 : WINDOW_STEP_PX, -span : span + 1 : WINDOW_STEP_PX]
    return np.stack((xx + round(float(centre[0])), yy + round(float(centre[1])),), axis=-1)


def _box(side: int, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    half = int(round(float(side))) // 2
    cy, cx = shape[0] // 2, shape[1] // 2
    return cx - half, cy - half, cx + half + 1, cy + half + 1


def _background(window: np.ndarray, side: int) -> float:
    x0, y0, x1, y1 = _box(side, (int(window.shape[0]), int(window.shape[1])))
    mask = np.ones(window.shape, dtype=bool)
    mask[y0:y1, x0:x1] = False
    return float(np.median(window[mask]))


def _half_max_sigma(profile: np.ndarray, step: int) -> float:
    peak = float(profile.max())
    if peak <= EPS:
        return float(step)
    above = np.flatnonzero(profile >= peak / 2.0)
    if above.size < 2:
        return float(step)
    fwhm = float(above[-1] - above[0] + 1) * step
    return max(fwhm / 2.3548, float(step))


def _gaussian_fit(window: np.ndarray, side: int) -> dict[str, Any]:
    """二维高斯 + 常数偏置拟合，坐标单位为 CCD px。

    二阶矩会被宽晕（窗口 99 百分位仍有 ~114 counts）严重放大，因此初值改用
    过峰中心行/列的半高全宽换算 sigma，拟合区域限制在峰位 ±20 个采样点。
    """
    bg = _background(window, side)
    bgsub = np.clip(window - bg, 0.0, None)
    x0, y0, x1, y1 = _box(side, (int(window.shape[0]), int(window.shape[1])))
    peak_row, peak_col = np.unravel_index(
        int(np.argmax(bgsub[y0:y1, x0:x1])), (y1 - y0, x1 - x0)
    )
    peak_row, peak_col = peak_row + y0, peak_col + x0
    sigma_x0 = _half_max_sigma(bgsub[peak_row], WINDOW_STEP_PX)
    sigma_y0 = _half_max_sigma(bgsub[:, peak_col], WINDOW_STEP_PX)

    radius = 20
    row_start, row_end = max(0, peak_row - radius), min(window.shape[0], peak_row + radius + 1)
    col_start, col_end = max(0, peak_col - radius), min(window.shape[1], peak_col + radius + 1)
    rows, cols = np.mgrid[row_start:row_end, col_start:col_end]
    xx = cols * WINDOW_STEP_PX
    yy = rows * WINDOW_STEP_PX
    data = bgsub[row_start:row_end, col_start:col_end]

    def model(parameters: np.ndarray) -> np.ndarray:
        amplitude, cx, cy, sx, sy, offset = parameters
        return offset + amplitude * np.exp(
            -0.5 * ((xx - cx) / sx) ** 2 - 0.5 * ((yy - cy) / sy) ** 2
        )

    centre_x, centre_y = float(peak_col * WINDOW_STEP_PX), float(peak_row * WINDOW_STEP_PX)
    start = np.array([float(data.max()), centre_x, centre_y, sigma_x0, sigma_y0, 0.0])
    lower = np.array([0.0, centre_x - 20.0, centre_y - 20.0, 1.0, 1.0, -200.0])
    upper = np.array([np.inf, centre_x + 20.0, centre_y + 20.0, 40.0, 40.0, 200.0])
    result = least_squares(
        lambda parameters: (model(parameters) - data).ravel(),
        start,
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=4000,
    )
    amplitude, cx, cy, sx, sy, offset = (float(v) for v in result.x)
    residual = model(result.x) - data
    sigma_isotropic = float(np.sqrt(sx * sy))
    return {
        "amplitude_counts": amplitude,
        "centre_ccd_px": [cx, cy],
        "sigma_x_ccd_px": sx,
        "sigma_y_ccd_px": sy,
        "sigma_isotropic_ccd_px": sigma_isotropic,
        "fwhm_x_ccd_px": 2 * np.sqrt(2 * np.log(2)) * sx,
        "fwhm_y_ccd_px": 2 * np.sqrt(2 * np.log(2)) * sy,
        "fwhm_isotropic_ccd_px": 2 * np.sqrt(2 * np.log(2)) * sigma_isotropic,
        "offset_counts": offset,
        "residual_rms_counts": float(np.sqrt(np.mean(residual**2))),
        "pixels_used": int(data.size),
        "converged": bool(result.success),
    }


def estimate(args: argparse.Namespace) -> dict[str, Any]:
    dataset = Path(args.dataset)
    rows = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    reference_rows = [row for row in rows if row["label"] in {"reference_start", "reference_end"}]
    calibration_rows = [row for row in reference_rows if row.get("split") == "calibration"]
    if len(calibration_rows) != 2:
        raise ValueError(
            "need reference_start and reference_end with split=calibration, got "
            f"{[row.get('label') for row in calibration_rows]}"
        )
    reference_spot = np.array(
        [next(row for row in rows if row["label"] == "reference_start")["spot_xy"]], dtype=float
    )[0]
    xy = _window(reference_spot)

    frames = []
    for row in calibration_rows:
        payload = np.load(dataset / row["file"])
        try:
            frame = np.asarray(payload["raw_frames"], dtype=np.float64).mean(0)
            phase = np.asarray(payload["model_phase"], dtype=np.float32)
        finally:
            payload.close()
        if float(np.abs(phase).max()) > 1e-3:
            raise ValueError(f"{row['label']} is not a zero-phase frame")
        window = frame[xy[..., 1].astype(int), xy[..., 0].astype(int)]
        fit_result = _gaussian_fit(window, int(args.side))
        fit_result.update({
            "label": row["label"],
            "exposure_ms": float(row["exposure_ms"]),
            "spot_xy_ccd_px": list(np.asarray(row["spot_xy"], dtype=float)),
        })
        frames.append(fit_result)

    sigmas = [frame["sigma_isotropic_ccd_px"] for frame in frames]
    sigma_init = float(np.mean(sigmas))
    sigma_spread = float(np.max(sigmas) - np.min(sigmas))
    return {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "parameter_source": (
            "calibration only: reference_start and reference_end (split=calibration); "
            "train/validation frames excluded from this estimate"
        ),
        "geometry": {
            "window_step_px": WINDOW_STEP_PX,
            "span": int(args.span),
            "side": int(args.side),
            "reference_spot_xy_ccd_px": [float(v) for v in reference_spot],
        },
        "dataset": str(dataset),
        "frames": frames,
        "sigma_isotropic_ccd_px": sigma_init,
        "sigma_spread_ccd_px": sigma_spread,
        "sigma_fwhm_cross_check_ccd_px": float(np.mean(
            [frame["fwhm_isotropic_ccd_px"] for frame in frames]
        ) / 2.3548),
        "psf_sigma_init_ccd_px": sigma_init,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="calibration 零相位 PSF sigma 估计（离线）")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--span", type=int, default=SPAN)
    parser.add_argument("--side", type=int, default=SIDE)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = estimate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("calibration 零相位 PSF sigma 估计（CCD px）")
    for frame in report["frames"]:
        print(
            f"  {frame['label']}: sigma_x={frame['sigma_x_ccd_px']:.3f} "
            f"sigma_y={frame['sigma_y_ccd_px']:.3f} "
            f"sigma_iso={frame['sigma_isotropic_ccd_px']:.3f} "
            f"FWHM_iso={frame['fwhm_isotropic_ccd_px']:.3f} px "
            f"residual_rms={frame['residual_rms_counts']:.2f} counts"
        )
    print(f"合并估计 psf_sigma_init = {report['psf_sigma_init_ccd_px']:.3f} CCD px")
    print(f"报告：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
