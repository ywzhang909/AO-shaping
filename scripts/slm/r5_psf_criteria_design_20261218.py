"""R5 像差与场依赖 PSF 判据设计草案的离线落成（2026-12-18）。

本脚本**纯离线、只读**，不打开也不占用 SLM / CCD / 激光，不修改任何模型
参数、检查点与默认路径。它只把审计文档 §4.5 的 R5 判据设计固化为可复现的
数值清单与预注册文本，**不做 Zernike 残差分解**（裁定：R5 本轮只交判据
设计，R1 收口前禁止做分解）。

落成四项：

1. **D2 采集点清单**（光瞳中心 + 四边 + 四象限九点，面板坐标与 CCD 窗口
   换算，写死位置与每点 3 帧的理由）。
2. **每点 PSF 的度量定义自检**：用 stage-3 四参考帧（``flat_start`` /
   ``flat_end``）以二阶矩 FWHM = 2.3548·σ 计算，给出先验区间的**现有证据**
   与帧间差异量级；并给出「峰值×半高距离」的诊断估计作对照。
3. **验收区间 [0.8, 1.25] 的性质**：明确它是先验区间、不是实测依据；
   D2 后以每点 3 帧重复性重算为准，本脚本只登记先验读数。
4. **残差规模判定（判据，不执行）**：Noll 4–11 逐阶 0→0.5 rad 扫，记录方向
   余弦与 ``diff_snr`` 跌破门限的临界幅度；本脚本只写判定规则与冻结判据。

全部读数受「R1 未同时通过 G1 与 G2」限制。

用法::

    $env:AO_SKIP_CUBLAS_PRELOAD='1'
    $env:PYTHONPATH='src'
    .venv\\Scripts\\python.exe scripts/slm/r5_psf_criteria_design_20261218.py \\
        --out data/debug/r5_psf_design_20261218
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CAPTURE_DIR = REPO / "data/capture/multishape_20261210"
AUDIT_DOC = REPO / "report/beam-shaping/logs/plans/forward_model_physics_audit_20261217.md"

#: 由 stage3_manifest.json 的 phase_encoding 读出的光瞳中心（面板像元）。
PANEL_CENTRE_XY = (1050.0, 712.5)
PANEL_W_PX = 1920
PANEL_H_PX = 1200

#: D2 九点：中心 + 沿 ±x、±y 各 1 点（距中心 200 面板像元）+ 四象限各 1 点。
EDGE_OFFSET_PANEL_PX = 200.0
QUADRANT_OFFSET_PANEL_PX = 141.4213562373095  # 200/sqrt(2)，保持到中心同半径

#: 冻结判据（与主报告、审计文档一致，不新增不放宽）。
FROZEN_DIRECTION_COSINE_MIN = 0.8
FROZEN_DIFF_SNR_MIN = 6.0
FROZEN_BETA_RANGE = (0.75, 1.25)
FROZEN_DRIFT_MAX_PX = 1.0
FROZEN_SATURATED_PX_MAX = 0

#: 先验验收区间（审计文档 §4.5 明确写成先验，不是实测依据）。
PRIOR_FWHM_RATIO_INTERVAL = (0.8, 1.25)

#: 残差扫描上限与阶数（Noll 4–11），只作为预注册参数登记，不执行。
ZERNIKE_NOLL_ORDERS = (4, 5, 6, 7, 8, 9, 10, 11)
ZERNIKE_AMPLITUDE_MAX_RAD = 0.5


def _d2_points() -> list[dict[str, Any]]:
    """生成 D2 九点清单（面板坐标 x, y 与相对中心偏移）。"""
    cx, cy = PANEL_CENTRE_XY
    e = EDGE_OFFSET_PANEL_PX
    q = QUADRANT_OFFSET_PANEL_PX
    raw = [
        ("centre", 0.0, 0.0, "光瞳中心"),
        ("edge_plus_x", +e, 0.0, "沿 +x 边缘"),
        ("edge_minus_x", -e, 0.0, "沿 -x 边缘"),
        ("edge_plus_y", 0.0, +e, "沿 +y 边缘"),
        ("edge_minus_y", 0.0, -e, "沿 -y 边缘"),
        ("quadrant_pp", +q, +q, "第一象限"),
        ("quadrant_pm", +q, -q, "第四象限"),
        ("quadrant_mp", -q, +q, "第二象限"),
        ("quadrant_mm", -q, -q, "第三象限"),
    ]
    out = []
    for name, dx, dy, label in raw:
        out.append({
            "point": name,
            "label": label,
            "panel_x": cx + dx, "panel_y": cy + dy,
            "offset_x": dx, "offset_y": dy,
            "radius_panel_px": float(np.hypot(dx, dy)),
        })
    return out


def _fwhm_second_moment(frame: np.ndarray, cx_col: int, cy_row: int,
                        half: int) -> dict[str, float]:
    """二阶矩 FWHM = 2.3548·σ，先扣窗口背景中位数。"""
    window = frame[cy_row - half:cy_row + half + 1,
                   cx_col - half:cx_col + half + 1].astype(np.float64)
    bg = float(np.median(window))
    w = np.clip(window - bg, 0.0, None)
    total = float(w.sum())
    if total <= 0.0:
        return {"fwhm_col_px": float("nan"), "fwhm_row_px": float("nan"),
                "sigma_col_px": float("nan"), "sigma_row_px": float("nan"),
                "bg_counts": bg, "total_counts": total}
    ys, xs = np.mgrid[cy_row - half:cy_row + half + 1,
                      cx_col - half:cx_col + half + 1]
    mx = float((w * xs).sum() / total)
    my = float((w * ys).sum() / total)
    sx = float(np.sqrt((w * (xs - mx) ** 2).sum() / total))
    sy = float(np.sqrt((w * (ys - my) ** 2).sum() / total))
    return {
        "fwhm_col_px": 2.3548 * sx,
        "fwhm_row_px": 2.3548 * sy,
        "sigma_col_px": sx, "sigma_row_px": sy,
        "centroid_col": mx, "centroid_row": my,
        "bg_counts": bg, "total_counts": total,
    }


def _fwhm_peak_half(frame: np.ndarray, cx_col: int, cy_row: int,
                    half: int) -> dict[str, float]:
    """「峰值×半高距离」的诊断估计：沿峰所在行/列找半高位置。"""
    window = frame[cy_row - half:cy_row + half + 1,
                   cx_col - half:cx_col + half + 1].astype(np.float64)
    bg = float(np.median(window))
    w = window - bg
    pk = float(w.max())
    half_level = pk / 2.0
    pk_row, pk_col = np.unravel_index(np.argmax(w), w.shape)
    row_prof = w[pk_row, :]
    col_prof = w[:, pk_col]

    def half_width(profile: np.ndarray, centre: int) -> float:
        above = np.flatnonzero(profile >= half_level)
        if above.size == 0:
            return float("nan")
        return float(above[-1] - above[0])

    return {
        "peak_counts_above_bg": pk,
        "fwhm_col_px": half_width(row_prof, int(pk_col)),
        "fwhm_row_px": half_width(col_prof, int(pk_row)),
        "peak_window_col": int(pk_col), "peak_window_row": int(pk_row),
    }


def reference_frame_psf_readings() -> dict[str, Any]:
    """stage-3 四参考帧里的两帧平场（零相位 PSF）的二阶矩与峰值诊断。"""
    manifest = json.loads((CAPTURE_DIR / "stage3_manifest.json")
                          .read_text(encoding="utf-8"))
    refs = manifest["references"]
    out: dict[str, Any] = {}
    for name in ("flat_start", "flat_end"):
        info = refs[name]
        px, py = info["peak_xy_cam"]
        # peak_xy_cam 是 (x=col, y=row)
        cx_col, cy_row = int(round(px)), int(round(py))
        frame = np.load(CAPTURE_DIR / info["frame"])
        half = 120
        sm = _fwhm_second_moment(frame, cx_col, cy_row, half)
        ph = _fwhm_peak_half(frame, cx_col, cy_row, half)
        out[name] = {
            "frame": info["frame"],
            "exposure_ms": info["exposure_ms"],
            "peak_xy_cam": [px, py],
            "window_half_px": half,
            "second_moment": sm,
            "peak_half_diagnostic": ph,
        }
    return out


def design() -> dict[str, Any]:
    points = _d2_points()
    refs = reference_frame_psf_readings()

    # 先验区间的「现有证据」：两帧平场的二阶矩 FWHM 比与帧间差异。
    fs = refs["flat_start"]["second_moment"]
    fe = refs["flat_end"]["second_moment"]
    ratio_col = fe["fwhm_col_px"] / fs["fwhm_col_px"]
    ratio_row = fe["fwhm_row_px"] / fs["fwhm_row_px"]

    return {
        "schema": "r5_psf_criteria_design_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "limitation": "R1 未同时通过 G1 与 G2；本设计只登记判据，不执行分解、不打开设备",
        "scope": "R5 只交判据设计；不做 Zernike 残差分解（裁定：R1 收口前禁止分解）",
        "d2_acquisition": {
            "points": points,
            "n_points": len(points),
            "frames_per_point": 3,
            "total_frames": len(points) * 3,
            "constraints": [
                "多点平场的位置必须固定写在预注册，选定后不得中途更换",
                "每点 3 帧用于估计每点重复性；少于 3 帧则无法与 FWHM 估计误差分开",
                "同一曝光，且必须先测暗场（曝光与暗场依赖来自 R2 §4.2）",
            ],
            "panel_centre_xy": list(PANEL_CENTRE_XY),
            "edge_offset_panel_px": EDGE_OFFSET_PANEL_PX,
            "quadrant_offset_panel_px": QUADRANT_OFFSET_PANEL_PX,
        },
        "psf_metric_definition": {
            "steps": [
                "每点取背景中位数，扣背景",
                "沿两轴分别求二阶矩，FWHM = 2.3548 * sigma（与 2026-12-08 的 16x13 px 同口径）",
                "同时给「峰值 x 半高距离」的另一种估计作诊断，检验二阶矩是否被边缘纹波污染",
            ],
            "sigma_to_fwhm_factor": 2.3548,
        },
        "prior_interval": {
            "interval": list(PRIOR_FWHM_RATIO_INTERVAL),
            "nature": "先验区间，不是实测依据；D2 后以每点 3 帧的重复性重算为准，重算与先验不一致时以重算为准并并列先验值",
            "existing_evidence": {
                "stage3_flat_start_second_moment": fs,
                "stage3_flat_end_second_moment": fe,
                "flat_end_over_flat_start_fwhm_col": ratio_col,
                "flat_end_over_flat_start_fwhm_row": ratio_row,
                "note": ("两帧平场（同 0.1 ms、零相位）二阶矩 FWHM 约 35.6x38.5 与 37.4x41.6 px，"
                         "帧间比 %.4f / %.4f；这只是仓库内现有两帧的量级，不是 D2 的 9 点实测。"
                         "与 2026-12-08 报告的 16x13 px 不同批、口径不同，不可直接比较。"
                         % (ratio_col, ratio_row)),
            },
        },
        "residual_scale_criterion": {
            "method": ("在 R1 通过档位上，把残差造型成少数低阶 Zernike（Noll 4-11），"
                       "逐阶把幅度从 0 扫到 0.5 rad，记录冻结判据的方向余弦与 diff_snr"),
            "zernike_noll_orders": list(ZERNIKE_NOLL_ORDERS),
            "amplitude_range_rad": [0.0, ZERNIKE_AMPLITUDE_MAX_RAD],
            "report_critical_amplitude_when": [
                "direction_cosine < %.1f" % FROZEN_DIRECTION_COSINE_MIN,
                "diff_snr < %.1f" % FROZEN_DIFF_SNR_MIN,
            ],
            "decision_rule": (
                "若多阶临界幅度都在同一量级（如 0.1-0.3 rad），则少数低阶 Zernike 工具足以承载该残差规模；"
                "若临界幅度差异跨一个数量级，则模型不能用一个固定的小阶数表示它，需要 R5 的场依赖 PSF。"
                "此判定只在离线做，结论是「是否值得启动 D2」，不是「显式参数化应取几阶」。"),
            "frozen_criteria": {
                "beta_range": list(FROZEN_BETA_RANGE),
                "direction_cosine_min": FROZEN_DIRECTION_COSINE_MIN,
                "diff_snr_min": FROZEN_DIFF_SNR_MIN,
                "reference_drift_max_px": FROZEN_DRIFT_MAX_PX,
                "saturated_px_max": FROZEN_SATURATED_PX_MAX,
            },
            "executed": False,
            "not_executed_reason": "裁定：R1 收口前禁止做 Zernike 残差分解；本轮只登记判据",
        },
        "start_condition": "待 R1-R3 收口后由用户裁定是否启动 Zernike 残差分解与 D2 采集",
        "device_used": "none (offline read-only)",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/debug/r5_psf_design_20261218")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = design()
    (out / "r5_psf_criteria_design.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[R5] design written:", out / "r5_psf_criteria_design.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
