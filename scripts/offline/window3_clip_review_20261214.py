"""窗口③ r*=700 裁切复核与 12-11 r*=480 坐标帧复核（离线只读）。

只读 ``data/capture/pupil_geom_rotation_20261214/knee``，复用
``scripts/slm/pupil_boundary_plus1_order_offline_20261211.py`` 的冻结观测量
（KNEE_PERIOD=32、KNEE_ENERGY_R=110、KNEE_KNEE_FRAC=0.95、RADIAL_SNR_MIN=5.0），
不改动任何历史报告、预注册阈值或原始数据，输出：

1. 盘 ∩ 面板面积表（1200×1920 面板，盘心 = config.panel_center_px）；
2. 逐帧 +1 级能量 E1、+1 空间位置、0 级能量 E0 与全帧总能量；
3. 冻结规则下每遍 r* 及两遍差（门：≤ C_RSTAR_DIFF_PX=4.0 px）；
4. E1 增长的分账：相邻盘径间「面板内新增被 blaze 面积」与「面板外裁切面积」，
   以及 0 级残差搬入 +1 的可解释份额。

用法
----
    .venv\\Scripts\\python.exe scripts/offline/window3_clip_review_20261214.py
    .venv\\Scripts\\python.exe scripts/offline/window3_clip_review_20261214.py \\
        --knee <knee_dir> --out <analysis.json>

只读：脚本只写 ``--out`` 指定的 JSON（默认落在报告目录），不写数据目录。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KNEE = REPO_ROOT / "data/capture/pupil_geom_rotation_20261214/knee"
DEFAULT_OUT = (
    REPO_ROOT
    / "report/shape_trials/window3_clip_review_20261214/analysis.json"
)
OFFLINE_MODULE = (
    REPO_ROOT / "scripts/slm/pupil_boundary_plus1_order_offline_20261211.py"
)
PANEL_SHAPE = (1200, 1920)
TWO_PASS_TOL_PX = 4.0
#: 裁切判定容差（占名义盘面积的比例）。像素光栅化在 r<=360 px 的网格点上产生
#: 至多 34.4 px / 407150 px ≈ 8.5e-5 的伪「盘外面积」；取 0.1% 既高于该噪声底
#: 20 倍以上，又低于首个真实裁切网格点（r=420 px，裁切比 2.07%）20 倍。判裁切
#: 起点一律以解析量 ``edge_distance_px`` 为准，本容差只用于网格点分档。
OFF_PANEL_FRAC_TOL = 1e-3


def load_offline_module() -> ModuleType:
    """按文件路径加载 2026-12-11 离线口径模块（不写 sys.path）。"""
    spec = importlib.util.spec_from_file_location("pupil_plus1_offline", OFFLINE_MODULE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载离线口径模块: {OFFLINE_MODULE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def disk_panel_area(
    radius_px: float,
    center_px: tuple[float, float],
    shape: tuple[int, int] = PANEL_SHAPE,
) -> dict[str, float | int]:
    """盘 ∩ 面板的精确像素面积与裁切比（盘心为面板坐标，y 先 x 后）。"""
    height, width = shape
    center_x, center_y = center_px
    yy, xx = np.mgrid[0:height, 0:width]
    inside = int((((xx - center_x) ** 2 + (yy - center_y) ** 2) <= radius_px**2).sum())
    nominal = float(np.pi * radius_px**2)
    if nominal <= 0.0:
        return {
            "r_px": float(radius_px),
            "nominal_area_px": 0.0,
            "in_panel_area_px": inside,
            "off_panel_area_px": 0.0,
            "in_panel_frac": 1.0,
            "off_panel_frac": 0.0,
        }
    return {
        "r_px": float(radius_px),
        "nominal_area_px": round(nominal, 1),
        "in_panel_area_px": inside,
        "off_panel_area_px": round(max(0.0, nominal - inside), 1),
        "in_panel_frac": round(min(1.0, inside / nominal), 6),
        "off_panel_frac": round(max(0.0, 1.0 - inside / nominal), 6),
    }


def edge_distance_px(center_px: tuple[float, float], shape: tuple[int, int]) -> float:
    """盘心到最近面板边界的距离（裁切起始半径）。"""
    center_x, center_y = center_px
    height, width = shape
    return float(min(center_x, width - center_x, center_y, height - center_y))


def analyze_scan(
    knee_dir: Path, radii: list[int], off: ModuleType
) -> tuple[list[dict[str, Any]], tuple[float, float]]:
    """逐遍逐盘径提取冻结观测量（+1 显式环形带定位，0 级平场自定位）。"""
    frames_dir = knee_dir / "frames"
    flat = off._load(frames_dir / "flat_ref.npy")
    flat_bg, _ = off._bg_noise(flat)
    zero_cx, zero_cy = off._self_center(flat)
    rows: list[dict[str, Any]] = []
    for pass_id in (1, 2):
        for radius in radii:
            path = frames_dir / f"r{radius}_p{pass_id}.npy"
            if not path.exists():
                raise FileNotFoundError(f"缺少帧: {path}")
            image = off._load(path)
            bg, _ = off._bg_noise(image)
            loc = off._locate_plus1(image, zero_cy, zero_cx, off.KNEE_PERIOD)
            plus1_x, plus1_y = loc["plus1_center_cam"]
            e1 = off._disk_energy(image, plus1_y, plus1_x, off.KNEE_ENERGY_R, bg)
            e0 = off._disk_energy(image, zero_cy, zero_cx, off.KNEE_ENERGY_R, bg)
            total = float(np.maximum(image - bg, 0.0).sum())
            rows.append(
                {
                    "frame": path.name,
                    "pass": pass_id,
                    "r_px": float(radius),
                    "E1": round(e1, 1),
                    "E0": round(e0, 1),
                    "E_total": round(total, 1),
                    "E1_frac": round(e1 / max(e0 + e1, 1e-12), 4),
                    "plus1_xy_cam": [round(plus1_x, 2), round(plus1_y, 2)],
                    "sep_cam_px": loc["sep_cam"],
                    "radial_snr": loc["radial_snr"],
                    "locatable": loc["locatable"],
                    "lobe_taken": loc["lobe_taken"],
                }
            )
    return rows, (zero_cx, zero_cy)


def knee_per_pass(rows: list[dict[str, Any]], off: ModuleType) -> dict[str, Any]:
    """冻结规则：E1 首次达 0.95×该遍 max(E1) 的盘径；两遍差 ≤ 4 px。"""
    result: dict[str, Any] = {}
    knees: list[float] = []
    for pass_id in (1, 2):
        sub = sorted(
            (row for row in rows if row["pass"] == pass_id), key=lambda row: row["r_px"]
        )
        e1_values = [row["E1"] for row in sub]
        e_max = max(e1_values)
        knee = next(
            (row["r_px"] for row, value in zip(sub, e1_values)
             if value >= off.KNEE_KNEE_FRAC * e_max),
            None,
        )
        result[f"pass_{pass_id}"] = {
            "r_star_px": knee,
            "E1_max": round(e_max, 1),
            "threshold": round(off.KNEE_KNEE_FRAC * e_max, 1),
        }
        knees.append(knee if knee is not None else float("nan"))
    diff = abs(knees[0] - knees[1])
    result["r_star_diff_px"] = round(diff, 2)
    result["two_pass_gate_ok"] = bool(diff <= TWO_PASS_TOL_PX)
    result["tolerance_px"] = TWO_PASS_TOL_PX
    return result


def pass_mean_curve(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐盘径两遍均值（E1/E0/E1_frac/E_total 与 +1 位置）。"""
    curve: list[dict[str, Any]] = []
    radii = sorted({row["r_px"] for row in rows})
    for radius in radii:
        sub = [row for row in rows if row["r_px"] == radius]
        curve.append(
            {
                "r_px": radius,
                "E1_mean": round(float(np.mean([row["E1"] for row in sub])), 1),
                "E0_mean": round(float(np.mean([row["E0"] for row in sub])), 1),
                "E_total_mean": round(
                    float(np.mean([row["E_total"] for row in sub])), 1
                ),
                "E1_frac_mean": round(
                    float(np.mean([row["E1_frac"] for row in sub])), 4
                ),
                "plus1_xy_mean": [
                    round(float(np.mean([row["plus1_xy_cam"][0] for row in sub])), 2),
                    round(float(np.mean([row["plus1_xy_cam"][1] for row in sub])), 2),
                ],
                "snr_min": min(row["radial_snr"] for row in sub),
                "locatable_all": all(row["locatable"] for row in sub),
            }
        )
    return curve


def decompose_growth(
    curve: list[dict[str, Any]],
    areas: dict[float, dict[str, float | int]],
) -> list[dict[str, Any]]:
    """相邻盘径间 E1 增长的分账（面板内新增面积 vs 面板外裁切面积）。

    ``dE0_over_dE1`` ≥ 1 表示这段 E1 增长可完全由 0 级能量下降解释（即
    面板内、盘外残差被 blaze 搬入 +1），无需新的受照光进入 +1 窗。
    ``new_band_density`` 为这段新增面板内面积的平均 E1 密度，与 ``core_density``
    （上一点累计 E1/累计面板内面积）比较可判断该带是否与核心同样被照明。
    """
    out: list[dict[str, Any]] = []
    for previous, current in zip(curve, curve[1:]):
        prev_area = float(areas[previous["r_px"]]["in_panel_area_px"])
        cur_area = float(areas[current["r_px"]]["in_panel_area_px"])
        nominal_gain = (
            float(areas[current["r_px"]]["nominal_area_px"])
            - float(areas[previous["r_px"]]["nominal_area_px"])
        )
        new_in_panel = cur_area - prev_area
        new_off_panel = nominal_gain - new_in_panel
        delta_e1 = current["E1_mean"] - previous["E1_mean"]
        delta_e0 = previous["E0_mean"] - current["E0_mean"]
        out.append(
            {
                "from_r_px": previous["r_px"],
                "to_r_px": current["r_px"],
                "delta_E1": round(delta_e1, 1),
                "delta_E0_drop": round(delta_e0, 1),
                "dE0_over_dE1": (
                    round(delta_e0 / delta_e1, 3) if delta_e1 > 0 else None
                ),
                "new_in_panel_area_px": round(new_in_panel, 1),
                "new_off_panel_area_px": round(new_off_panel, 1),
                "new_off_panel_share": round(
                    new_off_panel / max(nominal_gain, 1e-12), 4
                ),
                "new_band_density": (
                    round(delta_e1 / new_in_panel, 4) if new_in_panel > 0 else None
                ),
                "core_density": (
                    round(previous["E1_mean"] / prev_area, 4)
                    if prev_area >= 1000.0
                    else None
                ),
            }
        )
    return out


def aggregate_windows(
    curve: list[dict[str, Any]],
    areas: dict[float, dict[str, float | int]],
    windows: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    """宽区间累计分账（抑制单帧 E0 噪声；判「E1 增长能否由 0 级下降解释」）。"""
    by_r = {item["r_px"]: item for item in curve}
    out: list[dict[str, Any]] = []
    for start, end in windows:
        if start not in by_r or end not in by_r:
            continue
        delta_e1 = by_r[end]["E1_mean"] - by_r[start]["E1_mean"]
        delta_e0 = by_r[start]["E0_mean"] - by_r[end]["E0_mean"]
        new_in_panel = (
            float(areas[end]["in_panel_area_px"])
            - float(areas[start]["in_panel_area_px"])
        )
        nominal_gain = (
            float(areas[end]["nominal_area_px"])
            - float(areas[start]["nominal_area_px"])
        )
        out.append(
            {
                "from_r_px": start,
                "to_r_px": end,
                "delta_E1": round(delta_e1, 1),
                "delta_E0_drop": round(delta_e0, 1),
                "dE0_over_dE1": (
                    round(delta_e0 / delta_e1, 3) if delta_e1 > 0 else None
                ),
                "E1_gain_frac_of_final": round(
                    delta_e1 / by_r[700.0]["E1_mean"], 4) if 700.0 in by_r else None,
                "new_in_panel_area_px": round(new_in_panel, 1),
                "new_off_panel_area_px": round(
                    max(0.0, nominal_gain - new_in_panel), 1),
                "new_off_panel_share": round(
                    max(0.0, nominal_gain - new_in_panel) / max(nominal_gain, 1e-12), 4),
                "new_band_density": (
                    round(delta_e1 / new_in_panel, 4) if new_in_panel > 0 else None
                ),
                "start_density": round(
                    by_r[start]["E1_mean"] / max(float(areas[start]["in_panel_area_px"]), 1e-12),
                    4,
                ),
            }
        )
    return out


def main() -> int:
    """组装 JSON 证据并打印摘要表。"""
    parser = argparse.ArgumentParser(description="窗口③ 盘裁切复核（离线只读）")
    parser.add_argument("--knee", type=Path, default=DEFAULT_KNEE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--prerotation-center",
        type=float,
        nargs=2,
        default=(1050.0, 712.5),
        metavar=("X", "Y"),
        help="2026-12-11 冻结的旋转前受照光瞳中心（面板 px，仅作坐标参考）",
    )
    args = parser.parse_args()

    config = json.loads((args.knee / "config.json").read_text(encoding="utf-8"))
    center = (float(config["panel_center_px"][0]), float(config["panel_center_px"][1]))
    radii = [int(value) for value in config["radii"]]

    off = load_offline_module()
    rows, zero_center = analyze_scan(args.knee, radii, off)
    curve = pass_mean_curve(rows)
    areas = {float(radius): disk_panel_area(float(radius), center) for radius in radii}
    decomposition = decompose_growth(curve, areas)
    aggregates = aggregate_windows(
        curve, areas, [(300, 420), (420, 480), (480, 540), (540, 700),
                       (600, 700), (700, 800), (300, 700), (480, 700)]
    )
    knee = knee_per_pass(rows, off)
    near_edge = edge_distance_px(center, PANEL_SHAPE)
    prerotation_center = (float(args.prerotation_center[0]),
                          float(args.prerotation_center[1]))
    prerotation_edge = edge_distance_px(prerotation_center, PANEL_SHAPE)
    prerotation_areas = {
        float(radius): disk_panel_area(float(radius), prerotation_center)
        for radius in (420, 480, 540, 600, 700, 800)
    }

    payload: dict[str, Any] = {
        "schema": "window3_clip_review/1",
        "knee_dir": str(args.knee.relative_to(REPO_ROOT)).replace("\\", "/"),
        "panel_shape_hw": list(PANEL_SHAPE),
        "panel_center_px": list(center),
        "edge_distance_px": round(near_edge, 2),
        "clipping_onset_px": round(near_edge, 2),
        "radii_px": radii,
        "zero_center_cam_px": [round(zero_center[0], 2), round(zero_center[1], 2)],
        "frozen_constants": {
            "KNEE_PERIOD": off.KNEE_PERIOD,
            "KNEE_ENERGY_R": off.KNEE_ENERGY_R,
            "KNEE_KNEE_FRAC": off.KNEE_KNEE_FRAC,
            "RADIAL_SNR_MIN": off.RADIAL_SNR_MIN,
            "ANN_TOL": off.ANN_TOL,
            "C_RSTAR_DIFF_PX": TWO_PASS_TOL_PX,
        },
        "area_table": [areas[float(radius)] for radius in radii],
        "prerotation_reference": {
            "note": (
                "2026-12-11 批次冻结盘心（面板 px）；仅作坐标帧/裁切对照，"
                "不重算该批次能量"
            ),
            "center_px": list(prerotation_center),
            "edge_distance_px": round(prerotation_edge, 2),
            "area_table": [prerotation_areas[float(radius)]
                           for radius in (420, 480, 540, 600, 700, 800)],
        },
        "per_frame": rows,
        "pass_mean": curve,
        "growth_decomposition": decomposition,
        "growth_aggregate": aggregates,
        "knee": knee,
        "summary": {},
    }

    noise = [areas[float(radius)] for radius in radii
             if 0.0 < areas[float(radius)]["off_panel_frac"] <= OFF_PANEL_FRAC_TOL]
    clipped = [areas[float(radius)] for radius in radii
               if areas[float(radius)]["off_panel_frac"] > OFF_PANEL_FRAC_TOL]
    payload["summary"] = {
        "frames": len(rows),
        "radii": len(radii),
        "passes": 2,
        "off_panel_frac_tol": OFF_PANEL_FRAC_TOL,
        "clipped_radii_px": [int(item["r_px"]) for item in clipped],
        "first_clipped_r_px": int(clipped[0]["r_px"]) if clipped else None,
        "raster_noise_radii_px": [int(item["r_px"]) for item in noise],
        "off_panel_frac_at_700": areas[700.0]["off_panel_frac"] if 700.0 in areas else None,
        "off_panel_frac_at_800": areas[800.0]["off_panel_frac"] if 800.0 in areas else None,
        "all_locatable": all(row["locatable"] for row in rows),
        "min_snr": min(row["radial_snr"] for row in rows),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"panel={PANEL_SHAPE} center={center} 裁切起始 r={near_edge:.1f} px")
    print("| r (px) | 名义面积 | 面板内 | 裁切比 | E1 均值 | E0 均值 | E1/(E0+E1) |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    area_by_r = {item["r_px"]: item for item in payload["area_table"]}
    for row in curve:
        area = area_by_r[row["r_px"]]
        print(
            f"| {row['r_px']:.0f} | {area['nominal_area_px']:.0f} | "
            f"{area['in_panel_area_px']} | {area['off_panel_frac']:.4f} | "
            f"{row['E1_mean']:.0f} | {row['E0_mean']:.0f} | {row['E1_frac_mean']:.3f} |"
        )
    print(
        f"r*: pass1={knee['pass_1']['r_star_px']} pass2={knee['pass_2']['r_star_px']} "
        f"diff={knee['r_star_diff_px']} gate_ok={knee['two_pass_gate_ok']}"
    )
    print("增长分账：")
    for item in decomposition:
        print(
            f"  {item['from_r_px']:.0f}->{item['to_r_px']:.0f}: "
            f"dE1={item['delta_E1']:.0f} dE0={item['delta_E0_drop']:.0f} "
            f"dE0/dE1={item['dE0_over_dE1']} 新增面板内={item['new_in_panel_area_px']:.0f} "
            f"面板外={item['new_off_panel_area_px']:.0f} "
            f"({item['new_off_panel_share']:.1%} 名义新增) "
            f"带密度={item['new_band_density']} 核心密度={item['core_density']}"
        )
    print("宽区间累计：")
    for item in aggregates:
        print(
            f"  {item['from_r_px']}->{item['to_r_px']}: dE1={item['delta_E1']:.0f} "
            f"dE0={item['delta_E0_drop']:.0f} dE0/dE1={item['dE0_over_dE1']} "
            f"面板外份额={item['new_off_panel_share']:.1%} "
            f"带密度={item['new_band_density']} 起始密度={item['start_density']}"
        )
    print(
        f"旋转前参考：center={prerotation_center} 裁切起始 r={prerotation_edge:.1f} px; "
        f"r=480 裁切比="
        f"{prerotation_areas[480.0]['off_panel_frac']:.4f}, r=480 余量="
        f"{prerotation_edge - 480.0:.1f} px"
    )
    print(f"json -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
