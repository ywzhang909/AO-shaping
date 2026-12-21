"""阶段 1：PINN 相位经实测光瞳门控的纯离线重放（2026-12-20）。

本脚本**只读** 12-14 冻结产物、相位盘与冻结前向检查点；不占用 SLM/CCD/激光，
不修改冻结判据，不新增第二套 FFT。所有预测都复用
``scripts/slm/target_phase_net_20261214/core.py`` 的 ``build_forward`` / ``render`` /
``frozen_metrics``，指标沿用 12-14 ``analysis_v4.json`` 的未扣减冻结口径。

输出目录：``data/debug/pinn_sim2f_pupil_gate_offline_20261220/``。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SCRIPTS_SLM = ROOT / "scripts" / "slm"
for _p in (ROOT, SRC, SCRIPTS_SLM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ao_shaping.algorithm.signal_processing.multishape_objective import (  # noqa: E402
    ShapeObjective,
)
from ao_shaping.utils.wavefront.pupil_gate import PupilGate  # noqa: E402
from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy  # noqa: E402
from target_phase_net_20261214 import core, export_plates  # noqa: E402

BASE = ROOT / "data" / "debug" / "target_phase_net_machine_20261214" / "comparison_v4"
#: 12-14 冻结 camera_xy 与目标掩膜的现存副本（原登记路径 dump/... 已随 dump 目录删除）。
#: camera_xy.npy 的 SHA256 = 692ddb34fb09ac9d0c1235043b701d05270152b4b7e465465ab437776c31e19b，
#: 与 analysis_v4.json::provenance.camera_xy_sha256 逐字节一致；run() 强制校验。
FROZEN_XY_DIR = ROOT / "data" / "debug" / "target_phase_offzero_20261211" / "phases"
XY_PATH = FROZEN_XY_DIR / "camera_xy.npy"
TARGETS_DIR = FROZEN_XY_DIR
PLATES_DIR = BASE / "network_plates_v4"
#: 真实 transfer 整形最终相位盘（不是 blaze，也不是几何对照），用于读数对照核验。
TRANSFER_PLAN_PATH = BASE / "comparison_plan_v4.json"
TRANSFER_PLATES_DIR = ROOT / "data" / "debug" / "target_phase_tool_20261211" / "phases"
ANALYSIS_PATH = BASE / "formal_capture" / "analysis_v4.json"
NUISANCE_PATH = PLATES_DIR / "nuisance_fit.json"
SHAPES = ("cross", "star")

#: 诊断用光瞳估计（旧标定，非冻结）；半径/中心敏感性按 ±10% / ±10 px。
PUPIL_RADIUS = 262.0
PUPIL_CENTRE = (1050.0, 712.5)
RADIUS_REL = 0.10
CENTRE_ABS_PX = 10.0
ZERO_CENTRE = (1275.0, 1163.0)
ZERO_RADIUS = 40.0
GRID = 240


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {"path": str(Path(path).resolve()), "sha256": sha256(path)}


def verify_frozen_xy(analysis: dict[str, Any]) -> dict[str, Any]:
    """校验 camera_xy 与 12-14 冻结 provenance 逐字节一致（CCD 坐标语义）。"""
    provenance = analysis["provenance"]
    actual = sha256(XY_PATH)
    expected = provenance["camera_xy_sha256"]
    if actual != expected:
        raise ValueError(f"camera_xy 与 12-14 冻结 provenance 不一致：{actual} != {expected}")
    xy = np.load(XY_PATH, allow_pickle=False)
    if xy.shape != (401, 401, 2) or xy.dtype != np.dtype("float64"):
        raise ValueError(f"camera_xy 形状/类型不符：{xy.shape} {xy.dtype}")
    return {"path": str(XY_PATH.resolve()), "sha256": actual, "shape": list(xy.shape)}


def transfer_reference(analysis: dict[str, Any]) -> dict[str, Any]:
    """核验对照确为真实 transfer 整形最终相位盘，并给出同形状实测三指标中位数。

    对照盘 SHA 必须与 12-14 冻结 plan 一致；禁止用 blaze 或几何对照冒充。
    """
    plan = json.loads(TRANSFER_PLAN_PATH.read_text(encoding="utf-8"))
    plates: dict[str, Any] = {}
    for shape in SHAPES:
        label = f"{shape}_transfer"
        spec = plan["plates"][label]
        if spec.get("optimizer_source") != "target_phase_predict_20261211._run_transfer;60steps":
            raise ValueError(f"{label} 不是 transfer 整形最终相位盘")
        if spec.get("final_identical_bytes") is not True:
            raise ValueError(f"{label} 的 final_identical_bytes 未确认")
        gray_path = TRANSFER_PLATES_DIR / f"{shape}_transfer_gray993.npy"
        actual = sha256(gray_path)
        if actual != spec["gray_sha256"]:
            raise ValueError(f"{label} 灰度盘 SHA 与冻结 plan 不符：{actual} != {spec['gray_sha256']}")
        rows = [r["metrics"] for r in analysis["records"]
                if r["shape"] == shape and r["method"] == "transfer"]
        if len(rows) != 5:
            raise ValueError(f"{label} 实测帧数不是 5：{len(rows)}")
        plates[shape] = {
            "label": label,
            "gray_path": str(gray_path.resolve()),
            "gray_sha256": actual,
            "optimizer_source": spec["optimizer_source"],
            "final_identical_bytes": spec["final_identical_bytes"],
            "measured_medians": {
                "ee_roi": float(np.median([r["ee_roi"] for r in rows])),
                "core_cv": float(np.median([r["cv"] for r in rows])),
                "target_pearson": float(np.median([r["target_pearson"] for r in rows])),
            },
            "n_frames": len(rows),
        }
    return {"source": "real_transfer_shaping_final_plates", "by_shape": plates}


def gray_to_panel_phase(gray: np.ndarray) -> np.ndarray:
    """``993`` 灰度盘 → 面板弧度（``2π → 993``，与导出端 ``gray993`` 互逆）。"""
    arr = np.asarray(gray, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != core.PANEL_SHAPE:
        raise ValueError(f"相位盘必须是 {core.PANEL_SHAPE}，得到 {arr.shape}")
    return arr * (2.0 * np.pi / export_plates.GRAY_FOR_2PI)


def panel_to_control(panel: np.ndarray, grid: int = GRID) -> np.ndarray:
    """``1200×1920`` 面板弧度 → ``grid×grid`` 控制网格。

    ``to_panel`` 为 ``np.repeat(..., pitch=8)[:1200]``，因此控制网格第 ``i`` 行
    落在面板第 ``8i`` 行；``i≥150`` 的行已被驱动裁掉，按 flat（零）处理，
    与 12-14 ``control_grid`` 布局在 ``y≥1200`` 无照明一致。
    """
    arr = np.asarray(panel, dtype=np.float64)
    if arr.shape != core.PANEL_SHAPE or 1920 % int(grid):
        raise ValueError(f"面板/控制网格不匹配: {arr.shape}, grid={grid}")
    pitch = 1920 // int(grid)
    ctrl = np.zeros((int(grid), int(grid)), dtype=np.float64)
    rows = min(arr.shape[0] // pitch, int(grid))
    ctrl[:rows] = arr[::pitch, ::pitch][:rows]
    return np.ascontiguousarray(ctrl)


def load_plate(shape: str) -> dict[str, Any]:
    path = PLATES_DIR / shape / "net_tto_gray993.npy"
    gray = np.load(path, allow_pickle=False)
    panel = gray_to_panel_phase(gray)
    ctrl = panel_to_control(panel)
    return {
        "record": file_record(path),
        "shape": [int(v) for v in gray.shape],
        "dtype": str(gray.dtype),
        "panel_phase": panel,
        "control_phase": ctrl,
    }


def build_gated_forward(params: Any, xy: np.ndarray, *, radius: float,
                        centre: tuple[float, float], device: str) -> Any:
    """冻结前向 + 指定光瞳门（诊断半径/中心可变，冻结检查点不变）。"""
    gate = PupilGate(centre_xy_px=centre, radius_px=float(radius))
    return core.FrozenDefocusForward(params, xy, device=device,
                                     pupil_gate=gate, amplitude_gate=gate)


def build_full_forward(params: Any, xy: np.ndarray, *, device: str) -> Any:
    """旧全屏口径：无门控的冻结前向（高斯照明铺满整个 1920×1200 面板）。"""
    return core.FrozenDefocusForward(params, xy, device=device)


def render_image(forward: Any, ctrl: np.ndarray, nu: Any, params: Any,
                 *, device: str) -> np.ndarray:
    phase = torch.as_tensor(np.asarray(ctrl, dtype=np.float32), device=device)
    with torch.no_grad():
        img = core.render(forward, phase, nu, params=params, grid=int(GRID))
    return img.detach().cpu().numpy().astype(np.float64)


def self_ratio(image: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """诊断口径：目标框能量 / 软件窗总能量（不受曝光与全帧分母影响）。"""
    obj = ShapeObjective(np.asarray(target, dtype=np.float32))
    total = float(np.asarray(image, dtype=np.float64).sum())
    if total <= 0:
        raise ValueError("窗口总能量必须为正")
    return {
        "box_over_window": float(np.asarray(image, dtype=np.float64)[obj.box].sum() / total),
        "core_over_window": float(np.asarray(image, dtype=np.float64)[obj.core].sum() / total),
    }


def zero_fraction(image: np.ndarray, xy: np.ndarray, *,
                  centre: tuple[float, float] = ZERO_CENTRE,
                  radius: float = ZERO_RADIUS) -> float:
    window = np.asarray(image, dtype=np.float64)
    total = float(window.sum())
    if total <= 0:
        raise ValueError("窗口总能量必须为正")
    mask = (xy[..., 0] - centre[0]) ** 2 + (xy[..., 1] - centre[1]) ** 2 <= radius ** 2
    return float(window[mask].sum() / total)


def frozen_metrics(image: np.ndarray, target: np.ndarray, *, frozen: dict[str, Any],
                   shape: str) -> dict[str, float]:
    """12-14 未扣减冻结三指标：分母取自 ``analysis_v4.json``。"""
    return core.frozen_metrics(
        np.asarray(image, dtype=np.float64),
        np.asarray(target, dtype=np.float32),
        denominator=float(frozen["total_energy"]),
        core_denominator=float(frozen["flat_core_mean_by_shape"][shape]),
        pedestal=0.0,
    )


def sensitivity_cases() -> list[dict[str, Any]]:
    radii = [PUPIL_RADIUS * (1.0 - RADIUS_REL), PUPIL_RADIUS,
             PUPIL_RADIUS * (1.0 + RADIUS_REL)]
    centres = [
        PUPIL_CENTRE,
        (PUPIL_CENTRE[0] - CENTRE_ABS_PX, PUPIL_CENTRE[1]),
        (PUPIL_CENTRE[0] + CENTRE_ABS_PX, PUPIL_CENTRE[1]),
        (PUPIL_CENTRE[0], PUPIL_CENTRE[1] - CENTRE_ABS_PX),
        (PUPIL_CENTRE[0], PUPIL_CENTRE[1] + CENTRE_ABS_PX),
    ]
    return [{"radius_px": float(r), "centre_xy": [float(c[0]), float(c[1])]}
            for r in radii for c in centres]


def recompute_measured(frozen: dict[str, Any], xy: np.ndarray,
                       targets: dict[str, np.ndarray]) -> dict[str, Any]:
    """逐帧复算 12-14 冻结指标（不写回、不改判据）。"""
    out: dict[str, Any] = {}
    flat_path = BASE / "formal_capture" / "flat_000.npy"
    flat = np.load(flat_path, allow_pickle=False).astype(np.float64)
    flat_win = legacy._sample_window(flat, xy)
    out["flat_000"] = {
        "record": file_record(flat_path),
        "self": {s: self_ratio(flat_win, targets[s]) for s in SHAPES},
        "zero_fraction_window": zero_fraction(flat_win, xy),
        "window_sum": float(flat_win.sum()),
    }
    for shape in SHAPES:
        for method in ("net_tto", "transfer"):
            for rep in range(5):
                label = f"{shape}_{method}_{rep:03d}"
                path = BASE / "formal_capture" / f"{label}.npy"
                frame = np.load(path, allow_pickle=False).astype(np.float64)
                win = legacy._sample_window(frame, xy)
                out[label] = {
                    "record": file_record(path),
                    "frozen": frozen_metrics(win, targets[shape], frozen=frozen, shape=shape),
                    "self": self_ratio(win, targets[shape]),
                    "zero_fraction_window": zero_fraction(win, xy),
                }
    return out


def answer_questions(result: dict[str, Any]) -> dict[str, Any]:
    """把四问数值写入结果 JSON；所有比值均为诊断口径，不改写冻结判定。"""
    pred = result["predicted"]
    measured = result["measured_recomputed"]
    q1: dict[str, Any] = {}
    for shape in SHAPES:
        gated = pred["nominal_gated"]["per_shape"][shape]
        flat = measured["flat_000"]["self"][shape]["box_over_window"]
        med = float(np.median([measured[f"{shape}_net_tto_{i:03d}"]["self"]["box_over_window"]
                               for i in range(5)]))
        q1[shape] = {
            "gated_pred_self_ratio": gated["self"]["box_over_window"],
            "flat_capture_self_ratio": flat,
            "gated_over_flat": gated["self"]["box_over_window"] / flat,
            "measured_net_tto_self_ratio_median": med,
            "gated_over_measured_net_tto": gated["self"]["box_over_window"] / med,
        }
    q2: dict[str, Any] = {}
    for shape in SHAPES:
        ees = [c["per_shape"][shape]["frozen"]["ee_roi"] for c in pred["sensitivity"]]
        nom = pred["nominal_gated"]["per_shape"][shape]["frozen"]["ee_roi"]
        full = pred["full_screen"][shape]["frozen"]["ee_roi"]
        q2[shape] = {
            "gated_ee_roi": nom,
            "full_screen_ee_roi": full,
            "gating_change_pct": (nom - full) / full * 100.0,
            "sensitivity_ee_min": min(ees),
            "sensitivity_ee_max": max(ees),
            "sensitivity_spread_pct": (max(ees) - min(ees)) / nom * 100.0,
        }
    q3: dict[str, Any] = {}
    for shape in SHAPES:
        zm = float(np.median([measured[f"{shape}_net_tto_{i:03d}"]["zero_fraction_window"]
                              for i in range(5)]))
        zp = pred["nominal_gated"]["per_shape"][shape]["zero_fraction_window"]
        q3[shape] = {
            "predicted_zero_fraction": zp,
            "measured_zero_fraction_median": zm,
            "predicted_over_measured_zero": zp / zm,
        }
    q3["exposure"] = {
        "factor": result["frozen_context"]["extrapolation_factor"],
        "predicted_flat_window_sum_0p022ms": pred["flat"]["gated"]["window_sum"],
        "measured_flat_window_sum_0p022ms": measured["flat_000"]["window_sum"],
        "predicted_over_measured_flat_at_same_exposure": (
            pred["flat"]["gated"]["window_sum"] / measured["flat_000"]["window_sum"]),
        "note": "自归一化目标框/窗口比不受曝光缩放影响；冻结 EE 分母外推不翻案，仅作诊断。",
    }
    gates = {
        "gated_self_over_flat_ge_2": all(q1[s]["gated_over_flat"] >= 2.0 for s in SHAPES),
        "sensitivity_spread_le_10pct": all(q2[s]["sensitivity_spread_pct"] <= 10.0
                                           for s in SHAPES),
        "forward_self_ratio_residual_0p7_to_1p4": all(
            0.7 <= q1[s]["gated_over_measured_net_tto"] <= 1.4 for s in SHAPES),
        "zero_fraction_ratio_0p5_to_2": all(
            0.5 <= q3[s]["predicted_over_measured_zero"] <= 2.0 for s in SHAPES),
    }
    q4 = {
        "proposed_stage2_gates_not_frozen": gates,
        "go": all(gates.values()),
        "required_devices_if_released": [
            "SLM #1", "Daheng CCD", "1064 nm 激光",
        ],
        "user_release_items": [
            "#267 §7 四项裁定", "#269 设备放行", "v5 是否冻结",
            "通过 G1–G6 / V1–V8 的有效光瞳标定", "当前面板映射矩阵几何复核",
            "相位盘编码 SHA256 与槽位冻结",
        ],
        "note": "未获用户放行前不得占用设备；本阶段不请求设备。",
    }
    return {"q1_target_entry": q1, "q2_pupil_gating": q2,
            "q3_exposure_and_forward_residual": q3, "q4_stage2_gate": q4}


def run(root: Path, out_dir: Path, *, device: str) -> dict[str, Any]:
    analysis = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    frozen = analysis["frozen_denominators"]
    nu, nu_raw = export_plates.load_nuisance_json(NUISANCE_PATH)
    xy_record = verify_frozen_xy(analysis)
    xy = np.load(XY_PATH, allow_pickle=False)
    reference = transfer_reference(analysis)
    targets = {s: np.load(TARGETS_DIR / f"target_{s}.npy", allow_pickle=False) for s in SHAPES}
    params = core.load_base_parameters()

    plates = {s: load_plate(s) for s in SHAPES}
    nominal = {"radius_px": PUPIL_RADIUS, "centre_xy": list(PUPIL_CENTRE)}
    cases = sensitivity_cases()

    predicted: dict[str, Any] = {"nominal_gated": {}, "full_screen": {}, "sensitivity": []}
    for case in cases:
        forward = build_gated_forward(params, xy, radius=case["radius_px"],
                                      centre=case["centre_xy"], device=device)
        item: dict[str, Any] = {"case": case, "per_shape": {}}
        for shape in SHAPES:
            img = render_image(forward, plates[shape]["control_phase"], nu, params, device=device)
            item["per_shape"][shape] = {
                "frozen": frozen_metrics(img, targets[shape], frozen=frozen, shape=shape),
                "self": self_ratio(img, targets[shape]),
                "zero_fraction_window": zero_fraction(img, xy),
                "window_sum": float(img.sum()),
            }
        if case == nominal:
            predicted["nominal_gated"] = item
        predicted["sensitivity"].append(item)

    full_forward = build_full_forward(params, xy, device=device)
    for shape in SHAPES:
        img = render_image(full_forward, plates[shape]["control_phase"], nu, params, device=device)
        predicted["full_screen"][shape] = {
            "frozen": frozen_metrics(img, targets[shape], frozen=frozen, shape=shape),
            "self": self_ratio(img, targets[shape]),
            "zero_fraction_window": zero_fraction(img, xy),
            "window_sum": float(img.sum()),
        }
    flat_ctrl = np.zeros((GRID, GRID), dtype=np.float64)
    for name, forward in (("gated", build_gated_forward(params, xy, radius=PUPIL_RADIUS,
                                                        centre=PUPIL_CENTRE, device=device)),
                          ("full_screen", full_forward)):
        img = render_image(forward, flat_ctrl, nu, params, device=device)
        predicted.setdefault("flat", {})[name] = {
            "window_sum": float(img.sum()),
            "zero_fraction_window": zero_fraction(img, xy),
        }

    measured = recompute_measured(frozen, xy, targets)
    measured_summary = analysis["group_medians"]
    pupil_area = float(np.pi * PUPIL_RADIUS ** 2 / (1200 * 1920))
    result: dict[str, Any] = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": str(Path(__file__).resolve()),
            "purpose": "阶段1纯离线诊断；不请求设备、不翻案、不修改冻结判据",
            "device": device,
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "inputs": {
                "analysis": file_record(ANALYSIS_PATH),
                "nuisance": file_record(NUISANCE_PATH),
                "camera_xy": xy_record,
                "checkpoint": file_record(core.CHECKPOINT),
                "plates": {s: plates[s]["record"] for s in SHAPES},
            },
            "transfer_reference": reference,
            "pupil_diagnostic": {
                "radius_px": PUPIL_RADIUS,
                "centre_xy": list(PUPIL_CENTRE),
                "status": "旧估计，仅诊断输入，非冻结标定",
                "panel_area_fraction": pupil_area,
            },
        },
        "frozen_context": {
            "exposure_ms": analysis["exposure_ms"],
            "flat_exposure_ms": analysis["flat_exposure_ms"],
            "extrapolation_factor": analysis["extrapolation_factor"],
            "denominators": frozen,
            "group_medians": measured_summary,
            "group_joint_win": analysis["group_joint_win"],
            "metric_source": analysis["metric_source"],
            "negative_result_disclosure": analysis["negative_result_disclosure"],
            "gate_status": "DESIGN_GATE_FAILED_V4 不变",
        },
        "predicted": predicted,
        "measured_recomputed": measured,
        "question_answers": {},
    }
    result["question_answers"] = answer_questions(result)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "offline_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/debug/pinn_sim2f_pupil_gate_offline_20261220")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    result = run(ROOT, out, device=args.device)
    logger.info("离线重放完成: {}", out / "offline_result.json")
    logger.info("门控诊断: ee_roi cross={:.6g} star={:.6g}",
                result["predicted"]["nominal_gated"]["per_shape"]["cross"]["frozen"]["ee_roi"],
                result["predicted"]["nominal_gated"]["per_shape"]["star"]["frozen"]["ee_roi"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
