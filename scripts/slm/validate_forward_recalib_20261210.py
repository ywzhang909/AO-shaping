"""三项前向重标定的离线前后对比（只读已落盘数据，不打开设备）。

比较对象是 2026-11-28 的 8 组 pilot 采集。每组都用同一条命令相位分别在
两个冻结前向上预测远场：

* **before**：checkpoint 原样（部署检查点 ``sigma_ccd_px=0``，因此没有任何
  PSF 低通），没有光瞳门控，实测帧不扣暗电平；
* **after**：加入按实测平场 FWHM 16×14 CCD px 配置的各向异性 PSF
  （实际 σ=(6.79, 5.94)）、从 ``bench_geometry.json`` 读取的 262 px 硬边光瞳
  （相位门 + 幅度门共用同一个圆盘），并按 15 counts 暗电平做曝光归一化。

输出 ``--out`` 指定的 JSON 与终端表格：每组的窗口 EE/CV/目标 Pearson、
模型-实测 Pearson，以及该组相位的光瞳能量账本；末尾附 0.05/0.20 ms 平场的
跨曝光一致性判定。所有数值都只来自 ``data/`` 下的已有文件。

用法::

    python scripts/slm/validate_forward_recalib_20261210.py
    python scripts/slm/validate_forward_recalib_20261210.py --device cpu --limit 2
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
)
from ao_shaping.algorithm.signal_processing.exposure_normalization import (
    DARK_MEDIAN_COUNTS,
    cross_exposure_ledger,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (
    image_metrics,
)
from ao_shaping.algorithm.signal_processing.psf_kernel import (
    DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX,
)
from ao_shaping.algorithm.signal_processing.pupil_gate_geometry import (
    gate_energy_ledger,
    gates_from_bench_geometry,
)
from ao_shaping.utils.wavefront.pupil_gate import PupilGate
from slm.analyze_pilot_run_20261128 import (
    build_forward,
    load_run,
    measured_frame,
    objective_for,
    predict_frame,
)

RUN_DIR = ROOT / "data/debug/slm_transfer/pilot_multishape_20261128_4shapes"
GEOMETRY_FILE = ROOT / "data/model_in_loop_hw/bench_geometry.json"
FLAT_LOW = (ROOT / "data/debug/target_phase_bench_capture_20261209/run_20261209T032833Z"
            / "probe/01_flat.npy")
FLAT_HIGH = (ROOT / "data/debug/target_phase_bench_capture_20261209/run_20261209T032833Z"
             / "flat_pre.npy")
DEFAULT_OUT = ROOT / "data/debug/forward_recalib_apply_20261210/validation.json"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def _finite(value: float | None) -> float | None:
    return float(value) if value is not None and np.isfinite(value) else None


def _metrics(prediction: np.ndarray, measured: np.ndarray, objective: Any) -> dict[str, Any]:
    row = image_metrics(prediction, objective)
    return {
        "ee_roi": _finite(row["ee_roi"]),
        "cv": _finite(row["cv"]),
        "target_pearson": _finite(row["target_pearson"]),
        "model_measured_pearson": _finite(float(np.corrcoef(prediction.ravel(),
                                                             measured.ravel())[0, 1])),
        "mean": _finite(row["mean"]),
    }


def _shape_from_label(label: str) -> str:
    return label.split("_", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN_DIR)
    parser.add_argument("--geometry", type=Path, default=GEOMETRY_FILE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=0, help="only first N captures (smoke test)")
    args = parser.parse_args()

    run = load_run(args.run)
    config = run["config"]
    geometry = json.loads(args.geometry.read_text(encoding="utf-8"))
    gate, amplitude_gate = gates_from_bench_geometry(geometry)
    pilot_radius = gate.radius_px
    # The grid gate is the *same disc* expressed on the 384 control nodes:
    # node (r, c) sits at panel (c * pitch, r * pitch), pitch = 1920 / 384 = 5.
    grid_size = int(config.get("grid_size") or 384)
    pitch = 1920.0 / grid_size
    grid_gate = PupilGate(
        centre_xy_px=(gate.centre_xy_px[0] / pitch, gate.centre_xy_px[1] / pitch),
        radius_px=pilot_radius / pitch,
        panel_shape=(grid_size, grid_size),
    )

    before = build_forward(config, device=args.device)
    after_params = replace(before.params,
                           blaze_sigma_actual_ccd_px=DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX)
    after = FrozenDefocusForward(
        after_params,
        before.camera_xy,
        device=args.device,
        pupil_gate=gate,
        amplitude_gate=amplitude_gate,
    )

    rows: list[dict[str, Any]] = []
    manifest = run["manifest"]
    if args.limit > 0:
        manifest = manifest[: args.limit]
    for entry in manifest:
        label = str(entry["label"])
        capture = run["captures"][label]
        phase = np.asarray(capture["model_phase"], dtype=np.float64)
        measured = measured_frame(capture)
        objective = objective_for(config, _shape_from_label(label))
        predicted_before = predict_frame(before, phase)
        predicted_after = predict_frame(after, phase)
        rows.append({
            "label": label,
            "exposure_ms": entry.get("exposure_ms"),
            "before": _metrics(predicted_before, measured, objective),
            "after": _metrics(predicted_after, measured, objective),
            "measured": _metrics(measured, measured, objective),
            "gate": gate_energy_ledger(phase, grid_gate),
        })
        print(f"{label}: EE {rows[-1]['before']['ee_roi']:.3f}->{rows[-1]['after']['ee_roi']:.3f} "
              f"meas {rows[-1]['measured']['ee_roi']:.3f} | "
              f"Pearson(model,meas) {rows[-1]['before']['model_measured_pearson']:.3f}"
              f"->{rows[-1]['after']['model_measured_pearson']:.3f} | "
              f"discard {rows[-1]['gate']['discarded_fraction']:.3f}")

    exposure: dict[str, float | str] | None = None
    if FLAT_LOW.exists() and FLAT_HIGH.exists():
        exposure = cross_exposure_ledger({
            0.05: np.load(FLAT_LOW),
            0.20: np.load(FLAT_HIGH),
        }, dark_counts=DARK_MEDIAN_COUNTS)
        print(f"exposure: {exposure['ratio_high_over_low']:.4f} "
              f"{exposure['consistency_level']}")
    else:
        print("exposure: flat fields not present; skipped")

    payload = {
        "run": str(args.run),
        "geometry": str(args.geometry),
        "checkpoint": config["checkpoint"],
        "psf_actual_sigma_ccd_px": list(DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX),
        "gate_radius_panel_px": float(pilot_radius),
        "gate_centre_panel_px": list(gate.centre_xy_px),
        "dark_median_counts": DARK_MEDIAN_COUNTS,
        "rows": rows,
        "exposure": exposure,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"wrote {args.out} ({len(rows)} captures)")


if __name__ == "__main__":
    main()
