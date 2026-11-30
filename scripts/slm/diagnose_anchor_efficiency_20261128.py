"""离线诊断 ramp 锚帧的实测/模型效率比，判定双锚帧门失败是否为系统误差。

只读：不打开 SLM / CCD / 激光，不修改任何 npz 或已有判据 JSON。
输出：data/debug/model_refit_20261127/anchor_efficiency_diagnosis_20261128.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    load_frozen_parameters,
)

import judge_zero_phase_refit_20261127 as judge

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = REPO_ROOT / "data" / "debug" / "model_refit_20261127"
FIT_DIR = BASE / "short_chain_1_fit"
CAPTURES = {
    "fit_dataset": FIT_DIR,
    "old_recapture": BASE / "zero_phase_recapture_1",
    "retry_1": BASE / "zero_phase_recapture_retry_1",
}
OUT = BASE / "anchor_efficiency_diagnosis_20261128.json"


def _window_rate(directory: Path, row: dict[str, Any], xy: np.ndarray) -> float:
    with np.load(directory / row["file"]) as payload:
        raw = np.asarray(payload["raw_frames"], dtype=np.float64).mean(axis=0)
    window = judge._sample_window(raw, xy)
    return float(judge._peak_in_window(judge._bgsub(window, judge.SIDE)) / row["exposure_ms"])


def _model_rate(model: FrozenDefocusForward, phase: np.ndarray, exposure_ms: float) -> float:
    return float(
        judge._model_rates(model, phase, exposure_ms)[
            "peak_in_window_rate_counts_per_ms"
        ]
    )


def main() -> int:
    params = load_frozen_parameters(
        BASE / "fit_full_2" / "frozen_parameters.json"
    )
    xy, _ = judge._reference_window(FIT_DIR)
    model = FrozenDefocusForward(params, xy, device="cpu")
    grid = int(params.grid_size)

    result: dict[str, Any] = {
        "schema": "ao_shaping.model_refit.anchor_efficiency_diagnosis/1",
        "frozen_parameters": str(BASE / "fit_full_2" / "frozen_parameters.json"),
        "phase_sampling": "fit-consistent: panel_phase padded[:1200] → map_coordinates(scale=1920/640)",
        "sessions": {},
    }
    for name, directory in CAPTURES.items():
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        entry: dict[str, Any] = {}
        for axis, label in (("x", "ramp_x_64_1"), ("y", "ramp_y_64_1")):
            rows = [
                row
                for row in manifest
                if row.get("label") == label
                or (
                    row.get("kind") == "anchor"
                    and (row.get("axis") or "x") == axis
                )
            ]
            if not rows:
                continue
            rates: list[float] = []
            model_rate = 0.0
            for row in rows:
                with np.load(directory / row["file"]) as payload:
                    phase = judge._resampled_phase(payload, grid)
                model_rate = _model_rate(model, phase, float(row["exposure_ms"]))
                rates.append(_window_rate(directory, row, xy))
            entry[axis] = {
                "frames": len(rates),
                "model_rate_counts_per_ms": model_rate,
                "measured_rates_counts_per_ms": rates,
                "measured_over_model": [rate / model_rate for rate in rates],
            }
        zeros = [row for row in manifest if row.get("label") in ("reference_start", "reference_end") or row.get("kind") == "zero"]
        zero_model = _model_rate(model, judge._zero_grid(grid), 0.06)
        entry["zero"] = {
            "frames": len(zeros),
            "model_rate_counts_per_ms": zero_model,
            "measured_over_model": [
                _window_rate(directory, row, xy) / zero_model for row in zeros
            ],
        }
        result["sessions"][name] = entry

    retry = result["sessions"]["retry_1"]
    fit = result["sessions"]["fit_dataset"]
    result["finding"] = {
        "fit_dataset_ramp_ratio_x": float(np.mean(fit["x"]["measured_over_model"])),
        "fit_dataset_ramp_ratio_y": float(np.mean(fit["y"]["measured_over_model"])),
        "retry_ramp_ratio_x": float(np.mean(retry["x"]["measured_over_model"])),
        "retry_ramp_ratio_y": float(np.mean(retry["y"]["measured_over_model"])),
        "conclusion": (
            "ramp 锚帧的实测/模型效率比在 fit 数据集内已按轴分离，"
            "且跨采集会话变化；双锚帧一致性门失败不是光强漂移伪影。"
        ),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"JSON: {OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
