"""Stage-3 前向基线诊断：模型预测、平场基线、外围区域对照。

目的：判定 ``eval_forward_prediction_baseline_20261210.py`` 给出的整窗 Pearson 是否
真的来自「整形图案」，而不是中心弥散斑/整体包络。

三组对照（同一 221×221 采样网格，中心取光束中心，步长 2 px）：

1. ``model_vs_meas``：模型预测 vs 实测（复现评估器 Pearson）。
2. ``flat_vs_meas``：把实测平场帧 ``flat_start`` 当作预测 vs 实测（平场基线）。
3. ``model_vs_meas_outer``：排除 r≤100px 中心后的模型 vs 实测，只看外围图案。

若外围区域相关远低于整窗相关，则整窗 Pearson 主要由中心区贡献，不能作为
「整形图案预测能力」的证据。

用法::

    .venv\\Scripts\\python.exe scripts/slm/diag_forward_baseline_stage3_20261210.py \\
        data/capture/multishape_20261210 \\
        --per-sample data/debug/forward_baseline_20261210/stage3/per_sample.json \\
        --output data/debug/forward_baseline_20261210/stage3_diag
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    load_frozen_parameters,
)
from scripts.slm.eval_forward_prediction_baseline_20261210 import _control_grid

DEFAULT_CHECKPOINT = "data/slm_models/22030090/latest"
GRID_N = 221
GRID_STEP_PX = 2.0
OUTER_R_PX = 100.0


def _q(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lo = int(np.floor(k))
    hi = int(np.ceil(k))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] * (hi - k) + ordered[hi] * (k - lo))


def _stat(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "q1": None, "q3": None, "min": None, "max": None}
    return {
        "n": len(values),
        "median": float(np.median(values)),
        "q1": _q(values, 0.25),
        "q3": _q(values, 0.75),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size or x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _build_grid(centre: tuple[float, float], shape: tuple[int, int]) -> dict[str, Any]:
    height, width = shape
    xs = centre[0] + (np.arange(GRID_N) - (GRID_N - 1) / 2.0) * GRID_STEP_PX
    ys = centre[1] + (np.arange(GRID_N) - (GRID_N - 1) / 2.0) * GRID_STEP_PX
    gx, gy = np.meshgrid(xs, ys)
    rows = np.rint(gy).astype(int).clip(0, height - 1)
    cols = np.rint(gx).astype(int).clip(0, width - 1)
    radius2 = (gx - centre[0]) ** 2 + (gy - centre[1]) ** 2
    return {
        "xy": np.stack((gx, gy), axis=-1),
        "rows": rows,
        "cols": cols,
        "outer": radius2 > OUTER_R_PX**2,
        "inner": radius2 <= OUTER_R_PX**2,
    }


def run(
    capture_dir: Path,
    checkpoint: str,
    per_sample_path: Path | None,
    device: str,
) -> dict[str, Any]:
    manifest = json.loads((capture_dir / "stage3_manifest.json").read_text(encoding="utf-8"))
    camera = (manifest.get("devices") or {}).get("camera") or {}
    window_centre = camera.get("window_centre")
    window_centre = (
        (float(window_centre[0]), float(window_centre[1])) if window_centre else None
    )
    refs = manifest.get("references") or {}
    beam = (refs.get("flat_start") or {}).get("peak_xy_cam")
    if not (isinstance(beam, (list, tuple)) and len(beam) == 2):
        raise ValueError("stage3_manifest.json 缺 references.flat_start.peak_xy_cam")
    centre = (float(beam[0]), float(beam[1]))

    flat = np.load(capture_dir / "references" / "flat_start.npy").astype(np.float64)
    grid = _build_grid(centre, flat.shape)
    flat_s = flat[grid["rows"], grid["cols"]]

    params = load_frozen_parameters(checkpoint)
    params = replace(params, origin_xy=centre)
    fwd = FrozenDefocusForward(params, grid["xy"], device=device)

    frame_entries = [
        fr
        for fr in manifest.get("frames") or []
        if fr.get("status") == "ok" and fr.get("saved")
    ]
    samples: list[dict[str, Any]] = []
    with torch.no_grad():
        for fr in frame_entries:
            phase = np.load(capture_dir / fr["phase_path"]).astype(np.float32)
            frame = np.load(capture_dir / fr["frame_path"]).astype(np.float64)
            exposure = float(fr.get("exposure_ms", 0.1))
            pred = fwd.predict(
                torch.as_tensor(_control_grid(phase, int(params.grid_size))[None]),
                exposure_ms=max(exposure, 1e-6),
            )[0].cpu().numpy()
            meas_s = frame[grid["rows"], grid["cols"]]
            inner = grid["inner"]
            outer = grid["outer"]
            bg = float(np.median(frame))
            sub = np.clip(frame - bg, 0, None)
            yy, xx = np.indices(frame.shape)
            r2full = (xx - centre[0]) ** 2 + (yy - centre[1]) ** 2
            energy_out = float(sub[r2full > OUTER_R_PX**2].sum() / max(sub.sum(), 1e-9))
            samples.append(
                {
                    "shape": str(fr["shape"]),
                    "tier": f"A{int(fr['amplitude_index']):02d}",
                    "holdout": bool(fr.get("held_out", False)),
                    "exposure_ms": exposure,
                    "peak_meas": float(frame.max()),
                    "peak_pred": float(pred.max()),
                    "peak_ratio": float(pred.max() / max(float(frame.max()), 1e-9)),
                    "energy_out_frac": energy_out,
                    "model_vs_meas": _pearson(pred, meas_s),
                    "model_vs_meas_outer": _pearson(pred[outer], meas_s[outer]),
                    "model_vs_meas_inner": _pearson(pred[inner], meas_s[inner]),
                    "flat_vs_meas": _pearson(flat_s, meas_s),
                    "flat_vs_meas_outer": _pearson(flat_s[outer], meas_s[outer]),
                    "model_vs_flat": _pearson(pred, flat_s),
                    "model_vs_meas_dev": _pearson(pred, meas_s - flat_s),
                    "flat_vs_meas_dev": _pearson(flat_s, meas_s - flat_s),
                }
            )

    def _agg(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        vals = [float(r[key]) for r in rows if r[key] is not None]
        return _stat(vals)

    def _block(rows: list[dict[str, Any]]) -> dict[str, Any]:
        keys = [
            "model_vs_meas",
            "model_vs_meas_outer",
            "model_vs_meas_inner",
            "model_vs_meas_dev",
            "flat_vs_meas",
            "flat_vs_meas_outer",
            "flat_vs_meas_dev",
            "peak_ratio",
            "energy_out_frac",
        ]
        return {"n_samples": len(rows), "metrics": {k: _agg(rows, k) for k in keys}}

    dev = [s for s in samples if not s["holdout"]]
    hold = [s for s in samples if s["holdout"]]
    payload = {
        "capture_dir": str(capture_dir),
        "checkpoint": checkpoint,
        "beam_centre_px": list(centre),
        "window_centre_px": list(window_centre) if window_centre else None,
        "grid": {"n": GRID_N, "step_px": GRID_STEP_PX, "outer_r_px": OUTER_R_PX},
        "development": _block(dev),
        "holdout": _block(hold),
        "samples": samples,
    }
    if per_sample_path and per_sample_path.is_file():
        payload["eval_per_sample"] = str(per_sample_path)
    return payload


def _fmt(block: dict[str, Any], key: str) -> str:
    m = block["metrics"][key]
    if m["n"] == 0 or m["median"] is None:
        return "—"
    return f"{m['median']:.3f} [{m['q1']:.3f},{m['q3']:.3f}]"


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    dev = payload["development"]
    hold = payload["holdout"]
    lines = [
        "# Stage-3 前向基线诊断（模型 vs 平场 vs 外围区域）",
        "",
        f"- 采集目录：`{payload['capture_dir']}`",
        f"- 检查点：`{payload['checkpoint']}`",
        f"- 光束中心（平场峰值，px）：`{payload['beam_centre_px']}`",
        f"- 采样网格：{payload['grid']['n']}×{payload['grid']['n']}，步长 "
        f"{payload['grid']['step_px']} px；外围 = r>{payload['grid']['outer_r_px']} px",
        "",
        "| 指标 | 开发组 中位 [Q1,Q3] | 留出组 中位 [Q1,Q3] |",
        "|---|---|---|",
    ]
    rows = [
        ("model_vs_meas（整窗）", "model_vs_meas"),
        ("model_vs_meas_inner（r≤100）", "model_vs_meas_inner"),
        ("model_vs_meas_outer（r>100）", "model_vs_meas_outer"),
        ("model_vs_meas_dev（相对平场变化）", "model_vs_meas_dev"),
        ("flat_vs_meas（整窗，平场基线）", "flat_vs_meas"),
        ("flat_vs_meas_outer（r>100）", "flat_vs_meas_outer"),
        ("flat_vs_meas_dev（平场基线的变化对照）", "flat_vs_meas_dev"),
        ("peak_ratio（模型峰/实测峰）", "peak_ratio"),
        ("energy_out_frac（r>100 能量占比）", "energy_out_frac"),
    ]
    for label, key in rows:
        lines.append(f"| {label} | {_fmt(dev, key)} | {_fmt(hold, key)} |")
    lines += [
        "",
        "判读规则：",
        "* 若 `model_vs_meas_outer` 远低于 `model_vs_meas`，则整窗 Pearson 主要来自中心",
        "  弥散斑，不能作为整形图案预测能力的证据。",
        "* `flat_vs_meas`（平场基线）接近 1 而 `model_vs_meas` 明显更低，说明整形帧与平场",
        "  几乎相同，模型反而偏离了实测。",
        "* `model_vs_meas_dev`（模型 vs 实测相对平场的变化）接近 0，说明模型没有预测出",
        "  整形引起的空间变化。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--per-sample", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    payload = run(args.capture_dir, args.checkpoint, args.per_sample, args.device)
    (args.output / "diag.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    write_markdown(payload, args.output / "diag.md")
    print(json.dumps({k: payload[k] for k in ("development", "holdout")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
