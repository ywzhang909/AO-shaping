"""门控 / PSF / 相位增益修复组合的离线矩阵验证（只读 data/，不接触设备）。

目的
----
回答根因报告（``forward_model_gap_rootcause_20261210``）提出的三项修复在
stage3 20261210 新数据（48 帧 = 6 形状 × 8 幅度）上各自的独立 / 联合贡献，
并判定「光瞳门控 + 实测 PSF」是否足以闭合与实测的差距。

对照口径与 ``diag_forward_baseline_stage3_20261210`` 完全一致（同一
221×221 采样网格、2 px 步长、外围 r>100 px、同一批指标），唯一差别是：

* **检查点用主检查点 ``data/slm_models/22030108/latest``（2026-11-24）**，
  而不是 diag 默认的旧检查点 ``22030090/latest``（2026-11-05）——stage3 采集时
  SLM 序列号为 ``22030108``，主检查点才是本次采集对应的模型。
* **控制网格用 ``params.grid_size``（384）**，不是 diag 里硬编码的 128；
  ``eval_forward_prediction_baseline`` 的 ``_predict`` 也用 ``params.grid_size``。

五种修复组合（同一样本、同一网格、同一实测帧）：

* ``baseline``：检查点原样（``sigma_ccd_px=0`` → 无 PSF 低通、无门控、增益 1.0）。
* ``gate``：只加光瞳门 + 幅度门（R=262 px @ (1050,712.5)）。
* ``psf``：只加实测 PSF（``blaze_sigma_actual_ccd_px=(6.79,5.94)``）。
* ``gate_psf``：门控 + PSF。
* ``gate_psf_g07``：门控 + PSF + 相位增益 0.7。

指标（每帧，按开发/留出分层）：

* ``model_vs_meas``：整窗模型-实测 Pearson。
* ``model_vs_meas_outer``：外围 r>100px 的模型-实测 Pearson（评估相关性口径）。
* ``model_vs_meas_inner``：核心 r<=100px。
* ``peak_ratio``：模型峰 / 实测峰。
* ``energy_out_frac``：实测能量落在 r>100px 外的比例（与组合无关，作基线参考）。
* ``flat_vs_meas``：平场帧当预测 vs 实测（平场基线）。

输出 JSON 与 Markdown：每组合的开发/留出中位 + 分位，及逐帧明细。

用法::

    python scripts/slm/offline_gate_psf_matrix_20261210.py --device cpu
    python scripts/slm/offline_gate_psf_matrix_20261210.py --device cpu --limit 4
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
from ao_shaping.algorithm.signal_processing.psf_kernel import (
    DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX,
)
from ao_shaping.algorithm.signal_processing.pupil_gate_geometry import (
    gates_from_bench_geometry,
)
from scripts.slm.diag_forward_baseline_stage3_20261210 import (
    OUTER_R_PX,
    _build_grid,
    _pearson,
    _stat,
)
from scripts.slm.eval_forward_prediction_baseline_20261210 import _control_grid

DEFAULT_CAPTURE = ROOT / "data/capture/multishape_20261210"
DEFAULT_CHECKPOINT = ROOT / "data/slm_models/22030108/latest"
DEFAULT_GEOMETRY = ROOT / "data/model_in_loop_hw/bench_geometry.json"
DEFAULT_OUT = ROOT / "data/debug/gate_psf_matrix_20261210/matrix.json"

#: 修复组合：key -> (用不用门控, 用不用 PSF, 相位增益)
VARIANTS: dict[str, tuple[bool, bool, float]] = {
    "baseline": (False, False, 1.0),
    "gate": (True, False, 1.0),
    "psf": (False, True, 1.0),
    "gate_psf": (True, True, 1.0),
    "gate_psf_g07": (True, True, 0.7),
}

METRIC_KEYS = [
    "model_vs_meas",
    "model_vs_meas_outer",
    "model_vs_meas_inner",
    "peak_ratio",
    "energy_out_frac",
    "flat_vs_meas",
]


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


def run(
    capture_dir: Path,
    checkpoint: Path,
    geometry_path: Path,
    device: str,
    limit: int,
) -> dict[str, Any]:
    manifest = json.loads(
        (capture_dir / "stage3_manifest.json").read_text(encoding="utf-8")
    )
    refs = manifest.get("references") or {}
    beam = (refs.get("flat_start") or {}).get("peak_xy_cam")
    if not (isinstance(beam, (list, tuple)) and len(beam) == 2):
        raise ValueError("stage3_manifest.json 缺 references.flat_start.peak_xy_cam")
    centre = (float(beam[0]), float(beam[1]))

    flat = np.load(capture_dir / "references" / "flat_start.npy").astype(np.float64)
    grid = _build_grid(centre, flat.shape)
    flat_s = flat[grid["rows"], grid["cols"]]
    outer = grid["outer"]
    inner = grid["inner"]

    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    pupil_gate, amplitude_gate = gates_from_bench_geometry(geometry)

    base_params = load_frozen_parameters(checkpoint)
    base_params = replace(base_params, origin_xy=centre)

    frame_entries = [
        fr
        for fr in manifest.get("frames") or []
        if fr.get("status") == "ok" and fr.get("saved")
    ]
    if limit > 0:
        frame_entries = frame_entries[:limit]

    # 每个组合一个固定的前向（面板控制网格口径由 params.grid_size 决定）。
    forwards: dict[str, FrozenDefocusForward] = {}
    for name, (use_gate, use_psf, phase_gain) in VARIANTS.items():
        params = replace(
            base_params,
            blaze_sigma_actual_ccd_px=(
                DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX if use_psf else None
            ),
            phase_gain=phase_gain,
        )
        forwards[name] = FrozenDefocusForward(
            params,
            grid["xy"],
            device=device,
            pupil_gate=pupil_gate if use_gate else None,
            amplitude_gate=amplitude_gate if use_gate else None,
        )

    grid_size = int(base_params.grid_size)
    samples: list[dict[str, Any]] = []
    with torch.no_grad():
        for fr in frame_entries:
            phase = np.load(capture_dir / fr["phase_path"]).astype(np.float32)
            frame = np.load(capture_dir / fr["frame_path"]).astype(np.float64)
            exposure = float(fr.get("exposure_ms", 0.1))
            control = _control_grid(phase, grid_size)
            control_t = torch.as_tensor(control[None], device=device)
            meas_s = frame[grid["rows"], grid["cols"]]
            bg = float(np.median(frame))
            sub = np.clip(frame - bg, 0, None)
            yy, xx = np.indices(frame.shape)
            r2full = (xx - centre[0]) ** 2 + (yy - centre[1]) ** 2
            energy_out = float(
                sub[r2full > OUTER_R_PX**2].sum() / max(sub.sum(), 1e-9)
            )
            row: dict[str, Any] = {
                "shape": str(fr["shape"]),
                "tier": f"A{int(fr['amplitude_index']):02d}",
                "holdout": bool(fr.get("held_out", False)),
                "exposure_ms": exposure,
                "peak_meas": float(frame.max()),
                "energy_out_frac": energy_out,
                "flat_vs_meas": _pearson(flat_s, meas_s),
                "flat_vs_meas_outer": _pearson(flat_s[outer], meas_s[outer]),
                "variants": {},
            }
            for name, fwd in forwards.items():
                out = fwd.predict(control_t, exposure_ms=max(exposure, 1e-6))
                pred = out[0].detach().cpu().numpy().astype(np.float64)
                row["variants"][name] = {
                    "model_vs_meas": _pearson(pred, meas_s),
                    "model_vs_meas_outer": _pearson(pred[outer], meas_s[outer]),
                    "model_vs_meas_inner": _pearson(pred[inner], meas_s[inner]),
                    "peak_ratio": float(pred.max() / max(float(frame.max()), 1e-9)),
                    "model_vs_flat": _pearson(pred, flat_s),
                }
            samples.append(row)

    def _agg(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        # 支持 ``variants.<name>.<metric>`` 点号路径。
        vals: list[float] = []
        for row in rows:
            node: Any = row
            try:
                for part in key.split("."):
                    node = node[part]
            except (KeyError, TypeError):
                continue
            if node is None:
                continue
            vals.append(float(node))
        return _stat(vals)

    def _block(rows: list[dict[str, Any]]) -> dict[str, Any]:
        block: dict[str, Any] = {"n_samples": len(rows)}
        for key in ("energy_out_frac", "flat_vs_meas", "flat_vs_meas_outer"):
            block[key] = _agg(rows, key)
        for name in VARIANTS:
            block[name] = {
                k: _agg(rows, f"variants.{name}.{k}")
                for k in ("model_vs_meas", "model_vs_meas_outer",
                          "model_vs_meas_inner", "peak_ratio", "model_vs_flat")
            }
        return block

    dev = [s for s in samples if not s["holdout"]]
    hold = [s for s in samples if s["holdout"]]
    return {
        "capture_dir": str(capture_dir),
        "checkpoint": str(checkpoint),
        "geometry": str(geometry_path),
        "beam_centre_px": list(centre),
        "gate": {
            "centre_px": list(pupil_gate.centre_xy_px),
            "radius_px": float(pupil_gate.radius_px),
        },
        "psf_sigma_ccd_px": list(DEPLOY_BLAZE_SIGMA_ACTUAL_CCD_PX),
        "grid": {"n": int(np.asarray(grid["xy"]).shape[0]),
                 "step_px": 2.0, "outer_r_px": OUTER_R_PX,
                 "control_grid_size": grid_size},
        "variants": VARIANTS,
        "development": _block(dev),
        "holdout": _block(hold),
        "samples": samples,
    }


def _fmt(stat: dict[str, Any]) -> str:
    if stat["n"] == 0 or stat["median"] is None:
        return "—"
    return f"{stat['median']:.4f}"


def write_markdown(payload: dict[str, Any], out: Path) -> None:
    lines = [
        "# 门控 / PSF / 相位增益修复矩阵（stage3 20261210 离线）",
        "",
        f"- 检查点：`{payload['checkpoint']}`",
        f"- 门控：R={payload['gate']['radius_px']:.1f} px @ {payload['gate']['centre_px']}",
        f"- PSF：σ={payload['psf_sigma_ccd_px']} CCD px",
        f"- 网格：{payload['grid']['n']}×{payload['grid']['n']} @ "
        f"{payload['grid']['step_px']:.1f} px，外围 r>{payload['grid']['outer_r_px']:.0f}px；"
        f"控制网格 {payload['grid']['control_grid_size']}",
        "",
        "## 开发数据（中位）",
        "",
        "| 组合 | 整窗 Pearson | 外围 Pearson | 核心 Pearson | 峰比 | 模型-vs-平场 |",
        "|---|---|---|---|---|---|",
    ]
    dev = payload["development"]
    for name in payload["variants"]:
        m = dev[name]
        lines.append(
            f"| {name} | {_fmt(m['model_vs_meas'])} | {_fmt(m['model_vs_meas_outer'])} "
            f"| {_fmt(m['model_vs_meas_inner'])} | {_fmt(m['peak_ratio'])} "
            f"| {_fmt(m['model_vs_flat'])} |"
        )
    lines += [
        "",
        f"实测能量在外围 r>{payload['grid']['outer_r_px']:.0f}px 外的比例（与组合无关）："
        f"{_fmt(dev['energy_out_frac'])}；平场-vs-实测整窗 {_fmt(dev['flat_vs_meas'])}，"
        f"外围 {_fmt(dev['flat_vs_meas_outer'])}。",
        "",
    ]
    (out).write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = run(
        args.capture_dir, args.checkpoint, args.geometry, args.device, args.limit
    )
    (args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    write_markdown(payload, args.output.with_suffix(".md"))
    print(
        json.dumps(
            {"development": payload["development"],
             "holdout": payload["holdout"],
             "gate": payload["gate"],
             "psf": payload["psf_sigma_ccd_px"]},
            ensure_ascii=False, indent=1,
        )
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
