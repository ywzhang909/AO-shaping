# -*- coding: utf-8 -*-
"""离线重拟合 FrozenDefocusForward（只用 cross_transfer_000/001 两帧）。

协议：
- 拟合帧：cross_transfer_000, cross_transfer_001（校准/锚点帧）。
- 留出帧：cross_transfer_002..004, star_transfer_000..004 —— 只由
  forward_model_validation_20261228.py 读取，本脚本完全不读。
- 多形状 dev 帧（data/capture/multishape_20261210）经核对为近暗帧
  （均值 ~15、峰值 ~75，相对于 transfer 帧峰值 ~2851），不含可辨识信息，
  不参与拟合；保留在 fit_meta.json 中说明。
- 参数选择只在拟合帧内做 leave-one-out：每次只用另一帧拟合 nuisance，
  再评估被留出的那一帧，避免用同一帧同时拟合 nuisance 与选参。
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (  # noqa: E402
    FrozenDefocusForward,
    FrozenDefocusParameters,
)
from scripts.slm.forward_model_validation_20261228 import (  # noqa: E402
    _diagnostics,
    apply_affine,
)
from scripts.slm.mil_transfer_frozen_gate_20261222 import load_frozen_baseline  # noqa: E402
from scripts.slm.target_phase_predict_20261211 import panel_grid  # noqa: E402
from scripts.slm.target_phase_inversion_bench_capture_20261211 import (  # noqa: E402
    _sample_window,
)

CAPTURE = ROOT / r"data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture"
PLATE_DIR = ROOT / r"data/debug/target_phase_offzero_20261211/phases"
BASE = ROOT / r"data/slm_models/22030108/latest/frozen_parameters.json"
OUT = ROOT / r"data/debug/forward_checkpoint_20261228"

FIT_LABELS = ("cross_transfer_000", "cross_transfer_001")
PLATE_PHASES = {"cross": "cross_transfer_phase_rad.npy", "star": "star_transfer_phase_rad.npy"}


def load_params(raw: dict) -> FrozenDefocusParameters:
    return FrozenDefocusParameters.from_dicts(
        raw, raw["ramp_matrix"], fft_size=int(raw["fft_size"]),
        pixel_samples=int(raw["pixel_samples"]), grid_size=int(raw["grid_size"]),
    )


def load_frames():
    """只加载拟合帧 cross_transfer_000/001；留出帧不在本脚本的可见范围内。"""
    baseline = load_frozen_baseline("cross")
    frames = {("cross", i): np.load(CAPTURE / f"cross_transfer_{i:03d}.npy") for i in (0, 1)}
    plates = {"cross": panel_grid(np.load(PLATE_DIR / PLATE_PHASES["cross"]), 384)}
    return {"cross": baseline}, frames, plates


def predict(forward: FrozenDefocusForward, phase: np.ndarray, exposure_ms: float) -> np.ndarray:
    import torch

    with torch.no_grad():
        out = forward.predict(
            torch.as_tensor(phase.astype("float32")), exposure_ms=exposure_ms
        )
    return out[0].detach().cpu().numpy().astype(np.float64)


def nuisance_for(pred: np.ndarray, meas: np.ndarray) -> dict[str, float]:
    coef, *_ = np.linalg.lstsq(
        np.column_stack([pred.ravel(), np.ones_like(pred.ravel())]),
        meas.ravel(), rcond=None,
    )
    return {"scale": float(coef[0]), "offset": float(coef[1])}


def score_candidate(raw: dict, baselines, frames, plates) -> dict[str, float]:
    params = load_params(raw)
    preds = {
        (s, i): predict(
            FrozenDefocusForward(params, baselines[s].camera_xy, device="cpu"),
            plates[s], 1.2,
        )
        for (s, i) in frames
        if (s, i) in FIT_KEYS
    }
    # leave-one-out inside the fit set
    loo_pearson, loo_l2 = [], []
    for k in FIT_KEYS:
        others = [j for j in FIT_KEYS if j != k]
        p = np.concatenate([preds[j].ravel() for j in others])
        m = np.concatenate([_sample_window(frames[j], baselines[j[0]].camera_xy).ravel() for j in others])
        nuis = nuisance_for(p, m)
        meas_k = _sample_window(frames[k], baselines[k[0]].camera_xy)
        d = _diagnostics(apply_affine(preds[k], nuis), meas_k)
        loo_pearson.append(d["sampled_pearson"])
        loo_l2.append(d["relative_l2"])
    return {
        "loo_pearson": float(np.mean(loo_pearson)),
        "loo_relative_l2": float(np.mean(loo_l2)),
    }


FIT_KEYS = {("cross", 0), ("cross", 1)}


def main() -> None:
    baselines, frames, plates = load_frames()
    base = json.loads(BASE.read_text(encoding="utf-8"))
    base["grid_size"] = 384
    base["origin"] = [1275.0, 1163.0]
    base["phase_gain"] = 0.9

    results = []
    coarse_grid = list(
        itertools.product(
            [-0.05, -0.03, -0.0127, 0.0, 0.0127, 0.03, 0.05],
            [0.0, 10.0, 20.0, 30.0],
            [0.8, 0.9, 1.0],
        )
    )
    fine_grid = list(
        itertools.product(
            [0.02, 0.025, 0.03, 0.035, 0.04],
            [8.0, 10.0, 12.0, 15.0],
            [0.78, 0.8, 0.82],
        )
    )

    def _record(defocus, sigma, gain):
        raw = json.loads(json.dumps(base))
        raw["defocus_diopter"] = defocus
        raw["phase_gain"] = gain
        if sigma:
            raw["blaze_sigma_actual_ccd_px"] = [sigma, sigma]
        else:
            raw.pop("blaze_sigma_actual_ccd_px", None)
        r = score_candidate(raw, baselines, frames, plates)
        results.append({"defocus": defocus, "sigma": sigma, "gain": gain, **r})
        print(json.dumps({"defocus": defocus, "sigma": sigma, "gain": gain, **r}), flush=True)

    for combo in coarse_grid:
        _record(*combo)
    for combo in fine_grid:
        _record(*combo)

    # 选择：LOO 相关最高；若其 LOO 相对 L2 > 0.8，则退回 LOO 相对 L2 最低者。
    eligible = [r for r in results if r["loo_relative_l2"] <= 0.8]
    pool = eligible or results
    best = max(pool, key=lambda r: (r["loo_pearson"], -r["loo_relative_l2"]))
    chosen = {
        "defocus_diopter": best["defocus"],
        "blaze_sigma_actual_ccd_px": best["sigma"] if best["sigma"] else None,
        "phase_gain": best["gain"],
    }

    out = json.loads(json.dumps(base))
    out["defocus_diopter"] = chosen["defocus_diopter"]
    out["phase_gain"] = chosen["phase_gain"]
    if chosen["blaze_sigma_actual_ccd_px"] is not None:
        out["blaze_sigma_actual_ccd_px"] = [chosen["blaze_sigma_actual_ccd_px"], chosen["blaze_sigma_actual_ccd_px"]]
    else:
        out.pop("blaze_sigma_actual_ccd_px", None)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frozen_parameters.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 最终 nuisance 用两帧共同拟合，仅用于报告/校准，不改模型参数。
    params = load_params(out)
    preds = {
        (s, i): predict(
            FrozenDefocusForward(params, baselines[s].camera_xy, device="cpu"),
            plates[s], 1.2,
        )
        for (s, i) in sorted(FIT_KEYS)
    }
    p = np.concatenate([preds[k].ravel() for k in sorted(FIT_KEYS)])
    m = np.concatenate(
        [_sample_window(frames[k], baselines[k[0]].camera_xy).ravel() for k in sorted(FIT_KEYS)]
    )
    final_nuisance = nuisance_for(p, m)
    fit_rows = [
        _diagnostics(apply_affine(preds[k], final_nuisance),
                     _sample_window(frames[k], baselines[k[0]].camera_xy))
        for k in sorted(FIT_KEYS)
    ]

    meta = {
        "schema": "forward_checkpoint_fit/20261228/1",
        "device_touched": False,
        "conclusion_scope": "离线推断；未开相机/SLM，未改原始数据与冻结判据",
        "fit_frames": list(FIT_LABELS),
        "holdout_frames": [
            "cross_transfer_002", "cross_transfer_003", "cross_transfer_004",
            "star_transfer_000", "star_transfer_001", "star_transfer_002",
            "star_transfer_003", "star_transfer_004",
        ],
        "holdout_used_for_selection": False,
        "multishape_dev": {
            "path": r"data/capture/multishape_20261210",
            "frames": 24,
            "finding": "近暗帧（均值 ~15、峰值 ~75，transfer 帧峰值 ~2851），不含可辨识信息，未用于拟合",
        },
        "other_plate_sets": {
            "cross_net/star_net": "不同相位盘（network plates），不属于本次冻结 transfer 评测，未用于拟合",
        },
        "selection": "fit 帧内 leave-one-out：每次仅用另一帧拟合 nuisance，评估被留出帧；选择 LOO 相关最高（且 LOO 相对 L2 <= 0.8）者",
        "chosen": chosen,
        "loo": {"pearson": best["loo_pearson"], "relative_l2": best["loo_relative_l2"]},
        "final_nuisance_on_fit_frames": final_nuisance,
        "fit_frame_metrics": {
            f"{s}_{i:03d}": {
                kk: vv for kk, vv in d.items()
                if kk in ("sampled_pearson", "relative_l2", "peak_ratio", "total_ratio")
            }
            for (s, i), d in zip(sorted(FIT_KEYS), fit_rows)
        },
        "scan_size": len(results),
        "checkpoint_sha256": __import__("hashlib").sha256(
            (OUT / "frozen_parameters.json").read_bytes()
        ).hexdigest(),
        "source_checkpoint": r"data/slm_models/22030108/latest/frozen_parameters.json",
        "source_checkpoint_sha256": "5c223b8fc6a73b2fc70591fb4dee136102a06884fd7c934c98775247d7c6d68e",
    }
    (OUT / "fit_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("CHOSEN", json.dumps(chosen, ensure_ascii=False))
    print("LOO", json.dumps(meta["loo"], ensure_ascii=False))
    print("FINAL_NUISANCE", json.dumps(final_nuisance, ensure_ascii=False))


if __name__ == "__main__":
    main()