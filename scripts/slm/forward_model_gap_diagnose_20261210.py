"""离线诊断：FrozenDefocusForward 预测与实测差距（2026-12-10）。

只读 ``data/slm_models/22030108/latest``（2026-11-24 冻结检查点与
24 条拟合样本），不接触 SLM / CCD / 激光。

输出：
- 每帧预测/实测的 Pearson、相对 L2、CV、峰值、质心；
- 相位低阶 Zernike 分解与高频含量；
- 实测两两 NCC、预测两两 NCC、相位两两 RMS 距离；
- 相位增益 / 配准平移 / 离焦 扫描。

结果写 ``data/debug/forward_gap_20261210/``。
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CKPT = ROOT / "data" / "slm_models" / "22030108" / "latest"
OUT = ROOT / "data" / "debug" / "forward_gap_20261210"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (  # noqa: E402
    FrozenDefocusForward,
    load_frozen_parameters,
)
from ao_shaping.algorithm.signal_processing.mode_basis_cache import sampled_mode_basis  # noqa: E402


def _cv(a: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    mu = float(a.mean())
    return float(a.std() / mu) if mu else float("nan")


def _centroid(a: np.ndarray) -> tuple[float, float]:
    a = np.asarray(a, dtype=np.float64)
    yy, xx = np.indices(a.shape)
    s = float(a.sum())
    return float((a * xx).sum() / s), float((a * yy).sum() / s)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den else float("nan")


def _metrics(pred: np.ndarray, meas: np.ndarray) -> dict:
    p = np.asarray(pred, dtype=np.float64)
    m = np.asarray(meas, dtype=np.float64)
    return {
        "ncc": _ncc(p, m),
        "rel_l2": float(np.linalg.norm(p - m) / (np.linalg.norm(m) + 1e-30)),
        "cv_pred": _cv(p),
        "cv_meas": _cv(m),
        "peak_pred": float(p.max()),
        "peak_meas": float(m.max()),
        "cen_pred": _centroid(p),
        "cen_meas": _centroid(m),
    }


def _phase_stats(phase: np.ndarray, basis: dict[int, np.ndarray]) -> dict:
    """控制网格相位的低阶 Zernike 系数与高频残差。"""
    ph = np.asarray(phase, dtype=np.float64)
    ph = ph - ph.mean()
    coeffs = {}
    for noll, b in basis.items():
        b = b.astype(np.float64)
        denom = float((b * b).sum())
        coeffs[noll] = float((ph * b).sum() / denom) if denom else 0.0
    low = sum(coeffs[noll] * basis[noll].astype(np.float64) for noll in basis)
    residual = ph - low
    gy, gx = np.gradient(ph)
    return {
        "std": float(ph.std()),
        "ptp": float(ph.max() - ph.min()),
        "zernike": coeffs,
        "low_order_std": float(low.std()),
        "high_order_std": float(residual.std()),
        "gradient_rms": float(np.sqrt((gx * gx + gy * gy).mean())),
    }


def _predict_all(fwd: FrozenDefocusForward, phases: np.ndarray) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for ph in phases:
            t = torch.as_tensor(np.asarray(ph, dtype=np.float32))
            img = fwd.predict(t).detach().cpu().numpy()
            out.append(np.asarray(img).reshape(img.shape[-2:]))
    return np.stack(out)


def _pairwise(images: np.ndarray) -> np.ndarray:
    n = len(images)
    mat = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            v = _ncc(images[i], images[j])
            mat[i, j] = mat[j, i] = v
    return mat


def _phase_distance(phases: np.ndarray) -> np.ndarray:
    n = len(phases)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = np.asarray(phases[i], dtype=np.float64) - np.asarray(phases[j], dtype=np.float64)
            d = d - d.mean()
            mat[i, j] = mat[j, i] = float(np.sqrt((d * d).mean()))
    return mat


def main() -> int:
    params = load_frozen_parameters(CKPT)
    data = np.load(CKPT / "inputs.npz")
    phases = data["phases"]
    measured = data["measured"]
    xy = data["camera_xy"]
    train = data["train"].astype(bool)

    fwd = FrozenDefocusForward(params, xy, device="cpu")
    preds = _predict_all(fwd, phases)

    grid = int(params.grid_size)
    basis = {n: sampled_mode_basis(n, grid) for n in range(2, 16)}

    per_frame = []
    for i in range(len(phases)):
        row = {"index": i, "train": bool(train[i])}
        row.update(_phase_stats(phases[i], basis))
        row.update(_metrics(preds[i], measured[i]))
        per_frame.append(row)

    measured_ncc = _pairwise(measured)
    pred_ncc = _pairwise(preds)
    phase_dist = _phase_distance(phases)

    # 相位增益扫描：只缩放命令相位，不改冻结参数。
    gain_scan = {}
    for g in (0.5, 0.7, 0.85, 1.0, 1.15, 1.3):
        fwd.phase_gain = float(g)
        p = _predict_all(fwd, phases)
        gain_scan[str(g)] = {
            "ncc_mean": float(np.mean([_ncc(p[i], measured[i]) for i in range(len(p))])),
            "ncc_median": float(np.median([_ncc(p[i], measured[i]) for i in range(len(p))])),
            "cv_pred_mean": float(np.mean([_cv(p[i]) for i in range(len(p))])),
            "cv_meas_mean": float(np.mean([_cv(measured[i]) for i in range(len(measured))])),
        }
    fwd.phase_gain = float(params.phase_gain)

    result = {
        "checkpoint": str(CKPT),
        "n": int(len(phases)),
        "train_count": int(train.sum()),
        "per_frame": per_frame,
        "measured_pairwise_ncc": measured_ncc.tolist(),
        "pred_pairwise_ncc": pred_ncc.tolist(),
        "phase_pairwise_rms": phase_dist.tolist(),
        "gain_scan": gain_scan,
        "summary": {
            "ncc_mean": float(np.mean([r["ncc"] for r in per_frame])),
            "ncc_median": float(np.median([r["ncc"] for r in per_frame])),
            "ncc_min": float(np.min([r["ncc"] for r in per_frame])),
            "cv_pred_mean": float(np.mean([r["cv_pred"] for r in per_frame])),
            "cv_meas_mean": float(np.mean([r["cv_meas"] for r in per_frame])),
            "measured_ncc_median_offdiag": float(np.median(measured_ncc[~np.eye(len(phases), dtype=bool)])),
            "pred_ncc_median_offdiag": float(np.median(pred_ncc[~np.eye(len(phases), dtype=bool)])),
            "phase_rms_median_offdiag": float(np.median(phase_dist[~np.eye(len(phases), dtype=bool)])),
        },
    }
    (OUT / "diagnose.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(OUT / "diagnose.npz", preds=preds, measured=measured, phases=phases,
                        camera_xy=xy, train=train)

    print("== per-frame ==")
    print("idx train  ncc  relL2  cv_pred cv_meas  peak_p peak_m  dcen(x,y)  ph_std  z4..z11")
    for r in per_frame:
        dcx = r["cen_pred"][0] - r["cen_meas"][0]
        dcy = r["cen_pred"][1] - r["cen_meas"][1]
        zs = " ".join(f"{r['zernike'][n]:+.2f}" for n in range(4, 12))
        print(f"{r['index']:3d} {int(r['train']):5d} {r['ncc']:+.3f} {r['rel_l2']:.3f} "
              f"{r['cv_pred']:6.2f} {r['cv_meas']:6.2f} {r['peak_pred']:7.1f} {r['peak_meas']:6.1f} "
              f"{dcx:+6.2f},{dcy:+6.2f} {r['std']:6.2f} {zs}")
    s = result["summary"]
    print("\n== summary ==")
    for k, v in s.items():
        print(f"{k}: {v}")
    print("\n== gain scan ==")
    for g, v in gain_scan.items():
        print(g, v)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
