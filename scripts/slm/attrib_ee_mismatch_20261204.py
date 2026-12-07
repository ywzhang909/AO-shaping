"""同相位差分析：短闭环 model-vs-hardware EE 失配归因（2026-12-04，离线）。

背景：``retest_20261203.md`` 记录模型预测把权重 0.4/0.6 → 0.2/0.8 的形状 EE
提高 +32%，而硬件同口径只提高 +9.7%；两轮 ΔEE（shaped − before）都为负。
本脚本只在离线数据上把该失配拆到四个来源：

(a) 冻结像差模型残差：实验系统 Step B 以 ``np.zeros`` 作冻结像差
    （``stage_shape``），模型前向同样不含实验系统静态像差，故孪生把 in-window
    能量高估数倍；但它对 before/shaped 近似同乘，主要影响绝对值而非相对增益。
(b) 孔径 / 窗口宽度：EE = ROI 能量 / 全帧能量。硬件帧叠在约 15 ADU 的平背景上,
    背景占全帧能量 ~98%，故硬件 raw EE 被背景稀释；模型无背景。并且模型 loss 把
    目标边长按 ``far_field_size / region``（=16）放大，43 采样像素窗口落在形状
    特征内部，窗口宽度一动 EE 就剧变。
(c) 沉降超时：两轮四次采集全部 ``settled=False (timeout)``，对 before/shaped
    属共模，离线不可重建。
(d) 曝光失配：EE 是有理分数，整帧等比缩放不变；但背景底是固定 ~15 ADU，信号级
    变化会经"固定分母"改变 raw EE，故跨轮（0.05 vs 0.08 ms）不可比。

只读 ``data/model_in_loop_hw`` 下两轮 NPY 与既有 analysis/sweep JSON，不打开
设备、不改原始数据、不改历史报告。输出写
``data/debug/attrib_ee_mismatch_20261204/``。

    python -X utf8 scripts/slm/attrib_ee_mismatch_20261204.py            # 读缓存
    python -X utf8 scripts/slm/attrib_ee_mismatch_20261204.py --reoptimize  # 重建
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ao_shaping.algorithm.signal_processing.differentiable_shaping import (
    create_target_mask,
)
from ao_shaping.algorithm.signal_processing.zernike_coefficient_optimizer import (
    ZernikeCoefficientOptimizer,
)
from ao_shaping.optimizer.wfless.model_in_loop_shaping import (
    BenchGeometry,
    StepBConfig,
    shape_phase_with_frozen_aberration,
    square_metrics_at_zero_order,
)
from ao_shaping.tools.kernels.bench_kernels import gaussian_grid
from ao_shaping.utils.image.beam_metrics import compute_square_metrics

HW = ROOT / "data" / "model_in_loop_hw"
OUT = ROOT / "data" / "debug" / "attrib_ee_mismatch_20261204"
CACHE = OUT / "reopt_metrics.json"
ANALYSIS = ROOT / "report/shape_trials/pupil_b_shortloop_20261203/retest/analysis.json"
SWEEP = ROOT / "report/shape_trials/pupil_b_shortloop_20261203/budget_sweep_offline.json"
LOGS = (
    HW / "shape_shortloop_20261203.err.log",
    HW / "shape_retest_20261203.log",
)

FULL_SCALE = 4095  # 12-bit Daheng
CAM_SIDES = (20, 30, 40, 60, 80)
GATE_CAM_SIDE = 40
REOPT_ITERS = 150

RUNS = {
    "run1_default": {"stamp": "20261203_201728", "weights": [0.4, 0.6], "exposure_ms": 0.05},
    "run2_ee_weight": {"stamp": "20261203_230621", "weights": [0.2, 0.8], "exposure_ms": 0.08},
}


def _load_geometry() -> BenchGeometry:
    return BenchGeometry.from_json_text((HW / "bench_geometry.json").read_text(encoding="utf-8"))


def _load_run(stamp: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    before = np.load(HW / f"hw_before_{stamp}.npy")
    shaped = np.load(HW / f"hw_shaped_{stamp}.npy")
    phase = np.load(HW / f"hw_phase_{stamp}.npy")
    return before, shaped, phase


def _background(frame: np.ndarray) -> dict[str, float]:
    """Flat-background statistics of a raw camera frame.

    The frames sit on a ~15 ADU floor: ``median`` is that floor, the ±2 ADU band
    fraction shows how much of the sensor is pure floor, and ``floor_sum_fraction``
    is how much of the EE denominator the floor contributes.
    """
    med = float(np.median(frame))
    band = float(np.mean(np.abs(frame - med) <= 2.0))
    floor_sum = med * frame.size
    return {
        "median_adu": med,
        "band_pm2_fraction": band,
        "floor_sum_fraction": float(floor_sum / float(frame.sum())),
        "peak_adu": float(frame.max()),
    }


def _ee(frame: np.ndarray, side: int, center: tuple[float, float]) -> float:
    return float(compute_square_metrics(frame, int(side), center)["encircled_energy"])


def _bg_subtracted(frame: np.ndarray) -> np.ndarray:
    return np.clip(frame - float(np.median(frame)), 0.0, None)


def _hardware_block() -> dict[str, object]:
    out: dict[str, object] = {}
    for name, info in RUNS.items():
        before, shaped, _ = _load_run(info["stamp"])
        _, centre = square_metrics_at_zero_order(before, GATE_CAM_SIDE)
        gate_before, _ = square_metrics_at_zero_order(before, GATE_CAM_SIDE)
        gate_shaped, _ = square_metrics_at_zero_order(shaped, GATE_CAM_SIDE)

        # Same-anchor sweep: both frames measured around the *before* zero-order
        # centre, so a centre-detection difference cannot masquerade as an EE step.
        sweep = {}
        for side in CAM_SIDES:
            sweep[str(side)] = {
                "before_raw": _ee(before, side, centre),
                "shaped_raw": _ee(shaped, side, centre),
                "before_bgsub": _ee(_bg_subtracted(before), side, centre),
                "shaped_bgsub": _ee(_bg_subtracted(shaped), side, centre),
            }
        out[name] = {
            "stamp": info["stamp"],
            "weights": info["weights"],
            "exposure_ms": info["exposure_ms"],
            "centre_before_frame": [int(centre[0]), int(centre[1])],
            "gate_40px": {
                "before_ee": float(gate_before["encircled_energy"]),
                "shaped_ee": float(gate_shaped["encircled_energy"]),
                "delta_ee": float(
                    gate_shaped["encircled_energy"] - gate_before["encircled_energy"]
                ),
            },
            "background": {
                "before": _background(before),
                "shaped": _background(shaped),
            },
            "same_anchor_sweep": sweep,
        }
    return out


def _build_model(geo: BenchGeometry) -> tuple[ZernikeCoefficientOptimizer, np.ndarray, np.ndarray]:
    region = geo.region
    opt = ZernikeCoefficientOptimizer(
        n_orders=6,
        region=region,
        dtype="float64",
        device="cpu",
        seed=0,
        far_field_size=geo.far_field_size,
    )
    zeros = np.zeros(opt.n_coefficients)
    amp = gaussian_grid(
        region, geo.beam_waist_panel_px * region / (2.0 * geo.panel_disc_radius)
    )
    return opt, zeros, amp


def _model_block(geo: BenchGeometry) -> dict[str, object]:
    """EE of the exact saved phases, at the as-reported and scale-matched windows.

    ``as_reported`` side = ``geo.model_side_for_camera(c)`` — the window the sweep
    script and the runbook log use (43 px for a 40 px target), measured on the
    4096 far-field grid. ``matched`` side = that same side times
    ``far_field_size / region`` (=16) — the window the optimizer's loss actually
    works on, because it resizes the 256-grid target up to the far-field grid
    (43 -> 688 px). The two windows claim the same physical width but span 16x
    different pixel counts, which is the whole point of the comparison.

    The anchor is the geometric zero order ``(far_field_size // 2,) * 2``, not
    :func:`resolve_zero_order_center`: on a 688-px shaped square the intensity
    centroid sits tens of pixels off the optical axis and would make the wide
    window depend on the shaped pattern's asymmetry.
    """
    opt, zeros, amp = _build_model(geo)
    scale = geo.far_field_size / geo.region
    centre = (geo.far_field_size // 2, geo.far_field_size // 2)
    zb = opt.forward_intensity(zeros, np.zeros((geo.region, geo.region)), amp)

    out: dict[str, object] = {
        "region": geo.region,
        "far_field_size": geo.far_field_size,
        "grid_scale": scale,
        "camera_px_per_model_px": geo.camera_px_per_model_px,
        "zero_order_centre": [int(centre[0]), int(centre[1])],
        "windows": {},
        "runs": {},
    }
    windows = out["windows"]
    assert isinstance(windows, dict)
    for side in CAM_SIDES:
        windows[str(side)] = {
            "as_reported_model_px": geo.model_side_for_camera(side),
            "matched_model_px": _matched_side(geo, side),
        }

    before_sweep = {
        str(side): _ee(zb, geo.model_side_for_camera(side), centre) for side in CAM_SIDES
    }
    before_sweep_matched = {
        str(side): _ee(zb, _matched_side(geo, side), centre) for side in CAM_SIDES
    }
    for name, info in RUNS.items():
        _, _, phase = _load_run(info["stamp"])
        zs = opt.forward_intensity(zeros, phase, amp)
        runs = out["runs"]
        assert isinstance(runs, dict)
        runs[name] = {
            "as_reported": {
                str(side): _ee(zs, geo.model_side_for_camera(side), centre)
                for side in CAM_SIDES
            },
            "matched": {
                str(side): _ee(zs, _matched_side(geo, side), centre) for side in CAM_SIDES
            },
        }
    out["before"] = {"as_reported": before_sweep, "matched": before_sweep_matched}
    return out


def _exposure_block() -> dict[str, object]:
    """Reproject run1 frames at run2's measured signal level, holding the floor.

    Because the background floor is fixed while the beam scales, ``rawEE`` is a
    function of signal level, not a scale-invariant fraction. Applying the
    observed run1->run2 peak gain to run1's beam part predicts run2's raw EE; a
    match means the cross-run EE step is the signal-level (exposure) step, not the
    weight change.
    """
    out: dict[str, object] = {}
    for tag in ("before", "shaped"):
        f1 = np.load(HW / f"hw_{tag}_20261203_201728.npy").astype(np.float64)
        f2 = np.load(HW / f"hw_{tag}_20261203_230621.npy").astype(np.float64)
        b1, b2 = float(np.median(f1)), float(np.median(f2))
        centre = square_metrics_at_zero_order(
            np.load(HW / "hw_before_20261203_201728.npy"), GATE_CAM_SIDE
        )[1]
        gain = (float(f2.max()) - b2) / (float(f1.max()) - b1)
        sim = b1 + (f1 - b1) * gain
        ee1 = _ee(f1, GATE_CAM_SIDE, centre)
        ee2 = _ee(f2, GATE_CAM_SIDE, centre)
        ee_sim = _ee(sim, GATE_CAM_SIDE, centre)
        out[tag] = {
            "peak_gain_run1_to_run2": float(gain),
            "ee_run1": ee1,
            "ee_run2_actual": ee2,
            "ee_run2_predicted_from_gain": ee_sim,
            "implied_change": float(ee_sim / ee1 - 1.0),
            "actual_change": float(ee2 / ee1 - 1.0),
            "residual_after_gain": float(ee2 / ee_sim - 1.0),
        }
    return out


def _matched_side(geo: BenchGeometry, camera_side: int) -> int:
    """Far-field-grid pixel count that spans the same physical width as ``camera_side``.

    ``model_side_for_camera`` maps camera px to the 256-wide model grid (40 -> 43);
    the optimizer then resizes the target by ``far_field_size / region`` (=16) onto
    the 4096 far-field grid, so the window it measures is 43 * 16 = 688 px.
    """
    scale = geo.far_field_size / geo.region
    return int(round(geo.model_side_for_camera(camera_side) * scale))


def _read_log(path: Path) -> str:
    """Decode a run log; the Daheng run logs are UTF-16 with a BOM."""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def _settle_block() -> dict[str, object]:
    """Settle timeouts and exposure ceilings, quoted from the run logs.

    Both are confounds the offline data cannot remove: a timeout means the frame
    may still be relaxing, and the ceiling shows what exposure the camera would
    accept. They are recorded verbatim so the report does not paraphrase them.
    """
    lines: list[str] = []
    ceilings: list[str] = []
    for log in LOGS:
        if not log.exists():
            continue
        for raw in _read_log(log).splitlines():
            if "settled=" in raw or "settle criterion" in raw:
                lines.append(raw.strip())
            if "exposure ceiling" in raw:
                ceilings.append(f"{log.name}: {raw.strip()}")
    timeouts = sum("settled=False" in line for line in lines)
    return {
        "n_settle_lines": len(lines),
        "n_timeout": timeouts,
        "lines": lines,
        "exposure_ceilings": ceilings,
    }


def _reopt_block(geo: BenchGeometry) -> dict[str, object] | None:
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    return None


def _run_reopt(geo: BenchGeometry) -> dict[str, object]:
    """Re-run the 150-iteration sweep so the "+32%" is recomputable at both windows."""
    opt, zeros, amp = _build_model(geo)
    side = geo.model_side_for_camera(GATE_CAM_SIDE)
    matched = _matched_side(geo, GATE_CAM_SIDE)
    centre = (geo.far_field_size // 2, geo.far_field_size // 2)
    target = create_target_mask("square", (geo.region, geo.region), side)
    rows = []
    for w_u, w_e in ((0.4, 0.6), (0.2, 0.8)):
        cfg = StepBConfig(
            iterations=REOPT_ITERS, lr=0.05, target_side=side,
            w_uniformity=w_u, w_efficiency=w_e,
        )
        t0 = time.time()
        phase, history = shape_phase_with_frozen_aberration(
            opt, zeros, target, np.zeros((geo.region, geo.region)), cfg,
            dtype="float64", device="cpu", seed=0, source_amplitude=amp,
        )
        z = opt.forward_intensity(zeros, phase, amp)
        rows.append({
            "weights": [w_u, w_e],
            "loss_first": float(history[0]),
            "loss_last": float(history[-1]),
            "ee_as_reported": _ee(z, side, centre),
            "ee_matched": _ee(z, matched, centre),
            "seconds": round(time.time() - t0, 1),
        })
    payload = {
        "iterations": REOPT_ITERS,
        "region": geo.region,
        "far_field_size": geo.far_field_size,
        "as_reported_model_px": side,
        "matched_model_px": matched,
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _ratio(hi: float, lo: float) -> float:
    return float(hi / lo - 1.0) if lo else float("nan")


def _summarise(result: dict[str, object]) -> None:
    geo = result["geometry"]
    assert isinstance(geo, dict)
    model = result["model"]
    hw = result["hardware"]
    expo = result["exposure"]
    reopt = result.get("reopt")
    assert isinstance(model, dict) and isinstance(hw, dict) and isinstance(expo, dict)

    print("\n=== 40x40 相机 px 硬门（官方口径 square_metrics_at_zero_order） ===")
    for name in RUNS:
        gate = hw[name]["gate_40px"]
        print(
            f"  {name}: toward EE {gate['before_ee']:.6f} -> shaped {gate['shaped_ee']:.6f}"
            f"  dEE {gate['delta_ee']:+.6f}"
        )
    g1 = hw["run1_default"]["gate_40px"]
    g2 = hw["run2_ee_weight"]["gate_40px"]
    print(
        f"  shaped 跨轮: {g1['shaped_ee']:.6f} -> {g2['shaped_ee']:.6f}"
        f"  ({100 * _ratio(g2['shaped_ee'], g1['shaped_ee']):+.1f}%)"
    )

    print("\n=== 硬件帧背景（EE 分母被平底主导） ===")
    for name in RUNS:
        bg = hw[name]["background"]["before"]
        print(
            f"  {name} before: median {bg['median_adu']:.2f} ADU,"
            f" ±2ADU 占 {100 * bg['band_pm2_fraction']:.1f}%,"
            f" 平底占全帧 {100 * bg['floor_sum_fraction']:.1f}%"
        )
        sub = hw[name]["same_anchor_sweep"]["40"]
        print(
            f"    40px 去背景: before {sub['before_bgsub']:.6f} -> shaped"
            f" {sub['shaped_bgsub']:.6f}"
            f" ({100 * _ratio(sub['shaped_bgsub'], sub['before_bgsub']):+.1f}%)"
        )

    win = model["windows"]["40"]
    rep_px, mat_px = win["as_reported_model_px"], win["matched_model_px"]
    print("\n=== 模型 EE（保存相位，窗口宽度扫描，零级锚点） ===")
    for name in RUNS:
        row = model["runs"][name]
        print(
            f"  {name}: as-reported({rep_px}px) shaped {row['as_reported']['40']:.6f},"
            f" matched({mat_px}px) shaped {row['matched']['40']:.6f}"
        )
    b_rep = model["before"]["as_reported"]["40"]
    b_mat = model["before"]["matched"]["40"]
    r1, r2 = model["runs"]["run1_default"], model["runs"]["run2_ee_weight"]
    print(
        f"  before(as-reported) {b_rep:.6f}; before(matched) {b_mat:.6f}"
    )
    print(
        f"  跨轮 shaped (as-reported {rep_px}px): {r1['as_reported']['40']:.6f} ->"
        f" {r2['as_reported']['40']:.6f}"
        f" ({100 * _ratio(r2['as_reported']['40'], r1['as_reported']['40']):+.1f}%)"
    )
    print(
        f"  跨轮 shaped (matched {mat_px}px):   {r1['matched']['40']:.6f} ->"
        f" {r2['matched']['40']:.6f}"
        f" ({100 * _ratio(r2['matched']['40'], r1['matched']['40']):+.1f}%)"
    )

    if reopt and reopt.get("rows"):
        rows = reopt["rows"]
        print("\n=== 复现预算扫描（150 iters，双权重，双窗口） ===")
        for row in rows:
            print(
                f"  w={row['weights']}: ee_as_reported {row['ee_as_reported']:.6f},"
                f" ee_matched {row['ee_matched']:.6f}"
            )
        if len(rows) == 2:
            a, b = rows[0], rows[1]
            print(
                f"  权重 0.4/0.6 -> 0.2/0.8: as-reported"
                f" {100 * _ratio(b['ee_as_reported'], a['ee_as_reported']):+.1f}%,"
                f" matched {100 * _ratio(b['ee_matched'], a['ee_matched']):+.1f}%"
            )

    print("\n=== 曝光 / 信号级重投影（固定背景底） ===")
    for tag in ("before", "shaped"):
        e = expo[tag]
        print(
            f"  {tag}: gain {e['peak_gain_run1_to_run2']:.4f},"
            f" EE1 {e['ee_run1']:.6f} -> 预测 {e['ee_run2_predicted_from_gain']:.6f}"
            f" / 实测 {e['ee_run2_actual']:.6f}"
            f" (实测 {100 * e['actual_change']:+.1f}%, 重投影残差"
            f" {100 * e['residual_after_gain']:+.1f}%)"
        )

    settle = result["settle"]
    assert isinstance(settle, dict)
    print(
        f"\n=== 沉降：settle 行 {settle['n_settle_lines']} 条,"
        f" settled=False(timeout) {settle['n_timeout']} 处 ==="
    )
    for line in settle.get("exposure_ceilings", []):
        print(f"  {line}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--reoptimize", action="store_true",
        help="rebuild the 150-iteration sweep cache (slow, CPU) instead of loading it",
    )
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    geo = _load_geometry()
    analysis = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    sweep = json.loads(SWEEP.read_text(encoding="utf-8")) if SWEEP.exists() else {}

    reopt = _run_reopt(geo) if args.reoptimize else _reopt_block(geo)

    result: dict[str, object] = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "full_scale": FULL_SCALE,
        "gate_cam_px": GATE_CAM_SIDE,
        "analysis_source": str(ANALYSIS.relative_to(ROOT)),
        "hardware": _hardware_block(),
        "model": _model_block(geo),
        "exposure": _exposure_block(),
        "settle": _settle_block(),
        "reopt": reopt,
        "geometry": {
            "region": geo.region,
            "far_field_size": geo.far_field_size,
            "grid_scale": geo.far_field_size / geo.region,
            "camera_px_per_model_px": geo.camera_px_per_model_px,
            "panel_disc_radius": geo.panel_disc_radius,
            "beam_waist_panel_px": geo.beam_waist_panel_px,
            "method": geo.method,
        },
        "analysis_json_shaped_ee": {
            name: analysis.get("runs", {}).get(name, {}).get("metrics", {})
            .get("shaped", {}).get("encircled_energy")
            for name in RUNS
        },
        "budget_sweep_offline": sweep,
    }
    path = OUT / "attribution.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    _summarise(result)
    print(f"\n写入: {path.relative_to(ROOT)}")
    print("exit 0")


if __name__ == "__main__":
    main()
