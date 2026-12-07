"""一次 pilot 运行的离线复盘：物理预测模型一致性 + 逐迭代时间/指标（只读）。

两项结论都只用运行目录里已经落盘的东西，不碰设备：

1. **物理预测模型一致性**：把 ``capture_*.npz`` 里保存的 ``model_phase``（送进模型的 384
   网格相位）重新过 ``FrozenDefocusForward``，与实测帧（``raw_frames`` 按
   ``camera_xy`` 取样）逐形状比对。给出整体/去背景后的 Pearson、峰值盘内能量占比、
   峰值偏移与 FWHM —— 用来区分「模型没描述 0 级」与「相位本身不对」。
2. **时间与迭代轨迹**：从 ``config.json`` / ``manifest.json`` / ``iterations.pkl``
   还原各阶段墙钟（seed 采集、每块迭代、final 采集）与每次迭代的耗时、模型 loss、
   以及该步相位在当前物理预测模型下的 cv / ee_roi / target_pearson。

产物：``--out`` 指定的 JSON（默认 ``<run>/offline_analysis.json``）+ 终端表格。

用法::

    python scripts/slm/analyze_pilot_run_20261128.py --run data/debug/slm_transfer/pilot_multishape_20261128_4shapes
    python scripts/slm/analyze_pilot_run_20261128.py --run <dir> --device cpu --out <json>
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时
    sys.path.insert(0, str(ROOT))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
    recentre_window,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    image_metrics,
    target_at,
)
from ao_shaping.tools.slm.transfer.device import resolve_device

PEAK_DISK_RADII_PX = (6.0, 12.0, 20.0, 30.0, 45.0, 60.0)
METRIC_KEYS = ("cv", "ee_roi", "target_pearson", "mean", "target_peak")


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


def load_run(run: Path) -> dict[str, Any]:
    """读 config / manifest / iterations / capture，缺项直接报错不猜。"""
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    with (run / "iterations.pkl").open("rb") as fh:
        iterations = pickle.load(fh)
    captures: dict[str, dict[str, np.ndarray]] = {}
    for entry in manifest:
        with np.load(run / entry["file"], allow_pickle=False) as z:
            captures[entry["label"]] = {k: z[k] for k in z.files}
    return {
        "config": config,
        "manifest": manifest,
        "iterations": iterations,
        "captures": captures,
    }


def build_forward(
    config: dict[str, Any], device: str | None = None
) -> FrozenDefocusForward:
    """按 validate.py 同一口径重建冻结前向。"""
    raw = json.loads(Path(config["checkpoint"]).read_text(encoding="utf-8"))
    params = FrozenDefocusParameters.from_dicts(
        raw,
        raw["ramp_matrix"],
        grid_size=raw["grid_size"],
        fft_size=raw["fft_size"],
        pixel_samples=raw["pixel_samples"],
    )
    params = params.effective_parameters()
    xy = recentre_window(
        tuple(config["zero_xy"]),
        half_span_px=float(config.get("window_span", 220.0)),
        step_px=float(config.get("window_step", 2.0)),
    )
    forward = FrozenDefocusForward(params, xy, device=resolve_device(device))
    exposure = config.get("fixed_exposure_ms")
    if exposure:
        forward.exposure_ms = float(exposure)
    return forward


def objective_for(config: dict[str, Any], shape: str) -> ShapeObjective:
    xy = recentre_window(
        tuple(config["zero_xy"]),
        half_span_px=float(config.get("window_span", 220.0)),
        step_px=float(config.get("window_step", 2.0)),
    )
    centre = np.asarray(config["target_xy"], dtype=float)
    objective = ShapeObjective(
        target_at(
            xy,
            shape,
            centre,
            float(config["side"]),
            aspect_ratio=float(config.get("aspect_ratio", 2.0)),
        ),
        cv_only=config.get("objective", "shape") == "cv",
        formation=config.get("objective", "shape") == "formation",
    )
    if config.get("core_margin") is not None:
        from scipy.ndimage import binary_erosion

        cells = max(
            1,
            int(
                np.ceil(
                    float(config["core_margin"]) / float(config.get("window_step", 2.0))
                )
            ),
        )
        objective.core = binary_erosion(objective.box, iterations=cells)
    return objective


def predict_frame(forward: FrozenDefocusForward, phase: np.ndarray) -> np.ndarray:
    import torch

    tensor = torch.as_tensor(np.asarray(phase, dtype=np.float32), device=forward.device)
    with torch.no_grad():
        out = forward.predict(tensor)
    out = out[0] if out.ndim == 3 else out
    return out.detach().cpu().numpy().astype(np.float64)


def measured_frame(capture: dict[str, np.ndarray]) -> np.ndarray:
    """按 capture 口径把多帧原始图取成窗口图（不除 counts_scale，指标与尺度无关）。"""
    frames = capture["raw_frames"].astype(np.float64)
    mean = frames.mean(0)
    xy = capture["camera_xy"]
    return mean[xy[..., 1].astype(int), xy[..., 0].astype(int)]


def _background_subtracted(image: np.ndarray) -> np.ndarray:
    out = np.asarray(image, dtype=np.float64) - float(np.median(image))
    return np.clip(out, 0.0, None)


def peak_disk_report(predicted: np.ndarray, measured: np.ndarray) -> dict[str, Any]:
    """峰值盘内能量占比（圆心取各图自身峰值）+ 峰值位置 + 互相关偏移。

    圆心是各图自己的峰值，不是 0 级落点：本函数回答「能量有多集中」。
    模型与实测的峰位差另见 ``peak_offset_px``，0 级落点见 ``config.zero_xy``。
    """
    p = _background_subtracted(predicted)
    m = _background_subtracted(measured)
    shape = p.shape
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]

    def peak(img: np.ndarray) -> tuple[int, int]:
        idx = int(np.argmax(img))
        return divmod(idx, img.shape[1])

    p_row, p_col = peak(p)
    m_row, m_col = peak(m)
    sample_px = 2.0  # camera_xy 步长；盘半径用 px 表达，再换算成采样点
    rows: list[dict[str, Any]] = []
    for radius_px in PEAK_DISK_RADII_PX:
        r = radius_px / sample_px
        disk_m = ((yy - m_row) ** 2 + (xx - m_col) ** 2) <= r**2
        disk_p = ((yy - p_row) ** 2 + (xx - p_col) ** 2) <= r**2
        rows.append(
            {
                "radius_px": radius_px,
                "measured_frac": float(m[disk_m].sum() / max(m.sum(), 1e-9)),
                "predicted_frac": float(p[disk_p].sum() / max(p.sum(), 1e-9)),
            }
        )

    # 互相关找整体偏移（先各自归一化到零均值单位方差）
    pn = (p - p.mean()) / max(p.std(), 1e-9)
    mn = (m - m.mean()) / max(m.std(), 1e-9)
    corr = np.fft.irfft2(np.fft.rfft2(pn) * np.conj(np.fft.rfft2(mn)), s=pn.shape)
    shift = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = shift[0] if shift[0] <= shape[0] // 2 else shift[0] - shape[0]
    dx = shift[1] if shift[1] <= shape[1] // 2 else shift[1] - shape[1]

    def fwhm(img: np.ndarray, row: int, col: int) -> float:
        """过峰值的一维剖面上 >50% 的连续宽度（采样点，再乘步长换成 px）。"""
        profile = img[row, :]
        half = profile.max() * 0.5
        left = col
        while left > 0 and profile[left] > half:
            left -= 1
        right = col
        while right < profile.size - 1 and profile[right] > half:
            right += 1
        return float((right - left) * sample_px)

    return {
        "measured_peak_rc": [m_row, m_col],
        "predicted_peak_rc": [p_row, p_col],
        "peak_offset_px": [
            float((p_row - m_row) * sample_px),
            float((p_col - m_col) * sample_px),
        ],
        "xcorr_shift_px": [float(dy * sample_px), float(dx * sample_px)],
        "fwhm_col_px": {
            "measured": fwhm(m, m_row, m_col),
            "predicted": fwhm(p, p_row, p_col),
        },
        "energy_frac_by_radius": rows,
        "measured_total_counts": float(m.sum()),
        "predicted_total_counts": float(p.sum()),
    }


def consistency_block(
    forward: FrozenDefocusForward,
    config: dict[str, Any],
    manifest: list[dict[str, Any]],
    captures: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    """每个已采集标签的「模型预测 vs 实测」对照。"""
    out: dict[str, Any] = {}
    for entry in manifest:
        label = entry["label"]
        capture = captures[label]
        phase = capture["model_phase"]
        shape = label.split("_")[0]
        objective = objective_for(config, shape)
        predicted = predict_frame(forward, phase)
        measured = measured_frame(capture)
        pred_metrics = image_metrics(predicted, objective)
        meas_metrics = image_metrics(measured, objective)
        out[label] = {
            "shape": shape,
            "predicted_metrics": {
                k: float(pred_metrics[k]) for k in METRIC_KEYS if k in pred_metrics
            },
            "measured_metrics": {
                k: float(meas_metrics[k]) for k in METRIC_KEYS if k in meas_metrics
            },
            "manifest_metrics": entry.get("metrics"),
            "pearson_pred_vs_measured": float(
                np.corrcoef(predicted.ravel(), measured.ravel())[0, 1]
            ),
            "peak_disk": peak_disk_report(predicted, measured),
            "phase_rms_rad": float(
                np.sqrt(np.mean(np.asarray(phase, dtype=np.float64) ** 2))
            ),
        }
    return out


def iteration_track(
    forward: FrozenDefocusForward,
    config: dict[str, Any],
    iterations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """逐迭代：耗时、模型 loss 项、该步相位的模型侧 cv/ee/pearson。"""
    rows: list[dict[str, Any]] = []
    for it in iterations:
        shape = it["shape"]
        objective = objective_for(config, shape)
        predicted = predict_frame(forward, it["phase"])
        metrics = image_metrics(predicted, objective)
        terms = dict(it.get("terms") or {})
        duration_s = (it["end_monotonic_ns"] - it["monotonic_ns"]) / 1e9
        rows.append(
            {
                "shape": shape,
                "block": int(it["block"]),
                "iteration": int(it["iteration"]),
                "duration_s": float(duration_s),
                "model_loss": float(
                    terms.get("candidate_model_loss", terms.get("loss", np.nan))
                )
                if terms
                else None,
                "model_cv": float(metrics["cv"]),
                "model_ee_roi": float(metrics["ee_roi"]),
                "model_pearson": float(metrics["target_pearson"]),
                "gradient_norm": terms.get("gradient_norm"),
                "increment_rms": terms.get("increment_rms"),
                "phase_rms": terms.get("phase_rms"),
            }
        )
    return rows


def stage_timeline(
    rows: list[dict[str, Any]], manifest: list[dict[str, Any]]
) -> dict[str, Any]:
    """按形状汇总：seed 采集、每块迭代合计、final 采集与总墙钟。"""
    captures: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest:
        shape = entry["label"].split("_")[0]
        stage = entry["label"].split("_")[1]
        frames = entry.get("frames") or []
        if frames:
            span = (frames[-1]["end_monotonic_ns"] - frames[0]["monotonic_ns"]) / 1e9
        else:  # pragma: no cover - 没有帧记录时不猜
            span = None
        captures.setdefault(shape, []).append(
            {
                "stage": stage,
                "frames": len(frames),
                "span_s": span,
                "metrics": entry.get("metrics"),
            }
        )
    out: dict[str, Any] = {}
    for shape, items in captures.items():
        shape_iters = [r for r in rows if r["shape"] == shape]
        out[shape] = {
            "captures": items,
            "iterations": len(shape_iters),
            "iteration_seconds": float(sum(r["duration_s"] for r in shape_iters)),
            "iteration_seconds_median": float(
                np.median([r["duration_s"] for r in shape_iters])
            )
            if shape_iters
            else None,
            "blocks": sorted({r["block"] for r in shape_iters}),
        }
    return out


def _print_summary(result: dict[str, Any]) -> None:
    print("\n== 物理预测模型 vs 实测 ==")
    print(
        f"{'label':16s} {'pear(p/m)':>16s} {'ee(p/m)':>14s} {'cv(p/m)':>14s} {'峰值盘(m/p)':>16s}"
    )
    for label, block in result["consistency"].items():
        pm = block["predicted_metrics"]
        mm = block["measured_metrics"]
        zero = block["peak_disk"]["energy_frac_by_radius"][1]  # r=12 px
        print(
            f"{label:16s} {pm['target_pearson']:6.3f}/{mm['target_pearson']:<8.3f} "
            f"{pm['ee_roi']:5.3f}/{mm['ee_roi']:<7.3f} {pm['cv']:5.3f}/{mm['cv']:<7.3f} "
            f"{zero['measured_frac']:.3f}/{zero['predicted_frac']:.3f}"
        )

    print("\n== 逐形状时间 ==")
    print(f"{'shape':10s} {'iters':>5s} {'iter_sum(s)':>12s} {'iter_med(s)':>12s}")
    for shape, block in result["timeline"].items():
        print(
            f"{shape:10s} {block['iterations']:5d} {block['iteration_seconds']:12.2f} "
            f"{(block['iteration_seconds_median'] or 0):12.3f}"
        )

    print("\n== 模型侧指标随迭代 ==")
    for shape in result["timeline"]:
        pts = [r for r in result["iterations"] if r["shape"] == shape]
        if not pts:
            continue
        head = pts[0]
        tail = pts[-1]
        print(
            f"{shape:10s} iter0 cv={head['model_cv']:.3f} ee={head['model_ee_roi']:.3f} "
            f"pear={head['model_pearson']:.3f} → iter{tail['iteration']} "
            f"cv={tail['model_cv']:.3f} ee={tail['model_ee_roi']:.3f} pear={tail['model_pearson']:.3f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True, help="pilot 运行目录")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="输出 JSON（默认 <run>/offline_analysis.json）",
    )
    parser.add_argument("--device", default=None, help="cpu / cuda / auto（默认 auto）")
    parser.add_argument(
        "--skip-consistency", action="store_true", help="只做时间/迭代轨迹"
    )
    parser.add_argument("--skip-iterations", action="store_true", help="只做前向一致性")
    args = parser.parse_args(argv)

    if not (args.run / "config.json").is_file():
        print(f"缺 config.json：{args.run}", file=sys.stderr)
        return 2

    data = load_run(args.run)
    forward = build_forward(data["config"], args.device)
    result: dict[str, Any] = {
        "run": str(args.run),
        "checkpoint": data["config"]["checkpoint"],
        "checkpoint_sha256": data["config"].get("checkpoint_sha256"),
        "device": str(getattr(forward, "device", args.device)),
    }
    result["consistency"] = (
        {}
        if args.skip_consistency
        else consistency_block(
            forward, data["config"], data["manifest"], data["captures"]
        )
    )
    rows = (
        []
        if args.skip_iterations
        else iteration_track(forward, data["config"], data["iterations"])
    )
    result["iterations"] = rows
    result["timeline"] = stage_timeline(rows, data["manifest"])

    out = args.out or (args.run / "offline_analysis.json")
    out.write_text(
        json.dumps(_jsonable(result), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _print_summary(result)
    print(f"\n写出：{out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
