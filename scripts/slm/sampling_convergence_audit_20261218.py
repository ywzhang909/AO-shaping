"""R1 采样收敛离线审计（2026-12-18，#259）。

问的是「采样档位移动时答案动多少」，不是「哪个档位参数最准」。

做法：冻结检查点参数只覆写 ``fft_size`` / ``grid_size`` / ``pixel_samples``，
``ramp_matrix`` 与 ``origin`` 一字不改，在 stage-3 整批数据上跑
``FrozenDefocusForward.predict``。每帧的预测与实测都用**同一份相机坐标网格**
（原生像素、1 px 步长）采样，因此在所有档位之间可直接逐像素相减。

窗口（计划 §4.1.1，写死）：
- 目标窗：半宽 135 CCD px，中心 = ``flat_start`` 峰值位置 (1233, 1108)；
- 内核窗：半宽 72 CCD px，同中心；
- 命名沿用历史「box / core」：box 在本脚本中为**数据源形状掩膜**在窗口相机网格上的
  双线性采样（不是整窗），EE 才有非平凡的读数；core = 内核窗。

零填审计：每个 (fft_size, pitch) 档都把窗口四角、窗口中心与相机全幅四角按
``camera_sample_grids`` 的同一式子映回频域索引，给出区间、窗口落在零填区
内的面积占比，并把「频域索引是否在 [−0.5, fft_size−0.5) 内」画成掩膜图。

设备：全程离线，未打开也未占用 SLM / CCD / 激光。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# --- 写死的常量（计划 §4.1.1；改动须先改计划） -------------------------------
TARGET_HALF_SPAN_CCD_PX = 135.0
CORE_HALF_SPAN_CCD_PX = 72.0
WINDOW_CENTRE_CCD_PX = (1233.0, 1108.0)  # flat_start 峰值位置 (x, y)
STEP_CCD_PX = 1.0
FFT_SIZES = (1024, 1536, 2048)
GRID_SIZES = (240, 384, 512)
PIXEL_SAMPLES = (3, 5, 7)
G1_FFT_REL_TOL = 0.02
G2_GRID_REL_TOL = 0.01
G2_GRID_PAIR = (384, 512)
FLAT_FWHM_REFERENCE_PX = (16.0, 13.0)
PANEL_SIDE_PX = 1920.0

CAPTURE_DIR = ROOT / "data" / "capture" / "multishape_20261210"
CHECKPOINT = ROOT / "data" / "slm_models" / "22030108" / "latest" / "frozen_parameters.json"
DEFAULT_OUT = ROOT / "data" / "debug" / "r1_sampling_convergence" / "20261218"


@dataclass(frozen=True)
class Sampling:
    fft_size: int
    grid_size: int
    pixel_samples: int

    @property
    def label(self) -> str:
        return f"fft{self.fft_size}_grid{self.grid_size}_ps{self.pixel_samples}"

    def as_dict(self) -> dict[str, int]:
        return {"fft_size": self.fft_size, "grid_size": self.grid_size,
                "pixel_samples": self.pixel_samples}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:  # pragma: no cover - 非 git 环境
        return "unknown"


def native_grid() -> tuple[np.ndarray, dict[str, Any]]:
    """原生像素相机网格（441 x 441，1 px 步长）与窗口说明。"""
    cx, cy = WINDOW_CENTRE_CCD_PX
    half = TARGET_HALF_SPAN_CCD_PX
    n = int(round(2.0 * half / STEP_CCD_PX)) + 1
    x0 = float(np.floor(cx - half))
    y0 = float(np.floor(cy - half))
    xs = x0 + STEP_CCD_PX * np.arange(n, dtype=np.float64)
    ys = y0 + STEP_CCD_PX * np.arange(n, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    centre_index = int(round((cy - y0) / STEP_CCD_PX))
    return np.stack([xx, yy], axis=-1), {
        "centre_ccd_px": [cx, cy],
        "half_span_ccd_px": half,
        "core_half_span_ccd_px": CORE_HALF_SPAN_CCD_PX,
        "core_half_span_samples": int(round(CORE_HALF_SPAN_CCD_PX / STEP_CCD_PX)),
        "step_ccd_px": STEP_CCD_PX,
        "side": n,
        "centre_index": centre_index,
        "x_range_ccd_px": [float(xs[0]), float(xs[-1])],
        "y_range_ccd_px": [float(ys[0]), float(ys[-1])],
    }


def control_grid(panel_phase: np.ndarray, size: int) -> np.ndarray:
    """与 ``FrozenDefocusForward._control_grid`` 同口径的面板→控制网格映射。"""
    from scipy.ndimage import map_coordinates

    panel = np.asarray(panel_phase, dtype=np.float32)
    padded = np.zeros((1920, 1920), dtype=np.float32)
    rows, cols = min(panel.shape[0], 1920), min(panel.shape[1], 1920)
    padded[:rows, :cols] = panel[:rows, :cols]
    scale = PANEL_SIDE_PX / size
    yy, xx = np.mgrid[:size, :size]
    return map_coordinates(padded, np.stack([yy * scale, xx * scale]), order=1).astype(np.float32)


def frequency_index(xy: np.ndarray, origin: Sequence[float], inverse: np.ndarray,
                    fft_size: int, pitch: float) -> np.ndarray:
    """相机坐标 → 频域索引（``camera_sample_grids`` 同一式子，无子像素偏移）。"""
    frequencies = (np.asarray(xy, dtype=np.float64) - np.asarray(origin, dtype=np.float64)) @ inverse.T
    return frequencies * (fft_size * pitch) + fft_size // 2


def zero_fill_report(xy: np.ndarray, origin: Sequence[float], inverse: np.ndarray,
                     fft_size: int, pitch: float, camera_hw: Sequence[int]) -> dict[str, Any]:
    lo, hi = -0.5, fft_size - 0.5
    c = xy.shape[0] // 2

    def inside(idx: np.ndarray) -> np.ndarray:
        return (idx[..., 0] >= lo) & (idx[..., 0] < hi) & (idx[..., 1] >= lo) & (idx[..., 1] < hi)

    probes = {
        "window_centre": xy[c, c],
        "window_corner_tl": xy[0, 0],
        "window_corner_tr": xy[0, -1],
        "window_corner_bl": xy[-1, 0],
        "window_corner_br": xy[-1, -1],
    }
    out: dict[str, Any] = {"fft_size": fft_size, "pitch_ccd_px": pitch,
                           "index_bounds": [lo, hi]}
    for name, point in probes.items():
        idx = frequency_index(np.asarray([[point]], dtype=np.float64), origin, inverse,
                              fft_size, pitch)[0, 0]
        out[name] = {"index": [float(idx[0]), float(idx[1])],
                     "inside_fft": bool(inside(idx[None, :]).all())}
    window_idx = frequency_index(xy, origin, inverse, fft_size, pitch)
    out["window_inside_fraction"] = float(inside(window_idx).mean())
    out["window_index_range_x"] = [float(window_idx[..., 0].min()), float(window_idx[..., 0].max())]
    out["window_index_range_y"] = [float(window_idx[..., 1].min()), float(window_idx[..., 1].max())]
    h, w = int(camera_hw[0]), int(camera_hw[1])
    corners = np.asarray([[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0]])
    cam_idx = frequency_index(corners, origin, inverse, fft_size, pitch)
    out["camera_corners_index"] = cam_idx.tolist()
    out["camera_span_index_x"] = [float(cam_idx[:, 0].min()), float(cam_idx[:, 0].max())]
    out["camera_span_index_y"] = [float(cam_idx[:, 1].min()), float(cam_idx[:, 1].max())]
    return out


def masks(side: int, half_core: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[:side, :side]
    c = side // 2
    box = np.ones((side, side), dtype=bool)
    core = (np.abs(yy - c) <= half_core) & (np.abs(xx - c) <= half_core)
    return box, core


def shape_window_mask(capture: Mapping[str, Any], shape: str, xy: np.ndarray,
                      centre: Sequence[float], panel_centre: Sequence[float]
                      ) -> np.ndarray:
    """把数据源 ``masks/<shape>.npy`` 的面板域形状掩膜双线性采样到窗口相机网格。

    面板坐标 = 窗口相机坐标 - 窗口中心 + 面板中心；窗口中心是平场峰值位置，
    面板中心是采集时形状中心，两者物理对应。窗口侧 271 CCD px。
    """
    from scipy.ndimage import map_coordinates

    mask = np.load(CAPTURE_DIR / "masks" / f"{shape}.npy")
    panel_col = xy[..., 0] - centre[0] + panel_centre[0]
    panel_row = xy[..., 1] - centre[1] + panel_centre[1]
    sampled = map_coordinates(mask.astype(np.float64), (panel_row, panel_col),
                              order=1, mode="constant")
    return sampled > 0.5


def metrics(image: np.ndarray, box: np.ndarray, core: np.ndarray) -> dict[str, float]:
    """原生像素 EE（box / window 两分母）、CV（box / core）、总和与峰值。"""
    from ao_shaping.utils.image.beam_metrics import masked_cv

    image = np.asarray(image, dtype=np.float64)
    positive = image > 0
    total = float(image.sum())
    positive_total = float(image[positive].sum())
    return {
        "ee_box": float(image[box & positive].sum() / positive_total) if positive_total > 0 else 0.0,
        "ee_window": float(image.sum() / positive_total) if positive_total > 0 else 0.0,
        "ee_core": float(image[core & positive].sum() / positive_total) if positive_total > 0 else 0.0,
        "cv_box": float(masked_cv(image, box)),
        "cv_core": float(masked_cv(image, core)),
        "total": total,
        "peak": float(image.max()),
        "peak_xy": [int(v) for v in np.unravel_index(int(image.argmax()), image.shape)[::-1]],
    }


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    denom = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def flat_fwhm_px(frame: np.ndarray, centre: Sequence[int], half: int = 40) -> dict[str, float | None]:
    """扣背景后二阶矩 FWHM（诊断；与 12-08 报告的 16 × 13 px 同口径）。"""
    ys, xs = int(centre[1]), int(centre[0])
    data = np.asarray(frame[ys - half:ys + half + 1, xs - half:xs + half + 1], dtype=np.float64)
    data = data - float(np.median(frame))
    data[data < 0] = 0.0
    total = data.sum()
    if total <= 0:
        return {"fwhm_x_px": None, "fwhm_y_px": None}
    yy, xx = np.mgrid[:data.shape[0], :data.shape[1]]
    cx = float((data * xx).sum() / total)
    cy = float((data * yy).sum() / total)
    sx = math.sqrt(float((data * (xx - cx) ** 2).sum() / total))
    sy = math.sqrt(float((data * (yy - cy) ** 2).sum() / total))
    return {"fwhm_x_px": 2.3548 * sx, "fwhm_y_px": 2.3548 * sy}


def load_capture() -> dict[str, Any]:
    manifest = json.loads((CAPTURE_DIR / "stage3_manifest.json").read_text(encoding="utf-8"))
    frames = []
    for entry in manifest["frames"]:
        frames.append({
            "index": int(entry["index"]),
            "shape": str(entry["shape"]),
            "amplitude_index": int(entry["amplitude_index"]),
            "A_rad": float(entry["A_rad"]),
            "held_out": bool(entry.get("held_out", False)),
            "exposure_ms": float(entry.get("exposure_ms", 0.1)),
            "frame": np.load(CAPTURE_DIR / entry["frame_path"]).astype(np.float64),
            "phase": np.asarray(np.load(CAPTURE_DIR / entry["phase_path"]), dtype=np.float32),
            "frame_sha256": _sha256(CAPTURE_DIR / entry["frame_path"]),
        })
    references = {
        str(name): {"frame": np.load(CAPTURE_DIR / entry["frame"]).astype(np.float64),
                    "peak_xy_cam": entry.get("peak_xy_cam"),
                    "exposure_ms": float(entry.get("exposure_ms", 0.1)),
                    "sha256": _sha256(CAPTURE_DIR / entry["frame"])}
        for name, entry in manifest["references"].items()
    }
    return {"manifest": manifest, "frames": frames, "references": references}


def relative_change(values: Sequence[float]) -> float:
    """相对变化 = (max − min) / |median|。"""
    arr = np.asarray(values, dtype=np.float64)
    ref = float(np.median(arr))
    return float("inf") if ref == 0 else float((arr.max() - arr.min()) / abs(ref))


def build_forward(sampling: Sampling, xy: np.ndarray, raw: Mapping[str, Any]):
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        FrozenDefocusParameters,
    )
    from ao_shaping.tools.slm.transfer.device import resolve_device

    params = FrozenDefocusParameters.from_dicts(
        dict(raw), raw["ramp_matrix"], grid_size=sampling.grid_size,
        fft_size=sampling.fft_size, pixel_samples=sampling.pixel_samples,
    ).effective_parameters()
    return FrozenDefocusForward(params, xy, device=resolve_device("cpu"))


def _samplings(groups: str) -> list[Sampling]:
    picks: list[Sampling] = []
    if "A" in groups:
        picks += [Sampling(f, 240, 3) for f in FFT_SIZES]
    if "B" in groups:
        picks += [Sampling(1024, g, 3) for g in GRID_SIZES]
    if "C" in groups or "D" in groups:
        picks += [Sampling(f, g, 3) for f in FFT_SIZES for g in GRID_SIZES]
    if "E" in groups:
        picks += [Sampling(1024, 240, p) for p in PIXEL_SAMPLES]
    seen: set[tuple[int, int, int]] = set()
    unique: list[Sampling] = []
    for s in picks:
        key = (s.fft_size, s.grid_size, s.pixel_samples)
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(args.threads)
    raw = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    capture = load_capture()
    xy, window_info = native_grid()
    side = xy.shape[0]
    core = masks(side, int(window_info["core_half_span_samples"]))[1]
    panel_centre = tuple(float(v) for v in
                         capture["manifest"]["phase_encoding"]["centre_panel_xy"])
    shape_masks: dict[str, np.ndarray] = {}
    for shape in sorted({r["shape"] for r in capture["frames"]}):
        shape_masks[shape] = shape_window_mask(capture, shape, xy,
                                              WINDOW_CENTRE_CCD_PX, panel_centre)
    origin = tuple(float(v) for v in raw["origin"])
    inverse = np.linalg.inv(np.asarray(raw["ramp_matrix"], dtype=np.float64))
    camera_hw = capture["references"]["flat_start"]["frame"].shape
    centre = window_info["centre_index"]
    half_px = window_info["core_half_span_samples"]
    crop = slice(centre - int(TARGET_HALF_SPAN_CCD_PX), centre + int(TARGET_HALF_SPAN_CCD_PX) + 1)

    measured = {
        int(r["index"]): {"metrics": metrics(r["frame"][crop, crop],
                                             shape_masks[r["shape"]], core),
                          "shape": r["shape"], "A_rad": r["A_rad"],
                          "held_out": r["held_out"]}
        for r in capture["frames"]
    }
    print(f"measured window: EE(shape-mask) 中位数 "
          f"{float(np.median([m['metrics']['ee_box'] for m in measured.values()])):.4f}",
          flush=True)

    samplings = _samplings(args.groups)
    results: dict[str, Any] = {}
    started = time.perf_counter()
    for sampling in samplings:
        forward = build_forward(sampling, xy, raw)
        pitch = PANEL_SIDE_PX / sampling.grid_size
        zero = zero_fill_report(xy, origin, inverse, sampling.fft_size, pitch, camera_hw)
        records = []
        t0 = time.perf_counter()
        for record in capture["frames"]:
            phase_t = torch.from_numpy(control_grid(record["phase"], sampling.grid_size))
            with torch.no_grad():
                pred = forward.predict(phase_t, exposure_ms=record["exposure_ms"])
                pred_np = pred.detach().cpu().numpy().astype(np.float64)
            if pred_np.ndim == 3:
                pred_np = pred_np[0]
            records.append({
                "index": record["index"],
                "shape": record["shape"],
                "A_rad": record["A_rad"],
                "held_out": record["held_out"],
                "pred": metrics(pred_np, shape_masks[record["shape"]], core),
                "pearson": pearson(pred_np, record["frame"][crop, crop]),
                "pearson_target": pearson(pred_np, shape_masks[record["shape"]].astype(np.float64)),
            })
        elapsed = time.perf_counter() - t0
        print(f"[{sampling.label}] {elapsed:.1f}s", flush=True)
        flat = capture["references"]["flat_start"]["frame"]
        results[sampling.label] = {
            "sampling": sampling.as_dict(),
            "pitch_ccd_px": pitch,
            "zero_fill": zero,
            "frame_seconds": elapsed,
            "frames": records,
            "flat_fwhm_px": flat_fwhm_px(flat, (int(WINDOW_CENTRE_CCD_PX[0]), int(WINDOW_CENTRE_CCD_PX[1]))),
        }

    gates = evaluate_gates(results, samplings)
    manifest = {
        "schema": "r1_sampling_convergence_v1",
        "issue": 259,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": _git_head(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "threads": args.threads,
        "device": "cpu",
        "capture_dir": CAPTURE_DIR.relative_to(ROOT).as_posix(),
        "capture_git_head": capture["manifest"].get("git_head"),
        "capture_status": capture["manifest"].get("status"),
        "capture_exposure_ms": capture["manifest"]["exposure"].get("final_ms"),
        "capture_saturated_px": capture["manifest"]["sat"].get("total_saturated_px"),
        "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": _sha256(CHECKPOINT),
        "frame_sha256": {f"frame_{r['index']:02d}": r["frame_sha256"] for r in capture["frames"]},
        "reference_sha256": {k: v["sha256"] for k, v in capture["references"].items()},
        "window": window_info,
        "shape_masks": {
            shape: {
                "path": (CAPTURE_DIR / "masks" / f"{shape}.npy").relative_to(ROOT).as_posix(),
                "sha256": _sha256(CAPTURE_DIR / "masks" / f"{shape}.npy"),
                "window_coverage_px": int(shape_masks[shape].sum()),
            }
            for shape in sorted(shape_masks)
        },
        "measured": {f"{k:02d}": v for k, v in measured.items()},
        "constants": {
            "target_half_span_ccd_px": TARGET_HALF_SPAN_CCD_PX,
            "core_half_span_ccd_px": CORE_HALF_SPAN_CCD_PX,
            "window_centre_ccd_px": list(WINDOW_CENTRE_CCD_PX),
            "g1_fft_rel_tol": G1_FFT_REL_TOL,
            "g2_grid_rel_tol": G2_GRID_REL_TOL,
            "g2_grid_pair": list(G2_GRID_PAIR),
            "flat_fwhm_reference_px": list(FLAT_FWHM_REFERENCE_PX),
        },
        "frozen_parameters": {
            "origin": list(origin),
            "ramp_matrix": raw["ramp_matrix"],
            "fft_size": raw["fft_size"],
            "grid_size": raw["grid_size"],
            "pixel_samples": raw["pixel_samples"],
            "sigma_ccd_px": raw.get("sigma_ccd_px"),
        },
        "total_seconds": time.perf_counter() - started,
        "samplings": [s.label for s in samplings],
        "gates": gates,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "measurements.json").write_text(
        json.dumps({"manifest": manifest, "results": results}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    plot_zero_fill(results, xy, origin, inverse, out_dir)
    print(json.dumps({"G1": gates["G1"]["verdict"], "G2": gates["G2"]["verdict"],
                      "G1_max_rel": gates["G1"]["max_rel"],
                      "G2_max_rel": gates["G2"]["max_rel"]}, ensure_ascii=False))
    return {"manifest": manifest, "gates": gates}


def _g2_absolute_diagnostics(results: Mapping[str, Any]) -> dict[str, Any]:
    """G2 的绝对差诊断（只作并列观察，不改写 G2 判定）。

    ``grid`` 只对齐窗内像素，Pearson 在诊断口径下量级 1e-4–1e-2 时
    「相对变化」的分母极小，会把绝对差 ≤2e-4 的抖动放大成 20% 量级。
    这里并列给出逐帧绝对差与两档预测之间的自洽性。
    """
    pair = [label for label in results
            if results[label]["sampling"]["grid_size"] in G2_GRID_PAIR]

    def frames_of(grid_size: int) -> dict[int, dict[str, Any]] | None:
        for label in pair:
            if results[label]["sampling"]["grid_size"] == grid_size:
                return {r["index"]: r for r in results[label]["frames"]}
        return None

    lo, hi = G2_GRID_PAIR
    low, high = frames_of(lo), frames_of(hi)
    if not low or not high:
        return {"available": False}
    both = sorted(set(low) & set(high))
    absolute = [abs(low[i]["pearson"] - high[i]["pearson"]) for i in both]
    predicted = [abs(low[i]["pred"]["ee_box"] - high[i]["pred"]["ee_box"]) for i in both]
    target = [abs(low[i]["pearson_target"] - high[i]["pearson_target"]) for i in both]
    # square / circle 在目标窗内模板覆盖率 1.0，相关系数求值对象退化为常数，恒为 0，
    # 这 16 帧不构成收敛证据，故单列一个有判别力的子集。
    informative = [i for i in both if low[i]["shape"] not in ("square", "circle")]
    target_ok = [abs(low[i]["pearson_target"] - high[i]["pearson_target"]) for i in informative]
    target_ok_values = [low[i]["pearson_target"] for i in informative]
    return {
        "available": True,
        "grid_pair": [lo, hi],
        "pearson_abs_diff_max": float(max(absolute)),
        "pearson_abs_diff_median": float(np.median(absolute)),
        "pearson_abs_value_median": float(np.median([abs(low[i]["pearson"]) for i in both])),
        "predicted_ee_box_abs_diff_max": float(max(predicted)),
        "pearson_target_abs_diff_max": float(max(target)),
        "pearson_target_abs_diff_median": float(np.median(target)),
        "pearson_target_value_median": float(np.median([low[i]["pearson_target"] for i in both])),
        "pearson_target_degenerate_shapes": ["square", "circle"],
        "pearson_target_informative_frames": len(informative),
        "pearson_target_informative_abs_diff_max": float(max(target_ok)) if target_ok else None,
        "pearson_target_informative_abs_diff_median": (float(np.median(target_ok))
                                                       if target_ok else None),
        "pearson_target_informative_value_min": (float(min(target_ok_values))
                                                 if target_ok_values else None),
        "pearson_target_informative_value_max": (float(max(target_ok_values))
                                                 if target_ok_values else None),
        "pearson_target_informative_value_median": (float(np.median(target_ok_values))
                                                    if target_ok_values else None),
        "note": ("相对变化分母为近零 Pearson；判据仍按字面相对变化判定，"
                 "pearson_target 段为 G2 的补充证据，只作并列观察，不作判定"),
    }


def evaluate_gates(results: Mapping[str, Any], samplings: Sequence[Sampling]) -> dict[str, Any]:
    by_label = {s.label: s for s in samplings}
    per_frame: dict[int, dict[str, Any]] = {}
    for label, payload in results.items():
        s = by_label[label]
        for rec in payload["frames"]:
            slot = per_frame.setdefault(rec["index"], {"shape": rec["shape"],
                                                       "A_rad": rec["A_rad"],
                                                       "held_out": rec["held_out"],
                                                       "ee": {}, "pearson": {}})
            slot["ee"][s.fft_size] = rec["pred"]["ee_box"]
            slot["pearson"][s.grid_size] = rec["pearson"]
    g1 = {"criterion": (f"每帧原生像素 EE（数据源形状掩膜采样到窗口网格）在 fft "
                        f"{list(FFT_SIZES)} 档下的相对变化 < {G1_FFT_REL_TOL}"),
          "frames": {}, "max_rel": 0.0, "failures": []}
    g2 = {"criterion": f"每帧无模板 Pearson 在 grid {list(G2_GRID_PAIR)} 两档下的相对变化 < {G2_GRID_REL_TOL}",
          "frames": {}, "max_rel": 0.0, "failures": []}
    for idx, slot in sorted(per_frame.items()):
        if all(f in slot["ee"] for f in FFT_SIZES):
            rel = relative_change([slot["ee"][f] for f in FFT_SIZES])
            g1["frames"][f"{idx:02d}"] = {"shape": slot["shape"], "A_rad": slot["A_rad"],
                                          "rel_change": rel}
            g1["max_rel"] = max(g1["max_rel"], rel)
            if rel >= G1_FFT_REL_TOL:
                g1["failures"].append(f"{idx:02d}")
        if all(g in slot["pearson"] for g in G2_GRID_PAIR):
            rel = relative_change([slot["pearson"][g] for g in G2_GRID_PAIR])
            g2["frames"][f"{idx:02d}"] = {"shape": slot["shape"], "A_rad": slot["A_rad"],
                                          "rel_change": rel}
            g2["max_rel"] = max(g2["max_rel"], rel)
            if rel >= G2_GRID_REL_TOL:
                g2["failures"].append(f"{idx:02d}")
    g1["verdict"] = "pass" if g1["frames"] and not g1["failures"] else "fail"
    g2["verdict"] = "pass" if g2["frames"] and not g2["failures"] else "fail"
    g2["diagnostics"] = _g2_absolute_diagnostics(results)
    return {
        "G1": g1,
        "G2": g2,
        "G3": {"verdict": "not_evaluated",
               "note": "平场 PSF 本轮不参与判定：R1 用冻结观测方程，FWHM 须在 R2 曝光归一方程下重测"},
        "G4": {"verdict": "pass",
               "note": "冻结口径（实测同窗掩膜读数）与诊断口径（预测原生像素 EE/Pearson）并列存档"},
    }


def plot_zero_fill(results: Mapping[str, Any], xy: np.ndarray, origin: Sequence[float],
                   inverse: np.ndarray, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    first: dict[int, float] = {}
    for payload in results.values():
        first.setdefault(int(payload["sampling"]["fft_size"]), float(payload["pitch_ccd_px"]))
    for fft, pitch in sorted(first.items()):
        idx = frequency_index(xy, origin, inverse, fft, pitch)
        fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=150)
        ax.plot(idx[..., 0].ravel(), idx[..., 1].ravel(), ".", ms=0.6,
                color="tab:blue", label="target window pixels")
        ax.add_patch(plt.Rectangle((-0.5, -0.5), fft, fft, fill=False, ls="--",
                                   color="tab:red", label=f"fft={fft} support"))
        ax.set_xlabel("frequency index x")
        ax.set_ylabel("frequency index y")
        ax.set_title(f"window vs zero-fill (fft={fft}, pitch={pitch:.1f} px)")
        ax.invert_yaxis()
        ax.legend(fontsize=6, loc="best")
        fig.tight_layout()
        fig.savefig(fig_dir / f"zero_fill_fft{fft}.png")
        plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R1 采样收敛离线审计")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--groups", default="ABCDE")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
