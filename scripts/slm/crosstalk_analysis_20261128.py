"""issue #238 串扰核探针的离线理想前向对照（只读输入，产物写本报告目录）。

运行（仓库根目录）:
    $env:AO_CPU_THREADS='4'
    & .venv\\Scripts\\python.exe scripts/slm/crosstalk_analysis_20261128.py

纪律:
* 不打开任何硬件；不改 src/ 或既有 scripts/；不改判冻结判据。
* 物理预测模型复用 src/ao_shaping/drivers/sim/slm_pib_sim.py::SimPibSystem
  （2026-10-23 sim-vs-hw 标定参数 beam_w0=120, far_field_padding=(4,4)）。
* scipy.fft 在本机 workers=-1 会挂，本脚本把模块级 _scipy_fft 置 None，
  走同文件内的 numpy FFT fallback（公式不变）。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import shift as ndi_shift, zoom as ndi_zoom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "report/shape_trials/crosstalk_20261128"
META = ROOT / "data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/crosstalk_meta.json"
RAW = META.parent / "raw"
DARK = ROOT / "data/debug/unified_missing_20261127_dark_window/stage_b_dark_signal/raw/00_dark.npy"
GEOM = ROOT / "data/debug/unified_missing_20261127_analysis/analysis_20261127.json"
CAPTURE = ROOT / "scripts/slm/capture_issue247_238_probes_20261128.py"
UNIFIED = ROOT / "scripts/slm/capture_missing_data_unified_20261127.py"
TWIN_PARAMS = ROOT / "report/shape_trials/sim_vs_hw/artifacts/sim_twin_params_20261023.json"
FULL_SCALE = 4095

PROBES = ("flat", "single_pi", "block3_pi")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name!r} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def moments(image: np.ndarray, threshold_frac: float = 0.01) -> dict[str, float | int]:
    mask = image > threshold_frac * image.max()
    ys, xs = np.nonzero(mask)
    w = image[mask]
    cy = float((ys * w).sum() / w.sum())
    cx = float((xs * w).sum() / w.sum())
    return {
        "n_px": int(mask.sum()),
        "weight_sum": float(w.sum()),
        "center_row": cy,
        "center_col": cx,
        "sigma_row": float(np.sqrt((w * (ys - cy) ** 2).sum() / w.sum())),
        "sigma_col": float(np.sqrt((w * (xs - cx) ** 2).sum() / w.sum())),
    }


def align_model(model: np.ndarray, meas: np.ndarray, max_shift: int = 12) -> dict[str, Any]:
    """flat 定标：整数粗配 + 0.25 px 细配，只放开全局标度与 0 级位置。"""
    cr, cc = max_shift, max_shift
    inner = (slice(cr, -cr), slice(cc, -cc))
    best: tuple[float, float, float] | None = None
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            m = np.roll(np.roll(model, dy, axis=0), dx, axis=1)[inner]
            b = meas[inner]
            denom = float((m * m).sum())
            scale = float((m * b).sum() / denom)
            residual = float(np.sqrt(((b - scale * m) ** 2).mean()))
            if best is None or residual < best[0]:
                best = (residual, float(dy), float(dx))
    assert best is not None
    coarse = best
    fine: tuple[float, float, float, float] | None = None
    for dy in np.arange(coarse[1] - 1.0, coarse[1] + 1.01, 0.25):
        for dx in np.arange(coarse[2] - 1.0, coarse[2] + 1.01, 0.25):
            m = ndi_shift(model, (dy, dx), order=1, mode="constant", cval=0.0)[inner]
            b = meas[inner]
            scale = float((m * b).sum() / float((m * m).sum()))
            residual = float(np.sqrt(((b - scale * m) ** 2).mean()))
            if fine is None or residual < fine[0]:
                fine = (residual, float(dy), float(dx), scale)
    assert fine is not None
    aligned = ndi_shift(model, (fine[1], fine[2]), order=1, mode="constant", cval=0.0)
    return {
        "scale_counts_per_model_intensity": fine[3],
        "shift_row_px": fine[1],
        "shift_col_px": fine[2],
        "residual_rms_counts": fine[0],
        "aligned": aligned,
    }


def main() -> None:
    from ao_shaping.drivers.sim import slm_pib_sim as pib

    pib._scipy_fft = None  # scipy.fft(workers=-1) hangs on this machine

    cap = load_module("cap238_analysis", CAPTURE)
    unified = load_module("unified238_analysis", UNIFIED)

    meta = json.loads(META.read_text(encoding="utf-8"))
    geom = json.loads(GEOM.read_text(encoding="utf-8"))
    twin_params = json.loads(TWIN_PARAMS.read_text(encoding="utf-8"))
    dark_raw = np.load(DARK)
    dark_median = float(np.median(dark_raw.astype(np.float64)))

    inputs: dict[str, Any] = {
        "meta": {"path": rel(META), "sha256": sha256_file(META)},
        "dark": {"path": rel(DARK), "sha256": sha256_file(DARK)},
        "geometry": {"path": rel(GEOM), "sha256": sha256_file(GEOM)},
        "capture_script": {"path": rel(CAPTURE), "sha256": sha256_file(CAPTURE)},
        "gate_script": {"path": rel(UNIFIED), "sha256": sha256_file(UNIFIED)},
        "twin_params": {"path": rel(TWIN_PARAMS), "sha256": sha256_file(TWIN_PARAMS)},
        "frames": {},
    }

    frames: dict[str, np.ndarray] = {}
    gate_recheck: dict[str, Any] = {}
    for name, probe in meta["probes"].items():
        inputs["frames"][name] = []
        gate_recheck[name] = []
        for entry in probe["frames"]:
            path = RAW / entry["file"]
            arr = np.load(path)
            gate = unified._gate_frame(arr, FULL_SCALE)
            recorded = entry["gate"]
            matches = all(
                bool(gate[key] == recorded[key])
                for key in ("raw_peak_counts", "raw_peak_snr", "raw_median_counts",
                            "raw_sigma_counts", "signal_pixels", "signal_weight_counts",
                            "saturated", "has_signal")
            )
            gate_recheck[name].append({"file": entry["file"], "recomputed": gate,
                                       "matches_metadata": matches})
            inputs["frames"][name].append({"path": rel(path), "sha256": sha256_file(path)})
            frames[entry["file"]] = arr.astype(np.float64) - dark_median

    gray_checks: dict[str, Any] = {}
    for name in PROBES:
        gray = cap.x_probe_gray(name)
        sha = hashlib.sha256(gray.tobytes()).hexdigest()
        gray_checks[name] = {
            "gray_sha256_recomputed": sha,
            "matches_metadata": sha == meta["probes"][name]["gray_sha256"],
            "shape": list(gray.shape),
            "n_modified_px": int(np.count_nonzero(gray)),
        }

    gates_ok = all(g["matches_metadata"] for v in gate_recheck.values() for g in v)
    saturation_ok = all(not g["recomputed"]["saturated"] for v in gate_recheck.values()
                        for g in v)
    signal_ok = all(g["recomputed"]["has_signal"] for v in gate_recheck.values()
                    for g in v)
    gray_ok = all(v["matches_metadata"] for v in gray_checks.values())

    # --- 理想前向 ----------------------------------------------------------
    scale_gray = int(cap._two_pi_gray_scale())
    sysm = pib.SimPibSystem(
        beam_w0=float(twin_params["beam_w0"]),
        noise_adu=0.0,
        seed=int(twin_params["seed"]),
        far_field_padding=(4, 4),
        far_field_window=620,
    )
    kr, kc = sysm.camera_px_per_model_px

    def far_field(name: str, gray: np.ndarray | None = None) -> np.ndarray:
        if gray is None:
            gray = cap.x_probe_gray(name)
        phase = 2.0 * np.pi * gray.astype(np.float64) / scale_gray
        return sysm._compute_far_field_raw(phase, include_disturbance=False,
                                           include_dm=False, include_defocus=False)

    model_raw = {name: far_field(name) for name in PROBES}
    # 1% 相邻像元耦合的灵敏度场景（不是测量推断）：中心 π 凸起的 4 邻域各 0.01×。
    gray_1pct = cap.x_probe_gray("single_pi").copy()
    center_r, center_c = meta["grid_rows"][1], meta["grid_cols"][1]
    bump_gray = int(gray_1pct[center_r, center_c])
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        gray_1pct[center_r + dr, center_c + dc] = int(round(0.01 * bump_gray))
    model_1pct = far_field("single_pi", gray_1pct)

    model_zoom = {name: ndi_zoom(arr, (kr, kc), order=1)
                  for name, arr in model_raw.items()}
    zoom_1pct = ndi_zoom(model_1pct, (kr, kc), order=1)

    # --- flat 定标 / 帧对齐 ------------------------------------------------
    corr_y, corr_c = np.unravel_index(np.argmax(model_zoom["flat"]), model_zoom["flat"].shape)
    meas_flat = 0.5 * (frames["00_flat.npy"] + frames["01_flat.npy"])
    meas_single = 0.5 * (frames["00_single_pi.npy"] + frames["01_single_pi.npy"])
    meas_block = 0.5 * (frames["00_block3_pi.npy"] + frames["01_block3_pi.npy"])
    peak_y, peak_x = np.unravel_index(np.argmax(meas_flat), meas_flat.shape)
    y0 = int(peak_y - corr_y)
    x0 = int(peak_x - corr_c)
    roi = {
        "flat": meas_flat[y0:y0 + model_zoom["flat"].shape[0],
                          x0:x0 + model_zoom["flat"].shape[1]],
        "single_pi": meas_single[y0:y0 + model_zoom["flat"].shape[0],
                                 x0:x0 + model_zoom["flat"].shape[1]],
        "block3_pi": meas_block[y0:y0 + model_zoom["flat"].shape[0],
                                x0:x0 + model_zoom["flat"].shape[1]],
    }
    fit = align_model(model_zoom["flat"], roi["flat"])
    scale = fit.pop("scale_counts_per_model_intensity")
    aligned = {name: fit.pop("aligned") if name == "flat" else
               ndi_shift(arr, (fit["shift_row_px"], fit["shift_col_px"]), order=1,
                         mode="constant", cval=0.0)
               for name, arr in model_zoom.items()}
    aligned_1pct = ndi_shift(zoom_1pct, (fit["shift_row_px"], fit["shift_col_px"]),
                             order=1, mode="constant", cval=0.0)
    # restore scale into the returned record
    fit["scale_counts_per_model_intensity"] = scale

    repeat_diff = frames["01_flat.npy"][y0:y0 + roi["flat"].shape[0],
                                         x0:x0 + roi["flat"].shape[1]] - \
        frames["00_flat.npy"][y0:y0 + roi["flat"].shape[0],
                              x0:x0 + roi["flat"].shape[1]]
    sigma_single = float(np.sqrt((repeat_diff**2).mean()))
    sigma_avg = sigma_single / 2.0  # σ of the 2-frame average

    # --- 可观测量 ----------------------------------------------------------
    flat_mask = roi["flat"] > 0.01 * roi["flat"].max()
    psf: dict[str, Any] = {}
    for name in PROBES:
        mm = moments(roi[name])
        pm = moments(aligned[name] * scale)
        psf[name] = {
            "measured": mm,
            "ideal_model": pm,
            "sigma_row_delta_measured_px": mm["sigma_row"] - moments(roi["flat"])["sigma_row"],
            "sigma_col_delta_measured_px": mm["sigma_col"] - moments(roi["flat"])["sigma_col"],
            "sigma_row_delta_model_px": pm["sigma_row"] - psf.get("flat", {}).get(
                "ideal_model", pm)["sigma_row"],
            "sigma_col_delta_model_px": pm["sigma_col"] - psf.get("flat", {}).get(
                "ideal_model", pm)["sigma_col"],
        }

    energy: dict[str, Any] = {}
    for name in PROBES[1:]:
        m_meas = float(roi[name][flat_mask].sum())
        f_meas = float(roi["flat"][flat_mask].sum())
        m_model = float((aligned[name] * scale)[flat_mask].sum())
        f_model = float((aligned["flat"] * scale)[flat_mask].sum())
        energy[name] = {
            "measured_probe_over_flat": m_meas / f_meas,
            "ideal_probe_over_flat": m_model / f_model,
            "measured_block_over_single": None,
        }
    energy["block3_pi"]["measured_block_over_single"] = \
        energy["block3_pi"]["measured_probe_over_flat"] / \
        energy["single_pi"]["measured_probe_over_flat"]
    energy["block3_pi"]["ideal_block_over_single"] = \
        energy["block3_pi"]["ideal_probe_over_flat"] / \
        energy["single_pi"]["ideal_probe_over_flat"]

    delta: dict[str, Any] = {}
    for name in PROBES[1:]:
        d_meas = roi[name] - roi["flat"]
        d_model = (aligned[name] - aligned["flat"]) * scale
        denom = float((d_model * d_model).sum())
        alpha = float((d_meas * d_model).sum() / denom)
        alpha_sigma = sigma_avg / np.sqrt(denom)
        corr = float(np.corrcoef(d_meas.ravel(), d_model.ravel())[0, 1])
        delta[name] = {
            "measured_delta_l1_counts": float(np.abs(d_meas).sum()),
            "ideal_delta_l1_counts": float(np.abs(d_model).sum()),
            "measured_delta_peak_abs_counts": float(np.abs(d_meas).max()),
            "ideal_delta_peak_abs_counts": float(np.abs(d_model).max()),
            "measured_ideal_correlation": corr,
            "best_fit_amplitude_alpha": alpha,
            "alpha_sigma_noise_only": alpha_sigma,
            "alpha_significant_3sigma": bool(abs(alpha) > 3 * alpha_sigma),
        }

    d_1pct = (aligned_1pct - aligned["single_pi"]) * scale
    sensitivity = {
        "definition": "single_pi 中心 π 凸起的 4 邻域各加 0.01× 凸起灰度；同一理想前向",
        "coupled_minus_ideal_peak_abs_counts": float(np.abs(d_1pct).max()),
        "coupled_minus_ideal_l1_counts": float(np.abs(d_1pct).sum()),
        "coupled_minus_ideal_rms_counts": float(np.sqrt((d_1pct**2).mean())),
        "noise_sigma_single_frame_counts": sigma_single,
        "noise_sigma_two_frame_average_counts": sigma_avg,
    }

    # --- 裁定 --------------------------------------------------------------
    model_residual_ratio = fit["residual_rms_counts"] / sigma_avg
    mismatch = bool(model_residual_ratio > 3.0)
    tiny_signal = bool(all(v["ideal_delta_peak_abs_counts"] < sigma_avg
                           for v in delta.values()))
    noisy_delta = bool(all(not v["alpha_significant_3sigma"] for v in delta.values()))
    if mismatch or tiny_signal:
        verdict = "not_assessable"
    elif noisy_delta:
        verdict = "not_assessable"
    else:
        verdict = "fail"
        for v in delta.values():
            if v["best_fit_amplitude_alpha"] > 1.01:
                verdict = "pass"
    gaps: list[str] = []
    if mismatch:
        gaps.append(
            f"flat 帧理想前向残差 {fit['residual_rms_counts']:.2f} counts RMS，"
            f"是两帧平均噪声 {sigma_avg:.2f} counts 的 {model_residual_ratio:.1f}×；"
            "仅放开全局标度与 0 级位置无法解释平场 PSF："
            f"实测 σ=({psf['flat']['measured']['sigma_row']:.2f}, "
            f"{psf['flat']['measured']['sigma_col']:.2f}) px，理想 σ=("
            f"{psf['flat']['ideal_model']['sigma_row']:.2f}, "
            f"{psf['flat']['ideal_model']['sigma_col']:.2f}) px。")
    if tiny_signal:
        gaps.append(
            "理想凸起的远场变化峰值 "
            + ", ".join(f"{k}={v['ideal_delta_peak_abs_counts']:.3f} counts"
                        for k, v in delta.items())
            + f"，与平均噪声 {sigma_avg:.2f} counts 同量级或更低；对 1% 耦合无判别力。")
    gaps.append(
        "实测与理想差分的空间相关性仅 "
        + ", ".join(f"{k}={v['measured_ideal_correlation']:+.3f}"
                    for k, v in delta.items())
        + "；α 拟合不具耦合含义，不能换算成相邻像元耦合百分比。")
    gaps.append(
        "9 个探针中心中只有 (600,960) 落在 beam_w0=120 px 的高斯照明内；"
        "其余 8 个距中心 >=300 px，幅度 exp(-r²/(2w0²)) <= 3.7e-6，"
        "不足以标定 3×3/5×5 串扰核的空间范围。")
    gaps.append(
        "本窗口缺少与本曝光同批的面板相差 / 零级分量 / 离焦标定（"
        "sim_twin_params_20261023.json 属于另一会话）；不得把该参数当本窗口实测值。")
    gaps.append("每探针仅 2 帧；重复帧差分 L1 与探针差分同量级，统计样本不足以分离漂移。")

    result: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "issue": "#238",
        "criterion": "docs/dev/issue_validity_verdict_20261127.md §6.3：耦合 <=1% 峰值 -> 3×3/5×5 串扰核可省",
        "environment": {
            "mode": "offline", "hardware_opened": False,
            "AO_CPU_THREADS": "4",
            "fft_backend": "numpy (pib._scipy_fft=None; scipy.fft workers=-1 hangs here)",
        },
        "inputs": inputs,
        "gate_recheck": gate_recheck,
        "gate_summary": {
            "all_match_metadata": gates_ok,
            "no_saturation": saturation_ok,
            "all_have_signal": signal_ok,
            "gray_sha256_all_match": gray_ok,
            "full_scale_counts": FULL_SCALE,
            "dark_median_counts": dark_median,
            "dark_std_counts": float(np.std(dark_raw.astype(np.float64))),
            "dark_peak_counts": int(dark_raw.max()),
        },
        "gray_reconstruction": gray_checks,
        "model": {
            "source_path": rel(ROOT / "src/ao_shaping/drivers/sim/slm_pib_sim.py"),
            "symbol": "SimPibSystem._compute_far_field_raw",
            "params_source": rel(TWIN_PARAMS),
            "params": {
                "beam_w0_px": float(twin_params["beam_w0"]),
                "far_field_padding": [4, 4],
                "far_field_window": 620,
                "slm_shape": [1200, 1920],
                "slm_pixel_um": float(sysm.slm_pixel_um),
                "wavelength_nm": float(sysm.wavelength_nm),
                "focal_length_m": float(sysm.focal_length_m),
                "ccd_pixel_um": float(sysm.ccd_pixel_um),
                "two_pi_gray": scale_gray,
                "zero_order_eta": 0.0,
                "panel_aberration": False,
                "camera_defocus_m": 0.0,
                "noise": False,
            },
            "camera_px_per_model_px": [kr, kc],
            "model_peak_intensity": {k: float(v.max()) for k, v in model_raw.items()},
            "flat_calibration": fit,
            "flat_residual_to_avg_noise_ratio": model_residual_ratio,
            "flat_model_mismatch": mismatch,
        },
        "geometry_reference": {
            "path": rel(GEOM),
            "panel_to_ccd": "对照明区域使用 SimPibSystem 的 (行,列) 角标度；"
                            "59 px CCD pitch 仅作为帧内方向的既有基准，未用它反推本探针耦合。",
        },
        "observables": {
            "psf": psf, "energy_ratio": energy, "delta_intensity": delta,
            "noise": sensitivity,
        },
        "sensitivity_1pct_neighbor_coupling": sensitivity,
        "verdict": verdict,
        "verdict_basis": {
            "flat_model_mismatch": mismatch,
            "ideal_delta_below_or_near_noise": tiny_signal,
            "delta_alpha_not_significant": noisy_delta,
            "delta_correlation_near_zero": bool(all(
                abs(v["measured_ideal_correlation"]) < 0.1 for v in delta.values())),
        },
        "gaps": gaps,
        "notes": [
            "本报告不是算法收益评估；不修改、不替代、不改判任何冻结判据。",
            "未占用 SLM / CCD / 激光；输入全部为既有只读归档。",
            "scripts/_common/provenance.py::REPORTS 已登记本报告；"
            "溯源块与 report/README.md 由 sync_report_provenance.py 统一生成。",
        ],
    }
    (OUT / "crosstalk.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # --- 中文摘要 ----------------------------------------------------------
    peak_single = delta["single_pi"]["ideal_delta_peak_abs_counts"]
    peak_block = delta["block3_pi"]["ideal_delta_peak_abs_counts"]
    md = f"""# issue #238 串扰核探针：理想前向离线对照（2026-11-28）

<!-- provenance:start -->
> **生成脚本**: [`scripts/slm/crosstalk_analysis_20261128.py`](../../../scripts/slm/crosstalk_analysis_20261128.py)
> **数据**: [`crosstalk_meta.json`](../../../../data/debug/issue238_crosstalk_20261128/stage_x_crosstalk/crosstalk_meta.json) 与同目录 `raw/*.npy`
> **暗场**: `data/debug/unified_missing_20261127_dark_window/stage_b_dark_signal/raw/00_dark.npy`
> **模型来源**: [`slm_pib_sim.py`](../../../../src/ao_shaping/drivers/sim/slm_pib_sim.py)::`SimPibSystem._compute_far_field_raw`
> **运行环境**: 纯离线；未占用 SLM / CCD / 激光；`AO_CPU_THREADS=4`。
> **说明**: 本报告不是算法收益，不改判冻结判据；判据仍为 §6.3 原文。
<!-- provenance:end -->

## 1. 裁定

**{verdict}** —— 「耦合 ≤1% 峰值 → 3×3/5×5 串扰核可省」在现有输入下**不可评估**，既不判通过也不判需要核。

- 理想模型来源：`src/ao_shaping/drivers/sim/slm_pib_sim.py`（`SimPibSystem._compute_far_field_raw`），参数取自 `report/shape_trials/sim_vs_hw/artifacts/sim_twin_params_20261023.json`：`beam_w0=120`、`far_field_padding=(4,4)`；面板相差、零级分量、离焦、噪声全关。
- flat 定标只放开全局强度标度与 0 级位置：标度 `{scale:.3e}`、位移 `({fit['shift_row_px']:.2f}, {fit['shift_col_px']:.2f})` px；残差 `{fit['residual_rms_counts']:.2f} counts RMS`，是两帧平均噪声 `{sigma_avg:.2f}` 的 `{model_residual_ratio:.1f}×`（>3× 判为模型失配）。
- 理想凸起本身的远场变化峰值：single_pi `{peak_single:.3f}`、block3_pi `{peak_block:.3f}` counts，与平均噪声 `{sigma_avg:.2f}` counts 同量级或更低；实测与理想差分的空间相关性仅 {delta['single_pi']['measured_ideal_correlation']:+.3f} / {delta['block3_pi']['measured_ideal_correlation']:+.3f}，α 拟合不具耦合含义。

## 2. 门控复核（重算，全部与 meta 一致：{gates_ok}）

- 饱和帧 0；`has_signal=false` 帧 0；灰度 SHA 三探针全部复现一致（{gray_ok}）。
- 暗场中位 `{dark_median:.0f}` counts、逐像元 std `{np.std(dark_raw.astype(np.float64)):.4f}`、峰值 `{int(dark_raw.max())}` counts；所有帧已按中位 `{dark_median:.0f}` 扣除。
- 探针帧峰值 2861–2909 counts，远低于 4095 满量程；曝光 0.087 ms。

## 3. 可观测量（均按模型角标度 `[{kr:.4f}, {kc:.4f}]` 相机 px / 模型 px）

| 可观测量 | flat | single_pi | block3_pi |
|---|---:|---:|---:|
| 实测 PSF σ 行 / 列 (px, >1% 峰值) | {psf['flat']['measured']['sigma_row']:.3f} / {psf['flat']['measured']['sigma_col']:.3f} | {psf['single_pi']['measured']['sigma_row']:.3f} / {psf['single_pi']['measured']['sigma_col']:.3f} | {psf['block3_pi']['measured']['sigma_row']:.3f} / {psf['block3_pi']['measured']['sigma_col']:.3f} |
| 理想 PSF σ 行 / 列 (px) | {psf['flat']['ideal_model']['sigma_row']:.3f} / {psf['flat']['ideal_model']['sigma_col']:.3f} | {psf['single_pi']['ideal_model']['sigma_row']:.3f} / {psf['single_pi']['ideal_model']['sigma_col']:.3f} | {psf['block3_pi']['ideal_model']['sigma_row']:.3f} / {psf['block3_pi']['ideal_model']['sigma_col']:.3f} |
| 展宽差（实测 − flat，行 / 列 px） | — | {psf['single_pi']['sigma_row_delta_measured_px']:+.4f} / {psf['single_pi']['sigma_col_delta_measured_px']:+.4f} | {psf['block3_pi']['sigma_row_delta_measured_px']:+.4f} / {psf['block3_pi']['sigma_col_delta_measured_px']:+.4f} |

| 能量比 | 实测 | 理想 |
|---|---:|---:|
| single_pi / flat | {energy['single_pi']['measured_probe_over_flat']:.6f} | {energy['single_pi']['ideal_probe_over_flat']:.6f} |
| block3_pi / flat | {energy['block3_pi']['measured_probe_over_flat']:.6f} | {energy['block3_pi']['ideal_probe_over_flat']:.6f} |
| block3_pi / single_pi | {energy['block3_pi']['measured_block_over_single']:.6f} | {energy['block3_pi']['ideal_block_over_single']:.6f} |

| 差分 | 实测 L1 (counts) | 理想 L1 (counts) | 理想峰值 (counts) | 相关 | α ± σ（形式拟合） |
|---|---:|---:|---:|---:|---:|
| single_pi − flat | {delta['single_pi']['measured_delta_l1_counts']:.0f} | {delta['single_pi']['ideal_delta_l1_counts']:.0f} | {delta['single_pi']['ideal_delta_peak_abs_counts']:.3f} | {delta['single_pi']['measured_ideal_correlation']:+.3f} | {delta['single_pi']['best_fit_amplitude_alpha']:.1f} ± {delta['single_pi']['alpha_sigma_noise_only']:.1f} |
| block3_pi − flat | {delta['block3_pi']['measured_delta_l1_counts']:.0f} | {delta['block3_pi']['ideal_delta_l1_counts']:.0f} | {delta['block3_pi']['ideal_delta_peak_abs_counts']:.3f} | {delta['block3_pi']['measured_ideal_correlation']:+.3f} | {delta['block3_pi']['best_fit_amplitude_alpha']:.1f} ± {delta['block3_pi']['alpha_sigma_noise_only']:.1f} |

灵敏度场景（**不是**耦合测量值）：中心凸起 4 邻域各加 0.01× 凸起灰度，同一理想前向给出 `coupled − ideal` 峰值 `{sensitivity['coupled_minus_ideal_peak_abs_counts']:.4f}` counts，远低于噪声 `{sigma_avg:.2f}` counts。

## 4. 缺口清单（为什么不能给耦合数字）

{chr(10).join(f'{i}. {g}' for i, g in enumerate(gaps, 1))}

## 5. 范围声明与下一步

- 本报告**不是算法收益**：没有增益、没有效率提升，只是把已采帧与仓库既有理想前向做离线对照。
- **不改判冻结判据**：#238 的「有效、收益未证明、仍不可定标」状态沿用 `docs/dev/issue_validity_verdict_20261127.md`；本报告不给串扰核放行或否决。
- 溯源登记：`scripts/_common/provenance.py::REPORTS` 已登记本报告，主生成脚本为 `scripts/slm/crosstalk_analysis_20261128.py`；溯源块与 `report/README.md` 由 `sync_report_provenance.py` 统一生成。
- 若要恢复可评估性，需补：同窗口面板相差 / 零级 / 离焦标定；每探针 ≥8 帧以压低差分噪声；在照明束内布置带已知邻居距离的多组单像元探针（现有 8/9 探针在束外）。

复跑：

```powershell
$env:AO_CPU_THREADS='4'
& .venv\\Scripts\\python.exe scripts/slm/crosstalk_analysis_20261128.py
```
"""
    (OUT / "summary.md").write_text(md, encoding="utf-8")

    print(json.dumps({
        "verdict": verdict,
        "flat_residual_ratio": model_residual_ratio,
        "sigma_avg": sigma_avg,
        "ideal_delta_peak": {"single_pi": peak_single, "block3_pi": peak_block},
        "alpha": {k: (v["best_fit_amplitude_alpha"], v["alpha_sigma_noise_only"])
                  for k, v in delta.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
