"""离线：对历史 pilot 8 帧留出帧做「同相位门控消融」物理保真审计。

在 ``FrozenDefocusForward`` 上直接做四配置消融（``none`` / ``phase_only`` /
``amplitude_only`` / ``both``），共用同一 ``PupilGate``（圆心 (1050, 712.5)，
半径 262 panel px）。每个配置 x 每帧输出两个口径块：

- ``frozen``：**冻结基线口径**（``amplitude_gate_recalib_20261208`` 的拟合观测
  惯例：flat 上拟 gain + 残余 PSF sigma + 配准 shift，再应用到 8 帧）。用于
  与历史冻结基线数值精确核对（``phase_gate_only`` 应复现 Pearson 0.926、
  排序一致性 21/28、EE 0.852/0.790、CV 0.882/0.865、峰值比 1.683、
  总强度比 1.4465）。
- ``native``：**诊断口径**（本审计新增，不改冻结判据）——旧自归一 EE、
  新 E(0) 软件窗 EE、新 E(0) 原生像素 EE 三列并列，CV 逐帧分母 / 平场分母
  双口径，目标 Pearson。

全程离线：只读已落盘的 pilot 采集、平场与冻结检查点，不打开 SLM / CCD /
激光，不获取 ``bench.lock``，不修改冻结实现（``FrozenDefocusForward``、
``PupilGate``、``multishape_objective`` 与既有采集脚本全部只读）。

口径约定（与 ``report/shape_trials/physical_fidelity_audit_20261214`` 一致）：
- 旧 EE 列 = 软件窗采样无权求和 ``sum(model[box])/sum(model)``，``|J|`` 不补，
  可与既有 ``legacy_raw`` 基线直接对比；
- 新 EE 列 = ``sum(box)/E(0)``，E(0) 为本批次平场参考帧（star）全帧原始求和，
  与历史冻结分母 76686202.0 属不同批次，**不可互换**；
- 原生像素 EE = 模型在原生 1x1 px 网格上 ``predict``（441x441），box 用同一
  目标掩膜在原生网格生成，``|J|=1``；
- CV 双口径 = ``std(core)/mean(core)``（逐帧分母）与
  ``std(core)/flat_core_mean_by_shape[shape]``（平场分母，冻结口径）。

用法::

    .venv\\Scripts\\python.exe scripts/slm/phase_gate_ablation_20261217.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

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
from ao_shaping.utils.wavefront.pupil_gate import PupilGate
from slm.analyze_pilot_run_20261128 import (
    load_run,
    measured_frame,
    objective_for,
)
from slm.forward_recalib_20261208 import (
    AUTHORITATIVE_FWHM_CAM_PX,
    WINDOW_STEP_CAM_PX,
    apply_psf_shift,
    background_subtracted,
    fit_shift,
    residual_psf_sigma,
)

RUN_DIR = ROOT / "data/debug/slm_transfer/pilot_multishape_20261128_4shapes"
OUT_DIR = ROOT / "data/debug/phase_gate_ablation_20261217"
REPORT_DIR = ROOT / "report/shape_trials/phase_gate_ablation_20261217"
FLAT_EXPOSURE_FILE = RUN_DIR / "star_flat_light_reads.json"
FLAT_LIGHT_FILE = RUN_DIR / "star_flat_light_read_001.npy"

#: 受照光瞳：圆心与半径（panel px），与既有标定一致（2026-12-02 实测）。
PUPIL_CENTRE_PANEL_PX = (1050.0, 712.5)
PUPIL_RADIUS_PX = 262.0

#: 四配置；``none`` = 两者均 None。
CONFIGS: tuple[str, ...] = ("none", "phase_only", "amplitude_only", "both")

#: 平场参考帧形状名（单参考平场，与冻结分母契约一致）。
FLAT_REFERENCE_SHAPE = "star"

#: 冻结检查点。``config.json::checkpoint`` 里写的是未展开的设备序列占位路径，实测
#: grid_size=240 且 sha256 与 ``config.json::checkpoint_sha256`` 不符；真正的冻结
#: 检查点是下面这个（grid_size=384，sha256 与 config 声明一致）。
CHECKPOINT = RUN_DIR.parent / "20261124_200949/fit/frozen_parameters.json"

#: 冻结口径逐帧字段（与 ``capture_rows`` 输出逐项一致）。
FROZEN_FIELDS: tuple[str, ...] = (
    "model_ee_roi",
    "measured_ee_roi",
    "model_cv",
    "measured_cv",
    "peak_ratio",
    "total_intensity_ratio",
    "window_pearson",
    "model_target_pearson",
    "measured_target_pearson",
)

#: 诊断口径逐帧字段（本审计新增，不改冻结判据）。
NATIVE_FIELDS: tuple[str, ...] = (
    "ee_legacy",
    "ee_e0_window",
    "ee_e0_native",
    "cv_per_frame",
    "cv_flat",
    "pearson",
    "peak_ratio",
    "total_intensity_ratio",
)

#: 诊断口径字段 → 实测对应字段（None 表示比值类无直接实测对应项，
#: 不参与排序一致性 / 胜负计数，仅进 summary）。
NATIVE_MEASURED_PARTNER: dict[str, str | None] = {
    "ee_legacy": "measured_ee_legacy",
    "ee_e0_window": "measured_ee_e0_window",
    "ee_e0_native": "measured_ee_e0_native",
    "cv_per_frame": "measured_cv_per_frame",
    "cv_flat": "measured_cv_flat",
    "pearson": "measured_pearson",
    "peak_ratio": None,
    "total_intensity_ratio": None,
}


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _camera_grids(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """软件窗（221x221，step=2）与原生像素（441x441，step=1）两套采样网格。"""
    centre = tuple(float(v) for v in config["zero_xy"])
    half = float(config.get("window_span", 220.0))
    step = float(config.get("window_step", 2.0))
    window_xy = recentre_window(centre, half_span_px=half, step_px=step)
    # 原生网格覆盖同一物理区域（2*half px 宽，1 px 每像素）。
    x0 = float(np.floor(centre[0] - half))
    y0 = float(np.floor(centre[1] - half))
    n = int(round(2.0 * half + 1.0))
    xs = x0 + np.arange(n, dtype=np.float64)
    ys = y0 + np.arange(n, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    native_xy = np.stack([xx, yy], axis=-1)
    return window_xy, native_xy


def _load_params(config: dict[str, Any]) -> FrozenDefocusParameters:
    """读冻结检查点并校验 sha256 与 config 声明一致。"""
    raw = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    declared = config.get("checkpoint_sha256")
    actual = _sha256(CHECKPOINT)
    if declared and declared != actual:
        raise ValueError(
            f"冻结检查点 sha256 不符: 文件={actual}, config 声明={declared}"
        )
    return FrozenDefocusParameters.from_dicts(
        raw,
        raw["ramp_matrix"],
        grid_size=raw["grid_size"],
        fft_size=raw["fft_size"],
        pixel_samples=raw["pixel_samples"],
    ).effective_parameters()


def _build_forward(
    camera_xy: np.ndarray,
    *,
    gate_pupil: bool,
    gate_amplitude: bool,
    params: FrozenDefocusParameters,
    exposure_ms: float | None,
) -> FrozenDefocusForward:
    """重建冻结前向（``build_forward`` 同口径）并按需施加两个门控。"""
    gate = PupilGate(centre_xy_px=PUPIL_CENTRE_PANEL_PX, radius_px=PUPIL_RADIUS_PX)
    forward = FrozenDefocusForward(
        params,
        camera_xy,
        device=resolve_device("cpu"),
        pupil_gate=gate if gate_pupil else None,
        amplitude_gate=gate if gate_amplitude else None,
    )
    if exposure_ms:
        forward.exposure_ms = float(exposure_ms)
    return forward


def _predict(forward: FrozenDefocusForward, phase: np.ndarray) -> np.ndarray:
    """裸预测（不拟合 gain/PSF/shift）。"""
    import torch

    tensor = torch.as_tensor(np.asarray(phase, dtype=np.float32), device=forward.device)
    with torch.no_grad():
        out = forward.predict(tensor)
    out = out[0] if out.ndim == 3 else out
    return out.detach().cpu().numpy().astype(np.float64)


def _flat_frame(shape: str) -> np.ndarray:
    """读该形状的原始平场帧（raw counts，未归一）。"""
    path = RUN_DIR / f"{shape}_flat_light_read_001.npy"
    return np.asarray(np.load(path), dtype=np.float64)


def _sample_window_bilinear(frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """双线性采样原始平场到软件窗网格（与冻结分母契约一致）。"""
    from scipy.ndimage import map_coordinates

    return map_coordinates(frame, [xy[..., 1], xy[..., 0]], order=1, mode="constant")


def _native_crop(frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """原始帧在原生整数网格上的直切（441x441）。"""
    xs = np.unique(xy[..., 0])
    ys = np.unique(xy[..., 1])
    return frame[int(ys[0]) : int(ys[-1]) + 1, int(xs[0]) : int(xs[-1]) + 1]


def _objectives(
    config: dict[str, Any], window_xy: np.ndarray, native_xy: np.ndarray
) -> dict[str, dict[str, ShapeObjective]]:
    """按形状构建软件窗与原生像素两组目标掩膜。"""
    centre = np.asarray(config["target_xy"], dtype=float)
    side = float(config["side"])
    out: dict[str, dict[str, ShapeObjective]] = {}
    for shape in config["shapes"]:
        win_target = target_at(window_xy, shape, centre, side)
        nat_target = target_at(native_xy, shape, centre, side)
        out[str(shape)] = {
            "window": ShapeObjective(win_target),
            "native": ShapeObjective(nat_target),
        }
    return out


def _flat_core_means(
    config: dict[str, Any],
    objectives: dict[str, dict[str, ShapeObjective]],
    window_xy: np.ndarray,
) -> dict[str, float]:
    """平场核心均值（冻结口径）：单参考平场，双线性采样软件窗，逐形状 core 掩膜均值。"""
    flat = _flat_frame(FLAT_REFERENCE_SHAPE)
    sampled = _sample_window_bilinear(flat, window_xy)
    out: dict[str, float] = {}
    for shape, objs in objectives.items():
        out[str(shape)] = float(sampled[objs["window"].core].mean())
    return out


def _e0() -> float:
    """E(0)：平场参考帧（star）全帧原始求和，与冻结分母契约同构。"""
    return float(_flat_frame(FLAT_REFERENCE_SHAPE).sum())


def _measured_reference(
    measured_win: np.ndarray,
    measured_native: np.ndarray,
    objs: dict[str, dict[str, ShapeObjective]],
    e0: float,
    flat_core_means: dict[str, float],
    shape: str,
) -> dict[str, float]:
    """逐帧实测参考（软件窗 + 原生像素），指标口径与模型列一致。"""
    win = objs[shape]["window"]
    nat = objs[shape]["native"]
    mw = image_metrics(measured_win, win)
    mn = image_metrics(measured_native, nat)
    return {
        "measured_ee_legacy": float(mw["ee_roi"]),
        "measured_ee_native": float(mn["ee_roi"]),
        "measured_ee_e0_window": float(measured_win[win.box].sum() / e0),
        "measured_ee_e0_native": float(measured_native[nat.box].sum() / e0),
        "measured_cv_per_frame": float(mw["cv"]) if mw["cv"] is not None else float("nan"),
        "measured_cv_flat": float(measured_win[win.core].std() / flat_core_means[shape]),
        "measured_pearson": float(mw["target_pearson"])
        if mw["target_pearson"] is not None
        else float("nan"),
        "measured_box_peak": float(measured_win[win.box].max()),
    }


def _native_metrics(
    model_win: np.ndarray,
    model_native: np.ndarray,
    objs: dict[str, dict[str, ShapeObjective]],
    e0: float,
    flat_core_means: dict[str, float],
    measured: dict[str, float],
    shape: str,
) -> dict[str, float]:
    """诊断口径裸预测的逐帧模型指标（无 gain/PSF sigma/shift 拟合）。"""
    win = objs[shape]["window"]
    nat = objs[shape]["native"]
    mw = image_metrics(model_win, win)
    mn = image_metrics(model_native, nat)
    cv_per_frame = float(mw["cv"]) if mw["cv"] is not None else float("nan")
    pearson = float(mw["target_pearson"]) if mw["target_pearson"] is not None else float("nan")
    return {
        "ee_legacy": float(mw["ee_roi"]),
        "ee_e0_window": float(model_win[win.box].sum() / e0),
        "ee_e0_native": float(model_native[nat.box].sum() / e0),
        "ee_native": float(mn["ee_roi"]),
        "cv_per_frame": cv_per_frame,
        "cv_flat": float(model_win[win.core].std() / flat_core_means[shape]),
        "pearson": pearson,
        "peak_ratio": float(model_win[win.box].max() / measured["measured_box_peak"]),
        "total_intensity_ratio": float(model_win.sum() / measured["measured_win_sum"]),
        "area_gap_window_over_native": float(
            model_win.sum() / max(model_native.sum(), 1e-12)
        ),
    }


def _fit_frozen_convention(
    window_forward: FrozenDefocusForward,
    zero_phase: np.ndarray,
    flat_measured: np.ndarray,
) -> dict[str, Any]:
    """冻结口径的拟合观测惯例（``fit_convention`` 同构）。"""
    base = background_subtracted(_predict(window_forward, zero_phase))
    sigma = residual_psf_sigma(
        base, tuple(float(v) for v in np.asarray(AUTHORITATIVE_FWHM_CAM_PX) / WINDOW_STEP_CAM_PX)
    )
    psf = apply_psf_shift(base, sigma, np.zeros(2))
    shift = fit_shift(psf, flat_measured)
    flat = apply_psf_shift(base, sigma, shift)
    gain = float(flat_measured.sum() / max(flat.sum(), 1e-9))
    return {
        "gain": gain,
        "sigma_samples": np.asarray(sigma, dtype=np.float64),
        "shift_samples": np.asarray(shift, dtype=np.float64),
    }


def _frozen_metrics(
    window_forward: FrozenDefocusForward,
    phase: np.ndarray,
    measured: np.ndarray,
    objective: ShapeObjective,
    *,
    use_fitted: bool,
    convention: dict[str, Any] | None,
) -> dict[str, float]:
    """冻结口径逐帧指标：``capture_rows`` 同构（legacy_raw=bare，其余拟合惯例）。"""
    model_raw = _predict(window_forward, phase)
    if use_fitted:
        predicted = float(convention["gain"]) * apply_psf_shift(
            background_subtracted(model_raw),
            convention["sigma_samples"],
            convention["shift_samples"],
        )
    else:
        predicted = np.asarray(model_raw, dtype=np.float64)
    m = image_metrics(predicted, objective)
    mm = image_metrics(measured, objective)
    peak = float(m["target_peak"]) / max(float(mm["target_peak"]), 1e-9)
    total = float(predicted.sum()) / max(float(measured.sum()), 1e-9)
    return {
        "model_ee_roi": float(m["ee_roi"]),
        "measured_ee_roi": float(mm["ee_roi"]),
        "model_cv": float(m["cv"]) if m["cv"] is not None else float("nan"),
        "measured_cv": float(mm["cv"]) if mm["cv"] is not None else float("nan"),
        "peak_ratio": peak,
        "total_intensity_ratio": total,
        "window_pearson": float(np.corrcoef(predicted.ravel(), measured.ravel())[0, 1]),
        "model_target_pearson": float(m["target_pearson"])
        if m["target_pearson"] is not None
        else float("nan"),
        "measured_target_pearson": float(mm["target_pearson"])
        if mm["target_pearson"] is not None
        else float("nan"),
    }


def _zero_phase(params: FrozenDefocusParameters) -> np.ndarray:
    return np.zeros((int(params.grid_size), int(params.grid_size)), dtype=np.float32)


def run_ablation() -> dict[str, Any]:
    """执行四配置 x 8 帧消融，返回完整证据字典。"""
    config = json.loads((RUN_DIR / "config.json").read_text(encoding="utf-8"))
    run = load_run(RUN_DIR)
    window_xy, native_xy = _camera_grids(config)
    objectives = _objectives(config, window_xy, native_xy)
    flat_core_means = _flat_core_means(config, objectives, window_xy)
    e0 = _e0()
    params = _load_params(config)
    exposure_ms = config.get("fixed_exposure_ms")
    zero_phase = _zero_phase(params)

    # 冻结口径的平场参考（软件窗、曝光归一、背景扣除）。
    flat_reads = json.loads(FLAT_EXPOSURE_FILE.read_text(encoding="utf-8"))
    flat_exposure_ms = float(flat_reads[0]["exposure_ms"])
    exposure_scale = float(exposure_ms) / flat_exposure_ms
    flat_measured = background_subtracted(
        exposure_scale * _flat_frame(FLAT_REFERENCE_SHAPE)[
            window_xy[..., 1].astype(int), window_xy[..., 0].astype(int)
        ]
    )

    # 每配置一个软件窗前向 + 冻结口径拟合惯例。
    fitted: dict[str, Any] = {}
    for cfg in CONFIGS:
        gate_pupil = cfg in ("phase_only", "both")
        gate_amplitude = cfg in ("amplitude_only", "both")
        fw = _build_forward(
            window_xy,
            gate_pupil=gate_pupil,
            gate_amplitude=gate_amplitude,
            params=params,
            exposure_ms=exposure_ms,
        )
        convention = _fit_frozen_convention(fw, zero_phase, flat_measured)
        fitted[cfg] = {"forward": fw, "convention": convention}

    frames: list[dict[str, Any]] = []
    for entry in run["manifest"]:
        label = str(entry["label"])
        shape = str(entry["label"].split("_")[0])
        capture = run["captures"][label]
        phase = np.asarray(capture["model_phase"], dtype=np.float32)

        measured_win = measured_frame(capture)
        measured_native = _native_crop(
            np.asarray(capture["raw_frames"], dtype=np.float64).mean(0),
            native_xy,
        )
        measured = _measured_reference(
            measured_win, measured_native, objectives, e0, flat_core_means, shape
        )
        measured["measured_win_sum"] = float(measured_win.sum())
        measured_bgsub = background_subtracted(measured_win)
        objective = objective_for(config, shape)

        frame: dict[str, Any] = {
            "label": label,
            "shape": shape,
            "measured": measured,
            "configs": {},
        }
        for cfg in CONFIGS:
            gate_pupil = cfg in ("phase_only", "both")
            gate_amplitude = cfg in ("amplitude_only", "both")
            fw = _build_forward(
                window_xy,
                gate_pupil=gate_pupil,
                gate_amplitude=gate_amplitude,
                params=params,
                exposure_ms=exposure_ms,
            )
            fn = _build_forward(
                native_xy,
                gate_pupil=gate_pupil,
                gate_amplitude=gate_amplitude,
                params=params,
                exposure_ms=exposure_ms,
            )
            model_win = _predict(fw, phase)
            model_native = _predict(fn, phase)
            frame["configs"][cfg] = {
                "native": _native_metrics(
                    model_win, model_native, objectives, e0, flat_core_means, measured, shape
                ),
                "frozen": _frozen_metrics(
                    fw,
                    phase,
                    measured_bgsub,
                    objective,
                    use_fitted=cfg != "none",
                    convention=fitted[cfg]["convention"],
                ),
            }
        frames.append(frame)

    evidence: dict[str, Any] = {
        "run_dir": str(RUN_DIR.relative_to(ROOT)),
        "out_dir": str(OUT_DIR.relative_to(ROOT)),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": _sha256(CHECKPOINT),
        "config_checkpoint_sha256": config.get("checkpoint_sha256"),
        "checkpoint_note": (
            "config.json::checkpoint 指向未展开的设备序列占位路径，实测 grid_size=240 且 "
            "sha256 与 config 声明不符；本脚本改取与 config 声明 sha256 一致的冻结检查点"
        ),
        "config_grid_size": params.grid_size,
        "device": "cpu",
        "offline": True,
        "gate": {
            "centre_xy_px": list(PUPIL_CENTRE_PANEL_PX),
            "radius_px": PUPIL_RADIUS_PX,
        },
        "configs": list(CONFIGS),
        "exposure_scale": exposure_scale,
        "flat_exposure_ms": flat_exposure_ms,
        "e0": e0,
        "e0_source": f"flat_reference_{FLAT_REFERENCE_SHAPE}",
        "flat_core_mean_by_shape": flat_core_means,
        "frames": frames,
    }
    evidence["summary_native"] = _summarise_native(evidence)
    evidence["summary_frozen"] = _summarise_frozen(evidence)
    evidence["rank_agreement_native"] = _rank_agreement_native(evidence)
    evidence["rank_agreement_frozen"] = _rank_agreement_frozen(evidence)
    evidence["win_counts_native"] = _win_counts_native(evidence)
    evidence["win_counts_frozen"] = _win_counts_frozen(evidence)
    return evidence


def _frames(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    return evidence["frames"]


def _values(
    frames: list[dict[str, Any]], cfg: str, field: str, block: str
) -> list[float]:
    return [float(frame["configs"][cfg][block][field]) for frame in frames]


def _measured_values(frames: list[dict[str, Any]], field: str, block: str) -> list[float]:
    return [float(frame["measured"][f"measured_{field}"]) for frame in frames]


def _summarise_native(evidence: dict[str, Any]) -> dict[str, Any]:
    """诊断口径每配置每指标的 median/mean/min/max 汇总。"""
    frames = _frames(evidence)
    out: dict[str, Any] = {}
    for cfg in CONFIGS:
        out[cfg] = {}
        for field in NATIVE_FIELDS:
            vals = np.asarray(_values(frames, cfg, field, "native"), dtype=np.float64)
            out[cfg][field] = {
                "median": float(np.nanmedian(vals)),
                "mean": float(np.nanmean(vals)),
                "min": float(np.nanmin(vals)),
                "max": float(np.nanmax(vals)),
            }
    return out


def _summarise_frozen(evidence: dict[str, Any]) -> dict[str, Any]:
    """冻结口径每配置的 median 汇总（与 ``summarise`` 同构）。"""
    frames = _frames(evidence)
    out: dict[str, Any] = {}
    for cfg in CONFIGS:
        out[cfg] = {}
        for field in FROZEN_FIELDS:
            vals = np.asarray(_values(frames, cfg, field, "frozen"), dtype=np.float64)
            out[cfg][field] = {
                "median": float(np.nanmedian(vals)),
                "mean": float(np.nanmean(vals)),
                "min": float(np.nanmin(vals)),
                "max": float(np.nanmax(vals)),
            }
        # 目标排序一致性（model vs measured）。
        model = np.asarray(
            _values(frames, cfg, "model_target_pearson", "frozen"), dtype=np.float64
        )
        meas = np.asarray(
            _values(frames, cfg, "measured_target_pearson", "frozen"), dtype=np.float64
        )
        out[cfg]["target_ordering_agreement"] = pair_agreement(model, meas)
        out[cfg]["mean_abs_ee_error"] = float(
            np.mean(
                [
                    abs(
                        float(frame["configs"][cfg]["frozen"]["model_ee_roi"])
                        - float(frame["configs"][cfg]["frozen"]["measured_ee_roi"])
                    )
                    for frame in frames
                ]
            )
        )
    return out


def _rank_agreement_native(evidence: dict[str, Any]) -> dict[str, Any]:
    """诊断口径逐指标两两排序一致性（predicted 序 vs 实测序）。

    比值类指标（``peak_ratio``、``total_intensity_ratio``）无实测对应序列，跳过。
    """
    frames = _frames(evidence)
    out: dict[str, Any] = {}
    for cfg in CONFIGS:
        out[cfg] = {}
        for field in NATIVE_FIELDS:
            partner = NATIVE_MEASURED_PARTNER[field]
            if partner is None:
                continue
            model = np.asarray(_values(frames, cfg, field, "native"), dtype=np.float64)
            meas = np.asarray(_measured_values(frames, field, "native"), dtype=np.float64)
            agree, total = pair_agreement(model, meas)
            out[cfg][field] = {"agree": agree, "total": total}
    return out


def _rank_agreement_frozen(evidence: dict[str, Any]) -> dict[str, Any]:
    """冻结口径逐指标两两排序一致性（model 序 vs measured 序）。

    必须用 ``FROZEN_MEASURED_PARTNER`` 把 model 字段映射到对应 measured 字段；
    比值类指标无实测对应序列，跳过。
    """
    frames = _frames(evidence)
    out: dict[str, Any] = {}
    for cfg in CONFIGS:
        out[cfg] = {}
        for field in FROZEN_FIELDS:
            partner = FROZEN_MEASURED_PARTNER[field]
            if partner is None:
                continue
            model = np.asarray(_values(frames, cfg, field, "frozen"), dtype=np.float64)
            meas = np.asarray(_values(frames, cfg, partner, "frozen"), dtype=np.float64)
            agree, total = pair_agreement(model, meas)
            out[cfg][field] = {"agree": agree, "total": total}
    return out


def _win_counts_native(evidence: dict[str, Any]) -> dict[str, Any]:
    """诊断口径逐帧逐指标：哪个配置的模型值最贴近实测值（记 1 胜）。

    比值类指标无实测对应值，跳过。
    """
    frames = _frames(evidence)
    out: dict[str, dict[str, int]] = {cfg: {f: 0 for f in NATIVE_FIELDS} for cfg in CONFIGS}
    for frame in frames:
        for field in NATIVE_FIELDS:
            partner = NATIVE_MEASURED_PARTNER[field]
            if partner is None:
                continue
            measured = frame["measured"][partner]
            best_cfg = None
            best_dist = float("inf")
            for cfg in CONFIGS:
                val = float(frame["configs"][cfg]["native"][field])
                if not np.isfinite(val) or not np.isfinite(measured):
                    continue
                dist = abs(val - measured)
                if dist < best_dist:
                    best_dist = dist
                    best_cfg = cfg
            if best_cfg is not None:
                out[best_cfg][field] += 1
    return out


#: 冻结口径字段 → 对应实测字段（无对应者为 None，不参与排序一致性与胜负计数）。
#: ``measured_*`` 自身是配置无关的实测列，不与任何配置比较，故亦为 None。
FROZEN_MEASURED_PARTNER: dict[str, str | None] = {
    "model_ee_roi": "measured_ee_roi",
    "measured_ee_roi": None,
    "model_cv": "measured_cv",
    "measured_cv": None,
    "peak_ratio": None,
    "total_intensity_ratio": None,
    "window_pearson": None,
    "model_target_pearson": "measured_target_pearson",
    "measured_target_pearson": None,
}


def _win_counts_frozen(evidence: dict[str, Any]) -> dict[str, Any]:
    """冻结口径逐帧逐指标：哪个配置的模型值最贴近实测值（记 1 胜）。"""
    frames = _frames(evidence)
    out: dict[str, dict[str, int]] = {
        cfg: {f: 0 for f in FROZEN_FIELDS} for cfg in CONFIGS
    }
    for frame in frames:
        for field in FROZEN_FIELDS:
            partner = FROZEN_MEASURED_PARTNER[field]
            if partner is None:
                continue
            # 冻结口径的 measured_* 与配置无关（只依赖 measured + objective），
            # 取任一配置的 measured_* 即可。
            measured = float(frame["configs"]["none"]["frozen"][partner])
            best_cfg = None
            best_dist = float("inf")
            for cfg in CONFIGS:
                val = float(frame["configs"][cfg]["frozen"][field])
                if not np.isfinite(val) or not np.isfinite(measured):
                    continue
                dist = abs(val - measured)
                if dist < best_dist:
                    best_dist = dist
                    best_cfg = cfg
            if best_cfg is not None:
                out[best_cfg][field] += 1
    return out


def pair_agreement(values_a: np.ndarray, values_b: np.ndarray) -> tuple[int, int]:
    """Count sign agreements over all unordered capture pairs."""
    n = len(values_a)
    agreement = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = values_a[i] - values_a[j]
            db = values_b[i] - values_b[j]
            if da == 0 or db == 0 or not (np.isfinite(da) and np.isfinite(db)):
                continue
            total += 1
            if (da > 0) == (db > 0):
                agreement += 1
    return int(agreement), int(total)


def _plot(evidence: dict[str, Any], path: Path) -> None:
    """四面板图：中位 EE / 中位 CV / 中位 Pearson / 排序一致数。"""
    frames = _frames(evidence)
    x = np.arange(len(CONFIGS))
    width = 0.35
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    # (a) 中位 EE：旧自归一 / 新 E0 原生像素
    ax = axes[0]
    ee_legacy = [evidence["summary_native"][cfg]["ee_legacy"]["median"] for cfg in CONFIGS]
    ee_native = [evidence["summary_native"][cfg]["ee_e0_native"]["median"] for cfg in CONFIGS]
    ax.bar(x - width / 2, ee_legacy, width, label="旧 自归一 (window)", color=colors[0])
    ax.bar(x + width / 2, ee_native, width, label="新 E(0) 原生像素", color=colors[1])
    ax.set_xticks(x)
    ax.set_xticklabels(CONFIGS, rotation=20, ha="right")
    ax.set_title("中位 EE")
    ax.set_ylabel("EE")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    # (b) 中位 CV：逐帧分母 / 平场分母
    ax = axes[1]
    cv_per = [evidence["summary_native"][cfg]["cv_per_frame"]["median"] for cfg in CONFIGS]
    cv_flat = [evidence["summary_native"][cfg]["cv_flat"]["median"] for cfg in CONFIGS]
    ax.bar(x - width / 2, cv_per, width, label="逐帧分母", color=colors[0])
    ax.bar(x + width / 2, cv_flat, width, label="平场分母", color=colors[1])
    ax.set_xticks(x)
    ax.set_xticklabels(CONFIGS, rotation=20, ha="right")
    ax.set_title("中位 CV (越低越好)")
    ax.set_ylabel("CV")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    # (c) 中位 Pearson
    ax = axes[2]
    pear = [evidence["summary_native"][cfg]["pearson"]["median"] for cfg in CONFIGS]
    ax.bar(x, pear, width * 1.6, color=colors[0])
    ax.set_xticks(x)
    ax.set_xticklabels(CONFIGS, rotation=20, ha="right")
    ax.set_title("中位 目标 Pearson")
    ax.set_ylabel("Pearson")
    ax.grid(axis="y", alpha=0.3)

    # (d) 排序一致性 (28 对)
    ax = axes[3]
    agree = [evidence["rank_agreement_native"][cfg]["pearson"]["agree"] for cfg in CONFIGS]
    ax.bar(x, agree, width * 1.6, color=colors[3])
    ax.set_xticks(x)
    ax.set_xticklabels(CONFIGS, rotation=20, ha="right")
    ax.set_title("目标 Pearson 两两排序一致 / 28")
    ax.set_ylabel("一致对数")
    ax.set_ylim(0, 29)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    evidence = run_ablation()
    evidence_path = OUT_DIR / "evidence.json"
    evidence_path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _plot(evidence, REPORT_DIR / "figures" / "phase_gate_ablation_20261217.png")
    logger.info("证据写入 {}", evidence_path)
    logger.info("E(0)={:.3f}", evidence["e0"])
    logger.info("flat_core_mean_by_shape={}", evidence["flat_core_mean_by_shape"])
    logger.info("---- 冻结口径 median（核对历史基线）----")
    for cfg in CONFIGS:
        s = evidence["summary_frozen"][cfg]
        logger.info(
            "config={} EE={:.4f}/{:.4f} CV={:.3f}/{:.3f} Pearson={:.3f} "
            "agree={}/{} peak={:.3f} total={:.3f}",
            cfg,
            s["model_ee_roi"]["median"],
            s["measured_ee_roi"]["median"],
            s["model_cv"]["median"],
            s["measured_cv"]["median"],
            s["window_pearson"]["median"],
            s["target_ordering_agreement"][0],
            s["target_ordering_agreement"][1],
            s["peak_ratio"]["median"],
            s["total_intensity_ratio"]["median"],
        )
    logger.info("---- 诊断口径 median ----")
    for cfg in CONFIGS:
        s = evidence["summary_native"][cfg]
        logger.info(
            "config={} EE_legacy={:.4f} EE_e0win={:.3e} EE_nat={:.3e} "
            "CV_per={:.3f} CV_flat={:.3f} Pearson={:.3f} agree={}/28",
            cfg,
            s["ee_legacy"]["median"],
            s["ee_e0_window"]["median"],
            s["ee_e0_native"]["median"],
            s["cv_per_frame"]["median"],
            s["cv_flat"]["median"],
            s["pearson"]["median"],
            evidence["rank_agreement_native"][cfg]["pearson"]["agree"],
        )


if __name__ == "__main__":
    main()
