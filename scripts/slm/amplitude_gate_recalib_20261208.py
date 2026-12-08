"""离线：给冻结前向补「幅度门控」层，检验它能否修正台架暴露的零级残留。

台架报告 ``report/shape_trials/bench_forward_calib_20261208`` 已经量出：现有
``PupilGate`` 只把**命令相位**在光瞳外置零，模型幅度仍是覆盖整面板的高斯，
于是模型中心 r<=12 的零级占比在门控后 0.703 -> 0.791，而实测只有 0.324 ->
0.351。本脚本把同一条硬边圆盘（同中心 ``(1050, 712.5)``、同半径）也压到
**照明幅度**上（先高斯、后硬边截断），在 8 组 pilot 上做四口径对照，并对
光瞳半径做敏感性。

全程离线：只读已落盘的 pilot 采集、平场与冻结检查点，不打开 SLM / CCD /
激光，不新增第二套 FFT（幅度门控乘在既有传播前）。

用法::

    .venv\\Scripts\\python.exe scripts/slm/amplitude_gate_recalib_20261208.py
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
import torch
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
    recentre_window,
)
from ao_shaping.tools.slm.transfer.device import resolve_device
from ao_shaping.utils.wavefront.pupil_gate import PupilGate
from slm.analyze_pilot_run_20261128 import (
    load_run,
    measured_frame,
    predict_frame,
)
from slm.forward_recalib_20261208 import (
    AUTHORITATIVE_FWHM_CAM_PX,
    WINDOW_STEP_CAM_PX,
    apply_psf_shift,
    background_subtracted,
    capture_rows,
    fit_shift,
    legacy_amplitude,
    residual_psf_sigma,
    summarise,
)

RUN_DIR = ROOT / "data/debug/slm_transfer/pilot_multishape_20261128_4shapes"
OUT_DIR = ROOT / "data/debug/amplitude_gate_recalib_20261208"
REPORT_DIR = ROOT / "report/shape_trials/amplitude_gate_recalib_20261208"
FIG_DIR = REPORT_DIR / "figures"
REPORT_KEY = "report/shape_trials/amplitude_gate_recalib_20261208/amplitude_gate_recalib_20261208.md"
FLAT_EXPOSURE_FILE = RUN_DIR / "star_flat_light_reads.json"
FLAT_LIGHT_FILE = RUN_DIR / "star_flat_light_read_001.npy"

#: 候选光瞳几何：只由 2026-12-02 复算支撑，今日两次重扫未复现（见台架报告）。
PUPIL_CENTRE_PANEL_PX = (1050.0, 712.5)
MAIN_RADIUS_PANEL_PX = 262.0
RADIUS_SENSITIVITY_PANEL_PX = (240.0, 250.0, 262.0, 270.0)

VARIANT_KEYS = (
    "legacy_raw",
    "legacy_normalized",
    "phase_gate_only",
    "amplitude_gate_only",
    "phase_and_amplitude_gate",
)
GATE_KEYS = ("phase_gate_only", "amplitude_gate_only", "phase_and_amplitude_gate")


def disc_weights(forward: Any, radius_px: float) -> np.ndarray:
    """The measured hard-edged disc on the forward's control grid."""
    return PupilGate(centre_xy_px=PUPIL_CENTRE_PANEL_PX, radius_px=float(radius_px)).grid_mask(
        forward.panel_x, forward.panel_y
    ).detach().cpu().numpy().astype(np.float32)


def forward_with_gates(
    config: dict[str, Any],
    *,
    radius_px: float,
    phase_gate: bool,
    amplitude_gate: bool,
) -> FrozenDefocusForward:
    """Rebuild the frozen forward (``build_forward`` 同口径) with optional gates."""
    raw = json.loads(Path(config["checkpoint"]).read_text(encoding="utf-8"))
    params = FrozenDefocusParameters.from_dicts(
        raw,
        raw["ramp_matrix"],
        grid_size=raw["grid_size"],
        fft_size=raw["fft_size"],
        pixel_samples=raw["pixel_samples"],
    ).effective_parameters()
    xy = np.asarray(_camera_xy(config), dtype=np.float64)
    gate = PupilGate(centre_xy_px=PUPIL_CENTRE_PANEL_PX, radius_px=float(radius_px))
    forward = FrozenDefocusForward(
        params,
        xy,
        device=resolve_device("cpu"),
        pupil_gate=gate if phase_gate else None,
        amplitude_gate=gate if amplitude_gate else None,
    )
    forward.exposure_ms = float(config["fixed_exposure_ms"])
    return forward


def _camera_xy(config: dict[str, Any]) -> np.ndarray:
    """Camera sample coordinates, exactly as ``build_forward`` derives them."""
    xy = recentre_window(
        tuple(config["zero_xy"]),
        half_span_px=float(config.get("window_span", 220.0)),
        step_px=float(config.get("window_step", 2.0)),
    )
    return np.asarray(xy, dtype=np.float64)


def fit_convention(
    forward: FrozenDefocusForward, zero_phase: np.ndarray, flat_measured: np.ndarray
) -> dict[str, Any]:
    """One gain + one residual PSF + one registration shift, fitted on the flat."""
    base = background_subtracted(predict_frame(forward, zero_phase))
    sigma = residual_psf_sigma(base, np.asarray(AUTHORITATIVE_FWHM_CAM_PX) / WINDOW_STEP_CAM_PX)
    psf = apply_psf_shift(base, sigma, np.zeros(2))
    shift = fit_shift(psf, flat_measured)
    flat = apply_psf_shift(base, sigma, shift)
    gain = float(flat_measured.sum() / max(flat.sum(), 1e-9))
    return {
        "gain": gain,
        "sigma_samples": sigma.tolist(),
        "shift_samples": shift.tolist(),
        "base_fwhm_samples": fwhm_of(base),
        "target_fwhm_samples": (float(AUTHORITATIVE_FWHM_CAM_PX[0]) / WINDOW_STEP_CAM_PX,
                                float(AUTHORITATIVE_FWHM_CAM_PX[1]) / WINDOW_STEP_CAM_PX),
    }


def fwhm_of(frame: np.ndarray) -> list[float]:
    """FWHM along x/y through the peak, in window samples (delegated helper)."""
    from slm.forward_recalib_20261208 import fwhm_xy

    return [float(value) for value in fwhm_xy(frame)[:2]]


def summarise_plus(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """``summarise`` plus the zero-order central fraction the bench compares on."""
    base = summarise(rows)
    base["median_model_central_fraction_r12"] = float(
        np.median([row["model_central_fraction_r12"] for row in rows]))
    base["median_measured_central_fraction_r12"] = float(
        np.median([row["measured_central_fraction_r12"] for row in rows]))
    base["mean_model_central_fraction_r12"] = float(
        np.mean([row["model_central_fraction_r12"] for row in rows]))
    return base


def evaluate_variant(
    config: dict[str, Any],
    run: dict[str, Any],
    flat_measured: np.ndarray,
    zero_phase: np.ndarray,
    centre: tuple[float, float],
    *,
    name: str,
    radius_px: float,
    phase_gate: bool,
    amplitude_gate: bool,
) -> dict[str, Any]:
    """Fit the observation convention on the flat, then score all eight captures."""
    forward = forward_with_gates(
        config, radius_px=radius_px, phase_gate=phase_gate, amplitude_gate=amplitude_gate)
    convention = fit_convention(forward, zero_phase, flat_measured)
    weights = disc_weights(forward, radius_px)
    legacy_weights = legacy_amplitude(forward) ** 2
    if name == "legacy_raw":
        gain, sigma, shift = 1.0, np.zeros(2), np.zeros(2)
    else:
        gain, sigma, shift = (convention["gain"],
                              np.asarray(convention["sigma_samples"], dtype=np.float64),
                              np.asarray(convention["shift_samples"], dtype=np.float64))
    rows = capture_rows(forward, run, config, name, gain, sigma, shift,
                        weights, legacy_weights, centre)
    return {
        "convention": {**convention, "applied_gain": float(gain)},
        "summary": summarise_plus(rows),
        "rows": rows,
    }


def write_figure_metrics(path: Path, results: dict[str, dict[str, Any]],
                         sensitivity: dict[str, dict[str, Any]]) -> None:
    """Four-panel metric comparison: central share, EE, CV and radius sensitivity."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
    keys = list(results)
    short = [key.replace("_", "\n") for key in keys]
    measured_central = results["legacy_raw"]["summary"]["median_measured_central_fraction_r12"]
    measured_ee = results["legacy_raw"]["summary"]["median_measured_ee_roi"]
    measured_cv = results["legacy_raw"]["summary"]["median_measured_cv"]

    ax = axes[0, 0]
    values = [results[key]["summary"]["median_model_central_fraction_r12"] for key in keys]
    ax.bar(range(len(keys)), values, color="tab:blue")
    ax.axhline(measured_central, color="tab:red", linestyle="--", linewidth=1.2,
               label=f"measured {measured_central:.3f}")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(short, fontsize=7)
    ax.set_ylabel("model central share r<=12")
    ax.set_title("Zero-order residual at the centre")
    ax.legend(fontsize=8)
    for index, value in enumerate(values):
        ax.text(index, value + 0.015, f"{value:.3f}", ha="center", fontsize=8)

    ax = axes[0, 1]
    values = [results[key]["summary"]["median_model_ee_roi"] for key in keys]
    ax.bar(range(len(keys)), values, color="tab:green")
    ax.axhline(measured_ee, color="tab:red", linestyle="--", linewidth=1.2,
               label=f"measured {measured_ee:.3f}")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(short, fontsize=7)
    ax.set_ylabel("EE_ROI")
    ax.set_title("Energy inside the target ROI")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    values = [results[key]["summary"]["median_model_cv"] for key in keys]
    ax.bar(range(len(keys)), values, color="tab:purple")
    ax.axhline(measured_cv, color="tab:red", linestyle="--", linewidth=1.2,
               label=f"measured {measured_cv:.3f}")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(short, fontsize=7)
    ax.set_ylabel("core CV")
    ax.set_title("Core uniformity")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    radii = sorted({float(value) for value in sensitivity["radius_px"]})
    for key in GATE_KEYS:
        values = [sensitivity[str(int(round(radius)))][key]["summary"][
            "median_model_central_fraction_r12"] for radius in radii]
        ax.plot(radii, values, marker="o", label=key)
    ax.axhline(measured_central, color="tab:red", linestyle="--", linewidth=1.2,
               label="measured")
    ax.set_xlabel("pupil radius (panel px), centre fixed (1050, 712.5)")
    ax.set_ylabel("model central share r<=12")
    ax.set_title("Radius sensitivity (candidate geometry, not calibrated)")
    ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_figure_windows(path: Path, run: dict[str, Any], config: dict[str, Any],
                         centre: tuple[float, float], results: dict[str, dict[str, Any]]) -> None:
    """One capture, four conventions side by side (the shape the gate changes)."""
    entry = next(item for item in run["manifest"]
                 if str(item["label"]).startswith("star"))
    label = str(entry["label"])
    phase = np.asarray(run["captures"][label]["model_phase"], dtype=np.float32)
    measured = background_subtracted(measured_frame(run["captures"][label]))
    images = [("measured", measured)]
    gate_map = {
        "legacy_raw": (False, False),
        "phase_gate_only": (True, False),
        "amplitude_gate_only": (False, True),
        "phase_and_amplitude_gate": (True, True),
    }
    for key, (phase_gate, amplitude_gate) in gate_map.items():
        forward = forward_with_gates(
            config, radius_px=MAIN_RADIUS_PANEL_PX,
            phase_gate=phase_gate, amplitude_gate=amplitude_gate)
        convention = results[key]["convention"]
        model_raw = predict_frame(forward, phase)
        if key == "legacy_raw":
            predicted = model_raw
        else:
            predicted = convention["applied_gain"] * apply_psf_shift(
                background_subtracted(model_raw),
                np.asarray(convention["sigma_samples"]),
                np.asarray(convention["shift_samples"]))
        images.append((key, predicted))

    fig, axes = plt.subplots(1, len(images), figsize=(3.4 * len(images), 3.9))
    vmax = max(float(np.asarray(image).max()) for _, image in images)
    for ax, (name, image) in zip(axes, images, strict=True):
        frame = np.asarray(image, dtype=np.float64)
        ax.imshow(frame, cmap="inferno", vmax=vmax)
        fraction = results.get(name, {}).get("summary", {}).get(
            "median_model_central_fraction_r12") if name in results else None
        title = name if fraction is None else f"{name}\nmedian central {fraction:.3f}"
        ax.set_title(title, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{label}: measured vs four gate conventions (shared display scale)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _fmt(value: Any, places: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{places}f}"


def render_report(evidence: dict[str, Any]) -> str:
    """Chinese report body; the provenance block is filled by the sync script."""
    results = evidence["variants"]
    summary = {key: results[key]["summary"] for key in results}
    sensitivity = evidence["radius_sensitivity"]
    radius_keys = sorted(float(radius) for radius in sensitivity if str(radius).isdigit())
    measured = summary["legacy_raw"]["median_measured_central_fraction_r12"]

    def row(key: str) -> str:
        item = summary[key]
        return ("| {name} | {ee} | {cv} | {peak} | {total} | {pearson} | {order}/{pairs} "
                "| {central} |").format(
            name=key,
            ee=f"{_fmt(item['median_model_ee_roi'])} / {_fmt(item['median_measured_ee_roi'])}",
            cv=f"{_fmt(item['median_model_cv'])} / {_fmt(item['median_measured_cv'])}",
            peak=_fmt(item["median_peak_ratio"]),
            total=_fmt(item["median_total_intensity_ratio"]),
            pearson=_fmt(item["median_window_pearson"]),
            order=item["target_ordering_agreement"],
            pairs=item["target_ordering_pairs"],
            central=_fmt(item["median_model_central_fraction_r12"]),
        )

    table = "\n".join(row(key) for key in VARIANT_KEYS)

    def sensitivity_row(radius: float) -> str:
        block = sensitivity[str(int(round(radius)))]
        cells = [f"{_fmt(block[key]['summary']['median_model_central_fraction_r12'])}"
                 for key in GATE_KEYS]
        ee = f"{_fmt(block['amplitude_gate_only']['summary']['median_model_ee_roi'])}"
        cv = f"{_fmt(block['amplitude_gate_only']['summary']['median_model_cv'])}"
        return f"| {radius:.0f} | " + " | ".join(cells) + f" | {ee} | {cv} |"

    sensitivity_table = "\n".join(sensitivity_row(radius) for radius in radius_keys)

    conventions = "\n".join(
        "| {name} | {gain} | {sigma} | {shift} |".format(
            name=key,
            gain=_fmt(results[key]["convention"]["applied_gain"], 4),
            sigma=str([round(float(value), 3) for value in
                       results[key]["convention"]["sigma_samples"]]),
            shift=str([round(float(value), 2) for value in
                       results[key]["convention"]["shift_samples"]]),
        )
        for key in VARIANT_KEYS)

    legacy_central = summary["legacy_normalized"]["median_model_central_fraction_r12"]
    phase_central = summary["phase_gate_only"]["median_model_central_fraction_r12"]
    amplitude_central = summary["amplitude_gate_only"]["median_model_central_fraction_r12"]
    amplitude_ee = summary["amplitude_gate_only"]["median_model_ee_roi"]
    amplitude_cv = summary["amplitude_gate_only"]["median_model_cv"]
    amplitude_pearson = summary["amplitude_gate_only"]["median_window_pearson"]
    amplitude_order = summary["amplitude_gate_only"]["target_ordering_agreement"]
    legacy_pedestal = summary["legacy_normalized"]["median_model_pedestal_energy_fraction"]
    amplitude_pedestal = summary["amplitude_gate_only"]["median_model_pedestal_energy_fraction"]
    min_central = min(sensitivity[str(int(round(radius)))]["amplitude_gate_only"]["summary"][
        "median_model_central_fraction_r12"] for radius in radius_keys)
    max_central = max(sensitivity[str(int(round(radius)))]["amplitude_gate_only"]["summary"][
        "median_model_central_fraction_r12"] for radius in radius_keys)

    text = f"""# 幅度门控层复核：零级残留不能由「高斯 ∩ 硬边光瞳」解释（2026-12-08）

<!-- provenance:start -->
<!-- provenance:end -->

## 摘要

台架报告的假设是：模型幅度 σ≈425×284 覆盖整面板，光瞳外的光不服从命令、作为
零级台基留在窗口里；若把幅度也压到实测硬边光瞳，中心 r≤12 占比应从模型
0.79 量级下移到实测 0.32 量级。本轮在 `FrozenDefocusForward.predict()` 里补上
**幅度门控**层，用与相位门控完全相同的硬边圆盘（中心 `(1050, 712.5)`、同半径）
截断「高斯幅度 × 可选幅度残差」，不新增第二套 FFT，`amplitude_gate=None` 与旧
行为逐位相同。8 组 pilot 的四口径对照**否定**了这个假设：

- 中心 r≤12 占比：`legacy_normalized` {_fmt(legacy_central)} →
  `phase_gate_only` {_fmt(phase_central)}（**升高**）→ `amplitude_gate_only`
  {_fmt(amplitude_central)}（相对 legacy **也升高 {_fmt(amplitude_central - legacy_central)}**，
  没有下移）；同一扣背景口径实测 {_fmt(measured)}。
- 模型台基能量占比：{_fmt(legacy_pedestal)} → {_fmt(amplitude_pedestal)}（**升高**），
  幅度门控没有消掉台基，反而因硬边截断的衍射旁瓣抬高了它。
- EE_ROI {_fmt(amplitude_ee)}（实测 {_fmt(summary['legacy_raw']['median_measured_ee_roi'])}）
  与核心 CV {_fmt(amplitude_cv)}（实测
  {_fmt(summary['legacy_raw']['median_measured_cv'])}）没被破坏，但整窗 Pearson
  {_fmt(amplitude_pearson)} 低于 legacy 的
  {_fmt(summary['legacy_normalized']['median_window_pearson'])}，28 对排序
  {amplitude_order}/28 也低于相位门控的
  {summary['phase_gate_only']['target_ordering_agreement']}/28。
- `phase_and_amplitude_gate` 与 `amplitude_gate_only` 预测**逐位相等**：幅度在盘外
  已为零，命令相位在那里乘零，相位门控退化为恒等。
- 半径敏感性 R∈240/250/262/270 px 下，幅度门控中心占比只在
  {_fmt(min_central)}–{_fmt(max_central)} 之间单调微升，不存在某个候选半径把它
  拉到「实测 0.32 量级」。

结论：**零级中心占比不是由光瞳外的照明幅度主导**。本轮实现的幅度门控物理上正确
（同一圆盘、同一传播、默认逐位等价），但离线证据表明它不能修正台架报告指出的
零级偏差；单纯幅度截断只搬走更多衍射光，留在中心的相干直流分量并未减少。
无机上性能提升声明；光瞳半径仍是未复核的候选几何。

### 关于 0.32 与本轮 0.62 的口径差别

台架报告的实测 Z12=0.322 是在**原始相机帧**上算的（未扣背景），而本轮沿用
`forward_recalib_20261208` 的统一口径：模型与实测都先 `median` 扣除再 floor-clipped，
所以同一批 8 组 pilot 的实测中心占比是 {_fmt(measured)}。两个数字**不可互换**：
前者把整幅暗电平计入分母，后者只评价扣除背景后的光分布。本轮所有模型/实测比较
都在扣背景口径内完成；引用台架 0.32 时仅作"历史口径"说明，不拿来直接判定本轮
幅度门控的成败。

## 方法与实现

### 幅度门控层

`FrozenDefocusForward.__init__` 新增可选 `amplitude_gate`（与既有 `pupil_gate`
同一 `PupilGate` 类、同一中心/半径），在 `predict()` 的既有层叠中把幅度乘上圆盘：

```
amplitude = gaussian(panel_x, panel_y; centre, width) * panel_mask
            [* exp(amplitude_residual)]          # 既有可选项
            * disc_mask(centre, radius)          # 新增幅度门控
field     = amplitude * exp(i * phase_all)       # 既有唯一一次传播
```

- **幅度模型写清**：先高斯（检查点 σ≈425×284），再（可选）幅度残差，最后硬边
  圆盘截断；盘内保留高斯自己的非均匀包络，**不是**平顶圆盘，也**不是**继续用
  全面板高斯。这和 `forward_recalib_20261208.py` 里把幅度整体换成平顶圆盘的
  `gated_normalized` 是两件不同的事。
- 圆盘在 384×384 控制网格（pitch 5 px）上由 `PupilGate.grid_mask` 按面板像素
  判定，与相位门控复用同一 mask，不做第二套重采样。
- `amplitude_gate=None` 时分支不执行：`predict()` 与旧行为逐位相同（单测
  `test_default_amplitude_gate_is_bit_identical` 用 `array_equal` 锁定）。
- 传播仍只有 `focal_intensity` 一次（单测 `test_gate_is_a_single_fft_layer`
  用计数 monkeypatch 锁定）。

### 对照口径

| 口径 | 相位门控 | 幅度门控 | 评分口径 |
|---|---|---|---|
| `legacy_raw` | 无 | 无 | 检查点原始输出（旧行为） |
| `legacy_normalized` | 无 | 无 | 统一背景/曝光/增益 + 单一残余 PSF |
| `phase_gate_only` | 有 | 无 | 同上（台架报告口径） |
| `amplitude_gate_only` | 无 | 有 | 同上 |
| `phase_and_amplitude_gate` | 有 | 有 | 同上 |

各口径**各自**在平场零相位上拟合一套增益/残余 PSF/全局平移，避免幅度门控改变
平场分布后被旧 PSF 口径掩盖：

| 口径 | 增益 | 残余 PSF σ（窗口样本, x/y） | 全局平移（样本, dx/dy） |
|---|---|---|---|
{conventions}

验证数据固定为 8 组 pilot（4 形状 × seed/final），只作验证、不调参；原始数据
未改动。设备全程离线。

## 结果

### 四口径 6 项指标（中位数，28 对排序）

| 口径 | EE_ROI（模型/实测） | 核心 CV（模型/实测） | 峰值比 | 总强度比 | 整窗 Pearson | 目标排序 | 中心 r≤12 占比（模型） |
|---|---|---|---|---|---|---|---|
{table}

- **主判据（中心占比）**：幅度门控从 {_fmt(legacy_central)} 变为
  {_fmt(amplitude_central)}，**没有下移**；相位门控则从 {_fmt(legacy_central)}
  升到 {_fmt(phase_central)}。
- EE_ROI 与核心 CV 保持在实测量级附近（{_fmt(amplitude_ee)} vs
  {_fmt(summary['legacy_raw']['median_measured_ee_roi'])}；
  {_fmt(amplitude_cv)} vs
  {_fmt(summary['legacy_raw']['median_measured_cv'])}），但整窗 Pearson 与
  排序一致性没有随之改善。
- `legacy_raw` 行保留原始输出作参照；它含背景电平，中心占比
  {_fmt(summary['legacy_raw']['median_model_central_fraction_r12'])} 与其余
  扣背景口径不可直接相比。

### 光瞳半径敏感性（中心固定 (1050, 712.5)）

| R (panel px) | phase_gate_only 中心占比 | amplitude_gate_only 中心占比 | phase_and_amplitude_gate 中心占比 | 幅度门控 EE_ROI | 幅度门控核心 CV |
|---|---|---|---|---|---|
{sensitivity_table}

幅度门控中心占比随半径从 {_fmt(min_central)} 单调升到 {_fmt(max_central)}：
**没有任何一档把它拉低**，因此不能用"挑一个半径"挽救这个假设。四个半径都是
候选几何；R=262 px 只由 2026-12-02 半平面边界复算支撑，2026-12-08 两次复扫
未复现，**不是已标定光瞳**。

### 图

- `figures/fig1_gate_metrics.png`：中心占比 / EE_ROI / 核心 CV 的分口径柱状
  （红线为同口径实测）+ 半径敏感性曲线。
- `figures/fig2_window_example.png`：单个 star 采集的实测与四口径窗口，
  共用显示标尺。

## 讨论：哪一层负责？

1. **幅度层（本轮新增）**：盘外幅度被截断，中心占比却从 {_fmt(legacy_central)}
   微升到 {_fmt(amplitude_central)}，台基能量占比从 {_fmt(legacy_pedestal)}
   升到 {_fmt(amplitude_pedestal)}。物理解释：在 `legacy_normalized` 口径下，
   盘外的高斯幅度仍被命令相位调制，大部分光被搬离中心；把它截掉只是同时移走了
   "被搬走的光"，对中心相干分量几乎无贡献。硬边截断还引入衍射旁瓣，使台基
   占比上升。所以「盘外幅度造成零级」这一条**不成立**。
2. **相位层**：`phase_gate_only` 把盘外命令置零（变成平相位），让那部分光
   **不受调制**，中心占比从 {_fmt(legacy_central)} 升到 {_fmt(phase_central)}。
   这说明零级对盘外**相位**很敏感，但不是通过"光瞳外幅度"这条路。
   一旦幅度盘外已为零，相位门控无光可作用，故
   `phase_and_amplitude_gate` 与 `amplitude_gate_only` 逐位相等。
3. **PSF / 归一化层**：四个口径各自重新拟合增益、残余 PSF σ、全局平移（上表），
   中心占比的差异在口径拟合之后仍然存在，所以不是旧 PSF 口径造成的。
   `phase_and_amplitude_gate` 与 `amplitude_gate_only` 数值完全相等也说明差异
   来自物理层，不是拟合自由度。
4. **口径层**：台架 0.32 与本轮 {_fmt(measured)} 的差别来自是否扣背景，不属于
   物理效应；把它误当成"幅度门控没把 0.79 拉到 0.32"会得出错误结论，本轮用
   同一扣背景口径重做了比较，结论仍是否定的。

**剩余偏差的来源（离线推断）**：中心占比在幅度门控后仍为 {_fmt(amplitude_central)}，
其主导项应是**光瞳内的相干直流**（GS 解在目标区残留的未搬移光）与检查点残余
像差，而不是照明包络；这需要改变相位目标/约束或重新标定检查点，单靠幅度门控
做不到。本轮没有顺手调参去拟合它。

## 结论

**证据分级**：

- *实测确认*：本批 8 组 pilot 与平场记录；同一扣背景口径实测中心 r≤12 占比
  {_fmt(measured)}、EE_ROI {_fmt(summary['legacy_raw']['median_measured_ee_roi'])}、
  核心 CV {_fmt(summary['legacy_raw']['median_measured_cv'])}。
- *沿用既有实测、本轮未独立复核*：光瞳中心 `(1050, 712.5)` 与 R=262 px
  （2026-12-02 复算，今日两次复扫未复现）；权威 PSF
  {AUTHORITATIVE_FWHM_CAM_PX[0]:.0f}×{AUTHORITATIVE_FWHM_CAM_PX[1]:.0f} camera px。
- *离线推断*：幅度门控不能降低中心占比、台基占比反而上升；零级残留不由盘外
  照明幅度主导，而更可能由光瞳内相干直流/残余像差贡献。半径敏感性无挽救档位。

结论一句话：**「高斯 ∩ 硬边光瞳」幅度门控在离线代理上没有把零级中心占比下移
（{_fmt(legacy_central)} → {_fmt(amplitude_central)}，实测同口径 {_fmt(measured)}），
EE/CV 未破坏但 Pearson 与排序未改善；相位门控反而显著升高中心占比。
这是离线物理模型验证，不含机上前向标定，也不声称机上新能。**

## 复现

```bash
.venv\\Scripts\\python.exe scripts/slm/amplitude_gate_recalib_20261208.py
.venv\\Scripts\\python.exe scripts/sync_report_provenance.py
.venv\\Scripts\\python.exe scripts/sync_report_provenance.py --check
.venv\\Scripts\\python.exe -m pytest tests/ao_shaping/algorithm/signal_processing/test_amplitude_gate_forward.py tests/ao_shaping/utils/wavefront/test_pupil_gate.py -q --import-mode=importlib
```

机读证据：`data/debug/amplitude_gate_recalib_20261208/evidence.json`（四口径逐
采集行、半径敏感性、口径参数、输入 SHA-256）。图中数值与表格同源。
"""
    return text


def main() -> int:
    """Run the offline comparison, write evidence, figures and report."""
    torch.set_grad_enabled(False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    run = load_run(RUN_DIR)
    config = run["config"]
    zero_phase = np.zeros((int(json.loads(Path(config["checkpoint"]).read_text(
        encoding="utf-8"))["grid_size"]),) * 2, dtype=np.float32)
    camera_xy = np.asarray(run["captures"]["square_seed"]["camera_xy"])
    flat_reads = json.loads(FLAT_EXPOSURE_FILE.read_text(encoding="utf-8"))
    flat_exposure_ms = float(flat_reads[0]["exposure_ms"])
    exposure_scale = float(config["fixed_exposure_ms"]) / flat_exposure_ms
    flat_measured = background_subtracted(
        exposure_scale * np.load(FLAT_LIGHT_FILE)[
            camera_xy[..., 1].astype(int), camera_xy[..., 0].astype(int)])
    probe = forward_with_gates(config, radius_px=MAIN_RADIUS_PANEL_PX,
                               phase_gate=False, amplitude_gate=False)
    centre = probe.sample_grid_index(float(config["zero_xy"][0]), float(config["zero_xy"][1]))

    gate_specs = {
        "legacy_raw": (False, False),
        "legacy_normalized": (False, False),
        "phase_gate_only": (True, False),
        "amplitude_gate_only": (False, True),
        "phase_and_amplitude_gate": (True, True),
    }
    variants = {}
    for name, (phase_gate, amplitude_gate) in gate_specs.items():
        variants[name] = evaluate_variant(
            config, run, flat_measured, zero_phase, centre, name=name,
            radius_px=MAIN_RADIUS_PANEL_PX, phase_gate=phase_gate,
            amplitude_gate=amplitude_gate)
        logger.info(f"[R={MAIN_RADIUS_PANEL_PX:.0f}] {name}: "
                    f"central={variants[name]['summary']['median_model_central_fraction_r12']:.3f} "
                    f"ee={variants[name]['summary']['median_model_ee_roi']:.3f}")

    sensitivity: dict[str, Any] = {"radius_px": list(RADIUS_SENSITIVITY_PANEL_PX)}
    for radius in RADIUS_SENSITIVITY_PANEL_PX:
        block: dict[str, Any] = {}
        for name in GATE_KEYS:
            phase_gate, amplitude_gate = gate_specs[name]
            block[name] = evaluate_variant(
                config, run, flat_measured, zero_phase, centre, name=name,
                radius_px=radius, phase_gate=phase_gate, amplitude_gate=amplitude_gate)
        sensitivity[str(int(round(radius)))] = block
        logger.info(f"[R={radius:.0f}] amp-only central="
                    f"{block['amplitude_gate_only']['summary']['median_model_central_fraction_r12']:.3f}")

    write_figure_metrics(FIG_DIR / "fig1_gate_metrics.png", variants, sensitivity)
    write_figure_windows(FIG_DIR / "fig2_window_example.png", run, config, centre, variants)

    evidence = {
        "report": REPORT_KEY,
        "inputs": {
            "run_dir": str(RUN_DIR),
            "checkpoint": config["checkpoint"],
            "flat_light": str(FLAT_LIGHT_FILE),
            "flat_exposure_ms": flat_exposure_ms,
            "shaping_exposure_ms": float(config["fixed_exposure_ms"]),
            "exposure_scale": exposure_scale,
        },
        "amplitude_model": ("checkpoint Gaussian (sigma 425x284) -> optional amplitude "
                            "residual -> hard-edged pupil disc truncation"),
        "pupil_candidate": {
            "centre_panel_px": list(PUPIL_CENTRE_PANEL_PX),
            "main_radius_panel_px": MAIN_RADIUS_PANEL_PX,
            "radius_sensitivity_panel_px": list(RADIUS_SENSITIVITY_PANEL_PX),
            "status": "candidate from 2026-12-02 recompute only; not re-measured 2026-12-08",
        },
        "variants": variants,
        "radius_sensitivity": sensitivity,
    }
    (OUT_DIR / "evidence.json").write_text(
        json.dumps(_jsonable(evidence), indent=2, ensure_ascii=False), encoding="utf-8")
    report_text = render_report(evidence)
    (REPORT_DIR / REPORT_KEY.split("/")[-1]).write_text(report_text, encoding="utf-8")
    logger.info(f"wrote {OUT_DIR / 'evidence.json'} and {REPORT_DIR}")
    return 0


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars/arrays into strict-JSON Python values."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


if __name__ == "__main__":
    sys.exit(main())
