"""``python -m ao_shaping.tools.slm.calibration.diffraction_efficiency`` 入口。

五个子命令:

``simulate``
    用数字孪生跑完整条链路 (图案 → 远场 → 阶次识别 → 效率 → 拟合),
    用来在没有硬件时验证分析代码, 也用来造回归数据。
``measure``
    硬件采集 (Santec SLM + Daheng CCD)。**前置条件**: 已有的光路标定
    ``.npz`` (由 ``python -m ao_shaping.tools.slm.calibration`` 生成)。
``probe``
    轻量探针: 单/少数灰度深度上测一次 0 级与 ±1 级能量占比, **无需**光路
    标定 ``.npz``、无焦面门禁。用 ``BaseCamera`` 注册表 (``--cam-type`` 支持
    ``daheng`` / ``miicam`` / ``sim`` ...)。结果标注为**粗略/未定标**, 只作
    相对指标。
``analyze``
    对已保存的扫描 CSV 重新拟合 (离线, 不碰硬件)。
``movable-light``
    可搬光实测 (``efficiency_match`` 离轴批) 复算: 读采集目录与登记分析
    JSON, 与 8 项登记值逐项对账, 写结构化报告与图 3 (离线, 不碰硬件)。
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import click
import numpy as np
from loguru import logger

from ao_shaping.tools.slm.calibration.diffraction_efficiency.core import (
    BlazeSpec,
    SweepPoint,
    blaze_gray,
    diagnose,
    evaluate_fwhm_gate,
    fit_phase_response,
    run_sweep,
)
from ao_shaping.utils.cli.params import option, with_params
from ao_shaping.utils.io.cli_helpers import parse_tuple

TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------


@dataclass
class SimulateParams:
    """数字孪生扫描的参数。"""

    out_dir: Annotated[
        Path,
        option("--out-dir", "-o", type=click.Path(file_okay=False, path_type=Path)),
    ] = Path("data/diffraction_efficiency/sim")
    period_px: Annotated[int, option("--period-px")] = 32
    axis: Annotated[str, option("--axis", type=click.Choice(["x", "y"]))] = "x"
    n_steps: Annotated[int, option("--n-steps")] = 21
    mode: Annotated[
        str, option("--mode", type=click.Choice(["gray", "phase"]))
    ] = "gray"
    region: Annotated[int, option("--region")] = 240
    padding: Annotated[int, option("--padding")] = 8
    crop_ccd_px: Annotated[float, option("--crop-ccd-px")] = 1400.0
    pupil_radius_px: Annotated[int, option("--pupil-radius-px")] = 480
    kx: Annotated[float, option("--kx")] = 7546.4
    ky: Annotated[float, option("--ky")] = 7495.9
    rotation_deg: Annotated[float, option("--rotation-deg")] = 0.12
    panel_x_to_row: Annotated[bool, option("--panel-x-to-row/--panel-x-to-col")] = True
    depth_max_rad: Annotated[float, option("--depth-max-rad")] = TWO_PI
    gamma: Annotated[float, option("--gamma")] = 1.0
    defocus_coeff: Annotated[float, option("--defocus-coeff")] = 0.0
    peak_adu: Annotated[float, option("--peak-adu")] = 18000.0
    read_noise_adu: Annotated[float, option("--read-noise-adu")] = 25.0
    seed: Annotated[int, option("--seed")] = 0
    reference_fwhm_px: Annotated[
        float | None, option("--reference-fwhm-px", type=float)
    ] = None
    fwhm_gate_ratio: Annotated[float, option("--fwhm-gate-ratio")] = 3.0


@click.command()
@with_params(SimulateParams, kw_name="params")
def simulate(params: SimulateParams) -> None:
    """用数字孪生跑一遍完整测量链路。"""
    from ao_shaping.tools.slm.calibration.diffraction_efficiency.artifacts import (
        plot_efficiency,
        write_measurements_csv,
        write_summary_json,
    )
    from ao_shaping.tools.slm.calibration.diffraction_efficiency.simulate import (
        SimConfig,
        SimulatedBench,
    )

    config = SimConfig(
        region=int(params.region),
        padding=int(params.padding),
        crop_ccd_px=float(params.crop_ccd_px),
        pupil_radius_px=int(params.pupil_radius_px),
        kx=float(params.kx),
        ky=float(params.ky),
        rotation_deg=float(params.rotation_deg),
        panel_x_to_row=bool(params.panel_x_to_row),
        depth_max_rad=float(params.depth_max_rad),
        gamma=float(params.gamma),
        defocus_coeff=float(params.defocus_coeff),
        peak_adu=float(params.peak_adu),
        read_noise_adu=float(params.read_noise_adu),
        seed=int(params.seed),
    )
    bench = SimulatedBench(config)
    gray_levels = int(config.gray_levels)
    if params.mode == "gray":
        commands = np.linspace(0.0, float(gray_levels), int(params.n_steps))
        command_max = float(gray_levels)
    else:
        commands = np.linspace(0.0, TWO_PI, int(params.n_steps))
        command_max = TWO_PI

    def pattern_for(command: float) -> np.ndarray:
        depth = (
            TWO_PI * command / gray_levels if params.mode == "gray" else float(command)
        )
        spec = BlazeSpec(
            period_px=int(params.period_px),
            axis=str(params.axis),
            depth_rad=float(depth),
            pupil_center=(0, 0),
            pupil_radius=0,
        )
        return blaze_gray(spec, bench.panel_shape, gray_levels)

    frame_center = (bench.frame_shape[0] / 2.0, bench.frame_shape[1] / 2.0)
    separation = (config.kx if params.axis == "x" else config.ky) / float(
        params.period_px
    )

    def on_point(index: int, total: int, point: SweepPoint) -> None:
        logger.info(
            "[{}/{}] 命令={:.4g} η±1={:.4f} 间距={}",
            index,
            total,
            point.command,
            point.eta_plus_total if point.eta_plus_total is not None else float("nan"),
            point.separation_px,
        )

    # 仿真后端不需要真的"下发", 但 display/capture 必须共用同一份灰度 ——
    # core.run_sweep 的协议是 pattern_for → display → capture。
    issued: list[np.ndarray] = [np.zeros((1, 1), dtype=np.uint16)]

    def display(gray: np.ndarray) -> None:
        issued[0] = gray

    def capture() -> np.ndarray:
        return bench.capture(issued[0])

    points = run_sweep(
        pattern_for,
        display,
        capture,
        commands,
        expected_center=frame_center,
        predicted_separation_px=separation,
        on_point=on_point,
    )
    # 光斑宽度门禁: 相对在焦参照值 (默认取平相位那一点) 的倍数
    gate = evaluate_fwhm_gate(
        points,
        reference_fwhm_px=params.reference_fwhm_px,
        gate_ratio=float(params.fwhm_gate_ratio),
    )
    logger.info(
        "光斑宽度门禁: 参照 FWHM={:.1f}px 门限={:.1f}px ({}×) 越限 {}/{} 个点",
        gate.reference_fwhm_px,
        gate.limit_px,
        gate.gate_ratio,
        len(gate.violations),
        gate.evaluated_points,
    )

    try:
        fit = fit_phase_response(
            [p.command for p in points],
            [
                p.eta_plus_total if p.eta_plus_total is not None else float("nan")
                for p in points
            ],
            command_max=command_max,
            period_px=int(params.period_px),
            gate=gate,
        )
    except ValueError as exc:
        raise click.ClickException(f"拟合失败: {exc}") from exc
    diagnosis = diagnose(
        points,
        fit,
        full_scale=config.full_scale,
        gate=gate,
    )
    summary = {
        "mode": "simulate",
        "truth": {
            "depth_max_rad": config.depth_max_rad,
            "gamma": config.gamma,
        },
        "fit": {
            "depth_max_rad": fit.depth_max_rad,
            "depth_max_pi": fit.depth_max_pi,
            "gamma": fit.gamma,
            "leakage": fit.leakage,
            "residual_rms": fit.residual_rms,
        },
        "diagnosis": diagnosis,
    }
    out_dir = Path(params.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_measurements_csv(out_dir / "measurements.csv", points, fit)
    json_path = write_summary_json(out_dir / "summary.json", summary)
    png_path = plot_efficiency(out_dir / "efficiency.png", points, fit)
    logger.info("产物: {} / {} / {}", csv_path, json_path, png_path)
    for note in diagnosis["notes"]:
        logger.info("诊断: {}", note)
    logger.info(
        "拟合: Δφ_max={:.3f}π (真值 {:.3f}π), γ={:.3f} (真值 {:.3f})",
        fit.depth_max_pi,
        config.depth_max_rad / math.pi,
        fit.gamma,
        config.gamma,
    )


# ---------------------------------------------------------------------------
# measure
# ---------------------------------------------------------------------------


@dataclass
class MeasureParams:
    """硬件采集的参数。"""

    calibration: Annotated[
        Path,
        option(
            "--calibration",
            "-c",
            type=click.Path(dir_okay=False, path_type=Path),
        ),
    ] = Path("data/slm_geometry_calib.npz")
    out_dir: Annotated[
        Path,
        option("--out-dir", "-o", type=click.Path(file_okay=False, path_type=Path)),
    ] = Path("data/diffraction_efficiency/hw")
    slm_number: Annotated[int, option("--slm-number")] = 1
    slm_wavelength: Annotated[int, option("--slm-wavelength")] = 1064
    cam_type: Annotated[
        str, option("--cam-type", type=click.Choice(["daheng", "miicam", "sim"]))
    ] = "daheng"
    cam_id: Annotated[int, option("--cam-id")] = 0
    exposure_ms: Annotated[float, option("--exposure-ms")] = 0.4
    period_px: Annotated[int, option("--period-px")] = 16
    axis: Annotated[str, option("--axis", type=click.Choice(["x", "y"]))] = "x"
    mode: Annotated[
        str, option("--mode", type=click.Choice(["gray", "phase"]))
    ] = "gray"
    n_steps: Annotated[int, option("--n-steps")] = 21
    frames: Annotated[int, option("--frames")] = 4
    discard: Annotated[int, option("--discard")] = 3
    settle_s: Annotated[float, option("--settle-s")] = 0.4
    pupil_center: Annotated[
        tuple[float, float],
        # ⚠️ 必须显式 ``type=str``: ``option()`` 在有 callback 时**跳过**类型推断,
        # 于是 click 自己按注解推 —— ``tuple[...]`` 会被推成 FLOAT, 然后拿默认值
        # ``(960.0, 600.0)`` 去做 ``float(tuple)``, 命令在解析参数阶段就 TypeError。
        option("--pupil-center", type=str, callback=parse_tuple),
    ] = (960.0, 600.0)
    pupil_radius: Annotated[int, option("--pupil-radius")] = 480
    defocus_focal_mm: Annotated[float, option("--defocus-focal-mm")] = float("inf")
    reference_fwhm_px: Annotated[
        float | None, option("--reference-fwhm-px", type=float)
    ] = None
    fwhm_gate_ratio: Annotated[float, option("--fwhm-gate-ratio")] = 3.0
    save_frames: Annotated[bool, option("--save-frames/--no-save-frames")] = False
    strict_geometry: Annotated[
        bool, option("--strict-geometry/--no-strict-geometry")
    ] = True
    focus_gate: Annotated[
        bool, option("--focus-gate/--no-focus-gate")
    ] = True
    focus_fwhm_max_px: Annotated[
        float | None, option("--focus-fwhm-max-px", type=float)
    ] = None
    focus_diopter_range: Annotated[
        float, option("--focus-diopter-range")
    ] = 6.0
    focus_points: Annotated[int, option("--focus-points")] = 25
    focus_refine: Annotated[int, option("--focus-refine")] = 7
    focus_auto_defocus: Annotated[
        bool, option("--focus-auto-defocus/--no-focus-auto-defocus")
    ] = True
    focus_only: Annotated[bool, option("--focus-only/--no-focus-only")] = False
    command_min_gray: Annotated[
        int | None, option("--gray-min", type=int)
    ] = None
    command_max_gray: Annotated[
        int | None, option("--gray-max", type=int)
    ] = None


@click.command()
@with_params(MeasureParams, kw_name="params")
def measure(params: MeasureParams) -> None:
    """在硬件上采集并拟合 (需要先有光路标定)。

    默认**先做焦面判定再测量**: 扫描前上下扫 1/f 找到最佳离焦补偿, 判最佳点的
    零级 FWHM; 不合格即以非零退出码拒绝, 只留下 ``focus_sweep.csv/png`` 两份
    诊断产物, **不写任何测量数据**。``--focus-only`` 可以只做这一步。
    """
    from ao_shaping.tools.slm.calibration.diffraction_efficiency.artifacts import (
        plot_efficiency,
        write_measurements_csv,
        write_summary_json,
    )
    from ao_shaping.tools.slm.calibration.diffraction_efficiency.measure import (
        FocusRefusedError,
        MeasurementConfig,
        run_measurement,
    )

    config = MeasurementConfig(
        calibration_path=Path(params.calibration),
        out_dir=Path(params.out_dir),
        slm_number=int(params.slm_number),
        slm_wavelength=int(params.slm_wavelength),
        cam_type=str(params.cam_type),
        cam_id=int(params.cam_id),
        exposure_ms=float(params.exposure_ms),
        period_px=int(params.period_px),
        axis=str(params.axis),
        mode=str(params.mode),
        n_steps=int(params.n_steps),
        frames=int(params.frames),
        discard=int(params.discard),
        settle_s=float(params.settle_s),
        pupil_center=(int(params.pupil_center[0]), int(params.pupil_center[1])),
        pupil_radius=int(params.pupil_radius),
        defocus_focal_mm=float(params.defocus_focal_mm),
        reference_fwhm_px=params.reference_fwhm_px,
        fwhm_gate_ratio=float(params.fwhm_gate_ratio),
        save_frames=bool(params.save_frames),
        strict_geometry=bool(params.strict_geometry),
        focus_gate=bool(params.focus_gate),
        focus_fwhm_max_px=params.focus_fwhm_max_px,
        focus_diopter_range=float(params.focus_diopter_range),
        focus_points=int(params.focus_points),
        focus_refine=int(params.focus_refine),
        focus_auto_defocus=bool(params.focus_auto_defocus),
        focus_only=bool(params.focus_only),
        command_min_gray=params.command_min_gray,
        command_max_gray=params.command_max_gray,
    )
    try:
        result = run_measurement(config)
    except FocusRefusedError as exc:
        # 刻意不写任何测量产物: 离焦的扫描看着正常, 却会把相位深度抬高
        # 约 11%, 宁可空跑一轮也不要留下会被后人引用的错数据。
        raise click.ClickException(str(exc)) from exc

    out_dir = Path(params.out_dir)
    if params.focus_only:
        logger.info(
            "焦面判定结果: {}",
            json.dumps(result.meta.get("focus_gate", {}), ensure_ascii=False, default=str),
        )
        logger.info(
            "--focus-only: 只写了 {} / {}, 未做效率扫描",
            out_dir / "focus_sweep.csv",
            out_dir / "focus_sweep.png",
        )
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_measurements_csv(
        out_dir / "measurements.csv", result.points, result.fit
    )
    json_path = write_summary_json(
        out_dir / "summary.json", {"meta": result.meta, "diagnosis": result.diagnosis}
    )
    png_path = plot_efficiency(out_dir / "efficiency.png", result.points, result.fit)
    logger.info("产物: {} / {} / {}", csv_path, json_path, png_path)
    for note in result.diagnosis.get("notes", []):
        logger.info("诊断: {}", note)


# ---------------------------------------------------------------------------
# probe —— 轻量衍射效率探针 (无需几何标定 .npz, 无焦面门禁)
# ---------------------------------------------------------------------------


@dataclass
class ProbeParams:
    """单个灰度深度的轻量探针参数。"""

    out_dir: Annotated[
        Path,
        option("--out-dir", "-o", type=click.Path(file_okay=False, path_type=Path)),
    ] = Path("data/diffraction_efficiency/probe")
    slm_number: Annotated[int, option("--slm-number")] = 1
    slm_wavelength: Annotated[int, option("--slm-wavelength")] = 1064
    cam_type: Annotated[
        str, option("--cam-type", type=click.Choice(["daheng", "miicam", "sim"]))
    ] = "daheng"
    cam_id: Annotated[int, option("--cam-id")] = 0
    exposure_ms: Annotated[float, option("--exposure-ms")] = 5.0
    gray_depth: Annotated[int, option("--gray-depth")] = 0
    period_px: Annotated[int, option("--period-px")] = 32
    axis: Annotated[str, option("--axis", type=click.Choice(["x", "y"]))] = "x"
    separation_px: Annotated[
        float,
        option(
            "--separation-px",
            help="已标定的 ±1 级间距 (相机像素); 0=用周期估算 (本台误差可达 6 倍)",
        ),
    ] = 0.0
    lobe_axis: Annotated[
        str,
        option(
            "--lobe-axis",
            type=click.Choice(["auto", "x", "y"]),
            help="±1 级在相机上的位移方向; auto=与 --axis 相同 (SLM 转 90° 时须显式给)",
        ),
    ] = "auto"
    frames: Annotated[int, option("--frames")] = 3
    settle_s: Annotated[float, option("--settle-s")] = 0.25
    save_frames: Annotated[bool, option("--save-frames/--no-save-frames")] = False
    auto_exposure: Annotated[
        bool,
        option(
            "--auto-exposure/--no-auto-exposure",
            help="开拍前用平场帧把曝光拉进满量程 25%–80% (默认开); 关掉则沿用 --exposure-ms",
        ),
    ] = True
    peak_target: Annotated[
        float,
        option(
            "--peak-target",
            help="曝光阶梯的目标峰值占满量程比例 (默认 0.45)",
        ),
    ] = 0.45
    subtract_dark: Annotated[
        bool, option("--subtract-dark/--no-subtract-dark")
    ] = True


@click.command()
@with_params(ProbeParams, kw_name="params")
def probe(params: ProbeParams) -> None:
    """轻量衍射效率探针: 单个灰度深度, 不需要光路标定 .npz, 无焦面门禁。

    2f 光路的零级以帧内 ``argmax`` 定位; 没有几何标定时 ±1 级落点只能靠
    光栅周期估算, 结果标注为**粗略/未定标**, 仅作相对指标。

    开拍前会先用平场帧把曝光拉进满量程 25%–80% (``--auto-exposure``, 默认开),
    平场与闪耀两帧共用这个曝光。结果仍过质量门禁: 有像素顶到满量程或平场峰值
    跑出接受带时, 命令以非零退出码失败 —— 这种帧算出的级次占比不可引用。
    """
    from ao_shaping.tools.slm.calibration.diffraction_efficiency.probe import (
        ProbeConfig,
        probe_diffraction_efficiency,
    )

    config = ProbeConfig(
        out_dir=Path(params.out_dir),
        slm_number=int(params.slm_number),
        slm_wavelength=int(params.slm_wavelength),
        cam_type=str(params.cam_type),
        cam_id=int(params.cam_id),
        exposure_ms=float(params.exposure_ms),
        gray_depth=int(params.gray_depth),
        period_px=int(params.period_px),
        axis=str(params.axis),
        separation_px=float(params.separation_px),
        lobe_axis="" if str(params.lobe_axis) == "auto" else str(params.lobe_axis),
        frames=int(params.frames),
        settle_s=float(params.settle_s),
        save_frames=bool(params.save_frames),
        subtract_dark=bool(params.subtract_dark),
        auto_exposure=bool(params.auto_exposure),
        peak_target=float(params.peak_target),
    )
    result = probe_diffraction_efficiency(config)
    logger.info("探针产物: {}", result["artifacts"])
    if not result.get("quality", {}).get("qualified", True):
        # 产物已落盘 (帧仍可在离线复核), 但不许把这张表当正式效率数字用。
        raise click.ClickException(
            "探针结果未通过曝光质量门禁, 不可作为正式效率数据引用: "
            + "; ".join(result["quality"].get("problems", []))
            + f"\n详见 {result['artifacts'].get('summary_json')}"
        )


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------


@dataclass
class AnalyzeParams:
    """离线重新拟合的参数。"""

    csv_path: Annotated[
        Path,
        option("--csv", type=click.Path(dir_okay=False, path_type=Path)),
    ] = Path("data/diffraction_efficiency/hw/measurements.csv")
    out_dir: Annotated[
        Path,
        option("--out-dir", "-o", type=click.Path(file_okay=False, path_type=Path)),
    ] = Path("data/diffraction_efficiency/analysis")
    command_max: Annotated[float, option("--command-max")] = 1023.0
    period_px: Annotated[int, option("--period-px")] = 16
    reference_fwhm_px: Annotated[
        float | None, option("--reference-fwhm-px", type=float)
    ] = None
    fwhm_gate_ratio: Annotated[float, option("--fwhm-gate-ratio")] = 3.0


@click.command()
@with_params(AnalyzeParams, kw_name="params")
def analyze(params: AnalyzeParams) -> None:
    """对已保存的扫描 CSV 重新拟合。"""
    from ao_shaping.tools.slm.calibration.diffraction_efficiency.artifacts import (
        plot_efficiency,
        write_measurements_csv,
        write_summary_json,
    )

    points = _read_points(Path(params.csv_path))
    gate = evaluate_fwhm_gate(
        points,
        reference_fwhm_px=params.reference_fwhm_px,
        gate_ratio=float(params.fwhm_gate_ratio),
    )
    logger.info(
        "光斑宽度门禁: 参照 FWHM={:.1f}px 门限={:.1f}px ({}×) 越限 {}/{} 个点",
        gate.reference_fwhm_px,
        gate.limit_px,
        gate.gate_ratio,
        len(gate.violations),
        gate.evaluated_points,
    )
    try:
        fit = fit_phase_response(
            [p.command for p in points],
            [
                p.eta_plus_total if p.eta_plus_total is not None else float("nan")
                for p in points
            ],
            command_max=float(params.command_max),
            period_px=int(params.period_px),
            gate=gate,
        )
    except ValueError as exc:
        raise click.ClickException(f"拟合失败: {exc}") from exc
    diagnosis = diagnose(points, fit, gate=gate)
    out_dir = Path(params.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_measurements_csv(out_dir / "measurements.csv", points, fit)
    json_path = write_summary_json(
        out_dir / "summary.json",
        {
            "mode": "analyze",
            "source_csv": str(params.csv_path),
            "fit": {
                "depth_max_rad": fit.depth_max_rad,
                "depth_max_pi": fit.depth_max_pi,
                "gamma": fit.gamma,
                "leakage": fit.leakage,
                "residual_rms": fit.residual_rms,
            },
            "diagnosis": diagnosis,
        },
    )
    png_path = plot_efficiency(out_dir / "efficiency.png", points, fit)
    logger.info("产物: {} / {} / {}", csv_path, json_path, png_path)
    for note in diagnosis["notes"]:
        logger.info("诊断: {}", note)


# ---------------------------------------------------------------------------
# movable-light
# ---------------------------------------------------------------------------


@dataclass
class MovableLightParams:
    """可搬光（``efficiency_match`` 离轴批）复算参数。"""

    capture: Annotated[
        Path, option("--capture", type=click.Path(file_okay=False, path_type=Path))
    ] = Path("data/debug/efficiency_match/offaxis_20261128_capture_P32")
    analysis: Annotated[
        Path, option("--analysis", type=click.Path(dir_okay=False, path_type=Path))
    ] = Path(
        "data/debug/efficiency_match/offaxis_20261128_analysis_P32/analysis_offaxis.json"
    )
    out_dir: Annotated[
        Path, option("--out-dir", "-o", type=click.Path(file_okay=False, path_type=Path))
    ] = Path("data/diffraction_efficiency/movable_light")
    figure_out: Annotated[
        Path | None, option("--figure-out", type=click.Path(dir_okay=False, path_type=Path))
    ] = None
    no_figure: Annotated[bool, option("--no-figure", is_flag=True)] = False


@click.command()
@with_params(MovableLightParams, kw_name="params")
def movable_light(params: MovableLightParams) -> None:
    """可搬光实测复算：读采集目录 + 登记分析 JSON，写结构化报告与图 3。

    8 项聚合量（F0 / G0 / S0 / S / 每轮 F0 / 每轮 G1）逐项与
    ``analysis_offaxis.json`` 的登记值比对（相对容差 1e-6）；任一项不符即打印差异并以退出码 1
    结束，**不写图**（JSON 仍写，便于诊断）。
    """
    from ao_shaping.tools.slm.calibration.diffraction_efficiency.movable_light import (
        MovableLightError,
        analyze_movable_light,
        write_report_json,
    )

    try:
        report = analyze_movable_light(Path(params.capture), Path(params.analysis))
    except MovableLightError as exc:
        raise click.ClickException(str(exc)) from exc

    out_dir = Path(params.out_dir)
    json_path = write_report_json(report, out_dir / "movable_light.json")

    print(f"逐项复核（与 {Path(params.analysis).name} 登记值比对，相对容差 1e-6）")
    for check in report.checks:
        print(
            f"  {'ok  ' if check.ok else 'FAIL'} {check.name:<14} "
            f"重算={check.recomputed:>14.4f} 登记={check.registered:>14.4f}"
        )
    failures = sum(1 for check in report.checks if not check.ok)
    if failures:
        print(f"\n{failures} 项不符：不出图，退出码 1（诊断用 JSON: {json_path}）")
        raise SystemExit(1)
    print(f"  {len(report.checks)} 项全部 ok\n")

    print("聚合量（图上标签写的就是这些）")
    print(
        f"  F0={report.f0:,.2f}  G0={report.g0:,.2f}  R={report.moved:,.2f}  "
        f"R/F0={report.r_over_f0:.4f}"
    )
    print(
        f"  S0={report.s0:,.2f}  S={report.s:,.2f}  dS={report.delta_s:,.2f}  "
        f"dS/F0={report.ds_over_f0:.4f}"
    )
    print(
        f"  M0={report.m0:,.2f}  M0/F0={report.m0_over_f0:.4f}  "
        f"R/M0={report.r_over_m0:.4f}  dS/M0={report.ds_over_m0:.4f}"
    )
    overlap = report.overlap
    print(
        f"  窗口交叠：圆心距 {overlap.sep_px_min:.2f}–{overlap.sep_px_max:.2f} px"
        f"（< r0+r1={overlap.r0_plus_r1_px:.0f} px）；干净 +1 窗上限 "
        f"{overlap.m0_clean_upper_bound:,.2f}（{overlap.m0_clean_over_f0:.2%} × F0）；"
        f"R/干净上限={overlap.r_over_m0_clean:.2%}"
        f"{'（>100% ⇒ 该闪耀不是可搬光上界）' if not overlap.movable_light_upper_bound_valid else ''}"
    )
    print(f"写出 {json_path}")

    if params.no_figure:
        return
    from ao_shaping.tools.slm.calibration.diffraction_efficiency.movable_light_figures import (
        render_annotated_figure,
    )

    figure_path = (
        Path(params.figure_out)
        if params.figure_out is not None
        else out_dir / "fig_moved_light_annotated.png"
    )
    rendered = render_annotated_figure(
        report, figure_path, report_json_name=json_path.name
    )
    print(f"写出 {rendered}")


def _read_points(csv_path: Path) -> list[SweepPoint]:
    """从测量 CSV 读回扫描点 (缺失值 → None)。"""
    points: list[SweepPoint] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    for row in csv.DictReader(lines):
        def _f(key: str, _row=row) -> float | None:
            raw = (_row.get(key) or "").strip()
            if not raw:
                return None
            try:
                value = float(raw)
            except ValueError:
                return None
            return None if math.isnan(value) else value

        center = None
        raw_center = (row.get("zero_center") or "").strip()
        if raw_center:
            try:
                cy, cx = (float(v) for v in raw_center.strip("()[]").split(","))
                center = (cy, cx)
            except ValueError:
                center = None
        points.append(
            SweepPoint(
                command=_f("command") or 0.0,
                e_zero=_f("e_zero") or 0.0,
                e_plus=_f("e_plus") or 0.0,
                e_minus=_f("e_minus") or 0.0,
                eta_zero=_f("eta_zero"),
                eta_plus_total=_f("eta_plus_total"),
                separation_px=_f("separation_px"),
                residual_px=_f("residual_px"),
                peak_adu=_f("peak_adu") or 0.0,
                fwhm_px=_f("fwhm_px"),
                ellipticity=_f("ellipticity"),
                zero_center=center,
            )
        )
    if not points:
        raise click.ClickException(f"{csv_path} 里没有可用的扫描点")
    return points


@click.group()
def main() -> None:
    """闪耀光栅衍射效率测量 (2f 实验系统)。"""


main.add_command(simulate)
main.add_command(measure)
main.add_command(probe)
main.add_command(analyze)
main.add_command(movable_light)


if __name__ == "__main__":
    main()
