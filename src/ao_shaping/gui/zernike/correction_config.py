"""WFS 校正 SLM 的配置、流程预演与结果摘要（纯逻辑，不访问设备）。

集中参数数据类 :class:`CorrectionRunConfig`、离线流程预演 :func:`flow_plan`、
结果摘要 :func:`format_result_summary` 与 RMS 历史提取 :func:`history_points`；
页面、后台流程与测试共用，模块导入不加载 Qt、驱动或算法工具。
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "debug" / "zernike_correction"
DEFAULT_EXPORT_DIR = REPO_ROOT / "data" / "debug" / "slm_corrections"

#: SLM 仅允许内存模式；DVI 模式（video_mode=1）可能让 open() 长时间挂起，禁用。
SLM_VIDEO_MODE = 0
#: WFS 曝光安全上限，与 tools/zernike/common.py 一致；超限在打开设备前即拒绝。
WFS_EXPOSURE_SAFETY_MAX_MS = 7.0
#: SLM 面板尺寸，与 tools/zernike/common.py 的 PANEL_W/PANEL_H 一致。
SLM_PANEL_W = 1920
SLM_PANEL_H = 1200
#: 相位预览分辨率（仅离线可视化，与正式下发相位无关）。
PHASE_PREVIEW_RESOLUTION = (240, 150)

STAGE_LABELS: dict[str, str] = {
    "all": "全流程",
    "auto": "定标与纯平参考",
    "matrix": "响应矩阵扫描",
    "closed": "闭环校正",
    "restore": "复原最佳矫正相位",
}
_STAGE_STEPS: dict[str, tuple[str, ...]] = {
    "all": ("半径诊断", "中心偏移标定", "纯 0 相位参考", "响应矩阵扫描", "闭环校正"),
    "auto": ("半径诊断", "中心偏移标定", "纯 0 相位参考"),
    "matrix": ("响应矩阵扫描",),
    "closed": ("闭环校正",),
}

CorrectionRunner = Callable[..., "CorrectionRunResult"]
RestoreRunner = Callable[..., "CorrectionRunResult"]
WFSProbeRunner = Callable[..., "WFSProbeResult"]
PhasePreviewBuilder = Callable[[Mapping[tuple[int, int], float], float, int], Any]


# ─────────────────────────── 配置与纯逻辑 ───────────────────────────


def _parse_float_csv(text: str, *, field_name: str) -> list[float]:
    """解析逗号分隔的有限浮点列表；空 token 忽略。"""
    values: list[float] = []
    for token in str(text).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = float(token)
        except ValueError as exc:
            raise ValueError(f"{field_name}含非法数值：{token}") from exc
        if not math.isfinite(value):
            raise ValueError(f"{field_name}含非有限数值：{token}")
        values.append(value)
    return values


def _safe_float_csv(text: str) -> list[float]:
    """预览用解析：非法内容返回空列表，不抛异常。"""
    try:
        return _parse_float_csv(text, field_name="预演")
    except ValueError:
        return []


def parse_target_zernike(text: str) -> tuple[float, ...] | None:
    """按WFS DLL编号解析目标（λ），全零沿用整平流程。"""
    coefficients = [0.0] * 66
    seen: set[int] = set()
    for pair in text.replace("，", ",").split(",") if text.strip() else ():
        key, _, value = pair.partition("=")
        try:
            mode = int(key)
            amplitude = float(value)
        except ValueError as exc:
            raise ValueError("目标系数请按编号=系数填写，例如4=0.1,5=-0.05") from exc
        if not 2 <= mode <= 66:
            raise ValueError("目标编号须为2–66，第1项整体相位不可控")
        if mode in seen or not math.isfinite(amplitude):
            raise ValueError(f"目标第{mode}项重复或系数非有限数")
        seen.add(mode)
        coefficients[mode - 1] = amplitude
    return tuple(coefficients) if any(coefficients) else None


@dataclass(frozen=True, slots=True)
class CorrectionRunConfig:
    """一次 WFS 校正 SLM 流程的完整参数（对应工具命令参数）。

    默认值采用 2026-12-26 第二轮（R500）实测最佳配置：SLM #2 @ 1064 nm、
    shift 自动标定、扫描半径 300/400/450/500 px、WFS 光瞳比例 1.3、掩码阈值 0.1、
    覆盖容差 3；冻结判据 ``flat_rms_tol=0.12`` 不随轮次调整。
    """

    stage: str = "all"
    slm_number: int = 2
    slm_wavelength: int = 1064
    wfs_exposure_ms: float = 4.0
    wfs_order: int = 10
    n_max: int = 4
    n_avg: int = 3
    settle_extra_s: float = 0.0
    radius_factor: str = "1.5,2.0"
    radii: str = "300,400,450,500"
    amps: str = "2,5,10"
    outlier_factor: float = 3.0
    coverage_tol: int = 3
    pupil_scale: float = 1.3
    mask_threshold: float = 0.1
    edge_clip: int = 1
    slm_max_radius: float = 500.0
    radius_scan: str = "120,200,300,450,600"
    n_iter: int = 3
    gain: float = 0.8
    leak: float = 1.0
    gain_grid: str = "0.5,0.8,1.0"
    leak_grid: str = ""
    flat_rms_tol: float = 0.12
    quick: bool = False
    save_phase: bool = True
    export_correction: bool = True
    export_dir: str = str(DEFAULT_EXPORT_DIR)
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    matrix_shift: tuple[int, int] | None = None
    target_zernike: str = ""

    def validate(self) -> list[str]:
        """返回参数错误列表；为空表示可运行。"""
        errors: list[str] = []
        if self.stage in ("all", "closed"):
            try:
                parse_target_zernike(self.target_zernike)
            except ValueError as exc:
                errors.append(str(exc))
        if self.stage not in STAGE_LABELS:
            errors.append(f"未知阶段：{self.stage}")
        if self.slm_number < 1:
            errors.append("SLM 编号必须为正整数")
        if self.slm_wavelength <= 0:
            errors.append("SLM 波长必须大于 0")
        if not 0 < self.wfs_exposure_ms <= WFS_EXPOSURE_SAFETY_MAX_MS:
            errors.append(f"WFS 曝光须在 (0, {WFS_EXPOSURE_SAFETY_MAX_MS:g}] ms 内")
        if not 2 <= self.wfs_order <= 10:
            errors.append("WFS Zernike 阶数必须在 2–10 之间")
        if not 1 <= self.n_max <= 6:
            errors.append("SLM 模式最大阶数必须在 1–6 之间")
        if self.n_avg < 1:
            errors.append("WFS 多帧平均次数至少为 1")
        if self.settle_extra_s < 0:
            errors.append("额外等待时间不能为负")
        if not 0 < self.pupil_scale <= 2.0:
            errors.append("光瞳直径比例须在 (0, 2.0] 内")
        if not 0.0 <= self.mask_threshold <= 1.0:
            errors.append("缺光掩码阈值比例须在 0–1 之间")
        if self.edge_clip < 0:
            errors.append("缺光掩码边缘裁剪数不能为负")
        if self.slm_max_radius < 120.0:
            errors.append("SLM 矩阵半径上限不能小于 120 px")
        if self.outlier_factor <= 0:
            errors.append("异常剔除倍数必须大于 0")
        if self.coverage_tol < 0:
            errors.append("统一半径覆盖容差不能为负")
        if self.n_iter < 1:
            errors.append("闭环迭代轮数至少为 1")
        if not 0.0 < self.gain < 2.0:
            errors.append("闭环增益须在 (0, 2) 内")
        if not 0.0 <= self.leak <= 1.0:
            errors.append("闭环保持因子须在 0–1 之间")
        if self.flat_rms_tol <= 0:
            errors.append("纯平参考 RMS 容差必须大于 0")
        if not str(self.output_dir).strip():
            errors.append("输出目录不能为空")
        if self.export_correction and not str(self.export_dir).strip():
            errors.append("导出目录不能为空")

        needs_matrix = self.stage in ("all", "matrix")
        needs_flat = self.stage in ("all", "auto")
        field_specs: tuple[tuple[str, str, bool], ...] = (
            ("扫描半径", self.radii, True),
            ("半径系数", self.radius_factor, True),
            ("扫描幅度", self.amps, not needs_matrix),
            ("半径诊断扫描", self.radius_scan, not needs_flat),
            ("增益择优列表", self.gain_grid, True),
            ("保持因子择优列表", self.leak_grid, True),
        )
        for label, text, allow_empty in field_specs:
            try:
                values = _parse_float_csv(text, field_name=label)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if not values:
                if not allow_empty:
                    errors.append(f"{label}不能为空")
                continue
            if any(v <= 0 for v in values):
                errors.append(f"{label}必须全部大于 0")
        if (
            needs_matrix
            and not str(self.radius_factor).strip()
            and not str(self.radii).strip()
        ):
            errors.append("扫描半径与半径系数不能同时为空")
        if any(not 0.0 < g < 2.0 for g in _safe_float_csv(self.gain_grid)):
            errors.append("增益择优列表数值须在 (0, 2) 内")
        if any(not 0.0 <= lk <= 1.0 for lk in _safe_float_csv(self.leak_grid)):
            errors.append("保持因子择优列表数值须在 0–1 之间")
        return errors


@dataclass(frozen=True, slots=True)
class FlowPlan:
    """当前参数的离线流程预演结果。"""

    stage: str
    stage_label: str
    steps: tuple[str, ...]
    n_modes: int
    radius_count: int
    amp_count: int
    scan_points: int
    gain_combos: int
    n_iter: int
    slm_number: int
    slm_wavelength: int
    wfs_exposure_ms: float


def flow_plan(cfg: CorrectionRunConfig) -> FlowPlan:
    """按配置计算流程预演（纯离线，不访问设备）。"""
    n_modes = max(0, (cfg.n_max + 1) * (cfg.n_max + 2) // 2 - 1)
    radii = _safe_float_csv(cfg.radii)
    factors = _safe_float_csv(cfg.radius_factor)
    amps = _safe_float_csv(cfg.amps)
    if radii:
        radius_count = len(radii)
    elif cfg.quick:
        radius_count = 1 if factors else 0
    else:
        radius_count = len(factors)
    amp_count = 1 if (cfg.quick and amps) else len(amps)
    scan_points = (
        n_modes * radius_count * amp_count if cfg.stage in ("all", "matrix") else 0
    )
    if cfg.stage in ("all", "closed"):
        gains = _safe_float_csv(cfg.gain_grid) or [cfg.gain]
        leaks = _safe_float_csv(cfg.leak_grid) or [cfg.leak]
        gain_combos = len(gains) * len(leaks)
    else:
        gain_combos = 0
    return FlowPlan(
        stage=cfg.stage,
        stage_label=STAGE_LABELS.get(cfg.stage, cfg.stage),
        steps=_STAGE_STEPS.get(cfg.stage, ()),
        n_modes=n_modes,
        radius_count=radius_count,
        amp_count=amp_count,
        scan_points=scan_points,
        gain_combos=gain_combos,
        n_iter=cfg.n_iter,
        slm_number=cfg.slm_number,
        slm_wavelength=cfg.slm_wavelength,
        wfs_exposure_ms=cfg.wfs_exposure_ms,
    )


def format_plan(plan: FlowPlan) -> str:
    """把流程预演格式化为页面只读数值摘要（说明见控件 tooltip）。"""
    lines = [
        f"阶段：{plan.stage_label}",
        f"流程：{' → '.join(plan.steps) if plan.steps else '—'}",
        f"SLM 模式数：{plan.n_modes}",
    ]
    if plan.stage in ("all", "matrix"):
        lines.append(
            f"扫描点：{plan.scan_points}"
            f"（{plan.radius_count} 半径 × {plan.amp_count} 幅度，± 双向）"
        )
    if plan.gain_combos:
        lines.append(f"闭环组合：{plan.gain_combos} 组 × 最多 {plan.n_iter} 轮")
    lines.append(
        f"设备：SLM #{plan.slm_number} @ {plan.slm_wavelength} nm，"
        f"WFS 曝光 {plan.wfs_exposure_ms:g} ms"
    )
    lines.append("SLM 模式：内存模式（DVI 禁用）")
    return "\n".join(lines)


@dataclass(slots=True)
class CorrectionRunResult:
    """后台校正流程返回给页面的结果。"""

    ok: bool
    stage: str
    summary: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)
    report_path: str | None = None
    error: str | None = None
    log: tuple[str, ...] = ()
    hardware_writes: int = 0
    hardware_writes_skipped: int = 0
    matrix: Any | None = None
    matrix_radius: float | None = None
    modes: tuple[int, ...] = ()
    correction_coeffs: dict[tuple[int, int], float] | None = None
    wfs_coeffs_before: list[float] | None = None
    wfs_coeffs_after: list[float] | None = None


@dataclass(slots=True)
class WFSProbeResult:
    """一键复原后实时读取 WFS 残余波前的轻量结果。"""

    ok: bool
    rms_lam: float | None = None
    pv_lam: float | None = None
    error: str | None = None
    exposure_ms: float = 0.0
    n_avg: int = 1


def format_result_summary(result: CorrectionRunResult) -> list[tuple[str, str]]:
    """把结果转成预览面板的（项目, 数值）行。"""
    if not result.ok:
        rows = [("阶段", STAGE_LABELS.get(result.stage, result.stage))]
        rows.append(("错误", result.error or "未知错误"))
        if result.hardware_writes or result.hardware_writes_skipped:
            rows.append(
                (
                    "硬件写入",
                    f"{result.hardware_writes} 次（跳过重复 {result.hardware_writes_skipped} 次）",
                )
            )
        return rows

    summary = result.summary
    rows = [("阶段", STAGE_LABELS.get(result.stage, result.stage))]
    if result.stage == "restore":
        slm_number = summary.get("slm_number")
        wl_nm = summary.get("wavelength_nm")
        radius = summary.get("zernike_radius_px")
        if slm_number is not None and wl_nm is not None:
            radius_text = f"，R={float(radius):g} px" if radius is not None else ""
            rows.append(
                ("复原口径", f"SLM #{int(slm_number)} @ {int(wl_nm)} nm{radius_text}")
            )
        shift = summary.get("shift")
        if isinstance(shift, Sequence) and len(shift) >= 2:
            rows.append(("中心偏移", f"shift=({int(shift[0])}, {int(shift[1])}) px"))
        bounds = summary.get("phase_range_rad")
        if isinstance(bounds, Sequence) and len(bounds) >= 2:
            rows.append(
                ("相位范围", f"{float(bounds[0]):.2f} ~ {float(bounds[1]):.2f} rad")
            )
        rows.append(("复原状态", "已下发最佳矫正相位并保存配置"))
        if result.hardware_writes:
            rows.append(
                (
                    "硬件写入",
                    f"{result.hardware_writes} 次（跳过重复 {result.hardware_writes_skipped} 次）",
                )
            )
        if result.report_path:
            rows.append(("报告文件", result.report_path))
        return rows
    if "flat_rms_lam" in summary:
        rms = float(summary.get("flat_rms_lam", float("nan")))
        pv = float(summary.get("flat_pv_lam", float("nan")))
        rows.append(("纯平参考", f"RMS {rms:.4f} λ / PV {pv:.4f} λ"))
    if "flat_ok" in summary:
        rows.append(("平整度判定", "通过" if summary.get("flat_ok") else "超阈值"))
    if "shift" in summary:
        shift = summary["shift"]
        if isinstance(shift, Sequence) and len(shift) >= 2:
            rows.append(("中心偏移", f"shift=({int(shift[0])}, {int(shift[1])}) px"))
    if "matrix_shape" in summary:
        shape = summary["matrix_shape"]
        if isinstance(shape, Sequence) and len(shape) >= 2:
            radius = summary.get("matrix_radius")
            radius_text = f"R={float(radius):.0f} px" if radius is not None else "R=—"
            rows.append(
                (
                    "响应矩阵",
                    f"{int(shape[0])}×{int(shape[1])}，{radius_text}，"
                    f"剔除 {int(summary.get('rejected_count', 0))} 点",
                )
            )
    if result.matrix is not None:
        rows.append(("条件数", format_condition_number(result.matrix)))
    if "after_target_error" in summary:
        rows.append(
            (
                "目标误差",
                f"{summary['before_target_error']:.4f} → {summary['after_target_error']:.4f} λ",
            )
        )
    if "before_rms" in summary:
        before = float(summary.get("before_rms", float("nan")))
        after = float(summary.get("after_rms", float("nan")))
        pct = summary.get("improvement_pct")
        pct_text = f"{float(pct):.1f}%" if pct is not None else "—"
        suffix = "" if "after_target_error" in summary else f"（{pct_text}）"
        rows.append(("RMS 前 → 后", f"{before:.4f} → {after:.4f} λ{suffix}"))
        rows.append(
            (
                "最佳轮次",
                f"{int(summary.get('best_iter', 0))} / {int(summary.get('n_iter', 0))}",
            )
        )
        pv = float(summary.get("after_pv", float("nan")))
        rows.append(("残余 PV", f"{pv:.4f} λ"))
        coeffs = summary.get("coeffs_lam") or {}
        rows.append(("矫正系数", f"{len(coeffs)} 项"))
    if result.hardware_writes or result.hardware_writes_skipped:
        rows.append(
            (
                "硬件写入",
                f"{result.hardware_writes} 次（跳过重复 {result.hardware_writes_skipped} 次）",
            )
        )
    if result.report_path:
        rows.append(("报告文件", result.report_path))
    return rows


def history_points(result: CorrectionRunResult) -> list[tuple[float, float]]:
    """从闭环结果摘要提取（迭代轮次, RMS λ）折线点；轮次 0 为基线。

    工具闭环历史本身含轮次 0 基线；历史缺失时才用 ``before_rms`` 补基线。
    """
    summary = result.summary
    if "before_rms" not in summary:
        return []
    try:
        baseline = (0.0, float(summary["before_rms"]))
    except (TypeError, ValueError):
        return []
    points: list[tuple[float, float]] = []
    for item in summary.get("history") or []:
        if not isinstance(item, Mapping):
            continue
        try:
            points.append((float(item.get("iter", 0)), float(item["rms"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not points:
        return [baseline]
    if points[0][0] > 0.0:
        points.insert(0, baseline)
    return points


# ─────────────────────────── 响应矩阵离线读取 ───────────────────────────


def _effective_condition_number(matrix: Any) -> float:
    """有效列（忽略零列）上的条件数；有效列少于两列返回 NaN。"""
    import numpy as np

    try:
        m = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError):
        return float("nan")
    if m.ndim != 2 or not m.size or not np.isfinite(m).all():
        return float("nan")
    valid = np.any(m != 0, axis=0)
    if np.count_nonzero(valid) < 2:
        return float("nan")
    with np.errstate(all="ignore"):
        return float(np.linalg.cond(m[:, valid]))


def format_condition_number(matrix: Any) -> str:
    """把响应矩阵条件数格式化为 ``:.2e``；无效或全零列返回 ``N/A``。"""
    cond = _effective_condition_number(matrix)
    if not math.isfinite(cond):
        return "N/A"
    return f"{cond:.2e}"


@dataclass(frozen=True, slots=True)
class ResponseMatrixInfo:
    """离线读取的一份 Zernike 响应矩阵及其标定元信息。"""

    path: Path
    matrix: Any
    slm_number: int
    wavelength_nm: int
    shift: tuple[int, int] | None
    radius: float
    amplitude: float
    n_avg: int
    n_max: int
    condition_number: float


def scan_response_matrices(root: Path) -> list[Path]:
    """按修改时间最新优先扫描 ``zernike_correction*/**/matrix.json``。"""
    base = Path(root)
    if not base.is_dir():
        return []
    matches = list(base.glob("zernike_correction*/**/matrix.json"))
    matches.sort(key=str)
    matches.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    return matches


def load_response_matrix_info(path: Path) -> ResponseMatrixInfo:
    """离线读取并校验响应矩阵 JSON（66 行有限矩阵、DLL 模式自 2 起连续完整阶数）。"""
    file_path = Path(path)
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("响应矩阵文件顶层须为对象")
    device_config = data.get("device_config")
    if not isinstance(device_config, dict):
        raise ValueError("响应矩阵缺少 device_config")

    import numpy as np

    try:
        matrix = np.asarray(data.get("matrix"), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("响应矩阵 matrix 不是数值矩阵") from exc
    if matrix.ndim != 2 or matrix.shape[0] != 66:
        raise ValueError(f"响应矩阵须为 66 行，实际形状 {matrix.shape}")
    if matrix.shape[1] == 0 or not np.isfinite(matrix).all():
        raise ValueError("响应矩阵须为非空有限数值矩阵")

    modes = device_config.get("slm_mode_ids_dll")
    if not isinstance(modes, list) or not modes:
        raise ValueError("device_config 缺少 slm_mode_ids_dll")
    if any(isinstance(mode, bool) or not isinstance(mode, int) for mode in modes):
        raise ValueError("slm_mode_ids_dll 须为整数列表")
    expected_modes = list(range(2, 2 + matrix.shape[1]))
    if modes != expected_modes:
        raise ValueError(
            f"slm_mode_ids_dll 须自 2 起连续且与矩阵列数一致：{modes} != {expected_modes}"
        )
    max_mode = expected_modes[-1]
    n_max = (math.isqrt(1 + 8 * max_mode) - 3) // 2
    if (n_max + 1) * (n_max + 2) // 2 != max_mode:
        raise ValueError(f"DLL 模式 {max_mode} 未构成完整 Zernike 阶数")

    device = device_config.get("device")
    slm = device.get("slm") if isinstance(device, dict) else None
    if not isinstance(slm, dict):
        slm = {}

    def _required_float(key: str) -> float:
        value = device_config.get(key)
        if value is None:
            raise ValueError(f"响应矩阵缺少 {key}")
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"响应矩阵 {key} 须为有限正数")
        return number

    slm_number = slm.get("slm_number")
    if slm_number is None:
        raise ValueError("响应矩阵缺少 device_config.device.slm.slm_number")
    wavelength_nm = device_config.get("wavelength_nm")
    if wavelength_nm is None:
        wavelength_nm = slm.get("wavelength_nm")
    if wavelength_nm is None:
        raise ValueError("响应矩阵缺少 wavelength_nm")

    shift: tuple[int, int] | None = None
    shift_x = device_config.get("shift_x")
    shift_y = device_config.get("shift_y")
    if shift_x is None or shift_y is None:
        shift_x = slm.get("shift_x")
        shift_y = slm.get("shift_y")
    if shift_x is not None and shift_y is not None:
        shift = (int(shift_x), int(shift_y))

    n_avg = device_config.get("n_averages")
    if n_avg is None:
        raise ValueError("响应矩阵缺少 n_averages")

    return ResponseMatrixInfo(
        path=file_path,
        matrix=matrix,
        slm_number=int(slm_number),
        wavelength_nm=int(wavelength_nm),
        shift=shift,
        radius=_required_float("zernike_radius_px"),
        amplitude=_required_float("amplitude_rad"),
        n_avg=int(n_avg),
        n_max=n_max,
        condition_number=_effective_condition_number(matrix),
    )


# ─────────────────────────── 最新实测整平基线 ───────────────────────────


@dataclass(frozen=True, slots=True)
class FlatnessBaseline:
    """一次实测 SLM 面型闭环整平的结果与调制口径（只读展示）。"""

    measured_at: str
    slm_number: int
    wavelength_nm: int
    shift_px: tuple[int, int]
    radius_px: float
    pupil_scale: float
    pupil_diameter_mm: tuple[float, float]
    subapertures: tuple[int, int]
    flat_rms_lam: float
    flat_pv_lam: float
    flat_ok: bool
    before_rms_lam: float
    after_rms_lam: float
    after_pv_lam: float
    best_iter: int
    n_iter: int
    gain: float
    flat_rms_tol: float
    report_path: str
    correction_dir: str
    retest_note: str


#: 2026-12-26 三轮复测中的最佳轮（第二轮 R500）：第三轮（n_max=5、n_iter=5）
#: 未超越。完整过程见 report/adaptive-optics/logs/daily/20261226_slm_flatness_loop.md。
LATEST_FLATNESS_BASELINE = FlatnessBaseline(
    measured_at="2026-12-26 17:06",
    slm_number=2,
    wavelength_nm=1064,
    shift_px=(95, -75),
    radius_px=500.0,
    pupil_scale=1.3,
    pupil_diameter_mm=(2.7436, 3.0073),
    subapertures=(97, 529),
    flat_rms_lam=0.0625,
    flat_pv_lam=0.6949,
    flat_ok=True,
    before_rms_lam=0.9426,
    after_rms_lam=0.1590,
    after_pv_lam=1.0029,
    best_iter=3,
    n_iter=3,
    gain=0.8,
    flat_rms_tol=0.12,
    report_path=(
        "data/debug/zernike_correction_20261226_r2/report_20261226_165625.json"
    ),
    correction_dir="data/debug/zernike_correction_20261226_r2/corrections",
    retest_note=(
        "第三轮（n_max=5、n_iter=5，shift (90, -70)）："
        "0.9322 → 0.1635λ（−82.5%），未超越"
    ),
)


def resolve_baseline_sidecar(
    baseline: FlatnessBaseline | None = None,
    *,
    root: Path | None = None,
) -> Path | None:
    """定位最新整平基线导出的矫正相位 sidecar（找不到时返回 ``None``）。

    按基线里的波长、shift 与半径匹配 ``*_<wl>nm_shift<x>_<y>_R<R>_*.json``，
    取文件名排序后的最新一份；不读取硬件、不校验 CSV 内容。
    """
    row = baseline or LATEST_FLATNESS_BASELINE
    base = REPO_ROOT if root is None else root
    directory = Path(row.correction_dir)
    if not directory.is_absolute():
        directory = base / directory
    if not directory.is_dir():
        return None
    pattern = (
        f"*_{row.wavelength_nm}nm_shift{row.shift_px[0]}_{row.shift_px[1]}"
        f"_R{row.radius_px:g}_*.json"
    )
    matches = sorted(directory.glob(pattern))
    return matches[-1] if matches else None


def format_flatness_baseline(
    baseline: FlatnessBaseline | None = None,
) -> list[tuple[str, str]]:
    """把最新整平基线转成界面（项目, 数值）行；口径为 WFS 内部参考 RMS。"""
    row = baseline or LATEST_FLATNESS_BASELINE
    improvement = (1.0 - row.after_rms_lam / row.before_rms_lam) * 100.0
    verdict = (
        f"RMS 低于 {row.flat_rms_tol:g}λ 容差"
        if row.after_rms_lam < row.flat_rms_tol
        else f"未达 {row.flat_rms_tol:g}λ 容差（不翻案）"
    )
    return [
        (
            "测点口径",
            f"{row.measured_at} 实测；SLM #{row.slm_number} @ {row.wavelength_nm} nm；"
            f"中心偏移 shift=({row.shift_px[0]}, {row.shift_px[1]})；"
            f"Zernike 半径 {row.radius_px:g} px",
        ),
        (
            "WFS 口径",
            f"光瞳比例 ×{row.pupil_scale:g} → "
            f"{row.pupil_diameter_mm[0]:.3f} × {row.pupil_diameter_mm[1]:.3f} mm；"
            f"有效子孔径 {row.subapertures[0]}/{row.subapertures[1]}",
        ),
        (
            "纯平参考",
            f"RMS {row.flat_rms_lam:.4f}λ / PV {row.flat_pv_lam:.4f}λ"
            f"（{'通过' if row.flat_ok else '未通过'}）",
        ),
        (
            "整平结果",
            f"RMS {row.before_rms_lam:.4f} → {row.after_rms_lam:.4f}λ"
            f"（−{improvement:.1f}%）；PV {row.after_pv_lam:.4f}λ；"
            f"最佳轮次 {row.best_iter}/{row.n_iter}（gain {row.gain:g}）",
        ),
        ("冻结判定", verdict),
        ("第三轮复测", row.retest_note),
        ("官方报告", row.report_path),
        ("矫正相位", row.correction_dir),
    ]


def format_wfs_comparison(
    probe: WFSProbeResult,
    baseline: FlatnessBaseline | None = None,
) -> list[tuple[str, str]]:
    """把复原后的实时 WFS 读数与离线上次基线整理成对比行。"""
    row = baseline or LATEST_FLATNESS_BASELINE
    offline = (
        f"RMS {row.after_rms_lam:.4f} λ / PV {row.after_pv_lam:.4f} λ"
        f"（{row.measured_at} 实测）"
    )
    if probe.ok and probe.rms_lam is not None and probe.pv_lam is not None:
        real = f"RMS {probe.rms_lam:.4f} λ / PV {probe.pv_lam:.4f} λ"
        parts: list[str] = []
        if math.isfinite(row.after_rms_lam) and row.after_rms_lam != 0:
            d_rms = probe.rms_lam - row.after_rms_lam
            parts.append(
                f"ΔRMS {d_rms:+.4f} λ（{d_rms / row.after_rms_lam * 100:+.1f}%）"
            )
        if math.isfinite(row.after_pv_lam) and row.after_pv_lam != 0:
            d_pv = probe.pv_lam - row.after_pv_lam
            parts.append(
                f"ΔPV {d_pv:+.4f} λ（{d_pv / row.after_pv_lam * 100:+.1f}%）"
            )
        diff = "，".join(parts) if parts else "—"
        status = (
            f"已完成：实时读取成功，曝光 {probe.exposure_ms:g} ms，"
            f"平均 {probe.n_avg} 帧"
        )
    else:
        real = "读取失败"
        diff = "—"
        status = f"失败：{probe.error or '未知错误'}"
    return [
        ("实时波前", real),
        ("离线上次", offline),
        ("差值对比", diff),
        ("采集状态", status),
    ]
