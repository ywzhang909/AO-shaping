# -*- coding: utf-8 -*-
"""同方向多幅值 ABBA 的离线判读（2026-12-01）。

它回答什么
----------
采集脚本 ``direction_amplitude_abba_capture_20261201.py`` 固定方向基、扫三档幅值
（默认 ``0.03 / 0.06 / 0.09 rad``），每档 2 块、每块 ``(+ - - +)``。本脚本只读
已落盘的 ``manifest.json`` 与 ``*.npz``，逐「方向 × 幅值 × 块」复算：

* ``diff_rms`` / ``noise_rms`` / ``diff_snr``：差分 = 两个 ``+`` 均值 − 两个 ``-``
  均值，按 ``exposure_ms`` 归一成 ``counts / ms``；噪声取 4 个探针「均值图逐像素
  方差（逐帧方差 / 帧数）」的平均后开方取 RMS（ABBA 差分的严格传播）。
* ``cosine_vs_predicted``：预测差分 = 设计 ``predicted_diff`` × ``amp / 设计幅值``
  × ``fac``（模型在设计幅值下线性外推到本档幅值；``fac`` 是 SLM 编码回绕导致的
  压缩因子 ``k(amp)/k(design_amp)``，外推这一步是否成立正是要检验的）。
* ``beta`` = ``<实测, 预测> / <预测, 预测>``：β≈1 表示实测与模型同尺度。
* ``saturated_fraction``：原始帧 ≥ 满量程−1 的像素比例（默认满量程 255 → 阈值 254）。

issue #260 新增口径（**旧字段一律不动，只加新字段**）
------------------------------------------------
* ``beta_ci_*``：由噪声协方差传播 ``Var(β̂)=σ²/‖pred‖²`` 得到双侧 95% 解析 CI
  （z=1.96；σ² 取 diff_var 窗内均值）。``beta_ci_state`` 三态：
  ``inside``（CI 整体落入 [0.75,1.25]）/ ``low_confidence``（CI 跨边界，待加帧，
  不判负）/ ``outside``（CI 整体在外，高置信判负）。
* ``template_gate``：先判模板再判 β。cosine 低于预注册门限或残差与 pred 相关时，
  β 标 ``template_mismatch``（无效），作为 L2 体制改变探针上报。
* ``beta_state``：合并模板门、SNR 与 CI 的最终状态；低 SNR（< 冻结的 6.0）一律
  ``low_confidence``，不再用 β 点值直接判负。
* ``beta_robust_*``：帧级鲁棒加权（逐帧能量/峰值相对中位数的 MAD 偏离，3σ 下权）
  后的并列估计；只报数，不改旧口径。
* ``frame_budget``：按 SNR ∝ √n 给出把 diff_snr 拉到 6 所需的每探针帧数。

总判据（**冻结，不得按数据回头调**）
------------------------------------
::

    diff_snr ≥ 6
    cosine ≥ 0.8
    β ∈ [0.75, 1.25]
    两块一致：two_block_cosine ≥ 0.8 且 two_block_rms_ratio ∈ [0.7, 1.4]
    无饱和：saturated_fraction == 0
    参考漂移合格：参考质心位移 ≤ --ref-shift-tol-px

任一不过 → 该方向 ``gradient_usable=false`` 并附中文 ``reasons``。幅值超出设计
``amp_bounds_rad`` 的条目打 ``outside_verified_range=true``：仍照算并单列，但不
进入该方向的 ``gradient_usable``。

口径边界
--------
* ``β`` 只描述**本会话、本幅值区间**；本脚本只给 ``amps`` 上的 β 序列，
  **不**下「β 非线性成立」的结论（``docs/dev/unified_shaping_measurement_standard_20261201.md``
  §6）。
* 照明覆盖不足的探针不能判定串扰强度；只写「不能判定」。
* 能量段只有在提供**同曝光暗场**（``--dark``）时才给数；否则
  ``available=false``，不得默认 0 或套历史值。``F0`` / ``M0`` / ``S0`` 三个分母
  不可互换。

只读已落盘数据，不打开 SLM / CCD / 激光 / DeviceLock。

用法::

    python scripts/slm/direction_amplitude_abba_analysis_20261201.py \
        --run data/debug/slm_transfer/direction_amplitude_abba_20261201 \
        --design report/shape_trials/direction_abba_20261201/direction_design.json
    python scripts/slm/direction_amplitude_abba_analysis_20261201.py --self-test

``manifest.json`` 兼容两种形态：``capture.capture`` 实际写出的是**裸列表**，
兼容路径可能写 ``{"samples": [...]}``；两者都读。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts._common import fmt_general
from ao_shaping.utils.image.direction_metrics import (
    BETA_CI_Z_95,
    ROBUST_MAD_SCALE,
    amplitude_ratio,
    beta_confidence_interval,
    classify_beta_interval,
    core_net_energy_segment,
    cosine,
    frame_budget,
    resolve_beta_state,
    robust_frame_weights,
    template_consistency_gate,
)
from ao_shaping.utils.slm.gray_scale import (
    phase_after_slm_encoding,
    resolve_max_grayscale,
)
from ao_shaping.utils.wavefront.zernike_utils import (
    generate_zernike_phase,
    noll_to_nm,
)

SCHEMA = "direction_amplitude_abba_analysis/2"
OUT_NAME = "amplitude_abba_analysis.json"

#: ABBA 回文：块内位次 0..3 的符号，与采集脚本 ``SIGN_PATTERN`` 一致。
SIGN_PATTERN: tuple[int, ...] = (1, -1, -1, 1)

#: 主体探针标签 ``a{E1}_amp0.030_b01_p0_+``。
LABEL_RE = re.compile(
    r"^a(?P<name>.+?)_amp(?P<amp>[+-]?\d+(?:\.\d+)?)"
    r"_b(?P<block>\d+)_p(?P<step>\d+)_(?P<sign>[+-])$"
)

#: 冻结的判读门限；改动须进预注册，不得按数据回头调。
THRESHOLDS: dict[str, Any] = {
    "diff_snr_min": 6.0,
    "cosine_min": 0.8,
    "beta_range": [0.75, 1.25],
    "two_block_cosine_min": 0.8,
    "two_block_rms_ratio_range": [0.7, 1.4],
    "saturated_fraction_max": 0.0,
}

#: issue #260 新增估计器参数（不是判读门限，不按数据回看调整）。
#: * z=1.96：双侧 95% 正态分位；σ² 由整幅窗口（128² 像素 × 多帧）池化，
#:   有效自由度远大于 30，t 分位差 <1%。
#: * cosine_min 复用冻结判据，不另设"识别 run6"的阈值。
#: * mad_scale=3：逐帧离群下权的固定 3σ 规则。
ESTIMATOR_CONFIG: dict[str, Any] = {
    "beta_ci_z": BETA_CI_Z_95,
    "beta_ci_level": 0.95,
    "beta_ci_variance": "mean(diff_var) = noise_rms^2",
    "template_cosine_min_source": "THRESHOLDS.cosine_min",
    "robust_mad_scale": ROBUST_MAD_SCALE,
    "frame_budget_target_snr_source": "THRESHOLDS.diff_snr_min",
}

#: 退回的满量程（8-bit counts）；有 run 元数据时按 ``bit_depth`` 推导，见
#: :func:`resolve_full_scale`，``--full-scale`` 可显式覆盖。
DEFAULT_FULL_SCALE = 255.0

#: 设备物理 2π 灰度 (相位表读数) 只在采集 log / manifest 里出现; 读不到时回落
#: SLM#1 @1064 nm 的已标定值 993, 并把来源写进 JSON, 绝不把 ``[slm]
#: two_pi_grayscale`` (编码标度 1023) 当成物理灰度。
PHYSICAL_TWO_PI_GRAY_FALLBACK = 993.0
_PHYSICAL_GRAY_RE = re.compile(
    r"(?:2π\s*对应灰度值|slm_physical_two_pi_gray|physical_two_pi_gray)"
    r"\s*[:=：]\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _positive_number(raw: object) -> float | None:
    """把灰度读数转成正有限 float; 非法返回 ``None`` (bool 一律拒绝)。"""
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0.0 else None


def resolve_slm_physical_two_pi_gray(
    run_dir: Path, rows: list[dict[str, Any]]
) -> tuple[float, str]:
    """从 manifest / config / 同级采集 log 读设备物理 2π 灰度，附来源。

    优先级: manifest 行 ``slm_physical_two_pi_gray`` / ``physical_two_pi_gray``
    > ``config.json`` 同名字段 > ``<run>_capture.log`` 的「2π对应灰度值」
    > :data:`PHYSICAL_TWO_PI_GRAY_FALLBACK`。只读，不打开任何设备。
    """
    keys = ("slm_physical_two_pi_gray", "physical_two_pi_gray")
    for key in keys:
        for row in rows:
            if key in row:
                value = _positive_number(row[key])
                if value is not None:
                    return value, f"manifest.json:{key}"

    config_path = run_dir / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            config = {}
        if isinstance(config, dict):
            for key in keys:
                value = _positive_number(config.get(key))
                if value is not None:
                    return value, f"config.json:{key}"

    log_candidates = (
        run_dir.parent / f"{run_dir.name}_capture.log",
        run_dir / "capture.log",
        run_dir.parent / "capture.log",
    )
    for log_path in log_candidates:
        if not log_path.is_file():
            continue
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        match = _PHYSICAL_GRAY_RE.search(text)
        if match is not None:
            value = _positive_number(match.group(1))
            if value is not None:
                return value, f"{log_path.name}:2π对应灰度值"

    logger.warning(
        "未在 {} 的 manifest/config/采集日志读到物理 2π 灰度，回落 {}",
        run_dir,
        PHYSICAL_TWO_PI_GRAY_FALLBACK,
    )
    return PHYSICAL_TWO_PI_GRAY_FALLBACK, "fallback:993 (manifest/config/log 均未记录)"


def encoded_diff_rms(
    z: np.ndarray,
    amp: float,
    *,
    physical_two_pi_gray: float,
    encoding_max_gray: int | None = None,
) -> float:
    """``rms(wrap(enc(a·z) − enc(−a·z)))``，差值取主值 ``(-π, π]``。

    面板编码在物理 2π 灰度处有 ``2π`` 跳变；不取主值会把少量像素的 ``±2π``
    跳变算进 RMS，得到完全错误的压缩因子。
    """
    positive = phase_after_slm_encoding(
        amp * z,
        encoding_max_gray=encoding_max_gray,
        physical_two_pi_gray=physical_two_pi_gray,
    )
    negative = phase_after_slm_encoding(
        -amp * z,
        encoding_max_gray=encoding_max_gray,
        physical_two_pi_gray=physical_two_pi_gray,
    )
    diff = np.angle(np.exp(1j * (positive - negative)))
    return float(np.sqrt(np.mean(diff**2)))


def encoding_factor_from_field(
    z: np.ndarray,
    amp: float,
    design_amp: float,
    *,
    physical_two_pi_gray: float,
    encoding_max_gray: int | None = None,
) -> float:
    """编码压缩因子 ``fac = k(amp) / k(design_amp)``。

    ``k(a) = rms(d_enc(a)) / (2·a·rms(z))``；于是
    ``pred_corrected = pred_linear × fac``。退化场 (全零) 或零幅值返回 1.0。
    """
    if amp <= 0.0 or design_amp <= 0.0 or z.size == 0:
        return 1.0
    d_amp = encoded_diff_rms(
        z, amp,
        physical_two_pi_gray=physical_two_pi_gray,
        encoding_max_gray=encoding_max_gray,
    )
    d_design = encoded_diff_rms(
        z, design_amp,
        physical_two_pi_gray=physical_two_pi_gray,
        encoding_max_gray=encoding_max_gray,
    )
    if d_amp <= 0.0 or d_design <= 0.0:
        return 1.0
    return float((d_amp / amp) / (d_design / design_amp))


@dataclass(frozen=True)
class EncodingContext:
    """逐方向的编码修正上下文；通过 ContextVar 传给 ``summarise_direction``。"""

    factor: Callable[[str, float], float]
    physical_two_pi_gray: float
    physical_two_pi_gray_source: str
    encoding_max_gray: int
    rms_z: dict[str, float]


def _identity_factor(name: str, amp: float) -> float:
    """未构造编码上下文时的恒等因子（兼容直接调用 ``summarise_direction``）。"""
    return 1.0


_DEFAULT_ENCODING_CONTEXT = EncodingContext(
    factor=_identity_factor,
    physical_two_pi_gray=PHYSICAL_TWO_PI_GRAY_FALLBACK,
    physical_two_pi_gray_source="not-applied (直接调用 summarise_direction)",
    encoding_max_gray=0,
    rms_z={},
)
_ENCODING_CONTEXT: ContextVar[EncodingContext] = ContextVar(
    "direction_amplitude_abba_encoding_context", default=_DEFAULT_ENCODING_CONTEXT
)


def build_encoding_context(
    design: dict[str, Any],
    physical_two_pi_gray: float,
    physical_two_pi_gray_source: str,
) -> EncodingContext:
    """按 design 的 mode_order / zernike_coefficients 构造逐方向压缩因子。"""
    encoding_max_gray = resolve_max_grayscale()
    grid = int(design.get("grid", design.get("crop", 0)) or 0)
    if grid <= 0:
        raise AnalysisError("design 缺少可用的 grid / crop，无法生成设计场")
    mode_order = design.get("mode_order")
    fields: dict[str, tuple[np.ndarray, float]] = {}
    rms_z: dict[str, float] = {}

    for direction in design.get("directions", []):
        if not isinstance(direction, dict):
            continue
        name = str(direction.get("name", ""))
        raw = direction.get("zernike_coefficients")
        design_amp = _positive_number(direction.get("amp_rad"))
        if not name or not isinstance(raw, (list, tuple)) or not raw or design_amp is None:
            continue
        try:
            coeffs = [float(value) for value in raw]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in coeffs):
            continue
        if isinstance(mode_order, (list, tuple)) and len(mode_order) == len(coeffs):
            try:
                modes = [int(value) for value in mode_order]
            except (TypeError, ValueError):
                modes = list(range(1, len(coeffs) + 1))
        else:
            modes = list(range(1, len(coeffs) + 1))
        try:
            n_max = max(noll_to_nm(mode)[0] for mode in modes)
        except (ValueError, IndexError):
            n_max = 6
        field = np.nan_to_num(
            generate_zernike_phase(
                dict(zip(modes, coeffs, strict=True)), (grid, grid), n_max=n_max
            )
        )
        rms = float(np.sqrt(np.mean(field**2)))
        if not math.isfinite(rms) or rms <= 0.0:
            continue
        fields[name] = (field, design_amp)
        rms_z[name] = rms

    def factor(name: str, amp: float) -> float:
        field = fields.get(name)
        if field is None:
            return 1.0
        z, design_amp = field
        return encoding_factor_from_field(
            z, amp, design_amp,
            physical_two_pi_gray=physical_two_pi_gray,
            encoding_max_gray=encoding_max_gray,
        )

    return EncodingContext(
        factor=factor,
        physical_two_pi_gray=physical_two_pi_gray,
        physical_two_pi_gray_source=physical_two_pi_gray_source,
        encoding_max_gray=encoding_max_gray,
        rms_z=rms_z,
    )


class AnalysisError(RuntimeError):
    """数据不匹配、缺文件或窗口越界；由 CLI 转成清晰错误而不是 traceback。"""


@dataclass
class Probe:
    """一个探针的窗口与整帧标量（均按曝光归一成 ``counts / ms``）。"""

    label: str
    file: str
    exposure_ms: float
    mean: np.ndarray
    var_of_mean: np.ndarray
    saturated_fraction: float
    window_sum_rate: float
    full_sum_rate: float
    centroid_xy: tuple[float, float] | None
    n_frames: int
    #: issue #260：逐帧 crop 窗口（float32，n_frames×crop×crop），供帧级鲁棒加权。
    #: 只为省内存而降精度；旧口径的 mean / var_of_mean 仍由 float64 box 计算。
    frame_windows: np.ndarray | None = None


@dataclass
class BlockData:
    """一块的中间量（不直接落盘，供合并、两块一致性与 β 使用）。"""

    name: str
    amp: float
    block: int
    diff: np.ndarray
    diff_var: np.ndarray
    n_probes: int
    n_frames: int
    labels: list[str]
    probes: list[Probe]


def _utc_now() -> str:
    """返回微秒精度的 UTC 时间戳。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def jsonable(value: Any) -> Any:
    """把 numpy 标量 / NaN 转成严格 JSON：非有限浮点写成 ``null``。"""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _median(values: list[float | None]) -> float | None:
    """有限值中位数；全空或全 NaN 时返回 ``None``（不返回 NaN）。"""
    finite = [float(value) for value in values if value is not None]
    finite = [value for value in finite if math.isfinite(value)]
    return float(np.median(finite)) if finite else None


def parse_label(label: str) -> dict[str, Any] | None:
    """解析 ``aE1_amp0.030_b01_p2_+``；不是主体探针时返回 ``None``。"""
    match = LABEL_RE.match(str(label))
    if match is None:
        return None
    return {
        "name": match.group("name"),
        "amp": round(float(match.group("amp")), 3),
        "block": int(match.group("block")),
        "step": int(match.group("step")),
        "sign": 1 if match.group("sign") == "+" else -1,
    }


def load_design(
    path: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, float]]:
    """读设计 JSON 与同名 ``.npz``，返回（文档，预测差分，设计幅值）。"""
    if not path.is_file():
        raise AnalysisError(f"设计文件不存在: {path}")
    try:
        design = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"设计文件无法解析: {path} ({exc})") from exc

    directions = design.get("directions")
    if not isinstance(directions, list) or not directions:
        raise AnalysisError(f"{path}: 缺少非空 directions 列表")
    design_amp: dict[str, float] = {}
    for direction in directions:
        if not isinstance(direction, dict) or not direction.get("name"):
            raise AnalysisError(f"{path}: directions 的条目缺少 name")
        amp = float(direction.get("amp_rad", 0.0))
        if not math.isfinite(amp) or amp <= 0.0:
            raise AnalysisError(f"{path}: {direction['name']} 的 amp_rad 必须为正")
        design_amp[str(direction["name"])] = amp

    crop_origin = design.get("crop_origin_xy")
    if not (isinstance(crop_origin, list) and len(crop_origin) == 2):
        raise AnalysisError(f"{path}: crop_origin_xy 必须是 [x0, y0] 两个整数")
    if int(design.get("crop", 0)) <= 0:
        raise AnalysisError(f"{path}: crop 必须是正整数")

    npz_path = path.with_suffix(".npz")
    if not npz_path.is_file():
        raise AnalysisError(f"设计数组不存在: {npz_path}")
    with np.load(npz_path) as bundle:
        if (
            "predicted_diff" not in bundle.files
            or "direction_names" not in bundle.files
        ):
            raise AnalysisError(f"{npz_path}: 缺少 predicted_diff / direction_names")
        stack = np.asarray(bundle["predicted_diff"], dtype=np.float64)
        names = [str(name) for name in np.asarray(bundle["direction_names"]).tolist()]
    if stack.shape[0] != len(names):
        raise AnalysisError(
            f"{npz_path}: predicted_diff 与 direction_names 数量不符 "
            f"({stack.shape[0]} vs {len(names)})"
        )
    predicted = {name: stack[index] for index, name in enumerate(names)}
    return design, predicted, design_amp


def downsample_predicted(
    predicted: dict[str, np.ndarray], factor: int, mode: str
) -> dict[str, np.ndarray]:
    """把设计的 ``predicted_diff`` 按整数因子降到观测帧尺度（不插值）。

    ``factor=1`` 原样返回，保证缺省 CLI 行为与冻结脚本逐字节一致。
    ``mean`` = 2×2（或 N×N）盒平均，对应 CCD binning 的每输出像素均值口径；
    ``decimate`` = 抽点 ``[::factor, ::factor]``，作尺度敏感性对照，物理上
    不等于 binning（丢失 3/4 像素），只用于检验结论是否依赖降采样方式。
    """
    if factor == 1:
        return predicted
    if factor <= 1 or mode not in {"mean", "decimate"}:
        raise AnalysisError(f"非法降采样参数 factor={factor} mode={mode!r}")
    out: dict[str, np.ndarray] = {}
    for name, array in predicted.items():
        arr = np.asarray(array, dtype=np.float64)
        # load_design 把 (4,128,128) 的栈拆成逐方向 (128,128)；三维数组也支持。
        if arr.ndim not in (2, 3):
            raise AnalysisError(f"predicted_diff[{name}] 维度应为 2 或 3，实得 {arr.shape}")
        if arr.shape[-2] % factor or arr.shape[-1] % factor:
            raise AnalysisError(
                f"predicted_diff[{name}] 形状 {arr.shape} 不能被 factor={factor} 整除"
            )
        h, w = arr.shape[-2] // factor, arr.shape[-1] // factor
        if mode == "mean":
            out[name] = arr.reshape(*arr.shape[:-2], h, factor, w, factor).mean(axis=(-3, -1))
        else:
            out[name] = arr[..., ::factor, ::factor].copy()
    return out


def load_manifest(run_dir: Path) -> list[dict[str, Any]]:
    """读 ``manifest.json``（裸列表或 ``{"samples": [...]}`` 两种都认）。"""
    path = run_dir / "manifest.json"
    if not path.is_file():
        raise AnalysisError(f"manifest 不存在: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"manifest 无法解析: {path} ({exc})") from exc
    samples = document if isinstance(document, list) else document.get("samples")
    if not isinstance(samples, list):
        raise AnalysisError(f"{path}: 既不是列表，也没有 samples 列表")
    rows = [row for row in samples if isinstance(row, dict)]
    if not rows:
        raise AnalysisError(f"{path}: 没有任何探针行")
    return rows


def resolve_full_scale(run_dir: Path, override: float | None) -> tuple[float, str]:
    """确定饱和判定用的满量程：显式覆盖 > run 元数据位深 > 8-bit 默认。

    ``capture.capture`` 把请求位深写进 ``config.json``，把**实际回读**位深写进
    ``_optical_probe.json``。默认按 8-bit 判 12-bit 采集会让整场都算「饱和」，
    所以这里先读回读值；两者都不存在时才退回 :data:`DEFAULT_FULL_SCALE`，
    并把来源写进判读文档。
    """
    if override is not None:
        if float(override) <= 1.0:
            raise AnalysisError(f"--full-scale 必须大于 1，实得 {override!r}")
        return float(override), "cli"
    for name in ("_optical_probe.json", "config.json"):
        path = run_dir / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        bits = payload.get("bit_depth") if isinstance(payload, dict) else None
        if isinstance(bits, int) and 1 <= bits <= 16:
            return float(2**bits - 1), f"{name}:bit_depth={bits}"
    return DEFAULT_FULL_SCALE, "default_8bit"


def load_dark(path: Path) -> np.ndarray | None:
    """读暗场，返回 2D counts 均值。

    兼容三种标准产出:

    * 目录内 ``*.npz`` 的 ``raw_frames``（旧契约）;
    * 目录内 ``frames/*.npy`` 逐帧（``capture_dark_flat_baselines.py`` 产出）;
    * 目录内 ``dark_calib_<sn>.npz`` 的 ``mean`` / ``median``（暗场脚本校准拷贝）;
    * 单个 ``.npy`` / ``.npz`` 文件。
    """
    if not path.exists():
        raise AnalysisError(f"暗场不存在: {path}")
    arrays: list[np.ndarray] = []
    if path.is_dir():
        npz_files = sorted(path.glob("*.npz"))
        frame_files = sorted(path.glob("frames/*.npy"))
        if npz_files and all(
            "raw_frames" in np.load(f).files for f in npz_files
        ):
            for file in npz_files:
                with np.load(file) as state:
                    arrays.append(
                        np.asarray(state["raw_frames"], dtype=np.float64)
                    )
        elif frame_files:
            for file in frame_files:
                arrays.append(np.asarray(np.load(file), dtype=np.float64))
        elif npz_files:
            # dark_calib_<sn>.npz：优先 mean，回退 median。
            calib = None
            for file in npz_files:
                with np.load(file) as state:
                    if "mean" in state.files:
                        calib = np.asarray(state["mean"], dtype=np.float64)
                        break
                    if "median" in state.files:
                        calib = np.asarray(state["median"], dtype=np.float64)
            if calib is None:
                raise AnalysisError(f"暗场目录里没有可识别的帧: {path}")
            arrays.append(calib[None])
        else:
            raise AnalysisError(f"暗场目录里没有可识别的帧: {path}")
    else:
        if path.suffix == ".npz":
            with np.load(path) as state:
                if "raw_frames" in state.files:
                    arrays.append(
                        np.asarray(state["raw_frames"], dtype=np.float64)
                    )
                elif "mean" in state.files:
                    arrays.append(np.asarray(state["mean"], dtype=np.float64))
                elif "median" in state.files:
                    arrays.append(np.asarray(state["median"], dtype=np.float64))
                else:
                    raise AnalysisError(f"{path}: 无法识别的 npz（无 raw_frames/mean/median）")
        else:
            array = np.asarray(np.load(path), dtype=np.float64)
            arrays.append(array[None] if array.ndim == 2 else array)
    frame_shape = arrays[0].shape[-2:]
    for array in arrays:
        if array.shape[-2:] != frame_shape:
            raise AnalysisError("暗场各帧尺寸不一致")
    stack = np.concatenate(
        [array.reshape((-1, *frame_shape)) for array in arrays], axis=0
    )
    return stack.mean(axis=0)


def load_probe(
    run_dir: Path,
    row: dict[str, Any],
    origin_xy: tuple[int, int],
    crop: int,
    dark: np.ndarray | None,
    full_scale: float,
) -> Probe:
    """读一个探针的 ``crop × crop`` 窗口，按曝光归一，并算方差 / 饱和 / 能量标量。"""
    file_name = str(row.get("file", ""))
    if not file_name:
        raise AnalysisError(f"manifest 行缺少 file: label={row.get('label')!r}")
    path = run_dir / file_name
    if not path.is_file():
        raise AnalysisError(f"探针文件不存在: {path}")
    with np.load(path) as state:
        if "raw_frames" not in state.files:
            raise AnalysisError(f"{path}: 缺少 raw_frames")
        raw = np.asarray(state["raw_frames"], dtype=np.float64)
    if raw.ndim != 3:
        raise AnalysisError(
            f"{path}: raw_frames 维度应为 (frames, H, W)，实得 {raw.shape}"
        )

    x0, y0 = int(origin_xy[0]), int(origin_xy[1])
    if raw.shape[1] < y0 + crop or raw.shape[2] < x0 + crop:
        raise AnalysisError(
            f"{path}: 窗口越界 crop_origin_xy=({x0}, {y0}) crop={crop} "
            f"超出 frame shape={raw.shape[1:]}"
        )
    try:
        exposure_ms = float(row.get("exposure_ms", 0.0))
    except (TypeError, ValueError) as exc:
        raise AnalysisError(
            f"manifest 行 exposure_ms 非法: {row.get('exposure_ms')!r}"
        ) from exc
    if not math.isfinite(exposure_ms) or exposure_ms <= 0.0:
        raise AnalysisError(f"manifest 行 exposure_ms 必须为正: {exposure_ms}")

    box = raw[:, y0 : y0 + crop, x0 : x0 + crop] / exposure_ms
    # 逐帧窗口以 float32 留存：430 帧 × 128² × 4 B ≈ 28 MB/run，可控；
    # 均值/方差仍用 float64 的 box，保证旧字段逐位不变。
    frame_windows = box.astype(np.float32, copy=True)
    mean = box.mean(axis=0)
    var_of_mean = (
        box.var(axis=0, ddof=1) / box.shape[0] if box.shape[0] > 1 else np.zeros_like(mean)
    )

    threshold = max(float(full_scale) - 1.0, 1.0)
    saturated_fraction = float(np.mean(np.any(raw >= threshold, axis=0)))

    window_counts = raw[:, y0 : y0 + crop, x0 : x0 + crop].mean(axis=0)
    if dark is not None:
        if dark.shape[0] < raw.shape[1] or dark.shape[1] < raw.shape[2]:
            raise AnalysisError(
                f"暗场 shape={dark.shape} 小于相机帧 shape={raw.shape[1:]}"
            )
        window_counts = window_counts - dark[y0 : y0 + crop, x0 : x0 + crop]
        full_counts = raw.mean(axis=0) - dark
    else:
        full_counts = raw.mean(axis=0)
    window_sum_rate = float(window_counts.sum() / exposure_ms)
    full_sum_rate = float(full_counts.sum() / exposure_ms)

    weights = np.clip(mean - np.percentile(mean, 5.0), 0.0, None)
    total = float(weights.sum())
    centroid: tuple[float, float] | None = None
    if total > 0.0:
        yy, xx = np.mgrid[:crop, :crop]
        centroid = (
            float((weights * xx).sum() / total),
            float((weights * yy).sum() / total),
        )
    return Probe(
        label=str(row.get("label", "")),
        file=file_name,
        exposure_ms=exposure_ms,
        mean=mean,
        var_of_mean=var_of_mean,
        saturated_fraction=saturated_fraction,
        window_sum_rate=window_sum_rate,
        full_sum_rate=full_sum_rate,
        centroid_xy=centroid,
        n_frames=int(raw.shape[0]),
        frame_windows=frame_windows,
    )


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    """保留脚本名；两图任一为零图时返回 ``nan``。"""
    return cosine(left, right)


def _robust_block_metric(
    probes: list[Probe], signs: list[float], pred: np.ndarray, pred_energy: float
) -> dict[str, Any] | None:
    """帧级鲁棒加权的并列估计；没有逐帧窗口时返回 ``None``。

    权重只用于新增字段；调用方的 ``diff`` / ``beta`` 等旧口径仍走等权均值。
    """
    if any(probe.frame_windows is None for probe in probes):
        return None
    weighted_means: list[np.ndarray] = []
    weighted_var_of_mean: list[np.ndarray] = []
    weights_by_probe: list[list[float]] = []
    n_downweighted = 0
    for probe in probes:
        windows = np.asarray(probe.frame_windows, dtype=np.float64)
        result = robust_frame_weights(windows)
        weights = np.asarray(result["weights"], dtype=np.float64)
        n_downweighted += int(result["n_downweighted"])
        total = float(weights.sum())
        center = np.average(windows, axis=0, weights=weights)
        deviation = windows - center
        # 有效样本数：(Σw)² / Σw²，等权时退化为 n_frames。
        effective_n = total**2 / float(np.square(weights).sum())
        variance_of_mean = (
            np.sum(weights[:, None, None] * np.square(deviation), axis=0)
            / total
            / effective_n
            if effective_n > 0.0
            else np.zeros_like(center)
        )
        weighted_means.append(center)
        weighted_var_of_mean.append(variance_of_mean)
        weights_by_probe.append([float(value) for value in weights])

    plus = np.mean(
        [mean for mean, sign in zip(weighted_means, signs) if sign > 0], axis=0
    )
    minus = np.mean(
        [mean for mean, sign in zip(weighted_means, signs) if sign < 0], axis=0
    )
    robust_diff = plus - minus
    robust_var = np.mean(weighted_var_of_mean, axis=0)
    robust_noise_rms = float(np.sqrt(np.mean(robust_var)))
    robust_diff_rms = float(np.sqrt(np.mean(robust_diff**2)))
    robust_beta = (
        float(robust_diff.ravel() @ pred.ravel() / pred_energy)
        if pred_energy > 0.0
        else float("nan")
    )
    return {
        "beta_robust": robust_beta,
        "diff_snr_robust": (
            robust_diff_rms / robust_noise_rms if robust_noise_rms > 0.0 else float("nan")
        ),
        "cosine_robust": _cosine(robust_diff, pred),
        "noise_rms_robust": robust_noise_rms,
        "frame_weights": weights_by_probe,
        "n_downweighted_frames": n_downweighted,
        "robust_note": (
            "逐帧窗口sum/peak相对中位数的3σ MAD下权；仅新字段，旧等权口径不变"
        ),
    }


def block_metric(
    probes: list[Probe], labels: list[str], predicted: np.ndarray
) -> dict[str, Any]:
    """4 个探针 → 差分 / 噪声 / SNR / 余弦 / β / 饱和（差分方向固定 ``(+ - - +)``）。"""
    signs = [1.0 if label.endswith("+") else -1.0 for label in labels]
    plus = np.mean([probe.mean for probe, sign in zip(probes, signs) if sign > 0], axis=0)
    minus = np.mean(
        [probe.mean for probe, sign in zip(probes, signs) if sign < 0], axis=0
    )
    diff = plus - minus
    diff_var = np.mean([probe.var_of_mean for probe in probes], axis=0)

    diff_rms = float(np.sqrt(np.mean(diff**2)))
    noise_rms = float(np.sqrt(np.mean(diff_var)))
    diff_snr = diff_rms / noise_rms if noise_rms > 0.0 else float("nan")

    pred = np.asarray(predicted, dtype=np.float64)
    try:
        pred = pred.reshape(diff.shape)
    except ValueError as exc:
        raise AnalysisError(
            f"predicted_diff 形状 {np.asarray(predicted).shape} 与窗口 {diff.shape} 不符"
        ) from exc
    pred_energy = float(pred.ravel() @ pred.ravel())
    beta = float(diff.ravel() @ pred.ravel() / pred_energy) if pred_energy > 0 else float("nan")
    shared_ratio = amplitude_ratio(pred, diff)

    # ---- issue #260：以下全是新增字段，上面的旧口径逐位保持 ----
    cosine_value = _cosine(diff, pred)
    interval = beta_confidence_interval(diff, pred, diff_var)
    ci_state = classify_beta_interval(
        interval["beta_ci_low"], interval["beta_ci_high"], THRESHOLDS["beta_range"]
    )
    gate = template_consistency_gate(
        diff, pred, beta, cosine_value, cosine_min=THRESHOLDS["cosine_min"]
    )
    beta_state = resolve_beta_state(
        template_valid=gate["valid"],
        ci_state=ci_state,
        diff_snr=diff_snr,
        snr_min=THRESHOLDS["diff_snr_min"],
    )
    frames_per_probe = min((probe.n_frames for probe in probes), default=0)
    budget: dict[str, Any] | None
    if math.isfinite(diff_snr) and diff_snr > 0.0 and frames_per_probe > 0:
        budget = frame_budget(
            current_snr=diff_snr,
            target_snr=THRESHOLDS["diff_snr_min"],
            frames_per_probe=frames_per_probe,
        )
    else:
        budget = {
            "available": False,
            "reason": "diff_snr 非正/非有限，无法按 SNR∝√n 估计帧预算",
        }
    robust = _robust_block_metric(probes, signs, pred, pred_energy)

    return {
        "status": "ok",
        "diff_rms": diff_rms,
        "noise_rms": noise_rms,
        "diff_snr": diff_snr,
        "cosine_vs_predicted": cosine_value,
        "beta": beta,
        # issue #260 新增（旧 beta / cosine 保持不变）
        "beta_ci_low": interval["beta_ci_low"],
        "beta_ci_high": interval["beta_ci_high"],
        "beta_ci_width": interval["beta_ci_width"],
        "beta_se": interval["beta_se"],
        "beta_ci_z": interval["beta_ci_z"],
        "beta_ci_level": ESTIMATOR_CONFIG["beta_ci_level"],
        "beta_ci_state": ci_state,
        "template_gate": gate,
        "beta_state": beta_state,
        "frame_budget": budget,
        "robust_estimate": robust,
        "amplitude_ratio": shared_ratio["amplitude_ratio"],
        "relative_amplitude_error": shared_ratio["relative_amplitude_error"],
        "predicted_diff_rms": float(np.sqrt(np.mean(pred**2))),
        "saturated_fraction": max(probe.saturated_fraction for probe in probes),
        "probe_labels": list(labels),
        "probe_files": [probe.file for probe in probes],
        "exposure_ms": [probe.exposure_ms for probe in probes],
        "n_frames": int(sum(probe.n_frames for probe in probes)),
    }


def _amp_range_reasons(
    name: str, amp: float, entry: dict[str, Any], thresholds: dict[str, Any]
) -> list[str]:
    """一个（方向, 幅值, 块）条目的逐项不过原因（中文）。"""
    reasons: list[str] = []
    if entry.get("status") != "ok":
        return [f"{name} @ {amp:.3f} rad 块 {entry.get('block')}: 探针不齐"]
    tag = f"{name} @ {amp:.3f} rad 块 {entry.get('block')}"
    snr = entry.get("diff_snr")
    if snr is None or not math.isfinite(float(snr)) or float(snr) < thresholds["diff_snr_min"]:
        reasons.append(f"{tag}: diff_snr {snr} < {thresholds['diff_snr_min']}")
    cosine = entry.get("cosine_vs_predicted")
    if cosine is None or not math.isfinite(float(cosine)) or float(cosine) < thresholds["cosine_min"]:
        reasons.append(f"{tag}: cosine {cosine} < {thresholds['cosine_min']}")
    beta = entry.get("beta")
    low, high = thresholds["beta_range"]
    beta_state = entry.get("beta_state")
    if beta_state is None:
        # 兼容没有新字段的历史条目：保持原点值口径，便于并列对比。
        if beta is None or not math.isfinite(float(beta)) or not low <= float(beta) <= high:
            reasons.append(f"{tag}: β {beta} 超出 [{low}, {high}]")
    elif beta_state == "template_mismatch":
        gate = entry.get("template_gate") or {}
        detail = "、".join(str(item) for item in gate.get("reasons") or [])
        reasons.append(
            f"{tag}: 模板失配，β 无效（{detail}；"
            "疑似 L2 体制改变，上报硬件排查）"
        )
    elif beta_state == "low_confidence":
        budget = entry.get("frame_budget") or {}
        need = (
            f"；帧预算每探针 {budget['frames_per_probe_now']}→"
            f"{budget['frames_per_probe_required']} 帧"
            if budget.get("available")
            else ""
        )
        reasons.append(
            f"{tag}: β 低置信，待加帧（diff_snr {entry.get('diff_snr')} < "
            f"{thresholds['diff_snr_min']}{need}）；不用 β 点值直接判负"
        )
    elif beta_state == "outside":
        reasons.append(
            f"{tag}: β 95% CI [{_fmt_fixed(entry.get('beta_ci_low'), 3)}, "
            f"{_fmt_fixed(entry.get('beta_ci_high'), 3)}] 整体在 [{low}, {high}] 外"
        )
    # beta_state == "inside" → β 判据通过，不写原因。
    if float(entry.get("saturated_fraction", 0.0)) > thresholds["saturated_fraction_max"]:
        reasons.append(
            f"{tag}: saturated_fraction {entry['saturated_fraction']:.4f} > "
            f"{thresholds['saturated_fraction_max']}"
        )
    return reasons


def summarise_direction(
    name: str,
    amps: list[float],
    blocks: dict[tuple[str, float, int], BlockData],
    predicted: np.ndarray,
    design_amp: float,
    amp_bounds: tuple[float, float],
    reference_drift_ok: bool,
    reference_reasons: list[str],
) -> dict[str, Any]:
    """合并一个方向的各档幅值：逐块指标 + 逐档汇总 + 冻结判据下的可用性。"""
    low, high = amp_bounds
    amp_entries: list[dict[str, Any]] = []
    outside_entries: list[dict[str, Any]] = []
    direction_reasons: list[str] = []

    for amp in sorted(amps):
        outside = not low <= amp <= high
        cell_blocks = sorted(
            block
            for (cell_name, cell_amp, block) in blocks
            if cell_name == name and math.isclose(cell_amp, amp, abs_tol=1e-9)
        )
        if not cell_blocks:
            missing = {
                "amp_rad": amp,
                "outside_verified_range": outside,
                "status": "missing",
                "blocks": [],
                "reasons": [f"{name} @ {amp:.3f} rad: 无数据"],
                "encoding_compression_factor": _ENCODING_CONTEXT.get().factor(name, amp),
                "slm_physical_two_pi_gray": _ENCODING_CONTEXT.get().physical_two_pi_gray,
            }
            amp_entries.append(missing)
            if not outside:
                direction_reasons.extend(missing["reasons"])
            continue
        # SLM 编码回绕不是线性相位：设计幅值与本档幅值的有效相位差 RMS 不同，
        # 线性外推 pred × amp/design_amp 需再乘压缩因子 fac = k(amp)/k(design)。
        # 余弦判据不受影响（正标量因子），只改 β 的尺度。
        encoding = _ENCODING_CONTEXT.get()
        fac = float(encoding.factor(name, amp))
        if not math.isfinite(fac) or fac <= 0.0:
            fac = 1.0
        scale = amp / design_amp if design_amp > 0 else 0.0
        pred = np.asarray(predicted, dtype=np.float64) * scale * fac
        block_entries = []
        for block in cell_blocks:
            data = blocks[(name, amp, block)]
            entry = block_metric(data.probes, data.labels, pred)
            entry["block"] = block
            block_entries.append(entry)

        ok_entries = [entry for entry in block_entries if entry.get("status") == "ok"]
        reasons = [
            reason
            for entry in block_entries
            for reason in _amp_range_reasons(name, amp, entry, THRESHOLDS)
        ]

        two_block_cosine = None
        two_block_ratio = None
        if len(ok_entries) >= 2:
            first, second = ok_entries[0], ok_entries[1]
            two_block_cosine = _cosine(
                _block_diff(blocks[(name, amp, cell_blocks[0])]),
                _block_diff(blocks[(name, amp, cell_blocks[1])]),
            )
            rms_a = float(first["diff_rms"])
            rms_b = float(second["diff_rms"])
            # 比值取「后一块 / 前一块」：门限 [0.7, 1.4] 即后块 RMS 落在前块的
            # 70%–140% 之间，与预注册口径逐字一致。
            if rms_a > 0.0:
                two_block_ratio = rms_b / rms_a
            if (
                two_block_cosine is None
                or not math.isfinite(two_block_cosine)
                or two_block_cosine < THRESHOLDS["two_block_cosine_min"]
            ):
                reasons.append(
                    f"{name} @ {amp:.3f} rad: two_block_cosine {two_block_cosine} "
                    f"< {THRESHOLDS['two_block_cosine_min']}"
                )
            low_ratio, high_ratio = THRESHOLDS["two_block_rms_ratio_range"]
            if (
                two_block_ratio is None
                or not low_ratio <= two_block_ratio <= high_ratio
            ):
                reasons.append(
                    f"{name} @ {amp:.3f} rad: two_block_rms_ratio {two_block_ratio} "
                    f"超出 [{low_ratio}, {high_ratio}]"
                )
        else:
            reasons.append(f"{name} @ {amp:.3f} rad: 块数不足，两块一致性不可判定")

        entry = {
            "amp_rad": amp,
            "outside_verified_range": outside,
            "scale_vs_design_amp": scale,
            "encoding_compression_factor": fac,
            "slm_physical_two_pi_gray": encoding.physical_two_pi_gray,
            "n_blocks": len(ok_entries),
            "beta_median": _median([item.get("beta") for item in ok_entries]),
            "cosine_median": _median(
                [item.get("cosine_vs_predicted") for item in ok_entries]
            ),
            "snr_median": _median([item.get("diff_snr") for item in ok_entries]),
            "two_block_cosine": two_block_cosine,
            "two_block_rms_ratio": two_block_ratio,
            "saturated_fraction_max": max(
                (float(item.get("saturated_fraction", 0.0)) for item in ok_entries),
                default=None,
            ),
            "diff_rms_median": _median([item.get("diff_rms") for item in ok_entries]),
            # issue #260：并列新口径汇总（不动 beta_median 等旧字段）
            "beta_ci_low_median": _median(
                [item.get("beta_ci_low") for item in ok_entries]
            ),
            "beta_ci_high_median": _median(
                [item.get("beta_ci_high") for item in ok_entries]
            ),
            "beta_state_counts": {
                state: sum(
                    1 for item in ok_entries if item.get("beta_state") == state
                )
                for state in ("inside", "low_confidence", "outside", "template_mismatch")
            },
            "template_mismatch_blocks": [
                item.get("block")
                for item in ok_entries
                if item.get("beta_state") == "template_mismatch"
            ],
            "frame_budget_median_per_probe": _median(
                [
                    (item.get("frame_budget") or {}).get("frames_per_probe_required")
                    for item in ok_entries
                    if (item.get("frame_budget") or {}).get("available")
                ]
            ),
            "blocks": block_entries,
            "reasons": reasons,
            "outside_range_note": (
                "幅值超出设计 amp_bounds_rad：仅描述，不进入方向可用性判定"
                if outside
                else None
            ),
        }
        amp_entries.append(entry)
        if outside:
            outside_entries.append(entry)
        else:
            direction_reasons.extend(reasons)

    in_range = [entry for entry in amp_entries if not entry["outside_verified_range"]]
    if not in_range:
        direction_reasons.append(f"{name}: 没有落在 amp_bounds_rad 内的幅值")
    if not reference_drift_ok:
        direction_reasons.extend(reference_reasons)

    usable = bool(in_range) and not direction_reasons
    return {
        "name": name,
        "design_amp_rad": design_amp,
        "amp_bounds_rad": [low, high],
        "gradient_usable": usable,
        "reasons": sorted(set(direction_reasons)),
        "beta_sequence": [
            {
                "amp_rad": entry["amp_rad"],
                "beta_median": entry.get("beta_median"),
                "outside_verified_range": entry["outside_verified_range"],
                # issue #260：新口径并列，不改变上面的旧点估计序列
                "beta_ci_low_median": entry.get("beta_ci_low_median"),
                "beta_ci_high_median": entry.get("beta_ci_high_median"),
                "beta_state_counts": entry.get("beta_state_counts"),
            }
            for entry in amp_entries
        ],
        "beta_state_counts": {
            state: sum(
                int(entry.get("beta_state_counts", {}).get(state, 0))
                for entry in amp_entries
            )
            for state in ("inside", "low_confidence", "outside", "template_mismatch")
        },
        "l2_probe": {
            "template_mismatch_amps": [
                entry["amp_rad"]
                for entry in amp_entries
                if entry.get("template_mismatch_blocks")
            ],
            "note": (
                "模板失配是 L2（调制体制改变）探针，只上报硬件排查；"
                "不为此调整任何冻结阈值"
            ),
        },
        "amps": amp_entries,
        "outside_range": outside_entries,
        "note": (
            "β 只描述本会话、本幅值区间；本文件不推断「β 非线性成立」，"
            "也不据此给串扰强度结论"
        ),
    }


def _block_diff(data: Any) -> np.ndarray:
    """取一块的差分图（``BlockData`` 保留供两块一致性用）。"""
    return np.asarray(data.diff, dtype=np.float64)


def reference_drift(
    references: dict[str, Probe],
    start_label: str,
    tol_px: float,
    px_scale_to_design: float = 1.0,
) -> dict[str, Any]:
    """参考漂移：各参考相对 ``reference_start`` 的质心位移与差分 RMS 比。

    ``px_scale_to_design`` 把采集帧原生像素换算到冻结设计单位的像素
    （run8 半分辨率帧 = 2 原生 px / 1 设计 px）。门限 ``tol_px`` 始终是
    冻结设计单位的 1 px，不随帧尺度改动；缺省 1.0 时输出逐字节不变。
    """
    start = references.get(start_label)
    if start is None:
        missing = {
            "reference_start": start_label,
            "tol_px": tol_px,
            "drift_ok": False,
            "reasons": [f"缺少 {start_label}，参考漂移不可判定"],
            "entries": [],
        }
        if px_scale_to_design != 1.0:
            missing["px_scale_to_design"] = px_scale_to_design
        return missing
    start_rms = float(np.sqrt(np.mean(start.mean**2)))
    entries: list[dict[str, Any]] = []
    worst_shift = 0.0
    reasons: list[str] = []
    for label in sorted(references):
        if label == start_label:
            continue
        probe = references[label]
        shift = None
        if start.centroid_xy is not None and probe.centroid_xy is not None:
            shift_native = float(
                math.hypot(
                    probe.centroid_xy[0] - start.centroid_xy[0],
                    probe.centroid_xy[1] - start.centroid_xy[1],
                )
            )
            # 原生 px → 冻结设计 px；门限仍以设计单位判定，不放宽也不加严。
            shift = shift_native * px_scale_to_design
            worst_shift = max(worst_shift, shift)
        diff_rms = float(np.sqrt(np.mean((probe.mean - start.mean) ** 2)))
        ratio = diff_rms / start_rms if start_rms > 0 else None
        entry = {
            "label": label,
            "centroid_xy": probe.centroid_xy,
            "shift_px": shift,
            "diff_rms": diff_rms,
            "diff_rms_ratio": ratio,
        }
        if px_scale_to_design != 1.0 and shift is not None:
            entry["shift_px_native"] = shift_native
        entries.append(entry)
        if shift is None:
            reasons.append(f"{label}: 窗口无光，质心不可判定")
        elif shift > tol_px:
            reasons.append(f"{label}: 质心位移 {shift:.2f} px > 容限 {tol_px:.2f} px")
    drift_doc = {
        "reference_start": start_label,
        "reference_start_centroid_xy": start.centroid_xy,
        "tol_px": tol_px,
        "worst_shift_px": worst_shift,
        "drift_ok": not reasons,
        "reasons": reasons,
        "entries": entries,
    }
    if px_scale_to_design != 1.0:
        drift_doc["px_scale_to_design"] = px_scale_to_design
        drift_doc["unit_note"] = (
            f"shift_px / worst_shift_px 已乘 {px_scale_to_design:g} "
            "换算到冻结设计 px；entries[*].shift_px_native 为采集帧原生 px；"
            f"tol_px={tol_px:g} 始终是冻结设计 px，未放宽"
        )
    return drift_doc


def net_energy_segment(
    blocks: dict[tuple[str, float, int], BlockData],
    references: dict[str, Probe],
    dark_available: bool,
) -> dict[str, Any]:
    """能量段：有同曝光暗场才给 ``F0`` / ``M0`` / ``S0`` 三元组（单位 counts/ms）。"""
    if not dark_available:
        return {
            "available": False,
            "reason": "未提供同曝光暗场",
            "how_to": (
                "遮挡光路后跑 scripts/slm/capture_dark_flat_baselines.py "
                "--condition dark（同一曝光档），再用 --dark 传入"
            ),
        }
    start = references.get("reference_start")
    if start is None:
        return {"available": False, "reason": "缺少 reference_start，F0 不可判定"}
    if start.window_sum_rate <= 0.0:
        return {
            "available": False,
            "reason": f"F0 ≤ 0（窗内暗减能量 {start.window_sum_rate:.6g} counts/ms）",
        }

    # Probe.mean / BlockData.diff 已经暗减并按曝光归一，故以 1 ms 传入纯函数。
    reference = dict(
        reference_intensity=start.mean,
        reference_exposure_ms=1.0,
        reference_dark=0.0,
        full_frame=np.array([[start.full_sum_rate]]),
        full_frame_exposure_ms=1.0,
        dark_full_frame=0.0,
    )
    per_block = []
    for (name, amp, block), data in sorted(blocks.items()):
        segment = core_net_energy_segment(data.diff, 1.0, 0.0, **reference)
        per_block.append(
            {
                "name": name,
                "amp_rad": amp,
                "block": block,
                "M0": segment["M0"],
                "M0_over_F0": segment["M0"] / start.window_sum_rate,
            }
        )
    sources = core_net_energy_segment(
        np.zeros_like(start.mean), 1.0, 0.0, **reference
    )
    return {
        "available": True,
        "unit": "counts/ms",
        "window": {
            "name": "analysis_crop",
            "origin_xy": None,
            "crop": int(start.mean.shape[0]),
        },
        "sources": {
            "analysis_crop": "reference_start.mean / BlockData.diff",
            "full_frame": "reference_start.full_sum_rate",
            "dark": "load_probe 同曝光暗场（已进入净 counts/ms）",
        },
        "F0": {
            "value": sources["F0"],
            "denominator": "F0",
            "window": "analysis_crop",
            "unit": "counts/ms",
            "definition": "平相位同窗能量（reference_start，暗减）",
        },
        "S0": {
            "value": sources["S0"],
            "denominator": "S0",
            "window": "full_frame",
            "unit": "counts/ms",
            "definition": "平相位全光量（reference_start 全帧，暗减）",
        },
        "M0": {
            "definition": "同方向 ± 差分在 analysis_crop 内的净积分（ABBA 可动信号）",
            "window": "analysis_crop",
            "unit": "counts/ms",
        },
        "per_block": per_block,
        "caveat": (
            "M0 是差分净积分，不是衍射效率分子；F0 / M0 / S0 三个分母不可互换"
        ),
    }


def analyse(
    run_dir: Path,
    design_path: Path,
    *,
    dark_path: Path | None = None,
    origin_xy: tuple[int, int] | None = None,
    crop: int | None = None,
    full_scale: float | None = None,
    ref_shift_tol_px: float = 1.0,
    template_downsample: int = 1,
    downsample_mode: str = "mean",
) -> dict[str, Any]:
    """读一个采集目录，输出逐块 / 逐档 / 逐方向判读与能量的完整文档。

    ``template_downsample`` 只在观测帧相对设计帧整体整数缩小时使用
    （run8 = run7 的 1/2 尺度）；缺省 1 即为冻结脚本的逐字节行为。
    """
    design, predicted, design_amp = load_design(design_path)
    template_shape_design = [int(v) for v in np.asarray(next(iter(predicted.values()))).shape]
    predicted = downsample_predicted(predicted, template_downsample, downsample_mode)
    template_shape_used = [int(v) for v in np.asarray(next(iter(predicted.values()))).shape]
    rows = load_manifest(run_dir)
    physical_gray, physical_gray_source = resolve_slm_physical_two_pi_gray(run_dir, rows)
    encoding = build_encoding_context(design, physical_gray, physical_gray_source)
    full_scale, full_scale_source = resolve_full_scale(run_dir, full_scale)
    crop = int(crop if crop is not None else design.get("crop", 0))
    if crop <= 0:
        raise AnalysisError("crop 必须是正整数")
    origin = (
        (int(origin_xy[0]), int(origin_xy[1]))
        if origin_xy is not None
        else (int(design["crop_origin_xy"][0]), int(design["crop_origin_xy"][1]))
    )
    dark = load_dark(dark_path) if dark_path is not None else None

    grouped: dict[tuple[str, float, int], dict[int, dict[str, Any]]] = {}
    references: dict[str, Probe] = {}
    foreign: list[str] = []
    probe_cache: dict[str, Probe] = {}

    for row in rows:
        label = str(row.get("label", ""))
        parsed = parse_label(label)
        if parsed is None:
            if label.startswith("reference"):
                if label not in probe_cache:
                    probe_cache[label] = load_probe(
                        run_dir, row, origin, crop, dark, full_scale
                    )
                references[label] = probe_cache[label]
            elif label.startswith("ramp_"):
                continue  # 标定斜坡只用于曝光/光路证据，不参与方向判读
            elif label:
                foreign.append(label)
            continue
        grouped.setdefault(
            (str(parsed["name"]), float(parsed["amp"]), int(parsed["block"])), {}
        )[int(parsed["step"])] = row

    blocks: dict[tuple[str, float, int], BlockData] = {}
    incomplete: list[str] = []
    for (name, amp, block), steps in grouped.items():
        if sorted(steps) != list(range(len(SIGN_PATTERN))):
            incomplete.append(f"{name}@{amp:.3f}#b{block:02d}: 位数={sorted(steps)}")
            continue
        probes = [
            load_probe(
                run_dir, grouped[(name, amp, block)][step], origin, crop, dark, full_scale
            )
            for step in range(len(SIGN_PATTERN))
        ]
        labels = [probe.label for probe in probes]
        signs = [1.0 if label.endswith("+") else -1.0 for label in labels]
        plus = np.mean(
            [probe.mean for probe, sign in zip(probes, signs) if sign > 0], axis=0
        )
        minus = np.mean(
            [probe.mean for probe, sign in zip(probes, signs) if sign < 0], axis=0
        )
        blocks[(name, amp, block)] = BlockData(
            name=name,
            amp=amp,
            block=block,
            diff=plus - minus,
            diff_var=np.mean([probe.var_of_mean for probe in probes], axis=0),
            n_probes=len(probes),
            n_frames=int(sum(probe.n_frames for probe in probes)),
            labels=labels,
            probes=probes,
        )

    drift = reference_drift(
        references, "reference_start", ref_shift_tol_px, px_scale_to_design=float(template_downsample)
    )
    bounds_doc = design.get("amp_bounds_rad", [0.03, 0.10])
    bounds = (float(bounds_doc[0]), float(bounds_doc[1]))

    names = sorted({name for (name, _amp, _block) in blocks} | set(design_amp))
    amps_by_name: dict[str, list[float]] = {}
    for (name, amp, _block) in blocks:
        known = amps_by_name.setdefault(name, [])
        if not any(math.isclose(amp, value, abs_tol=1e-9) for value in known):
            known.append(amp)

    directions: list[dict[str, Any]] = []
    token = _ENCODING_CONTEXT.set(encoding)
    try:
        for name in names:
            if name not in amps_by_name:
                continue
            if name not in design_amp or name not in predicted:
                raise AnalysisError(f"设计里没有方向 {name} 的幅值或预测差分")
            directions.append(
                summarise_direction(
                    name,
                    amps_by_name[name],
                    blocks,
                    predicted[name],
                    design_amp[name],
                    bounds,
                    bool(drift["drift_ok"]),
                    list(drift["reasons"]),
                )
            )
    finally:
        _ENCODING_CONTEXT.reset(token)

    net_energy = net_energy_segment(blocks, references, dark is not None)
    if net_energy.get("available") and net_energy.get("window") is not None:
        net_energy["window"]["origin_xy"] = [origin[0], origin[1]]

    usable = [entry["name"] for entry in directions if entry["gradient_usable"]]
    unusable = {
        entry["name"]: entry["reasons"]
        for entry in directions
        if not entry["gradient_usable"]
    }
    outside = [
        {"name": entry["name"], **amp_entry}
        for entry in directions
        for amp_entry in entry["outside_range"]
    ]

    document: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at_utc": _utc_now(),
        "run": str(run_dir),
        "design": str(design_path),
        "origin_xy": [origin[0], origin[1]],
        "crop": crop,
        "full_scale": float(full_scale),
        "full_scale_source": full_scale_source,
        "slm_encoding": {
            "physical_two_pi_gray": encoding.physical_two_pi_gray,
            "physical_two_pi_gray_source": encoding.physical_two_pi_gray_source,
            "encoding_max_gray": encoding.encoding_max_gray,
            "rms_z_by_direction": encoding.rms_z,
            "note": (
                "pred = predicted_diff × amp/design_amp × fac; "
                "fac = k(amp)/k(design_amp)，k(a)=rms(d_enc(a))/(2·a·rms(z))，"
                "d_enc 取主值 (-π, π]。余弦判据不受正标量影响。"
            ),
        },
        "thresholds": THRESHOLDS,
        "estimator_config": ESTIMATOR_CONFIG,
        "manifest": {
            "probes": len(rows),
            "blocks": len(blocks),
            "incomplete_blocks": incomplete,
            "foreign_labels": sorted(set(foreign)),
        },
        "reference_drift": drift,
        "directions": directions,
        "net_energy": net_energy,
        "summary": {
            "gradient_usable_directions": usable,
            "unusable_directions": unusable,
            "outside_verified_range": outside,
            "not_judgeable": [
                "β 只描述本会话、本幅值区间的序列；不得写「β 非线性成立」",
                "照明覆盖不足的探针不能判定串扰强度，只能写「不能判定」",
                (
                    "无同曝光暗场时能量段 available=false，不得默认 0 或套历史值"
                    if not net_energy.get("available")
                    else "能量段按 F0 / M0 / S0 命名分母；三者不可互换"
                ),
            ],
        },
    }
    if template_downsample != 1:
        document["template_downsample"] = {
            "factor": template_downsample,
            "mode": downsample_mode,
            "predicted_shape_design": template_shape_design,
            "predicted_shape_used": template_shape_used,
            "crop_matches_template": template_shape_used[-2:] == [crop, crop],
            "note": (
                "模板按整数因子降采样到观测帧尺度（不插值），判据与门限不变；"
                "mean 为 binning 盒平均口径，decimate 为抽点敏感性对照。"
            ),
        }
    return document


def render_markdown(document: dict[str, Any]) -> str:
    """把判读文档渲染成中文 Markdown：表格 + 每方向结论 + 不可判定条。"""
    lines: list[str] = [
        "# 同方向多幅值 ABBA 判读",
        "",
        f"- run: `{document['run']}`",
        f"- design: `{document['design']}`",
        f"- crop: {document['crop']} @ origin_xy={document['origin_xy']}",
        f"- 满量程: {document['full_scale']:g}（饱和阈值 = 满量程 − 1；"
        f"来源 {document.get('full_scale_source', 'unknown')}）",
        f"- 生成时间: {document['generated_at_utc']}",
    ]
    if "template_downsample" in document:
        meta = document["template_downsample"]
        lines.extend(
            [
                f"- 模板降采样: factor={meta['factor']} mode={meta['mode']} "
                f"shape {meta['predicted_shape_design']} → {meta['predicted_shape_used']}"
                f"（crop={document['crop']}）",
                f"- 漂移换算: ×{document['reference_drift'].get('px_scale_to_design', 1):g} "
                "原生 px → 冻结设计 px；门限仍为冻结设计单位 1 px，未放宽",
            ]
        )
    lines.extend(
        [
        "",
        "## 冻结判据",
        "",
        "| 项 | 门限 |",
        "|---|---|",
        f"| diff_snr | ≥ {THRESHOLDS['diff_snr_min']} |",
        f"| cosine | ≥ {THRESHOLDS['cosine_min']} |",
        f"| β | ∈ [{THRESHOLDS['beta_range'][0]}, {THRESHOLDS['beta_range'][1]}] |",
        (
            "| 两块一致 | cosine ≥ "
            f"{THRESHOLDS['two_block_cosine_min']} 且 RMS 比 ∈ "
            f"[{THRESHOLDS['two_block_rms_ratio_range'][0]}, "
            f"{THRESHOLDS['two_block_rms_ratio_range'][1]}] |"
        ),
        f"| 饱和 | saturated_fraction = {THRESHOLDS['saturated_fraction_max']} |",
        f"| 参考漂移 | 质心位移 ≤ {document['reference_drift']['tol_px']:g} px |",
        "",
        "## issue #260 新口径（与冻结判据并列，旧点估计不变）",
        "",
        "- **β 解析 CI**：`Var(β̂)=σ²/‖pred‖²`，σ² 取 `diff_var` 窗内均值"
        "（即旧 `noise_rms²`）；双侧 95%，z=1.96。σ² 由整幅窗口的像素×帧池化，"
        "有效自由度远大于 30，t 分位与 1.96 差 <1%，故固定用正态分位。"
        "- **三态**（`beta_ci_state`）：",
        "",
        "| 状态 | 定义 | 处置 |",
        "|---|---|---|",
        "| `inside` | CI 整体落入 [0.75, 1.25] | β 判据通过 |",
        "| `low_confidence` | CI 跨 0.75 或 1.25 边界（或不可计算） | 低置信，待加帧，不判负 |",
        "| `outside` | CI 整体在 [0.75, 1.25] 外 | 高置信判负 |",
        "",
        "- **β 最终状态**（`beta_state`）：先过模板门，再看 SNR；SNR < 6.0 "
        "（冻结门限）一律 `low_confidence`，不用 β 点值直接判负。"
        "- **模板门**（`template_gate`）：cosine < 0.8（复用冻结门限，不为 run6 另设阈值）"
        "或残差与 pred 相关（最小二乘下 residual ⟂ pred 是恒等式，"
        "容差 0.1 仅防数值失控）→ β 标 `template_mismatch`、无效，"
        "作为 L2 体制改变探针上报硬件排查。"
        "- **鲁棒帧加权**：逐帧窗口 sum/peak 相对中位数的 MAD 偏离，"
        "`w=1/(1+(d/3)²)`（3σ 规则，固定常数）；只产新字段 `beta_robust_*`，"
        "旧等权点估计保持原样。"
        "- **帧预算**：逐帧噪声独立时 SNR ∝ √n，"
        "`n_target = n_now × (6/SNR_now)²`；仅作采集前预算，不事后救块。",
        "",
        "## 逐方向",
        "",
        ]
    )
    for direction in document["directions"]:
        lines.append(f"### {direction['name']}")
        lines.append("")
        lines.append(
            "| amp (rad) | 块 | diff_rms | noise_rms | diff_snr | cosine | β |"
            " β 95% CI | β 状态 | 两块余弦 | 两块RMS比 | 饱和 | 范围内 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for entry in direction["amps"]:
            for block in entry.get("blocks") or [{"block": "-"}]:
                ci_text = (
                    f"[{_fmt_fixed(block.get('beta_ci_low'), 3)}, "
                    f"{_fmt_fixed(block.get('beta_ci_high'), 3)}]"
                )
                lines.append(
                    "| {amp} | {block} | {dr} | {nr} | {snr} | {cos} | {beta} |"
                    " {ci} | {state} | {tbc} | {tbr} | {sat} | {inside} |".format(
                        amp=f"{entry['amp_rad']:.3f}",
                        block=block.get("block", "-"),
                        dr=_fmt_fixed(block.get("diff_rms")),
                        nr=_fmt_fixed(block.get("noise_rms")),
                        snr=_fmt_fixed(block.get("diff_snr"), 2),
                        cos=_fmt_fixed(block.get("cosine_vs_predicted"), 3),
                        beta=_fmt_fixed(block.get("beta"), 3),
                        ci=ci_text,
                        state=block.get("beta_state", "—"),
                        tbc=_fmt_fixed(entry.get("two_block_cosine"), 3),
                        tbr=_fmt_fixed(entry.get("two_block_rms_ratio"), 3),
                        sat=_fmt_fixed(block.get("saturated_fraction"), 4),
                        inside="否（超范围，单列）"
                        if entry["outside_verified_range"]
                        else "是",
                    )
                )
        lines.append("")
        verdict = "可用（gradient_usable=true）" if direction["gradient_usable"] else "不可用（gradient_usable=false）"
        lines.append(f"**结论：{verdict}**")
        if direction["reasons"]:
            for reason in direction["reasons"]:
                lines.append(f"- 未过：{reason}")
        betas = ", ".join(
            f"{item['amp_rad']:.3f}: {_fmt_fixed(item['beta_median'], 3)}"
            for item in direction["beta_sequence"]
        )
        lines.append(f"- β 序列（仅描述，不作非线性结论）：{betas}")
        lines.append("")

    drift = document["reference_drift"]
    lines.extend(["## 参考漂移", ""])
    lines.append(
        f"- drift_ok: {drift['drift_ok']}（容限 {drift['tol_px']:g} px，"
        f"最大位移 {_fmt_fixed(drift.get('worst_shift_px'), 3)} px）"
    )
    for entry in drift["entries"]:
        lines.append(
            f"- {entry['label']}: shift={_fmt_fixed(entry['shift_px'], 3)} px, "
            f"diff_rms_ratio={_fmt_fixed(entry['diff_rms_ratio'], 4)}"
        )
    for reason in drift.get("reasons", []):
        lines.append(f"- 未过：{reason}")
    lines.append("")

    energy = document["net_energy"]
    lines.extend(["## 能量段（net_energy）", ""])
    if energy.get("available"):
        lines.append(
            f"- 窗口: {energy['window']['name']} (crop={energy['window']['crop']}, "
            f"origin_xy={energy['window']['origin_xy']})，单位 {energy['unit']}"
        )
        lines.append(f"- F0 = {energy['F0']['value']:.6g} counts/ms（平相位同窗）")
        lines.append(f"- S0 = {energy['S0']['value']:.6g} counts/ms（平相位全帧）")
        lines.append(
            "| 方向 | amp | 块 | M0 (counts/ms) | M0/F0 |"
        )
        lines.append("|---|---|---|---|---|")
        for entry in energy["per_block"]:
            lines.append(
                f"| {entry['name']} | {entry['amp_rad']:.3f} | {entry['block']} | "
                f"{entry['M0']:.6g} | {entry['M0_over_F0']:.6g} |"
            )
        lines.append(f"- 限制：{energy['caveat']}")
    else:
        lines.append(f"- available=false：{energy['reason']}")
        if energy.get("how_to"):
            lines.append(f"- 补法：{energy['how_to']}")
    lines.append("")

    lines.extend(["## 不可判定 / 边界", ""])
    for note in document["summary"]["not_judgeable"]:
        lines.append(f"- {note}")
    for note in document["manifest"]["incomplete_blocks"]:
        lines.append(f"- 块不完整：{note}")
    for label in document["manifest"]["foreign_labels"]:
        lines.append(f"- 未识别标签：{label}")
    lines.append("")
    return "\n".join(lines)


def _fmt_fixed(value: Any, digits: int = 2) -> str:
    """数值格式化；实现委托 canonical fmt_general（``None`` / 非有限值写 ``—``）。"""
    return fmt_general(
        value, spec=f".{digits}f", missing_none="—", missing_nonfinite="—"
    )


def _synthetic_run(
    directory: Path,
    *,
    scale: float,
    shift_px: float = 0.0,
    amp: float = 0.03,
) -> tuple[Path, Path]:
    """合成一个与真实同形的采集目录 + 设计文件；返回（run, design）。"""
    directory.mkdir(parents=True, exist_ok=True)
    run = directory / "run"
    run.mkdir(parents=True, exist_ok=True)
    crop = 16
    origin = [2, 2]
    yy, xx = np.mgrid[:crop, :crop]

    def bump_at(dx: float) -> np.ndarray:
        """窗口内的平滑亮斑；``dx`` 让质心沿 x 平移，用于造参考漂移。"""
        return np.exp(-(((xx - 8.0 + dx) ** 2) + (yy - 8.0) ** 2) / 18.0)

    bump = bump_at(0.0)
    predicted = bump / float(np.sqrt(np.mean(bump**2))) * 40.0
    np.savez_compressed(
        directory / "design.npz",
        predicted_diff=predicted[None],
        direction_names=np.array(["E1"]),
    )
    (directory / "design.json").write_text(
        json.dumps(
            {
                "schema": "synthetic",
                "directions": [
                    {
                        "name": "E1",
                        "kind": "synthetic",
                        "amp_rad": 0.03,
                        "zernike_coefficients": [0.0] * 7,
                    }
                ],
                "crop_origin_xy": origin,
                "crop": crop,
                "amp_bounds_rad": [0.03, 0.10],
            }
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(20261201)
    rows: list[dict[str, Any]] = []
    base = np.full((24, 24), 128.0)

    def _write(label: str, sign: float, amount: np.ndarray) -> None:
        index = len(rows)
        frames = base + sign * amount + rng.normal(0.0, 2.0, size=(5, 24, 24))
        np.savez_compressed(run / f"sample_{index:04d}.npz", raw_frames=frames)
        rows.append(
            {
                "label": label,
                "file": f"sample_{index:04d}.npz",
                "exposure_ms": 1.0,
                "split": "test" if label.startswith("a") else "calibration",
            }
        )

    full = np.zeros((24, 24))
    full[origin[1] : origin[1] + crop, origin[0] : origin[0] + crop] = predicted * scale
    for block in (1, 2):
        for step, sign in enumerate(SIGN_PATTERN):
            padded = np.zeros((24, 24))
            padded[origin[1] : origin[1] + crop, origin[0] : origin[0] + crop] = (
                sign * full[origin[1] : origin[1] + crop, origin[0] : origin[0] + crop]
                / 2.0
            )
            _write(f"aE1_amp{amp:.3f}_b{block:02d}_p{step}_{'+' if sign > 0 else '-'}", 1.0, padded)

    def _reference_frame(dx: float) -> np.ndarray:
        """平相位参考帧：窗内亮斑，``dx`` 仅施加到中段/结束参考以造漂移。"""
        frame = np.zeros((24, 24))
        frame[origin[1] : origin[1] + crop, origin[0] : origin[0] + crop] = bump_at(dx) * 20.0
        return frame

    _write("reference_start", 1.0, _reference_frame(0.0))
    _write("reference_mid01", 1.0, _reference_frame(float(shift_px)))
    _write("reference_end", 1.0, _reference_frame(float(shift_px)))
    (run / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    return run, directory / "design.json"


def self_test() -> int:
    """合成 β=1 / β≈0.5 / 无暗场三种情形，校验判据、原因文本与产物写出。"""
    checks: list[str] = []
    with tempfile.TemporaryDirectory(prefix="amp_abba_analysis_selftest_") as tmp:
        root = Path(tmp)

        parsed = parse_label("aE1_amp0.030_b01_p2_+")
        assert parsed == {
            "name": "E1",
            "amp": 0.03,
            "block": 1,
            "step": 2,
            "sign": 1,
        }, parsed
        assert parse_label("dE1_b01_p0_+") is None
        assert parse_label("reference_mid01") is None
        checks.append("标签解析：aE1_amp0.030_b01_p2_+ → (E1, 0.03, 1, 2, +)")

        run_ok, design_ok = _synthetic_run(root / "ok", scale=1.0)
        document = analyse(run_ok, design_ok, dark_path=None, ref_shift_tol_px=1.0)
        direction = document["directions"][0]
        amp_entry = direction["amps"][0]
        assert direction["gradient_usable"] is True, direction["reasons"]
        assert abs(float(amp_entry["beta_median"]) - 1.0) < 0.05, amp_entry
        assert float(amp_entry["cosine_median"]) > 0.999, amp_entry
        assert document["net_energy"]["available"] is False
        checks.append(
            "β=1 / cosine=1：gradient_usable=true；无暗场时能量段 available=false"
        )
        first_ok = amp_entry["blocks"][0]
        assert first_ok["beta_state"] == "inside", first_ok
        assert first_ok["beta_ci_low"] < 1.0 < first_ok["beta_ci_high"]
        assert first_ok["template_gate"]["state"] == "ok"
        assert first_ok["robust_estimate"] is not None
        assert first_ok["frame_budget"]["frames_per_probe_required"] >= 1
        checks.append(
            "新字段：CI 三态 inside + 模板门 ok + 逐帧鲁棒加权 + 帧预算可用"
        )

        run_half, design_half = _synthetic_run(root / "half", scale=0.5)
        half = analyse(run_half, design_half, dark_path=None, ref_shift_tol_px=1.0)
        half_direction = half["directions"][0]
        half_entry = half_direction["amps"][0]
        assert half_direction["gradient_usable"] is False, half_direction["reasons"]
        assert abs(float(half_entry["beta_median"]) - 0.5) < 0.05, half_entry
        assert any("β" in reason for reason in half_direction["reasons"]), half_direction["reasons"]
        half_block = half_entry["blocks"][0]
        assert half_block["beta_ci_state"] == "outside", half_block
        assert half_block["beta_state"] == "outside", half_block
        checks.append("测量差分 ×0.5：β≈0.5，CI 三态 outside，原因含 β")

        run_shift, design_shift = _synthetic_run(root / "shift", scale=1.0, shift_px=3.0)
        shifted = analyse(run_shift, design_shift, ref_shift_tol_px=1.0)
        assert shifted["reference_drift"]["drift_ok"] is False
        assert any("质心位移" in reason for reason in shifted["reference_drift"]["reasons"])
        checks.append("参考质心偏移 3 px：reference_drift.drift_ok=false")

        out_json = root / "amplitude_abba_analysis.json"
        out_md = root / "amplitude_abba_analysis.md"
        out_json.write_text(
            json.dumps(jsonable(document), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        out_md.write_text(render_markdown(document), encoding="utf-8")
        assert out_json.is_file() and out_md.is_file()
        assert "gradient_usable" in out_md.read_text(encoding="utf-8")
        checks.append("产物：.json 与 .md 均可写出，Markdown 含方向结论")

    for line in checks:
        logger.info(f"self-test PASS: {line}")
    logger.info("self-test 全部通过，临时目录已删除")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """命令行：``--run``/``--design`` 为主路径，``--self-test`` 独立运行。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="采集目录（含 manifest.json）")
    parser.add_argument("--design", type=Path, help="方向设计 JSON（同名 .npz）")
    parser.add_argument("--dark", type=Path, default=None, help="同曝光暗场目录或 .npy")
    parser.add_argument(
        "--origin",
        nargs=2,
        type=int,
        default=None,
        metavar=("X", "Y"),
        help="窗口左上角（默认取设计 crop_origin_xy）",
    )
    parser.add_argument("--crop", type=int, default=None, help="窗口边长（默认取设计 crop）")
    parser.add_argument(
        "--out", type=Path, default=None, help="默认 <run>/amplitude_abba_analysis.json"
    )
    parser.add_argument(
        "--full-scale",
        type=float,
        default=None,
        help="饱和满量程；默认读 run 元数据 bit_depth（2^n−1），无元数据时 255",
    )
    parser.add_argument("--ref-shift-tol-px", type=float, default=1.0)
    parser.add_argument(
        "--template-downsample",
        type=int,
        default=1,
        help="predicted_diff 整数降采样因子（默认 1；run8 半分辨率帧用 2）",
    )
    parser.add_argument(
        "--downsample-mode",
        choices=("mean", "decimate"),
        default="mean",
        help="降采样方式：mean=盒平均（binning 口径），decimate=抽点 [::N]（敏感性对照）",
    )
    parser.add_argument("--self-test", action="store_true", help="用合成数据自检")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 入口；数据不匹配时返回 2 并给出一句清晰的错误。"""
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if args.run is None or args.design is None:
        logger.error("需要 --run 与 --design（或用 --self-test）")
        return 2

    try:
        document = analyse(
            args.run,
            args.design,
            dark_path=args.dark,
            origin_xy=(int(args.origin[0]), int(args.origin[1]))
            if args.origin is not None
            else None,
            crop=args.crop,
            full_scale=None if args.full_scale is None else float(args.full_scale),
            ref_shift_tol_px=float(args.ref_shift_tol_px),
            template_downsample=int(args.template_downsample),
            downsample_mode=args.downsample_mode,
        )
    except AnalysisError as exc:
        logger.error(str(exc))
        return 2

    out_json = args.out if args.out is not None else args.run / OUT_NAME
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(jsonable(document), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    out_md = out_json.with_suffix(".md")
    out_md.write_text(render_markdown(document), encoding="utf-8")

    for direction in document["directions"]:
        logger.info(
            f"{direction['name']}: gradient_usable={direction['gradient_usable']} "
            f"reasons={direction['reasons']}"
        )
    logger.info(f"写出 {out_json} 与 {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
