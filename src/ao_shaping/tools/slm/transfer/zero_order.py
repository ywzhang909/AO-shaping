"""零级搬光占比 ``R/F0 = (F0 - G0) / F0`` 的离线算术与取数 (transfer 会话)。

口径 (2026-12-01 定案, 只此一种):

* ``F0`` —— 平相位帧 (``{shape}_flat_light_read_*.npy``, 后备 ``capture/_optical_probe_flat.npz``)
  在同一零级圆窗内的能量; **不能**用 ``{shape}_seed``/``{shape}_final`` 的模型相位当 F0。
* ``G0`` —— ``{shape}_final`` 的 ``raw_frames`` 均值在同一圆窗内的能量。
* 两帧曝光不同, 因此各自除以自己的曝光 (counts/ms) 后再相减 ——
  **近似暗帧 / 曝光归一化**, 结果必须与原值一起标注, 不能读成严格同曝光测量。
* 暗减一律 ``np.clip(frame - dark, 0.0, None)``; 暗帧取暗帧库里**最近的曝光档**
  (整形块曝光常落在库外), 实际用到的档位写进报告。
* 零级圆窗半径固定 ``ZERO_RADIUS_PX`` (全幅像素), 对齐闭环整形页默认, 只框零级核心。

三道门禁 (任一不过 → ``available=False`` + 中文 ``reason``, 绝不套用历史批次的值):

1. 饱和 —— 任一侧原始帧触顶, 跨曝光套用会把 F0 低估、R/F0 高估;
2. ``F0`` 非正 —— 没有可搬的光;
3. 光通量不守恒 —— 平相位与整形帧按曝光归一化的总光量相差超过
   :data:`LIGHT_RATIO_RANGE`, 说明两次采集之间曝光/暗帧/光路已不可比,
   此时「近似暗帧 + 曝光归一化」的前提不成立。

本模块只做算术与读盘, 不 import 任何相机 / SLM / 激光 SDK。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

#: 零级圆窗半径 (全幅像素), 对齐闭环整形页 ``zeroOrderRadius`` 默认值。
ZERO_RADIUS_PX = 16.0

#: 平相位 / 整形帧「曝光归一化总光量」的允许区间。
#: 整形只是重新分配远场光, 总光量应守恒; 超出此区间说明两次采集不可比。
LIGHT_RATIO_RANGE = (0.6, 1.6)

SCHEMA = "transfer-zero-order-removal/v1"

__all__ = [
    "LIGHT_RATIO_RANGE",
    "SCHEMA",
    "ZERO_RADIUS_PX",
    "ZeroOrderRemoval",
    "disk_energy",
    "measure_session",
    "zero_order_removal",
]


@dataclass(frozen=True)
class ZeroOrderRemoval:
    """一次「搬走 0 级能量占比」判定的全部输入与结论 (可直接写 JSON)。"""

    available: bool
    reason: str | None = None
    r_over_f0: float | None = None
    radius_px: float = ZERO_RADIUS_PX
    center_xy: tuple[float, float] | None = None
    flat_zero_counts_per_ms: float | None = None
    shaped_zero_counts_per_ms: float | None = None
    removed_counts_per_ms: float | None = None
    flat_exposure_ms: float | None = None
    shaped_exposure_ms: float | None = None
    flat_dark_exposure_ms: float | None = None
    shaped_dark_exposure_ms: float | None = None
    flat_source: str | None = None
    shaped_source: str | None = None
    dark_serial: str | None = None
    light_ratio: float | None = None
    flat_peak: float | None = None
    shaped_peak: float | None = None
    full_scale: float | None = None

    def as_dict(self) -> dict[str, Any]:
        center = None if self.center_xy is None else [float(v) for v in self.center_xy]
        return {
            "schema": SCHEMA,
            "metric": "R/F0=(F0-G0)/F0",
            "approximation": "nearest_dark_frame+per_ms_normalization",
            "available": bool(self.available),
            "reason": self.reason,
            "r_over_f0": None if self.r_over_f0 is None else float(self.r_over_f0),
            "radius_px": float(self.radius_px),
            "center_xy": center,
            "flat_zero_counts_per_ms": _opt(self.flat_zero_counts_per_ms),
            "shaped_zero_counts_per_ms": _opt(self.shaped_zero_counts_per_ms),
            "removed_counts_per_ms": _opt(self.removed_counts_per_ms),
            "flat_exposure_ms": _opt(self.flat_exposure_ms),
            "shaped_exposure_ms": _opt(self.shaped_exposure_ms),
            "flat_dark_exposure_ms": _opt(self.flat_dark_exposure_ms),
            "shaped_dark_exposure_ms": _opt(self.shaped_dark_exposure_ms),
            "flat_source": self.flat_source,
            "shaped_source": self.shaped_source,
            "dark_serial": self.dark_serial,
            "light_ratio": _opt(self.light_ratio),
            "flat_peak": _opt(self.flat_peak),
            "shaped_peak": _opt(self.shaped_peak),
            "full_scale": _opt(self.full_scale),
        }


def _opt(value: float | None) -> float | None:
    return None if value is None else float(value)


def disk_energy(
    frame: np.ndarray,
    *,
    dark: np.ndarray | float | None,
    center_xy: tuple[float, float],
    radius_px: float,
) -> float:
    """零级圆窗内 ``sum(clip(frame - dark, 0))`` (原生 counts)。

    ``center_xy`` 是 ``(x, y)`` = ``(列, 行)``; ``dark`` 为 ``None`` 时抛
    :class:`ValueError` —— 缺暗帧不得按 0 处理。
    """
    if dark is None:
        raise ValueError("缺暗帧: 不得把暗帧按 0 处理")
    array = np.asarray(frame, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"帧必须是二维, 得到 {array.shape}")
    dark_value = np.asarray(dark, dtype=np.float64)
    if dark_value.ndim != 0 and dark_value.shape != array.shape:
        raise ValueError(f"暗帧形状 {dark_value.shape} 与帧 {array.shape} 不一致")
    cx, cy = float(center_xy[0]), float(center_xy[1])
    radius = float(radius_px)
    if not (np.isfinite(cx) and np.isfinite(cy) and radius > 0):
        raise ValueError(f"零级圆窗圆心/半径非法: {center_xy!r}, {radius_px!r}")
    rows, cols = np.ogrid[: array.shape[0], : array.shape[1]]
    mask = (cols - cx) ** 2 + (rows - cy) ** 2 <= radius * radius
    return float(np.clip(array - dark_value, 0.0, None)[mask].sum())


def zero_order_removal(
    flat_frame: np.ndarray,
    flat_exposure_ms: float,
    flat_dark: np.ndarray | float | None,
    shaped_frame: np.ndarray,
    shaped_exposure_ms: float,
    shaped_dark: np.ndarray | float | None,
    *,
    center_xy: tuple[float, float] | None,
    radius_px: float = ZERO_RADIUS_PX,
    full_scale: float | None = None,
    **provenance: Any,
) -> ZeroOrderRemoval:
    """同一零级圆窗、两次不同曝光的「搬走 0 级能量占比」判据。"""
    flat = np.asarray(flat_frame, dtype=np.float64)
    shaped = np.asarray(shaped_frame, dtype=np.float64)
    extra = dict(
        radius_px=float(radius_px),
        center_xy=None if center_xy is None else (float(center_xy[0]), float(center_xy[1])),
        flat_exposure_ms=float(flat_exposure_ms) if flat_exposure_ms else None,
        shaped_exposure_ms=float(shaped_exposure_ms) if shaped_exposure_ms else None,
        flat_peak=float(flat.max()) if flat.size else None,
        shaped_peak=float(shaped.max()) if shaped.size else None,
        full_scale=None if full_scale is None else float(full_scale),
        **provenance,
    )
    if center_xy is None:
        return _unavailable("缺零级中心", **extra)
    if flat_dark is None or shaped_dark is None:
        return _unavailable("缺暗帧", **extra)
    if flat.shape != shaped.shape:
        return _unavailable(f"平相位/整形帧形状不一致 {flat.shape} vs {shaped.shape}", **extra)
    if not np.all(np.isfinite(flat)) or not np.all(np.isfinite(shaped)):
        return _unavailable("帧内有非有限强度值", **extra)
    flat_exp = float(flat_exposure_ms) if flat_exposure_ms is not None else float("nan")
    shaped_exp = float(shaped_exposure_ms) if shaped_exposure_ms is not None else float("nan")
    if not (np.isfinite(flat_exp) and flat_exp > 0 and np.isfinite(shaped_exp) and shaped_exp > 0):
        return _unavailable("曝光不是正的有限值", **extra)
    if full_scale is not None and (extra["flat_peak"] >= full_scale or
                                  extra["shaped_peak"] >= full_scale):
        return _unavailable(
            f"帧饱和 (峰值 {extra['flat_peak']:.0f}/{extra['shaped_peak']:.0f} 达满量程 "
            f"{full_scale:.0f})",
            **extra,
        )
    flat_clean = np.clip(flat - np.asarray(flat_dark, dtype=np.float64), 0.0, None)
    shaped_clean = np.clip(shaped - np.asarray(shaped_dark, dtype=np.float64), 0.0, None)
    flat_zero = disk_energy(flat, dark=flat_dark, center_xy=center_xy, radius_px=radius_px)
    shaped_zero = disk_energy(shaped, dark=shaped_dark, center_xy=center_xy, radius_px=radius_px)
    flat_rate = flat_zero / flat_exp
    shaped_rate = shaped_zero / shaped_exp
    total_flat = float(flat_clean.sum()) / flat_exp
    total_shaped = float(shaped_clean.sum()) / shaped_exp
    light_ratio = total_flat / total_shaped if total_shaped > 0 else None
    extra.update(
        flat_zero_counts_per_ms=flat_rate,
        shaped_zero_counts_per_ms=shaped_rate,
        removed_counts_per_ms=flat_rate - shaped_rate,
        light_ratio=light_ratio,
    )
    if flat_rate <= 0:
        return _unavailable("平相位 0 级圆窗能量非正", **extra)
    low, high = LIGHT_RATIO_RANGE
    if light_ratio is None or not (low <= light_ratio <= high):
        shown = "无" if light_ratio is None else f"{light_ratio:.2f}"
        return _unavailable(
            f"光通量不一致 (归一化总光量比 {shown}, 允许 {low:g}–{high:g})", **extra
        )
    return ZeroOrderRemoval(
        available=True,
        r_over_f0=(flat_rate - shaped_rate) / flat_rate,
        **extra,
    )


def _unavailable(reason: str, **fields: Any) -> ZeroOrderRemoval:
    return ZeroOrderRemoval(available=False, reason=reason, **fields)


# ---------------------------------------------------------------------------
# 会话取数 (纯读盘)
# ---------------------------------------------------------------------------
def measure_session(
    run: Path,
    *,
    shape: str,
    session: Path | None = None,
    radius_px: float = ZERO_RADIUS_PX,
    darks_root: Path | None = None,
) -> ZeroOrderRemoval:
    """从一次 transfer 会话目录算出 ``R/F0``; ``run`` 是 ``anchored`` 目录。

    ``session`` 缺省为 ``run.parent``; 只用于后备平相位探针
    (``capture/_optical_probe_flat.npz``)。
    """
    run = Path(run)
    session = Path(session) if session is not None else run.parent
    try:
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        records = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return _unavailable(f"读不到会话配置 (config/manifest): {exc}")
    full_scale = _full_scale(config)
    center, center_reason = _center_xy(config, session)
    flat, flat_exp, flat_source, flat_reason = _flat_frame(run, shape, session)
    shaped, shaped_exp, shaped_reason = _shaped_frame(run, records, shape)
    if flat is None:
        return _unavailable(flat_reason or "缺平相位帧", full_scale=full_scale, center_xy=center)
    if shaped is None:
        return _unavailable(shaped_reason or "缺整形帧", full_scale=full_scale, center_xy=center)
    darks, serial, dark_reason = _dark_set(config, darks_root=darks_root)
    if darks is None:
        return ZeroOrderRemoval(
            available=False, reason=dark_reason, full_scale=full_scale,
            center_xy=center, radius_px=radius_px, flat_source=flat_source,
        )
    bit_depth = _effective_bit_depth(config)
    flat_dark_entry = _nearest_dark(darks, flat_exp, shape=flat.shape, bit_depth=bit_depth)
    shaped_dark_entry = _nearest_dark(darks, shaped_exp, shape=shaped.shape, bit_depth=bit_depth)
    flat_dark = _load_dark_mean(darks, flat_dark_entry, shape=flat.shape)
    shaped_dark = _load_dark_mean(darks, shaped_dark_entry, shape=shaped.shape)
    if flat_dark is None or shaped_dark is None:
        return ZeroOrderRemoval(
            available=False, reason="缺暗帧 (最近档阵列不可用或形状不符)",
            full_scale=full_scale, center_xy=center, radius_px=radius_px,
            flat_source=flat_source, shaped_source=f"anchored/{_final_file(records, shape)}",
            dark_serial=serial,
            flat_dark_exposure_ms=getattr(flat_dark_entry, "exposure_ms", None),
            shaped_dark_exposure_ms=getattr(shaped_dark_entry, "exposure_ms", None),
        )
    report = zero_order_removal(
        flat, flat_exp, flat_dark, shaped, shaped_exp, shaped_dark,
        center_xy=center, radius_px=radius_px, full_scale=full_scale,
        flat_source=flat_source,
        shaped_source=f"anchored/{_final_file(records, shape)}",
        flat_dark_exposure_ms=flat_dark_entry.exposure_ms,
        shaped_dark_exposure_ms=shaped_dark_entry.exposure_ms,
        dark_serial=serial,
    )
    if report.reason is None and center_reason:
        logger.debug(f"{shape}: {center_reason}")
    return report


def _full_scale(config: Any) -> float | None:
    value = config.get("full_scale") if isinstance(config, dict) else None
    if isinstance(value, (int, float)) and float(value) > 0:
        return float(value)
    bits = _as_int(config.get("bit_depth") if isinstance(config, dict) else None)
    return float((1 << bits) - 1) if bits else None


def _as_int(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _effective_bit_depth(config: Any) -> int | None:
    """生效位深: 先读 ``bit_depth``, 缺失时只按满量程反推标准档位。"""
    bits = _as_int(config.get("bit_depth") if isinstance(config, dict) else None)
    if bits is not None:
        return bits
    scale = _full_scale(config)
    for candidate in (8, 12, 16):
        if scale == float((1 << candidate) - 1):
            return candidate
    return None


def _center_xy(config: Any, session: Path) -> tuple[tuple[float, float] | None, str | None]:
    """零级中心 ``(x, y)``: ``config.zero_xy`` 优先, 后备平相位探针的 ``spot_xy``。"""
    zero_xy = config.get("zero_xy") if isinstance(config, dict) else None
    if isinstance(zero_xy, (list, tuple)) and len(zero_xy) >= 2:
        try:
            xy = (float(zero_xy[0]), float(zero_xy[1]))
        except (TypeError, ValueError):
            xy = None
        if xy is not None and all(np.isfinite(v) and v > 0 for v in xy):
            return xy, None
    probe = session / "capture" / "_optical_probe_flat.npz"
    if probe.is_file():
        try:
            with np.load(probe, allow_pickle=False) as payload:
                spot = np.asarray(payload["spot_xy"], dtype=np.float64).ravel()
            if spot.size >= 2 and np.all(np.isfinite(spot[:2])):
                return (float(spot[0]), float(spot[1])), "zero_xy 缺失, 用平相位探针 spot_xy"
        except (OSError, KeyError, ValueError) as exc:
            logger.debug(f"平相位探针中心不可用: {exc}")
    return None, "缺零级中心 (config.zero_xy 与探针 spot_xy 都没有)"


def _flat_frame(
    run: Path, shape: str, session: Path
) -> tuple[np.ndarray | None, float | None, str | None, str | None]:
    """平相位帧: ``{shape}_flat_light_read_*.npy`` 优先, 后备 ``capture/_optical_probe_flat.npz``。"""
    reads = sorted(run.glob(f"{shape}_flat_light_read_*.npy"))
    stamps_path = run / f"{shape}_flat_light_reads.json"
    if reads and stamps_path.is_file():
        try:
            stamps = json.loads(stamps_path.read_text(encoding="utf-8"))
            exposures = [float(item["exposure_ms"]) for item in stamps]
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            logger.debug(f"{shape}: 平相位曝光记录不可用: {exc}")
        else:
            if not exposures or not all(
                np.isfinite(value) and value > 0 for value in exposures
            ):
                return None, None, None, "平相位帧曝光不是正的有限值"
            if any(value != exposures[0] for value in exposures):
                return None, None, None, "平相位帧曝光不一致, 不能把它们平均成一个 F0"
            try:
                frames = [np.load(path, allow_pickle=False) for path in reads]
                stack = np.asarray(frames, dtype=np.float64)
            except (OSError, ValueError) as exc:
                return None, None, None, f"平相位帧不可用: {exc}"
            name = (
                reads[0].name
                if len(reads) == 1
                else f"{shape}_flat_light_read_*.npy ({len(reads)})"
            )
            return stack.mean(axis=0), exposures[0], f"anchored/{name}", None
    probe = session / "capture" / "_optical_probe_flat.npz"
    if probe.is_file():
        try:
            with np.load(probe, allow_pickle=False) as payload:
                frame = np.asarray(payload["frame"], dtype=np.float64)
                exposure = float(payload["exposure_ms"])
        except (OSError, KeyError, ValueError) as exc:
            return None, None, None, f"平相位探针不可用: {exc}"
        return frame, exposure, "capture/_optical_probe_flat.npz", None
    return None, None, None, "缺平相位帧 (无 flat_light_reads, 也无探针 flat)"


def _final_file(records: Any, shape: str) -> str:
    label = f"{shape}_final"
    for record in records if isinstance(records, list) else ():
        if isinstance(record, dict) and record.get("label") == label:
            return str(record.get("file") or label)
    return label


def _shaped_frame(
    run: Path, records: Any, shape: str
) -> tuple[np.ndarray | None, float | None, str | None]:
    label = f"{shape}_final"
    record = None
    for item in records if isinstance(records, list) else ():
        if isinstance(item, dict) and item.get("label") == label:
            record = item
            break
    if record is None:
        return None, None, f"manifest 里没有 {label}"
    try:
        with np.load(run / str(record["file"]), allow_pickle=False) as payload:
            frame = np.asarray(payload["raw_frames"], dtype=np.float64).mean(axis=0)
        exposure = float(record["exposure_ms"])
    except (OSError, KeyError, ValueError) as exc:
        return None, None, f"{label} 帧不可用: {exc}"
    return frame, exposure, None


def _dark_set(
    config: Any, *, darks_root: Path | None
) -> tuple[Any | None, str | None, str | None]:
    """按会话声明的序列号载入暗帧集; 没有声明时只接受唯一的库目录。"""
    from ao_shaping.drivers.ccd.dark_frames import ccd_config_dir, load_dark_frames

    base = Path(darks_root) if darks_root is not None else ccd_config_dir()
    serial = None
    if isinstance(config, dict):
        for key in ("ccd_serial", "camera_serial", "serial"):
            if config.get(key):
                serial = str(config[key])
                break
    if serial is None:
        found = sorted(path.parent.parent.name for path in base.glob("*/darks/manifest.json"))
        if len(found) != 1:
            return None, None, f"暗帧库序列号不可确定 ({len(found)} 个库目录)"
        serial = found[0]
    try:
        darks = load_dark_frames(serial, root=base)
    except (OSError, ValueError, KeyError) as exc:
        return None, serial, f"暗帧库不可用 (序列号 {serial}): {exc}"
    if not darks:
        return None, serial, f"暗帧库为空 (序列号 {serial})"
    return darks, serial, None


def _nearest_dark(
    darks: Any, exposure_ms: float | None, *, shape: tuple[int, int], bit_depth: int | None
) -> Any | None:
    """同形状 (同 ROI) 同生效位深的最近曝光档; 绝不跨形状/位深复用。"""
    if exposure_ms is None or not np.isfinite(exposure_ms) or exposure_ms <= 0:
        return None
    best = None
    for entry in darks.entries:
        if tuple(entry.shape) != tuple(shape):
            continue
        if bit_depth is not None and entry.bit_depth is not None and entry.bit_depth != bit_depth:
            continue
        delta = abs(float(entry.exposure_ms) - float(exposure_ms)) / float(exposure_ms)
        if best is None or delta < best[0]:
            best = (delta, entry)
    return None if best is None else best[1]


def _load_dark_mean(
    darks: Any, entry: Any | None, *, shape: tuple[int, int] | None = None
) -> np.ndarray | None:
    if entry is None:
        return None
    try:
        with np.load(darks.directory / entry.file, allow_pickle=False) as payload:
            mean = np.asarray(payload["mean"], dtype=np.float64)
    except (OSError, KeyError, ValueError) as exc:
        logger.debug(f"暗帧阵列不可用: {entry.file} ({exc})")
        return None
    if shape is not None and mean.shape != tuple(shape):
        logger.debug(f"暗帧阵列形状 {mean.shape} 与帧 {tuple(shape)} 不符: {entry.file}")
        return None
    return mean
