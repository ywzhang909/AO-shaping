"""可搬光实测（``efficiency_match`` 离轴批）采集目录读取器。

只读采集目录，不导入任何设备驱动、不碰 SLM / CCD：

- ``config.json`` 与 ``journal.jsonl``：采集端写下的冻结口径与逐帧元信息；
- ``raw/*.npy``：原始帧（``flat*`` / ``shaping`` / ``blaze`` / 暗帧）；
- 同曝光暗库：优先采集目录内暗帧，其次配置指向的 ``provided_dark`` / ``dark_path``。

读取行为逐条对应冻结分析器的 ``main()``（``scripts/slm/efficiency_match_analyze_20261123.py``
的 ``read_json`` / ``read_journal`` / ``build_frames`` / ``resolve_dark`` /
``thresholds_from_config``）：帧顺序按 journal 时间戳排序，第二遍用 ``_r2`` 后缀
切分；暗帧缺失时返回 ``dark=None``，**不静默当成 0**。

三层结构里的位置：本模块是「实测数据入口」，上层 ``movable_light`` 只做算术，
``movable_light_figures`` 只做渲染。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

#: 仓库根（``src/ao_shaping/tools/slm/calibration/diffraction_efficiency`` 的第六层父目录）。
ROOT = Path(__file__).resolve().parents[6]

#: 帧 id -> 逻辑角色；``blaze_grating`` / ``shaping_target`` 每遍出现两次，
#: 重复序号由时间戳顺序另行分配（与冻结脚本 ``ROLE_BY_ID`` 一致）。
ROLE_BY_ID: dict[str, str] = {
    "flat_pre": "flat_pre",
    "flat_mid": "flat_mid",
    "flat_post": "flat_post",
    "dark": "dark",
    "blaze_grating": "blaze",
    "shaping_target": "shaping",
}


@dataclass(frozen=True)
class CaptureFrame:
    """一帧原始数据的元信息（图像本身按 ``path`` 惰性读取）。"""

    frame_id: str
    role: str
    pass_index: int
    path: Path
    saturated: bool
    exposure_ms: float | None


@dataclass(frozen=True)
class Capture:
    """一个采集目录的完整只读快照。"""

    root: Path
    config: dict[str, Any]
    frames: tuple[CaptureFrame, ...]
    dark: np.ndarray | None
    r0_px: float
    r1_px: float
    side_px: float


@dataclass
class _RawFrame:
    """解析过程中的可变帧记录（read_capture 之后不再外泄）。"""

    frame_id: str
    role: str
    pass_index: int
    path: Path
    timestamp: float
    exposure_ms: float
    saturated_count: int = 0


def read_json(path: Path) -> dict[str, Any]:
    """读 JSON；缺失文件返回空 dict 而不是抛错（采集端可能还没写全）。"""
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def parse_timestamp(value: Any) -> float:
    """时间戳统一转 UTC 秒；数字原样接受，ISO 字符串解析。"""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        try:
            stamp = datetime.fromisoformat(text)
        except ValueError:
            return 0.0
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.timestamp()
    return 0.0


def read_journal(path: Path) -> list[dict[str, Any]]:
    """逐行读 ``journal.jsonl``；坏行跳过但不静默。"""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError:
                logger.warning("journal.jsonl 第 {} 行不是合法 JSON，已跳过", line_no)
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _entry_frame_id(entry: dict[str, Any]) -> str:
    """从 journal 条目取出帧 id。"""
    for key in ("id", "frame_id", "phase_id", "name"):
        value = entry.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _entry_saturated(entry: dict[str, Any]) -> int:
    """饱和计数：接受 int 计数或 bool 标记。"""
    for key in ("saturated_count", "saturated_pixels", "saturated"):
        value = entry.get(key)
        if isinstance(value, bool):
            return 1 if value else 0
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return 0


def _entry_exposure(entry: dict[str, Any], config: dict[str, Any]) -> float:
    """单帧曝光；缺失时回退到配置里的冻结曝光。"""
    for key in ("exposure_ms", "exposure", "exposure_ms_readback"):
        value = entry.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    for key in ("exposure_ms", "exposure"):
        value = config.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return 0.0


def _resolve_raw_path(
    raw_dir: Path, entry: dict[str, Any], frame_id: str
) -> Path | None:
    """把 journal 条目映射到 ``raw/*.npy``。

    采集端命名是确定性的 ``{frame_index:04d}_{frame_id}.npy``（同 id 的
    blaze/shaping 一遍出现两次，靠序号区分），所以按可靠度依次尝试：显式字段
    -> ``frame_index`` 拼出的名字 -> ``<id>.npy`` -> 含 id 的唯一文件 ->
    序号前缀兜底。
    """
    for key in ("raw_file", "file", "path", "npy"):
        value = entry.get(key)
        if isinstance(value, str) and value:
            candidate = raw_dir / Path(value).name
            if candidate.is_file():
                return candidate
    index = entry.get("frame_index")
    if isinstance(index, str) and index.isdigit():
        index = int(index)
    if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
        indexed = raw_dir / f"{index:04d}_{frame_id}.npy"
        if indexed.is_file():
            return indexed
    direct = raw_dir / f"{frame_id}.npy"
    if direct.is_file():
        return direct
    if frame_id:
        hits = sorted(raw_dir.glob(f"*{frame_id}*.npy"))
        if len(hits) == 1:
            return hits[0]
        prefixed = sorted(raw_dir.glob(f"[0-9][0-9][0-9][0-9]_{frame_id}.npy"))
        if prefixed:
            return prefixed[0]
    return None


def build_frames(
    root: Path, journal: list[dict[str, Any]], config: dict[str, Any]
) -> list[_RawFrame]:
    """把 journal（或裸 ``raw/``）整理成按时间排序的帧列表。

    优先信 journal；若 journal 缺失，则按文件名排序后的顺序套用计划 §4 的槽位。
    """
    raw_dir = root / "raw"
    entries: list[dict[str, Any]] = list(journal)
    if not entries and raw_dir.is_dir():
        # 无 journal：只能按文件名顺序假设采集顺序与计划一致。
        entries = [{"id": p.stem} for p in sorted(raw_dir.glob("*.npy"))]

    # 判断第二遍是否用 ``_r2`` 后缀；否则用前后半段切分。
    has_suffix = any(_entry_frame_id(e).endswith("_r2") for e in entries)
    split = len(entries) // 2 if not has_suffix and len(entries) >= 16 else 0

    frames: list[_RawFrame] = []
    for index, entry in enumerate(entries):
        raw_id = _entry_frame_id(entry)
        base_id = raw_id.removesuffix("_r2")
        role = ROLE_BY_ID.get(base_id)
        if role is None:
            logger.warning("未知帧 id {!r}（第 {} 条），已跳过", raw_id, index)
            continue
        path = _resolve_raw_path(raw_dir, entry, raw_id)
        if path is None and base_id != raw_id:
            # 共享暗帧库：``dark_r2`` 没有独立文件，回退到基础 id 再找一次。
            path = _resolve_raw_path(raw_dir, entry, base_id)
        if path is None:
            logger.warning("帧 {!r} 找不到对应的 raw/*.npy，已跳过", raw_id)
            continue
        pass_index = 2 if (has_suffix and raw_id.endswith("_r2")) else 1
        if split and index >= split:
            pass_index = 2
        frames.append(
            _RawFrame(
                frame_id=raw_id,
                role=role,
                pass_index=pass_index,
                path=path,
                timestamp=parse_timestamp(
                    entry.get("timestamp", entry.get("time", entry.get("utc")))
                ),
                exposure_ms=_entry_exposure(entry, config),
                saturated_count=_entry_saturated(entry),
            )
        )

    # 时间戳可能有缺省 0；保留相对顺序（Python 排序稳定）。
    frames.sort(key=lambda f: f.timestamp)
    return frames


def load_image(path: Path) -> np.ndarray:
    """按需读原始帧并转 float64（不缩放到 0-1，积分保持原生 counts）。"""
    return np.asarray(np.load(path), dtype=np.float64)


def resolve_dark(
    root: Path, frames: list[_RawFrame], config: dict[str, Any]
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """解析同曝光暗帧：采集目录内的暗帧优先，其次配置指向的 provided 暗帧。

    都没有时返回 ``(None, info)``，调用方按预注册直接判 undeterminable。
    """
    info: dict[str, Any] = {
        "source": "missing",
        "frames": [],
        "exposure_ms": None,
        "note": "",
    }
    dark_source = str(config.get("dark_source", "capture")).lower()

    dark_frames = [f for f in frames if f.role == "dark"]
    # 共享暗帧库：两个 dark 槽位可能指向同一份文件（如 dark / dark_r2 共享
    # dark_library_0.04ms.npy）。按路径去重后才是真实独立采样数；同一份文件
    # 取均值与取一次等价，所以口径不变，只是报告的「张数」如实。
    unique_darks: dict[str, _RawFrame] = {}
    for frame in dark_frames:
        unique_darks.setdefault(str(frame.path), frame)
    dark_frames = list(unique_darks.values())
    if dark_frames:
        exposures = [f.exposure_ms for f in dark_frames]
        median_exposure = float(np.median(exposures)) if exposures else 0.0
        same = [
            f
            for f in dark_frames
            if median_exposure <= 0.0
            or abs(f.exposure_ms - median_exposure) <= 0.1 * median_exposure
        ]
        if same:
            stack = np.stack([load_image(f.path) for f in same], axis=0)
            info.update(
                source="capture",
                frames=[f.path.name for f in same],
                exposure_ms=median_exposure,
                note=f"{len(same)}/{len(dark_frames)} 张暗帧曝光一致",
            )
            return np.mean(stack, axis=0), info
        info["note"] = "采集目录里的暗帧曝光与主体不一致"

    provided = config.get("provided_dark") or config.get("dark_path")
    if isinstance(provided, str) and provided:
        candidate = Path(provided)
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate.is_file():
            info.update(
                source="provided",
                frames=[candidate.name],
                exposure_ms=_as_float(config.get("exposure_ms"), 0.0),
                note="使用配置提供的暗帧文件",
            )
            return np.asarray(np.load(candidate), dtype=np.float64), info

    if dark_source not in ("missing", ""):
        info["note"] = f"dark_source={dark_source!r} 但未找到可用暗帧"
    return None, info


def _as_float(value: Any, default: float) -> float:
    """把配置里的标量转 float；缺失/非法则回退默认值。"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def pick_frozen(config: dict[str, Any], *keys: str) -> Any:
    """按 ``roi_frozen`` -> ``frozen_mask`` -> 顶层的顺序取冻结口径键。

    采集端把冻结值写在顶层 ``roi_frozen`` 段（真源）；旧采集只有
    ``frozen_mask`` 或置顶键，按冻结分析器的同一顺序回退。
    """
    frozen = config.get("roi_frozen")
    if not isinstance(frozen, dict):
        frozen = {}
    mask = config.get("frozen_mask")
    if not isinstance(mask, dict):
        mask = {}
    for key in keys:
        for block in (frozen, mask, config):
            if key in block:
                return block[key]
    return None


def window_specs(config: dict[str, Any]) -> tuple[float, float, float]:
    """从配置读出三块窗的冻结尺寸 ``(r0_px, r1_px, side_px)``。"""
    return (
        _as_float(pick_frozen(config, "r0_px", "r0", "zero_radius"), 90.0),
        _as_float(pick_frozen(config, "r1_px", "r1", "order_radius"), 60.0),
        _as_float(pick_frozen(config, "side_px", "side", "target_side"), 60.0),
    )


@dataclass(frozen=True)
class Thresholds:
    """冻结积分口径（窗口半径 + ±1 级搜索环带），全部来自采集配置。"""

    r0: float = 90.0
    r1: float = 60.0
    side: float = 60.0
    sep: float = 471.0
    tol: float = 150.0
    zero_exclusion: float = 150.0


def thresholds_from_config(config: dict[str, Any]) -> Thresholds:
    """从 ``config.json`` 读出冻结口径（键映射同冻结分析器 ``thresholds_from_config``）。"""
    r0, r1, side = window_specs(config)
    return Thresholds(
        r0=r0,
        r1=r1,
        side=side,
        sep=_as_float(
            pick_frozen(config, "separation_seed_px", "sep", "separation_px"), 471.0
        ),
        tol=_as_float(
            pick_frozen(
                config, "separation_search_px", "tol", "separation_tolerance_px"
            ),
            150.0,
        ),
        zero_exclusion=_as_float(
            pick_frozen(
                config,
                "zero_order_exclusion_px",
                "zero_exclusion",
                "zero_exclusion_radius_px",
            ),
            150.0,
        ),
    )


def read_capture(root: Path) -> Capture:
    """读一个采集目录：配置、journal、帧表、暗库、三块窗尺寸。

    ``dark=None`` 表示没有可用暗帧（调用方必须显式处理，不能当成 0）。
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"采集目录不存在: {root}")
    config = read_json(root / "config.json")
    journal = read_journal(root / "journal.jsonl")
    raw_frames = build_frames(root, journal, config)
    dark, dark_info = resolve_dark(root, raw_frames, config)
    if dark is None:
        logger.warning(
            "采集目录 {} 无可用暗帧（dark_source={!r}）：dark=None",
            root,
            config.get("dark_source", "capture"),
        )
    else:
        logger.info("暗库 {} → {} 帧", dark_info["source"], len(dark_info["frames"]))
    r0_px, r1_px, side_px = window_specs(config)
    frames = tuple(
        CaptureFrame(
            frame_id=f.frame_id,
            role=f.role,
            pass_index=f.pass_index,
            path=f.path,
            saturated=f.saturated_count > 0,
            exposure_ms=f.exposure_ms if f.exposure_ms > 0.0 else None,
        )
        for f in raw_frames
    )
    logger.info(
        "采集 {}：{} 帧，窗 r0={} r1={} side={}",
        root.name,
        len(frames),
        r0_px,
        r1_px,
        side_px,
    )
    return Capture(
        root=root,
        config=config,
        frames=frames,
        dark=dark,
        r0_px=r0_px,
        r1_px=r1_px,
        side_px=side_px,
    )


__all__ = [
    "ROOT",
    "ROLE_BY_ID",
    "Capture",
    "CaptureFrame",
    "Thresholds",
    "build_frames",
    "load_image",
    "parse_timestamp",
    "pick_frozen",
    "read_capture",
    "read_journal",
    "read_json",
    "resolve_dark",
    "thresholds_from_config",
    "window_specs",
]
