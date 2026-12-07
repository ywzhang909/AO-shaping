"""SLM 相位翻转的光学稳定时间 —— 灰度差扫描 (离线准备 + 可选实验执行).

问题
----
``phase_speed`` 工具只测**一对**灰度 (``--gray-a/--gray-b``) 的相位阶跃. 但液
晶 SLM 的相位响应依赖阶跃大小、方向 (升/降) 与起点灰度: 只测 0→993 一对, 无法
判断"小阶跃是否更慢 / 下降沿是否更慢 / 高灰度起点是否更慢". 本脚本按一份 gray
对清单, 逐对调用
:func:`~ao_shaping.tools.slm.phase_speed.measure.run_speed_measurement`, 把每对
的响应时间 / 稳定时间汇总成一张 CSV + JSON 表.

复用 (不重写)
------------
* ``run_speed_measurement`` / ``build_pattern`` / ``write_pattern`` —— 硬件测量
  契约 (内存槽轮换、raw uint16、饱和检查、逐帧时间戳) 全部沿用;
* ``far_field_metric`` / ``analyze_step`` —— 0 级指标与阶跃时序解算;
* ``SpeedConfig`` —— 唯一参数真源; 本脚本只 ``dataclasses.replace`` 灰度对、
  产物目录与文件标签.

判读纪律
--------
* 时间分辨率 = 相机单帧间隔. ``t_settle`` **小于一帧间隔**时只报上界:
  ``status=upper_bound_only``, ``t_settle_ms`` 留空, 原始数值写进
  ``t_settle_upper_bound_ms``, 不得当作精确时间;
* ``direction`` 由 ``gray_b > gray_a`` 判定 (``up``/``down``),
  ``delta_gray = |gray_b - gray_a|``;
* 灰度限定 ``0..1022``: 1023 会被 ``build_pattern`` clip 掉, 1024 在 10-bit 面
  板上回绕成 0 (见 ``measure._MAX_GRAY`` 注释), 两者都会让 Δgray 名不副实.

设备纪律
--------
没有 ``--execute`` 时**不打开任何设备**: 只把扫描计划写进 ``plan.json`` 后干净
退出 (退出码 0). 有 ``--execute`` 时每对调用一次 ``run_speed_measurement``
(设备开关与台面互斥锁都由它自己管理); 单对失败只在该行记 ``status=error``,
不中断整轮扫描.

用法::

    python scripts/slm/flip_gray_sweep_20261202.py                      # 只写 plan.json
    python scripts/slm/flip_gray_sweep_20261202.py --execute            # 实验扫描
    python scripts/slm/flip_gray_sweep_20261202.py --pairs "0:16,16:0"   # 自定义 gray 对
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loguru import logger

from ao_shaping.tools.slm.phase_speed.__main__ import SpeedConfig
from ao_shaping.tools.slm.phase_speed.measure import run_speed_measurement

__all__ = [
    "CSV_COLUMNS",
    "DEFAULT_DELTAS",
    "DEFAULT_OUT_DIR",
    "FlipPair",
    "FlipRecord",
    "SWEEP_GRAY_MAX",
    "build_pairs",
    "build_plan",
    "build_record",
    "main",
    "parse_gray_pairs",
    "repeat_consistency",
    "run_sweep",
    "settle_status",
    "write_summary",
]

#: 扫描灰度上界: 1023 会被 ``build_pattern`` clip, 1024 回绕成 0, 故避开两者.
SWEEP_GRAY_MAX = 1022
#: 灰度下界.
SWEEP_GRAY_MIN = 0
#: 默认 Δgray 档位 (实验前人工确认).
DEFAULT_DELTAS: tuple[int, ...] = (16, 64, 128, 256, 512)
#: 默认起点锚 (0 = 低灰度起点; 同时给出反方向对 (Δ, 0)).
DEFAULT_ANCHORS: tuple[int, ...] = (0,)
#: 默认产物目录 (派生产物, 不碰 dump/ 与原始数据).
DEFAULT_OUT_DIR = Path("data/debug/flip_gray_sweep_20261202")
#: 默认曝光 (ms). 取自 2026-12-02 光路探针
#: (``data/debug/optical_path_probe/e1_run2_20261202``) 的曝光阶梯: 0.05 ms 峰值
#: ~2637 counts (满量程 4095 / 饱和阈值 3890), 0.2 ms 即削顶. 0.5 ms 会全帧饱和,
#: 0 级指标被削平 → 每一对都判 no_transition. 换光路/换日必须先跑
#: ``probe_optical_path_validity.py`` 重标定, 再据此档位改 ``--exposure-ms``.
DEFAULT_EXPOSURE_MS = 0.05
#: 汇总表文件名.
SUMMARY_CSV_NAME = "flip_gray_sweep_summary.csv"
SUMMARY_JSON_NAME = "flip_gray_sweep_summary.json"

#: 汇总 CSV 列 (顺序即表头顺序); ``t_settle_ms`` 在 upper_bound_only 行留空.
CSV_COLUMNS: tuple[str, ...] = (
    "seq",
    "repeat",
    "gray_a",
    "gray_b",
    "delta_gray",
    "direction",
    "status",
    "t_response_ms",
    "t_settle_ms",
    "t_settle_dwell_ms",
    "t_settle_slope_ms",
    "t_settle_upper_bound_ms",
    "frames_to_settle",
    "fps_measured",
    "fps_requested",
    "median_frame_interval_ms",
    "n_frames",
    "exposure_ms",
    "bit_depth",
    "pattern",
    "saturated_frame_count",
    "run_dir",
    "caveats",
)

#: 上界判读的状态名 (t_settle 小于单帧间隔).
STATUS_UPPER_BOUND = "upper_bound_only"
STATUS_MEASURED = "measured"
STATUS_NOT_SETTLED = "not_settled"
STATUS_NO_TRANSITION = "no_transition"
STATUS_ERROR = "error"

#: 一致性汇总所需的最少重复次数 (同 gray 对).
MIN_REPEAT_FOR_CONSISTENCY = 3
#: t_response/t_settle 相对中位数的允许偏离 (20%).
REPEAT_CONSISTENCY_TOL = 0.2


@dataclass(frozen=True)
class FlipPair:
    """一对相位翻转灰度 (起点 ``gray_a`` → 终点 ``gray_b``)."""

    gray_a: int
    gray_b: int

    def __post_init__(self) -> None:
        for name, value in (("gray_a", self.gray_a), ("gray_b", self.gray_b)):
            gray = int(value)
            if not SWEEP_GRAY_MIN <= gray <= SWEEP_GRAY_MAX:
                raise ValueError(
                    f"{name}={gray} 越界: 灰度必须落在 "
                    f"{SWEEP_GRAY_MIN}..{SWEEP_GRAY_MAX} (避开 1023 clip / 1024 回绕)"
                )
        if int(self.gray_a) == int(self.gray_b):
            raise ValueError(
                f"gray_a == gray_b == {self.gray_a}: 相位没有阶跃, 无法测翻转速度"
            )

    @property
    def delta_gray(self) -> int:
        """阶跃幅度 (灰度码), 恒为非负."""
        return abs(int(self.gray_b) - int(self.gray_a))

    @property
    def direction(self) -> str:
        """方向: ``gray_b > gray_a`` 为 ``up``, 否则 ``down``."""
        return "up" if int(self.gray_b) > int(self.gray_a) else "down"


def parse_gray_pairs(text: str) -> list[FlipPair]:
    """解析 ``"0:16,16:0,510:1022"`` 形式的 gray 对清单 (逗号分隔, 冒号/逗号分隔对)."""
    pairs: list[FlipPair] = []
    for token in (part.strip() for part in str(text).split(",")):
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"gray 对 {token!r} 缺少分隔符 (期望 '起点:终点')")
        start, end = (piece.strip() for piece in token.split(":", 1))
        pairs.append(FlipPair(gray_a=int(start), gray_b=int(end)))
    if not pairs:
        raise ValueError(f"gray 对清单为空: {text!r}")
    return pairs


def _parse_int_list(text: str) -> list[int]:
    values = [int(part.strip()) for part in str(text).split(",") if part.strip()]
    if not values:
        raise ValueError(f"整数列表为空: {text!r}")
    return values


def build_pairs(deltas: Sequence[int], anchors: Sequence[int]) -> list[FlipPair]:
    """按 Δgray 档位与起点锚生成升/降成对的 gray 对清单.

    对每个锚 ``a`` 与每个 Δ: ``(a, a+Δ)`` 为 ``up``, ``(a+Δ, a)`` 为 ``down``.
    起点锚同时决定两个方向的**起点灰度**; ``a=0`` 只覆盖低起点, 再加
    ``--anchors 0,510`` 可覆盖高起点 (终点最多到 1022).
    """
    pairs: list[FlipPair] = []
    seen: set[tuple[int, int]] = set()
    for anchor in (int(v) for v in anchors):
        for delta in (int(v) for v in deltas):
            if delta <= 0:
                raise ValueError(f"Δgray 必须为正: {delta}")
            high = anchor + delta
            if anchor < SWEEP_GRAY_MIN or high > SWEEP_GRAY_MAX:
                logger.warning(
                    "跳过越界组合 anchor={} delta={} (终点 {} > {})",
                    anchor,
                    delta,
                    high,
                    SWEEP_GRAY_MAX,
                )
                continue
            for pair in (FlipPair(anchor, high), FlipPair(high, anchor)):
                key = (pair.gray_a, pair.gray_b)
                if key in seen:
                    continue
                seen.add(key)
                pairs.append(pair)
    if not pairs:
        raise ValueError("没有任何合法的 gray 对 (锚 + Δ 全部越界)")
    return pairs


def settle_status(
    *,
    t_response_ms: float | None,
    t_settle_ms: float | None,
    median_interval_ms: float | None,
) -> str:
    """给一对翻转的稳定时间判读状态.

    * 无可分辨跃迁 (``t_response is None``) → ``no_transition``;
    * 未进入稳定带 (``t_settle is None``) → ``not_settled``;
    * ``t_settle`` 小于一帧间隔 → ``upper_bound_only`` (只报上界);
    * 否则 ``measured``.
    """
    if t_response_ms is None:
        return STATUS_NO_TRANSITION
    if t_settle_ms is None:
        return STATUS_NOT_SETTLED
    if median_interval_ms is not None and t_settle_ms < median_interval_ms:
        return STATUS_UPPER_BOUND
    return STATUS_MEASURED


@dataclass
class FlipRecord:
    """汇总表的一行 (一对 gray 翻转的测量结果)."""

    seq: int
    gray_a: int
    gray_b: int
    delta_gray: int
    direction: str
    status: str
    t_response_ms: float | None
    t_settle_ms: float | None
    t_settle_dwell_ms: float | None
    t_settle_slope_ms: float | None
    t_settle_upper_bound_ms: float | None
    frames_to_settle: int | None
    fps_measured: float | None
    fps_requested: float | None
    median_frame_interval_ms: float | None
    n_frames: int
    exposure_ms: float
    pattern: str
    saturated_frame_count: int
    run_dir: str
    caveats: list[str] = field(default_factory=list)
    repeat: int = 1
    bit_depth: int | None = None  # 输出位深（8/12/16）

    def to_row(self) -> dict[str, str]:
        """CSV 行: ``None`` 一律空串, 数值保留可读精度."""
        return {
            "seq": str(self.seq),
            "repeat": str(self.repeat),
            "gray_a": str(self.gray_a),
            "gray_b": str(self.gray_b),
            "delta_gray": str(self.delta_gray),
            "direction": self.direction,
            "status": self.status,
            "t_response_ms": _fmt_fixed_or_empty(self.t_response_ms, 3),
            "t_settle_ms": _fmt_fixed_or_empty(self.t_settle_ms, 3),
            "t_settle_dwell_ms": _fmt_fixed_or_empty(self.t_settle_dwell_ms, 3),
            "t_settle_slope_ms": _fmt_fixed_or_empty(self.t_settle_slope_ms, 3),
            "t_settle_upper_bound_ms": _fmt_fixed_or_empty(self.t_settle_upper_bound_ms, 3),
            "frames_to_settle": ""
            if self.frames_to_settle is None
            else str(self.frames_to_settle),
            "fps_measured": _fmt_fixed_or_empty(self.fps_measured, 2),
            "fps_requested": _fmt_fixed_or_empty(self.fps_requested, 2),
            "median_frame_interval_ms": _fmt_fixed_or_empty(self.median_frame_interval_ms, 3),
            "n_frames": str(self.n_frames),
            "exposure_ms": _fmt_fixed_or_empty(self.exposure_ms, 3),
            "bit_depth": str(self.bit_depth) if self.bit_depth is not None else "",
            "pattern": self.pattern,
            "saturated_frame_count": str(self.saturated_frame_count),
            "run_dir": self.run_dir,
            "caveats": " | ".join(self.caveats),
        }

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _fmt_fixed_or_empty(value: float | None, digits: int) -> str:
    return "" if value is None else f"{float(value):.{digits}f}"


def _median_interval_ms(payload: dict[str, Any]) -> float | None:
    """阶跃段相邻帧间隔的中位数 (ms); 无有效间隔时返回 ``None``."""
    raw = payload.get("frame_intervals_ms") or []
    values = [float(v) for v in raw if float(v) > 0.0]
    if not values:
        return None
    return float(statistics.median(values))


def build_record(
    seq: int,
    pair: FlipPair,
    outcome: Any,
    config: SpeedConfig,
    run_dir: Path,
    *,
    repeat: int = 1,
) -> FlipRecord:
    """把 ``SpeedMeasurementResult`` 压成汇总表的一行, 并写上界/失效判读."""
    payload = outcome.payload
    result = outcome.result
    interval_ms = _median_interval_ms(payload)
    fps_measured = float(payload.get("fps_measured") or 0.0)
    caveats: list[str] = list(payload.get("caveats") or [])

    if fps_measured <= 0.0 and interval_ms:
        fps_measured = 1000.0 / interval_ms
        caveats.append("fps_measured 原为 0 (时间戳分辨率不足), 已用帧间隔中位数回算.")
    if interval_ms is None:
        caveats.append("无有效帧间隔: 上界限无法判定, 时间只按请求帧率解读.")

    status = settle_status(
        t_response_ms=result.t_response_ms,
        t_settle_ms=result.t_settle_ms,
        median_interval_ms=interval_ms,
    )
    t_settle_reported: float | None = None
    t_settle_upper_bound: float | None = None
    if status == STATUS_UPPER_BOUND:
        t_settle_upper_bound = result.t_settle_ms
        caveats.append(
            "t_settle 小于单帧间隔 "
            f"({_fmt_fixed_or_empty(interval_ms, 3)} ms): 只报上界 (upper_bound_only), "
            "不是精确稳定时间; 需要更高帧率才能分辨."
        )
    else:
        t_settle_reported = result.t_settle_ms

    if status == STATUS_NOT_SETTLED:
        window_hint = (
            f"{float(config.capture_window_s):.1f}s 墙钟窗口 (帧上限 {int(config.n_frames)})"
            if config.capture_window_s is not None
            else f"{int(config.n_frames)} 帧"
        )
        caveats.append(
            f"未在 {window_hint} 内进入稳定带: "
            "加长 --capture-window-s/--n-frames 或降曝光重测."
        )
    if status == STATUS_NO_TRANSITION:
        caveats.append(
            "0 级指标无可分辨跃迁: 检查 --pattern(默认 blaze)、曝光与 gray 对幅度."
        )
    if (
        result.t_response_ms is not None
        and interval_ms is not None
        and result.t_response_ms < interval_ms
    ):
        caveats.append("响应时间小于单帧间隔, 同样是上界而非精确值.")

    saturated = payload.get("saturated_frames") or []
    if saturated:
        caveats.append(
            f"检测到 {len(saturated)} 帧接近满量程 (索引 {list(saturated)[:5]}): "
            "0 级峰值削顶会压低幅度, 请降曝光重测."
        )

    return FlipRecord(
        seq=seq,
        gray_a=pair.gray_a,
        gray_b=pair.gray_b,
        delta_gray=pair.delta_gray,
        direction=pair.direction,
        status=status,
        t_response_ms=result.t_response_ms,
        t_settle_ms=t_settle_reported,
        t_settle_dwell_ms=result.t_settle_dwell_ms,
        t_settle_slope_ms=result.t_settle_slope_ms,
        t_settle_upper_bound_ms=t_settle_upper_bound,
        frames_to_settle=result.frames_to_settle,
        fps_measured=fps_measured if fps_measured > 0.0 else None,
        fps_requested=float(payload.get("fps_requested") or 0.0) or None,
        median_frame_interval_ms=interval_ms,
        n_frames=int(config.n_frames),
        exposure_ms=float(config.exposure_ms),
        bit_depth=config.bit_depth,
        pattern=str(config.pattern),
        saturated_frame_count=len(saturated),
        run_dir=str(run_dir),
        caveats=caveats,
        repeat=int(repeat),
    )


def _error_record(
    seq: int,
    pair: FlipPair,
    config: SpeedConfig,
    run_dir: Path,
    exc: BaseException,
    *,
    repeat: int = 1,
) -> FlipRecord:
    """单对失败时的一行 (数值列留空, 错误写进 caveats)."""
    return FlipRecord(
        seq=seq,
        gray_a=pair.gray_a,
        gray_b=pair.gray_b,
        delta_gray=pair.delta_gray,
        direction=pair.direction,
        status=STATUS_ERROR,
        t_response_ms=None,
        t_settle_ms=None,
        t_settle_dwell_ms=None,
        t_settle_slope_ms=None,
        t_settle_upper_bound_ms=None,
        frames_to_settle=None,
        fps_measured=None,
        fps_requested=None,
        median_frame_interval_ms=None,
        n_frames=int(config.n_frames),
        exposure_ms=float(config.exposure_ms),
        bit_depth=config.bit_depth,
        pattern=str(config.pattern),
        saturated_frame_count=0,
        run_dir=str(run_dir),
        caveats=[f"测量失败: {type(exc).__name__}: {exc}"],
        repeat=int(repeat),
    )


def run_sweep(
    pairs: Sequence[FlipPair],
    base_config: SpeedConfig,
    out_dir: Path,
    *,
    repeat: int = 1,
    slm_factory: Callable[[Any], Any] | None = None,
    camera_factory: Callable[[Any], Any] | None = None,
    lock_factory: Callable[[], Any] | None = None,
    save_frames: bool = False,
) -> list[FlipRecord]:
    """逐对执行 ``run_speed_measurement``, 返回汇总行 (不写汇总表).

    每对各自的产物落在 ``out_dir/<seq>_<dir>_a.._b../``; ``repeat > 1`` 时
    第 ri 次落在 ``.../r{ri:02d}/`` 子目录, 避免覆盖. 设备与台面锁的打开/
    释放仍由 ``run_speed_measurement`` 负责 (本函数只把工厂透传).
    ``slm_factory``/``camera_factory`` 注入测试替身时即离线运行; 都不注入时
    才是真设备.
    """
    n_repeat = int(repeat)
    if n_repeat < 1:
        raise ValueError(f"repeat 必须 >= 1, 收到 {repeat}")
    out_dir = Path(out_dir)
    _guard_derived_dir(out_dir)
    records: list[FlipRecord] = []
    total = len(pairs)
    for seq, pair in enumerate(pairs, start=1):
        pair_dir = out_dir / f"{seq:02d}_{pair.direction}_a{pair.gray_a}_b{pair.gray_b}"
        for ri in range(1, n_repeat + 1):
            run_dir = pair_dir if n_repeat == 1 else pair_dir / f"r{ri:02d}"
            tag = f"flip_{pair.direction}_{pair.gray_a}_{pair.gray_b}"
            if n_repeat > 1:
                tag += f"_r{ri:02d}"
            config = replace(
                base_config,
                out_dir=run_dir,
                gray_a=pair.gray_a,
                gray_b=pair.gray_b,
                tag=tag,
                save_frames=save_frames,
            )
            logger.info(
                "扫 [{}/{}] 第 {}/{} 次 {} {}→{} Δ={} 曝光={}ms 帧数={}",
                seq,
                total,
                ri,
                n_repeat,
                pair.direction,
                pair.gray_a,
                pair.gray_b,
                pair.delta_gray,
                config.exposure_ms,
                config.n_frames,
            )
            try:
                outcome = run_speed_measurement(
                    config,
                    slm_factory=slm_factory,
                    camera_factory=camera_factory,
                    lock_factory=lock_factory,
                )
            except Exception as exc:  # 单次失败不中断整轮: 偶发超时不该让已采数据白费
                logger.warning(
                    "扫 [{}/{}] 第 {}/{} 次失败: {}: {}",
                    seq, total, ri, n_repeat, type(exc).__name__, exc,
                )
                records.append(_error_record(seq, pair, config, run_dir, exc, repeat=ri))
                continue
            records.append(build_record(seq, pair, outcome, config, run_dir, repeat=ri))
    return records


def repeat_consistency(records: Sequence[FlipRecord]) -> list[dict[str, Any]]:
    """同 gray 对重复 >=3 次时, 统计 t_response/t_settle 相对中位数的偏离.

    判据: 所有非空值与中位数的相对偏离 <= 20% 视为 ``consistent``, 否则
    ``inconsistent``; 中位数为 0 时只有全部为 0 才 consistent.
    ``upper_bound_only`` 行的 ``t_settle_ms`` 为空, 不参与 settle 比较.
    """
    groups: dict[tuple[int, int], list[FlipRecord]] = {}
    for record in records:
        groups.setdefault((record.gray_a, record.gray_b), []).append(record)

    entries: list[dict[str, Any]] = []
    for (gray_a, gray_b), rows in sorted(groups.items()):
        if len(rows) < MIN_REPEAT_FOR_CONSISTENCY:
            continue
        entry: dict[str, Any] = {
            "gray_a": gray_a,
            "gray_b": gray_b,
            "n_repeats": len(rows),
            "n_status_measured": sum(1 for r in rows if r.status == STATUS_MEASURED),
            "n_status_upper_bound": sum(
                1 for r in rows if r.status == STATUS_UPPER_BOUND
            ),
        }
        for attribute in (
            "t_response_ms",
            "t_settle_ms",
            "t_settle_dwell_ms",
            "t_settle_slope_ms",
        ):
            values = [
                float(value)
                for record in rows
                if (value := getattr(record, attribute)) is not None
            ]
            if not values:
                entry[attribute] = {"n": 0, "verdict": "n/a"}
                continue
            median = statistics.median(values)
            reported = {
                "n": len(values),
                "values_ms": [round(value, 3) for value in values],
                "median_ms": round(median, 3),
            }
            if median == 0.0 and not all(value == 0.0 for value in values):
                reported.update(
                    max_relative_deviation=None,
                    verdict="inconsistent",
                    reason="中位数为 0 且存在非零值, 相对偏离无定义",
                )
            else:
                max_dev = (
                    0.0
                    if median == 0.0
                    else max(abs(value - median) / median for value in values)
                )
                reported.update(
                    max_relative_deviation=round(max_dev, 4),
                    verdict=(
                        "consistent"
                        if max_dev <= REPEAT_CONSISTENCY_TOL
                        else "inconsistent"
                    ),
                )
            entry[attribute] = reported
        entries.append(entry)
    return entries


def write_summary(
    records: Sequence[FlipRecord], out_dir: Path, *, plan: dict[str, Any] | None = None
) -> tuple[Path, Path]:
    """写汇总 CSV + JSON, 返回两个路径.

    ``plan`` 给定时并入 JSON (扫描参数与 gray 对清单), 便于事后归因.
    """
    out_dir = Path(out_dir)
    _guard_derived_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / SUMMARY_CSV_NAME
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_row())

    payload: dict[str, Any] = {
        "instrument": "SLM 相位翻转灰度差扫描 (SLM+CCD 组合响应)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "csv_columns": list(CSV_COLUMNS),
        "status_legend": {
            STATUS_MEASURED: "t_settle 不小于单帧间隔, 可作为下界/估计值",
            STATUS_UPPER_BOUND: "t_settle 小于单帧间隔, t_settle_ms 为空, 只报上界",
            STATUS_NOT_SETTLED: "未在采集帧数内进入稳定带",
            STATUS_NO_TRANSITION: "0 级指标无可分辨跃迁",
            STATUS_ERROR: "该对测量失败, 原因见 caveats",
        },
        "caveats": [
            "测的是 SLM+CCD 组合响应, 时间分辨率受相机帧率限制.",
            "每对调用一次 run_speed_measurement: 设备 (SLM/相机) 开关与台面锁都按对计.",
            "Δgray 相同的 up/down 两行起点不同: 比较方向时先核对 gray_a.",
        ],
        "records": [record.to_json() for record in records],
        "repeat_consistency": repeat_consistency(records),
    }
    if plan is not None:
        payload["plan"] = plan
    json_path = out_dir / SUMMARY_JSON_NAME
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("汇总已保存: {} / {}", csv_path, json_path)
    return csv_path, json_path


def _guard_derived_dir(out_dir: Path) -> None:
    """拒绝把派生产物写进 ``dump/`` (原始数据目录) —— 只允许派生目录."""
    parts = out_dir.resolve().parts
    if any(part.lower() == "dump" for part in parts):
        raise ValueError(f"out-dir 不得位于 dump/ 原始数据目录: {out_dir}")


def build_plan(
    pairs: Sequence[FlipPair],
    out_dir: Path,
    base_config: SpeedConfig,
    *,
    repeat: int = 1,
) -> dict[str, Any]:
    """扫描计划 (plan.json): 灰度对清单、运行目录、参数与实验前确认项."""
    runs = [
        {
            "seq": seq,
            "gray_a": pair.gray_a,
            "gray_b": pair.gray_b,
            "delta_gray": pair.delta_gray,
            "direction": pair.direction,
            "run_dir": str(
                out_dir / f"{seq:02d}_{pair.direction}_a{pair.gray_a}_b{pair.gray_b}"
            ),
        }
        for seq, pair in enumerate(pairs, start=1)
    ]
    return {
        "instrument": "SLM 相位翻转灰度差扫描 (SLM+CCD 组合响应)",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "out_dir": str(out_dir),
        "execute": False,
        "parameters": {
            "exposure_ms": base_config.exposure_ms,
            "n_frames": base_config.n_frames,
            "capture_window_s": base_config.capture_window_s,
            "repeat": int(repeat),
            "baseline_window": base_config.baseline_window,
            "settle_window": base_config.settle_window,
            "settle_fraction": base_config.settle_fraction,
            "response_fraction": base_config.response_fraction,
            "pattern": base_config.pattern,
            "period_px": base_config.period_px,
            "settle_s": base_config.settle_s,
            "slm_number": base_config.slm_number,
            "wavelength_nm": base_config.wavelength_nm,
            "cam_type": base_config.cam_type,
            "cam_id": base_config.cam_id,
            "roi_center": list(base_config.roi_center)
            if base_config.roi_center is not None
            else None,
            "roi_size": list(base_config.roi_size)
            if base_config.roi_size is not None
            else None,
            "metric": base_config.metric,
            "window_radius": int(base_config.window_radius),
            "reference_mode": getattr(base_config, "reference_mode", "none"),
            "reference_inner_px": int(getattr(base_config, "reference_inner_px", 0)),
            "reference_outer_px": int(getattr(base_config, "reference_outer_px", 0)),
            "zero_center": list(base_config.zero_center)
            if base_config.zero_center is not None
            else None,
            "dwell_frames": max(1, int(base_config.dwell_frames)),
            "slope_window": max(1, int(base_config.slope_window)),
            "slope_stable_windows": max(1, int(base_config.slope_stable_windows)),
            "slope_threshold_frac": float(base_config.slope_threshold_frac),
            "bit_depth": base_config.bit_depth,
        },
        "gray_pairs": runs,
        "n_pairs": len(runs),
        "summary_files": [SUMMARY_CSV_NAME, SUMMARY_JSON_NAME],
        "warnings": [
            "每对每次重复 = 一次设备 open/close + 一次台面锁; "
            f"{len(runs)} 对 × {int(repeat)} 次意味着 {len(runs) * int(repeat)} 次开关, "
            "实验前请确认耗时可接受.",
            "灰度限定 0..1022 (1023 被 clip, 1024 回绕成 0).",
            "Δgray 小于噪声阈时 0 级调制度弱, 需更高曝光或更大 Δ 才能看到跃迁.",
            "blaze 的 0 级效率 η0=sinc²(Φ/2) 在 g≈0 与 g≈993 处取极大/极小、"
            "斜率≈0: 锚 0 的小 Δ 只产生极小的 0 级变化 (可能判 no_transition)."
            " 小 Δ 建议用中段锚 (如 --anchors 0,250: 250 兼顾信号强度与斜率),"
            " φ 与灰度关系见 build_pattern 的 blaze 分支.",
        ],
        "needs_operator_confirmation": [
            "exposure_ms (默认 0.05 ms 取自 2026-12-02 光路探针: 0.2 ms 即削顶)"
            " —— 换光路/换日必先跑 probe_optical_path_validity.py 重标定,"
            " 确认最亮帧(gray≈0/1022 的 0 级峰)低于饱和阈值 3890 再实验",
            "gray 对清单 (默认 Δ=16/64/128/256/512, 锚 0, 升降成对)",
            "n_frames (默认 80: 足以覆盖 ~0.1-1 s 的稳定过程)",
        ],
    }


def _parse_roi_arg(value: str | None) -> tuple[int, int] | None:
    """解析 'X,Y' 形式的 ROI 参数为 (x, y) 元组."""
    if value is None:
        return None
    try:
        parts = value.split(",")
        if len(parts) != 2:
            raise ValueError("必须为 'X,Y' 格式")
        x = int(parts[0].strip())
        y = int(parts[1].strip())
        if x <= 0 or y <= 0:
            raise ValueError("X,Y 必须为正整数")
        return (x, y)
    except Exception as e:
        raise ValueError(f"无效的 ROI 参数 '{value}': {e}")


def _build_base_config(args: argparse.Namespace) -> SpeedConfig:
    """从 CLI 参数建 ``SpeedConfig`` (只含全会话共享的字段)."""
    return SpeedConfig(
        out_dir=Path(args.out_dir),
        slm_number=args.slm_number,
        wavelength_nm=args.wavelength_nm,
        cam_type=args.cam_type,
        cam_id=args.cam_id,
        exposure_ms=args.exposure_ms,
        gray_a=0,
        gray_b=1,
        n_frames=args.n_frames,
        capture_window_s=args.capture_window_s,
        settle_s=args.settle_s,
        pattern=args.pattern,
        period_px=args.period_px,
        save_frames=args.save_frames,
        tag="phase_speed",
        baseline_window=args.baseline_window,
        settle_window=args.settle_window,
        settle_fraction=args.settle_fraction,
        response_fraction=args.response_fraction,
        roi_center=_parse_roi_arg(args.roi_center),
        roi_size=_parse_roi_arg(args.roi_size),
        metric=args.metric,
        window_radius=args.window_radius,
        reference_mode=args.reference_mode,
        reference_inner_px=args.reference_inner_px,
        reference_outer_px=args.reference_outer_px,
        zero_center=_parse_roi_arg(args.zero_center),
        dwell_frames=args.dwell_frames,
        slope_window=args.slope_window,
        slope_stable_windows=args.slope_stable_windows,
        slope_threshold_frac=args.slope_threshold_frac,
        bit_depth=args.bit_depth,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按 gray 对清单扫描 SLM 相位翻转的光学稳定时间 (SLM+CCD 组合响应).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="产物目录 (默认派生目录, 禁止 dump/)",
    )
    parser.add_argument(
        "--pairs",
        default=None,
        help="显式 gray 对 '起点:终点,起点:终点' (给定则覆盖 --deltas/--anchors)",
    )
    parser.add_argument(
        "--deltas", default="16,64,128,256,512", help="Δgray 档位, 逗号分隔"
    )
    parser.add_argument(
        "--anchors", default="0", help="起点锚, 逗号分隔 (0 只盖低起点)"
    )
    parser.add_argument(
        "--exposure-ms",
        type=float,
        default=DEFAULT_EXPOSURE_MS,
        help=(
            "相机曝光 ms (默认 0.05, 取自 2026-12-02 光路探针; 换光路/换日先跑"
            " probe_optical_path_validity.py 重标定, 确认最亮帧不削顶)"
        ),
    )
    parser.add_argument(
        "--n-frames", type=int, default=80, help="阶跃后采集帧数 (capture-window-s 给定时作帧数硬上限)"
    )
    parser.add_argument(
        "--capture-window-s",
        type=float,
        default=None,
        help=(
            "阶跃后按墙钟秒数采集 (给定时实际帧数由真实帧率决定, n-frames 只作上限; "
            "ROI 提帧率后避免窗口截断稳定过程; 默认 None=固定帧数)"
        ),
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="同一 gray 对重复次数 (≥1; ≥3 次时汇总 t_response/t_settle 一致性 ±20%%)",
    )
    parser.add_argument(
        "--settle-s", type=float, default=0.0, help="写 A 后的额外稳定秒数"
    )
    parser.add_argument(
        "--pattern",
        choices=("flat", "blaze"),
        default="blaze",
        help="blaze 才能让 0 级亮度随相位变化 (flat 平场 0 级几乎不变)",
    )
    parser.add_argument(
        "--period-px", type=float, default=16.0, help="blaze 光栅周期 px"
    )
    parser.add_argument("--save-frames", action="store_true", help="保存原始帧 npz")
    parser.add_argument("--baseline-window", type=int, default=3, help="基准电平帧数")
    parser.add_argument("--settle-window", type=int, default=3, help="终值电平帧数")
    parser.add_argument("--settle-fraction", type=float, default=0.1, help="稳定带比例")
    parser.add_argument(
        "--response-fraction", type=float, default=0.9, help="响应判据比例"
    )
    parser.add_argument(
        "--metric",
        choices=("peak", "window_sum"),
        default="peak",
        help="远场指标: peak=中心单像素 (默认); window_sum=中心窗口扣背景求和",
    )
    parser.add_argument(
        "--window-radius", type=int, default=16, help="window_sum 窗口半径 px"
    )
    parser.add_argument(
        "--reference-mode", choices=("none", "annulus"), default="none",
        help="参考通道: annulus=signal/reference 消乘性共模闪烁 (默认 none=旧行为)",
    )
    parser.add_argument(
        "--reference-inner-px", type=int, default=0,
        help="参考环形区内半径 px (<=0 取 window_radius+8)",
    )
    parser.add_argument(
        "--reference-outer-px", type=int, default=0,
        help="参考环形区外半径 px (<=0 取帧边界)",
    )
    parser.add_argument(
        "--zero-center",
        default=None,
        help="0 级中心 (ROW,COL), 如 1105,1226; 默认 None=逐帧 argmax",
    )
    parser.add_argument(
        "--dwell-frames", type=int, default=10, help="驻留稳定判据窗口帧数"
    )
    parser.add_argument(
        "--slope-window", type=int, default=10, help="斜率稳定判据窗口帧数"
    )
    parser.add_argument(
        "--slope-stable-windows",
        type=int,
        default=5,
        help="斜率稳定判据需连续满足的窗口数",
    )
    parser.add_argument(
        "--slope-threshold-frac",
        type=float,
        default=0.05,
        help="斜率阈值占阶跃幅度比例 (默认 0.05); 对绝对电平漂移鲁棒",
    )
    parser.add_argument(
        "--bit-depth",
        type=int,
        choices=(8, 12, 16),
        default=None,
        help=(
            "相机输出位深 (默认 None=不切换, 沿用相机当前位深). "
            "8bit 下 0 级阶跃仅约 3 counts, SNR 不足以判稳定时间; "
            "12bit 分辨率约 ×16 (Mono12), 判据需据此换算满量程"
        ),
    )
    parser.add_argument(
        "--roi-center",
        default=None,
        help="相机 ROI 中心 (col,row), 如 1226,1105 (实测 0 级位置); 默认全帧",
    )
    parser.add_argument(
        "--roi-size",
        default=None,
        help="相机 ROI 尺寸 (宽,高), 如 128,128; 默认全帧",
    )
    parser.add_argument("--slm-number", type=int, default=1, help="SLM 设备编号")
    parser.add_argument(
        "--wavelength-nm", type=int, default=1064, help="SLM 工作波长 nm"
    )
    parser.add_argument("--cam-type", default="daheng", help="相机后端类型")
    parser.add_argument("--cam-id", type=int, default=0, help="相机编号")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="真正打开设备并采集 (默认只写 plan.json)",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def _print_records(records: Sequence[FlipRecord]) -> None:
    """终端汇总表 (用 print: loguru 的 {} 占位不支持列宽格式)."""
    header = f"{'seq':<3} {'a->b':<8} {'dG':>5} {'dir':<5} {'status':<17} {'t_resp':>8} {'t_settle':>8} {'fps':>8} {'interval':>8} {'frames':>6}"
    print(header)
    for record in records:
        t_settle = (
            f"<={_fmt_fixed_or_empty(record.t_settle_upper_bound_ms, 3)}"
            if record.status == STATUS_UPPER_BOUND
            else _fmt_fixed_or_empty(record.t_settle_ms, 3)
        )
        frames = "" if record.frames_to_settle is None else record.frames_to_settle
        print(
            f"{record.seq:<3} "
            f"{record.gray_a}->{record.gray_b:<5} "
            f"{record.delta_gray:>5} "
            f"{record.direction:<5} "
            f"{record.status:<17} "
            f"{_fmt_fixed_or_empty(record.t_response_ms, 3):>8} "
            f"{t_settle:>8} "
            f"{_fmt_fixed_or_empty(record.fps_measured, 2):>8} "
            f"{_fmt_fixed_or_empty(record.median_frame_interval_ms, 3):>8} "
            f"{str(frames):>6}"
        )


def _print_consistency(entries: Sequence[dict[str, Any]]) -> None:
    """终端打印同 gray 对重复一致性 (只有 >=3 次才有条目)."""
    if not entries:
        return
    print("同 gray 对重复一致性 (相对中位数, 容差 ±20%):")
    for entry in entries:
        for attribute in (
            "t_response_ms",
            "t_settle_ms",
            "t_settle_dwell_ms",
            "t_settle_slope_ms",
        ):
            stat = entry[attribute]
            print(
                f"  {entry['gray_a']}->{entry['gray_b']} {attribute}: "
                f"n={stat['n']} 中位={stat.get('median_ms')} "
                f"最大偏差={stat.get('max_relative_deviation')} {stat['verdict']}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口: 默认只写扫描计划; ``--execute`` 才打开设备."""
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    _guard_derived_dir(out_dir)
    pairs = (
        parse_gray_pairs(args.pairs)
        if args.pairs
        else build_pairs(_parse_int_list(args.deltas), _parse_int_list(args.anchors))
    )
    base_config = _build_base_config(args)
    plan = build_plan(pairs, out_dir, base_config, repeat=args.repeat)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.execute:
        logger.info(
            "plan-only: 已写 {} ({} 对). --execute 才打开设备.",
            out_dir / "plan.json",
            len(pairs),
        )
        return 0

    logger.info(
        "执行扫描: {} 对 × {} 次, 每次设备 open/close (台面锁由 run_speed_measurement 持有)",
        len(pairs),
        args.repeat,
    )
    records = run_sweep(
        pairs, base_config, out_dir, repeat=args.repeat, save_frames=args.save_frames
    )
    write_summary(records, out_dir, plan=plan)
    _print_records(records)
    _print_consistency(repeat_consistency(records))
    failures = sum(1 for record in records if record.status == STATUS_ERROR)
    upper_bounds = sum(1 for record in records if record.status == STATUS_UPPER_BOUND)
    logger.info(
        "完成: {} 行, 失败 {}, 只报上界 {}; 产物 {}",
        len(records),
        failures,
        upper_bounds,
        out_dir,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
