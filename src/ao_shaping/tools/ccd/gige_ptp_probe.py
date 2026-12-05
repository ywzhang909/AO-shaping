"""GigE PTP (IEEE 1588) 时钟对齐验证探针。

为什么需要这个工具
------------------
双光斑快反 (``tools/dual_spot_fsm``) 的帧配对目前是**软件配对**: 每个控制周期逐机
``get_image()`` 取一帧, 再用 group id 配对。这只能保证「同一个控制周期内各自取到
一帧」, 不能保证两帧在**传感器曝光时刻**上对齐 —— 曝光正在进行时, 先取到的那台
相机的帧已经开始积分, 后取到的那台的帧还没开始。对静止场景无影响; 对快反镜/运动
目标, 两帧之间可能差好几个曝光时长, 质心位置混着时间差。

硬件级对齐有两条路: 硬件触发 (外部信号同步曝光开始) 或 GigE PTP (IEEE 1588 时钟
同步, 让两台相机的**时间戳**共用同一条时基)。本探针验证的是**第二条路的现状态**:
在给定的网络/相机配置下, 两台相机的帧时间戳到底对不对齐、对齐到什么程度。

这个工具不配置 PTP
------------------
gxipy 2.0.2105.9261 只封装了 ``TimestampTickFrequency`` / ``TimestampLatch`` /
``TimestampLatchValue`` / ``TimestampReset`` (整数/命令特征), **没有**封装 IEEE 1588
的配置节点 (``GevIEEE1588`` 等), gxidef 枚举里也没有相关 feature ID, 也没有按名字
访问任意 GenICam 节点的入口。也就是说: **当前 SDK 不能从 Python 侧开启/配置 PTP**,
PTP 只能由 GigE 相机各自的配置工具 (厂商 web 界面 / SDK 配置软件 / 交换机 PTP
profile) 开启。因此本探针只负责**验证** PTP 是否已让两相机时基对齐。

它验证什么 (假设备下全部可离线测, 实验系统只读, 不改设备配置)
----------------------------------------------------------
1. 每台相机的帧时间戳特征: SDK 帧对象 ``get_timestamp()`` (设备内部时钟的整数
   tick) 与 ``TimestampTickFrequency`` (tick 频率 Hz), 换算成秒。时间戳全 0
   (或全不推进) ⇒ 该相机没有输出有效时间戳 —— 最常见原因是时基未同步/未开启。
2. 两台相机的**配对**: 交替取帧 (A, B, A, B, ...), 逐对统计
   ``Δt = ts_B - ts_A`` 的均值 / 标准差 / 最大值, 以及漂移斜率 (最小二乘拟合
   ``Δt`` 对 A 的秒时间戳)。PTP 已同步的典型特征是 Δt 均值接近常数、标准差小
   (远小于曝光时长), 漂移斜率接近 0。
3. 时基频率一致性: 两机 ``TimestampTickFrequency`` 必须一致, 不一致时 Δt 无意义
   (不同 tick 比例, 先各自换算成秒再相减)。

离线自检 ``--no-hw`` 打印采集计划, 不打开任何设备, 因此可以放进 CI。

落盘 (``--out`` 目录)
---------------------
- ``summary.npz``: 一律用 ``save_summary_npz`` (``utils/io/npz_summary.py``)。
- ``sync_series.json``: 帧级时间戳与配对结果 (含逐帧 ts/Δt), 供事后画图/复核。

与 ``tools/dual_spot_fsm/acquisition.py`` 的关系
------------------------------------------------
该模块的 ``pairing_deadline_s`` / 超时口径是**控制周期内**的配对, 本探针是**事后的
时基对齐验证工具** —— 测量的是两相机时钟差, 不涉及控制闭环, 也不改动采集代码。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Sequence

import click
import numpy as np
from loguru import logger

from ao_shaping.utils.cli.params import option, with_params
from ao_shaping.utils.io.npz_summary import save_summary_npz

#: 默认采集帧数。双机各取这么多帧再配对。
N_FRAMES_DEFAULT = 50

#: 默认帧间隔 (秒)。帧率远高于此的相机按此节奏采样, 避免一次性倾泻。
PERIOD_S_DEFAULT = 0.2

#: 默认输出目录 (相对仓库根)。
OUT_DEFAULT = "data/gige_ptp"

#: 帧时间戳全为 0 时认为是「未同步/无时间戳」而不是「恰好是 0 时刻」。
ZERO_TS_TOL = 1e-12

#: 判「时基对齐」的 Δt 标准差上界 (秒)。同步良好的典型 Δt 波动是微秒级
#: (远小于最小曝光), 这里给一个比最小曝光宽松两个数量级的口径。
ALIGNED_STD_MAX_S = 1e-4  # 100 µs

#: 判「无漂移」的斜率上界 (s/s, 即 ppm)。1 ppm 已经是很好的晶振; 未同步的
#: 两台自由运行时钟相对漂移可达 10-100 ppm。
DRIFT_SLOPE_MAX = 1e-5  # 10 ppm

#: 每次取一帧的有界等待 (秒)。与 daheng 驱动连续模式 ``continuous_frame_timeout_s``
#: 同口径: SDK 的 ``get_image()`` 在无帧到达时会无限阻塞, 必须逐帧带超时。
FRAME_TIMEOUT_S = 5.0

#: SDK 帧状态 SUCCESS 的数值 (``gx.GxFrameStatusList.SUCCESS == 0``)。
_FRAME_STATUS_SUCCESS = 0


def _ts_seconds(ts_tick: float, tick_hz: float) -> float:
    """把设备时间戳 tick 换算成秒。

    参数:
        ts_tick: 帧时间戳 (设备 tick), ``nan`` 表示缺失。
        tick_hz: ``TimestampTickFrequency`` (Hz), 缺失/无效时按 1e9 兜底
            (GigE 相机常见值)。

    返回:
        秒。tick 缺失时返回 ``nan``, 全帧 ``nan`` 会被上层判定为
        「该相机无有效时间戳」。
    """
    if not np.isfinite(ts_tick):
        return float("nan")
    hz = float(tick_hz) if tick_hz else 1e9
    return float(ts_tick) / hz


def timestamps_valid(ts_s: np.ndarray) -> bool:
    """这一路的秒时间戳是否可用于对齐分析。

    判据 (严格口径): **全部**值有限 (任一缺失/``nan`` 即不通过 —— 时基对齐
    的结论不能建立在缺帧时间戳上), 至少 2 个值, 且**不全为 0** (全 0 =
    未同步/无时间戳)。
    """
    ts = np.asarray(ts_s, dtype=float)
    if ts.size < 2:
        return False
    if not bool(np.isfinite(ts).all()):
        return False
    return not bool(np.allclose(ts, 0.0, atol=ZERO_TS_TOL))


def pair_series_seconds(
    ts_a_tick: np.ndarray,
    ts_b_tick: np.ndarray,
    freq_a: float,
    freq_b: float,
) -> np.ndarray:
    """把两机 tick 时间戳按索引配成 Δt 秒序列 (B - A)。

    配对规则是**索引对齐** (第 i 帧 A 与第 i 帧 B): 取帧是逐机交替的软件流程,
    没有硬件帧号可依。索引对齐会低估真实的时间抖动 (两台自由运行相机的帧边界
    本来就不对齐), 但对 PTP 同步验证足够: 同步时索引对齐的 Δt 应接近常数。

    两机频率一致时 ``Δt_s = (tsB - tsA) / freq``; 不一致时各自换算成秒再相减
    (``Δt_s = tsB/freqB - tsA/freqA``)。频率不一致时 Δt 仍可比, 只是绝对值
    会带两机晶振的频率差成分, 由 :func:`analyze_alignment` 的 ``freq_match``
    标记。

    参数:
        ts_a_tick: A 的 tick 时间戳数组 (未换算)。
        ts_b_tick: B 的 tick 时间戳数组 (未换算)。
        freq_a: A 的 ``TimestampTickFrequency`` (Hz)。
        freq_b: B 的 ``TimestampTickFrequency`` (Hz)。

    返回:
        ``float`` 数组, 长度 ``min(len(a), len(b))``, 单位秒; 任一侧 tick 缺失
        (``nan``) 的对待 ``nan``。
    """
    a = np.asarray(ts_a_tick, dtype=float)
    b = np.asarray(ts_b_tick, dtype=float)
    n = min(a.size, b.size)
    fa = float(freq_a) if freq_a else 1e9
    fb = float(freq_b) if freq_b else 1e9
    dt = (b[:n] / fb) - (a[:n] / fa)
    dt[~np.isfinite(a[:n]) | ~np.isfinite(b[:n])] = float("nan")
    return dt


def analyze_alignment(
    ts_a_tick: np.ndarray,
    ts_b_tick: np.ndarray,
    freq_a: float,
    freq_b: float,
) -> dict[str, Any]:
    """计算两机时间戳对齐的完整统计。

    参数:
        ts_a_tick: A 的原始 tick 时间戳 (未换算)。
        ts_b_tick: B 的原始 tick 时间戳 (未换算)。
        freq_a: A 的 ``TimestampTickFrequency`` (Hz)。
        freq_b: B 的 ``TimestampTickFrequency`` (Hz)。

    返回:
        ``dict``, 键:
        - ``freq_a_hz`` / ``freq_b_hz``: 两机 tick 频率 (无效时 1e9 兜底)。
        - ``freq_match``: 频率是否一致 (相对差 < 1e-6)。
        - ``valid_pairs`` / ``total_pairs``: 有效配对对数。
        - ``dt_mean_s`` / ``dt_std_s`` / ``dt_max_abs_s``: Δt 统计 (有效对)。
        - ``drift_slope_s_per_s``: Δt 对 A 秒时间戳的漂移斜率 (最小二乘, 截距
          归零), 单位 s/s。
        - ``ts_a_valid`` / ``ts_b_valid``: 各自时间戳是否有效 (见
          :func:`timestamps_valid`)。
        - ``aligned``: 是否判定为「时基已对齐」。
    """
    ts_a = np.asarray(ts_a_tick, dtype=float)
    ts_b = np.asarray(ts_b_tick, dtype=float)
    fa = float(freq_a) if freq_a else 1e9
    fb = float(freq_b) if freq_b else 1e9

    freq_match = abs(fa - fb) / max(fa, fb) < 1e-6
    ts_a_s = np.array([_ts_seconds(v, fa) for v in ts_a], dtype=float)
    ts_b_s = np.array([_ts_seconds(v, fb) for v in ts_b], dtype=float)
    dt = pair_series_seconds(ts_a, ts_b, fa, fb)

    valid = np.isfinite(dt)
    valid_pairs = int(valid.sum())
    total_pairs = int(dt.size)
    ts_a_valid = timestamps_valid(ts_a_s)
    ts_b_valid = timestamps_valid(ts_b_s)

    dt_mean = dt_std = dt_max = 0.0
    drift_slope = 0.0
    if valid_pairs >= 2:
        d = dt[valid]
        dt_mean = float(d.mean())
        dt_std = float(d.std())
        dt_max = float(np.abs(d).max())
        # 以 A 的秒时间戳为 x 轴 (更均匀), 拟合 Δt 对真实时间的斜率。
        x = ts_a_s[valid]
        if timestamps_valid(x):
            x0 = x[0]
            x = x - x0
        else:
            x = np.arange(valid_pairs, dtype=float)  # 时间戳不可用, 退化为帧号
        denom = float((x * x).sum())
        if denom > 0:
            drift_slope = float((x * d).sum() / denom)

    aligned = (
        ts_a_valid
        and ts_b_valid
        and freq_match
        and valid_pairs >= 2
        and dt_std <= ALIGNED_STD_MAX_S
        and abs(drift_slope) <= DRIFT_SLOPE_MAX
    )
    return {
        "freq_a_hz": fa,
        "freq_b_hz": fb,
        "freq_match": bool(freq_match),
        "ts_a_valid": bool(ts_a_valid),
        "ts_b_valid": bool(ts_b_valid),
        "valid_pairs": valid_pairs,
        "total_pairs": total_pairs,
        "dt_mean_s": dt_mean,
        "dt_std_s": dt_std,
        "dt_max_abs_s": dt_max,
        "drift_slope_s_per_s": drift_slope,
        "aligned": bool(aligned),
    }


def read_timestamp_tick_hz(cam: Any) -> float:
    """读一台相机 ``TimestampTickFrequency`` 特征 (Hz)。

    经驱动的公开 ``.cam`` (gxipy Device) 读 ``TimestampTickFrequency.get()``;
    特征缺失 / 不可读 / 非 Daheng 后端时返回 0 并记 warning (调用方按 1e9 兜底)。
    这个函数是**只读**的, 不写任何设备寄存器。
    """
    dev = getattr(cam, "cam", None)
    feat = getattr(dev, "TimestampTickFrequency", None)
    if feat is None:
        logger.warning(
            "相机 {} 没有 TimestampTickFrequency 特征 (非 Daheng/旧 SDK), 按 1e9 Hz 兜底",
            getattr(cam, "cam_id", "?"),
        )
        return 0.0
    try:
        val = feat.get()
    except Exception as exc:  # policy: 只读特征探测, 读失败只影响 tick→秒换算精度, 记账后按 1e9 兜底
        logger.warning("读 TimestampTickFrequency 失败: {}", exc)
        return 0.0
    hz = float(val) if val else 0.0
    if hz <= 0.0:
        logger.warning("TimestampTickFrequency 无效值 {!r}, 按 1e9 Hz 兜底", val)
        return 0.0
    return hz


def read_timestamp_latch(cam: Any) -> int | None:
    """读一台相机 ``TimestampLatchValue`` 特征 (tick)。

    ``TimestampLatch`` 命令 + ``TimestampLatchValue`` 读回给出「命令时刻的设备时钟
    快照」。两机各 latch 一次并比较差值, 可用于粗略核对两机时钟差; 但 latch
    是在**主机侧**软件命令时刻, 不含网络传输延迟, 精度只够量级判断。读不到 /
    不支持返回 ``None`` (不记 warning, 这是可选探测)。
    """
    dev = getattr(cam, "cam", None)
    feat = getattr(dev, "TimestampLatchValue", None)
    cmd = getattr(dev, "TimestampLatch", None)
    if feat is None or cmd is None:
        return None
    try:
        cmd.send_command()
        val = feat.get()
    except Exception:  # policy: latch 是可选探测, 不支持或命令失败返回 None, 不影响主采集
        return None
    return int(val) if val else None


def _take_one_tick(capture_one: Callable[[], Any]) -> float:
    """取一帧并读其时间戳 tick; 取不到置 ``nan`` 并记 warning。

    不中断采集: 单帧时间戳缺失只影响该对的 Δt, 由 :func:`analyze_alignment`
    的有效对统计处理。
    """
    frame = capture_one()
    if frame is None or not hasattr(frame, "get_timestamp"):
        return float("nan")
    try:
        ts = frame.get_timestamp()
    except Exception as exc:  # policy: 单帧时间戳缺失只让该对 Δt 无效, 记 warning 置 nan, 不中断采集
        logger.warning("读帧时间戳失败: {}", exc)
        return float("nan")
    return float("nan") if ts is None else float(ts)


def _take_frames_paced(
    captures: Sequence[Callable[[], Any]],
    n: int,
    period_s: float,
    outs: list[np.ndarray],
) -> None:
    """按 ``period_s`` 节奏逐对取帧, 各帧 tick 写入 ``outs[i][j]``。

    配对采集的关键是**交替**: 每个周期先 A 后 B, 使两机的帧时间戳尽量贴近同一
    时刻 (同一对内的间隔远小于跨对间隔)。节奏只约束**跨对**的开始时刻, 同一对
    内部的 A→B 间隔由两机的取帧延迟决定 —— 这正是要测量的东西。

    参数:
        captures: 每台相机取一帧的可调用对象 (顺序即 A, B, ...)。
        n: 每台相机的帧数。
        period_s: 相邻对开始时刻的间隔 (秒); 首对立即开始。
        outs: 每台相机一个 ``np.ndarray``, 就地写入 tick (长度 ``n``)。
    """
    if len(captures) == 0 or len(captures) != len(outs):
        raise ValueError("captures 与 outs 必须同样数量且非空")
    start = time.monotonic()
    for i in range(n):
        if i > 0:
            wait = start + i * period_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        for c, out in zip(captures, outs):
            out[i] = _take_one_tick(c)


def _real_capture_one(cam: Any) -> Callable[[], Any]:
    """实验系统取一帧闭包: 经驱动 ``.cam.data_stream[0].get_image()`` 取 SDK 帧对象。

    与 ``DahengCamera.__take_one_shot`` 同源 (同一 ``data_stream[0]``, 同样的
    有界等待与坏帧跳过), 但保留 SDK 帧对象不转数组, 以便读 ``get_timestamp()``。
    取帧前检查驱动的 ``_acquisition_on`` 标记, 未开流直接抛 (与驱动同一把关,
    避免停流后 ``get_image()`` 永不返回导致死等)。

    帧状态只判断 ``SUCCESS``: 坏帧继续取直到成功或 ``FRAME_TIMEOUT_S`` 超时,
    与驱动的连续模式口径一致。SDK 异常不吞, 直接向上抛 (让跑批失败可见)。
    """

    def take() -> Any:
        if not getattr(cam, "_acquisition_on", False):
            raise RuntimeError(
                f"相机 {getattr(cam, 'cam_id', '?')} 取流未开启, 拒绝取帧"
            )
        ds = getattr(getattr(cam, "cam", None), "data_stream", None)
        if not ds:
            raise RuntimeError("相机没有 data_stream, 无法取帧")
        deadline = time.monotonic() + FRAME_TIMEOUT_S
        while True:
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0:
                raise RuntimeError(
                    f"相机 {getattr(cam, 'cam_id', '?')} 等待一帧超时 "
                    f"({FRAME_TIMEOUT_S:g} s)"
                )
            raw = ds[0].get_image(timeout=min(remaining_ms, 1000))
            if raw is not None and raw.get_status() == _FRAME_STATUS_SUCCESS:
                return raw

    return take


def run_probe(
    cam_a: Any,
    cam_b: Any | None,
    n_frames: int,
    period_s: float,
    out_dir: Path,
    cam_ids: Sequence[int] | None = None,
    capture_one: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """实验系统/假机统一的采集主流程: 取帧 → 配对 → 统计 → 落盘。

    参数:
        cam_a: A 相机 (已 ``open`` / ``open_existing_configuration``)。
        cam_b: B 相机 (已 ``open``), 或 ``None`` 表示单机模式。
        n_frames: 每机取帧数。
        period_s: 帧间隔秒 (跨对节奏)。
        out_dir: 输出目录 (自动建)。
        cam_ids: 落盘的相机 id 列表; ``None`` 时从实例 ``cam_id`` 属性取。
        capture_one: 取一帧的可调用对象 ``(cam) -> SDK 帧对象``。``None`` 时实验系统
            经 :func:`_real_capture_one` 取 (需要 ``cam.cam`` / ``cam._acquisition_on``);
            离线测试传假相机实现, 不依赖任何驱动/SDK。

    返回:
        ``summary`` dict, 与落盘的 npz 同构。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = list(cam_ids) if cam_ids is not None else [
        getattr(cam_a, "cam_id", 0),
        getattr(cam_b, "cam_id", 1) if cam_b is not None else 0,
    ]
    if len(ids) == 1 or cam_b is None:
        ids = [ids[0]]

    if capture_one is not None:
        take_a = lambda: capture_one(cam_a)
        take_b = None if cam_b is None else (lambda: capture_one(cam_b))
    else:
        take_a = _real_capture_one(cam_a)
        take_b = None if cam_b is None else _real_capture_one(cam_b)

    tick_a = read_timestamp_tick_hz(cam_a)
    freq_a = tick_a if tick_a > 0 else 1e9

    if cam_b is None:
        # 单机模式: 只采 A, 无 B 可配对。落盘时间戳序列但无 Δt 统计。
        ts_a = np.empty(n_frames, dtype=float)
        _take_frames_paced([take_a], n_frames, period_s, [ts_a])
        ts_a_s = [_ts_seconds(v, freq_a) for v in ts_a]
        summary: dict[str, Any] = {
            "mode": "single",
            "n_frames": n_frames,
            "period_s": period_s,
            "cam_ids": ids,
            "freq_a_hz": freq_a,
            "ts_a_s": [float(v) for v in ts_a_s],
            "ts_a_valid": bool(timestamps_valid(ts_a_s)),
            "aligned": None,
        }
    else:
        tick_b = read_timestamp_tick_hz(cam_b)
        freq_b = tick_b if tick_b > 0 else 1e9
        ts_a = np.empty(n_frames, dtype=float)
        ts_b = np.empty(n_frames, dtype=float)
        _take_frames_paced([take_a, take_b], n_frames, period_s, [ts_a, ts_b])

        stats = analyze_alignment(ts_a, ts_b, freq_a, freq_b)
        summary = {
            "mode": "dual",
            "n_frames": n_frames,
            "period_s": period_s,
            "cam_ids": ids,
            "freq_a_hz": freq_a,
            "freq_b_hz": freq_b,
            "freq_match": bool(stats["freq_match"]),
            "ts_a_valid": bool(stats["ts_a_valid"]),
            "ts_b_valid": bool(stats["ts_b_valid"]),
            "ts_a_s": [float(_ts_seconds(v, freq_a)) for v in ts_a],
            "ts_b_s": [float(_ts_seconds(v, freq_b)) for v in ts_b],
            "dt_mean_s": stats["dt_mean_s"],
            "dt_std_s": stats["dt_std_s"],
            "dt_max_abs_s": stats["dt_max_abs_s"],
            "drift_slope_s_per_s": stats["drift_slope_s_per_s"],
            "valid_pairs": stats["valid_pairs"],
            "total_pairs": stats["total_pairs"],
            "aligned": bool(stats["aligned"]),
        }

    # 落盘: npz 摘要 + JSON sidecar。
    save_summary_npz(out_dir / "summary.npz", summary)
    _save_json(out_dir / "sync_series.json", summary)
    logger.info("探针结果已写入 {}/summary.npz 与 sync_series.json", out_dir)
    if summary.get("aligned") is True:
        logger.success("结论: 双机时基已对齐 (PTP 同步或巧合一致)")
    elif summary.get("aligned") is False:
        logger.warning(
            "结论: 双机时基**未**对齐, 详见 sync_series.json 的 Δt 分布 "
            "(freq_match={}, valid_pairs={}/{})",
            summary.get("freq_match", False),
            summary.get("valid_pairs", 0),
            summary.get("total_pairs", 0),
        )
    else:
        logger.info("单机模式: 无 Δt 统计, 只有时间戳序列")
    return summary


def _save_json(path: Path, obj: Any) -> None:
    """写 JSON sidecar, 保证 utf-8 无 BOM。"""
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _plan_lines(
    cam_ids: Sequence[int], n_frames: int, period_s: float, out: str = OUT_DEFAULT
) -> list[str]:
    """``--no-hw`` 打印的采集计划 (不打开硬件)。

    ``--no-hw`` 计划是 stdout 契约 (与 ``capture_darks`` 同口径): 走 ``print``
    而非 loguru, 便于 CI / 测试逐字断言; 见 ``tests/ao_shaping/test_conventions.py``
    的 F-5 print allowlist。
    """
    lines: list[str] = ["--no-hw: 不打开硬件, 只打印采集计划 (自检用)"]
    if len(cam_ids) == 1:
        lines.append("单机模式 (只有 A): 帧配对降级为时间戳序列记录, 无 Δt 统计")
    else:
        lines.append(
            f"双机模式 (A={cam_ids[0]}, B={cam_ids[1]}): "
            f"交替取帧 {n_frames} 对, 索引配对, 统计 Δt 分布"
        )
        lines.append(
            "基准判据: Δt 标准差 ≤ {} s, 漂移斜率 ≤ {} s/s (10 ppm); "
            "两机 TimestampTickFrequency 须一致".format(
                ALIGNED_STD_MAX_S, DRIFT_SLOPE_MAX
            )
        )
    lines.append(f"跨对间隔 {period_s:g} s, 每对先 A 后 B")
    lines.append(f"输出目录: {out} (summary.npz + sync_series.json)")
    return lines


@dataclass
class GigePtpProbeParams:
    """GigE PTP 时钟对齐验证探针的 CLI 参数。

    ``--cam-ids`` 逗号分隔 (1 或 2 个): ``--cam-ids 0,1`` 表示 A=cam 0, B=cam 1。
    单机 (1 个 id) 只有 A, 降级为时间戳序列记录, 无 Δt 统计。

    ``--no-hw`` 是**裸 flag** (``is_flag=True``), 与 ``drift_probe`` 同口径:
    不打开硬件, 只打印采集计划。
    """

    out: Annotated[
        str, option("--out", help="输出目录 (默认 data/gige_ptp)")
    ] = OUT_DEFAULT
    cam_ids: Annotated[
        str, option("--cam-ids", help="相机 id 列表 (逗号分隔, 1 或 2 个; 默认 0,1)")
    ] = "0,1"
    n_frames: Annotated[
        int, option("--n-frames", help="每机采集帧数 (默认 50)")
    ] = N_FRAMES_DEFAULT
    period_s: Annotated[
        float, option("--period-s", help="跨对间隔秒 (默认 0.2)")
    ] = PERIOD_S_DEFAULT
    no_hw: Annotated[
        bool,
        option("--no-hw", is_flag=True, help="不打开硬件, 只打印采集计划 (自检用)"),
    ] = False


@click.command()
@with_params(GigePtpProbeParams, kw_name="params")
def main(params: GigePtpProbeParams) -> None:
    """验证两台 GigE 相机的帧时间戳是否共用同一时基 (PTP 对齐验证)。"""
    from ao_shaping.utils.io.cli_helpers import setup_coredumpy

    setup_coredumpy()
    cam_ids = [int(v.strip()) for v in params.cam_ids.split(",") if v.strip() != ""]
    if len(cam_ids) == 0:
        raise click.ClickException("--cam-ids 至少需要一个相机 id")
    if len(cam_ids) > 2:
        raise click.ClickException("--cam-ids 最多两个 (当前工具只支持 A/B 两机)")

    if params.no_hw:
        for line in _plan_lines(cam_ids, params.n_frames, params.period_s, params.out):
            print(line)
        return

    # 驱动 import 放到函数内 (与 drift_probe 同款): --no-hw 自检不得触发
    # SDK 加载 / 设备枚举。
    from ao_shaping.drivers.ccd.common import create_camera

    out_dir = Path(params.out)
    cam_a = create_camera("daheng", cam_id=cam_ids[0])
    cam_a.open_existing_configuration()
    cam_b = None
    try:
        if len(cam_ids) == 2:
            cam_b = create_camera("daheng", cam_id=cam_ids[1])
            cam_b.open_existing_configuration()
        run_probe(
            cam_a,
            cam_b,
            n_frames=params.n_frames,
            period_s=params.period_s,
            out_dir=out_dir,
            cam_ids=cam_ids,
        )
    finally:
        if cam_b is not None:
            cam_b.close()
        cam_a.close()


if __name__ == "__main__":
    main()