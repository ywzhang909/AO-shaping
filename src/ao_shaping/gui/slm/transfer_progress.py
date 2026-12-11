"""迁移学习闭环的运行进度明细：纯采集一层 + Streamlit 渲染一层。

为什么单独一个模块
------------------
``run_session`` 只发 ``on_stage(name, status)`` 三态信号，进度条能回答「走到第几
阶段」，但说不出「这一阶段测出了什么」。明细只能从**会话目录**里读回来：
``journal.json``（阶段与状态）、``capture/manifest.json``（探针）、
``fit/result.json``（拟合指标）、``anchored/summary.json``（逐块验收）等。所以本
模块分两层：

1. :func:`collect_progress` 是纯函数 —— 读会话目录，返回结构化视图。它**不 import
   streamlit、不 import 设备**，所以没有服务器也能单测；并且一条产物缺失、只写了
   一半、或整个会话目录还不存在时都**不得抛异常**：刚开始的阶段和失败的阶段本来
   就没有产物。
2. :func:`render_progress` 只负责把视图排成几行文字（当前阶段 → 各阶段一行 + 该
   阶段的关键指标）。视觉语言沿用本页邻居：``st.markdown`` 的加粗标签 + 圆点分隔，
   状态用中文词（已完成 / 进行中 / 失败 / 跳过），不用 emoji。

指标口径只有一份
----------------
本模块**不重算**任何指标，只读管线自己写下的数字。唯一的借用是
:func:`~ao_shaping.tools.slm.transfer.adaptation.validation_quality`（验证集上的
相关系数 / 相对 L2 / CV 误差）—— ``fit/adaptation.json`` 的升级判定用的就是它，
面板与判定必须同源，否则操作员会看到两个互相打架的「相关系数」。

「未产出」与「0」是两件事
------------------------
一条指标缺失时 ``value is None``、``text`` 是 :data:`MISSING`（「—」），**永远不是
``0.0``：这条管线的 0 是真实测量值（漂移 0、CV 误差 0），与「没测到」混在一起会
让操作员读错验收结论。

阶段状态里多出的 ``skipped``
----------------------------
``TransferSession.plan()`` 里可能有 ``reuse_capture``（复用 ``--dataset`` 的采集），
而 ``run_session`` 遇到 ``dataset`` 时根本不发这个阶段。计划顺序就是执行顺序，所以
「排在第一个已开始阶段之前、却仍是待运行」的阶段只可能是被跳过 —— 据此标
``skipped``，而不是让它永远显示「待运行」。
"""

from __future__ import annotations

import csv
import json
import math
import pickle
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from ao_shaping.utils.image.target.shapes import (
    TARGET_SHAPE_LABELS as _TARGET_SHAPE_LABELS,
)

__all__ = [
    "MAX_DETAIL_LINES",
    "MISSING",
    "SHAPE_LABELS",
    "STAGE_LABELS",
    "STATUS_LABELS",
    "collect_progress",
    "collect_traces",
    "missing_trace_labels",
    "render_progress",
    "render_traces",
]

#: 一条指标没测到时的显示文本。与 0 严格区分（见模块文档）。
MISSING = "—"

#: 每个阶段最多铺几行细节（逐块验收 / 逐形状汇总）；其余指向会话目录里的产物。
MAX_DETAIL_LINES = 8

#: ``run_session`` 发出的阶段名 → 操作员读得懂的标签。这份映射是**唯一**一份：
#: 采集代码里没有展示知识，``shaping_controls`` 应当从本模块再导出
#: （``from .transfer_progress import STAGE_LABELS as TRANSFER_STAGE_LABELS``），
#: 否则两处各写一遍就会漂移。
STAGE_LABELS: dict[str, str] = {
    "capture": "当前光路采集（探针 + 逐帧自动曝光）",
    "reuse_capture": "复用已有采集",
    "optical_probe": "光路探测（复用判定）",
    "nominal_initialization": "初始模型准备（冷启动，先用几何设计初值起手，未实测标定）",
    "fit": "物理预测模型迁移 / 拟合",
    "CCD_model_blocks": "CCD 实测对照块（模型预测 vs 实测）",
    "exposure_response_capture": "曝光阶梯诊断",
    "exposure_response_analysis": "曝光响应分析",
    "blur_calibration": "有效展宽 / 辐射尺度校准",
    "CCD_anchored_blocks": "CCD 实测校正迭代（按实测校正，验收：CCD 配对 ABBA 交错测量 验收 或 模型损失验收（无 CCD 实测））",
    "GS_and_differentiable_synthesis": "GS + 可微相位合成（离线）",
    "transferred_phase_differentiable_synthesis": "历史接受相位迁移 + 可微合成（离线）",
    "raw_data_audit": "原始数据审计",
    "summary": "指标摘要",
    "direction_check": "方向核对",
}

#: 目标形状 → 中文名。**唯一**一份是
#: :data:`ao_shaping.utils.image.target.shapes.TARGET_SHAPE_LABELS`，本模块只取一份副本，
#: 不再手抄 —— 手抄过的两处（本模块与 ``shaping_controls.TRANSFER_SHAPE_LABELS``）都漏了
#: ``circle``，并把 ``star`` 标成「尚无实验结果」，而 2026-10-28 的 campaign 里 star 已跑满
#: 四段（``report/shape_trials/multishape_scale/multishape_scale_live_20261028.md`` §3.2）。
SHAPE_LABELS: dict[str, str] = dict(_TARGET_SHAPE_LABELS)

#: 阶段状态 → 中文词。与 ``bench_settings`` 的 ``● / ○`` 同一档文字标识，不用 emoji。
STATUS_LABELS: dict[str, str] = {
    "pending": "待运行",
    "running": "进行中",
    "complete": "已完成",
    "failed": "失败",
    "skipped": "跳过",
}

#: 逐形状划分的固定顺序（只显示实际出现的那些）。
_SPLIT_LABELS: tuple[tuple[str, str], ...] = (
    ("calibration", "校准"),
    ("train", "训练"),
    ("validation", "验证"),
    ("test", "测试"),
)


# ---------------------------------------------------------------------------
# 视图采集（纯函数，无 streamlit、无设备）
# ---------------------------------------------------------------------------


def collect_progress(
    out_dir: str | Path | None,
    *,
    journal: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read whatever a transfer session has written so far; never raise.

    Args:
        out_dir: 会话目录（``TransferSession.out``）。``None`` 或不存在都返回空视图 ——
            GUI 在 ``build_params`` 之前调用时拿到的就是 ``None``。
        journal: 已经解析好的 ``journal.json`` 内容。省略时从
            ``<out_dir>/journal.json`` 读；给定后不再读文件（调用方持有内存副本时用）。

    Returns:
        ``{"out_dir", "exists", "stages", "current", "next", "counts",
        "finished", "failed"}``；每个 stage 是
        ``{"name", "label", "status", "index", "started", "ended", "duration_s",
        "error", "metrics", "details"}``，每条 metric 是
        ``{"key", "label", "value", "text"}``（``value is None`` 即未产出）。
    """
    out = _as_path(out_dir)
    entries = _journal_entries(out, journal)
    planned = _planned_stages(out)
    latest = _latest_by_stage(entries)
    order = planned + [name for name in latest if name not in planned]
    first_started = min(
        (order.index(name) for name in latest if name in order), default=None
    )

    stages: list[dict[str, Any]] = []
    for position, name in enumerate(order, start=1):
        entry = latest.get(name)
        status = _status_of(entry)
        if status == "pending" and first_started is not None and position - 1 < first_started:
            # 计划顺序即执行顺序：排在已开始阶段之前却仍待运行的，只可能是被跳过。
            status = "skipped"
        stages.append(_stage_view(out, name, position, status, entry,
                                  _running_entry(entries, name)))

    current = _current_stage(stages, entries)
    counts = {key: 0 for key in STATUS_LABELS}
    for stage in stages:
        counts[stage["status"]] = counts.get(stage["status"], 0) + 1
    counts["total"] = len(stages)
    return {
        "out_dir": str(out) if out is not None else None,
        "exists": bool(out is not None and out.is_dir()),
        "stages": stages,
        "current": current,
        "next": next((s for s in stages if s["status"] == "pending"), None),
        "counts": counts,
        "finished": _finished(entries, order),
        "failed": any(s["status"] == "failed" for s in stages),
    }


def _as_path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    try:
        return Path(value)
    except TypeError:
        return None


def _read_json(path: Path | None) -> Any:
    """Parse a JSON artefact; ``None`` for missing / half-written / unreadable."""
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_pickle(path: Path | None) -> Any:
    """Load a pickle a run may still be appending to; ``None`` when unusable.

    ``iterations.pkl`` is rewritten after every update, so a reader can catch it
    half-written -- the same contract ``recording.run_rows`` already honours.
    """
    if path is None or not path.is_file():
        return None
    try:
        with path.open("rb") as stream:
            return pickle.load(stream)
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError):
        return None


def _journal_entries(
    out: Path | None, journal: Sequence[Mapping[str, Any]] | None
) -> list[Mapping[str, Any]]:
    raw = journal if journal is not None else _read_json(
        out / "journal.json" if out is not None else None
    )
    if not isinstance(raw, list):
        return []
    return [entry for entry in raw if isinstance(entry, Mapping) and entry.get("stage")]


def _planned_stages(out: Path | None) -> list[str]:
    """``session.json["stages"]`` —— ``TransferSession.plan()`` 写下的计划顺序。"""
    session = _read_json(out / "session.json" if out is not None else None)
    stages = session.get("stages") if isinstance(session, Mapping) else None
    if not isinstance(stages, list):
        return []
    return [str(name) for name in stages if isinstance(name, str) and name]


def _latest_by_stage(entries: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """最后一次写入的条目胜出（``journal.json`` 每阶段一条，重跑会追加）。"""
    latest: dict[str, Mapping[str, Any]] = {}
    for entry in entries:
        latest[str(entry["stage"])] = entry
    return latest


def _status_of(entry: Mapping[str, Any] | None) -> str:
    status = str(entry.get("status") or "") if entry is not None else ""
    return status if status in {"running", "complete", "failed"} else "pending"


def _current_stage(
    stages: Sequence[dict[str, Any]], entries: Sequence[Mapping[str, Any]]
) -> dict[str, Any] | None:
    running = [stage for stage in stages if stage["status"] == "running"]
    if running:
        return running[-1]
    if entries:
        last = str(entries[-1].get("stage"))
        return next((stage for stage in stages if stage["name"] == last), None)
    return None


def _finished(entries: Sequence[Mapping[str, Any]], order: Sequence[str]) -> bool:
    """最后一个计划阶段跑完才算结束 —— 失败与中途停止都不算。"""
    if not entries or _status_of(entries[-1]) != "complete":
        return False
    if not order:
        return True
    return str(entries[-1].get("stage")) == order[-1]


def _stamp(entry: Mapping[str, Any] | None, key: str) -> str | None:
    """Journal timestamps: the start is flat, the end is ``clock()``'s dict."""
    if entry is None:
        return None
    value = entry.get(key)
    if isinstance(value, Mapping):
        value = value.get("timestamp_utc")
    return str(value) if value else None


def _running_entry(
    entries: Sequence[Mapping[str, Any]], name: str
) -> Mapping[str, Any] | None:
    """该段最近一条 ``running`` 记录（``journal.json`` 里段耗时从这里起算）。

    ``workflow.stage()`` 把同一条记录从 ``running`` 改写成 ``complete``，所以工作流
    journal 里没有独立的 ``running`` 条 —— 此时返回 ``None``，由 :func:`_duration`
    用整条记录的起点时间戳兜底。runner 的 ``_Journal`` 反而每阶段写两条（running /
    complete 各一），需要这条来给「缺 ``end``」的段补上起点。
    """
    for entry in reversed(entries):
        if entry.get("stage") == name and entry.get("status") == "running":
            return entry
    return None


def _duration(
    entry: Mapping[str, Any] | None, started: Mapping[str, Any] | None = None
) -> float | None:
    """一段的墙钟秒数：``end`` 的单调时钟优先，``timestamp_utc`` 兜底。

    工作流 journal 的记录自带 ``end``（``clock()`` 字典），起点是整条记录自己的
    ``monotonic_ns``。runner 的 ``_Journal`` 每阶段写两条、且**不带** ``end`` ——
    段尾就是 ``complete`` 条自己的时间戳，起点是 :func:`_running_entry` 找到的那条
    ``running`` 记录。两者都读不到（仍 in-progress 的单条记录）时宁可不显示耗时，
    也不填一个假数。
    """
    if entry is None:
        return None
    # 工作流仍在 running 的单条记录：``_running_entry`` 找到的就是这条本身，起点与
    # 段尾重合，不能当「已有结束点」处理 —— 否则会显示 0.0 的假耗时。
    if started is entry:
        started = None
    end = entry.get("end")
    end_ns = end.get("monotonic_ns") if isinstance(end, Mapping) else None
    start_ns = started.get("monotonic_ns") if started is not None else entry.get("monotonic_ns")
    if end_ns is None:
        # 缺 ``end``：只有 runner ``_Journal``（每阶段 running/complete 两条）能补出
        # 段尾 —— 用 ``complete`` 条自己的单调时钟；单条仍在 running 的段没有结束点。
        if started is None:
            return None
        end_ns = entry.get("monotonic_ns")
    if isinstance(start_ns, (int, float)) and isinstance(end_ns, (int, float)) \
            and end_ns >= start_ns:
        return (end_ns - start_ns) / 1e9
    # ISO 时间戳兜底：``end`` 字典取自己的 ``timestamp_utc``；缺 ``end`` 时取整条记录。
    try:
        start_text = (started.get("timestamp_utc") if started is not None
                      else entry.get("timestamp_utc"))
        if isinstance(end, Mapping):
            end_text = end.get("timestamp_utc")
        elif started is not None:
            end_text = entry.get("timestamp_utc")
        else:
            return None
        start = datetime.fromisoformat(str(start_text))
        finish = datetime.fromisoformat(str(end_text))
    except (TypeError, ValueError):
        return None
    return max(0.0, (finish - start).total_seconds())


def _stage_view(
    out: Path | None,
    name: str,
    position: int,
    status: str,
    entry: Mapping[str, Any] | None,
    started: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    metrics, details = _stage_metrics(out, name)
    error = entry.get("error") if entry is not None else None
    if error:
        details.insert(0, f"错误：{error}")
    duration = _duration(entry, started)
    if duration is not None:
        metrics.append(_num("duration", "耗时", duration, digits=1, suffix=" s"))
    started_view = started if started is not entry else None
    return {
        "name": name,
        "label": STAGE_LABELS.get(name, name),
        "status": status,
        "index": position,
        "started": _stamp(started_view, "timestamp_utc") if started_view is not None
                    else _stamp(entry, "timestamp_utc"),
        "ended": _stamp(entry, "end") or (_stamp(entry, "timestamp_utc")
                                          if started_view is not None else None),
        "duration_s": duration,
        "error": str(error) if error else None,
        "metrics": metrics,
        "details": details,
    }


_ROUND_RE = re.compile(r"^acceptance_round_(\d+)_(.+)$")
# 这几种阶段在验收循环里按轮次把产物写到 ``fit.roundN`` / ``model.roundN`` /
# ``anchored.roundN``, 读取器要接收 ``round_index``; 其余阶段只在 ``<stage>/`` 下
# 写一次, 保持原签名。
_ROUND_AWARE_READERS = frozenset({"fit", "CCD_model_blocks", "CCD_anchored_blocks"})


def _stage_metrics(
    out: Path | None, name: str
) -> tuple[list[dict[str, Any]], list[str]]:
    """``(metrics, details)`` for one stage; any failure means "nothing yet".

    ``acceptance_round_N_<stage>`` 先剥离轮次前缀, 再把 ``round_index=N`` 传给
    按轮写入产物的读取器 (见 :data:`_ROUND_AWARE_READERS`), 让「第 N 轮拟合 /
    建模 / 锚定」也能读到自己那轮的 ``fit.roundN`` 等指标, 而不是只剩一条耗时。
    """
    match = _ROUND_RE.match(name)
    if match:
        round_index = int(match.group(1))
        base = match.group(2)
    else:
        round_index = None
        base = name
    reader = _READERS.get(base)
    if reader is None or out is None:
        return [], []
    try:
        if round_index is not None and base in _ROUND_AWARE_READERS:
            return reader(out, round_index=round_index)
        return reader(out)
    # policy: the metrics reader is per-format and a partly written artifact must show as "no metrics" rather than blank the whole panel
    except Exception:  # 产物缺失 / 只写了一半 / 字段改名：一律当作「未产出」
        return [], []


# ---------------------------------------------------------------------------
# 指标行构造器（value 缺失 → text 就是 MISSING，绝不留 0）
# ---------------------------------------------------------------------------


def _metric(key: str, label: str, value: Any, text: Any) -> dict[str, Any]:
    if value is None:
        return {"key": key, "label": label, "value": None, "text": MISSING}
    return {"key": key, "label": label, "value": value, "text": str(text)}


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _num(
    key: str, label: str, value: Any, *, digits: int = 4, suffix: str = ""
) -> dict[str, Any]:
    number = _finite(value)
    if number is None:
        return _metric(key, label, None, MISSING)
    return _metric(key, label, number, f"{number:.{digits}f}{suffix}")


def _int(key: str, label: str, value: Any, *, suffix: str = "") -> dict[str, Any]:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return _metric(key, label, None, MISSING)
    return _metric(key, label, number, f"{number}{suffix}")


def _text(key: str, label: str, value: Any, text: Any = None) -> dict[str, Any]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return _metric(key, label, None, MISSING)
    return _metric(key, label, value, value if text is None else text)


def _span(
    key: str, label: str, values: Sequence[Any], *, digits: int = 2, suffix: str = ""
) -> dict[str, Any]:
    numbers = [n for n in (_finite(v) for v in values) if n is not None]
    if not numbers:
        return _metric(key, label, None, MISSING)
    low, high = min(numbers), max(numbers)
    body = f"{low:.{digits}f}" if low == high else f"{low:.{digits}f}–{high:.{digits}f}"
    return _metric(key, label, [low, high], f"{body}{suffix}")


def _mean(values: Sequence[Any]) -> float | None:
    numbers = [n for n in (_finite(v) for v in values) if n is not None]
    return sum(numbers) / len(numbers) if numbers else None


def _figure(value: Any, digits: int = 4) -> str:
    number = _finite(value)
    return MISSING if number is None else f"{number:.{digits}f}"


def _shape_name(value: Any) -> str:
    name = str(value or "")
    return SHAPE_LABELS.get(name, name) if name else MISSING


def _scope_text(scopes: Sequence[str], metric: str = "") -> str:
    """验收口径：CCD 配对 ABBA 交错测量 验收 / 模型损失验收（无 CCD 实测） / 混合口径（逐块）。"""
    unique = sorted({scope for scope in scopes if scope})
    if unique == ["model_only"]:
        body = "模型损失验收（无 CCD 实测）"
    elif unique == ["sequential_ccd"]:
        body = "CCD 顺序实测验收"
    elif unique in ([], ["paired"]):
        body = "CCD 配对 ABBA 交错测量 验收"
    else:
        body = "混合口径（逐块）"
    return f"{body}（{metric}）" if metric else body


def _rows(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, Mapping)]


# ---------------------------------------------------------------------------
# 逐阶段读数
# ---------------------------------------------------------------------------


def _capture_metrics(out: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """``capture/manifest.json`` —— 一条一行，边采边写，所以运行中就在长。"""
    rows = _rows(_read_json(out / "capture" / "manifest.json"))
    if not rows:
        return [], []
    splits: dict[str, int] = {}
    for row in rows:
        split = str(row.get("split") or "")
        if split:
            splits[split] = splits.get(split, 0) + 1
    ordered = [key for key, _label in _SPLIT_LABELS]
    parts = [
        f"{label} {splits[key]}"
        for key, label in _SPLIT_LABELS
        if key in splits
    ]
    parts += [f"{key} {count}" for key, count in splits.items() if key not in ordered]
    metrics = [
        _int("probes", "探针", len(rows), suffix=" 条"),
        _text("splits", "划分", " / ".join(parts)),
        _int("usable", "可用", _usable_count(rows), suffix=" 条"),
        _span("exposure", "曝光", [row.get("exposure_ms") for row in rows],
              digits=2, suffix=" ms"),
        _num("peak", "峰值", max(
            (n for n in (_finite(row.get("peak")) for row in rows) if n is not None),
            default=None,
        ), digits=0, suffix="/255"),
    ]
    return metrics, []


def _usable_count(rows: Sequence[Mapping[str, Any]]) -> int | None:
    """``fit.valid`` 的判据就是拟合真正吃进去的探针口径 —— 借它，不重写。"""
    try:
        from ao_shaping.tools.slm.transfer.fit import valid
    # policy: optional import of the fit module - absence costs only the "usable" column; importing can raise OSError from a native library, not just ImportError
    except Exception:
        return None
    try:
        return sum(1 for row in rows if valid(row))
    # policy: the usable count borrows fit.valid's predicate, so a row that predicate rejects costs the count (rendered as a dash), not the panel
    except Exception:
        return None


def _nominal_metrics(out: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """``initial/frozen_parameters.json`` + ``initial/provenance.json``。"""
    params = _read_json(out / "initial" / "frozen_parameters.json")
    if not isinstance(params, Mapping):
        return [], []
    samples = (_read_json(out / "initial" / "provenance.json") or {})
    ramp = samples.get("ramp_samples") if isinstance(samples, Mapping) else None
    axes = len(ramp) if isinstance(ramp, Mapping) else None
    metrics = [
        _int("grid", "网格", params.get("grid_size")),
        _num("defocus", "离焦", params.get("defocus_diopter"), digits=2, suffix=" D"),
        _int("ramp_axes", "倾斜相位", axes, suffix=" 轴"),
    ]
    return metrics, []


def _fit_metrics(
    out: Path, *, round_index: int | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """``fit/result.json``（选中的那次迭代）+ ``fit/adaptation.json``（自动适配）。

    ``round_index`` 非空 (``acceptance_round_N_fit``) 时读 ``fit.roundN`` 那轮的
    拟合产物, 否则读单轮的 ``fit``。
    """
    root = out / ("fit" if round_index is None else f"fit.round{round_index}")
    result = _read_json(root / "result.json")
    if not isinstance(result, Mapping):
        return [], []
    quality, scope = _fit_quality(root, result)
    metrics = [
        _int("iteration", "迭代", result.get("iteration")),
        _num("loss", "损失", result.get("loss")),
        _num("correlation", f"相关系数（{scope}）", quality.get("correlation"), digits=3),
        _num("cv_abs_error", "CV 误差", quality.get("cv_abs_error"), digits=4),
        _num("relative_l2", "相对 L2", quality.get("relative_l2"), digits=3),
    ]
    details = []
    adaptation = _read_json(root / "adaptation.json")
    if isinstance(adaptation, Mapping):
        stage = adaptation.get("selected_stage")
        escalated = bool(adaptation.get("escalated"))
        note = f"自动适配：选中 {stage or MISSING}（{'已升级到 full' if escalated else '未升级'}）"
        heuristic = adaptation.get("escalation_heuristic") or {}
        below = _finite(heuristic.get("correlation_below"))
        above = _finite(heuristic.get("relative_l2_above"))
        if below is not None or above is not None:
            note += (
                f"；升级判定阈 相关系数 < {_figure(below, 2)}"
                f" 或 相对 L2 > {_figure(above, 2)}"
            )
        details.append(note)
    return metrics, details


def _fit_quality(
    root: Path, result: Mapping[str, Any]
) -> tuple[dict[str, Any], str]:
    """验证集口径优先（与 ``adaptation`` 的升级判定同源），否则退回全部探针。"""
    entry_metrics = _rows(result.get("metrics"))
    provenance = _read_json(root / "provenance.json")
    rows = _rows(provenance.get("rows") if isinstance(provenance, Mapping) else None)
    if rows and len(rows) == len(entry_metrics):
        try:
            from ao_shaping.tools.slm.transfer.adaptation import validation_quality

            return dict(validation_quality(result, rows)), "验证"
        # policy: validation-set quality is reported beside the all-probe figure; a silent fallback here would quietly swap the denominator the UI shows, so the reason is logged with the run root
        except Exception as exc:  # 没有验证集探针 / 长度不齐 / 非有限值
            logger.debug(
                f"transfer_progress: validation-set fit quality unavailable for "
                f"{root} ({exc!r}); falling back to the all-probe basis"
            )
    return (
        {
            "correlation": _mean([m.get("correlation") for m in entry_metrics]),
            "relative_l2": _mean([m.get("relative_l2") for m in entry_metrics]),
            "cv_abs_error": _mean([m.get("cv_abs_error") for m in entry_metrics]),
        },
        "全部",
    )


def _block_metrics(root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """``<run>/summary.json`` —— 逐块 ``paired_decision`` 的结果。

    ``CCD_model_blocks`` 与 ``CCD_anchored_blocks`` 走同一个 reader，只是根目录
    分别是 ``model/`` 与 ``anchored/``（两者都是 ``validate.run`` 的产物）。
    """
    blocks = _rows(_read_json(root / "summary.json"))
    if not blocks:
        return [], []
    paired = [b for b in blocks if "baseline" in b and "candidate" in b]
    scopes = [str(b.get("acceptance") or "paired") for b in blocks]
    metrics = [
        _int("accepted", "接受", sum(1 for b in blocks if b.get("accepted")),
             suffix=f"/{len(blocks)} 块"),
        _text("baseline_candidate", "对比", _transition(paired)),
        _num("drift", "漂移 ≤", max(
            (n for n in (_finite(b.get("drift")) for b in paired) if n is not None),
            default=None,
        ), digits=4),
        _text("scope", "验收口径",
              _scope_text(scopes, _metric_name(blocks) if paired else "")),
    ]
    details = [_block_line(block) for block in blocks[:MAX_DETAIL_LINES]]
    if len(blocks) > MAX_DETAIL_LINES:
        details.append(
            f"…其余 {len(blocks) - MAX_DETAIL_LINES} 块见 {root.name}/summary.json"
        )
    return metrics, details


def _model_block_metrics(
    out: Path, *, round_index: int | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """``CCD_model_blocks`` 的配对块写在 ``model/`` 下（锚定块写在 ``anchored/``）。"""
    root = out / ("model" if round_index is None else f"model.round{round_index}")
    return _block_metrics(root)


def _anchored_block_metrics(
    out: Path, *, round_index: int | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    root = out / ("anchored" if round_index is None else f"anchored.round{round_index}")
    return _block_metrics(root)


def _transition(paired: Sequence[Mapping[str, Any]]) -> str | None:
    baseline = _mean([b.get("baseline") for b in paired])
    candidate = _mean([b.get("candidate") for b in paired])
    if baseline is None or candidate is None:
        return None
    return f"基线 {baseline:.4f} → 候选 {candidate:.4f}"


def _metric_name(blocks: Sequence[Mapping[str, Any]]) -> str:
    """``accept_metric`` 的值 → 读得懂的名字（``loss`` / ``cv`` / ``model``）。"""
    names = sorted({str(b.get("accept_metric") or "") for b in blocks} - {""})
    labels = {"loss": "损失", "cv": "CV", "model": "模型损失"}
    if not names:
        return ""
    return " / ".join(labels.get(name, name.upper()) for name in names)


def _block_line(block: Mapping[str, Any]) -> str:
    index = block.get("block")
    position = f"第 {int(index) + 1} 块" if isinstance(index, int) else "整轮"
    verdict = "接受" if block.get("accepted") else "拒绝"
    if "baseline" in block:
        body = (f"基线 {_figure(block.get('baseline'))} → "
                f"候选 {_figure(block.get('candidate'))}")
        if block.get("drift") is not None:
            body += f" · 漂移 {_figure(block.get('drift'))}"
        elif block.get("tolerance") is not None:
            body += f" · 容差 {_figure(block.get('tolerance'))}"
    else:
        body = (f"模型损失 {_figure(block.get('model_loss_previous'))} → "
                f"{_figure(block.get('model_loss_last'))}")
    return f"{position}（{_shape_name(block.get('shape'))}）：{verdict} · {body}"


def _response_capture_metrics(out: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """``response/manifest.json`` —— 交错曝光阶梯的逐帧记录。"""
    rows = _rows(_read_json(out / "response" / "manifest.json"))
    if not rows:
        return [], []
    phases = sorted({str(row.get("phase")) for row in rows if row.get("phase")})
    levels = {_finite(row.get("exposure_ms")) for row in rows} - {None}
    metrics = [
        _text("phases", "相位", " / ".join(phases)),
        _int("frames", "帧", len(rows)),
        _int("levels", "曝光档", len(levels)),
        _num("peak", "峰值", max(
            (n for n in (_finite(row.get("peak")) for row in rows) if n is not None),
            default=None,
        ), digits=0, suffix="/255"),
    ]
    return metrics, []


def _response_analysis_metrics(out: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """``response_analysis/result.json`` —— 每个相位的线性度拟合与验证残差。"""
    data = _read_json(out / "response_analysis" / "result.json")
    if not isinstance(data, Mapping) or not data:
        return [], []
    results = [value for value in data.values() if isinstance(value, Mapping)]
    metrics = [
        _text("phases", "相位", " / ".join(str(key) for key in data)),
        _int("levels", "曝光档", max(
            (len(value.get("levels_ms") or []) for value in results), default=None
        )),
        _num("validation_rmse", "验证 RMSE ≤", max(
            (n for n in (_finite(v.get("validation_rmse_counts")) for v in results)
             if n is not None), default=None,
        ), digits=2, suffix=" counts"),
        _num("reference_span", "参考帧跨度 ≤", max(
            (n * 100 for n in (_finite(v.get("reference_roi_mean_span_fraction"))
                               for v in results) if n is not None), default=None,
        ), digits=1, suffix="%"),
    ]
    return metrics, []


def _blur_metrics(out: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """``blur/result.json`` —— 选中的有效展宽与辐射尺度。"""
    data = _read_json(out / "blur" / "result.json")
    selected = data.get("selected") if isinstance(data, Mapping) else None
    if not isinstance(selected, Mapping):
        return [], []
    metrics = [
        _num("sigma", "展宽 σ", selected.get("sigma"), digits=2, suffix=" px"),
        _num("gain", "增益", selected.get("gain"), digits=3),
        _num("background", "背景", selected.get("background"), digits=1, suffix=" counts"),
        _num("train_score", "训练评分", selected.get("train_score"), digits=4),
        _num("validation_score", "验证评分", selected.get("validation_score"), digits=4),
    ]
    return metrics, []


def _audit_metrics(out: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """``audit.json`` —— 从原始帧重算指标并校验相位/掩模/时钟契约。"""
    data = _read_json(out / "audit.json")
    if not isinstance(data, Mapping):
        return [], []
    status = str(data.get("status") or "")
    captures = data.get("captures")
    frames = data.get("raw_frames")
    collected = (
        f"{int(captures)} 条 / {int(frames)} 帧"
        if isinstance(captures, int) and isinstance(frames, int)
        else None
    )
    metrics = [
        _text("status", "审计", "通过" if status == "passed" else status or None),
        _text("captures", "采集", collected),
        _num("maximum_peak", "峰值", data.get("maximum_peak"), digits=0, suffix="/255"),
        _int("accepted", "接受", data.get("accepted_blocks"),
             suffix=f"/{data.get('blocks')} 块"),
    ]
    return metrics, []


def _zero_order_removal_metrics(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    """零级搬光占比 ``R/F0=(F0−G0)/F0``（近似暗帧 + 曝光归一化），逐形状汇总。

    口径由 ``tools/slm/transfer/zero_order.py`` 落进 ``summary/results.json``；
    这里只读结论，缺输入或门禁不过一律显示不可计算，绝不套用历史批次的值。
    """
    label = "搬走 0 级占比 R/F0=(F0−G0)/F0"
    values: list[float] = []
    lines: list[str] = []
    for item in rows:
        entry = item.get("zero_order_removal")
        if not isinstance(entry, Mapping):
            continue
        shape = _shape_name(item.get("shape"))
        ratio = _finite(entry.get("r_over_f0"))
        if entry.get("available") and ratio is not None:
            values.append(ratio)
            lines.append(
                f"{shape}：搬走 0 级占比 {ratio * 100:.1f}%"
                f"（F0={_figure(entry.get('flat_zero_counts_per_ms'), 0)}、"
                f"G0={_figure(entry.get('shaped_zero_counts_per_ms'), 0)} counts/ms，"
                f"零级窗 r={_figure(entry.get('radius_px'), 0)}px，"
                f"暗帧 {_figure(entry.get('flat_dark_exposure_ms'), 3)}/ "
                f"{_figure(entry.get('shaped_dark_exposure_ms'), 3)} ms 近似·曝光归一化）"
            )
        else:
            lines.append(f"{shape}：搬走 0 级占比不可计算（{entry.get('reason') or '缺输入'}）")
    if not values:
        return _metric("zero_order_removal", label, None, MISSING), lines
    low, high = min(values), max(values)
    body = f"{low * 100:.1f}%" if low == high else f"{low * 100:.1f}–{high * 100:.1f}%"
    return (
        _metric(
            "zero_order_removal",
            label,
            low if low == high else [low, high],
            f"{body}（近似暗帧·曝光归一化）",
        ),
        lines,
    )


def _summary_metrics(out: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """``summary/results.json`` —— 逐形状 seed/final 的实测 CV、模型相关系数与零级搬光占比。"""
    root = out / "summary"
    data = _read_json(root / "results.json")
    if not isinstance(data, Mapping):
        return [], []
    acceptance = data.get("acceptance") or {}
    scopes = acceptance.get("scopes") if isinstance(acceptance, Mapping) else None
    metrics = [
        _text("acceptance", "验收口径", _scope_text(scopes or [])),
        _int("accepted", "接受", acceptance.get("accepted_blocks")
             if isinstance(acceptance, Mapping) else None, suffix=" 块"),
    ]
    zero_order, zero_lines = _zero_order_removal_metrics(_rows(data.get("shapes")))
    metrics.append(zero_order)
    details = []
    for item in _rows(data.get("shapes")):
        seed = (item.get("seed") or {})
        final = (item.get("final") or {})
        seed_cv = (seed.get("measured") or {}).get("cv") if isinstance(seed, Mapping) else None
        final_cv = (final.get("measured") or {}).get("cv") if isinstance(final, Mapping) else None
        correlation = final.get("correlation") if isinstance(final, Mapping) else None
        details.append(
            f"{_shape_name(item.get('shape'))}：CV {_figure(seed_cv, 3)} → "
            f"{_figure(final_cv, 3)} · 模型相关系数 {_figure(correlation, 3)}"
        )
    details.extend(zero_lines)
    figure = root / "ccd_model_comparison.png"
    if figure.is_file():
        details.append(f"图 {_relative(figure, out)}")
    return metrics, details


def _relative(path: Path, root: Path) -> str:
    """会话目录内的产物用相对路径 —— 面板只有一栏宽，绝对路径读不完。"""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _direction_metrics(out: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """``direction/result.json`` —— 有限差分与自动求导的方向导数核对。"""
    root = out / "direction"
    data = _read_json(root / "result.json")
    if not isinstance(data, Mapping):
        return [], []
    results = _rows(data.get("results"))
    if not results:
        return [], []
    checks = []
    for item in results:
        entries = _rows(item.get("derivative_checks"))
        # 步长最大的那一档最稳（h = 0.1），其余是 0.03 / 0.01。
        best = max(entries, key=lambda c: _finite(c.get("h")) or 0.0, default=None)
        if best is not None:
            checks.append(best.get("relative_error"))
    metrics = [
        _num("derivative_error", "方向导数相对误差 ≤", max(
            (n for n in (_finite(v) for v in checks) if n is not None), default=None
        ), digits=3),
        _num("measured_loss", "实测 A1 损失 ≤", max(
            (n for n in (_finite(r.get("measured_A1_loss")) for r in results)
             if n is not None), default=None,
        )),
    ]
    details = [
        f"{_shape_name(item.get('shape'))}：实测 A1 {_figure(item.get('measured_A1_loss'))}"
        f" · 模型 {_figure(item.get('anchored_model_loss_plus'))}"
        for item in results[:MAX_DETAIL_LINES]
    ]
    return metrics, details


def _synthesis_metrics(out: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """离线合成：``<shape>_offline_iterations.json`` 里的损失轨迹。"""
    suffix = "_offline_iterations.json"
    files = sorted(out.glob(f"*{suffix}"))
    if not files:
        return [], []
    histories = [(path, _rows(_read_json(path))) for path in files]
    metrics = [
        _int("shapes", "形状", len(histories), suffix=" 个"),
        _int("updates", "更新", max((len(h) for _p, h in histories), default=None),
             suffix=" 次"),
        _num("loss", "末次损失 ≤", max(
            (n for n in (_finite(h[-1].get("loss")) for _p, h in histories if h)
             if n is not None), default=None,
        )),
    ]
    details = []
    for path, history in histories[:MAX_DETAIL_LINES]:
        if not history:
            continue
        details.append(
            f"{_shape_name(path.name[: -len(suffix)])}：损失 "
            f"{_figure(history[0].get('loss'))} → {_figure(history[-1].get('loss'))}"
            f" · EE {_figure(history[-1].get('ee_roi'), 3)}"
        )
    return metrics, details


_READERS: dict[str, Any] = {
    "capture": _capture_metrics,
    "nominal_initialization": _nominal_metrics,
    "fit": _fit_metrics,
    "CCD_model_blocks": _model_block_metrics,
    "exposure_response_capture": _response_capture_metrics,
    "exposure_response_analysis": _response_analysis_metrics,
    "blur_calibration": _blur_metrics,
    "CCD_anchored_blocks": _anchored_block_metrics,
    "raw_data_audit": _audit_metrics,
    "summary": _summary_metrics,
    "direction_check": _direction_metrics,
    "GS_and_differentiable_synthesis": _synthesis_metrics,
    "transferred_phase_differentiable_synthesis": _synthesis_metrics,
}


# ---------------------------------------------------------------------------
# 轨迹采集（图的数据源；同样纯函数、无 streamlit、缺产物不抛异常）
# ---------------------------------------------------------------------------

#: ``recording/process.csv`` 里真正要画的列。``_phase`` / ``_img`` / ``_grad``
#: 是整幅面板与整帧图像，一条记录几十万字符 —— 画折线要的是标量，不读它们。
_CCD_TRACE_COLUMNS = ("cv", "core_peak", "model_loss", "exposure_ms")

#: 每个 stage 目录名 → 图上用的中文标签。
_TRACE_RUNS: tuple[tuple[str, str], ...] = (("model", "对照块"), ("anchored", "校正块"))


def collect_traces(out_dir: str | Path | None) -> dict[str, Any]:
    """Read the numeric traces behind the three plots; never raise.

    The panel above answers "which stage, with what numbers"; this one answers
    "how did it get there". Three independent traces, each ``None`` when its
    artefacts were never written:

    Args:
        out_dir: 会话目录（``TransferSession.out``）。

    Returns:
        ``{"out_dir", "ccd", "fit", "prediction", "blocks"}`` where

        - ``ccd``: ``{"runs": [{"stage", "label", "shapes", "series"}],
          "has_seed"}`` — one entry per ``<stage>/recording/process.csv``；
          ``series`` 是 ``{"label", "shape", "cv", "core_peak", "model_loss",
          "exposure_ms"}`` 逐行（缺失值 ``None``）。
        - ``fit``: ``{"iterations", "train", "validation", "selected"}`` —
          ``iterations[0][0]`` 迭代号、``[1]`` 损失；训练/验证各三条指标均值
          （``correlation`` / ``relative_l2`` / ``cv_abs_error``）。
        - ``prediction``: ``{"metric_scope", "items"}`` — 每个 (形状, seed/final)
          的实测 / 预测 CV 与相关系数。
        - ``blocks``: ``{"anchored": [...], "model": [...]}`` — 逐块
          ``baseline``/``candidate``/``accepted``。

    全部产物都没写出来时每个字段都是 ``None``（图区整体不铺），四种轨迹各自
    独立判定 —— 只删一部分产物时其余图照常显示。
    """
    out = _as_path(out_dir)
    if out is None:
        return {"out_dir": None, "ccd": None, "fit": None, "prediction": None,
                "blocks": None}
    return {
        "out_dir": str(out),
        "ccd": _ccd_trace(out),
        "fit": _fit_trace(out),
        "prediction": _prediction_trace(out),
        "blocks": _block_trace(out),
    }


def _ccd_trace(out: Path) -> dict[str, Any] | None:
    """``<stage>/recording/process.csv`` —— 每一次 CCD 采集一行。"""
    runs = []
    has_seed = False
    for stage, label in _TRACE_RUNS:
        rows = _read_process_csv(out / stage / "recording" / "process.csv")
        if not rows:
            continue
        series = []
        for row in rows:
            name = str(row.get("label") or "")
            series.append({
                "label": name,
                "shape": row.get("shape") or "",
                "cv": _finite(row.get("cv")),
                "core_peak": _finite(row.get("core_peak")),
                "model_loss": _finite(row.get("model_loss")),
                "exposure_ms": _finite(row.get("exposure_ms")),
            })
            if "seed" in name:
                has_seed = True
        runs.append({
            "stage": stage,
            "label": label,
            "shapes": sorted({s["shape"] for s in series if s["shape"]}),
            "series": series,
        })
    if not runs:
        return None
    return {"runs": runs, "has_seed": has_seed}


def _read_process_csv(path: Path) -> list[Mapping[str, Any]]:
    """只取标量列；半写的最后一行（列数不齐）由 ``DictReader`` 自己跳过。"""
    if not path.is_file():
        return []
    rows: list[Mapping[str, Any]] = []
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if any(row.get(column) not in (None, "") for column in _CCD_TRACE_COLUMNS):
                    rows.append(row)
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        logger.debug(f"transfer_progress: unreadable {path} ({exc!r})")
        return []
    return rows


def _fit_trace(out: Path) -> dict[str, Any] | None:
    """``fit/<stage>/iterations.pkl`` 的损失与分区指标轨迹。

    口径与 :func:`~ao_shaping.tools.slm.transfer.progress.fit_trace` 逐项一致
    （同一个验证集掩码、同一组指标），只是把「缺失产物」换成 ``None`` 而不抛。
    ``fit/full/`` 是自动适配升级后真正被采用的那一次，优先读它。
    """
    root = out / "fit" / "full"
    if not (root / "iterations.pkl").is_file():
        root = out / "fit"
    history = _read_pickle(root / "iterations.pkl")
    if not isinstance(history, list) or not history:
        return None
    provenance = _read_json(root / "provenance.json")
    rows = _rows(provenance.get("rows") if isinstance(provenance, Mapping) else None)
    splits = [str(row.get("split") or "") for row in rows]
    iterations, train, validation = [], [], []
    for entry in history:
        if not isinstance(entry, Mapping):
            continue
        iterations.append((_finite(entry.get("iteration")), _finite(entry.get("loss"))))
        metrics = _rows(entry.get("metrics"))
        for mask, bucket in ((True, train), (False, validation)):
            keep = [
                metric for metric, split in zip(metrics, splits)
                if (split == "train") is mask
            ] if splits and len(splits) == len(metrics) else []
            bucket.append((
                _mean([m.get("correlation") for m in keep]),
                _mean([m.get("relative_l2") for m in keep]),
                _mean([m.get("cv_abs_error") for m in keep]),
            ))
    if not iterations:
        return None
    selected = _read_json(root / "result.json")
    return {
        "iterations": iterations,
        "train": train,
        "validation": validation,
        "selected": _finite(selected.get("iteration"))
        if isinstance(selected, Mapping) else None,
    }


def _prediction_trace(out: Path) -> dict[str, Any] | None:
    """``summary/results.json`` —— 每个形状 seed/final 的实测 vs 模型预测。

    ⚠️ 两侧量纲不同：``measured.cv`` 是相机 counts 口径的散斑对比度（量级 ~0.6），
    ``predicted.cv`` 是归一化模型强度面的同一定义（量级 ~0.05）。图上因此**不叠
    折线**，只并排画每个点的「实测 / 预测」成对柱，并标注管线自己算的相关系数。
    """
    data = _read_json(out / "summary" / "results.json")
    if not isinstance(data, Mapping):
        return None
    items = []
    for shape in _rows(data.get("shapes")):
        name = str(shape.get("shape") or "")
        for stage in ("seed", "final"):
            entry = shape.get(stage)
            if not isinstance(entry, Mapping):
                continue
            measured = entry.get("measured") if isinstance(entry.get("measured"), Mapping) else {}
            predicted = entry.get("predicted") if isinstance(entry.get("predicted"), Mapping) else {}
            items.append({
                "shape": name,
                "stage": stage,
                "measured_cv": _finite(measured.get("cv")),
                "predicted_cv": _finite(predicted.get("cv")),
                "correlation": _finite(entry.get("correlation")),
                "loss": _finite(entry.get("loss")),
            })
    if not items:
        return None
    return {"metric_scope": str(data.get("metric_scope") or ""), "items": items}


def _block_trace(out: Path) -> dict[str, Any] | None:
    """``<stage>/summary.json`` —— 逐块基线→候选（含被拒绝的块）。"""
    traces: dict[str, Any] = {}
    for stage, _label in _TRACE_RUNS:
        rows = _rows(_read_json(out / stage / "summary.json"))
        blocks = [
            {
                "shape": row.get("shape") or "",
                "block": row.get("block"),
                "baseline": _finite(row.get("baseline")),
                "candidate": _finite(row.get("candidate")),
                "accepted": bool(row.get("accepted")),
            }
            for row in rows
            if "baseline" in row and "candidate" in row
        ]
        if blocks:
            traces[stage] = blocks
    return traces or None


# ---------------------------------------------------------------------------
# Streamlit 渲染（只有排版，不读产物）
# ---------------------------------------------------------------------------


def render_progress(view: Mapping[str, Any], *, running: bool) -> None:
    """Render the progress detail panel into the active Streamlit container.

    排在进度条下面：一行「现在在做什么」，然后每个已开始阶段一行（状态 + 关键
    指标），逐块验收/逐形状汇总另起缩进子行。``pending`` 阶段不铺 —— 它们没有
    任何指标，只会把面板撑长；当前阶段与「下一步」由头部一行交代。

    Args:
        view: :func:`collect_progress` 的返回值（也接受手工构造的同形 dict）。
        running: 会话是否仍在进行。只有在 journal 无法判断时才有用 —— 已失败 / 已
            跑完最后阶段 / 停在中间三种情况由 ``view`` 自己决定措辞。
    """
    import streamlit as st

    stages = list(view.get("stages") or ())
    if not stages:
        st.caption("迁移学习闭环：还没有阶段记录（尚未开始）。")
        return
    head, counts = _header(view, running)
    st.markdown(head)
    if counts:
        st.caption(counts)
    blocks = [_stage_block(stage) for stage in stages if stage.get("status") != "pending"]
    if blocks:
        st.markdown("\n".join(blocks))
    if view.get("out_dir"):
        st.caption(f"会话目录：{view['out_dir']}")


def _header(view: Mapping[str, Any], running: bool) -> tuple[str, str]:
    counts = view.get("counts") or {}
    total = int(counts.get("total") or 0)
    current = view.get("current") or None
    following = view.get("next") or None
    if view.get("failed") and current:
        head = f"**已结束** · 第 {current['index']} 个阶段失败：{current['label']}"
    elif view.get("finished"):
        head = f"**已完成** · 全部 {total} 个阶段完成"
    elif current and current.get("status") == "running":
        head = f"**运行中** · 当前阶段：{current['label']}（{current['index']}/{total}）"
    elif running and following:
        head = f"**运行中** · 下一步：{following['label']}（{following['index']}/{total}）"
    elif running:
        head = "**运行中** · 正在建立会话目录"
    elif current:
        head = f"**已停止** · 停在 {current['label']}（{current['index']}/{total}）"
    else:
        head = "**未开始** · 还没有阶段记录"
    return head, _counts_line(counts)


def _counts_line(counts: Mapping[str, Any]) -> str:
    if not counts.get("total"):
        return ""
    parts = [f"已完成 {int(counts.get('complete') or 0)}"]
    for key in ("running", "failed", "skipped"):
        value = int(counts.get(key) or 0)
        if value:
            parts.append(f"{STATUS_LABELS[key]} {value}")
    parts.append(f"待运行 {int(counts.get('pending') or 0)}")
    return " · ".join(parts)


def _stage_block(stage: Mapping[str, Any]) -> str:
    status = STATUS_LABELS.get(str(stage.get("status")), str(stage.get("status")))
    texts = [
        f"{metric['label']} {metric['text']}" for metric in stage.get("metrics") or ()
    ]
    body = " · ".join(texts) if texts else "尚未产出指标"
    lines = [f"- **{stage.get('label')}**：{status} —— {body}"]
    lines.extend(f"  - {detail}" for detail in stage.get("details") or ())
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Streamlit 渲染：三张轨迹图
# ---------------------------------------------------------------------------


def render_traces(view: Mapping[str, Any]) -> None:
    """三张轨迹图：CCD 迭代过程 / 模型预测 vs 实测 / 指标折线。

    Args:
        view: :func:`collect_traces` 的返回值。四类轨迹各自缺失时，对应的图画
            不出现，并在末尾一行说明缺哪些产物 —— 不画空坐标轴冒充「没有变化」。
    """
    import streamlit as st

    present = [key for key in ("ccd", "fit", "prediction", "blocks") if view.get(key)]
    if not present:
        return
    st.subheader("轨迹")
    if view.get("prediction"):
        _render_prediction(view["prediction"])
    if view.get("ccd"):
        _render_ccd(view["ccd"], has_blocks=bool(view.get("blocks")))
    if view.get("fit"):
        _render_fit(view["fit"])
    if view.get("blocks"):
        _render_blocks(view["blocks"])
    missing = missing_trace_labels(view)
    if missing:
        st.caption("尚未产出：" + "、".join(missing) + "。")


_TRACE_LABELS = (
    ("ccd", "CCD 采集（recording/process.csv）"),
    ("fit", "拟合轨迹（fit/iterations.pkl）"),
    ("prediction", "模型预测（summary/results.json）"),
    ("blocks", "逐块验收（summary.json）"),
)


def missing_trace_labels(view: Mapping[str, Any]) -> list[str]:
    """四类轨迹里还没有产出的那几类的人类可读名（顺序固定）。

    单独成函数是为了让页面能在**一张图都排不出来**时也照样说清缺什么：
    :func:`render_traces` 在没有 ``轨迹`` 小标题的情况下返回，页面仍能据此给出
    一行说明，而不是默默什么都不显示。
    """
    return [label for key, label in _TRACE_LABELS if not view.get(key)]


def _nz(value: Any) -> float:
    """画图用：缺失点给 ``nan``，matplotlib 自己跳过它（而不是画成 0）。"""
    number = _finite(value)
    return math.nan if number is None else number


def _pyplot():
    """``matplotlib`` 的 Agg 后端 + CJK 字体；与 ``micro_dm_ui`` 同一惯例。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    from ao_shaping.display.beam_profile import CJK_FONTS

    available = {f.name for f in font_manager.fontManager.ttflist}
    for family in CJK_FONTS:
        if family in available:
            plt.rcParams["font.sans-serif"] = [family]
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _show(fig: Any, caption: str) -> None:
    """把一张图交给 Streamlit 并立刻释放（长会话里 Figure 会累积）。"""
    import streamlit as st

    st.pyplot(fig)
    from matplotlib import pyplot as plt

    plt.close(fig)
    st.caption(caption)


def _render_ccd(ccd: Mapping[str, Any], *, has_blocks: bool) -> None:
    """每次 CCD 采集的 CV / 核心峰值随采集序号 —— 上升段与 ABBA 交错测量 交错都能看出来。

    颜色区分阶段（实测对照块 / 按实测校正块），空心点是种子的那几帧（``*_seed``）—— 种子
    是两条链路共同的起点，用它对齐两次运行的基线。
    """
    plt = _pyplot()
    runs = list(ccd.get("runs") or ())
    fields = (
        ("cv", "CV（越小越好）"),
        ("core_peak", "核心峰值（counts）"),
        ("model_loss", "模型损失"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    for ax, (key, title) in zip(axes, fields):
        for index, run in enumerate(runs):
            series = list(run.get("series") or ())
            xs = [i for i, point in enumerate(series) if point.get(key) is not None]
            ys = [series[i][key] for i in xs]
            if not xs:
                continue
            color = colors[index % len(colors)]
            ax.plot(xs, ys, "-o", markersize=3.2, linewidth=1.4, color=color,
                    label=str(run.get("label") or run.get("stage")))
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("采集序号", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    made = "、".join(
        f"{run.get('label')} {len(run.get('series') or ())} 帧" for run in runs
    )
    _show(fig, f"CCD 迭代过程：{made}。曲线按各阶段自己的采集顺序编号，"
               "两段的序号不共用时间轴。" + ("" if has_blocks else "（无逐块验收产物）"))


def _render_prediction(prediction: Mapping[str, Any]) -> None:
    """模型预测 vs 实测：CV 并排（量纲不同，故分左右两轴）+ 相关系数。"""
    plt = _pyplot()
    items = list(prediction.get("items") or ())
    labels = [f"{_shape_name(item['shape'])}\n{item['stage']}" for item in items]
    measured = [item.get("measured_cv") for item in items]
    predicted = [item.get("predicted_cv") for item in items]
    correlation = [item.get("correlation") for item in items]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
    xs = list(range(len(items)))
    axes[0].bar([x - 0.19 for x in xs], [_nz(v) for v in measured], width=0.36,
                color="#1f77b4", label="实测 CV（相机 counts）")
    axes[0].bar([x + 0.19 for x in xs], [_nz(v) for v in predicted], width=0.36,
                color="#ff7f0e", label="模型预测 CV（归一化强度）")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(labels, fontsize=7)
    axes[0].set_title("CV：实测 vs 预测（两轴量纲不同，只比趋势）", fontsize=9)
    axes[0].tick_params(labelsize=7)
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.25, axis="y")
    axes[1].bar(xs, [_nz(v) for v in correlation], width=0.5, color="#2ca02c")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(labels, fontsize=7)
    axes[1].set_title("实测与预测的相关系数", fontsize=9)
    axes[1].tick_params(labelsize=7)
    axes[1].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    scope = prediction.get("metric_scope") or MISSING
    _show(fig, f"模型预测：口径 {scope}。")


def _render_fit(fit: Mapping[str, Any]) -> None:
    """拟合轨迹：损失 + 训练/验证三指标，选中迭代用竖线标出。"""
    plt = _pyplot()
    iterations = list(fit.get("iterations") or ())
    xs = [i for i, (index, _loss) in enumerate(iterations) if index is not None]
    labels = [iterations[i][0] for i in xs]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
    axes[0].plot(xs, [_nz(iterations[i][1]) for i in xs], "-o", markersize=2.4,
                 linewidth=1.4, color="#1f77b4", label="损失")
    axes[0].set_title("拟合损失", fontsize=9)
    for ax, (position, title) in zip(
        axes[1:],
        enumerate(("平均相关系数", "相对 L2（越小越好）", "CV 绝对误差（越小越好）"), start=1),
    ):
        for bucket, label, color in (
            ("train", "训练", "#1f77b4"),
            ("validation", "验证", "#d62728"),
        ):
            ys = [_nz(row[position - 1]) for row in (fit.get(bucket) or ())]
            if len(ys) == len(xs):
                ax.plot(xs, ys, "-o", markersize=2.4, linewidth=1.4, color=color,
                        label=label)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    selected = fit.get("selected")
    for ax in axes:
        if selected is not None:
            position = next((i for i, it in enumerate(labels) if it == selected), None)
            if position is not None:
                ax.axvline(position, color="#555555", linestyle=":", linewidth=1.1)
        ax.set_xlabel("迭代序号", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    note = f"共 {len(iterations)} 次迭代"
    if selected is not None:
        note += f"，选中 iteration={int(selected)}（虚线）"
    if not any(fit.get("validation") or ()):
        note += "；无 provenance 划分，验证集曲线不画"
    _show(fig, f"拟合轨迹：{note}。训练/验证均值来自 provenance 的 split，"
               "不重算。")


def _render_blocks(blocks: Mapping[str, Any]) -> None:
    """逐块基线→候选：实心=接受，空心=拒绝。被拒绝的块同样画出来。"""
    plt = _pyplot()
    stages = [(stage, rows) for stage, rows in blocks.items() if rows]
    if not stages:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    xticks, xticklabels = [], []
    for stage, rows in stages:
        offset = 0.16 if stage == "anchored" else -0.16
        color = "#1f77b4" if stage == "model" else "#d62728"
        for row in rows:
            index = row.get("block")
            if not isinstance(index, int):
                continue
            x = index + offset
            for key in ("baseline", "candidate"):
                value = row.get(key)
                if value is None:
                    continue
                filled = key == "baseline" or bool(row.get("accepted"))
                ax.plot([x], [value], marker="o", markersize=6, color=color,
                        markerfacecolor=color if filled else "white",
                        markeredgecolor=color, linestyle="none")
            baseline, candidate = row.get("baseline"), row.get("candidate")
            if baseline is not None and candidate is not None:
                ax.annotate("", xy=(x, candidate), xytext=(x, baseline),
                            arrowprops=dict(arrowstyle="->", color=color, alpha=0.6))
            xticks.append(x)
            xticklabels.append(f"{'锚定' if stage == 'anchored' else '模型'}{index + 1}")
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=7)
    ax.set_ylabel("验收指标（CV）", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    accepted = sum(1 for _s, rows in stages for row in rows if row.get("accepted"))
    total = sum(len(rows) for _s, rows in stages)
    _show(fig, f"逐块验收：接受 {accepted}/{total} 块；实心 = 候选被接受，"
               "空心 = 被拒绝（基线始终是实心）。")
