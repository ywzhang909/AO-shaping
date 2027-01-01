"""持续整形页（矩形过渡）—— 控制台「动态整形」导航项下的「持续整形」子标签页（`_DYNAMIC_TABS` 索引 1；2026-12-29 `acd11283` 收拢导航前为独立导航项，旧「第 4 页」口径已作废）。

这一页与「实测闭环动态整形」子标签页（:mod:`closed_loop_shaping_page`）的分工
-----------------------------------------------------
那张页只做一张固定目标：光斑朝它收敛并保持在上面。本页要跑的是一条**路径**：
先把光斑整成初始矩形，再沿一串路径点逐个实测达标推到最终矩形，到了之后进入
保持阶段、持续采样直到人工停止。路径点进度、保持采样、阻塞决策都是它没有的
状态，硬塞进去会破坏它「一张目标、一场闭环」的语义（那张页逐位不动）。

本页只依赖核心契约（``report/beam-shaping/logs/archive/continuous_shaping_contract_20261128.md`` 第 3 节；2026-12-31 `5002e934` 起由 ``docs/dev/`` 迁入归档）
里的公开签名，**不 import 核心实现到模块顶层**：页面可以在核心模块缺失时被导入
和构造（离屏单测就是靠这一点用假会话驱动），真实设备路径在点「开始」之后才惰性
导入 :mod:`ao_shaping.gui.slm.continuous_shaping`。

安全约定
--------
* 页面构造只搭控件：不 import 核心/驱动、不开线程、不碰设备。
* 只有操作员点「开始持续整形」并在确认框里确认之后，才在专用 worker 线程里构造
  bench 与会话；设备句柄只在该线程内存在，线程收尾时由它自己关闭设备。
* 关窗：请求停止 → 等线程收尾（有界等待）→ 面板保留最后一帧；不回零、不改激光
  出光状态或功率。
* ``waypoint_blocked`` 时**不自动跳过**：页面只给 重试 / 跳过 / 中止 三个分支，
  等操作员选；分支说明写进日志与会话记录。
* 勾了「人工确认候选」（``candidate_policy="confirm"``）时，核心会停在
  ``awaiting_decision`` 等接受/拒绝；页面用一张常驻内联卡承接，绝不让人等到超时。
* SLM 温度/状态读数只做展示与转述：相邻读数变化 > 2 °C 或读取异常由核心判为
  FAULT；页面不另设绝对温度上限。

为什么阻塞决策是内联卡片而不是模态对话框
----------------------------------------
阻塞事件是从 worker 线程经信号送进来的，会话此刻正停在轮次边界等操作员。模态
对话框会占住主线程的事件循环：预览、进度、温度读数都停在那一刻，关窗也要先关
对话框；而且离屏测试无法驱动它。内联三分支与「实测闭环动态整形」页「待确认」的做法一致，事件照常
渲染，操作员随时能看到是哪一帧把路径点挡住了。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRect, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPalette, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

__all__ = ["ContinuousShapingPage"]

#: 阶段键 → 界面文案（契约第 3 节的 ``Stage`` 三个取值）。
_STAGE_TEXT: dict[str, str] = {
    "initial": "初始矩形",
    "transition": "过渡",
    "hold": "保持阶段",
}

#: 会话终态 → 界面文案（契约第 3 节 ``SessionSummary.state``）。
_SUMMARY_TEXT: dict[str, str] = {
    "finished": "已完成",
    "stopped": "已停止",
    "fault": "故障",
    "blocked": "被阻塞",
}

#: 与「实测闭环动态整形」页同一套强调色，暗色/亮色主题下都够醒目。
_ACCENT_COLOR = "#4a9eff"
_ERROR_COLOR = "#e0575a"
_OK_COLOR = "#57a773"
_WARN_COLOR = "#e5a13b"

#: 关窗时等会话线程收尾的上限（ms）。线程内部要等当前轮边界、关 SLM/CCD，
#: 不该无限拖住关窗；超时后线程仍会自己收尾关设备。
_CLOSE_WAIT_MS = 20_000

#: 轮次表最多保留的行数（长时间保持阶段不会进这张表，但仍给个上限）。
_MAX_TABLE_ROWS = 2000

#: 趋势图最多保留的点数（保持阶段按间隔采样，跑久了会很多）。
_MAX_TREND_POINTS = 400


# --------------------------------------------------------------------------- #
# 纯数据小工具：只读 payload，不假设核心的内部类型
# --------------------------------------------------------------------------- #


def _payload_map(payload: Any) -> Mapping[str, Any]:
    """把事件 payload 当成映射读；``RectangleSpec`` 之类带 ``as_dict`` 的对象也收。"""
    if isinstance(payload, Mapping):
        return payload
    as_dict = getattr(payload, "as_dict", None)
    if callable(as_dict):
        try:
            data = as_dict()
        except Exception:  # policy: 只用于展示，字典化失败就按空映射处理
            return {}
        return data if isinstance(data, Mapping) else {}
    return {}


def _stage_key(value: Any) -> str | None:
    """把 ``Stage`` 枚举、其字符串值或 ``{"stage": ...}`` 解析成阶段键。"""
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = value.get("stage", value.get("name"))
    raw = getattr(value, "value", value)
    key = str(raw).strip().lower()
    return key if key in _STAGE_TEXT else None


def _rect_tuple(value: Any) -> tuple[float, float, float, float] | None:
    """从矩形映射里取 ``(centre_x, centre_y, half_width, half_height)``。"""
    data = _payload_map(value)
    keys = ("centre_x", "centre_y", "half_width", "half_height")
    if not all(key in data for key in keys):
        return None
    try:
        return tuple(float(data[key]) for key in keys)  # type: ignore[return-value]
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _fmt(value: Any, digits: int = 4) -> str:
    number = _float_or_none(value)
    return "—" if number is None else f"{number:.{digits}f}"


# --------------------------------------------------------------------------- #
# 冻结检查点：只读 JSON，不 import torch
# --------------------------------------------------------------------------- #

#: 检查点里造不出冻结物理预测就必然失败的字段（开设备之前拦下的依据）。
_REQUIRED_CHECKPOINT_KEYS = ("ramp_matrix", "grid_size")


def _resolve_checkpoint_path(checkpoint: str | Path) -> Path | None:
    """把用户填的检查点整理成 ``frozen_parameters.json`` 路径；空串返回 ``None``。

    目录按「实测闭环动态整形」页的习惯当作「检查点目录」，文件则原样使用。只整理路径，
    不读文件、不 import torch。
    """
    text = str(checkpoint).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if path.is_dir():
        path = path / "frozen_parameters.json"
    return path


def _checkpoint_grid_size(checkpoint: str | Path) -> int | None:
    """只读 JSON 读检查点的 ``grid_size``；读不到返回 ``None``。

    ``FrozenDefocusForward`` 按检查点的 ``grid_size`` 构建 SLM 控制网格，
    传给会话的 ``start_phase`` 必须同尺寸，否则第一轮候选就 shape 失配。
    因此这里刻意只读 JSON：不 import torch、不碰设备。
    """
    path = _resolve_checkpoint_path(checkpoint)
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        value = int(data["grid_size"])
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return value if value > 0 else None


def _require_checkpoint(checkpoint: str | Path) -> tuple[Path, int]:
    """开设备之前校验检查点，返回（解析后的路径, 生效的网格边长）。

    Raises:
        ValueError: 未填写、不存在、不是 JSON 对象或缺字段；消息直接给操作员看。
    """
    path = _resolve_checkpoint_path(checkpoint)
    if path is None:
        raise ValueError(
            "检查点未填写：请填 frozen_parameters.json 或其所在目录；"
            "页 4 需要冻结物理预测模型生成候选。"
        )
    if not path.is_file():
        raise ValueError(
            f"检查点不存在：{path}。请填 frozen_parameters.json 或其所在目录。"
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"检查点无法解析：{path}（{exc}）") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"检查点不是 JSON 对象：{path}")
    missing = [key for key in _REQUIRED_CHECKPOINT_KEYS if key not in data]
    if missing:
        raise ValueError(f"检查点缺少字段 {', '.join(missing)}：{path}")
    grid = _checkpoint_grid_size(path)
    if grid is None:
        raise ValueError(f"检查点的 grid_size 不是正整数：{path}")
    return path, grid


def _index_of(data: Mapping[str, Any]) -> int | None:
    """路径点序号：核心可能写 ``waypoint_index`` 或 ``index``。"""
    for key in ("waypoint_index", "index", "waypoint"):
        value = data.get(key)
        if isinstance(value, bool) or value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _round_of(data: Mapping[str, Any]) -> int | None:
    for key in ("round_index", "round"):
        value = data.get(key)
        if isinstance(value, bool) or value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _thumbnail_image(thumbnail: Any) -> QImage | None:
    """把核心给的 uint8 缩略图转成 ``QImage``；形状/类型不合约就返回 None。"""
    try:
        array = np.asarray(thumbnail)
    except Exception:  # policy: 展示路径，坏数据只丢一帧预览
        return None
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2 or array.size == 0:
        return None
    array = np.ascontiguousarray(array)
    if array.dtype != np.uint8:
        data = np.nan_to_num(
            array.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        peak = float(data.max())
        scale = 255.0 / peak if peak > 0 else 0.0
        array = np.ascontiguousarray(np.clip(data * scale, 0.0, 255.0).astype(np.uint8))
    height, width = array.shape
    if width <= 0 or height <= 0:
        return None
    image = QImage(
        array.data,
        width,
        height,
        int(array.strides[0]),
        QImage.Format.Format_Grayscale8,
    )
    return image.copy()


def _fit_rect(area: QRect, width: int, height: int) -> QRectF:
    """把 ``width × height`` 的图等比放进 ``area``，居中。"""
    if width <= 0 or height <= 0:
        return QRectF(area)
    scale = min(area.width() / width, area.height() / height)
    draw_width = width * scale
    draw_height = height * scale
    left = area.left() + (area.width() - draw_width) / 2.0
    top = area.top() + (area.height() - draw_height) / 2.0
    return QRectF(left, top, draw_width, draw_height)


# --------------------------------------------------------------------------- #
# 预览与趋势
# --------------------------------------------------------------------------- #


class _RectPreview(QWidget):
    """CCD 缩略图 + 目标矩形轮廓。

    缩略图是**整帧**：核心的 ``frame_thumbnail`` 对整张相机帧做块均值压缩，不是
    分析窗口。矩形给的是相机像素坐标，所以映射按页面里的「CCD 帧尺寸」做：整帧
    ``(0, 0, frame_w, frame_h)`` 铺满预览，``x → x / frame_w``。帧尺寸只是显示
    标尺 —— 填错只让轮廓偏移，指标仍在会话里按原始帧算。若载荷带
    ``thumbnail_window``（x0, y0, x1, y1，相机像素），优先用它，核心以后换成
    裁剪窗口时这里不用改。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(210)
        self._pixmap: QPixmap | None = None
        self._target: tuple[float, float, float, float] | None = None
        self._window: tuple[float, float, float, float] | None = None

    def set_frame(self, thumbnail: Any) -> bool:
        image = _thumbnail_image(thumbnail)
        if image is None:
            return False
        self._pixmap = QPixmap.fromImage(image)
        self.update()
        return True

    def set_window(self, window: tuple[float, float, float, float] | None) -> None:
        self._window = window
        self.update()

    def set_target(self, target: tuple[float, float, float, float] | None) -> None:
        self._target = target
        self.update()

    def clear(self) -> None:
        self._pixmap = None
        self._target = None
        self._window = None
        self.update()

    def paintEvent(self, event: Any) -> None:  # Qt 命名
        painter = QPainter(self)
        palette = self.palette()
        painter.fillRect(self.rect(), palette.color(QPalette.ColorRole.Base))
        border = palette.color(QPalette.ColorRole.Mid)
        painter.setPen(QPen(border, 1.0))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        area = self.rect().adjusted(8, 8, -8, -8)
        if self._pixmap is None:
            hint = QColor(palette.color(QPalette.ColorRole.WindowText))
            hint.setAlpha(140)
            painter.setPen(hint)
            painter.drawText(
                area, Qt.AlignmentFlag.AlignCenter, "等待第一帧…（开始后由会话帧刷新）"
            )
            return

        draw_area = _fit_rect(area, self._pixmap.width(), self._pixmap.height())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(draw_area.toRect(), self._pixmap)

        if self._target is None or self._window is None:
            return
        x0, y0, x1, y1 = self._window
        if x1 <= x0 or y1 <= y0:
            return
        centre_x, centre_y, half_width, half_height = self._target
        scale_x = draw_area.width() / (x1 - x0)
        scale_y = draw_area.height() / (y1 - y0)
        rect = QRectF(
            draw_area.left() + (centre_x - half_width - x0) * scale_x,
            draw_area.top() + (centre_y - half_height - y0) * scale_y,
            (2.0 * half_width) * scale_x,
            (2.0 * half_height) * scale_y,
        )
        painter.save()
        painter.setClipRect(draw_area.toRect())
        fill = QColor(_ACCENT_COLOR)
        fill.setAlpha(40)
        painter.fillRect(rect, fill)
        pen = QPen(QColor(_ACCENT_COLOR), 1.6, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawRect(rect)
        painter.restore()


class _MetricTrend(QWidget):
    """relative_l2 与 correlation 的轮次/采样趋势（同一 0–1 纵轴）。

    两条曲线共用纵轴是因为两个指标本来都在 [0, 1]：l2 越小越好、correlation
    越大越好，两条虚线就是会话锁定的达标阈值。曲线只做**观察**，不参与判定。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(120)
        self._points: list[tuple[float | None, float | None]] = []
        self._thresholds: tuple[float, float] = (0.5, 0.90)

    def clear(self) -> None:
        self._points.clear()
        self.update()

    def set_thresholds(self, max_relative_l2: float, min_correlation: float) -> None:
        self._thresholds = (float(max_relative_l2), float(min_correlation))
        self.update()

    def add_sample(self, relative_l2: float | None, correlation: float | None) -> None:
        if relative_l2 is None and correlation is None:
            return
        self._points.append((relative_l2, correlation))
        if len(self._points) > _MAX_TREND_POINTS:
            del self._points[: len(self._points) - _MAX_TREND_POINTS]
        self.update()

    # -- 绘制 -------------------------------------------------------------- #

    def paintEvent(self, event: Any) -> None:  # Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        text_color = palette.color(QPalette.ColorRole.WindowText)
        faint = QColor(text_color)
        faint.setAlpha(110)

        plot = QRectF(self.rect()).adjusted(40.0, 26.0, -12.0, -20.0)
        if plot.width() <= 2.0 or plot.height() <= 2.0:
            return

        font = painter.font()
        if font.pointSizeF() > 0:
            font.setPointSizeF(max(7.0, font.pointSizeF() - 1.5))
        painter.setFont(font)

        painter.setPen(QPen(faint, 1.0, Qt.PenStyle.DotLine))
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = plot.bottom() - fraction * plot.height()
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(faint)
            painter.drawText(
                QRectF(0.0, y - 8.0, plot.left() - 6.0, 16.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{fraction:.2f}",
            )
            painter.setPen(QPen(faint, 1.0, Qt.PenStyle.DotLine))

        # 达标阈值：虚线位置就是会话 config 里冻结的那一组数。
        max_l2, min_corr = self._thresholds
        for value, color in ((max_l2, _ERROR_COLOR), (min_corr, _ACCENT_COLOR)):
            if not (0.0 <= value <= 1.0):
                continue
            line = QColor(color)
            line.setAlpha(150)
            painter.setPen(QPen(line, 1.0, Qt.PenStyle.DashLine))
            y = plot.bottom() - value * plot.height()
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))

        if not self._points:
            painter.setPen(faint)
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "尚无轮次指标")
            self._draw_legend(painter, text_color)
            return

        self._draw_series(
            painter, plot, [point[0] for point in self._points], QColor(_ERROR_COLOR)
        )
        self._draw_series(
            painter, plot, [point[1] for point in self._points], QColor(_ACCENT_COLOR)
        )
        self._draw_legend(painter, text_color)

    @staticmethod
    def _x_at(plot: QRectF, index: int, count: int) -> float:
        if count <= 1:
            return plot.left()
        return plot.left() + plot.width() * index / (count - 1)

    def _draw_series(
        self,
        painter: QPainter,
        plot: QRectF,
        values: list[float | None],
        color: QColor,
    ) -> None:
        painter.setPen(QPen(color, 1.8))
        run: list[QPointF] = []
        count = len(values)
        for index, value in enumerate(values):
            if value is None or not np.isfinite(value):
                self._flush_run(painter, run)
                run = []
                continue
            clamped = float(min(max(value, 0.0), 1.0))
            run.append(
                QPointF(
                    self._x_at(plot, index, count),
                    plot.bottom() - clamped * plot.height(),
                )
            )
        self._flush_run(painter, run)

    @staticmethod
    def _flush_run(painter: QPainter, run: list[QPointF]) -> None:
        if len(run) > 1:
            painter.drawPolyline(QPolygonF(run))
        elif run:
            painter.drawEllipse(run[0], 2.2, 2.2)

    def _draw_legend(self, painter: QPainter, text_color: QColor) -> None:
        max_l2, min_corr = self._thresholds
        entries = (
            ("relative_l2", QColor(_ERROR_COLOR), f"≤ {max_l2:.2f}"),
            ("correlation", QColor(_ACCENT_COLOR), f"≥ {min_corr:.2f}"),
        )
        x = 10.0
        for label, color, limit in entries:
            painter.setPen(QPen(color, 2.0))
            painter.drawLine(QPointF(x, 12.0), QPointF(x + 14.0, 12.0))
            text = f"{label} {limit}"
            painter.setPen(text_color)
            width = painter.fontMetrics().horizontalAdvance(text)
            painter.drawText(
                QRectF(x + 18.0, 4.0, width + 6.0, 16.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                text,
            )
            x += 18.0 + width + 16.0


# --------------------------------------------------------------------------- #
# worker 线程与默认构建器
# --------------------------------------------------------------------------- #


class _SessionSignals(QObject):
    """worker → GUI 的信号；payload 都是纯数据，不跨线程碰控件。"""

    event = Signal(object)
    finished = Signal(object)
    failed = Signal(str)
    log = Signal(str)


class _SessionThread(QThread):
    """在专用线程里构造 bench 与会话，并跑完整场；设备句柄只在这个线程里生存。"""

    def __init__(
        self,
        builder: Callable[[Mapping[str, Any]], Any],
        job: Mapping[str, Any],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.signals = _SessionSignals(self)
        self._builder = builder
        self._job = dict(job)
        self._session: Any | None = None

    @property
    def session(self) -> Any | None:
        """已构造的会话（构造完成前为 None）；暂停/停止只是转发请求。"""
        return self._session

    def run(self) -> None:  # pragma: no cover - 线程体，由离屏测试用假会话驱动
        job = dict(self._job)
        job["on_event"] = self.signals.event.emit
        session: Any | None = None
        try:
            session = self._builder(job)
            self._session = session
            summary = session.run()
        except Exception as exc:  # 线程里不能让异常静默消失
            self.signals.failed.emit(str(exc))
            return
        finally:
            close = getattr(session, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # 关设备失败要留痕，但不能调换 finished 语义
                    self.signals.log.emit(f"会话收尾时关闭设备失败：{exc}")
        self.signals.finished.emit(summary)


class _OpenedSession:
    """默认构建器的返回：核心会话 + 它独占的 bench；关设备只发生一次。"""

    def __init__(self, session: Any, bench: Any) -> None:
        self._session = session
        self._bench = bench
        self._closed = False

    def run(self) -> Any:
        return self._session.run()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._bench.close()

    def request_pause(self) -> None:
        self._session.request_pause()

    def request_resume(self) -> None:
        self._session.request_resume()

    def request_stop(self) -> None:
        self._session.request_stop()

    def request_retry(self) -> None:
        self._session.request_retry()

    def request_skip(self) -> None:
        self._session.request_skip()

    def request_abort(self) -> None:
        self._session.request_abort()


def _default_session_factory(job: Mapping[str, Any]) -> _OpenedSession:
    """真实设备路径：**只在 worker 线程里**被调用 —— 构造即打开 SLM 与 CCD。

    核心模块与硬件 bench 都在这里惰性导入：页面构造、切页、离屏测试都不该拉起
    驱动。核心按契约自己保证 ``open`` 幂等、``close`` 只在会话结束时真正关闭。
    """
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        load_frozen_parameters,
    )
    from ao_shaping.gui.slm.continuous_shaping import (
        AcceptancePolicy,
        ContinuousShapingSession,
        SessionRecorder,
    )
    from ao_shaping.gui.slm.continuous_shaping_bench import SessionHardwareBench

    checkpoint = str(job.get("checkpoint") or "").strip()
    if not checkpoint:
        raise ValueError(
            "job 没有检查点：页 4 需要冻结物理预测模型生成候选；"
            "请在「设备与算法」里填 frozen_parameters.json 或其所在目录。"
        )
    # 冻结物理预测只在 worker 线程里构造（会拉起 torch），页面与离屏测试不受影响。
    params = load_frozen_parameters(checkpoint)
    forward = FrozenDefocusForward(
        params, np.asarray(job["xy"]), device=None,
        reference_frame=job.get("reference_frame"),
    )

    policy = AcceptancePolicy(**dict(job["policy"]))
    recorder = SessionRecorder(Path(job["session_dir"]), config=dict(job["config"]))
    bench = SessionHardwareBench(exposure_ms=float(job["exposure_ms"]))
    session = ContinuousShapingSession(
        bench,
        xy=job["xy"],
        plan=job["plan"],
        policy=policy,
        recorder=recorder,
        start_phase=job["start_phase"],
        candidate_policy=str(job["candidate_policy"]),
        state_provider=bench.read_slm_state,
        forward=forward,
        on_event=job["on_event"],
    )
    return _OpenedSession(session, bench)


# --------------------------------------------------------------------------- #
# 页面
# --------------------------------------------------------------------------- #


class ContinuousShapingPage(QWidget):
    """持续整形页：初始矩形 → 路径点 → 保持阶段。

    ``session_factory`` / ``spec_factory`` / ``plan_factory`` 是离屏测试的注入点：
    三者的缺省实现都在点「开始」之后才惰性导入核心模块。真实运行时页面不传它们。
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        session_factory: Callable[[Mapping[str, Any]], Any] | None = None,
        spec_factory: Callable[[float, float, float, float], Any] | None = None,
        plan_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("持续整形")
        self._session_factory = session_factory
        self._spec_factory = spec_factory
        self._plan_factory = plan_factory
        self._thread: _SessionThread | None = None
        self._closing = False
        self._paused = False
        self._blocked = False
        self._stage: str | None = None
        self._waypoint_total = 0
        self._hold_samples = 0
        self._last_centroid: tuple[float, float] | None = None
        self._grid_centre: tuple[float, float] = (500.0, 500.0)
        self._aspect_warned = False

        self._build_ui()
        self._set_controls_running(False)
        self._append_log(
            "页面就绪，尚未打开任何设备。设置初始矩形与最终矩形后点「开始持续整形」，"
            "确认后再占用 SLM 与 CCD。"
        )

    # -- 界面 -------------------------------------------------------------- #

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        title = QLabel("持续整形 · 矩形过渡")
        title.setStyleSheet("font-size: 15px; font-weight: 600;")
        root.addWidget(title)
        note = QLabel(
            "先把光斑整成初始矩形，再沿路径点逐个实测达标推到最终矩形，到达后进入保持阶段。"
            "每个路径点都必须 relative_l2 与 correlation 同时达标；未达标不会自动跳过，"
            "由操作员选 重试 / 跳过 / 中止。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #888;")
        root.addWidget(note)

        status_row = QHBoxLayout()
        self._state_label = QLabel("状态：空闲")
        self._state_label.setObjectName("continuousShapingState")
        status_row.addWidget(self._state_label)
        self._stage_label = QLabel("阶段：空闲")
        self._stage_label.setObjectName("continuousShapingStage")
        status_row.addWidget(self._stage_label)
        self._waypoint_label = QLabel("路径点：—")
        self._waypoint_label.setObjectName("continuousShapingWaypoint")
        status_row.addWidget(self._waypoint_label)
        self._hold_label = QLabel("保持采样：0")
        self._hold_label.setObjectName("continuousShapingHoldCount")
        status_row.addWidget(self._hold_label)
        status_row.addStretch(1)
        root.addLayout(status_row)

        control_row = QHBoxLayout()
        self._start_button = QPushButton("开始持续整形…")
        self._start_button.setObjectName("continuousShapingStart")
        self._start_button.clicked.connect(self.on_start)
        control_row.addWidget(self._start_button)
        self._pause_button = QPushButton("暂停")
        self._pause_button.setObjectName("continuousShapingPause")
        self._pause_button.clicked.connect(self.on_pause_resume)
        control_row.addWidget(self._pause_button)
        self._stop_button = QPushButton("停止")
        self._stop_button.setObjectName("continuousShapingStop")
        self._stop_button.clicked.connect(self.on_stop)
        control_row.addWidget(self._stop_button)
        control_row.addStretch(1)
        self._temp_label = QLabel("SLM 状态：未读取")
        self._temp_label.setObjectName("continuousShapingTemperature")
        self._temp_label.setStyleSheet("color: #888;")
        control_row.addWidget(self._temp_label)
        root.addLayout(control_row)

        body = QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(self._build_form(), 0)
        body.addLayout(self._build_monitor(), 1)
        root.addLayout(body, 1)

    def _build_form(self) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)
        scroll.setMaximumWidth(470)
        panel = QWidget()
        column = QVBoxLayout(panel)
        column.setContentsMargins(2, 2, 8, 2)
        column.setSpacing(8)
        column.addWidget(self._build_start_box())
        column.addWidget(self._build_final_box())
        column.addWidget(self._build_route_box())
        column.addWidget(self._build_threshold_box())
        column.addWidget(self._build_hardware_box())
        column.addStretch(1)
        scroll.setWidget(panel)
        self._input_widgets = [
            self._start_x, self._start_y, self._start_hw, self._start_hh,
            self._final_x, self._final_y, self._final_hw, self._final_hh,
            self._reference_button,
            self._span, self._max_step_px, self._auto_steps, self._steps,
            self._dwell_ms, self._hold_interval, self._max_rounds,
            self._max_l2, self._min_corr, self._min_cv_field,
            self._exposure, self._grid_size, self._frame_w, self._frame_h,
            self._soften_edge,
            self._checkpoint_edit, self._checkpoint_button,
            self._normalize, self._manual_confirm,
        ]
        return scroll

    def _build_start_box(self) -> QGroupBox:
        box = QGroupBox("初始矩形（CCD 像素，与分析窗口同坐标）")
        form = QFormLayout(box)
        self._start_x = self._pixel_box(1226.0)
        self._start_y = self._pixel_box(1105.0)
        form.addRow("中心", _pair_row("x", self._start_x, "y", self._start_y))
        self._start_hw = self._size_box(6.0)
        self._start_hh = self._size_box(6.0)
        form.addRow("半宽 / 半高", _pair_row("宽", self._start_hw, "高", self._start_hh))

        self._reference_button = QPushButton("以当前实测中心为参考")
        self._reference_button.setObjectName("continuousShapingReference")
        self._reference_button.setToolTip(
            "把初始矩形中心设为最近一帧实测质心；最终矩形保持不变。"
            "实测中心按会话帧载荷里的零级光斑椭圆拟合中心取值，不是全窗 argmax。"
        )
        self._reference_button.clicked.connect(self.on_use_measured_centre)
        form.addRow("", self._reference_button)

        self._centroid_label = QLabel("最近一帧实测质心：—")
        self._centroid_label.setStyleSheet("color: #888;")
        self._centroid_label.setWordWrap(True)
        form.addRow("", self._centroid_label)
        return box

    def _build_final_box(self) -> QGroupBox:
        box = QGroupBox("最终矩形（到达后进入保持阶段）")
        form = QFormLayout(box)
        self._final_x = self._pixel_box(1226.0)
        self._final_y = self._pixel_box(1105.0)
        form.addRow("中心", _pair_row("x", self._final_x, "y", self._final_y))
        self._final_hw = self._size_box(8.0)
        self._final_hh = self._size_box(5.0)
        form.addRow("半宽 / 半高", _pair_row("宽", self._final_hw, "高", self._final_hh))
        return box

    def _build_route_box(self) -> QGroupBox:
        box = QGroupBox("路径与停留")
        form = QFormLayout(box)

        self._span = QSpinBox()
        self._span.setRange(4, 1024)
        self._span.setValue(12)
        self._span.setSuffix(" px")
        self._span.setToolTip(
            "分析窗口以两个矩形中心的中点为心、半宽 = span（相机像素）。\n"
            "矩形有边跑到窗口外时，点「开始持续整形」会自动放大 span 并提示再确认。\n"
            "模型-相机一致性只在 ±12 px 内实测验证过（2026-11-28，1 px 网格 corr 0.92）；"
            "更大的 span 里分数未经验证，只当作诊断读数。"
        )
        form.addRow("分析窗口 span（半宽）", self._span)

        self._max_step_px = QDoubleSpinBox()
        self._max_step_px.setRange(0.5, 64.0)
        self._max_step_px.setDecimals(1)
        self._max_step_px.setSingleStep(0.5)
        self._max_step_px.setValue(4.0)
        self._max_step_px.setSuffix(" px")
        self._max_step_px.setToolTip("自动估算步数时，单个路径点的最大几何变化。")
        form.addRow("自动步数：单步最大变化", self._max_step_px)

        self._auto_steps = QCheckBox("自动估算步数")
        self._auto_steps.setChecked(True)
        self._auto_steps.toggled.connect(self._on_auto_steps_toggled)
        form.addRow("", self._auto_steps)

        self._steps = QSpinBox()
        self._steps.setRange(1, 200)
        self._steps.setValue(12)
        self._steps.setEnabled(False)
        self._steps.setToolTip("关闭自动估算后生效：初始矩形与最终矩形之间的路径点数。")
        form.addRow("覆盖步数", self._steps)

        self._dwell_ms = QSpinBox()
        self._dwell_ms.setRange(0, 5000)
        self._dwell_ms.setSingleStep(10)
        self._dwell_ms.setValue(200)
        self._dwell_ms.setSuffix(" ms")
        self._dwell_ms.setToolTip(
            "每次下发相位后的停留时间。核心会保留「不短于像素翻转估时」的物理下限。"
        )
        form.addRow("每步停留", self._dwell_ms)

        self._hold_interval = QDoubleSpinBox()
        self._hold_interval.setRange(0.1, 60.0)
        self._hold_interval.setDecimals(2)
        self._hold_interval.setSingleStep(0.1)
        self._hold_interval.setValue(1.0)
        self._hold_interval.setSuffix(" s")
        form.addRow("保持阶段采样间隔", self._hold_interval)

        self._max_rounds = QSpinBox()
        self._max_rounds.setRange(1, 50)
        self._max_rounds.setValue(8)
        form.addRow("每路径点最大轮次", self._max_rounds)
        return box

    def _build_threshold_box(self) -> QGroupBox:
        box = QGroupBox("达标阈值（每个路径点都要同时满足）")
        form = QFormLayout(box)

        self._max_l2 = QDoubleSpinBox()
        self._max_l2.setRange(0.0, 3.0)
        self._max_l2.setDecimals(3)
        self._max_l2.setSingleStep(0.01)
        self._max_l2.setValue(0.5)
        form.addRow("relative_l2 上限", self._max_l2)

        self._min_corr = QDoubleSpinBox()
        self._min_corr.setRange(0.0, 1.0)
        self._min_corr.setDecimals(3)
        self._min_corr.setSingleStep(0.01)
        self._min_corr.setValue(0.90)
        form.addRow("correlation 下限", self._min_corr)

        self._min_cv_field = QDoubleSpinBox()
        self._min_cv_field.setRange(0.0, 10.0)
        self._min_cv_field.setDecimals(3)
        self._min_cv_field.setSingleStep(0.01)
        self._min_cv_field.setValue(0.05)
        self._min_cv_field.setToolTip(
            "归一化实测场的变异系数下限。挡掉\"平场与目标高度相关\"的假达标："
            "平场 CV 约 6e-5，现场真实整形场 0.19–0.27，0.05 只拦平场。"
        )
        form.addRow("cv_field 下限", self._min_cv_field)

        note = QLabel(
            "阈值随会话 config 冻结进记录，跑起来不改；帧门禁未通过的帧不算达标。"
            "三条判据（relative_l2 / correlation / cv_field）必须同时满足。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #888;")
        form.addRow("", note)
        return box

    def _build_hardware_box(self) -> QGroupBox:
        box = QGroupBox("设备与算法")
        form = QFormLayout(box)

        self._exposure = QDoubleSpinBox()
        # 下限 0.01 ms：2026-11-28 复盘的实验口径是 0.05 ms，原来的 0.1 ms 下限
        # 会让页面拒绝会话实际需要的曝光。
        self._exposure.setRange(0.01, 1000.0)
        self._exposure.setDecimals(3)
        self._exposure.setValue(0.05)
        self._exposure.setSuffix(" ms")
        form.addRow("曝光", self._exposure)

        self._grid_size = QSpinBox()
        # 上限 2048：覆盖 SLM 面板宽度 1920 及更大检查点网格。
        self._grid_size.setRange(8, 2048)
        self._grid_size.setValue(1920)
        self._grid_size.setToolTip(
            "SLM 相位控制网格边长（记录值）。填了检查点时起始相位按检查点的 "
            "grid_size 对齐，实际生效尺寸见日志。"
        )
        form.addRow("SLM 控制网格边长", self._grid_size)

        self._checkpoint_edit = QLineEdit()
        self._checkpoint_edit.setObjectName("continuousShapingCheckpoint")
        self._checkpoint_edit.setPlaceholderText(
            "frozen_parameters.json 或其所在目录（必填）"
        )
        self._checkpoint_edit.setToolTip(
            "冻结物理预测模型的检查点；页 4 用它生成候选，SLM 控制网格按它的 "
            "grid_size 对齐。开始前只读校验，不占设备。\n"
            "推荐 data/debug/closed_loop_timing_20261128_cuda/promoted_0016_reg20261128："
            "它在 promoted_0016 之上写死模型-相机配准偏移 registration_shift_ccd_px "
            "= (6.6, -2.0) px。用不带偏移的检查点，模型与实测的形状相关性只有 0.35 左右。"
        )
        self._checkpoint_button = QPushButton("浏览…")
        self._checkpoint_button.setObjectName("continuousShapingBrowseCheckpoint")
        self._checkpoint_button.clicked.connect(self.on_browse_checkpoint)
        checkpoint_row = QHBoxLayout()
        checkpoint_row.setContentsMargins(0, 0, 0, 0)
        checkpoint_row.setSpacing(4)
        checkpoint_row.addWidget(self._checkpoint_edit, 1)
        checkpoint_row.addWidget(self._checkpoint_button)
        checkpoint_holder = QWidget()
        checkpoint_holder.setLayout(checkpoint_row)
        form.addRow("冻结检查点", checkpoint_holder)

        self._frame_w = QSpinBox()
        self._frame_w.setRange(64, 8192)
        self._frame_w.setValue(1280)
        self._frame_w.setSuffix(" px")
        self._frame_h = QSpinBox()
        self._frame_h.setRange(64, 8192)
        self._frame_h.setValue(1024)
        self._frame_h.setSuffix(" px")
        frame_tip = (
            "相机整帧尺寸，只用于把矩形轮廓画到缩略图上（缩略图是整帧压缩）。\n"
            "填错只会让轮廓偏移，指标仍按原始帧计算；与缩略图纵横比不一致时日志会提示。"
        )
        self._frame_w.setToolTip(frame_tip)
        self._frame_h.setToolTip(frame_tip)
        form.addRow("CCD 帧尺寸", _pair_row("宽", self._frame_w, "高", self._frame_h))

        self._soften_edge = QDoubleSpinBox()
        self._soften_edge.setRange(0.0, 10.0)
        self._soften_edge.setDecimals(1)
        self._soften_edge.setSingleStep(0.5)
        self._soften_edge.setValue(1.0)
        self._soften_edge.setSpecialValueText("0（硬边缘，契约不推荐）")
        self._soften_edge.setSuffix(" px")
        self._soften_edge.setToolTip(
            "目标矩形边缘按像素软化；契约 §2 要求默认 1 px（分析网格步长 2 px，"
            "硬边缘会把窄目标压到一个采样点上）。0 仅用于对照实验。"
        )
        form.addRow("目标边缘软化", self._soften_edge)

        self._normalize = QCheckBox("目标幅值归一（避免面积变化带来亮度跳变）")
        self._normalize.setChecked(True)
        form.addRow("", self._normalize)

        self._manual_confirm = QCheckBox("人工确认候选（关闭＝自动接受）")
        self._manual_confirm.setChecked(False)
        self._manual_confirm.setToolTip(
            "默认自动接受（candidate_policy=auto）；勾选后每轮候选等待人工确认。"
        )
        form.addRow("", self._manual_confirm)
        return box

    def _build_blocked_card(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("continuousShapingBlocked")
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(8, 6, 8, 6)
        self._blocked_label = QLabel("")
        self._blocked_label.setWordWrap(True)
        self._blocked_label.setStyleSheet(f"color: {_WARN_COLOR};")
        layout.addWidget(self._blocked_label)
        row = QHBoxLayout()
        self._retry_button = QPushButton("重试当前路径点")
        self._retry_button.setObjectName("continuousShapingRetry")
        self._retry_button.clicked.connect(self.on_retry)
        row.addWidget(self._retry_button)
        self._skip_button = QPushButton("跳过并继续（记为未达标）")
        self._skip_button.setObjectName("continuousShapingSkip")
        self._skip_button.clicked.connect(self.on_skip)
        row.addWidget(self._skip_button)
        self._abort_button = QPushButton("中止会话")
        self._abort_button.setObjectName("continuousShapingAbort")
        self._abort_button.clicked.connect(self.on_abort)
        row.addWidget(self._abort_button)
        row.addStretch(1)
        layout.addLayout(row)
        frame.setVisible(False)
        self._blocked_frame = frame
        return frame

    def _build_candidate_card(self) -> QFrame:
        """``candidate_policy="confirm"`` 时的候选确认卡。

        核心在这种模式下会停在 ``awaiting_decision`` 等 accept/reject；页面不给按钮
        就等于让会话一直等下去，所以这张卡和「未达标」卡一样常驻、默认隐藏。
        """
        frame = QFrame()
        frame.setObjectName("continuousShapingCandidate")
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(8, 6, 8, 6)
        self._candidate_label = QLabel("")
        self._candidate_label.setWordWrap(True)
        layout.addWidget(self._candidate_label)
        row = QHBoxLayout()
        self._accept_button = QPushButton("接受本轮候选")
        self._accept_button.setObjectName("continuousShapingAccept")
        self._accept_button.clicked.connect(self.on_accept_candidate)
        row.addWidget(self._accept_button)
        self._reject_button = QPushButton("拒绝（保持上一相位）")
        self._reject_button.setObjectName("continuousShapingReject")
        self._reject_button.clicked.connect(self.on_reject_candidate)
        row.addWidget(self._reject_button)
        row.addStretch(1)
        layout.addLayout(row)
        frame.setVisible(False)
        self._candidate_frame = frame
        return frame

    def _build_monitor(self) -> QVBoxLayout:
        column = QVBoxLayout()
        column.setSpacing(8)

        preview_box = QGroupBox("CCD 缩略图 · 目标矩形轮廓")
        preview_layout = QVBoxLayout(preview_box)
        self._preview = _RectPreview()
        self._preview.setObjectName("continuousShapingPreview")
        preview_layout.addWidget(self._preview, 1)
        self._frame_hint = QLabel("最近一帧：—")
        self._frame_hint.setWordWrap(True)
        self._frame_hint.setStyleSheet("color: #888;")
        preview_layout.addWidget(self._frame_hint)
        column.addWidget(preview_box, 3)

        self._progress = QProgressBar()
        self._progress.setRange(0, 1)
        self._progress.setValue(0)
        self._progress.setFormat("路径点 —")
        self._progress.setObjectName("continuousShapingProgress")
        column.addWidget(self._progress)

        column.addWidget(self._build_blocked_card())
        column.addWidget(self._build_candidate_card())

        self._table = QTableWidget(0, 7)
        self._table.setObjectName("continuousShapingRounds")
        self._table.setHorizontalHeaderLabels(
            ["阶段", "路径点", "轮次", "relative_l2", "correlation", "帧门禁", "决定"]
        )
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        column.addWidget(self._table, 2)

        trend_box = QGroupBox("指标趋势（虚线＝达标阈值）")
        trend_layout = QVBoxLayout(trend_box)
        self._trend = _MetricTrend()
        self._trend.setObjectName("continuousShapingTrend")
        trend_layout.addWidget(self._trend)
        column.addWidget(trend_box)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(500)
        self._log.setObjectName("continuousShapingLog")
        column.addWidget(self._log, 2)
        return column

    @staticmethod
    def _pixel_box(value: float) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(0.0, 4096.0)
        box.setDecimals(1)
        box.setSingleStep(1.0)
        box.setValue(value)
        return box

    @staticmethod
    def _size_box(value: float) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(0.5, 512.0)
        box.setDecimals(1)
        box.setSingleStep(0.5)
        box.setValue(value)
        box.setSuffix(" px")
        return box

    def _on_auto_steps_toggled(self, checked: bool) -> None:
        self._steps.setEnabled(not checked and not self._is_running())

    # -- 文件选择 ---------------------------------------------------------- #

    def on_browse_checkpoint(self) -> None:
        """选检查点文件（只改输入框，不读文件、不碰设备）。"""
        start = self._checkpoint_edit.text().strip() or str(Path.home())
        chosen, _ = QFileDialog.getOpenFileName(
            self, "选择冻结物理预测检查点", start, "检查点 (*.json);;所有文件 (*)"
        )
        if chosen:
            self._checkpoint_edit.setText(chosen)

    # -- 会话生命周期 ------------------------------------------------------ #

    def on_start(self) -> None:
        if self._is_running():
            return

        try:
            start = self._make_spec(
                self._start_x.value(),
                self._start_y.value(),
                self._start_hw.value(),
                self._start_hh.value(),
            )
            final = self._make_spec(
                self._final_x.value(),
                self._final_y.value(),
                self._final_hw.value(),
                self._final_hh.value(),
            )
            start.validate()
            final.validate()
        except Exception as exc:  # policy: 参数错误要在占用设备之前停下
            self._reject_start(f"矩形参数不合法：{exc}")
            return

        centre = (
            (float(start.centre_x) + float(final.centre_x)) / 2.0,
            (float(start.centre_y) + float(final.centre_y)) / 2.0,
        )
        needed = self._needed_span(start, final, centre)
        span = float(self._span.value())
        if needed > span:
            proposed = int(np.ceil(needed)) + 1
            self._span.setValue(proposed)
            self._reject_start(
                f"分析窗口 span={span:.0f} px 覆盖不到矩形边缘（至少需要 {needed:.1f} px）。"
                f"已把 span 调到 {proposed} px，请确认后再次点「开始持续整形」。"
            )
            return

        steps = None if self._auto_steps.isChecked() else int(self._steps.value())
        try:
            plan = self._make_plan(
                start,
                final,
                max_step_px=float(self._max_step_px.value()),
                steps=steps,
            )
        except Exception as exc:  # policy: 路径规划失败同样在占用设备之前停下
            self._reject_start(f"路径规划失败：{exc}")
            return
        waypoints = tuple(getattr(plan, "waypoints", ()) or ())
        if len(waypoints) < 2:
            self._reject_start("路径点不足两个：请检查初始/最终矩形与步数。")
            return

        self._grid_centre = centre
        try:
            job = self._build_job(start, final, plan, steps=steps)
        except ValueError as exc:  # policy: 检查点问题在占用设备之前停下
            self._reject_start(str(exc))
            return

        confirm_text = (
            "持续整形将独占 SLM 与 CCD，期间请勿启动其他占用同一设备的进程。\n"
            f"路径点 {len(waypoints)} 个（初始矩形 → 最终矩形），每点最多 "
            f"{self._max_rounds.value()} 轮，停留 {self._dwell_ms.value()} ms，"
            f"曝光 {self._exposure.value():.2f} ms。\n"
            f"冻结检查点 {job['checkpoint']}（网格 {job['grid_size']}×{job['grid_size']}）。\n"
            "未达标时停在该路径点等操作员决定（重试 / 跳过 / 中止）。\n"
            + (
                "已勾选人工确认候选：每轮会在卡片上等你选 接受 / 拒绝，选之前会话不会继续。\n"
                if self._manual_confirm.isChecked()
                else ""
            )
            + f"记录写入 {job['session_dir']}。"
        )
        answer = QMessageBox.question(
            self,
            "确认占用设备",
            confirm_text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            self._append_log("未确认，未占用设备。")
            return

        builder = self._session_factory or _default_session_factory
        thread = _SessionThread(builder, job, self)
        thread.signals.event.connect(self._on_event)
        thread.signals.finished.connect(self._on_finished)
        thread.signals.failed.connect(self._on_failed)
        thread.signals.log.connect(self._append_log)
        self._thread = thread
        self._prepare_run(plan, job)
        self._set_controls_running(True)
        self._append_log(
            f"冻结检查点 {job['checkpoint']}；起始相位按检查点网格 "
            f"{job['grid_size']}×{job['grid_size']} 对齐（界面值 "
            f"{job['config']['grid_size_cli']}）。"
        )
        self._append_log("已确认设备占用，持续整形开始。")
        thread.start()

    def on_pause_resume(self) -> None:
        session = self._current_session()
        if session is None:
            return
        if self._paused:
            session.request_resume()
            self._paused = False
            self._pause_button.setText("暂停")
        else:
            session.request_pause()
            self._paused = True
            self._pause_button.setText("继续")

    def on_stop(self) -> None:
        session = self._current_session()
        if session is None:
            return
        session.request_stop()
        self._state_label.setText("状态：停止中")
        # 先撤掉阻塞卡片，再把暂停钉成不可用 —— 反过来会被 _set_blocked 重新点亮。
        self._set_blocked(False, "")
        self._pause_button.setEnabled(False)
        self._append_log(
            "已请求停止：当前轮结束后停线程并关闭设备；面板保留最后一帧，不回零、不动激光。"
        )

    def on_retry(self) -> None:
        self._send_request("request_retry", "已请求重试当前路径点。")

    def on_skip(self) -> None:
        self._send_request("request_skip", "已请求跳过当前路径点（会话记录标为未达标）。")

    def on_abort(self) -> None:
        self._send_request("request_abort", "已请求中止会话。")

    def on_accept_candidate(self) -> None:
        self._send_request("request_accept", "已接受本轮候选，推进到已实测的相位。")
        self._hide_candidate()

    def on_reject_candidate(self) -> None:
        self._send_request("request_reject", "已拒绝本轮候选，保持上一已接受相位。")
        self._hide_candidate()

    def _show_candidate(self, text: str) -> None:
        self._candidate_label.setText(text)
        self._candidate_frame.setVisible(True)

    def _hide_candidate(self) -> None:
        self._candidate_frame.setVisible(False)

    def on_use_measured_centre(self) -> None:
        if self._last_centroid is None:
            self._append_log(
                "尚无实测帧：先开始一次持续整形，等首帧到达后再点「以当前实测中心为参考」。"
            )
            return
        centre_x, centre_y = self._last_centroid
        self._start_x.setValue(centre_x)
        self._start_y.setValue(centre_y)
        self._append_log(
            f"初始矩形中心已设为最近一帧实测质心 ({centre_x:.1f}, {centre_y:.1f}) px；"
            "最终矩形未改动。"
        )

    def _send_request(self, method: str, note: str) -> None:
        session = self._current_session()
        if session is None:
            return
        action = getattr(session, method, None)
        if not callable(action):
            self._append_log(f"当前会话不支持 {method}。")
            return
        action()
        self._append_log(note)
        self._set_blocked(False, "")

    def _is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def _current_session(self) -> Any | None:
        thread = self._thread
        return None if thread is None else thread.session

    # -- 构建参数 ---------------------------------------------------------- #

    def _make_spec(self, centre_x: float, centre_y: float, half_width: float, half_height: float) -> Any:
        if self._spec_factory is not None:
            return self._spec_factory(centre_x, centre_y, half_width, half_height)
        from ao_shaping.gui.slm.continuous_shaping import RectangleSpec

        return RectangleSpec(centre_x, centre_y, half_width, half_height)

    def _make_plan(self, start: Any, final: Any, *, max_step_px: float, steps: int | None) -> Any:
        if self._plan_factory is not None:
            return self._plan_factory(start, final, max_step_px=max_step_px, steps=steps)
        from ao_shaping.gui.slm.continuous_shaping import TrajectoryPlan

        return TrajectoryPlan.between(start, final, max_step_px=max_step_px, steps=steps)

    @staticmethod
    def _needed_span(
        start: Any,
        final: Any,
        centre: tuple[float, float],
    ) -> float:
        """两个矩形（含中心偏移）全部落进分析窗口所需的最小半宽。"""
        needed = 0.0
        for spec in (start, final):
            needed = max(
                needed,
                abs(float(spec.centre_x) - centre[0]) + float(spec.half_width),
                abs(float(spec.centre_y) - centre[1]) + float(spec.half_height),
            )
        return needed

    def _build_job(
        self,
        start: Any,
        final: Any,
        plan: Any,
        *,
        steps: int | None,
    ) -> dict[str, Any]:
        # ROOT_DIR 只在会话真正要落盘时才需要；放在这里导入，切页只搭控件，
        # 不会顺带拉起 pandas/loguru 那一串记录依赖。
        from ao_shaping.gui.slm.closed_loop_shaping import analysis_grid
        from ao_shaping.utils.io.file import ROOT_DIR

        # 检查点必填：填错/填漏在开设备之前就报中文错误，不等第一轮候选 FAULT。
        checkpoint_path, grid = _require_checkpoint(self._checkpoint_edit.text())
        centre_x, centre_y = self._grid_centre
        span = int(self._span.value())
        xy = analysis_grid((centre_x, centre_y), span)
        candidate_policy = "confirm" if self._manual_confirm.isChecked() else "auto"
        policy = {
            "max_relative_l2": float(self._max_l2.value()),
            "min_correlation": float(self._min_corr.value()),
            "min_cv_field": float(self._min_cv_field.value()),
            "dwell_s": float(self._dwell_ms.value()) / 1000.0,
            "max_rounds_per_waypoint": int(self._max_rounds.value()),
            "hold_interval_s": float(self._hold_interval.value()),
            "soften_edge_px": float(self._soften_edge.value()),
            "normalize_target_amplitude": bool(self._normalize.isChecked()),
        }
        config = {
            "initial": start.as_dict(),
            "final": final.as_dict(),
            "analysis_centre": [float(centre_x), float(centre_y)],
            "span": span,
            "steps": int(steps) if steps is not None else "auto",
            "max_step_px": float(self._max_step_px.value()),
            "policy": dict(policy),
            "candidate_policy": candidate_policy,
            "exposure_ms": float(self._exposure.value()),
            "grid_size": grid,
            "grid_size_cli": int(self._grid_size.value()),
            "checkpoint": str(checkpoint_path),
            "soften_edge_px": float(self._soften_edge.value()),
            "normalize_target_amplitude": bool(self._normalize.isChecked()),
        }
        stamp = datetime.now()
        session_dir = (
            ROOT_DIR
            / "data"
            / "debug"
            / f"continuous_shaping_{stamp:%Y%m%d}"
            / f"session_{stamp:%Y%m%d_%H%M%S}"
        )
        return {
            "xy": xy,
            "plan": plan,
            "policy": policy,
            "config": config,
            "start_phase": np.zeros((grid, grid), dtype=np.float64),
            "exposure_ms": float(self._exposure.value()),
            "grid_size": grid,
            "checkpoint": str(checkpoint_path),
            "candidate_policy": candidate_policy,
            "session_dir": str(session_dir),
        }

    def _reject_start(self, message: str) -> None:
        self._append_log(f"未开始（未占用设备）：{message}")
        QMessageBox.warning(self, "无法开始持续整形", message)

    # -- 事件渲染 ---------------------------------------------------------- #

    def _on_event(self, event: Any) -> None:
        kind = str(getattr(event, "kind", "") or "")
        payload = getattr(event, "payload", None)
        data = _payload_map(payload)

        if kind == "session_started":
            directory = data.get("session_dir") or payload
            self._state_label.setText("状态：运行中")
            self._append_log(f"会话开始，记录目录：{directory}")
        elif kind == "stage":
            self._apply_stage(payload, data)
        elif kind == "waypoint_started":
            self._apply_waypoint_started(data)
        elif kind == "round":
            self._append_round(data)
        elif kind == "frame":
            self._apply_frame(data)
        elif kind == "waypoint_accepted":
            self._set_blocked(False, "")
            self._append_log(self._describe_waypoint("达标接受", data))
        elif kind == "waypoint_blocked":
            self._apply_blocked(data)
        elif kind == "waypoint_skipped":
            self._set_blocked(False, "")
            self._append_log(self._describe_waypoint("已跳过（记为未达标）", data))
        elif kind == "hold_sample":
            self._apply_hold_sample(data)
        elif kind == "hold_correcting":
            # 载荷只有 index / correction / degradation / rounds —— 没有 metrics。
            degradation = _float_or_none(data.get("degradation"))
            rounds = data.get("rounds")
            detail = "" if degradation is None else f"relative_l2 相对基准恶化 {degradation:.4f}，"
            self._append_log(
                f"保持纠正：{detail}启动短闭环纠正（轮次 ≤ "
                f"{rounds if rounds is not None else 3}）。"
            )
        elif kind == "slm_state":
            self._apply_slm_state(data)
        elif kind == "paused":
            self._paused = True
            self._pause_button.setText("继续")
            self._state_label.setText("状态：已暂停")
            self._append_log("已暂停：保持当前相位，不再下发新帧。")
        elif kind == "resumed":
            self._paused = False
            self._pause_button.setText("暂停")
            self._state_label.setText("状态：运行中")
            self._append_log("已恢复：从同一路径点同一轮继续。")
        elif kind == "fault":
            self._state_label.setText("状态：故障")
            self._append_log(f"会话故障：{data.get('reason') or payload}")
        elif kind == "finished":
            pass  # 终态由线程的 finished 信号统一收尾
        elif kind == "log":
            message = data.get("message")
            self._append_log(str(message if message is not None else payload))
            if data.get("loop_state") == "awaiting_decision":
                self._show_candidate(
                    f"{message or '候选待确认'}。请在卡片上选择接受或拒绝；"
                    "会话会一直停在这里等决定。"
                )

    def _apply_stage(self, payload: Any, data: Mapping[str, Any]) -> None:
        key = _stage_key(data.get("stage") if data else payload)
        if key is None:
            self._append_log(f"阶段事件：{payload}")
            return
        self._stage = key
        self._stage_label.setText(f"阶段：{_STAGE_TEXT[key]}")
        total = data.get("waypoint_total")
        if isinstance(total, int) and not isinstance(total, bool) and total > 0:
            # 核心自报的路径点总数比页面本地估算更权威（重试/跳过不影响它）。
            self._waypoint_total = total
            self._progress.setRange(0, max(1, total - 1))
        if key == "initial":
            self._set_overlay(self._rect_of(self._start_x, self._start_y, self._start_hw, self._start_hh))
        elif key == "hold":
            self._set_overlay(self._rect_of(self._final_x, self._final_y, self._final_hw, self._final_hh))
        self._append_log(f"进入阶段：{_STAGE_TEXT[key]}")

    def _apply_waypoint_started(self, data: Mapping[str, Any]) -> None:
        index = _index_of(data)
        rect = _rect_tuple(
            data.get("spec")
            or data.get("rectangle")
            or data.get("waypoint")
            or data.get("target")
        )
        if rect is not None:
            self._set_overlay(rect)
        if index is None:
            self._append_log("路径点开始（载荷未带序号）。")
            return
        total = max(0, self._waypoint_total - 1)
        self._progress.setValue(min(index, total))
        self._waypoint_label.setText(f"路径点：{index} / {total}")
        detail = ""
        if rect is not None:
            detail = (
                f"：矩形中心 ({rect[0]:.1f}, {rect[1]:.1f})，"
                f"半宽 {rect[2]:.1f} px，半高 {rect[3]:.1f} px"
            )
        self._append_log(f"路径点 {index} 开始{detail}。")

    def _apply_frame(self, data: Mapping[str, Any]) -> None:
        thumbnail = data.get("thumbnail")
        if thumbnail is not None:
            window = data.get("thumbnail_window")
            if isinstance(window, (list, tuple)) and len(window) == 4:
                self._preview.set_window(tuple(float(v) for v in window))  # type: ignore[arg-type]
            if not self._preview.set_frame(thumbnail):
                self._append_log("收到缩略图但无法解码，预览保持上一帧。")
            else:
                self._check_thumbnail_aspect(thumbnail)
        metrics = _payload_map(data.get("metrics"))
        centroid = self._centroid_of(data, metrics)
        if centroid is not None:
            self._last_centroid = centroid
            self._centroid_label.setText(
                f"最近一帧实测质心：({centroid[0]:.1f}, {centroid[1]:.1f}) px"
            )
        parts: list[str] = []
        exposure = data.get("exposure_ms")
        if exposure is not None:
            parts.append(f"曝光 {_fmt(exposure, 2)} ms")
        gate_ok = data.get("gate_ok")
        gate_text = data.get("gate_text")
        if gate_text:
            parts.append(f"帧门禁 {gate_text}")
        elif gate_ok is not None:
            parts.append("帧门禁 通过" if gate_ok else "帧门禁 未通过")
        if metrics:
            parts.append(
                f"relative_l2 {_fmt(metrics.get('relative_l2'))}，"
                f"correlation {_fmt(metrics.get('correlation'))}"
            )
        if parts:
            self._frame_hint.setText("最近一帧：" + " · ".join(parts))

    def _check_thumbnail_aspect(self, thumbnail: Any) -> None:
        """缩略图与设定的 CCD 帧尺寸纵横比不符时提示一次（只影响轮廓位置）。"""
        if self._aspect_warned:
            return
        shape = np.shape(thumbnail)
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            return
        frame_w = float(self._frame_w.value())
        frame_h = float(self._frame_h.value())
        if frame_w <= 0.0 or frame_h <= 0.0:
            return
        thumb_ratio = float(shape[1]) / float(shape[0])
        frame_ratio = frame_w / frame_h
        if abs(thumb_ratio - frame_ratio) > 0.02 * frame_ratio:
            self._aspect_warned = True
            self._append_log(
                f"缩略图纵横比 {thumb_ratio:.3f} 与设定的 CCD 帧尺寸 "
                f"{frame_w:.0f}×{frame_h:.0f}（{frame_ratio:.3f}）不一致：矩形轮廓会偏移；"
                "指标不受影响，请核对「CCD 帧尺寸」。"
            )

    def _apply_hold_sample(self, data: Mapping[str, Any]) -> None:
        self._hold_samples += 1
        metrics = _payload_map(data.get("metrics"))
        relative_l2 = _float_or_none(metrics.get("relative_l2", data.get("relative_l2")))
        correlation = _float_or_none(metrics.get("correlation", data.get("correlation")))
        self._hold_label.setText(f"保持采样：{self._hold_samples}")
        self._trend.add_sample(relative_l2, correlation)
        thumbnail = data.get("thumbnail")
        hint = ""
        if thumbnail is not None and self._preview.set_frame(thumbnail):
            self._check_thumbnail_aspect(thumbnail)
            hint = f"（第 {self._hold_samples} 次采样）"
            self._frame_hint.setText(
                f"最近一帧：保持采样 #{self._hold_samples} · relative_l2 {_fmt(relative_l2)} · "
                f"correlation {_fmt(correlation)}"
            )
        degradation = _float_or_none(data.get("degradation"))
        extra = "" if degradation is None else f"，相对基准 +{degradation:.4f}"
        self._append_log(
            f"保持采样 #{self._hold_samples}{hint}：relative_l2 {_fmt(relative_l2)}，"
            f"correlation {_fmt(correlation)}{extra}。"
        )

    def _apply_blocked(self, data: Mapping[str, Any]) -> None:
        index = _index_of(data)
        reason = (
            data.get("reason")
            or data.get("gate_text")
            or "在最大轮次内未达到 relative_l2 / correlation / cv_field 阈值"
        )
        where = "当前路径点" if index is None else f"路径点 {index}"
        text = f"{where} 未达标：{reason}。请选择 重试 / 跳过 / 中止。"
        self._set_blocked(True, text)
        self._append_log(text)

    def _apply_slm_state(self, data: Mapping[str, Any]) -> None:
        status = str(data.get("status") or "—")
        temperatures = data.get("temperature_c")
        if isinstance(temperatures, (list, tuple)):
            temp_text = " / ".join(_fmt(value, 1) for value in temperatures) + " °C"
        else:
            temp_text = f"{_fmt(temperatures, 1)} °C" if temperatures is not None else "未读取"
        error = data.get("error")
        stamp = data.get("utc") or data.get("read_utc")
        self._temp_label.setText(f"SLM 状态：{status} · 温度 {temp_text}")
        # unavailable = 离线 mock 或未接状态读数，不是故障；closed/error 才是核心判
        # FAULT 的那两档，用红色提醒操作员先看日志。
        if status == "ok":
            color = _OK_COLOR
        elif status == "unavailable":
            color = "#888"
        else:
            color = _ERROR_COLOR
        self._temp_label.setStyleSheet(f"color: {color};")
        detail = f"SLM 状态：{status}，温度 {temp_text}"
        if stamp:
            detail += f"，读取于 {stamp}"
        if error:
            detail += f"，异常：{error}"
        self._append_log(detail + "。")
        if status not in ("ok", "unavailable", "—"):
            self._append_log(
                "状态读取异常：核心会把会话判为 FAULT 并停止；页面不设绝对温度上限。"
            )

    def _append_round(self, data: Mapping[str, Any]) -> None:
        stage = _stage_key(data.get("stage")) or self._stage
        index = _index_of(data)
        round_index = _round_of(data)
        metrics = _payload_map(data.get("metrics"))
        relative_l2 = _float_or_none(metrics.get("relative_l2", data.get("relative_l2")))
        correlation = _float_or_none(metrics.get("correlation", data.get("correlation")))
        gate_ok = data.get("gate_ok")
        gate_text = data.get("gate_text")
        if gate_text:
            gate = str(gate_text)
        elif gate_ok is None:
            gate = "—"
        else:
            gate = "通过" if gate_ok else "未通过"
        decision = data.get("decision")

        values = [
            _STAGE_TEXT.get(stage, "—") if stage else "—",
            "—" if index is None else str(index),
            "—" if round_index is None else str(round_index),
            _fmt(relative_l2),
            _fmt(correlation),
            gate,
            "—" if decision is None else str(decision),
        ]
        row = self._table.rowCount()
        if row >= _MAX_TABLE_ROWS:
            self._table.removeRow(0)
            row = self._table.rowCount()
        self._table.insertRow(row)
        failed = gate_ok is False or str(decision) == "gate_fail"
        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            if failed:
                item.setForeground(QColor(_ERROR_COLOR))
            self._table.setItem(row, column, item)
        self._table.scrollToBottom()
        self._trend.add_sample(relative_l2, correlation)
        # 核心在候选决定之后才发 round，所以轮次一到就说明卡片的等待已经结束。
        self._hide_candidate()

    def _describe_waypoint(self, action: str, data: Mapping[str, Any]) -> str:
        index = _index_of(data)
        metrics = _payload_map(data.get("metrics"))
        where = "当前路径点" if index is None else f"路径点 {index}"
        rounds = data.get("rounds")
        tail = "" if rounds is None else f"，轮次 {rounds}"
        return (
            f"{where} {action}：relative_l2 {_fmt(metrics.get('relative_l2', data.get('relative_l2')))}，"
            f"correlation {_fmt(metrics.get('correlation', data.get('correlation')))}{tail}。"
        )

    @staticmethod
    def _centroid_of(
        data: Mapping[str, Any], metrics: Mapping[str, Any]
    ) -> tuple[float, float] | None:
        for source in (metrics, data):
            x = _float_or_none(source.get("centroid_x"))
            y = _float_or_none(source.get("centroid_y"))
            if x is not None and y is not None:
                return (x, y)
            pair = source.get("centroid")
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                x = _float_or_none(pair[0])
                y = _float_or_none(pair[1])
                if x is not None and y is not None:
                    return (x, y)
        return None

    def _on_finished(self, summary: Any) -> None:
        state = str(getattr(summary, "state", "") or "")
        reason = str(getattr(summary, "reason", "") or "")
        directory = str(getattr(summary, "session_dir", "") or "")
        hold_samples = getattr(summary, "hold_samples", self._hold_samples)
        waypoints = getattr(summary, "waypoints", None) or ()
        state_text = _SUMMARY_TEXT.get(state, state or "已完成")
        self._state_label.setText(f"状态：{state_text}")
        self._set_controls_running(False)
        self._append_log(
            f"会话结束：{state_text}" + (f"（{reason}）" if reason else "")
            + f"。路径点 {len(tuple(waypoints))} 个，保持采样 {hold_samples} 次。"
        )
        if directory:
            self._append_log(f"记录目录：{directory}")
        self._finish_thread()
        if state == "fault" and not self._closing:
            QMessageBox.warning(
                self,
                "持续整形故障",
                reason or "会话发生故障并已停止；设备已由会话线程关闭。",
            )

    def _on_failed(self, message: str) -> None:
        self._state_label.setText("状态：故障")
        self._set_controls_running(False)
        self._append_log(f"会话异常（设备由线程收尾关闭）：{message}")
        self._finish_thread()
        if not self._closing:
            QMessageBox.warning(self, "持续整形异常", message)

    def _finish_thread(self) -> None:
        thread = self._thread
        if thread is None:
            return
        # 终态信号在 run() 末尾发出，但排队送到主线程时 run 可能还没返回；
        # 先有界等它退出，避免 deleteLater 碰到仍在运行的 QThread。
        thread.wait(_CLOSE_WAIT_MS)
        self._thread = None
        thread.deleteLater()

    # -- 控件状态 ---------------------------------------------------------- #

    def _prepare_run(self, plan: Any, job: Mapping[str, Any]) -> None:
        waypoints = tuple(getattr(plan, "waypoints", ()) or ())
        self._waypoint_total = len(waypoints)
        total = max(0, len(waypoints) - 1)
        self._progress.setRange(0, max(1, total))
        self._progress.setValue(0)
        self._progress.setFormat("路径点 %v / %m")
        self._waypoint_label.setText(f"路径点：0 / {total}")
        self._stage_label.setText("阶段：初始矩形")
        self._stage = "initial"
        self._hold_samples = 0
        self._hold_label.setText("保持采样：0")
        self._last_centroid = None
        self._aspect_warned = False
        self._centroid_label.setText("最近一帧实测质心：—")
        self._frame_hint.setText("最近一帧：—")
        self._temp_label.setText("SLM 状态：等待首读")
        self._temp_label.setStyleSheet("color: #888;")
        self._table.setRowCount(0)
        self._trend.clear()
        self._trend.set_thresholds(float(self._max_l2.value()), float(self._min_corr.value()))
        self._preview.clear()
        self._preview.set_window(self._window_bounds())
        self._set_overlay(self._rect_of(self._start_x, self._start_y, self._start_hw, self._start_hh))
        self._hide_candidate()
        self._set_blocked(False, "")
        self._paused = False
        self._state_label.setText("状态：启动中")
        self._append_log(
            f"会话目录已锁定：{job.get('session_dir', '—')}；"
            f"分析窗口 span {self._span.value()} px，"
            f"阈值 relative_l2 ≤ {self._max_l2.value():.3f}、"
            f"correlation ≥ {self._min_corr.value():.3f}、"
            f"cv_field ≥ {self._min_cv_field.value():.3f}。"
        )

    def _window_bounds(self) -> tuple[float, float, float, float]:
        """缩略图覆盖的相机像素范围：整帧（见 :class:`_RectPreview`）。"""
        return (
            0.0,
            0.0,
            float(self._frame_w.value()),
            float(self._frame_h.value()),
        )

    @staticmethod
    def _rect_of(
        x: QDoubleSpinBox, y: QDoubleSpinBox, half_width: QDoubleSpinBox, half_height: QDoubleSpinBox
    ) -> tuple[float, float, float, float]:
        return (x.value(), y.value(), half_width.value(), half_height.value())

    def _set_overlay(self, rect: tuple[float, float, float, float] | None) -> None:
        self._preview.set_target(rect)

    def _set_blocked(self, blocked: bool, text: str) -> None:
        self._blocked = blocked
        self._blocked_frame.setVisible(blocked)
        if blocked:
            self._blocked_label.setText(text)
            # 「未达标」与「候选待确认」是两种互斥的等待，不能同时挂着。
            self._candidate_frame.setVisible(False)
        running = self._is_running()
        for button in (self._retry_button, self._skip_button, self._abort_button):
            button.setEnabled(blocked and running)
        self._pause_button.setEnabled(running and not blocked)
        self._stop_button.setEnabled(running)

    def _set_controls_running(self, running: bool) -> None:
        self._start_button.setEnabled(not running)
        self._pause_button.setEnabled(running)
        self._stop_button.setEnabled(running)
        for widget in self._input_widgets:
            widget.setEnabled(not running)
        for button in (self._accept_button, self._reject_button):
            button.setEnabled(running)
        if not running:
            self._paused = False
            self._pause_button.setText("暂停")
            self._hide_candidate()
            self._set_blocked(False, "")
        self._steps.setEnabled(not running and not self._auto_steps.isChecked())
        self._steps.setEnabled(not running and not self._auto_steps.isChecked())

    def _append_log(self, text: str) -> None:
        self._log.appendPlainText(text)

    def closeEvent(self, event: Any) -> None:  # Qt 命名
        self._closing = True
        thread = self._thread
        if thread is not None and thread.isRunning():
            session = thread.session
            if session is not None:
                try:
                    session.request_stop()
                except Exception:  # policy: 关窗的停止请求失败不阻塞关窗
                    self._append_log("关闭时请求停止失败，仍等待线程自行收尾。")
            self._append_log("窗口关闭：已请求停止，等待会话线程收尾并关闭设备…")
            if not thread.wait(_CLOSE_WAIT_MS):
                self._append_log(
                    "会话线程在等待上限内未退出；它会在自身收尾时关闭设备，"
                    "面板保留最后一帧。"
                )
        super().closeEvent(event)


def _pair_row(label_left: str, left: QWidget, label_right: str, right: QWidget) -> QWidget:
    """一行并排两个带小标签的输入框（x / y、宽 / 高）。"""
    holder = QWidget()
    row = QHBoxLayout(holder)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)
    row.addWidget(QLabel(label_left))
    row.addWidget(left, 1)
    row.addWidget(QLabel(label_right))
    row.addWidget(right, 1)
    return holder
