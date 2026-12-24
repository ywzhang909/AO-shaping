"""光束质量趋势折线图 (主视图): 峰值/均值/饱和 + 中心位置 + 椭圆/光斑尺度。

数据来自 :class:`TrendBuffer`; 本部件只负责画, 不负责记录 —— 记录与暂停状态
由缓冲自己持有, 因此暂停时曲线保持在屏幕上不再增长。

刷新节流由调用方负责 (主窗口 ~5 Hz 调 :meth:`update_buffer` + :meth:`refresh`),
这样 30 fps 的采样不会变成 30 次/秒的重绘。

「查看内容」下拉互斥显示四块子图 (中心位置子图恒显):
1. 亮度: 峰值/均值 (左轴, 灰度) + 平均后饱和占比与单帧饱和峰值 (右轴, 比例);
2. 椭圆两轴长度: semi_major / semi_minor (半高包围椭圆半轴, 非 D4σ);
3. 椭圆形状: 方位角 (瞬时值, 跨 ±90° 不做均值) 与椭圆度 semi_minor/semi_major;
4. 光斑尺度: 按所选口径派生; 椭圆口径为半轴, 高斯口径为拟合 σ 的线性换算。
   旧键 fwhm / e2 的公式与数值保持不变, 标签已明确其全宽/半宽口径。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from loguru import logger
from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import QMargins, QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.ccd.beam_quality.analyzer import FWHM_TO_SIGMA
from ao_shaping.gui.ccd.beam_quality.trend_buffer import (
    TrendBuffer,
    TrendSample,
    prepend_csv_notes,
)
from ao_shaping.utils.io import paths

# (标签, 时间窗秒数); None = 全部 (运行时改写成"全部 (N 条 · 覆盖 …)")
WINDOWS: tuple[tuple[str, float | None], ...] = (
    ("30 s", 30.0),
    ("2 min", 120.0),
    ("10 min", 600.0),
    ("全部", None),
)

#: 状态栏提示 (导出成功/失败、暂停) 保留多久, 不让 5 Hz 重绘立刻把它覆盖掉
NOTICE_HOLD_S = 8.0

#: 状态栏里路径最多显示多少个字符, 更长就只留尾部; 完整路径放 tooltip
STATUS_PATH_CHARS = 34


def short_path(path: str | Path, max_chars: int = STATUS_PATH_CHARS) -> str:
    """把长路径压成"…/文件名"式的短摘要 (完整路径由调用方放进 tooltip)。"""
    text = str(path)
    if len(text) <= max_chars:
        return text
    return "…" + text[-(max_chars - 1) :]


def span_text(seconds: float) -> str:
    """把秒数写成紧凑的覆盖时长 (s / min / h)。"""
    value = max(float(seconds), 0.0)
    if value < 60.0:
        return f"{value:.1f} s"
    if value < 3600.0:
        return f"{value / 60.0:.1f} min"
    return f"{value / 3600.0:.1f} h"


#: 「查看内容」下拉: (键, 标签); 互斥显示对应子图, 中心位置子图恒显
VIEW_CONTENT_BRIGHTNESS = "brightness"
VIEW_CONTENT_ELLIPSE = "ellipse"
VIEW_CONTENT_ELLIPSE_SHAPE = "ellipse_shape"
VIEW_CONTENT_RADIUS = "radius"
VIEW_CONTENT_ITEMS: tuple[tuple[str, str], ...] = (
    (VIEW_CONTENT_BRIGHTNESS, "亮度 (max/mean/饱和)"),
    (VIEW_CONTENT_ELLIPSE, "椭圆两轴长度"),
    (VIEW_CONTENT_ELLIPSE_SHAPE, "椭圆方位角/椭圆度"),
    (VIEW_CONTENT_RADIUS, "光斑尺度 (半轴/全宽口径)"),
)

#: 光斑尺度口径: (键, 标签, 取值函数)。椭圆口径基于半轴, 高斯口径基于拟合 σ:
#: - 强度 FWHM 全宽 = 2.3548σ, 半高半宽 = 1.1774σ;
#: - 强度 1/e² 半宽 = 2σ, 1/e² 全宽 = 4σ。
#: 旧键 ``fwhm`` / ``e2`` 的公式与数值冻结不变, 仅标签写明实际口径。
RADIUS_METHODS: tuple[tuple[str, str, Callable[[TrendSample], float]], ...] = (
    (
        "equiv",
        "半高椭圆等效半径 √(a·b)",
        lambda s: math.sqrt(s.semi_major * s.semi_minor),
    ),
    (
        "mean_axis",
        "半高椭圆半轴均值 (a+b)/2",
        lambda s: 0.5 * (s.semi_major + s.semi_minor),
    ),
    (
        "fwhm",
        "高斯全宽均值 (2.3548σ)",
        lambda s: FWHM_TO_SIGMA * 0.5 * (s.sigma_x + s.sigma_y),
    ),
    (
        "e2",
        "高斯 1/e² 半宽均值 (2σ)",
        lambda s: 0.5 * (2.0 * s.sigma_x + 2.0 * s.sigma_y),
    ),
    (
        "fwhm_half",
        "高斯半高半宽均值 (1.1774σ)",
        lambda s: (FWHM_TO_SIGMA / 2.0) * 0.5 * (s.sigma_x + s.sigma_y),
    ),
    (
        "e2_full",
        "高斯 1/e² 全宽均值 (4σ)",
        lambda s: 0.5 * (4.0 * s.sigma_x + 4.0 * s.sigma_y),
    ),
)

#: 坐标轴上下留白: max(跨度 * AXIS_PAD_RATIO, AXIS_PAD_MIN 单位)
AXIS_PAD_RATIO = 0.1
AXIS_PAD_MIN = 1.0
#: 饱和占比轴: 上限留 30% 余量, 下限不低于 0.005 (避免全 0 时轴退化)
SAT_AXIS_OVERSHOOT = 1.3
SAT_AXIS_MIN_RANGE = 0.005

_MAX_COLOR = QColor(80, 170, 255)
_MEAN_COLOR = QColor(120, 225, 150)
_SAT_COLOR = QColor(255, 166, 90)
_CX_COLOR = QColor(200, 140, 255)
_CY_COLOR = QColor(100, 210, 235)
_MAJOR_COLOR = QColor(255, 130, 110)
_MINOR_COLOR = QColor(140, 255, 170)
_RADIUS_COLOR = QColor(255, 215, 90)


class TrendWidget(QWidget):
    """光束质量随时间变化的折线图 (峰值/均值/饱和 + 中心 + 椭圆半轴)。"""

    def __init__(
        self, buffer: TrendBuffer | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._buffer = buffer if buffer is not None else TrendBuffer()
        self._records: list[TrendSample] = []
        self._window: float | None = WINDOWS[0][1]
        #: 可注入的"清空前确认"入口 (测试用它避免弹真对话框)
        self._confirm_clear = self._ask_clear_confirmation
        #: 限时提示 (导出结果 / 暂停说明); 到期后状态栏回到常规采样摘要
        self._notice: str = ""
        self._notice_until: float = 0.0
        self.setAccessibleName("光束质量趋势")

        # --- 序列 (主图) ---
        self._max_series = QLineSeries()
        self._max_series.setName("max (峰值)")
        pen = QPen(_MAX_COLOR)
        pen.setWidthF(2.2)
        self._max_series.setPen(pen)

        self._mean_series = QLineSeries()
        self._mean_series.setName("mean (均值)")
        pen = QPen(_MEAN_COLOR)
        pen.setWidthF(1.2)
        self._mean_series.setPen(pen)

        self._sat_series = QLineSeries()
        self._sat_series.setName("平均后饱和占比")
        pen = QPen(_SAT_COLOR)
        pen.setWidthF(1.2)
        pen.setStyle(Qt.PenStyle.DashLine)
        self._sat_series.setPen(pen)

        self._sat_max_series = QLineSeries()
        self._sat_max_series.setName("单帧饱和峰值 sat_max")
        pen = QPen(QColor(255, 90, 70))
        pen.setWidthF(1.4)
        self._sat_max_series.setPen(pen)

        # --- 序列 (新增子图) ---
        self._cx_series = self._make_series("cx (x 中心)", _CX_COLOR, width=1.2)
        self._cy_series = self._make_series("cy (y 中心)", _CY_COLOR, width=1.2)
        self._major_series = self._make_series("长半轴", _MAJOR_COLOR, width=1.4)
        self._minor_series = self._make_series("短半轴", _MINOR_COLOR, width=1.4)
        self._angle_series = self._make_series("方位角 (瞬时)", _MAJOR_COLOR, width=1.4)
        self._ellipticity_series = self._make_series(
            "椭圆度 b/a", _MINOR_COLOR, width=1.4
        )
        self._radius_series = self._make_series("光斑尺度", _RADIUS_COLOR, width=1.6)

        self._axis_x = QValueAxis()
        self._axis_x.setTitleText("时间 (s)")
        self._axis_x.setLabelFormat("%.1f")
        self._axis_y = QValueAxis()
        self._axis_y.setTitleText("灰度")
        self._axis_y.setLabelFormat("%.0f")
        self._axis_sat = QValueAxis()
        self._axis_sat.setTitleText("饱和占比")
        self._axis_sat.setLabelFormat("%.2f")
        self._axis_sat.setRange(0.0, 1.0)

        self._chart = QChart()
        for series in (
            self._max_series,
            self._mean_series,
            self._sat_series,
            self._sat_max_series,
        ):
            self._chart.addSeries(series)
        self._chart.addAxis(self._axis_x, Qt.AlignmentFlag.AlignBottom)
        self._chart.addAxis(self._axis_y, Qt.AlignmentFlag.AlignLeft)
        self._chart.addAxis(self._axis_sat, Qt.AlignmentFlag.AlignRight)
        for series in (self._max_series, self._mean_series):
            series.attachAxis(self._axis_x)
            series.attachAxis(self._axis_y)
        for series in (self._sat_series, self._sat_max_series):
            series.attachAxis(self._axis_x)
            series.attachAxis(self._axis_sat)
        self._chart.setTitle("光束峰值趋势")
        self._chart.legend().setVisible(True)
        self._chart.setMargins(QMargins(2, 2, 2, 2))
        self._chart.setAnimationOptions(QChart.AnimationOption.NoAnimation)

        self._view = QChartView(self._chart)
        self._view.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # --- 新增子图: 中心位置 / 椭圆长短半轴 ---
        (
            self._center_view,
            self._center_axis_x,
            self._center_axis_y,
        ) = self._make_panel(
            "光束中心位置趋势", "中心 (px)", [self._cx_series, self._cy_series]
        )
        self._center_view.setMinimumHeight(110)

        (
            self._ellipse_view,
            self._ellipse_axis_x,
            self._ellipse_axis_y,
        ) = self._make_panel(
            "椭圆长短半轴趋势", "半轴 (px)", [self._major_series, self._minor_series]
        )
        self._ellipse_view.setMinimumHeight(110)

        (
            self._shape_view,
            self._shape_axis_x,
            self._shape_axis_y,
        ) = self._make_panel(
            "半高椭圆方位角 (瞬时)", "方位角 (°)", [self._angle_series]
        )
        self._shape_axis_y_right = QValueAxis()
        self._shape_axis_y_right.setTitleText("椭圆度 b/a")
        self._shape_axis_y_right.setLabelFormat("%.2f")
        self._shape_axis_y_right.setRange(0.0, 1.0)
        self._shape_view.chart().addAxis(
            self._shape_axis_y_right, Qt.AlignmentFlag.AlignRight
        )
        self._shape_view.chart().addSeries(self._ellipticity_series)
        self._ellipticity_series.attachAxis(self._shape_axis_x)
        self._ellipticity_series.attachAxis(self._shape_axis_y_right)
        self._shape_view.setMinimumHeight(110)

        (
            self._radius_view,
            self._radius_axis_x,
            self._radius_axis_y,
        ) = self._make_panel(
            "光斑尺度趋势", "尺度 (px，口径见下拉)", [self._radius_series]
        )
        self._radius_view.setMinimumHeight(110)

        # --- 控件 ---
        self._window_combo = QComboBox()
        for label, seconds in WINDOWS:
            self._window_combo.addItem(label, seconds)
        self._window_combo.setCurrentIndex(0)
        self._window_combo.setToolTip(
            "曲线显示的时间窗; “全部”会标出当前环形缓冲的样本数与覆盖时长"
        )
        self._window_combo.setAccessibleName("趋势时间窗")

        # 「查看内容」: 互斥显示亮度 / 椭圆 / 椭圆形状 / 光斑尺度子图
        self._view_combo = QComboBox()
        for _key, label in VIEW_CONTENT_ITEMS:
            self._view_combo.addItem(label)
        self._view_combo.setCurrentIndex(0)
        self._view_combo.setToolTip(
            "切换右侧趋势图显示的内容: 亮度统计 / 椭圆两轴长度 / "
            "方位角与椭圆度 / 光斑尺度; 中心位置子图始终显示"
        )
        self._view_combo.setAccessibleName("趋势查看内容")

        # 「光斑尺度」口径: 旧键 fwhm / e2 公式冻结, 仅标签明确全宽/半宽
        self._radius_method_combo = QComboBox()
        for key, label, _fn in RADIUS_METHODS:
            self._radius_method_combo.addItem(label, key)
        self._radius_method_combo.setCurrentIndex(0)
        self._radius_method_combo.setToolTip(
            "光斑尺度口径: 半高椭圆等效/平均半轴; 高斯全宽 2.3548σ、"
            "半高半宽 1.1774σ、1/e² 半宽 2σ、1/e² 全宽 4σ (单位 px); "
            "旧口径 fwhm/e2 的公式与数值保持不变"
        )
        self._radius_method_combo.setAccessibleName("光斑尺度口径")

        self._pause_btn = QPushButton("暂停记录")
        self._pause_btn.setCheckable(True)
        self._pause_btn.setToolTip("暂停后图表保留历史, 但不再记录新采样 (采集继续)")
        self._pause_btn.setAccessibleName("暂停或继续趋势记录")

        self._clear_btn = QPushButton("清空")
        self._clear_btn.setToolTip("清空趋势缓冲; 有样本时会先确认, 空缓冲直接忽略")
        self._clear_btn.setAccessibleName("清空趋势记录")

        self._export_btn = QPushButton("导出 CSV")
        self._export_btn.setToolTip("把缓冲里的全部采样导出为 CSV (与当前时间窗无关)")
        self._export_btn.setAccessibleName("导出趋势 CSV")

        self._status = QLabel("暂无数据")
        self._status.setWordWrap(True)
        self._status.setAccessibleName("趋势状态")

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(QLabel("时间窗"))
        controls.addWidget(self._window_combo)
        controls.addWidget(QLabel("查看内容"))
        controls.addWidget(self._view_combo)
        controls.addWidget(QLabel("尺度口径"))
        controls.addWidget(self._radius_method_combo)
        controls.addWidget(self._pause_btn)
        controls.addWidget(self._clear_btn)
        controls.addWidget(self._export_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addLayout(controls)
        layout.addWidget(self._view, 3)
        layout.addWidget(self._center_view, 2)
        layout.addWidget(self._ellipse_view, 2)
        layout.addWidget(self._shape_view, 2)
        layout.addWidget(self._radius_view, 2)
        layout.addWidget(self._status, 0)

        self._window_combo.currentIndexChanged.connect(self._on_window_changed)
        self._view_combo.currentIndexChanged.connect(self._on_view_changed)
        self._radius_method_combo.currentIndexChanged.connect(lambda *_: self.refresh())
        self._pause_btn.toggled.connect(self._on_pause_toggled)
        self._clear_btn.clicked.connect(lambda: self.clear())
        self._export_btn.clicked.connect(lambda: self.export_csv())

        self.refresh()

    # ---------------------------------------------------------------- 构建
    def _make_series(
        self, name: str, color: QColor, *, width: float = 1.2
    ) -> QLineSeries:
        series = QLineSeries()
        series.setName(name)
        pen = QPen(color)
        pen.setWidthF(width)
        series.setPen(pen)
        return series

    def _make_panel(
        self, title: str, y_title: str, series_list: list[QLineSeries]
    ) -> tuple[QChartView, QValueAxis, QValueAxis]:
        """建一个单 y 轴子图 (x = 时间, y = y_title), 返回 (view, axis_x, axis_y)。"""
        chart = QChart()
        for series in series_list:
            chart.addSeries(series)
        axis_x = QValueAxis()
        axis_x.setTitleText("时间 (s)")
        axis_x.setLabelFormat("%.1f")
        axis_y = QValueAxis()
        axis_y.setTitleText(y_title)
        axis_y.setLabelFormat("%.1f")
        chart.addAxis(axis_x, Qt.AlignmentFlag.AlignBottom)
        chart.addAxis(axis_y, Qt.AlignmentFlag.AlignLeft)
        for series in series_list:
            series.attachAxis(axis_x)
            series.attachAxis(axis_y)
        chart.setTitle(title)
        chart.legend().setVisible(True)
        chart.setMargins(QMargins(2, 2, 2, 2))
        chart.setAnimationOptions(QChart.AnimationOption.NoAnimation)
        view = QChartView(chart)
        view.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        return view, axis_x, axis_y

    # ------------------------------------------------------------------ 属性
    @property
    def buffer(self) -> TrendBuffer:
        return self._buffer

    @property
    def window_seconds(self) -> float | None:
        return self._window

    # ------------------------------------------------------------------ 交互
    def _on_window_changed(self, index: int) -> None:
        if 0 <= index < len(WINDOWS):
            self._window = WINDOWS[index][1]
        self.update_buffer()
        self.refresh()

    def _on_view_changed(self, index: int) -> None:
        """按「查看内容」下拉互斥显示/隐藏对应子图。"""
        self._apply_view_visibility()
        self.refresh()

    @property
    def view_content(self) -> str:
        """当前「查看内容」键 (测试/持久化用)。"""
        index = self._view_combo.currentIndex()
        return (
            VIEW_CONTENT_ITEMS[index][0] if 0 <= index < len(VIEW_CONTENT_ITEMS) else ""
        )

    @property
    def radius_method(self) -> str:
        """当前光斑半径口径键 (测试/持久化用)。"""
        index = self._radius_method_combo.currentIndex()
        return RADIUS_METHODS[index][0] if 0 <= index < len(RADIUS_METHODS) else ""

    def _on_pause_toggled(self, checked: bool) -> None:
        self._buffer.paused = checked
        self._pause_btn.setText("继续记录" if checked else "暂停记录")
        if checked:
            self._set_notice(
                f"趋势记录已暂停，采集继续（保留 {len(self._buffer)} 条历史）"
            )
        else:
            self._set_notice("趋势记录已恢复")

    # ------------------------------------------------------------ 状态提示
    def _set_notice(self, text: str, *, tooltip: str = "") -> None:
        """显示一条带保留时间的提示; 常规 5 Hz 重绘不会立刻把它冲掉。"""
        self._notice = text
        self._notice_until = time.monotonic() + NOTICE_HOLD_S
        self._status.setText(text)
        self._status.setToolTip(tooltip)

    def _notice_active(self) -> bool:
        return bool(self._notice) and time.monotonic() < self._notice_until

    def _show_default_status(self, text: str) -> None:
        """写常规状态; 限时提示还在保留期内时不覆盖它。"""
        if self._notice_active():
            return
        self._status.setText(text)
        self._status.setToolTip("")

    def _refresh_all_window_label(self) -> None:
        """把 "全部" 项改写成当前环形缓冲的样本数与覆盖时长。"""
        index = next((i for i, (_l, s) in enumerate(WINDOWS) if s is None), -1)
        if index < 0:
            return
        total = len(self._buffer)
        latest = self._buffer.latest
        t0 = self._buffer.t0
        if total == 0 or latest is None or t0 is None:
            text = "全部 (0 条)"
        else:
            span = max(latest.timestamp - t0, 0.0)
            text = f"全部 ({total} 条 · 覆盖 {span_text(span)})"
            if self._buffer.maxlen and total >= self._buffer.maxlen:
                text += " · 已满"
        self._window_combo.setItemText(index, text)
        self._window_combo.setItemData(
            index,
            f"环形缓冲上限 {self._buffer.maxlen} 条; 当前 {total} 条",
            Qt.ItemDataRole.ToolTipRole,
        )

    def _ask_clear_confirmation(self, count: int) -> bool:
        """删数据前的非破坏性确认; 默认按钮是 "否"。"""
        answer = QMessageBox.question(
            self,
            "清空趋势记录",
            f"将删除当前缓冲中的 {count} 条采样，且无法撤销。是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def clear(self, *, confirm: bool = True) -> bool:
        """清空缓冲并清屏; 有样本时先确认, 空缓冲不打扰。返回是否真的清空。"""
        count = len(self._buffer)
        if count == 0:
            self._show_default_status("暂无数据可清空")
            return False
        if confirm and not self._confirm_clear(count):
            self._show_default_status(f"已保留 {count} 条趋势记录")
            return False
        paused = self._buffer.paused
        self._buffer.clear()
        self._buffer.paused = paused
        self._records = []
        self.refresh()
        self._set_notice(f"已清空 {count} 条趋势记录")
        return True

    def export_csv(self, path: str | Path | None = None) -> Path | None:
        """导出 CSV; 未给路径时弹文件对话框。返回实际写入路径 (取消时 None)。

        写入失败 (OSError/ValueError) 只改状态栏, 不清缓冲、不抛给 Qt 事件循环。
        """
        if len(self._buffer) == 0:
            self._show_default_status("暂无数据可导出")
            self._export_btn.setToolTip("把缓冲里的全部采样导出为 CSV (当前还没有采样)")
            return None
        target = path
        if target is None:
            default = paths.data_subdir("beam_quality") / (
                f"beam_trend_{datetime.now():%Y%m%d_%H%M%S}.csv"
            )
            chosen, _ = QFileDialog.getSaveFileName(
                self, "导出趋势 CSV", str(default), "CSV 文件 (*.csv)"
            )
            if not chosen:
                return None
            target = chosen
        try:
            written = self._buffer.export_csv(target)
            # 在 CSV 顶部写入口径说明注释行 (不改变数据列与列序)
            prepend_csv_notes(written)
        except (OSError, ValueError) as exc:
            logger.opt(exception=exc).warning("趋势 CSV 导出失败: {}", target)
            self._set_notice(
                f"导出失败：{exc}（数据仍在缓冲中，共 {len(self._buffer)} 条）",
                tooltip=str(target),
            )
            return None
        self._set_notice(
            f"已导出 {len(self._buffer)} 条 → {short_path(written)}",
            tooltip=str(written),
        )
        return written

    # ------------------------------------------------------------ 数据 → 图
    def update_buffer(self) -> None:
        """从缓冲按当前时间窗取样本 (不重绘)。"""
        self._records = self._buffer.records(self._window)

    def refresh(self) -> None:
        """按已取样本重绘曲线与坐标轴 (调用方负责节流)。"""
        records = self._records
        self._apply_view_visibility()
        self._refresh_all_window_label()
        if not records:
            self._clear_all_series()
            self._axis_x.setRange(0.0, 30.0)
            self._axis_y.setRange(0.0, 255.0)
            self._center_axis_x.setRange(0.0, 30.0)
            self._center_axis_y.setRange(0.0, 1.0)
            self._ellipse_axis_x.setRange(0.0, 30.0)
            self._ellipse_axis_y.setRange(0.0, 1.0)
            self._shape_axis_x.setRange(0.0, 30.0)
            self._shape_axis_y.setRange(-90.0, 90.0)
            self._radius_axis_x.setRange(0.0, 30.0)
            self._radius_axis_y.setRange(0.0, 1.0)
            if self._buffer.paused:
                self._show_default_status("趋势记录已暂停，采集继续")
            else:
                self._show_default_status("暂无数据")
            return

        t0 = self._buffer.t0 if self._buffer.t0 is not None else records[0].timestamp
        xs = [sample.timestamp - t0 for sample in records]
        self._max_series.replace(
            [QPointF(x, sample.max) for x, sample in zip(xs, records)]
        )
        self._mean_series.replace(
            [QPointF(x, sample.mean) for x, sample in zip(xs, records)]
        )
        self._sat_series.replace(
            [QPointF(x, sample.sat_ratio) for x, sample in zip(xs, records)]
        )
        self._sat_max_series.replace(
            [
                QPointF(x, sample.sat_max)
                for x, sample in zip(xs, records)
                if math.isfinite(sample.sat_max)
            ]
        )

        span = max(xs[-1] - xs[0], 1e-3)
        x_hi = xs[0] + max(span, 1.0)
        self._axis_x.setRange(xs[0], x_hi)
        self._center_axis_x.setRange(xs[0], x_hi)
        self._ellipse_axis_x.setRange(xs[0], x_hi)
        self._shape_axis_x.setRange(xs[0], x_hi)
        self._radius_axis_x.setRange(xs[0], x_hi)

        values = [sample.max for sample in records] + [
            sample.mean for sample in records
        ]
        low = min(values)
        high = max(values)
        pad = max((high - low) * AXIS_PAD_RATIO, AXIS_PAD_MIN)
        self._axis_y.setRange(max(low - pad, 0.0), high + pad)

        sat_peak = max(
            [
                max(sample.sat_ratio for sample in records),
                max(
                    (
                        sample.sat_max
                        for sample in records
                        if math.isfinite(sample.sat_max)
                    ),
                    default=0.0,
                ),
            ]
        )
        self._axis_sat.setRange(
            0.0, min(max(sat_peak * SAT_AXIS_OVERSHOOT, SAT_AXIS_MIN_RANGE), 1.0)
        )

        # 中心位置 (cx/cy 恒有值)
        self._cx_series.replace(
            [QPointF(x, sample.cx) for x, sample in zip(xs, records)]
        )
        self._cy_series.replace(
            [QPointF(x, sample.cy) for x, sample in zip(xs, records)]
        )
        center_vals = [sample.cx for sample in records] + [
            sample.cy for sample in records
        ]
        clow, chigh = min(center_vals), max(center_vals)
        cpad = max((chigh - clow) * AXIS_PAD_RATIO, AXIS_PAD_MIN)
        # 像素坐标非负: 下界钳到 0
        self._center_axis_y.setRange(max(clow - cpad, 0.0), chigh + cpad)

        # 椭圆长短半轴 (无椭圆 = NaN, 跳过该点)
        self._major_series.replace(
            [
                QPointF(x, sample.semi_major)
                for x, sample in zip(xs, records)
                if not math.isnan(sample.semi_major)
            ]
        )
        self._minor_series.replace(
            [
                QPointF(x, sample.semi_minor)
                for x, sample in zip(xs, records)
                if not math.isnan(sample.semi_minor)
            ]
        )
        ellipse_vals = [
            v
            for sample in records
            for v in (sample.semi_major, sample.semi_minor)
            if not math.isnan(v)
        ]
        if ellipse_vals:
            elow, ehigh = min(ellipse_vals), max(ellipse_vals)
            epad = max((ehigh - elow) * AXIS_PAD_RATIO, AXIS_PAD_MIN)
            self._ellipse_axis_y.setRange(max(elow - epad, 0.0), ehigh + epad)
        else:
            self._ellipse_axis_y.setRange(0.0, 1.0)

        # 椭圆方位角 (瞬时值, 跨 ±90° 不做均值/平滑) 与椭圆度 b/a (半高椭圆口径)
        self._angle_series.replace(
            [
                QPointF(x, sample.angle_deg)
                for x, sample in zip(xs, records)
                if math.isfinite(sample.angle_deg)
            ]
        )
        self._ellipticity_series.replace(
            [
                QPointF(x, sample.ellipticity)
                for x, sample in zip(xs, records)
                if math.isfinite(sample.ellipticity)
            ]
        )
        angle_vals = [
            sample.angle_deg for sample in records if math.isfinite(sample.angle_deg)
        ]
        if angle_vals:
            self._shape_axis_y.setRange(
                max(min(angle_vals) - AXIS_PAD_MIN, -180.0),
                min(max(angle_vals) + AXIS_PAD_MIN, 180.0),
            )
        else:
            self._shape_axis_y.setRange(-90.0, 90.0)

        # 光斑尺度: 按当前口径从半轴 / 高斯 σ 派生 (无椭圆或无拟合 = NaN, 跳过)
        radius_fn = self._radius_fn()
        radius_points: list[QPointF] = []
        radius_vals: list[float] = []
        for x, sample in zip(xs, records):
            value = radius_fn(sample)
            if math.isnan(value):
                continue
            radius_points.append(QPointF(x, value))
            radius_vals.append(value)
        self._radius_series.replace(radius_points)
        if radius_vals:
            rlow, rhigh = min(radius_vals), max(radius_vals)
            rpad = max((rhigh - rlow) * AXIS_PAD_RATIO, AXIS_PAD_MIN)
            self._radius_axis_y.setRange(max(rlow - rpad, 0.0), rhigh + rpad)
        else:
            self._radius_axis_y.setRange(0.0, 1.0)

        latest = records[-1]
        if self._buffer.paused:
            self._show_default_status(
                f"趋势记录已暂停，采集继续 · 保留 {len(self._buffer)} 条 "
                f"· 最新 max {latest.max:.1f} / mean {latest.mean:.2f}"
            )
        else:
            sat_text = f"饱和 {latest.sat_ratio * 100:.2f}%"
            if math.isfinite(latest.sat_max):
                sat_text += f" / 单帧峰值 {latest.sat_max * 100:.2f}%"
            self._show_default_status(
                f"{len(records)} 采样 | 最新 max {latest.max:.1f} / "
                f"mean {latest.mean:.2f} | {sat_text}"
            )

    def _radius_fn(self) -> Callable[[TrendSample], float]:
        """当前「光斑半径」口径的取值函数。"""
        key = self.radius_method
        for _key, _label, fn in RADIUS_METHODS:
            if _key == key:
                return fn
        return RADIUS_METHODS[0][2]

    def _apply_view_visibility(self) -> None:
        """把当前「查看内容」下拉映射到子图显隐。

        与 :meth:`_on_view_changed` 同一口径; ``refresh`` 里也要调用, 保证显隐
        反映最新选择 (含构造期默认态)。
        """
        key = self.view_content
        self._view.setVisible(key == VIEW_CONTENT_BRIGHTNESS)
        self._ellipse_view.setVisible(key == VIEW_CONTENT_ELLIPSE)
        self._shape_view.setVisible(key == VIEW_CONTENT_ELLIPSE_SHAPE)
        self._radius_view.setVisible(key == VIEW_CONTENT_RADIUS)
        # 尺度口径下拉只在真的在看光斑尺度时可用
        self._radius_method_combo.setEnabled(key == VIEW_CONTENT_RADIUS)

    def _clear_all_series(self) -> None:
        """清空全部序列 (主图 + 子图)。"""
        for series in (
            self._max_series,
            self._mean_series,
            self._sat_series,
            self._sat_max_series,
            self._cx_series,
            self._cy_series,
            self._major_series,
            self._minor_series,
            self._angle_series,
            self._ellipticity_series,
            self._radius_series,
        ):
            series.clear()
