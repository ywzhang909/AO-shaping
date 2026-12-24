"""光束质量界面的采集状态机、测量可信度、错误横幅与控件辅助。

将非核心布局/状态机逻辑从 :mod:`ao_shaping.gui.ccd.beam_quality.app` 拆出,
保持 ``app.py`` 聚焦主窗口编排并满足模块规模门禁 (<= 1078 行)。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from PySide6.QtCore import QObject, QRunnable, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QLabel,
    QMenu,
    QSpinBox,
    QToolButton,
    QWidget,
    QWidgetAction,
)

from ao_shaping.gui.ccd.beam_quality.analyzer import (
    CENTER_SPREAD_TOLERANCE_PX,
    FrameMetrics,
)
from ao_shaping.gui.ccd.beam_quality.frame_source import FrameSource, SimBeamSource
from ao_shaping.gui.dual_spot_fsm.roi_constraints import RoiConstraintSet

if TYPE_CHECKING:
    from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp

#: 次要说明统一灰度 (与左栏既有提示色一致): 说明文字不抢读数的注意力
MUTED_STYLE = "color: #808088;"

#: 读数尚未产生时的占位符 —— 只占一个字符, 不再写 "分辨率: --" 这样的整行流水账
INFO_PLACEHOLDER = "—"

#: 左栏 "信息" 组的读数行: (键, 行首说明)。说明列由网格的左列承载, 数值列对齐。
INFO_ROWS: tuple[tuple[str, str], ...] = (
    ("resolution", "分辨率"),
    ("exposure", "曝光"),
    ("fps", "源帧率"),
    ("dropped", "丢弃帧"),
    ("center_spread", "四法定心差"),
    ("background", "背景来源"),
    ("scale", "光斑尺度"),
)

CENTER_SPREAD_TOOLTIP = (
    "四种定心口径的最大两两欧氏距离。容差来源：2026-11-23 四法对账，"
    "两两最大差 3.0 px 恰等于既定容差，且 ellipse_centre_usable。"
)

#: "分析口径" 说明: 常驻四行文字会挤掉读数, 改挂在 ⓘ 图标的 tooltip /
#: accessibleDescription 上 (物理口径与页面边界仍需可查, 见
#: tests/ao_shaping/gui/ccd/test_beam_quality.py 中对应断言)。
SCOPE_HINT_TEXT = (
    "分析口径: 半高阈值包围椭圆 (二阶矩); >1080p 先 2x2 binning; 画面方向 (交换 X/Y、镜像) 先于分析\n"
    "饱和占比按帧的生效满量程统计 (在合并前的原生帧上统计; MONO12 为 4095; 帧未带位深注记时回退 dtype)\n"
    "物理预测与任意形状整形: 迁移学习闭环整形页"
)

# ------------------------------------------------------------------ 采集状态
#: 采集状态文案本身就是状态名, 方便直接显示在状态栏 (键 = 文案)
ACQ_IDLE = "未连接"
ACQ_OPENING = "正在打开"
ACQ_WAITING = "等待首帧"
ACQ_STREAMING = "采集中"
ACQ_STALLED = "断流"
ACQ_STOPPED = "已停止"
ACQ_ERROR = "错误"

#: 断流判定: 至少等这么久, 且不少于 3 倍当前曝光 (长曝光相机本来出帧就慢)
STALL_MIN_S = 2.0
STALL_EXPOSURE_FACTOR = 3.0

#: 状态栏里路径最多显示多少个字符 (完整路径放 tooltip)
STATUS_PATH_CHARS = 40

#: 状态栏颜色: 实时=绿, 断流/等待=琥珀, 错误=红, 其余保持默认灰
ACQ_STYLES: dict[str, str] = {
    ACQ_STREAMING: "color: #6fbf8f;",
    ACQ_WAITING: "color: #b9a06a;",
    ACQ_STALLED: "color: #d8a04a;",
    ACQ_ERROR: "color: #d97a7a;",
    ACQ_STOPPED: "color: #9a9aa4;",
}

#: 测量可信度提示: 高斯剖面 R² 低于此值只提示"需注意", 不改任何判据
FIT_R2_NOTICE = 0.90

CONFIDENCE_OK = "可判读"
CONFIDENCE_NOTICE = "需注意"
CONFIDENCE_UNREADABLE = "不可判读"

CONFIDENCE_STYLES: dict[str, str] = {
    CONFIDENCE_OK: "color: #6fbf8f;",
    CONFIDENCE_NOTICE: "color: #d8a04a;",
    CONFIDENCE_UNREADABLE: "color: #d97a7a;",
}


def stall_threshold_s(exposure_ms: float | None) -> float:
    """断流阈值: ``max(2 s, 3 × 当前曝光)``。

    曝光 1 s 时阈值 3 s —— 固定 2 s 会把"正常但出帧慢"的长曝光误判成断流。
    非数值/非有限/非正值一律按 0 处理, 于是退回 2 s 下限。
    """
    exposure_s = 0.0
    try:
        candidate = float(exposure_ms) / 1000.0  # type: ignore[arg-type]
    except (TypeError, ValueError):
        candidate = 0.0
    if math.isfinite(candidate) and candidate > 0:
        exposure_s = candidate
    return max(STALL_MIN_S, STALL_EXPOSURE_FACTOR * exposure_s)


def short_path(path: str | Path, max_chars: int = STATUS_PATH_CHARS) -> str:
    """把长路径压成"…/文件名"式的短摘要 (完整路径由调用方放进 tooltip)。"""
    text = str(path)
    if len(text) <= max_chars:
        return text
    return "…" + text[-(max_chars - 1) :]


def error_text(exc: object) -> str:
    """异常/文本的统一单行摘要 (空消息用类名兜底)。"""
    if isinstance(exc, BaseException):
        text = str(exc).strip() or type(exc).__name__
    else:
        text = str(exc).strip() or "未知错误"
    return " ".join(text.split())


def format_age(seconds: float) -> str:
    """把帧龄秒数格式化成易读短文案。"""
    value = max(float(seconds), 0.0)
    if value < 10.0:
        return f"{value:.2f} s"
    if value < 60.0:
        return f"{value:.1f} s"
    if value < 3600.0:
        return f"{value / 60.0:.1f} min"
    return f"{value / 3600.0:.1f} h"


def assess_confidence(
    metrics: FrameMetrics | None,
    *,
    spread_tolerance_px: float = CENTER_SPREAD_TOLERANCE_PX,
    r2_min: float = FIT_R2_NOTICE,
) -> tuple[str, list[str]]:
    """用已有 :class:`FrameMetrics` 字段汇总"测量可信度"。

    只做聚合, 不新增判据: 饱和占比 / 四法定心差容差 / X、Y 拟合是否成功 /
    拟合 R² 低于提示阈值。返回 ``(结论, 原因列表)``, 结论为
    :data:`CONFIDENCE_OK` / :data:`CONFIDENCE_NOTICE` / :data:`CONFIDENCE_UNREADABLE`。
    """
    if metrics is None:
        return CONFIDENCE_UNREADABLE, ["尚无测量结果"]
    reasons: list[str] = []
    sat = float(metrics.sat_ratio)
    if math.isfinite(sat) and sat > 0.0:
        reasons.append(f"饱和 {sat * 100:.2f}%")
    spread = metrics.center_spread_px
    if (
        spread is not None
        and math.isfinite(float(spread))
        and spread > spread_tolerance_px
    ):
        reasons.append(
            f"四法定心差 {float(spread):.1f} px > 容差 {spread_tolerance_px:.1f} px"
        )
    for axis, fit in (("X", metrics.x_fit), ("Y", metrics.y_fit)):
        if fit is None:
            reasons.append(f"{axis} 向拟合失败")
            continue
        r2 = float(fit.r_squared)
        if not math.isfinite(r2) or r2 < r2_min:
            reasons.append(f"{axis} 向 R² {r2:.3f} < {r2_min:.2f}")
    unreadable = (
        metrics.ellipse is None and metrics.x_fit is None and metrics.y_fit is None
    )
    if unreadable:
        reasons.append("无包围椭圆且剖面拟合失败 (形状不可判读)")
        return CONFIDENCE_UNREADABLE, reasons
    if reasons:
        return CONFIDENCE_NOTICE, reasons
    return CONFIDENCE_OK, reasons


class JobSignals(QObject):
    """QRunnable 无法自带信号, 用伴随 QObject 桥接完成事件。"""

    # (ok, result_or_error); 经 Qt 队列连接回到 UI 线程
    done = Signal(bool, object)


class BackgroundJob(QRunnable):
    """把阻塞调用 (相机 open/stop/改曝光) 挪出 UI 线程。

    MiiCam 的硬件操作是实验系统秒级阻塞 (open ~16s, 改曝光 ~10s),
    同步调在 UI 线程会把整个窗口冻住 (2026-10-31 实验系统实测)。
    """

    def __init__(self, fn) -> None:
        super().__init__()
        self._fn = fn
        self.signals = JobSignals()

    def run(self) -> None:
        try:
            self.signals.done.emit(True, self._fn())
        except Exception as exc:  # policy: 结果统一回 UI 线程处理, 工作线程不碰界面
            self.signals.done.emit(False, exc)


def build_capture_roi_controls(
    owner: BeamQualityApp,
) -> QToolButton:
    """构造"采集设置 → 开窗大小"二级菜单并把控件挂到主窗口实例上。"""
    btn = QToolButton()
    btn.setText("采集设置")
    btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    btn.setToolTip(
        "开窗大小等采集参数; 仅相机关闭时可修改。设备真实 [min,max,inc] 只有"
        "打开后才能回读, 这里按保守整数范围校验, 打开后以设备回读值为准"
    )
    capture_menu = QMenu(btn)
    btn.setMenu(capture_menu)
    window_menu = capture_menu.addMenu("开窗大小")

    roi_widget = QWidget()
    roi_form = QFormLayout(roi_widget)
    roi_form.setContentsMargins(8, 6, 8, 6)
    roi_enable = QCheckBox("启用开窗 (关闭则全幅)")
    roi_enable.setToolTip("勾选后按下面的尺寸/偏移打开相机; 不勾选则保持设备现有开窗")
    roi_form.addRow(roi_enable)

    conservative = RoiConstraintSet.conservative()
    width_spin = QSpinBox()
    width_spin.setRange(conservative.width.min, conservative.width.max)
    width_spin.setValue(640)
    height_spin = QSpinBox()
    height_spin.setRange(conservative.height.min, conservative.height.max)
    height_spin.setValue(480)
    offset_x_spin = QSpinBox()
    offset_x_spin.setRange(conservative.offset_x.min, conservative.offset_x.max)
    offset_y_spin = QSpinBox()
    offset_y_spin.setRange(conservative.offset_y.min, conservative.offset_y.max)
    roi_form.addRow("宽度 px", width_spin)
    roi_form.addRow("高度 px", height_spin)
    roi_form.addRow("偏移 X", offset_x_spin)
    roi_form.addRow("偏移 Y", offset_y_spin)
    roi_hint = QLabel("整数像素; 打开后设备可能按真实 inc 对齐, 实际值见状态栏")
    roi_hint.setStyleSheet(MUTED_STYLE)
    roi_hint.setWordWrap(True)
    roi_form.addRow(roi_hint)

    roi_action = QWidgetAction(window_menu)
    roi_action.setDefaultWidget(roi_widget)
    window_menu.addAction(roi_action)

    owner._capture_btn = btn
    owner._capture_menu = capture_menu
    owner._window_menu = window_menu
    owner._roi_enable = roi_enable
    owner._roi_width_spin = width_spin
    owner._roi_height_spin = height_spin
    owner._roi_offset_x_spin = offset_x_spin
    owner._roi_offset_y_spin = offset_y_spin
    return btn


class BeamQualityStatusMixin:
    """采集状态机、限频错误横幅、曝光回读与测量可信度展示。"""

    def _source_descriptor(self) -> str:
        """当前源的短名 (类型 + cam_id), 用于状态栏说明。"""
        source = self._source
        if source is None:
            return self._last_source_desc
        camera_type = getattr(source, "camera_type", None)
        if camera_type:
            cam_id = getattr(source, "cam_id", 0)
            return f"{str(camera_type).capitalize()} #{cam_id}"
        if isinstance(source, SimBeamSource):
            return "仿真源 (离线)"
        return self._source_combo.currentText() or type(source).__name__

    def _readback_exposure_ms(self, source: FrameSource | None = None) -> float | None:
        """读相机当前生效曝光; 读不到/非法值返回 None。"""
        target = source if source is not None else self._source
        if target is None:
            return None
        try:
            value = float(getattr(target, "exposure_ms"))
        except (AttributeError, TypeError, ValueError):
            return None
        if not math.isfinite(value) or value <= 0:
            return None
        return value

    def _active_exposure_ms(self) -> float | None:
        """断流阈值用的曝光: 相机回读优先, 其次最近确认的生效值。"""
        value = self._readback_exposure_ms()
        if value is not None:
            return value
        applied = self._exposure_applied_ms
        if applied is not None and math.isfinite(applied) and applied > 0:
            return applied
        return None

    def _set_exposure_hint(self, text: str) -> None:
        self._exposure_state.setText(text)
        self._exposure_state.setToolTip(text)

    def _frame_age_s(self) -> float | None:
        if self._last_frame_received_at is None:
            return None
        return max(self._clock() - self._last_frame_received_at, 0.0)

    def _set_acq_state(self, state: str, detail: str = "") -> None:
        """切换采集状态; 状态名与具体说明分开放在状态栏, 画面角标同步。"""
        changed = (state, detail) != (self._acq_state, self._acq_detail)
        if state != self._acq_state:
            self._acq_since = self._clock()
            self._acq_label.setStyleSheet(ACQ_STYLES.get(state, ""))
        self._acq_state = state
        self._acq_detail = detail
        # 只有实时出帧才不标注; 其余状态 (含关闭后的保留画面) 都必须写明非实时
        self._video.set_stream_note(
            None if state == ACQ_STREAMING else f"非实时 · {state}"
        )
        if changed:
            self._render_acq_label(force=True)

    def _render_acq_label(self, *, force: bool = False) -> None:
        now = self._clock()
        if not force and now - self._acq_rendered_at < 0.5:
            return
        self._acq_rendered_at = now
        parts = [self._acq_state]
        if self._acq_detail:
            parts.append(self._acq_detail)
        interval = self._last_frame_interval_s
        if interval is not None and math.isfinite(interval) and interval > 0.0:
            parts.append(f"帧间隔 {interval * 1000.0:.1f} ms")
        age = self._frame_age_s()
        if age is not None:
            parts.append(f"最近帧 {format_age(age)} 前")
        text = " · ".join(parts)
        if text != self._acq_label.text():
            self._acq_label.setText(text)
        threshold = stall_threshold_s(self._active_exposure_ms())
        self._acq_label.setToolTip(
            "采集状态: 未连接 / 正在打开 / 等待首帧 / 采集中 / 断流 / 已停止 / 错误\n"
            f"断流阈值 max(2 s, 3 × 当前曝光) = {threshold:.1f} s"
        )

    def _check_acq_health(self) -> None:
        """每次轮询判定: 等待首帧 / 断流 / 帧源已停; 不改变正常流。"""
        source = self._source
        if source is None:
            return
        if getattr(source, "is_running", True) is False:
            self._set_acq_state(ACQ_STOPPED, "帧源已停止推进 (非实时)")
            self._render_acq_label()
            return
        threshold = stall_threshold_s(self._active_exposure_ms())
        anchor = self._last_frame_received_at
        waiting = anchor is None
        if waiting:
            anchor = self._acq_since
        age = max(self._clock() - float(anchor or 0.0), 0.0)
        if age < threshold:
            if waiting:
                detail = self._source_descriptor()
                self._set_acq_state(ACQ_WAITING, detail)
                self._render_acq_label()
            return
        if waiting:
            detail = f"打开后 {age:.0f} s 仍无首帧 (阈值 {threshold:.1f} s)"
        else:
            descriptor = self._source_descriptor()
            prefix = f"{descriptor} · " if descriptor else ""
            detail = f"{prefix}{age:.0f} s 无新帧 (阈值 {threshold:.1f} s)"
        self._set_acq_state(ACQ_STALLED, detail)
        self._render_acq_label()

    def _update_frame_interval(self, timestamp: float) -> float | None:
        """用相邻两帧的时间戳算帧间隔 (ms 级抖动直接压成单值)。"""
        try:
            stamp = float(timestamp)
        except (TypeError, ValueError):
            stamp = None
        interval: float | None = None
        previous = self._last_source_ts
        if stamp is not None and previous is not None:
            delta = stamp - previous
            if math.isfinite(delta) and delta > 0.0:
                interval = delta
        if stamp is not None and math.isfinite(stamp):
            self._last_source_ts = stamp
        self._last_frame_interval_s = interval
        return interval

    def _handle_poll_error(self, title: str, exc: object) -> None:
        """轮询内错误统一出口: 限频提示 + 错误状态; 成功出帧后自动恢复。"""
        self._report_error(title, exc)
        self._set_acq_state(ACQ_ERROR, f"{title}: {error_text(exc)}")
        self._render_acq_label(force=True)

    def _report_error(self, title: str, exc: object) -> int:
        """非模态、限频的运行错误提示; 返回该错误的连续次数。

        同一错误 1 s 内只重绘一次提示条, 但次数照常累计 —— 30 Hz 轮询失败
        时既不会刷爆界面, 也不会把失败悄悄丢掉。成功出帧后由
        :meth:`_clear_error` 撤下。
        """
        now = self._clock()
        message = error_text(exc)
        count = self._error_counts.get(title, 0) + 1
        self._error_counts[title] = count
        same = self._error_key == (title, message)
        if same and (now - self._error_rendered_at) < 1.0:
            return count
        clip = message if len(message) <= 180 else message[:177] + "…"
        suffix = (
            f"(已连续 {count} 次, 成功出帧后自动恢复)"
            if count > 1
            else "(成功出帧后自动恢复)"
        )
        self._error_banner.setText(f"运行错误 · {title}: {clip} {suffix}")
        self._error_banner.setToolTip(message)
        self._error_banner.setAccessibleDescription(message)
        self._error_banner.setVisible(True)
        self._error_rendered_at = now
        self._error_key = (title, message)
        if not same:
            logger.opt(exception=exc if isinstance(exc, BaseException) else None).error(
                "运行错误[{}]: {}", title, message
            )
        return count

    def _clear_error(self) -> None:
        """成功路径撤下错误提示并复位计数。"""
        if not self._error_counts and not self._error_banner.isVisible():
            return
        self._error_counts.clear()
        self._error_key = ("", "")
        self._error_banner.clear()
        self._error_banner.setToolTip("")
        self._error_banner.setAccessibleDescription("")
        self._error_banner.setVisible(False)

    def _update_confidence(self, metrics: FrameMetrics) -> None:
        verdict, reasons = assess_confidence(metrics)
        text = f"测量可信度: {verdict}"
        if reasons:
            text += " · " + " · ".join(reasons)
        self._confidence_label.setText(text)
        self._confidence_label.setStyleSheet(
            CONFIDENCE_STYLES.get(verdict, MUTED_STYLE)
        )
        self._confidence_label.setToolTip(
            "\n".join(reasons) if reasons else "饱和/定心差/剖面拟合均在容差内"
        )
