"""``ao_shaping.gui.common.video_widget.VideoWidget`` 的离屏测试（不访问硬件）。

沿用 ``tests/ao_shaping/gui/dual_spot_fsm/test_widgets_port.py`` 的范式：
导入 PySide6 / ao_shaping 之前设好 offscreen 平台、探测平台插件、模块级
``QApplication`` fixture，每例显式 ``close()``。

覆盖点：

- ``set_frame`` 保存原始帧与左显示图；``set_target_contours`` / ``clear`` 不抛且清状态；
- 灰度 / 均衡开关作用于右显示图，单帧并排时与左原始图不同；
- 并排无第二帧时右标签可见，``set_second_frame`` 后右侧换成第二帧；
- ``reset_zoom`` 清 ROI；QTest 拖拽设 ROI、双击复位；
- 非法 ``set_equalize`` 抛 ``ValueError``；工具栏开关控制控件可见性。

说明：本文件按 API 契约编写，实现由另一车道并行提供，未在本车道执行。
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# 本测试不碰 CUDA；该变量须在 ao_shaping 首次导入前设置。
os.environ.setdefault("AO_SKIP_CUBLAS_PRELOAD", "1")

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QLibraryInfo, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QPushButton,
    QWidget,
)

from ao_shaping.gui.common.video_widget import VideoWidget


def _offscreen_plugin_available() -> bool:
    """检测 Qt 的 offscreen 平台插件；缺失时构造 QApplication 会直接终止进程。"""
    plugin_root = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
    for candidate in (
        plugin_root / "platforms" / "qoffscreen.dll",
        plugin_root / "platforms" / "libqoffscreen.so",
        plugin_root / "platforms" / "libqoffscreen.dylib",
    ):
        if candidate.exists():
            return True
    return False


if not _offscreen_plugin_available():
    pytest.skip(
        "Qt 平台插件缺失（未找到 qoffscreen），离屏控件测试无法执行",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def _frame(height: int = 48, width: int = 64) -> np.ndarray:
    """有横向纹理的合成帧：保证灰度 / 均衡能产生可观察的差异。"""
    xx = np.arange(width, dtype=np.float64)[None, :]
    yy = np.arange(height, dtype=np.float64)[:, None]
    img = 60.0 + 20.0 * np.sin(xx / 3.0) + 10.0 * np.cos(yy / 5.0)
    return np.clip(img, 0, 255).astype(np.uint8)


def _shown(widget: VideoWidget, app: QApplication) -> VideoWidget:
    """显示控件并把 ``_label`` 固定到可计算的像素尺寸。"""
    widget.resize(480, 340)
    widget._label.resize(320, 240)
    widget.show()
    app.processEvents()
    return widget


def _toolbar_widgets(root: QWidget) -> list[QWidget]:
    """工具栏里的全部子控件（QCheckBox / QComboBox / QPushButton）。"""
    found: list[QWidget] = []
    for child in root.findChildren(QWidget):
        if isinstance(child, (QCheckBox, QComboBox, QPushButton)):
            found.append(child)
    return found


def _send_mouse(
    target: QWidget,
    event_type: QEvent.Type,
    point: QPoint,
    buttons: Qt.MouseButton = Qt.MouseButton.NoButton,
) -> None:
    """向 ``target`` 投递一个鼠标事件（坐标落在其自身坐标系内）。"""
    event = QMouseEvent(
        event_type,
        QPointF(point),
        QPointF(point),
        Qt.MouseButton.LeftButton,
        buttons,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(target, event)


def test_set_frame_keeps_array_and_left_display(app: QApplication) -> None:
    widget = VideoWidget()
    try:
        frame = _frame()

        widget.set_frame(frame)

        assert widget._array is frame
        assert "left" in widget._display_arrays
        assert widget._display_arrays["left"].shape == frame.shape
    finally:
        widget.close()


def test_set_frame_metrics_and_fps_are_stored(app: QApplication) -> None:
    widget = VideoWidget()
    try:
        metrics = object()

        widget.set_frame(_frame(), metrics=metrics, fps=12.5)

        assert widget._metrics is metrics
        assert widget._fps == pytest.approx(12.5)
    finally:
        widget.close()


def test_target_contours_then_clear(app: QApplication) -> None:
    widget = VideoWidget()
    try:
        widget.set_frame(_frame())
        contours = [np.array([[1.0, 2.0], [5.0, 6.0], [3.0, 9.0]])]

        widget.set_target_contours(contours)
        assert len(list(widget._target_contours)) == 1

        widget.clear()  # 不得抛异常
        assert not widget._target_contours
        assert widget._array is None
    finally:
        widget.close()


def test_grayscale_and_clahe_change_right_display(app: QApplication) -> None:
    """并排单帧 + 灰度 / CLAHE 后，右侧处理图与左侧原始图不同。"""
    widget = _shown(VideoWidget(), app)
    try:
        widget.set_frame(_frame())
        widget.set_side_by_side(True)

        widget.set_equalize("clahe")
        clahe_right = widget._display_arrays["right"].copy()
        assert clahe_right.shape == widget._display_arrays["left"].shape

        widget.set_grayscale(True)
        gray_right = widget._display_arrays["right"]

        left = widget._display_arrays["left"]
        assert not np.array_equal(clahe_right, left)
        assert not np.array_equal(gray_right, left)
    finally:
        widget.close()


def test_side_by_side_without_second_frame_shows_right(app: QApplication) -> None:
    """并排但没有第二帧：右标签仍可见，右显示图回落到当前帧处理结果。"""
    widget = _shown(VideoWidget(), app)
    try:
        widget.set_frame(_frame())

        widget.set_side_by_side(True)
        app.processEvents()

        assert widget._side_by_side is True
        assert widget._right_label.isVisible()
        assert "right" in widget._display_arrays
        assert (
            widget._display_arrays["right"].shape
            == widget._display_arrays["left"].shape
        )
    finally:
        widget.close()


def test_second_frame_renders_on_right(app: QApplication) -> None:
    """有第二帧时并排右侧显示第二帧（与左侧不同）。"""
    widget = _shown(VideoWidget(), app)
    try:
        first = _frame()
        second = np.clip(first.astype(np.int16) // 3, 0, 255).astype(np.uint8)

        widget.set_frame(first)
        widget.set_side_by_side(True)
        widget.set_second_frame(second)
        app.processEvents()

        assert not np.array_equal(second, first)
        assert not np.array_equal(
            widget._display_arrays["right"], widget._display_arrays["left"]
        )
        assert widget._display_arrays["right"].shape == second.shape
    finally:
        widget.close()


def test_reset_zoom_clears_roi(app: QApplication) -> None:
    widget = _shown(VideoWidget(), app)
    try:
        widget.set_frame(_frame())
        widget._roi = (0.25, 0.25, 0.75, 0.75)

        widget.reset_zoom()

        assert widget._roi is None
    finally:
        widget.close()


def test_drag_sets_roi_and_double_click_resets(app: QApplication) -> None:
    """在图像区左键拖拽设置归一化 ROI（显示被裁剪），双击复位。

    主路径用 ``QTest`` 在 ``_label`` 上真实拖拽；若 offscreen 后端丢了鼠标
    移动/释放事件（``_roi`` 仍为 ``None``），退化为直接向 ``_label`` 投递
    ``QMouseEvent`` —— 同为事件通道，只是绕开 ``QTest`` 的移动合成。
    """
    widget = _shown(VideoWidget(), app)
    try:
        widget.set_frame(_frame())
        label = widget._label
        app.processEvents()
        rect = label.rect()
        original_shape = widget._display_arrays["left"].shape

        start = QPoint(rect.width() // 4, rect.height() // 4)
        end = QPoint(rect.width() * 3 // 4, rect.height() * 3 // 4)
        QTest.mousePress(label, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(label, end)
        QTest.mouseRelease(label, Qt.MouseButton.LeftButton, pos=end)
        app.processEvents()

        if widget._roi is None:
            # 退化路径：offscreen 下 QTest 拖拽不可靠。
            _send_mouse(
                label, QEvent.Type.MouseButtonPress, start, Qt.MouseButton.LeftButton
            )
            _send_mouse(label, QEvent.Type.MouseMove, end, Qt.MouseButton.LeftButton)
            _send_mouse(label, QEvent.Type.MouseButtonRelease, end)
            app.processEvents()

        roi = widget._roi
        assert roi is not None
        x0, y0, x1, y1 = roi
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0
        cropped_shape = widget._display_arrays["left"].shape
        assert cropped_shape != original_shape
        if len(original_shape) == 2:
            assert cropped_shape[1] <= original_shape[1]
            assert cropped_shape[0] <= original_shape[0]

        QTest.mouseDClick(label, Qt.MouseButton.LeftButton, pos=rect.center())
        app.processEvents()
        if widget._roi is not None:
            centre = rect.center()
            _send_mouse(
                label,
                QEvent.Type.MouseButtonDblClick,
                centre,
                Qt.MouseButton.LeftButton,
            )
            app.processEvents()

        assert widget._roi is None
        assert widget._display_arrays["left"].shape == original_shape
    finally:
        widget.close()


def test_invalid_equalize_mode_raises(app: QApplication) -> None:
    widget = VideoWidget()
    try:
        with pytest.raises(ValueError):
            widget.set_equalize("sharpen")
    finally:
        widget.close()


def test_toolbar_hidden_by_default(app: QApplication) -> None:
    widget = VideoWidget()
    try:
        assert not _toolbar_widgets(widget)
    finally:
        widget.close()


def test_toolbar_controls_present_when_requested(app: QApplication) -> None:
    widget = VideoWidget(show_toolbar=True)
    try:
        checkboxes = widget.findChildren(QCheckBox)
        combos = widget.findChildren(QComboBox)
        buttons = widget.findChildren(QPushButton)

        assert len(checkboxes) >= 2  # 灰度 + 并排
        assert len(combos) >= 1  # 均衡下拉
        assert len(buttons) >= 1  # 复位按钮
    finally:
        widget.close()


def test_programmatic_setters_sync_toolbar(app: QApplication) -> None:
    """程序化 setter 改变显示后, 工具栏不能停在旧状态。"""
    widget = VideoWidget(show_toolbar=True)
    try:
        boxes = {c.text(): c for c in widget.findChildren(QCheckBox)}
        gray, side = boxes["灰度"], boxes["并排"]
        combo = widget.findChildren(QComboBox)[0]

        widget.set_grayscale(True)
        widget.set_side_by_side(True)
        widget.set_equalize("clahe")
        app.processEvents()
        assert gray.isChecked()
        assert side.isChecked()
        assert combo.currentText() == "CLAHE"

        widget.set_grayscale(False)
        widget.set_side_by_side(False)
        widget.set_equalize("none")
        app.processEvents()
        assert not gray.isChecked()
        assert not side.isChecked()
        assert combo.currentText() == "不处理"
    finally:
        widget.close()
