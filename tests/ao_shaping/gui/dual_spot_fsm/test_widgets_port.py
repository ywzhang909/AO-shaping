"""``ImagePanel`` / ``Curve`` 移植外观的离屏测试（不访问硬件、不加载主窗口）。

覆盖点：
- 空面板占位绘制不抛异常，且占位状态下没有 ``QImage``；
- 右键菜单三个可勾选动作切换叠加层标志；
- 无效帧的读数文案显示破折号而不是 0；
- ``setFrame`` 更新 ``_qimage`` / ``_fps``；
- ``addGap()`` 不增加有效样本数，断点后曲线绘制不抛异常；
- 窗口长度上限、``clear`` / ``setTitle`` / ``setLineColor`` 的既有行为。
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

from PySide6.QtCore import QLibraryInfo, QPoint, QPointF
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication, QWidget

from ao_shaping.gui.dual_spot_fsm.widgets import Curve, ImagePanel
from ao_shaping.tools.dual_spot_fsm.axis_mapping import AxisMapping
from ao_shaping.tools.dual_spot_fsm.types import SpotResult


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


def _render(widget: QWidget) -> None:
    """把控件渲染进一帧 QImage，触发 ``paintEvent``。"""
    image = QImage(max(1, widget.width()), max(1, widget.height()), QImage.Format.Format_ARGB32)
    image.fill(QColor("#000000"))
    painter = QPainter(image)
    try:
        widget.render(painter, QPoint())
    finally:
        painter.end()


def _spot(valid: bool = True, image: np.ndarray | None = None) -> SpotResult:
    return SpotResult(
        image=image,
        centroid=(25.0, 20.0),
        valid=valid,
        minimum=3,
        maximum=255,
        trigger_fps=30.0,
    )


def test_empty_panel_paints_placeholder(app: QApplication) -> None:
    panel = ImagePanel()
    panel.resize(360, 360)
    assert panel._qimage is None
    _render(panel)
    assert panel._readout_texts()[0] == "帧率 —"


def test_context_menu_toggles_overlay_flag(app: QApplication) -> None:
    panel = ImagePanel()
    panel.resize(360, 360)

    menu = panel._build_overlay_menu()
    actions = list(menu.actions())

    assert [action.text() for action in actions] == ["标定质心", "实时质心", "图像中心"]
    assert all(action.isCheckable() and action.isChecked() for action in actions)

    actions[0].setChecked(False)

    assert panel._show_calibration is False
    assert panel._show_current is True
    assert panel._show_center is True

    actions[1].setChecked(False)
    actions[2].setChecked(False)
    assert panel._show_current is False
    assert panel._show_center is False


def test_set_frame_updates_qimage_and_fps(app: QApplication) -> None:
    panel = ImagePanel()
    panel.resize(360, 360)
    frame = np.zeros((40, 50), dtype=np.uint8)
    frame[20, 25] = 255
    spot = _spot(valid=True, image=frame)

    panel.setFrame(spot, QPointF(24.0, 21.0), True, 12.5)

    assert panel._spot is spot
    assert panel._qimage is not None
    assert (panel._qimage.width(), panel._qimage.height()) == (50, 40)
    assert panel._fps == pytest.approx(12.5)
    _render(panel)

    # 现有主窗口走 snake_case 三参数调用：必须仍然可用，帧率回落到 0。
    panel.set_frame(spot, QPointF(1.0, 1.0), False)
    assert panel._calibrated is False
    assert panel._fps == pytest.approx(0.0)


def _qimage_pixel(image: QImage, x: int, y: int) -> int:
    """读取单通道 QImage 的一个像素（按 bytesPerLine 处理行对齐）。"""
    bits = image.constBits()
    raw = np.frombuffer(bits, dtype=np.uint8).reshape(
        image.height(), image.bytesPerLine()
    )
    return int(raw[y, x])


def test_set_frame_mirrors_image_without_transposing(app: QApplication) -> None:
    """翻转按 ROI 宽高镜像画幅；交换 X/Y 只作用于闭环，不镜像显示。"""
    panel = ImagePanel()
    frame = np.zeros((40, 50), dtype=np.uint8)
    frame[10, 5] = 200
    spot = _spot(valid=True, image=frame)

    panel.set_frame(
        spot,
        QPointF(5.0, 10.0),
        True,
        axis_mapping=AxisMapping(flip_x=True, flip_y=True),
    )
    assert _qimage_pixel(panel._qimage, 44, 29) == 200
    assert _qimage_pixel(panel._qimage, 5, 10) == 0

    panel.set_frame(spot, QPointF(5.0, 10.0), True, axis_mapping=AxisMapping(swap_xy=True))
    assert _qimage_pixel(panel._qimage, 5, 10) == 200
    assert panel._axis_mapping == AxisMapping(swap_xy=True)


def test_invalid_frame_readouts_never_show_zero(app: QApplication) -> None:
    panel = ImagePanel()
    panel.resize(360, 360)
    frame = np.zeros((40, 50), dtype=np.uint8)
    panel.setFrame(_spot(valid=False, image=frame), QPointF(0.0, 0.0), False, 0.0)

    fps_text, max_text, min_text = panel._readout_texts()
    assert fps_text == "帧率 —"
    assert max_text == "光斑最大值 —（丢失）"
    assert min_text == "min —"
    assert "0" not in max_text
    _render(panel)


def test_add_gap_does_not_grow_valid_values(app: QApplication) -> None:
    curve = Curve()
    curve.resize(320, 160)
    curve.add(1.0)
    curve.add(2.0)
    assert len(curve._values) == 2

    curve.addGap()

    assert len(curve._values) == 2
    assert len(curve._samples) == 3
    assert curve._samples[-1] == (0.0, False)


def test_curve_with_gap_paints(app: QApplication) -> None:
    curve = Curve()
    curve.resize(320, 160)
    curve.add(0.5)
    curve.addGap()
    curve.add(-0.25)
    curve.add(0.75)
    curve.addGap()
    _render(curve)
    assert len(curve._values) == 3


def test_curve_window_is_capped(app: QApplication) -> None:
    curve = Curve()
    for index in range(Curve.kWindow + 100):
        curve.add(float(index))
    assert len(curve._values) == Curve.kWindow
    assert curve._samples[-1][0] == float(Curve.kWindow + 99)


def test_curve_clear_and_style(app: QApplication) -> None:
    curve = Curve()
    curve.add(1.0)
    curve.setTitle("Δx")
    curve.setLineColor(QColor("#c2410c"))
    assert curve._title == "Δx"
    assert curve._line_color.name() == "#c2410c"

    curve.clear()

    assert curve._values == []
    _render(curve)  # 空曲线（无有效帧）绘制不抛异常
