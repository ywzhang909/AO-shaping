"""应用级主题：浅色仪器面板（纸白卡片 + 墨色文字 + 单一青绿强调色）。

权威来源是原 C++ 工程 ``DualSpotFSM/theme.cpp``（色板与全量 QSS）与
``theme.h``（``Theme::*`` 命名），本模块逐项移植：

- 色板：上游 ``Theme::window()`` 等以模块级常量落地，常量名与上游一一
  对应；其中与 ``widgets.py`` 的 ``_COLOR_*`` 重合的取值完全相同，两者同
  源于同一份上游色板。
- ``STYLE_SHEET``：``theme.cpp`` 的 ``kStyleSheet`` 全量翻译，占位符
  ``${token}`` 在导入时替换为具体色值；并补齐上游 QSS 未单列、但界面需要
  的 ``variant="secondary"``、``#settingsButton``、``#cameraCount`` /
  ``#cameraType`` 选择器，以及自绘箭头所需的右侧留白。
- ``ThemeStyle``：Fusion 基线之上的 ``QProxyStyle``，统一自绘微调箭头
  （QSS 一旦接管输入框，Qt 不再画默认三角箭头）。

界面里的颜色与字号统一从本模块取，页面代码不硬编码色值。
"""

from __future__ import annotations

import os
from pathlib import Path

from loguru import logger
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPolygonF
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QDoubleSpinBox,
    QFrame,
    QLabel,
    QProxyStyle,
    QPushButton,
    QSpinBox,
    QStyle,
    QStyleFactory,
    QStyleOption,
    QWidget,
)

# ---- 色板（源：DualSpotFSM/theme.cpp 的 Theme::*，与 widgets._COLOR_* 同值）----
WINDOW: str = "#eef1f5"  # Theme::window()：窗口底色
SURFACE: str = "#ffffff"  # Theme::surface()：卡片/输入底色
SURFACE_ALT: str = "#f5f7fa"  # Theme::surfaceAlt()：只读/禁用底色
BORDER: str = "#dbe3ec"  # Theme::border()：细边框
BORDER_STRONG: str = "#c2cedb"  # Theme::borderStrong()：悬停边框
INK: str = "#14202b"  # Theme::ink()：标题墨色
TEXT: str = "#25323f"  # Theme::text()：正文
TEXT_MUTED: str = "#5b6470"  # Theme::textMuted()：次要说明（浅底上 ≥4.5:1）
TEXT_DIM: str = "#4c5766"  # Theme::textDim()：只读/禁用文字（仍清晰可读）
FAINT: str = "#97a4b3"  # Theme::faint()：最弱文字（仅装饰性）
ACCENT: str = "#0f766e"  # Theme::accent()：强调色（青绿）
ACCENT_DEEP: str = "#0b5c56"  # Theme::accentDeep()：强调色按下态
ACCENT_SOFT: str = "#e6f3f1"  # Theme::accentSoft()：强调色浅底
SUCCESS: str = "#17824b"  # Theme::success()：成功/运行
SUCCESS_SOFT: str = "#e8f6ee"  # Theme::successSoft()：成功浅底
DANGER: str = "#bf3a2b"  # Theme::danger()：错误/停止
DANGER_DEEP: str = "#992d21"  # Theme::dangerDeep()：错误深色
DANGER_SOFT: str = "#fdf0ee"  # Theme::dangerSoft()：错误浅底
WARNING: str = "#96650a"  # Theme::warning()：提示
FOCUS: str = "#0f766e"  # Theme::focus()：全局唯一焦点色（与主色一致）

# ---- 曲线区色板（源：Theme::curveXxx()，与 widgets._COLOR_CURVE_* 同值）----
CURVE_X: str = "#c2410c"  # Theme::curveX()：Δx 曲线
CURVE_Y: str = "#0f766e"  # Theme::curveY()：Δy 曲线
CURVE_GRID: str = "#e7edf4"  # Theme::curveGrid()：横向网格
CURVE_GRID_MINOR: str = "#eff3f8"  # Theme::curveGridMinor()：纵向网格
CURVE_ZERO: str = "#aab8c7"  # Theme::curveZero()：零线
CURVE_AXIS: str = "#5b6470"  # Theme::curveAxis()：刻度文字
CURVE_CANVAS: str = "#fbfcfe"  # Theme::curveCanvas()：曲线画布底色
CURVE_BORDER: str = "#e4ebf2"  # Theme::curveBorder()：曲线画布边框

# ---- 图像观察区色板（源：Theme::imageXxx()/overlayXxx()，与 widgets._COLOR_IMAGE_* 同值）----
IMAGE_WELL: str = "#0d1520"  # Theme::imageWell()：图像观察区（唯一保留的深色面）
IMAGE_BORDER: str = "#22303f"  # Theme::imageBorder()：图像观察区边框
IMAGE_TEXT: str = "#c9d6e4"  # Theme::imageText()：观察区主文字
IMAGE_SUB_TEXT: str = "#7c8c9e"  # Theme::imageSubText()：观察区次文字
OVERLAY_GOOD: str = "#7ee0a0"  # Theme::overlayGood()：叠加层：帧率
OVERLAY_WARN: str = "#ffd166"  # Theme::overlayWarn()：叠加层：光斑峰值
OVERLAY_BAD: str = "#ff8a80"  # Theme::overlayBad()：叠加层：丢失
OVERLAY_CALIBRATION: str = "#6ea8ff"  # Theme::overlayCalibration()：叠加层：标定质心

#: QSS 占位符到色值的映射（上游 ``applyAppTheme`` 里的 ``put`` 调用）。
_TOKEN_MAP: dict[str, str] = {
    "window": WINDOW,
    "surface": SURFACE,
    "surfaceAlt": SURFACE_ALT,
    "border": BORDER,
    "borderStrong": BORDER_STRONG,
    "ink": INK,
    "text": TEXT,
    "textMuted": TEXT_MUTED,
    "textDim": TEXT_DIM,
    "faint": FAINT,
    "accent": ACCENT,
    "accentDeep": ACCENT_DEEP,
    "accentSoft": ACCENT_SOFT,
    "success": SUCCESS,
    "successSoft": SUCCESS_SOFT,
    "danger": DANGER,
    "dangerDeep": DANGER_DEEP,
    "dangerSoft": DANGER_SOFT,
    "warning": WARNING,
    "focus": FOCUS,
}

#: 界面基础字体（上游 ``applyAppTheme`` 里的 ``QFont``）。
BASE_FONT_FAMILY: str = "Microsoft YaHei UI"
#: 界面基础字号（磅）。
BASE_FONT_POINT_SIZE: float = 9.0

#: 离屏后端字体库为空时用于注册字体的候选文件（Windows 自带 + 常见 Linux 打包）。
#: 与 ``scripts/slm/capture_transfer_desktop_screens.py`` 的离屏字形修复同源。
_FONT_FILES: tuple[str, ...] = (
    str(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "msyh.ttc"),
    str(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "consola.ttf"),
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\consola.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
)

#: 当前生效的代理样式引用。``QApplication`` 在 C++ 侧接管样式对象，但 Python
#: 包装若被回收，``app.style()`` 会退化成基类、自绘箭头失效，故在此持有引用。
_ACTIVE_STYLE: ThemeStyle | None = None

_STYLE_SHEET_TEMPLATE = """
/* ---------- 基础 ---------- */
QWidget {
    color: ${text};
    font-family: "Microsoft YaHei UI";
    font-size: 9pt;
}
QMainWindow, QDialog {
    background-color: ${window};
}
QMainWindow > QWidget#centralwidget {
    background-color: ${window};
}
QLabel {
    background: transparent;
    color: ${text};
}
QToolTip {
    background-color: ${ink};
    color: ${window};
    border: 1px solid ${ink};
    padding: 5px 8px;
}

/* ---------- 顶部命令条 ---------- */
QFrame#topBar {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 10px;
}
QLabel#brandMark {
    background-color: ${accent};
    border-radius: 2px;
}
QLabel#brandTitle {
    color: ${ink};
    font-size: 13pt;
    font-weight: bold;
}
QLabel#brandTag {
    color: ${faint};
    font-family: "Consolas";
    font-size: 7pt;
}
QFrame#toolbarDivider {
    background-color: ${border};
    border: none;
}
QLabel#fieldLabel {
    color: ${textMuted};
    font-size: 8pt;
}
QLabel#sectionLabel {
    color: ${textMuted};
    font-size: 8pt;
    font-weight: bold;
}

/* ---------- 分组卡片 ---------- */
QGroupBox {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 10px;
    margin-top: 22px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    top: 2px;
    padding: 0 2px;
    background-color: transparent;
    color: ${ink};
    font-size: 10pt;
    font-weight: bold;
}
QFrame#card {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 12px;
}
QFrame#footer {
    background-color: ${surface};
    border: none;
    border-top: 1px solid ${border};
}
QFrame#divider {
    background-color: ${border};
    border: none;
}

/* ---------- 输入 ---------- */
/* 输入框右侧留白：给 ThemeStyle 自绘的上下箭头腾出位置，
   避免箭头压在数值上。 */
QAbstractSpinBox {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 7px;
    padding: 4px 20px 4px 8px;
    min-height: 20px;
    color: ${text};
    font-family: "Consolas", "Microsoft YaHei UI";
    selection-background-color: ${accent};
    selection-color: white;
}
QComboBox, QLineEdit {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 7px;
    padding: 4px 8px;
    min-height: 20px;
    color: ${text};
    font-family: "Consolas", "Microsoft YaHei UI";
    selection-background-color: ${accent};
    selection-color: white;
}
QAbstractSpinBox:hover, QComboBox:hover, QLineEdit:hover {
    border-color: ${borderStrong};
}
QAbstractSpinBox:focus, QComboBox:focus, QLineEdit:focus {
    border-color: ${focus};
}
/* 只读/禁用：底色改 surfaceAlt 以示不可编辑，但文字保持深灰（≥6:1），
   箭头一并隐藏，避免“看起来还能点”的误导。 */
QAbstractSpinBox[readOnly="true"] {
    background-color: ${surfaceAlt};
    color: ${textDim};
    border-color: ${border};
    padding-right: 8px;
}
QAbstractSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {
    background-color: ${surfaceAlt};
    color: ${textDim};
    border-color: ${border};
}
QAbstractSpinBox[readOnly="true"]::up-button,
QAbstractSpinBox[readOnly="true"]::down-button,
QAbstractSpinBox::up-button:disabled,
QAbstractSpinBox::down-button:disabled {
    width: 0px;
    height: 0px;
    border: none;
    background: none;
    image: none;
}
QComboBox QAbstractItemView {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 8px;
    padding: 4px;
    selection-background-color: ${accentSoft};
    selection-color: ${accentDeep};
}
QCheckBox, QRadioButton {
    spacing: 6px;
    color: ${text};
}
QCheckBox::indicator, QRadioButton::indicator {
    width: 15px;
    height: 15px;
}

/* ---------- 按钮：次 / 主 / 危险 / 运行 ---------- */
/* 两级规则：
   primary —— 卡内主操作与状态主按钮，青绿填充白字；
   danger  —— 破坏性次操作，白底 + 红字描边（暗场清零、清除标定统一走这一级）。
   「开启/停止闭环」的绿/红填充由 loopState 提供，属状态指示，不参与上述两级。 */
QPushButton {
    background-color: ${surface};
    border: 1px solid ${borderStrong};
    border-radius: 8px;
    padding: 6px 14px;
    min-height: 18px;
    color: ${text};
    font-weight: bold;
}
QPushButton:hover {
    background-color: ${accentSoft};
    border-color: ${accent};
    color: ${accentDeep};
}
QPushButton:pressed {
    background-color: ${surfaceAlt};
    border-color: ${accentDeep};
}
QPushButton:focus {
    border-color: ${focus};
}
QPushButton:disabled {
    background-color: ${surfaceAlt};
    border-color: ${border};
    color: ${textMuted};   /* 禁用仍保持可读：白底弱化靠底色/边框，不靠“看不见” */
}
QPushButton[variant="primary"], QPushButton#primaryButton {
    background-color: ${accent};
    border-color: ${accent};
    color: white;
}
QPushButton[variant="primary"]:hover, QPushButton#primaryButton:hover {
    background-color: ${accentDeep};
    border-color: ${accentDeep};
    color: white;
}
QPushButton[variant="primary"]:pressed, QPushButton#primaryButton:pressed {
    background-color: ${accentDeep};
    border-color: ${accentDeep};
}
QPushButton[variant="primary"]:disabled, QPushButton#primaryButton:disabled {
    background-color: ${surfaceAlt};
    border-color: ${border};
    color: ${textMuted};
}
QPushButton[variant="secondary"] {
    background-color: ${surface};
    border-color: ${borderStrong};
    color: ${text};
}
QPushButton[variant="secondary"]:hover {
    background-color: ${accentSoft};
    border-color: ${accent};
    color: ${accentDeep};
}
QPushButton[variant="secondary"]:pressed {
    background-color: ${surfaceAlt};
    border-color: ${accentDeep};
}
QPushButton[variant="danger"] {
    color: ${danger};
    border-color: #e3b5ae;
}
QPushButton[variant="danger"]:hover {
    background-color: ${dangerSoft};
    border-color: ${danger};
    color: ${dangerDeep};
}
QPushButton[variant="ghost"] {
    background-color: transparent;
    border-color: transparent;
    color: ${textMuted};
}
QPushButton[variant="ghost"]:hover {
    background-color: ${surfaceAlt};
    border-color: ${border};
    color: ${accentDeep};
}
QPushButton[loopState="idle"] {
    background-color: ${success};
    border-color: ${success};
    color: white;
}
QPushButton[loopState="idle"]:hover {
    background-color: #126b3d;
    border-color: #126b3d;
    color: white;
}
QPushButton[loopState="running"] {
    background-color: ${danger};
    border-color: ${danger};
    color: white;
}
QPushButton[loopState="running"]:hover {
    background-color: ${dangerDeep};
    border-color: ${dangerDeep};
    color: white;
}
QPushButton#settingsButton {
    background-color: ${surface};
    border-color: ${borderStrong};
    border-radius: 8px;
    padding: 5px 12px;
    color: ${text};
}
QPushButton#settingsButton:hover {
    background-color: ${accentSoft};
    border-color: ${accent};
    color: ${accentDeep};
}
/* 顶部命令条的相机下拉：与输入框同底色，字体回落到中文字族。 */
QComboBox#cameraCount, QComboBox#cameraType {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 7px;
    padding: 3px 8px;
    min-height: 20px;
    color: ${text};
    font-family: "Microsoft YaHei UI";
}
QComboBox#cameraCount:hover, QComboBox#cameraType:hover {
    border-color: ${borderStrong};
}
QComboBox#cameraCount:focus, QComboBox#cameraType:focus {
    border-color: ${focus};
}
QComboBox#cameraCount:disabled, QComboBox#cameraType:disabled {
    background-color: ${surfaceAlt};
    color: ${textDim};
    border-color: ${border};
}
QLabel#loopBadge {
    background-color: ${surfaceAlt};
    border: 1px solid ${border};
    border-radius: 8px;
    color: ${textMuted};
    font-size: 9pt;
    font-weight: bold;
}
QLabel#loopBadge[loopState="running"] {
    background-color: ${dangerSoft};
    border-color: #eec5bf;
    color: ${dangerDeep};
}

/* 快反状态行：首字符“●”即状态色点，整条只读，不参与点击。 */
QLabel#fsmStateLabel {
    background-color: ${surfaceAlt};
    border: 1px solid ${border};
    border-radius: 8px;
    padding: 4px 10px;
    color: ${textMuted};
    font-size: 8pt;
    font-weight: bold;
}
QLabel#fsmStateLabel[severity="idle"] {
    background-color: ${surfaceAlt};
    border-color: ${border};
    color: ${textMuted};
}
QLabel#fsmStateLabel[severity="info"] {
    background-color: ${accentSoft};
    border-color: #bfe0db;
    color: ${accentDeep};
}
QLabel#fsmStateLabel[severity="success"] {
    background-color: ${successSoft};
    border-color: #bfe3cd;
    color: #126b3d;   /* 深绿：#E8F6EE 上 ≈5.9:1，保持状态色但可读 */
}

/* ---------- 状态栏 ---------- */
QStatusBar {
    background-color: ${surface};
    border-top: 1px solid ${border};
}
QStatusBar::item {
    border: none;
}
QLabel#statusLabel {
    color: ${textMuted};
    padding: 3px 8px;
}
QLabel#statusLabel[severity="normal"] {
    color: ${textMuted};
}
QLabel#statusLabel[severity="success"] {
    color: ${success};
}
QLabel#statusLabel[severity="warning"] {
    color: ${warning};
}
QLabel#statusLabel[severity="error"] {
    color: ${danger};
    font-weight: bold;
}

/* ---------- 数据/曲线读数 ---------- */
QLabel[role="columnHeader"] {
    color: ${textMuted};
    font-size: 8pt;
    font-weight: bold;
}
QLabel[role="rowHeader"] {
    color: ${textMuted};
    font-size: 8pt;
}
QLabel#processingRate, QLabel#storedCount {
    color: ${ink};
    font-family: "Consolas";
    font-size: 12pt;
    font-weight: bold;
}
QLabel#deltaX, QLabel#deltaY {
    color: ${ink};
    font-family: "Consolas";
    font-size: 14pt;
    font-weight: bold;
}

/* ---------- 二级设置窗口 ---------- */
QLabel#titleLabel {
    color: ${ink};
    font-size: 15pt;
    font-weight: bold;
}
QLabel#subtitleLabel {
    color: ${textMuted};
    font-size: 8pt;
}
QLabel#cardTitle {
    color: ${ink};
    font-size: 10pt;
    font-weight: bold;
}
QLabel#hintLabel {
    color: ${textMuted};
    font-size: 8pt;
}
QLabel#inlineHint {
    color: ${textMuted};
    font-size: 8pt;
}
QLabel#errorLabel {
    color: ${danger};
    font-size: 8pt;
    font-weight: bold;
}
QLabel#footerHint {
    color: ${textMuted};
    font-size: 8pt;
}
QLabel#indexChip {
    background-color: ${accentSoft};
    color: ${accentDeep};
    border-radius: 5px;
    font-family: "Consolas";
    font-size: 8pt;
    font-weight: bold;
}
QLabel#cardTag {
    background-color: ${surfaceAlt};
    color: ${textMuted};
    border: 1px solid ${border};
    border-radius: 4px;
    padding: 2px 7px;
    font-family: "Consolas";
    font-size: 7pt;
}

/* ---------- 滚动区 / 菜单 ---------- */
QScrollArea, QScrollArea > QWidget > QWidget {
    background: transparent;
    border: none;
}
QWidget#scrollContent {
    background-color: ${window};
}
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background-color: ${borderStrong};
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background-color: ${textMuted};
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
}
QMenu {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 8px;
    padding: 4px;
}
QMenu::item {
    padding: 5px 16px 5px 10px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: ${accentSoft};
    color: ${accentDeep};
}
QMenu::separator {
    height: 1px;
    background-color: ${border};
    margin: 4px 8px;
}
"""


def _expand_tokens(template: str) -> str:
    """把 QSS 模板里的 ``${token}`` 占位符替换为色值。

    Args:
        template: 含 ``${token}`` 占位符的样式表模板。

    Returns:
        替换完毕的样式表；模板里没有的占位符原样保留。
    """
    for name, value in _TOKEN_MAP.items():
        template = template.replace("${" + name + "}", value)
    return template


#: 应用级样式表（``theme.cpp`` 的 ``kStyleSheet`` 全量翻译，已替换色值）。
STYLE_SHEET: str = _expand_tokens(_STYLE_SHEET_TEMPLATE)


class ThemeStyle(QProxyStyle):
    """Fusion 基线上的代理样式：统一自绘微调箭头（对应上游 ``ThemeStyle``）。

    QSS 一旦接管输入框，Qt 不再画默认三角箭头；这里在基础样式上补一枚
    小箭头，尺寸与颜色跟随主题，不引入图片资源。
    """

    def __init__(self, base: QStyle | None = None) -> None:
        super().__init__(base)

    def drawPrimitive(
        self,
        element: QStyle.PrimitiveElement,
        option: QStyleOption,
        painter: QPainter,
        widget: QWidget | None = None,
    ) -> None:
        """拦截上下箭头图元并自绘，其余委托基类。

        Args:
            element: 待绘制的图元。
            option: 绘图选项（含位置矩形与状态）。
            painter: 画笔。
            widget: 关联控件，可为 ``None``。
        """
        up_elements = (
            QStyle.PrimitiveElement.PE_IndicatorSpinUp,
            QStyle.PrimitiveElement.PE_IndicatorArrowUp,
        )
        down_elements = (
            QStyle.PrimitiveElement.PE_IndicatorSpinDown,
            QStyle.PrimitiveElement.PE_IndicatorArrowDown,
        )
        if element in up_elements:
            self._draw_chevron(option, painter, up=True)
            return
        if element in down_elements:
            self._draw_chevron(option, painter, up=False)
            return
        super().drawPrimitive(element, option, painter, widget)

    @staticmethod
    def _draw_chevron(
        option: QStyleOption,
        painter: QPainter,
        *,
        up: bool,
    ) -> None:
        """在给定矩形内画一枚小三角箭头。

        Args:
            option: 绘图选项；矩形与启用状态取自此处。
            painter: 画笔。
            up: ``True`` 画朝上的箭头，``False`` 画朝下的箭头。
        """
        if option is None or painter is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
        painter.setBrush(QColor(TEXT_MUTED if enabled else FAINT))
        box = QRectF(option.rect)
        half_width = 3.5
        height = 4.0
        center = box.center()
        triangle = QPolygonF()
        if up:
            triangle.append(QPointF(center.x() - half_width, center.y() + height / 2.0))
            triangle.append(QPointF(center.x() + half_width, center.y() + height / 2.0))
            triangle.append(QPointF(center.x(), center.y() - height / 2.0))
        else:
            triangle.append(QPointF(center.x() - half_width, center.y() - height / 2.0))
            triangle.append(QPointF(center.x() + half_width, center.y() - height / 2.0))
            triangle.append(QPointF(center.x(), center.y() + height / 2.0))
        painter.drawPolygon(triangle)
        painter.restore()


def _ensure_fonts_available() -> None:
    """保证字体库里有带中文字形的家族，否则离屏抓取会把所有文字渲成方框。

    ``QT_QPA_PLATFORM=offscreen`` 下 Qt 不枚举系统字体，
    ``QFontDatabase.families()`` 返回空列表；此时 ``setFont`` 与 QSS 的
    ``font-family`` 都指向未注册家族，每个汉字都退化为方框（tofu）。
    只在目标家族缺失时按路径显式注册，正常桌面环境零改动。
    """
    families = set(QFontDatabase.families())
    if {BASE_FONT_FAMILY, "Consolas"}.issubset(families):
        return
    for path in _FONT_FILES:
        if not Path(path).is_file():
            continue
        font_id = QFontDatabase.addApplicationFont(path)
        if font_id < 0:
            logger.warning("加载界面字体文件失败：{}", path)
    remaining = set(QFontDatabase.families())
    missing = {"Microsoft YaHei UI", "Consolas"} - remaining
    if missing:
        logger.warning("界面字体仍缺失（离屏渲染可能显示方框）：{}", sorted(missing))


def apply_theme(app: QApplication) -> None:
    """给应用套上主题（Fusion 基线 + 自绘箭头 + 全局 QSS + 基础字体）。

    应在创建窗口前调用一次。离屏环境下先注册字体文件，保证中文与等宽字体
    有字形可用。

    Args:
        app: 目标应用对象。
    """
    global _ACTIVE_STYLE
    _ensure_fonts_available()
    fusion = QStyleFactory.create("Fusion")
    if fusion is not None:
        style = ThemeStyle(fusion)
        _ACTIVE_STYLE = style
        app.setStyle(style)
    font = QFont(BASE_FONT_FAMILY)
    font.setPointSizeF(BASE_FONT_POINT_SIZE)
    app.setFont(font)
    app.setStyleSheet(STYLE_SHEET)


def make_section_label(text: str, parent: QWidget | None = None) -> QLabel:
    """创建小标题标签（对应上游 ``makeSectionLabel``）。

    Args:
        text: 标题文本。
        parent: 父控件。

    Returns:
        objectName 为 ``sectionLabel`` 的标签。
    """
    label = QLabel(text, parent)
    label.setObjectName("sectionLabel")
    return label


def make_hairline(parent: QWidget | None = None) -> QFrame:
    """创建 1 像素分隔线（对应上游 ``makeHairline``）。

    Args:
        parent: 父控件。

    Returns:
        objectName 为 ``divider`` 的分隔线。
    """
    line = QFrame(parent)
    line.setObjectName("divider")
    line.setFixedHeight(1)
    line.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    return line


def make_field_label(text: str, parent: QWidget | None = None) -> QLabel:
    """创建字段名标签（对应上游 ``makeFieldLabel`` 的用途）。

    Args:
        text: 字段名文本。
        parent: 父控件。

    Returns:
        objectName 为 ``fieldLabel`` 的标签。
    """
    label = QLabel(text, parent)
    label.setObjectName("fieldLabel")
    return label


def format_readout(spin: QDoubleSpinBox, decimals: int = 2) -> str:
    """把只读读数框排版成统一格式（对应上游 ``formatReadout``）。

    右对齐、固定小数位、去掉微调箭头（数据由采集/控制线程写入），并返回
    当前值的文本。

    Args:
        spin: 只读读数框。
        decimals: 显示小数位数，默认 2。

    Returns:
        当前值按 ``decimals`` 位小数格式化后的文本。
    """
    if spin is None:
        return ""
    spin.setDecimals(decimals)
    spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    spin.setMinimumWidth(62)
    return f"{spin.value():.{decimals}f}"


def format_value(spin: QDoubleSpinBox, decimals: int) -> str:
    """把可编辑数值框排版成统一格式（对应上游 ``formatValue``）。

    同样右对齐与统一小数位，但保留微调箭头供鼠标调整，并返回当前值文本。

    Args:
        spin: 可编辑数值框。
        decimals: 显示小数位数。

    Returns:
        当前值按 ``decimals`` 位小数格式化后的文本。
    """
    if spin is None:
        return ""
    spin.setDecimals(decimals)
    spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    spin.setMinimumWidth(78)
    return f"{spin.value():.{decimals}f}"


def format_integer(spin: QSpinBox) -> str:
    """把整数框排版成统一格式（对应上游 ``formatInteger``）。

    右对齐并返回不带小数位的整数文本，避免把整数显示成 ``1.00``。

    Args:
        spin: 整数框。

    Returns:
        当前值的整数文本。
    """
    if spin is None:
        return ""
    spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    spin.setMinimumWidth(56)
    return str(int(spin.value()))


def repolish(widget: QWidget) -> None:
    """重新抛光控件，使属性选择器立即生效（对应上游同名 helper）。

    Args:
        widget: 目标控件；为 ``None`` 时直接返回。
    """
    if widget is None:
        return
    style = widget.style()
    if style is None:
        return
    style.unpolish(widget)
    style.polish(widget)


def set_button_variant(button: QPushButton, variant: str) -> None:
    """设置按钮的视觉层级（对应上游 ``setProperty("variant", ...)``）。

    Args:
        button: 目标按钮。
        variant: 层级名，取 ``primary`` / ``secondary`` / ``danger`` / ``ghost``。
    """
    if button is None:
        return
    button.setProperty("variant", variant)
    repolish(button)


__all__ = [
    "ACCENT",
    "ACCENT_DEEP",
    "ACCENT_SOFT",
    "BORDER",
    "BORDER_STRONG",
    "CURVE_AXIS",
    "CURVE_BORDER",
    "CURVE_CANVAS",
    "CURVE_GRID",
    "CURVE_GRID_MINOR",
    "CURVE_X",
    "CURVE_Y",
    "CURVE_ZERO",
    "DANGER",
    "DANGER_DEEP",
    "DANGER_SOFT",
    "FAINT",
    "FOCUS",
    "IMAGE_BORDER",
    "IMAGE_SUB_TEXT",
    "IMAGE_TEXT",
    "IMAGE_WELL",
    "INK",
    "OVERLAY_BAD",
    "OVERLAY_CALIBRATION",
    "OVERLAY_GOOD",
    "OVERLAY_WARN",
    "STYLE_SHEET",
    "SUCCESS",
    "SUCCESS_SOFT",
    "SURFACE",
    "SURFACE_ALT",
    "TEXT",
    "TEXT_DIM",
    "TEXT_MUTED",
    "ThemeStyle",
    "WARNING",
    "WINDOW",
    "apply_theme",
    "format_integer",
    "format_readout",
    "format_value",
    "make_field_label",
    "make_hairline",
    "make_section_label",
    "repolish",
    "set_button_variant",
]
