"""AO-Shaping 桌面外壳: 左侧导航 + 右侧页面栈。

为什么要有这一层
----------------
仓库里有两套互不相干的桌面界面: 光束质量分析 (CCD 侧) 与 SLM 迁移学习闭环整形
(SLM 侧)。它们各有各的设备生命周期 (CCD 相机 / SLM 句柄), 硬塞进同一个窗口会
互相抢设备; 但把它们做成两个独立进程, 操作员又要在两个窗口之间来回切, 看不到
「当前光路到底在跑什么」。这一层给两者一个共同的门面: 一条窄导航栏 + 一个页面栈。

设计取舍
--------
* **页 0 直接嵌入既有的 :class:`BeamQualityApp`** (整个窗口, 不只是它的内容区)。
  它自带菜单栏与状态栏, 而状态栏上有「已处理 N 帧 | UI x fps」——那是操作员判断
  画面流是否正常的唯一读数, 丢了就没法用。所以外壳**不设自己的状态栏**, 否则两条
  状态栏上下叠在一起, 像两个应用挤在一个框里。切页只更新导航项的选中态,
  不再显示额外提示。
* **导航分五组**: 光束质量 / 动态整形 / 闭环整形 / 历史回放 / 波前校正。
  原来的 8 个页面收进 5 个导航项: 「动态整形」下分「SLM动态整形」「持续整形」
  两个子标签, 「闭环整形」下分「迁移学习闭环整形」「实测闭环动态整形」「离轴闭环」
  三个子标签。分组页与子标签页面都**惰性创建并缓存**: 没点到的组不建容器,
  没选中的子标签不建页面。每个导航项与子标签的用途说明放在悬停提示 (tooltip) 里,
  导航栏仍只显示单行短标签。
* **子页面惰性创建**。迁移学习闭环整形页在导入时会拉起 torch (物理预测
  模型的拟合与可微合成都在 torch 上), 冷启动要多花好几秒, 所以首次选中该子标签
  时先显示占位并在后台预热; SLM 整形页与实测闭环动态整形页、持续整形页、
  离轴闭环页也只在实际选到时创建 —— 后者还会拉 SLM/CCD 驱动, 更不该为冷启动买单。
  看光束质量页的人不该为这些页面的初始化代价付费, 更不该因为没打算用的页而被碰设备。
* **窄导航栏**: 120 px 一列, 每项只有一行短标题与状态点, 不放副标题或底部提示,
  把尽可能多的横向空间留给页面内容。超过可用宽度的长名在导航栏缩成短标签,
  全名与用法说明由悬停提示承担。

配色
----
导航栏**不写死颜色**: 标题、副标题、状态点都从当前调色板派生, 这样应用在暗色与
亮色系统主题下都读得清 —— 写死浅色字会在另一种主题里变成「浅底浅字」。

线程约定
--------
外壳本身不做任何阻塞工作: 两个页面各自管理自己的后台线程 (光束质量页有单线程
``QThreadPool`` 跑相机的秒级操作, 迁移学习页有单线程池跑整场会话)。切页不打断
后台作业 —— 页 0 的相机流会继续跑, 页 1 的会话也会继续跑。
"""

from __future__ import annotations

import sys
from collections.abc import Callable

from loguru import logger
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenuBar,
    QMessageBox,
    QSizePolicy,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ao_shaping.gui.ccd.beam_quality.app import BeamQualityApp
from ao_shaping.gui.utils.about import AboutDialog
from ao_shaping.utils.io.file import ROOT_DIR

__all__ = ["DesktopShellApp", "main"]

#: 导航项: (导航短标签, 页面全名)。说明统一放在悬停提示里, 导航栏只放单行短标签。
#: 动态整形与闭环整形是分组页, 各自用子标签承载原页面 (见 _DYNAMIC_TABS /
#: _CLOSED_LOOP_TABS), 子标签页面首次点开时才创建并缓存。
_NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("光束质量", "光束质量"),
    ("动态整形", "动态整形"),
    ("闭环整形", "闭环整形"),
    ("历史回放", "历史数据归档回放"),
    ("波前校正", "波前校正 SLM 集成界面"),
)

#: 切页说明 (导航项悬停提示, 不占导航栏宽度)。
_NAV_HINTS: tuple[str, ...] = (
    "光束质量: 选信号源后点「打开」; 相机操作在后台线程, 不冻界面",
    "动态整形: 含 SLM动态整形 与 持续整形 两个子标签; 开始前确认占用 SLM 与 CCD",
    "闭环整形: 含 迁移学习闭环整形、实测闭环动态整形、离轴闭环 三个子标签; "
    "迁移学习页首次点开后台预热 torch, 切页不打断会话; 开始前确认占用 SLM 与 CCD",
    "历史数据归档回放: 左侧选择历史会话, 右侧查看归档记录与标定光路信息; 纯离线",
    "波前校正 SLM 集成界面: 波前传感器驱动的 SLM 相位校正流程; 离线预览, 不操作设备",
)

#: 动态整形分组下的子标签: (标签, 悬停说明)。
_DYNAMIC_TABS: tuple[tuple[str, str], ...] = (
    (
        "SLM动态整形",
        "SLM动态整形: 设目标与起点, 相位分中间步逼近目标; 可暂停、续播、停止；"
        "开始前确认占用 SLM 与 CCD",
    ),
    (
        "持续整形",
        "持续整形 · 矩形过渡: 初始矩形沿路径点推进到最终矩形再保持；"
        "开始前确认占用 SLM 与 CCD",
    ),
)

#: 闭环整形分组下的子标签: (标签, 悬停说明)。
_CLOSED_LOOP_TABS: tuple[tuple[str, str], ...] = (
    (
        "迁移学习闭环整形",
        "迁移学习闭环整形: 需要 torch, 首次点开后台预热, 切页不打断正在跑的会话",
    ),
    (
        "实测闭环动态整形",
        "实测闭环动态整形: CCD 实测误差驱动下一步；开始前确认占用 SLM 与 CCD",
    ),
    (
        "离轴闭环",
        "离轴光瞳门控动态闭环整形 (WS-OPMPC): 支持运行中随时切形、移位与缩放；"
        "开始前确认占用 SLM 与 CCD",
    ),
)

#: 导航栏宽度 (px)。压缩到只放单行标题 + 状态点, 不抢页面。
_RAIL_WIDTH = 120

#: 光束质量页的离线快速说明。关于对话框里的在线手册只覆盖迁移学习页,
#: 因此常用采集操作需要在外壳帮助菜单里有自己的入口。
_BEAM_QUALITY_HELP_TEXT = (
    "1. 选择相机源和设备序号, 点击「打开」; 也可选择仿真源离线查看。\n"
    "2. 修改曝光后点击对勾应用; 自动曝光开启时, 手动曝光控件不可用。\n"
    "3. 收到首帧后可保存快照, PNG 保留原始画面, 不含分析叠加层。\n"
    "4. 左侧「分析口径」说明拟合、饱和判据及跨页面交接范围。\n\n"
    "切换页面不会停止采集; 关闭窗口会停止当前帧源。"
)

#: 关窗时等预热线程落地的上限 (ms)。预热线程在 import torch 与页面模块, 首次冷启动
#: 实测约 8 s; 窗口先销毁而线程还在跑, 会让 Qt 在 GC 里碰到已回收的对象 (原生
#: access violation)。真的卡死在 import 里时也不该无限拖住关窗, 故取有界等待。
_WARM_CLOSE_GRACE_MS = 15_000

#: 状态点 / 标题高亮的强调色。蓝在暗色与亮色主题下都够醒目。
_ACCENT = QColor("#4a9eff")


def _dim(color: QColor, factor: float = 0.62) -> QColor:
    """把调色板颜色压暗一档 (亮色主题) —— 用来做次级文字。

    ``QColor.darker`` 在亮色主题下会把字压深, 在暗色主题下会把字压得更暗 (几乎
    看不见), 所以这里先按亮度判断方向: 底色暗就提亮, 底色亮就压暗。
    """
    if color.lightness() > 128:
        return color.darker(int(100 / factor))
    return color.lighter(int(100 / factor))


class _Dot(QWidget):
    """导航项左侧的状态点: 选中是实心亮蓝, 未选中是空心灰环。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active = False
        self.setFixedSize(8, 8)

    def set_active(self, active: bool) -> None:
        self._active = active
        self.update()

    def paintEvent(self, event) -> None:
        """Qt 覆写点 (驼峰命名由 Qt 决定)。"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._active:
            painter.setBrush(_ACCENT)
            painter.setPen(QPen(_ACCENT, 1.0))
        else:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(_dim(self.palette().color(self.backgroundRole())), 1.0))
        painter.drawEllipse(self.rect().adjusted(1, 1, -1, -1))


class _RailItem(QWidget):
    """导航项: 状态点 + 单行标题。

    用户要求「压缩宽度、不显示说明」: 副标题已移除, 每项只占一行 (状态点 + 标题)。
    选中态靠状态点与标题提亮表达, 不靠整块底色 —— 底色在暗色主题下容易和页面
    自己的分组框撞色。

    导航项是**可激活控件**, 不是装饰: 鼠标点击与键盘 (Tab 聚焦 + Enter/空格) 都
    发出 :attr:`activated`, 由 :class:`_Rail` 汇总成带页索引的 ``pageRequested``。
    少了这层接线, 整个外壳只剩页 0 能看 —— 页 1 / 页 2 / 页 3 会被惰性创建逻辑永远藏着。
    """

    #: 用户要求切到本项 (鼠标或键盘)。
    activated = Signal()

    def __init__(
        self,
        title: str,
        parent: QWidget | None = None,
        *,
        tooltip: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._selected = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(title)
        if tooltip:
            self.setToolTip(tooltip)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 7, 8, 7)
        layout.setSpacing(6)

        self._dot = _Dot()
        layout.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignVCenter)

        self._title = QLabel(title)
        layout.addWidget(self._title, 1)

        # 单行: 高度只容纳标题, 压缩纵向占用。
        self.setFixedHeight(34)
        self._restyle()

    def _restyle(self) -> None:
        """按当前调色板刷一遍文字颜色 (换主题时也要重刷)。"""
        text = self.palette().color(self.foregroundRole())
        self._title.setStyleSheet(
            f"color: {text.name()}; font-weight: {'600' if self._selected else '400'};"
        )

    def set_selected(self, selected: bool) -> None:
        """切换选中态。"""
        if self._selected == selected:
            return
        self._selected = selected
        self._dot.set_active(selected)
        self._restyle()

    def mouseReleaseEvent(self, event) -> None:
        """在项内松开左键 = 激活 (按下、拖出再松开不算, 与按钮一致)。"""
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(
            event.position().toPoint()
        ):
            self.activated.emit()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        """键盘也能切页: Tab 聚焦后 Enter / 空格激活。"""
        if event.key() in (
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Space,
        ):
            self.activated.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class _Rail(QWidget):
    """左侧导航栏: 品牌字样 + 一列导航项 + 底部提示。"""

    #: 用户点了第几页 (索引与 ``_NAV_ITEMS`` 一致)。
    pageRequested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(_RAIL_WIDTH)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._brand = QLabel("AO-Shaping")
        self._brand.setFont(QFont("", 12, QFont.Weight.DemiBold))
        layout.addWidget(self._brand)

        self._subtitle = QLabel("实验系统控制台")
        layout.addWidget(self._subtitle)

        self._rule = QFrame()
        self._rule.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(self._rule)

        self._items: list[_RailItem] = []
        for position, (title, full_name) in enumerate(_NAV_ITEMS):
            hint = _NAV_HINTS[position] if position < len(_NAV_HINTS) else ""
            tooltip = f"{full_name}\n{hint}" if hint else full_name
            item = _RailItem(title, tooltip=tooltip)
            # 绑死当前索引: 直接引用循环变量会让所有项都指向最后一页。
            item.activated.connect(
                lambda position=position: self.pageRequested.emit(position)
            )
            self._items.append(item)
            layout.addWidget(item)

        layout.addStretch(1)
        self._restyle()

    def _restyle(self) -> None:
        """品牌字样按调色板着色 (导航栏不再有逐页提示文本)。"""
        text = self.palette().color(self.foregroundRole())
        dim = _dim(text)
        self._brand.setStyleSheet(f"color: {text.name()}; padding: 18px 12px 2px 12px;")
        self._subtitle.setStyleSheet(f"color: {dim.name()}; padding: 0 12px 10px 12px;")
        self._rule.setStyleSheet(f"color: {_dim(text, 0.5).name()};")

    def set_current(self, index: int) -> None:
        for position, item in enumerate(self._items):
            item.set_selected(position == index)


class _LazyTabGroup(QWidget):
    """分组页容器: 顶部子标签栏, 每个子标签的页面在首次选中时才创建并缓存。

    容器本身只建 ``QTabWidget`` 与空槽位, 不实例化任何子页面。子标签首次被选中
    时调用绑定在该索引上的工厂; 工厂返回的控件放进槽位并缓存, 切走再切回不重建。
    异步准备的子标签 (迁移学习页) 工厂返回 ``None`` 并自行显示占位, 就绪后由
    外壳调用 :meth:`set_page` 填入真页面。
    """

    def __init__(
        self,
        entries: tuple[tuple[str, str], ...],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._factories: dict[int, Callable[[], QWidget | None]] = {}
        self._pages: dict[int, QWidget] = {}
        self._messages: dict[int, QLabel] = {}
        self._slot_layouts: list[QVBoxLayout] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.tabs = QTabWidget(self)
        self.tabs.setDocumentMode(True)
        layout.addWidget(self.tabs)
        for index, (label, tooltip) in enumerate(entries):
            slot = QWidget(self.tabs)
            slot_layout = QVBoxLayout(slot)
            slot_layout.setContentsMargins(0, 0, 0, 0)
            slot_layout.setSpacing(0)
            self._slot_layouts.append(slot_layout)
            self.tabs.addTab(slot, label)
            if tooltip:
                self.tabs.setTabToolTip(index, tooltip)
        self.tabs.currentChanged.connect(self._on_current_changed)

    def bind(self, index: int, factory: Callable[[], QWidget | None]) -> None:
        """绑定某个子标签的惰性工厂。"""
        self._factories[index] = factory

    def page(self, index: int) -> QWidget | None:
        """返回已创建并缓存的子标签页面; 未创建返回 ``None``。"""
        return self._pages.get(index)

    def ensure_current(self) -> QWidget | None:
        """确保当前选中的子标签页面已创建 (已缓存的直接返回)。"""
        return self.ensure(self.tabs.currentIndex())

    def ensure(self, index: int) -> QWidget | None:
        """按需创建指定子标签页面并缓存。"""
        if index in self._pages:
            return self._pages[index]
        factory = self._factories.get(index)
        if factory is None:
            return None
        widget = factory()
        if widget is not None:
            self.set_page(index, widget)
        return widget

    def show_message(
        self,
        index: int,
        text: str,
        *,
        object_name: str = "",
    ) -> QLabel:
        """在子标签槽位里显示占位/错误提示 (不创建页面)。"""
        existing = self._messages.get(index)
        if existing is not None:
            existing.setText(text)
            return existing
        label = QLabel(text, self.tabs.widget(index))
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        if object_name:
            label.setObjectName(object_name)
        self._slot_layouts[index].addWidget(label)
        self._messages[index] = label
        return label

    def set_page(self, index: int, widget: QWidget) -> None:
        """把子标签页面放进槽位并缓存, 同时移除占位提示。"""
        if self._pages.get(index) is widget:
            return
        old = self._pages.get(index)
        if old is not None:
            self._slot_layouts[index].removeWidget(old)
            old.setParent(None)
            old.deleteLater()
        message = self._messages.pop(index, None)
        if message is not None:
            self._slot_layouts[index].removeWidget(message)
            message.setParent(None)
            message.deleteLater()
        self._slot_layouts[index].addWidget(widget)
        self._pages[index] = widget
        widget.show()

    def _on_current_changed(self, index: int) -> None:
        if 0 <= index < len(self._slot_layouts):
            self.ensure(index)


class _WarmSignals(QObject):
    """后台预热的结果信号 (只经信号回主线程, 不碰控件)。"""

    ready = Signal()
    failed = Signal(str)


class _WarmTask(QRunnable):
    """后台线程预热迁移学习页的重依赖 (torch 与页面模块)。

    只做 import: 实测 ``import torch`` 约 3.5 s、页面模块导入约 4.5 s, 都是 GUI
    线程上最大的卡顿来源。控件构造留在主线程 (Qt 控件不能跨线程创建)。
    """

    def __init__(self) -> None:
        super().__init__()
        self.signals = _WarmSignals()

    def run(self) -> None:
        try:
            import torch  # noqa: F401
            import ao_shaping.gui.slm.transfer_desktop.page  # noqa: F401
        except Exception as exc:  # pragma: no cover  # policy: 环境/依赖缺失时降级为界面报错
            self.signals.failed.emit(str(exc))
            return
        self.signals.ready.emit()


class DesktopShellApp(QMainWindow):
    """AO-Shaping 桌面外壳: 窄导航 + 页面栈。

    页 0 是既有的光束质量分析 (整个窗口嵌进来); 页 1「动态整形」内含
    SLM动态整形 / 持续整形 两个子标签; 页 2「闭环整形」内含迁移学习闭环整形 /
    实测闭环动态整形 / 离轴闭环 三个子标签; 页 3 是历史数据归档回放;
    页 4 是波前校正 SLM 集成界面。分组页与子标签页面全部惰性创建并缓存:
    冷启动只建光束质量页, 子页面只在首次选中时才实例化, 之后切回不重建。
    窗口标题由外壳统一持有, 切页不会换标题 —— 操作员在各页之间移动时, 标题栏始终
    说明「这是哪个应用」。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AO-Shaping 实验系统控制台")
        _icon = ROOT_DIR / "camera_rotate.ico"
        if _icon.exists():
            self.setWindowIcon(QIcon(str(_icon)))
        self.resize(1560, 940)

        self._rail = _Rail(self)
        self._rail.pageRequested.connect(self.select_page)
        self._stack = QStackedWidget(self)
        self._stack.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )

        # 页 0: 光束质量 —— 立刻建好 (它是默认页, 而且不需要 torch)。
        self._beam_app = BeamQualityApp()
        self._stack.addWidget(self._beam_app)

        # 页 2 (闭环整形) 下的「迁移学习闭环整形」子标签 —— 惰性, 首次选中才预热。
        # 首次点到该子标签时先放占位提示, 后台预热依赖, 预热完成后在主线程构造
        # 真页面并替换占位 (见 _start_transfer_warmup)。
        self._transfer_page: QWidget | None = None
        self._transfer_placeholder: QLabel | None = None
        self._warm_pool = QThreadPool(self)
        self._warm_pool.setMaxThreadCount(1)
        self._warm_started = False
        # 预热任务的 Python 侧引用: ``QRunnable`` 在池里跑的时候若被 GC 回收,
        # 线程回调（以及它带的 ``_WarmSignals``）就悬空 —— 这是原生崩溃而不是异常。
        self._warm_task: _WarmTask | None = None
        self._closing = False

        # 分组页容器 —— 惰性, 首次切换到该导航项才建。
        self._dynamic_group: _LazyTabGroup | None = None
        self._closed_loop_group: _LazyTabGroup | None = None

        # 页 1 (动态整形) 子标签页面 —— 惰性, 首次选中对应子标签才建。
        # SLM 整形（动态过渡为主 tab）在下发时才拉 SLM 驱动; 持续整形连核心会话
        # 模块都在点「开始」之后才导入, 开跑前不碰任何设备。
        self._static_page: QWidget | None = None
        self._continuous_page: QWidget | None = None

        # 页 2 (闭环整形) 子标签页面 —— 惰性, 首次选中对应子标签才建;
        # 实测闭环与离轴闭环在操作员确认后才占用 SLM 与 CCD。
        self._closed_loop_page: QWidget | None = None
        self._ws_opmpc_page: QWidget | None = None

        # 页 3: 历史数据归档回放 —— 惰性, 切过去才建; 纯离线, 不碰设备与 torch。
        self._history_page: QWidget | None = None

        # 页 4: 波前校正 SLM 集成界面 —— 惰性, 切过去才建; 离线预览, 不操作设备。
        self._wfs_correction_page: QWidget | None = None

        central = QWidget(self)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._rail)
        layout.addWidget(self._stack, 1)
        self.setCentralWidget(central)

        self._rail.set_current(0)

        self._build_menu_bar()

    # ------------------------------------------------------------------ 菜单
    def _build_menu_bar(self) -> None:
        """菜单栏: 「帮助」含光束质量快速说明与版本/在线文档入口。

        外壳刻意不设自己的状态栏（页 0 的光束质量窗口自带状态栏, 叠两条状态栏很难看）。
        菜单栏放在窗口最上方, 是桌面软件的惯例位置, 也不占导航栏那 120 px 的窄列。
        """
        menu_bar = QMenuBar(self)
        menu_bar.setObjectName("shellMenuBar")
        help_menu = menu_bar.addMenu("帮助")
        beam_help_action = help_menu.addAction("光束质量操作说明")
        beam_help_action.setObjectName("shellBeamQualityHelpAction")
        beam_help_action.triggered.connect(self.show_beam_quality_help)
        about_action = help_menu.addAction("关于")
        about_action.setObjectName("shellAboutAction")
        about_action.triggered.connect(self.show_about)
        self.setMenuBar(menu_bar)

    def show_beam_quality_help(self) -> None:
        """显示光束质量常用操作, 不依赖网络或外部手册。"""
        QMessageBox.information(self, "光束质量操作说明", _BEAM_QUALITY_HELP_TEXT)

    def show_about(self) -> None:
        """弹出「关于」对话框（模态）。"""
        dialog = AboutDialog(self)
        dialog.exec()

    # ------------------------------------------------------------------ 页面
    def _transfer(self) -> QWidget:
        """「迁移学习闭环整形」真页面; 同步建好并缓存 (预热完成后调用, 切回来不重建)。

        加载时的相机自动探测在外壳里**关掉**: 光束质量页就在同一个窗口, 页面构造时
        已由 ``_seed_camera_from_beam_quality`` 取走操作员真打开过的那台。再枚举一次
        只会多付一次后台线程里的原生 SDK 首次 import (``drivers.ccd``/``drivers.adc``
        → ``gxipy``/``nidaqmx``), 而那次 import 正是本机 CPython 3.13 上进程级
        access violation 的爆点 (dump 停在 ``Garbage-collecting``, 栈上是
        ``CcdDetectTask → hardware_check``; 同类崩溃见 ``report/software-infra/logs/daily/todo_archive.md``
        的 tqdm monitor 记录)。独立启动的 ``transfer_desktop`` 应用仍保留自动探测。
        """
        if self._transfer_page is None:
            from ao_shaping.gui.slm.transfer_desktop import TransferPage

            self._transfer_page = TransferPage(auto_detect_ccd=False)
        return self._transfer_page

    def _prepare_transfer_tab(self) -> QWidget | None:
        """「迁移学习闭环整形」子标签首次选中: 槽位放占位并启动后台预热 (只一次)。

        真页面尚未就绪时返回 ``None``; 预热完成后由 ``_on_transfer_warm_ready``
        在主线程构造页面并填入同一个子标签槽位。
        """
        if self._closing:
            return None
        if self._transfer_page is not None:
            return self._transfer_page
        group = self._closed_loop_group
        if group is None:
            return None
        if self._transfer_placeholder is None:
            self._transfer_placeholder = group.show_message(
                0,
                "正在准备迁移学习闭环整形页…",
                object_name="transferPlaceholder",
            )
        elif not self._warm_started:
            self._transfer_placeholder.setText("正在准备迁移学习闭环整形页…")
        self._start_transfer_warmup()
        return None

    def _on_closed_loop_tab_clicked(self, index: int) -> None:
        """再次点击已选中的迁移学习子标签时允许重试 (预热失败后标签不变)。"""
        if index != 0 or self._closing:
            return
        if self._transfer_page is None and not self._warm_started:
            self._prepare_transfer_tab()

    def _start_transfer_warmup(self) -> None:
        if self._warm_started or self._transfer_page is not None:
            return
        self._warm_started = True
        task = _WarmTask()
        # 与 transfer 页的探测任务同一条约定: 自己持有引用, 并关掉 Qt 的自动删除,
        # 结论回来后再放手 —— 否则线程还在 import 时对象已被回收。
        task.setAutoDelete(False)
        self._warm_task = task
        task.signals.ready.connect(self._on_transfer_warm_ready)
        task.signals.failed.connect(self._on_transfer_warm_failed)
        self._warm_pool.start(task)

    def _on_transfer_warm_ready(self) -> None:
        """预热完成 (主线程): 构造真页面, 填入闭环整形页的迁移学习子标签。窗口已关则不再建。"""
        self._warm_task = None
        if self._closing or self._transfer_page is not None:
            return
        page = self._transfer()
        group = self._closed_loop_group
        if group is None:
            return
        group.set_page(0, page)
        self._transfer_placeholder = None

    def _on_transfer_warm_failed(self, message: str) -> None:
        """预热失败: 占位改成错误提示; 允许再次点击该子标签或导航项重试。"""
        self._warm_task = None
        self._warm_started = False
        if self._transfer_placeholder is not None:
            self._transfer_placeholder.setText(
                f"迁移学习闭环整形页加载失败：{message}\n"
                "请重新点击「迁移学习闭环整形」子标签或「闭环整形」导航项重试。"
            )

    def _static(self) -> QWidget:
        """惰性创建「SLM动态整形」子标签页; 建好之后缓存, 切回来不重建。

        页面容器以「动态过渡」为主 tab（相位沿时间轴分中间步逼近目标），
        原「单帧下发」保留为次 tab 供一次性定格检查。页面本身不 import SLM
        SDK，慢的东西在下发时才在后台线程拉起；惰性创建只是为了不在冷启动时
        多建一个页面对象。
        """
        if self._static_page is None:
            from ao_shaping.gui.slm.dynamic_shaping_page import ShapingPage
            from ao_shaping.gui.slm.static_shaping_page import OpticalPathSnapshot

            # 桌面控制台无 Streamlit 会话，读不到 bench_settings.detected_state，
            # 因此默认注入「模型前向 / 未观测」快照：界面会显式声明光路假设未验证，
            # 下发元数据也会记录 observed=False。未来若 shell 接入标定来源，在此
            # 构造 calibrated 快照传入即可。
            self._static_page = ShapingPage(
                optical_path=OpticalPathSnapshot(source="model_forward")
            )
        return self._static_page

    def _closed_loop(self) -> QWidget:
        """惰性创建「实测闭环动态整形」子标签页; 建好之后缓存, 切回来不重建。

        构造页面只搭控件: 不 import torch、不打开 SLM 或 CCD。设备占用发生在
        操作员点「开始闭环」并在确认框里确认之后 (页面内部专用 worker 线程)。
        """
        if self._closed_loop_page is None:
            from ao_shaping.gui.slm.closed_loop_shaping_page import ClosedLoopShapingPage

            self._closed_loop_page = ClosedLoopShapingPage()
        return self._closed_loop_page

    def _continuous(self) -> QWidget:
        """惰性创建「持续整形」子标签页; 建好之后缓存, 切回来不重建。

        构造页面只搭控件: 不 import 核心会话模块、不 import 驱动、不开线程。
        bench 与会话在操作员点「开始持续整形」并在确认框里确认之后, 才由页面内部
        的专用 worker 线程构造 —— 切页因此不会打断正在跑的会话或相机流。
        """
        if self._continuous_page is None:
            from ao_shaping.gui.slm.continuous_shaping_page import ContinuousShapingPage

            self._continuous_page = ContinuousShapingPage()
        return self._continuous_page

    def _ws_opmpc(self) -> QWidget:
        """惰性创建「离轴闭环」子标签页 (离轴光瞳门控动态闭环 WS-OPMPC); 建好后缓存。"""
        if self._ws_opmpc_page is None:
            from ao_shaping.gui.slm.ws_opmpc_page import WSOPMPCShapingPage

            self._ws_opmpc_page = WSOPMPCShapingPage()
        return self._ws_opmpc_page

    def _history(self) -> QWidget:
        """惰性创建页 3 (历史数据归档回放); 建好后缓存。纯离线, 不导入 torch。"""
        if self._history_page is None:
            from ao_shaping.gui.slm.transfer_desktop.history_replay_page import (
                HistoryReplayPage,
            )

            self._history_page = HistoryReplayPage()
        return self._history_page

    def _wfs_correction(self) -> QWidget:
        """惰性创建页 4 (波前校正 SLM 集成界面); 建好后缓存。离线预览, 不操作设备。"""
        if self._wfs_correction_page is None:
            from ao_shaping.gui.zernike.correction_page import WFSCorrectionPage

            self._wfs_correction_page = WFSCorrectionPage()
        return self._wfs_correction_page

    def _make_dynamic_group(self) -> _LazyTabGroup:
        group = _LazyTabGroup(_DYNAMIC_TABS, self)
        group.bind(0, self._static)
        group.bind(1, self._continuous)
        return group

    def _make_closed_loop_group(self) -> _LazyTabGroup:
        group = _LazyTabGroup(_CLOSED_LOOP_TABS, self)
        group.bind(0, self._prepare_transfer_tab)
        group.bind(1, self._closed_loop)
        group.bind(2, self._ws_opmpc)
        group.tabs.tabBarClicked.connect(self._on_closed_loop_tab_clicked)
        return group

    def _dynamic_tabs(self) -> _LazyTabGroup:
        """「动态整形」分组页: 只建子标签栏, 子页面首次选中时才创建并缓存。"""
        if self._dynamic_group is None:
            self._dynamic_group = self._make_dynamic_group()
        self._dynamic_group.ensure_current()
        return self._dynamic_group

    def _closed_loop_tabs(self) -> _LazyTabGroup:
        """「闭环整形」分组页: 迁移学习预热 + 实测闭环 + 离轴闭环三个子标签。"""
        if self._closed_loop_group is None:
            self._closed_loop_group = self._make_closed_loop_group()
        self._closed_loop_group.ensure_current()
        return self._closed_loop_group

    def _preselect_subtab(self, page_index: int, sub_index: int) -> None:
        """程序化切子标签时先建分组容器并选中目标标签, 避免顺带建默认子页。"""
        if page_index == 1 and self._dynamic_group is None:
            group = self._make_dynamic_group()
            self._dynamic_group = group
            group.tabs.setCurrentIndex(max(0, min(sub_index, group.tabs.count() - 1)))
        elif page_index == 2 and self._closed_loop_group is None:
            group = self._make_closed_loop_group()
            self._closed_loop_group = group
            group.tabs.setCurrentIndex(max(0, min(sub_index, group.tabs.count() - 1)))

    def _page_for(self, index: int) -> QWidget:
        """按导航索引取页面 (0 光束质量 / 1 动态整形 / 2 闭环整形 /
        3 历史回放 / 4 波前校正); 分组页的子标签页面由容器按需创建。"""
        if index == 1:
            return self._dynamic_tabs()
        if index == 2:
            return self._closed_loop_tabs()
        if index == 3:
            return self._history()
        if index == 4:
            return self._wfs_correction()
        return self._beam_app

    def _sync_stack(self, index: int) -> None:
        """把导航栏的选中态与页面栈对齐。"""
        self._rail.set_current(index)
        if index == 0:
            self._stack.setCurrentIndex(0)
            return
        widget = self._page_for(index)
        if self._stack.indexOf(widget) < 0:
            self._stack.addWidget(widget)
        self._stack.setCurrentWidget(widget)
        if isinstance(widget, _LazyTabGroup):
            widget.ensure_current()

    def select_page(self, index: int) -> None:
        """切页 (0 = 光束质量, 1 = 动态整形, 2 = 闭环整形, 3 = 历史回放,
        4 = 波前校正)。"""
        self._sync_stack(max(0, min(index, len(_NAV_ITEMS) - 1)))

    def select_sub_page(self, index: int, sub_index: int) -> None:
        """切到分组页 ``index`` 的第 ``sub_index`` 个子标签 (0 起)。

        子标签页面同样惰性创建并缓存; 非分组页忽略子索引。
        """
        page_index = max(0, min(index, len(_NAV_ITEMS) - 1))
        self._preselect_subtab(page_index, sub_index)
        self._sync_stack(page_index)
        widget = self._stack.currentWidget()
        if isinstance(widget, _LazyTabGroup):
            target = max(0, min(sub_index, widget.tabs.count() - 1))
            widget.tabs.setCurrentIndex(target)
            widget.ensure_current()

    # ------------------------------------------------------------------ 事件
    def closeEvent(self, event) -> None:
        """关窗: 先让页面自己收尾 (停相机 / 停后台作业), 再关。

        子页面的 ``closeEvent`` 不会被 Qt 自动转发, 所以这里显式转发 ——
        光束质量页的相机流不关就会占着设备。
        """
        self._closing = True
        # 预热线程 (import torch + 页面模块) 必须落地后才能让外壳销毁: 池虽是子对象,
        # 线程还活着时页面/信号对象先被回收就是原生 access violation, 不是异常。
        # 先清掉排队项, 再对在飞的那一个做有界等待。
        self._warm_pool.clear()
        if not self._warm_pool.waitForDone(_WARM_CLOSE_GRACE_MS):
            logger.warning(
                "预热线程未在 {} ms 内结束, 关窗不再等待", _WARM_CLOSE_GRACE_MS
            )
        for widget in (
            self._beam_app,
            self._transfer_page,
            self._static_page,
            self._closed_loop_page,
            self._continuous_page,
            self._ws_opmpc_page,
            self._history_page,
            self._wfs_correction_page,
        ):
            if widget is None:
                continue
            widget.close()
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> int:
    """启动桌面外壳 (``python -m ao_shaping.gui.ccd.beam_quality.shell``)。"""
    app = QApplication.instance()
    if app is None:
        app = QApplication(list(sys.argv) if argv is None else list(argv))
    # Fusion: 跨平台的统一样式, 避免同一套界面在两台机器上长得不一样。
    app.setStyle("Fusion")
    app.setApplicationName("ao-shaping-console")
    window = DesktopShellApp()
    window.show()
    return int(app.exec())


if __name__ == "__main__":  # 也允许 python -m ao_shaping.gui.ccd.beam_quality.shell
    raise SystemExit(main())
