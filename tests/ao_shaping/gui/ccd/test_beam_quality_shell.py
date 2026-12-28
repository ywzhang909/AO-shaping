"""桌面外壳 (多页导航) 的离屏交互测试。

外壳的价值全在「能切页」: 导航收拢为五组 (光束质量 / 动态整形 / 闭环整形 /
历史回放 / 波前校正), 动态整形与闭环整形用子标签承载多个页面, 子标签页面只在
首次选中时才实例化并缓存。这里用离屏 ``QApplication`` 直接模拟点击, 把
「导航项只是装饰」「冷启动就拉起 torch / 建子页面」这类回归挡在 CI 里。
"""

from __future__ import annotations

import os

# 必须在任何 QApplication 之前设置: CI / 无显示环境走离屏后端。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from ao_shaping.gui.ccd.beam_quality.shell import DesktopShellApp


@pytest.fixture(scope="module")
def app() -> QApplication:
    """离屏 QApplication (一个进程只能有一个)。"""
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


@pytest.fixture()
def shell(app: QApplication):
    """新建外壳并显示; 关闭时走 closeEvent 收尾, 不留下在飞作业。"""
    window = DesktopShellApp()
    window.show()
    app.processEvents()
    yield window
    window.close()
    app.processEvents()


@pytest.fixture()
def quiet_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    """不启动真实 torch 预热 (只验证导航与惰性创建时用)。"""
    from ao_shaping.gui.ccd.beam_quality import shell as shell_module

    monkeypatch.setattr(
        shell_module.DesktopShellApp, "_start_transfer_warmup", lambda self: None
    )


@pytest.fixture()
def held_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    """把后台预热换成空任务: 占位保持到测试手动放行, 不导入 torch。"""
    from ao_shaping.gui.ccd.beam_quality import shell as shell_module

    class _HeldWarm(shell_module._WarmTask):
        def run(self) -> None:  # 不做任何导入: 占位保持到手动放行
            return

    monkeypatch.setattr(shell_module, "_WarmTask", _HeldWarm)


def _click_item(window: DesktopShellApp, index: int, app: QApplication) -> None:
    """在导航项中心模拟一次左键点击 (与真实鼠标事件同一条路径)。"""
    item = window._rail._items[index]
    assert item.isVisible(), f"导航项 {index} 应可见"
    QTest.mouseClick(item, Qt.MouseButton.LeftButton, pos=item.rect().center())
    app.processEvents()


def _click_subtab(
    window: DesktopShellApp, group_index: int, sub_index: int, app: QApplication
) -> None:
    """点击分组页的子标签栏 (真实鼠标路径), 触发按需创建。"""
    group = window._page_for(group_index)
    tabs = group.tabs
    assert sub_index < tabs.count(), f"分组页 {group_index} 没有子标签 {sub_index}"
    rect = tabs.tabBar().tabRect(sub_index)
    QTest.mouseClick(tabs.tabBar(), Qt.MouseButton.LeftButton, pos=rect.center())
    app.processEvents()


def _wait_for_transfer_page(app: QApplication, window: DesktopShellApp) -> None:
    """等后台预热完成并在主线程填入真页面 (超时则失败, 不挂住测试)。"""
    import time

    deadline = time.monotonic() + 120
    while window._transfer_page is None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    assert window._transfer_page is not None, "后台预热未在限时内完成"


def test_first_page_is_beam_quality_and_pages_are_lazy(app, shell) -> None:
    assert shell._stack.currentIndex() == 0
    assert shell._stack.currentWidget() is shell._beam_app
    # 冷启动不该拉起 torch / 建分组容器 / 实例化任何子标签页面。
    assert shell._transfer_page is None
    assert shell._dynamic_group is None
    assert shell._closed_loop_group is None
    assert shell._static_page is None
    assert shell._continuous_page is None
    assert shell._closed_loop_page is None
    assert shell._ws_opmpc_page is None
    assert shell._history_page is None
    assert shell._wfs_correction_page is None


def test_beam_quality_help_is_available_offline(app, shell, monkeypatch) -> None:
    """光束质量有自己的离线帮助, 不必打开仅覆盖迁移学习页的在线手册。"""
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QMessageBox

    from ao_shaping.gui.ccd.beam_quality.shell import _BEAM_QUALITY_HELP_TEXT

    calls: list[tuple[object, str, str]] = []

    def _fake_information(parent: object, title: str, text: str) -> None:
        calls.append((parent, title, text))

    monkeypatch.setattr(QMessageBox, "information", _fake_information)
    action = shell.findChild(QAction, "shellBeamQualityHelpAction")
    assert action is not None
    action.trigger()
    assert calls == [(shell, "光束质量操作说明", _BEAM_QUALITY_HELP_TEXT)]
    assert "收到首帧后可保存快照" in calls[0][2]
    assert "切换页面不会停止采集" in calls[0][2]


def test_clicking_rail_shows_placeholder_then_real_transfer_page(
    app, shell, held_warmup
) -> None:
    """点到闭环整形组的迁移学习子标签: 先放占位, 预热完成后换成真页面。

    预热被换成一个可控的空任务, 占位状态因此确定可见 (不依赖 torch 是否已在进程里缓存)。
    """
    _click_item(shell, 2, app)

    assert shell._stack.currentWidget() is shell._closed_loop_group
    assert shell._closed_loop_group.tabs.currentIndex() == 0
    placeholder = shell._transfer_placeholder
    assert isinstance(placeholder, QLabel)
    assert placeholder.text() == "正在准备迁移学习闭环整形页…"
    assert shell._transfer_page is None
    # 同组的另外两个子标签尚未选中, 不该被顺带实例化。
    assert shell._closed_loop_page is None
    assert shell._ws_opmpc_page is None

    # 放行: 真预热完成后, 占位被真页面替换在同一子标签槽位里。
    shell._on_transfer_warm_ready()
    app.processEvents()
    assert shell._transfer_placeholder is None
    assert shell._transfer_page is not None
    assert shell._closed_loop_group.page(0) is shell._transfer_page
    assert shell._stack.currentWidget() is shell._closed_loop_group
    assert shell._closed_loop_group.tabs.currentIndex() == 0


def test_clicking_back_keeps_the_transfer_page_instance(app, shell) -> None:
    _click_item(shell, 2, app)
    _wait_for_transfer_page(app, shell)
    created = shell._transfer_page
    _click_item(shell, 0, app)

    assert shell._stack.currentIndex() == 0
    # 切回去不能重建页面: 否则正在跑的会话与已填参数都会丢。
    assert shell._transfer_page is created

    _click_item(shell, 2, app)
    _wait_for_transfer_page(app, shell)
    assert shell._stack.currentWidget() is shell._closed_loop_group
    assert shell._closed_loop_group.page(0) is created


def test_keyboard_activation_switches_page(app, shell) -> None:
    """没有鼠标时 (远程桌面 / 键盘操作) 也得能切页。"""
    item = shell._rail._items[1]
    item.setFocus()
    app.processEvents()
    QTest.keyClick(item, Qt.Key.Key_Return)
    app.processEvents()

    assert shell._stack.currentWidget() is shell._dynamic_group
    assert shell._static_page is not None


def test_warmup_runs_once_even_when_clicked_repeatedly(
    app, shell, monkeypatch, held_warmup
) -> None:
    """重复点闭环整形 / 迁移学习子标签只启动一次后台预热, 不会排队多份重依赖导入。"""
    starts: list[object] = []
    original = shell._warm_pool.start

    def _record(task, *a, **k):
        starts.append(task)
        return original(task, *a, **k)

    monkeypatch.setattr(shell._warm_pool, "start", _record)
    _click_item(shell, 2, app)
    _click_item(shell, 1, app)
    _click_item(shell, 2, app)
    _click_item(shell, 0, app)
    _click_item(shell, 2, app)

    assert len(starts) == 1
    assert shell._transfer_page is None
    assert shell._transfer_placeholder is not None


def test_select_page_is_idempotent_and_bounds_checked(app, shell) -> None:
    shell.select_page(1)
    assert shell._stack.currentWidget() is shell._dynamic_group
    shell.select_page(1)
    assert shell._stack.currentWidget() is shell._dynamic_group
    # 越界索引被钳到最后一页, 不抛异常 (键盘/程序调用都可能传进来)。
    # 页面栈只保存已创建的惰性页, 所以用当前控件而非物理栈索引判断逻辑页。
    shell.select_page(9)
    assert shell._wfs_correction_page is not None
    assert shell._stack.currentWidget() is shell._wfs_correction_page


def test_select_sub_page_creates_only_the_selected_subtab(
    app, quiet_warmup, shell
) -> None:
    """程序化切到子标签也只创建被选中的那个页面。"""
    shell.select_sub_page(1, 1)
    assert shell._stack.currentWidget() is shell._dynamic_group
    assert shell._dynamic_group.tabs.currentIndex() == 1
    assert shell._continuous_page is not None
    assert shell._static_page is None

    shell.select_sub_page(2, 2)
    assert shell._stack.currentWidget() is shell._closed_loop_group
    assert shell._closed_loop_group.tabs.currentIndex() == 2
    assert shell._ws_opmpc_page is not None
    assert shell._closed_loop_page is None
    assert shell._transfer_page is None


# ---------------------------------------------------------------------------
# Lane C: 压缩导航栏 (用户要求「压缩宽度、用竖排」, 去掉副标题与底部逐页说明)。
# ---------------------------------------------------------------------------


def test_rail_is_compressed_and_single_line(app, shell) -> None:
    """导航栏必须显著窄于旧的 220 px, 且每项只剩单行标题 (无副标题)。

    压缩是这次迭代的核心诉求, 钉死数值: 一旦有人把它改宽回去, 这条测试会拦住。
    """
    from ao_shaping.gui.ccd.beam_quality.shell import _RAIL_WIDTH, _RailItem

    assert _RAIL_WIDTH < 220
    item = shell._rail._items[0]
    assert isinstance(item, _RailItem)
    # 无副标题控件: 单行即可容纳。
    assert not hasattr(item, "_subtitle")
    # 单行高度显著小于原来两行的 56 px。
    assert item.height() < 50


def test_rail_has_five_nav_items_and_tooltips(app, shell) -> None:
    """导航收拢为五组: 光束质量 / 动态整形 / 闭环整形 / 历史回放 / 波前校正。

    分组说明与子页用途放在悬停提示里, 导航栏只保留单行短标签。
    """
    from ao_shaping.gui.ccd.beam_quality.shell import _NAV_HINTS, _NAV_ITEMS

    assert len(_NAV_ITEMS) == 5
    assert len(_NAV_HINTS) == 5
    assert len(shell._rail._items) == 5
    assert [item._title.text() for item in shell._rail._items] == [
        "光束质量",
        "动态整形",
        "闭环整形",
        "历史回放",
        "波前校正",
    ]
    tips = [item.toolTip() for item in shell._rail._items]
    assert "SLM动态整形" in tips[1] and "持续整形" in tips[1]
    assert "迁移学习闭环整形" in tips[2]
    assert "实测闭环动态整形" in tips[2]
    assert "离轴闭环" in tips[2]
    assert "历史" in tips[3]
    assert "波前" in tips[4]


def test_rail_labels_fit_without_clipping(app, shell) -> None:
    """导航短标签必须完整落在分配宽度内, 不裁切。

    120 px 窄栏下, 标题可用宽度只有 ~86 px; 一旦有人塞长标签或把栏改窄,
    这条测试会当场拦下。
    """
    for item in shell._rail._items:
        title = item._title
        advance = title.fontMetrics().horizontalAdvance(title.text())
        assert advance <= title.width(), (
            f"导航标签「{title.text()}」需要 {advance}px, 只有 {title.width()}px "
            "—— 会被裁切, 请改用更短的标签或加宽可用区"
        )


def test_no_bottom_hint_label_in_rail(app, shell) -> None:
    """底部逐页提示已移出导航栏 (它重复了页面内的空状态文案)。"""
    assert not hasattr(shell._rail, "_hint")


def test_subtabs_carry_usage_tooltips(app, quiet_warmup, shell) -> None:
    """两个分组页的子标签都要有说明型 tooltip (说明不占页面与标签文案)。"""
    _click_item(shell, 1, app)
    dynamic = shell._dynamic_group
    assert dynamic.tabs.count() == 2
    assert "SLM动态整形" in dynamic.tabs.tabToolTip(0)
    assert "持续整形" in dynamic.tabs.tabToolTip(1)
    assert "SLM" in dynamic.tabs.tabToolTip(1)

    _click_item(shell, 2, app)
    closed = shell._closed_loop_group
    assert closed.tabs.count() == 3
    assert "迁移学习闭环整形" in closed.tabs.tabToolTip(0)
    assert "实测闭环动态整形" in closed.tabs.tabToolTip(1)
    assert "离轴" in closed.tabs.tabToolTip(2)


def test_dynamic_group_subtabs_are_lazy_and_cached(app, shell) -> None:
    """动态整形组: 先建默认的 SLM 动态整形, 持续整形切到时才建, 之后缓存复用。"""
    from ao_shaping.gui.slm.continuous_shaping_page import ContinuousShapingPage
    from ao_shaping.gui.slm.dynamic_shaping_page import ShapingPage

    _click_item(shell, 1, app)
    group = shell._dynamic_group
    assert group is not None
    assert shell._stack.currentWidget() is group
    assert group.tabs.count() == 2
    assert group.tabs.tabText(0) == "SLM动态整形"
    assert group.tabs.tabText(1) == "持续整形"
    assert group.tabs.currentIndex() == 0
    assert isinstance(shell._static_page, ShapingPage)
    assert shell._continuous_page is None

    _click_subtab(shell, 1, 1, app)
    assert group.tabs.currentIndex() == 1
    assert isinstance(shell._continuous_page, ContinuousShapingPage)
    assert group.page(1) is shell._continuous_page
    static_page = shell._static_page
    continuous_page = shell._continuous_page

    _click_subtab(shell, 1, 0, app)
    assert group.tabs.currentIndex() == 0
    assert shell._static_page is static_page
    _click_subtab(shell, 1, 1, app)
    assert shell._continuous_page is continuous_page

    # 切到别的导航组再回来, 两个子标签页面都不重建。
    _click_item(shell, 0, app)
    _click_item(shell, 1, app)
    assert shell._static_page is static_page
    assert shell._continuous_page is continuous_page


def test_static_shaping_page_is_lazy_and_switches(app, shell) -> None:
    """「SLM动态整形」子标签默认落在「动态过渡」主 tab, 静态单帧下发只是次 tab。"""
    assert shell._static_page is None  # 冷启动不建整形页
    _click_item(shell, 1, app)

    assert shell._static_page is not None
    from ao_shaping.gui.slm.dynamic_shaping_page import ShapingPage

    assert isinstance(shell._static_page, ShapingPage)
    assert shell._static_page.tabs.currentIndex() == 0
    assert "动态" in shell._static_page.tabs.tabText(0)


def test_continuous_shaping_page_stays_cached(app, shell) -> None:
    """持续整形子标签切走再切回不重建 (后台会话句柄与参数不丢)。"""
    _click_item(shell, 1, app)
    _click_subtab(shell, 1, 1, app)
    created = shell._continuous_page
    assert created is not None
    _click_item(shell, 0, app)
    _click_item(shell, 1, app)
    _click_subtab(shell, 1, 1, app)
    assert shell._continuous_page is created
    assert shell._dynamic_group.page(1) is created


def test_closed_loop_page_is_lazy_and_switches(app, quiet_warmup, shell) -> None:
    """「实测闭环动态整形」子标签: 冷启动不建, 选中才实例化; 默认需人工确认候选。"""
    from ao_shaping.gui.slm.closed_loop_shaping_page import ClosedLoopShapingPage

    assert shell._closed_loop_page is None
    _click_item(shell, 2, app)
    assert shell._closed_loop_page is None
    _click_subtab(shell, 2, 1, app)
    app.processEvents()

    assert shell._closed_loop_page is not None
    assert shell._stack.currentWidget() is shell._closed_loop_group
    assert shell._closed_loop_group.tabs.currentIndex() == 1
    assert shell._closed_loop_group.page(1) is shell._closed_loop_page
    assert isinstance(shell._closed_loop_page, ClosedLoopShapingPage)
    # 默认人工确认候选; 自动接受必须显式开启, 不能是默认值。
    assert shell._closed_loop_page._auto_accept.isChecked() is False


def test_closed_loop_page_stays_cached(app, quiet_warmup, shell) -> None:
    """切到别的导航组再回来, 闭环子页面实例不重建, 选中的子标签也保持。"""
    _click_item(shell, 2, app)
    _click_subtab(shell, 2, 1, app)
    created = shell._closed_loop_page
    assert created is not None
    _click_item(shell, 0, app)
    _click_item(shell, 2, app)
    app.processEvents()
    assert shell._closed_loop_group.tabs.currentIndex() == 1
    assert shell._closed_loop_page is created


def test_ws_opmpc_page_is_lazy_and_cached(app, quiet_warmup, shell) -> None:
    """离轴闭环子标签 (WS-OPMPC) 惰性创建且切页后缓存。"""
    from ao_shaping.gui.slm.ws_opmpc_page import WSOPMPCShapingPage

    assert shell._ws_opmpc_page is None
    _click_item(shell, 2, app)
    assert shell._ws_opmpc_page is None
    _click_subtab(shell, 2, 2, app)
    assert shell._ws_opmpc_page is not None
    assert isinstance(shell._ws_opmpc_page, WSOPMPCShapingPage)
    assert shell._stack.currentWidget() is shell._closed_loop_group
    assert shell._closed_loop_group.page(2) is shell._ws_opmpc_page
    created = shell._ws_opmpc_page
    _click_item(shell, 0, app)
    _click_item(shell, 2, app)
    app.processEvents()
    assert shell._closed_loop_group.tabs.currentIndex() == 2
    assert shell._ws_opmpc_page is created


def test_history_replay_page_is_lazy_and_cached(app, shell) -> None:
    """页 3 (历史数据归档回放) 惰性创建且切页后缓存。"""
    assert shell._history_page is None
    _click_item(shell, 3, app)
    assert shell._history_page is not None
    assert shell._stack.currentWidget() is shell._history_page
    created = shell._history_page
    _click_item(shell, 0, app)
    _click_item(shell, 3, app)
    assert shell._stack.currentWidget() is created


def test_transfer_failure_placeholder_allows_retry(
    app, shell, monkeypatch, held_warmup
) -> None:
    """预热失败后占位显示原因并允许重新点击重试。"""
    starts: list[object] = []
    original = shell._warm_pool.start

    def _record(task, *a, **k):
        starts.append(task)
        return original(task, *a, **k)

    monkeypatch.setattr(shell._warm_pool, "start", _record)
    _click_item(shell, 2, app)
    assert len(starts) == 1
    shell._on_transfer_warm_failed("模拟导入失败")
    app.processEvents()
    placeholder = shell._transfer_placeholder
    assert placeholder is not None
    assert "加载失败" in placeholder.text()
    assert "模拟导入失败" in placeholder.text()
    assert "重试" in placeholder.text()
    assert shell._transfer_page is None

    # 重新点「闭环整形」导航项应触发第二次预热, 占位恢复为准备中。
    _click_item(shell, 2, app)
    assert len(starts) == 2
    assert placeholder.text() == "正在准备迁移学习闭环整形页…"
    assert shell._transfer_page is None


def test_close_blocks_late_warmup_from_creating_transfer_page(
    app, shell, held_warmup
) -> None:
    """关窗后迟到的预热完成回调不得再构造页面或填入子标签槽位。"""
    _click_item(shell, 2, app)
    assert shell._transfer_placeholder is not None
    shell.close()
    app.processEvents()
    shell._on_transfer_warm_ready()
    app.processEvents()
    assert shell._transfer_page is None
    assert shell._closed_loop_group.page(0) is None


def test_transfer_page_opens_without_hardware_probe(app, shell, monkeypatch) -> None:
    """外壳里的迁移学习页不跑相机自动探测。

    探测任务在池线程里首次 import 驱动 (``drivers.ccd``/``drivers.adc`` → gxipy /
    nidaqmx); 本机 CPython 3.13 上, 线程里触发的 GC 在这条路径上会变成进程级
    access violation (dump 停在 Garbage-collecting, 栈上是 ``CcdDetectTask`` →
    ``hardware_check``)。外壳里光束质量页就在同一窗口, 页面构造时
    ``_seed_camera_from_beam_quality`` 已给出初值, 这次枚举只是重复付代价 ——
    自动探测留给独立启动的 ``transfer_desktop`` 应用。
    """
    from ao_shaping.gui.slm.transfer_desktop.page import TransferPage

    started: list[object] = []
    monkeypatch.setattr(
        TransferPage, "_start_ccd_detection", lambda self: started.append(self)
    )

    _click_item(shell, 2, app)
    _wait_for_transfer_page(app, shell)

    assert started == []  # 一次都没启动探测
    assert shell._transfer_page._ccd_task is None
    assert shell._transfer_page.ccd_probe_summary() == ""
    assert shell._transfer_page._probe_label.text() == ""
