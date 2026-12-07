"""dual_spot_fsm 界面移植的回归测试。

覆盖：仿真源真正打开并出帧、相机类型选择真正生效、开窗约束拒绝非法值、
设置对话框拦截非法输入、按序列号质心配置往返。全部离屏且不访问实验。
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# GUI 测试不需要 cuBLAS 固定，且该变量须在 ao_shaping 首次导入前设置。
os.environ.setdefault("AO_SKIP_CUBLAS_PRELOAD", "1")

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("PySide6.QtUiTools")
pytest.importorskip("PySide6.QtCore")

from PySide6.QtCore import QLibraryInfo
from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics
from PySide6.QtWidgets import QApplication, QCheckBox, QDialog

from ao_shaping.gui.dual_spot_fsm import MainWindow, theme
from ao_shaping.gui.dual_spot_fsm.settingsdialog import LoopSettings, SettingsDialog
from ao_shaping.tools.dual_spot_fsm.axis_mapping import IDENTITY_MAPPING, AxisMapping
from ao_shaping.tools.dual_spot_fsm.storage import CentroidRecord, Storage
from ao_shaping.tools.dual_spot_fsm.types import ControlSample


def _offscreen_plugin_available() -> bool:
    """探测 Qt offscreen 平台插件，缺失时跳过而不是让进程硬退出。"""
    plugin_root = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
    return any(
        (plugin_root / "platforms" / name).exists()
        for name in ("qoffscreen.dll", "libqoffscreen.so", "libqoffscreen.dylib")
    )


if not _offscreen_plugin_available():
    pytest.skip(
        "Qt 平台插件缺失（未找到 qoffscreen），离屏 GUI 测试无法执行",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def app() -> QApplication:
    """模块级 QApplication（离屏）。"""
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


@pytest.mark.skipif(
    not any(Path(p).is_file() for p in theme._FONT_FILES),
    reason="本机无候选字体文件 (Windows msyh/consola 与 Linux Noto/WQY 都不存在, "
    "CI 容器即如此); 注册不存在的文件无从谈起, 主题已按缺字体路径告警降级",
)
def test_apply_theme_registers_cjk_fonts_offscreen(app: QApplication) -> None:
    """离屏字体库为空时，主题必须注册字体，保证中文不渲成方框。

    ``QT_QPA_PLATFORM=offscreen`` 下 ``QFontDatabase.families()`` 初始为空，
    若 ``apply_theme`` 不显式 ``addApplicationFont``，所有标签文字都是 tofu。
    本测试同时锁定主题仍为上游浅色系（QSS 含窗口底色与字体族）。
    """
    theme.apply_theme(app)

    families = set(QFontDatabase.families())
    assert theme.BASE_FONT_FAMILY in families, families
    assert "Consolas" in families, families
    metrics = QFontMetrics(QFont(theme.BASE_FONT_FAMILY))
    assert metrics.inFont("测") is True  # 中文字形可解析
    assert metrics.inFont("M") is True  # 拉丁字形可解析

    stylesheet = app.styleSheet()
    assert theme.WINDOW in stylesheet  # 浅色窗口底色（与 theme.cpp 同值）
    assert 'font-family: "Microsoft YaHei UI"' in stylesheet


def _pump(app: QApplication, seconds: float = 0.02) -> None:
    """处理一次 Qt 事件循环。"""
    app.processEvents()
    time.sleep(seconds)
    app.processEvents()


def _wait_for(app: QApplication, condition, timeout_s: float = 10.0) -> bool:
    """在超时前反复泵事件，等待条件成立。"""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        _pump(app)
        if condition():
            return True
    return False


def test_simulated_camera_opens_and_produces_frames(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """通过测试注入的模拟相机打开后须真实出帧，走的是同一条采集链路。"""
    from ao_shaping.gui.dual_spot_fsm import mainwindow as mw_module
    from ao_shaping.tools.dual_spot_fsm.camera import SimulatedCamera

    injected = [
        SimulatedCamera(cam_id=0, spot=(190.0, 200.0), motion=(0.6, 0.4)),
        SimulatedCamera(cam_id=1, spot=(210.0, 200.0), motion=(0.6, 0.4)),
    ]
    window = MainWindow(cameras=injected, data_dir=tmp_path)
    messages: list[str] = []
    original_status = window.status

    def collect(message: str) -> None:
        messages.append(message)
        original_status(message)

    monkeypatch.setattr(window, "status", collect)
    frames: list[object] = []
    window._bridge.resultReady.connect(lambda result: frames.append(result))
    try:
        window.show()
        _pump(app)
        combo = window._ui.cameraTypeA
        assert [combo.itemData(i) for i in range(combo.count())] == [
            "daheng",
            "miicam",
        ]
        window._open_camera.click()
        assert _wait_for(app, lambda: len(frames) >= 1)
        assert not any(
            "CameraError" in message
            or "打开相机失败" in message
            or "相机打开失败" in message
            for message in messages
        ), messages
        assert window._injected_cameras[0] is injected[0]
    finally:
        window.shutdown()
        _pump(app)
    # 防止未使用导入告警：模块引用仅用于确保相机模块已加载。
    assert mw_module is not None


def test_camera_type_selection_reaches_camera_construction(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """相机类型下拉只含真实后端，且切换后实际构造收到对应后端名。"""
    import ao_shaping.drivers.ccd.common as ccd_common
    from ao_shaping.tools.dual_spot_fsm.camera import SimulatedCamera

    calls: list[object] = []

    def fake_create_camera(camera_type: str | None = None, **kwargs: object) -> object:
        calls.append(camera_type)
        return SimulatedCamera(
            cam_id=int(kwargs.get("cam_id", 0)),
            width=int(kwargs.get("width", 400)),
            height=int(kwargs.get("height", 400)),
        )

    monkeypatch.setattr(ccd_common, "create_camera", fake_create_camera)
    window = MainWindow(camera_count=2, simulate=False, data_dir=tmp_path)
    try:
        window.show()
        _pump(app)
        combo = window._ui.cameraTypeA
        assert [combo.itemData(i) for i in range(combo.count())] == [
            "daheng",
            "miicam",
        ]
        combo.setCurrentIndex(1)  # MiiCam
        _pump(app)
        assert window._camera_type == "miicam"
        assert window._simulate is False
        combo.setCurrentIndex(0)  # Daheng
        _pump(app)
        assert window._camera_type == "daheng"
        assert window._simulate is False
        # B 侧默认同类型 daheng：显式设 cam_id=1，避免与 A 的 0 触发重复守卫。
        window._ui.camIdB.setValue(1)
        window._open_camera.click()
        assert _wait_for(app, lambda: len(calls) >= 2)
        assert all(item == "daheng" for item in calls), calls
    finally:
        window.shutdown()
        _pump(app)


def test_roi_constraints_reject_invalid_values() -> None:
    """开窗校验须拒绝越界与不在步进网格上的值，且不截断。"""
    from ao_shaping.gui.dual_spot_fsm.roi_constraints import (
        RoiConstraintSet,
        RoiFeatureConstraint,
        RoiValues,
        valid,
        valid_feature,
    )

    strict = RoiConstraintSet(
        width=RoiFeatureConstraint(min=0, max=1000, inc=2, valid=True),
        height=RoiFeatureConstraint(min=0, max=1000, inc=1, valid=True),
        offset_x=RoiFeatureConstraint(min=0, max=1000, inc=1, valid=True),
        offset_y=RoiFeatureConstraint(min=0, max=1000, inc=1, valid=True),
        from_device=True,
        float_roi=False,
    )
    errors: list[str] = []
    assert not valid_feature(101, strict.width, errors)
    assert "步进" in errors[-1]
    errors.clear()
    assert not valid_feature(1001, strict.width, errors)
    assert "范围" in errors[-1]
    errors.clear()
    assert not valid(
        RoiValues(width=101, height=100, offset_x=0, offset_y=0),
        strict,
        errors,
    )
    assert errors

    float_set = RoiConstraintSet.conservative()
    float_set.float_roi = True
    float_errors: list[str] = []
    assert not valid(
        RoiValues(width=400, height=400, offset_x=0, offset_y=0),
        float_set,
        float_errors,
    )
    assert float_errors


def test_settings_dialog_blocks_accept_on_invalid_roi(app: QApplication) -> None:
    """设置对话框对非法开窗须禁用确定按钮，并阻止接受。"""
    from ao_shaping.gui.dual_spot_fsm.roi_constraints import (
        RoiConstraintSet,
        RoiFeatureConstraint,
    )

    constraints = RoiConstraintSet(
        width=RoiFeatureConstraint(min=0, max=1000, inc=2, valid=True),
        height=RoiFeatureConstraint(min=0, max=1000, inc=1, valid=True),
        offset_x=RoiFeatureConstraint(min=0, max=1000, inc=1, valid=True),
        offset_y=RoiFeatureConstraint(min=0, max=1000, inc=1, valid=True),
        from_device=True,
        float_roi=False,
    )
    dialog = SettingsDialog(LoopSettings(roi=(400, 400)), constraints)
    try:
        assert dialog.validate_now()
        dialog._roi_width.setValue(401)  # 奇数，不在步进 2 的网格上
        assert not dialog.validate_now()
        assert not dialog._ok_button.isEnabled()
        dialog.accept()
        assert dialog.result() != QDialog.DialogCode.Accepted
    finally:
        dialog.close()


def test_centroid_config_round_trip(tmp_path: Path) -> None:
    """按相机序列号保存并回填质心配置，记录时刻不写入配置文件。"""
    storage = Storage(tmp_path)
    record = CentroidRecord(
        centroid=(123.5, 234.5),
        size=(640, 480),
        time="2026-12-04T00:00:00",
    )
    assert storage.save_centroid_config({"CAM-SERIAL-1": record})
    loaded: dict[str, CentroidRecord] = {}
    assert storage.load_centroid_config(loaded)
    restored = loaded["CAM-SERIAL-1"]
    assert restored.centroid == record.centroid
    assert restored.size == record.size
    payload = (tmp_path / "UPC" / "centroids.json").read_text(encoding="utf-8")
    assert record.time not in payload


def test_mainwindow_exposes_legacy_controls_as_hidden(app: QApplication, tmp_path: Path) -> None:
    """开窗控件移入二级设置后保留对象，但主界面默认不再平铺显示。"""
    window = MainWindow(data_dir=tmp_path)
    try:
        _pump(app)
        for name in (
            "windowSettingsBox",
            "roiX",
            "roiY",
            "offsetX",
            "offsetY",
            "roiXB",
            "roiYB",
            "offsetXB",
            "offsetYB",
            "windowStatusA",
            "windowStatusB",
            "calibrateButton",
            "clearCalButton",
        ):
            widget = getattr(window._ui, name, None)
            assert widget is not None, name
            assert not widget.isVisible(), name
    finally:
        window.shutdown()
        _pump(app)


def test_settings_dialog_exposes_per_camera_axis_direction(app: QApplication) -> None:
    """设置对话框须为 A/B 各自提供三个方向开关并原样回填。"""
    from ao_shaping.gui.dual_spot_fsm.roi_constraints import RoiConstraintSet

    initial = (AxisMapping(swap_xy=True), AxisMapping(flip_x=True, flip_y=True))
    dialog = SettingsDialog(
        LoopSettings(axis_mappings=initial), RoiConstraintSet.conservative()
    )
    try:
        for name, checked in (
            ("swapXyA", True),
            ("flipXA", False),
            ("flipYA", False),
            ("swapXyB", False),
            ("flipXB", True),
            ("flipYB", True),
        ):
            checkbox = dialog.findChild(QCheckBox, name)
            assert checkbox is not None, name
            assert checkbox.isChecked() is checked, name
        assert dialog.values().axis_mappings == initial

        dialog.findChild(QCheckBox, "flipYA").setChecked(True)
        assert dialog.values().axis_mappings[0] == AxisMapping(
            swap_xy=True, flip_y=True
        )
        assert dialog.values().axis_mappings[1] == initial[1]
    finally:
        dialog.close()


def test_single_camera_hides_but_keeps_b_axis_direction(app: QApplication) -> None:
    """单相机只显示 A 侧方向开关，B 侧配置仍随 LoopSettings 往返。"""
    from ao_shaping.gui.dual_spot_fsm.roi_constraints import RoiConstraintSet

    mappings = (AxisMapping(flip_x=True), AxisMapping(flip_y=True))
    dialog = SettingsDialog(
        LoopSettings(axis_mappings=mappings),
        RoiConstraintSet.conservative(),
        single_camera=True,
    )
    try:
        assert dialog._sides[1].visible is False
        assert dialog.findChild(QCheckBox, "flipXA").isChecked()
        assert dialog.findChild(QCheckBox, "flipYB").isChecked()
        assert dialog.values().axis_mappings == mappings
    finally:
        dialog.close()


def test_control_sample_axis_mapping_is_per_camera(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """闭环收到的是映射后的副本；原始 sample 与界面读数不受影响。"""
    window = MainWindow(camera_count=2, data_dir=tmp_path)
    captured: list[ControlSample] = []
    monkeypatch.setattr(window._control, "process_sample", captured.append)
    try:
        window._axis_mappings = (AxisMapping(swap_xy=True), AxisMapping(flip_x=True))
        sample = ControlSample(
            group=7,
            a=(10.0, 20.0),
            b=(30.0, 40.0),
            valid_a=True,
            valid_b=True,
        )
        window._on_control_sample(sample)
        assert len(captured) == 1
        assert captured[0].a == (20.0, 10.0)
        assert captured[0].b == (-30.0, 40.0)
        assert captured[0].valid_a and captured[0].valid_b
        assert captured[0].group == 7
        assert sample.a == (10.0, 20.0) and sample.b == (30.0, 40.0)
    finally:
        window.shutdown()
        _pump(app)


def test_start_loop_uses_mapped_references(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """启动闭环传入的 A/B 参考点须各自按映射变换，控制核心逻辑不动。"""
    window = MainWindow(camera_count=2, data_dir=tmp_path)
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(window._control, "start_loop", lambda *args: calls.append(args))
    try:
        window._acquiring = True
        window._fsm_open = True
        window._has_calibration = True
        window._have_command = True
        window._reference_a = (10.0, 20.0)
        window._reference_b = (30.0, 40.0)
        window._axis_mappings = (
            AxisMapping(flip_x=True),
            AxisMapping(swap_xy=True, flip_y=True),
        )
        window._start_loop_clicked()
        assert len(calls) == 1
        assert calls[0][0] == (-10.0, 20.0)
        assert calls[0][1] == (-40.0, 30.0)
    finally:
        window.shutdown()
        _pump(app)


def test_corrupt_axis_mapping_config_blocks_loop_start(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """损坏配置须告警、恒等回退且保持闭环停止，不得静默换向启动。"""
    storage = Storage(tmp_path)
    storage.upc_path("axis_mapping.json").write_text("{bad", encoding="utf-8")
    window = MainWindow(camera_count=2, data_dir=tmp_path)
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(window._control, "start_loop", lambda *args: calls.append(args))
    try:
        assert window._axis_mapping_invalid
        assert window._axis_mappings == (IDENTITY_MAPPING, IDENTITY_MAPPING)
        window._acquiring = True
        window._fsm_open = True
        window._has_calibration = True
        window._have_command = True
        window._start_loop_clicked()
        assert calls == []
        assert window._closed_loop is False
    finally:
        window.shutdown()
        _pump(app)
