"""WFS 校正 SLM 页面（``gui/zernike/correction_page.py``）离屏测试。

全程零硬件：不打开任何设备，驱动与算法工具均以假对象替换；冷构造断言
页面不会导入硬件驱动或校正工具模块。
"""

from __future__ import annotations

import os
import sys
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QWidget,
)

from ao_shaping.gui.zernike import correction_flow as cf
from ao_shaping.gui.zernike import correction_page as cp

_DRIVER_MODULES = (
    "ao_shaping.drivers.slm.santec",
    "ao_shaping.drivers.slm",
    "ao_shaping.drivers.wfs",
    "ao_shaping.drivers.wfs.thorlab_wfs",
    "ao_shaping.tools.wfs.zernike_correction",
    "ao_shaping.tools.zernike.common",
)


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def _wait_idle(page: cp.WFSCorrectionPage, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while page._worker is not None and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert page._worker is None, "后台线程未在超时内结束"


def _ok_result(**overrides: object) -> cp.CorrectionRunResult:
    summary: dict[str, object] = {
        "stage": "all",
        "n_max": 4,
        "before_rms": 0.1000,
        "after_rms": 0.0500,
        "after_pv": 0.4200,
        "improvement_pct": 50.0,
        "best_iter": 2,
        "n_iter": 3,
        "history": [
            {"iter": 0, "rms": 0.1000, "pv": 1.1000},
            {"iter": 1, "rms": 0.0640, "pv": 0.6100},
            {"iter": 2, "rms": 0.0500, "pv": 0.4200},
        ],
        "coeffs_lam": {"(2, 0)": 0.2},
    }
    payload: dict[str, object] = {
        "ok": True,
        "stage": "all",
        "summary": summary,
        "report": {"stage": "all"},
        "report_path": "data/debug/zernike_correction/report.json",
        "hardware_writes": 4,
        "hardware_writes_skipped": 2,
        "matrix": object(),
        "matrix_radius": 250.0,
        "modes": (2, 3),
        "correction_coeffs": {(2, 0): 0.2},
    }
    payload.update(overrides)
    return cp.CorrectionRunResult(**payload)  # type: ignore[arg-type]


def test_cold_construction_defers_hardware_and_tools(app: QApplication) -> None:
    had = {name: name in sys.modules for name in _DRIVER_MODULES}

    page = cp.WFSCorrectionPage()
    page.show()
    app.processEvents()
    try:
        assert page._worker is None
        assert "内存模式" in page.dvi_label.text()
        assert "DVI 禁用" in page.dvi_label.text()
        assert page.status_label.text() == "空闲"
        assert "SLM 模式数：14" in page.plan_label.text()
        for name, present in had.items():
            if not present:
                assert name not in sys.modules, f"冷构造导入了 {name}"
    finally:
        page.close()
        app.processEvents()


def test_defaults_and_latest_flatness_baseline_on_page(app: QApplication) -> None:
    page = cp.WFSCorrectionPage()
    try:
        # 控件默认值与 CorrectionRunConfig 单源一致（2026-12-26 口径）
        assert page.slm_number_spin.value() == 2
        assert page.slm_wavelength_spin.value() == 1064
        assert page.radii_edit.text() == "300,400,450,500"
        assert page.slm_max_radius_spin.value() == 500.0
        assert page.coverage_spin.value() == 3
        assert page.pupil_scale_spin.value() == 1.3
        assert page.mask_threshold_spin.value() == 0.1
        assert page.flat_tol_spin.value() == 0.12
        assert page.save_phase_check.isChecked() is True
        assert "扫描点：168" in page.plan_label.text()

        # 只读基线区展示最佳轮（第二轮 R500）与冻结判定
        rows = dict(cp.format_flatness_baseline())
        assert "SLM #2 @ 1064 nm" in rows["测点口径"]
        assert "shift=(95, -75)" in rows["测点口径"]
        assert "R500" in rows["测点口径"] or "500 px" in rows["测点口径"]
        assert "0.9426 → 0.1590λ" in rows["整平结果"]
        assert "未达 0.12λ 容差" in rows["冻结判定"]
        assert "第三轮" in rows["第三轮复测"]
        for key, value in rows.items():
            assert page._baseline_labels[key].text() == value
    finally:
        page.close()
        app.processEvents()


def test_page_widgets_are_covered_by_tooltips(app: QApplication) -> None:
    page = cp.WFSCorrectionPage()
    try:
        for widget in page._editors:
            assert widget.toolTip().strip(), f"{type(widget).__name__} 缺少 tooltip"
        for widget in page.findChildren(QWidget):
            if isinstance(
                widget,
                (
                    QLabel,
                    QGroupBox,
                    QPushButton,
                    QCheckBox,
                    QComboBox,
                    QLineEdit,
                    QSpinBox,
                    QDoubleSpinBox,
                    QPlainTextEdit,
                    cp.PhasePreviewWidget,
                    cp.RMSHistoryPlot,
                ),
            ):
                assert widget.toolTip().strip(), f"{type(widget).__name__} 缺少 tooltip"
        assert page.phase_preview_btn.isEnabled() is False
    finally:
        page.close()


def test_phase_write_gate_and_deduplicating_slm() -> None:
    class FakeSLM:
        def __init__(self) -> None:
            self.phase_calls: list[object] = []
            self.data_calls: list[object] = []
            self.shift_calls: list[tuple[int, int]] = []
            self.serial_number = "FAKE-001"

        def display_phase(self, phase: object, *args: object, **kw: object) -> str:
            self.phase_calls.append(phase)
            return "phase"

        def display_data(self, data: object, *args: object, **kw: object) -> str:
            self.data_calls.append(data)
            return "data"

        def set_shift(self, x: int, y: int, *args: object, **kw: object) -> str:
            self.shift_calls.append((x, y))
            return "shift"

    raw = FakeSLM()
    slm = cp.DeduplicatingSLM(raw)
    phase = np.arange(12, dtype=float).reshape(3, 4)

    assert slm.display_phase(phase) == "phase"
    assert slm.display_phase(phase.copy()) is None
    assert slm.display_phase(phase + 1.0) == "phase"
    assert slm.display_data("flat") == "data"
    assert slm.display_data("flat") is None
    assert slm.display_data("other") == "data"
    assert slm.set_shift(3, 4) == "shift"
    assert slm.set_shift(3, 4) is None
    assert slm.set_shift(5, 4) == "shift"

    assert len(raw.phase_calls) == 2
    assert len(raw.data_calls) == 2
    assert len(raw.shift_calls) == 2
    assert slm.gate.applied == 6
    assert slm.gate.skipped == 3
    # 非写入属性/方法透传给真实句柄
    assert slm.serial_number == "FAKE-001"


def test_config_validation_and_flow_plan() -> None:
    assert cp.SLM_VIDEO_MODE == 0
    assert cp.WFS_EXPOSURE_SAFETY_MAX_MS == 7.0
    assert "data" in cp.DEFAULT_OUTPUT_DIR.parts
    assert "debug" in cp.DEFAULT_OUTPUT_DIR.parts
    assert "debug" in cp.DEFAULT_EXPORT_DIR.parts

    assert cp.CorrectionRunConfig().validate() == []
    for stage in ("all", "auto", "matrix", "closed"):
        assert cp.CorrectionRunConfig(stage=stage).validate() == [], (
            f"默认参数阶段 {stage} 不应报错"
        )

    assert cp.CorrectionRunConfig(wfs_exposure_ms=7.5).validate()
    assert cp.CorrectionRunConfig(wfs_order=11).validate()
    assert cp.CorrectionRunConfig(n_max=0).validate()
    assert cp.CorrectionRunConfig(gain=2.0).validate()
    assert cp.CorrectionRunConfig(leak=1.5).validate()
    assert cp.CorrectionRunConfig(stage="bogus").validate()
    assert cp.CorrectionRunConfig(amps="2,x").validate()
    assert cp.CorrectionRunConfig(gain_grid="0.5,2.5").validate()
    assert cp.CorrectionRunConfig(leak_grid="1.5").validate()
    assert cp.CorrectionRunConfig(radii="", radius_factor="", stage="matrix").validate()

    defaults = cp.CorrectionRunConfig()
    assert defaults.slm_number == 2
    assert defaults.slm_wavelength == 1064
    assert defaults.radii == "300,400,450,500"
    assert defaults.slm_max_radius == 500.0
    assert defaults.coverage_tol == 3
    assert defaults.pupil_scale == 1.3
    assert defaults.mask_threshold == 0.1
    assert defaults.flat_rms_tol == 0.12
    assert defaults.save_phase is True

    plan = cp.flow_plan(defaults)
    assert plan.n_modes == 14
    assert plan.radius_count == 4
    assert plan.amp_count == 3
    assert plan.scan_points == 14 * 4 * 3
    assert plan.gain_combos == 3
    text = cp.format_plan(plan)
    assert "DVI 禁用" in text
    assert "扫描点：168" in text

    quick = cp.flow_plan(cp.CorrectionRunConfig(quick=True))
    assert quick.radius_count == 4  # 显式半径列表优先，快速模式只收幅度
    assert quick.amp_count == 1
    assert quick.scan_points == 14 * 4
    quick_auto = cp.flow_plan(cp.CorrectionRunConfig(quick=True, radii=""))
    assert quick_auto.radius_count == 1
    assert quick_auto.scan_points == 14

    auto_plan = cp.flow_plan(cp.CorrectionRunConfig(stage="auto"))
    assert auto_plan.scan_points == 0
    assert auto_plan.gain_combos == 0

    explicit = cp.flow_plan(cp.CorrectionRunConfig(radii="150,200,250,300", amps="5"))
    assert explicit.radius_count == 4
    assert explicit.amp_count == 1
    assert explicit.scan_points == 14 * 4


def test_create_slm_forces_memory_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    class FakeSantec:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)

    fake_module = type(sys)("ao_shaping.drivers.slm")
    fake_module.Santec = FakeSantec  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ao_shaping.drivers.slm", fake_module)

    cfg = cp.CorrectionRunConfig(slm_number=2, slm_wavelength=633)
    slm = cp.create_slm(cfg)
    assert isinstance(slm, FakeSantec)
    assert calls == [{"slm_number": 2, "wavelength": 633, "video_mode": 0}]


def test_run_correction_flow_rejects_bad_config_before_devices() -> None:
    def factory(cfg: cp.CorrectionRunConfig) -> tuple[object, object, object]:
        raise AssertionError("参数无效时不应创建设备")

    result = cp.run_correction_flow(
        cp.CorrectionRunConfig(wfs_exposure_ms=8.0),
        device_factory=factory,
    )
    assert result.ok is False
    assert "曝光" in (result.error or "")
    assert result.hardware_writes == 0


def test_run_correction_flow_wraps_flow_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args: object, **kwargs: object) -> cp.CorrectionRunResult:
        raise RuntimeError("模拟驱动异常")

    monkeypatch.setattr(cf, "_execute_correction_flow", boom)
    messages: list[str] = []
    result = cp.run_correction_flow(
        cp.CorrectionRunConfig(quick=True), log=messages.append
    )
    assert result.ok is False
    assert "模拟驱动异常" in (result.error or "")
    assert any("失败" in item for item in result.log)
    assert any("失败" in item for item in messages)


def test_start_declined_never_opens_devices(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[cp.CorrectionRunConfig] = []

    def runner(cfg: cp.CorrectionRunConfig, **kwargs: object) -> cp.CorrectionRunResult:
        calls.append(cfg)
        return _ok_result()

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: QMessageBox.StandardButton.No,
    )
    page = cp.WFSCorrectionPage(runner=runner)
    try:
        page.start_btn.click()
        app.processEvents()
        assert calls == []
        assert page._worker is None
        assert "已取消" in page.log_view.toPlainText()
    finally:
        page.close()


def test_start_invalid_config_warns_without_confirmation(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings: list[str] = []
    confirmations: list[int] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *a, **k: warnings.append(str(a[1] if len(a) > 1 else a[0])),
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: confirmations.append(1) or QMessageBox.StandardButton.Yes,
    )
    page = cp.WFSCorrectionPage(runner=lambda *a, **k: _ok_result())
    try:
        page.wfs_exposure_spin.setValue(7.5)
        # 控件上限防止越界输入，直接构造越界配置验证页面校验分支
        page.wfs_exposure_spin.setMaximum(99.0)
        page.wfs_exposure_spin.setValue(9.0)
        page.start_btn.click()
        app.processEvents()
        assert warnings, "非法参数应弹出警告"
        assert confirmations == []
        assert page._worker is None
        assert "参数无效" in page.log_view.toPlainText()
    finally:
        page.close()


def test_run_updates_summary_history_and_offline_preview(
    app: QApplication, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}
    preview_calls: list[tuple[object, float, int]] = []

    def runner(
        cfg: cp.CorrectionRunConfig,
        *,
        log: object = None,
        prior_matrix: object = None,
        prior_radius: float | None = None,
    ) -> cp.CorrectionRunResult:
        seen["cfg"] = cfg
        seen["prior_matrix"] = prior_matrix
        seen["prior_radius"] = prior_radius
        if callable(log):
            log("阶段 1：半径诊断完成")
        return _ok_result()

    def builder(coeffs: object, radius: float, n_max: int) -> np.ndarray:
        preview_calls.append((coeffs, radius, n_max))
        return np.linspace(0.0, 1.0, 24, dtype=float).reshape(4, 6)

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    page = cp.WFSCorrectionPage(runner=runner, phase_preview_builder=builder)
    try:
        page.output_dir_edit.setText(str(tmp_path))
        page.start_btn.click()
        _wait_idle(page)

        cfg = seen["cfg"]
        assert isinstance(cfg, cp.CorrectionRunConfig)
        assert cfg.output_dir == str(tmp_path)
        assert seen["prior_matrix"] is None
        assert seen["prior_radius"] is None

        assert page.status_label.text() == "完成"
        assert "阶段 1" in page.log_view.toPlainText()
        assert "50.0%" in page._result_labels["RMS 前 → 后"].text()
        assert "2 / 3" in page._result_labels["最佳轮次"].text()
        assert "跳过重复 2 次" in page._result_labels["硬件写入"].text()
        assert page.history_plot.points() == [(0.0, 0.1), (1.0, 0.064), (2.0, 0.05)]
        assert page.phase_preview_btn.isEnabled() is True
        assert page.phase_preview.has_phase() is False

        page.phase_preview_btn.click()
        app.processEvents()
        assert preview_calls == [({(2, 0): 0.2}, 250.0, 4)]
        assert page.phase_preview.has_phase() is True
        assert page.phase_range_label.text().startswith("相位范围：0.00 ~ 1.00 rad")
        assert "不下发 SLM" in page.log_view.toPlainText()
        assert page.phase_preview.grab().isNull() is False
        assert page.history_plot.grab().isNull() is False
        # 预览只读本地结果，不再触发运行
        assert page._worker is None
    finally:
        page.close()


def test_preview_uses_cached_matrix_for_followup_stage(
    app: QApplication, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[object, object]] = []

    def runner(
        cfg: cp.CorrectionRunConfig,
        *,
        log: object = None,
        prior_matrix: object = None,
        prior_radius: float | None = None,
    ) -> cp.CorrectionRunResult:
        seen.append((prior_matrix, prior_radius))
        return _ok_result()

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    page = cp.WFSCorrectionPage(runner=runner)
    try:
        page.output_dir_edit.setText(str(tmp_path))
        page.start_btn.click()
        _wait_idle(page)
        assert seen[0] == (None, None)

        page.stage_combo.setCurrentIndex(page.stage_combo.findData("closed"))
        page.start_btn.click()
        _wait_idle(page)
        assert len(seen) == 2
        assert seen[1][0] is not None
        assert seen[1][1] == 250.0
    finally:
        page.close()


def test_worker_failure_sets_error_status(
    app: QApplication, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def runner(cfg: cp.CorrectionRunConfig, **kwargs: object) -> cp.CorrectionRunResult:
        raise RuntimeError("模拟失败")

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    page = cp.WFSCorrectionPage(runner=runner)
    try:
        page.output_dir_edit.setText(str(tmp_path))
        page.start_btn.click()
        _wait_idle(page)
        assert page.status_label.text() == "失败"
        assert "模拟失败" in page._result_labels["错误"].text()
        assert page.history_plot.points() == []
        assert page.phase_preview_btn.isEnabled() is False
    finally:
        page.close()


def test_blocks_duplicate_start_and_close_while_running(
    app: QApplication, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    entered = threading.Event()
    calls: list[int] = []

    def runner(cfg: cp.CorrectionRunConfig, **kwargs: object) -> cp.CorrectionRunResult:
        calls.append(1)
        entered.set()
        release.wait(timeout=5.0)
        return _ok_result()

    infos: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda *a, **k: infos.append("shown") or QMessageBox.StandardButton.Ok,
    )
    page = cp.WFSCorrectionPage(runner=runner)
    page.show()
    try:
        page.output_dir_edit.setText(str(tmp_path))
        page.start_btn.click()
        assert entered.wait(timeout=5.0)
        app.processEvents()
        assert page._worker is not None
        assert page.start_btn.isEnabled() is False
        assert page._controls_panel.isEnabled() is False

        # 运行中重复触发不重复启动
        page._on_start_clicked()
        assert len(calls) == 1

        # 运行中关闭被阻止
        page.close()
        app.processEvents()
        assert page.isVisible() is True
        assert infos == ["shown"]

        release.set()
        _wait_idle(page)
        assert len(calls) == 1
        assert page.start_btn.isEnabled() is True
        page.close()
        app.processEvents()
        assert page.isVisible() is False
    finally:
        release.set()
        page.close()


def test_result_helpers_and_tab_host(app: QApplication) -> None:
    failed = cp.CorrectionRunResult(
        ok=False,
        stage="closed",
        error="无响应矩阵",
        hardware_writes=2,
        hardware_writes_skipped=1,
    )
    failed_rows = dict(cp.format_result_summary(failed))
    assert failed_rows["错误"] == "无响应矩阵"
    assert "跳过重复 1 次" in failed_rows["硬件写入"]

    ok = _ok_result()
    rows = dict(cp.format_result_summary(ok))
    assert rows["阶段"] == "全流程"
    assert "0.1000 → 0.0500" in rows["RMS 前 → 后"]
    assert "50.0%" in rows["RMS 前 → 后"]
    assert cp.history_points(ok) == [(0.0, 0.1), (1.0, 0.064), (2.0, 0.05)]
    assert cp.history_points(failed) == []
    baseline_only = cp.CorrectionRunResult(
        ok=True, stage="all", summary={"before_rms": 0.2}
    )
    assert cp.history_points(baseline_only) == [(0.0, 0.2)]

    window = cp.CorrectionTabWindow(runner=lambda *a, **k: _ok_result())
    try:
        assert isinstance(window.page, cp.WFSCorrectionPage)
        assert window.tabs.count() == 1
        assert window.tabs.tabText(0) == "WFS 校正 SLM"
        assert window.tabs.tabToolTip(0).strip()
    finally:
        window.close()

    tabs = cp.build_tab_widget()
    try:
        assert tabs.count() == 1
        assert tabs.tabText(0) == "WFS 校正 SLM"
        assert isinstance(tabs.widget(0), cp.WFSCorrectionPage)
        assert tabs.tabToolTip(0).strip()
    finally:
        tabs.deleteLater()
        app.processEvents()


def test_build_phase_preview_offline() -> None:
    empty = cp.build_phase_preview({}, 250.0, 4, resolution=(24, 16))
    assert empty.shape == (16, 24)
    assert float(np.abs(empty).max()) == 0.0

    phase = cp.build_phase_preview(
        {(2, 0): 0.25, (3, 1): 0.05}, 250.0, 4, resolution=(48, 32)
    )
    assert phase.shape == (32, 48)
    assert np.isfinite(phase).all()
    assert float(np.abs(phase).max()) > 0.0
    assert cp._phase_range(phase) is not None
