"""WFS 校正 SLM 页面（``gui/zernike/correction_page.py``）离屏测试。

全程零硬件：不打开任何设备，驱动与算法工具均以假对象替换；冷构造断言
页面不会导入硬件驱动或校正工具模块。
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import types
from pathlib import Path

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
    QScrollArea,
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

        # 固定整平基线仍作为复原来源保留，响应矩阵由独立下拉选择
        rows = dict(cp.format_flatness_baseline())
        assert "SLM #2 @ 1064 nm" in rows["测点口径"]
        assert "shift=(95, -75)" in rows["测点口径"]
        assert "R500" in rows["测点口径"] or "500 px" in rows["测点口径"]
        assert "0.9426 → 0.1590λ" in rows["整平结果"]
        assert "未达 0.12λ 容差" in rows["冻结判定"]
        assert "第三轮" in rows["第三轮复测"]
        assert page.matrix_combo.currentData() is None
        assert page.matrix_combo.count() >= 1
        assert page.auto_exposure_btn.isEnabled()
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
                    cp.MatrixHeatmapWidget,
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


def _install_fake_correction_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """用假 zernike_correction 模块替换 load_correction_csv，避免导入驱动。"""
    import ao_shaping.tools.wfs as wfs_pkg

    fake = types.ModuleType("ao_shaping.tools.wfs.zernike_correction")

    def load(path: object) -> tuple[object, dict[str, object]]:
        meta: dict[str, object] = {
            "shift_x": 95,
            "shift_y": -75,
            "wavelength_nm": 1064,
            "zernike_radius_px": 500.0,
            "device": {"slm": {"slm_number": 2}},
            "csv_file": "phase.csv",
        }
        return np.zeros((4, 4)), meta

    fake.load_correction_csv = load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ao_shaping.tools.wfs.zernike_correction", fake)
    monkeypatch.setattr(wfs_pkg, "zernike_correction", fake, raising=False)


def test_restore_correction_flow_sets_shift_and_closes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_correction_module(monkeypatch)
    events: list[tuple[object, ...]] = []

    class FakeSLM:
        def __init__(self, number: int, wavelength_nm: int) -> None:
            events.append(("init", number, wavelength_nm))

        def open(self) -> None:
            events.append(("open",))

        def set_shift(self, x: int, y: int) -> None:
            events.append(("shift", x, y))

        def display_phase(self, phase: object) -> None:
            events.append(("display", tuple(phase.shape)))  # type: ignore[union-attr]

        def save_config(self) -> None:
            events.append(("save",))

        def close(self) -> None:
            events.append(("close",))

    logs: list[str] = []
    sidecar = tmp_path / "sidecar.json"
    result = cp.restore_correction_flow(
        sidecar,
        slm_factory=lambda number, wl: FakeSLM(number, wl),
        log=logs.append,
    )
    assert result.ok is True
    assert result.stage == "restore"
    assert result.hardware_writes == 3
    assert result.summary["shift"] == (95, -75)
    assert events == [
        ("init", 2, 1064),
        ("open",),
        ("shift", 95, -75),
        ("display", (4, 4)),
        ("save",),
        ("close",),
    ]
    assert any("已关闭" in message for message in logs)

    rows = dict(cp.format_result_summary(result))
    assert rows["阶段"] == "复原最佳矫正相位"
    assert rows["中心偏移"] == "shift=(95, -75) px"
    assert "SLM #2 @ 1064 nm" in rows["复原口径"]
    assert rows["复原状态"] == "已下发最佳矫正相位并保存配置"


def test_restore_correction_flow_closes_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_correction_module(monkeypatch)
    events: list[str] = []

    class BrokenSLM:
        def open(self) -> None:
            events.append("open")

        def set_shift(self, x: int, y: int) -> None:
            events.append("shift")

        def display_phase(self, phase: object) -> None:
            raise RuntimeError("下发失败")

        def save_config(self) -> None:
            events.append("save")

        def close(self) -> None:
            events.append("close")

    result = cp.restore_correction_flow(
        tmp_path / "sidecar.json",
        slm_factory=lambda number, wl: BrokenSLM(),
    )
    assert result.ok is False
    assert result.stage == "restore"
    assert "下发失败" in (result.error or "")
    assert events == ["open", "shift", "close"]


def test_resolve_baseline_sidecar_matches_shift_and_radius(tmp_path: Path) -> None:
    base = tmp_path / cp.LATEST_FLATNESS_BASELINE.correction_dir
    base.mkdir(parents=True)
    for name in (
        "slm_corr_X_1064nm_shift95_-75_R500_20261226_170626.json",
        "slm_corr_X_1064nm_shift95_-75_R500_20261226_160000.json",
        "slm_corr_X_1064nm_shift90_-70_R500_20261226_180000.json",
    ):
        (base / name).write_text("{}", encoding="utf-8")
    found = cp.resolve_baseline_sidecar(cp.LATEST_FLATNESS_BASELINE, root=tmp_path)
    assert found is not None
    assert found.name.endswith("_170626.json")


def test_restore_button_runs_flow_and_decline_does_nothing(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sidecar = tmp_path / "sidecar.json"
    sidecar.write_text("{}", encoding="utf-8")
    calls: list[tuple[Path, int | None]] = []
    probe_calls: list[float] = []

    def probe_runner(exposure_ms: float) -> cp.WFSProbeResult:
        probe_calls.append(exposure_ms)
        return cp.WFSProbeResult(
            ok=True,
            rms_lam=0.1600,
            pv_lam=1.0100,
            exposure_ms=exposure_ms,
            n_avg=1,
        )

    def restore_runner(
        path: Path, *, slm_number: int | None = None, log: object = None
    ) -> cp.CorrectionRunResult:
        calls.append((Path(path), slm_number))
        return cp.CorrectionRunResult(
            ok=True,
            stage="restore",
            summary={
                "slm_number": 2,
                "wavelength_nm": 1064,
                "shift": (95, -75),
                "zernike_radius_px": 500.0,
                "phase_range_rad": (-1.0, 2.0),
            },
            report_path=str(path),
            hardware_writes=3,
        )

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    page = cp.WFSCorrectionPage(
        restore_runner=restore_runner,
        wfs_probe_runner=probe_runner,
        sidecar_resolver=lambda: sidecar,
    )
    try:
        assert page.restore_btn.isEnabled()
        assert str(sidecar) in page.restore_btn.toolTip()
        page.restore_btn.click()
        _wait_idle(page)
        assert calls == [(sidecar, 2)]
        assert len(probe_calls) == 1
        assert "SLM #2 @ 1064 nm" in page._result_labels["复原口径"].text()
        assert "shift=(95, -75)" in page._result_labels["中心偏移"].text()
        assert page._result_labels["复原状态"].text() == "已下发最佳矫正相位并保存配置"
        assert page.status_label.text() == "已复原"
        assert "复原完成" in page.log_view.toPlainText()
        assert "RMS 0.1600" in page._wavefront_labels["实时波前"].text()
        assert "RMS 0.1590" in page._wavefront_labels["离线上次"].text()
        assert "ΔRMS +0.0010" in page._wavefront_labels["差值对比"].text()
        assert "完成" in page._wavefront_labels["采集状态"].text()
        assert page._last_wfs_probe is not None and page._last_wfs_probe.ok
        # 复原结果不覆盖页面已有的矩阵/系数状态
        assert page._last_matrix is None
    finally:
        page.close()
        app.processEvents()

    calls.clear()
    probe_calls.clear()
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: QMessageBox.StandardButton.No,
    )
    page = cp.WFSCorrectionPage(
        restore_runner=restore_runner,
        wfs_probe_runner=probe_runner,
        sidecar_resolver=lambda: sidecar,
    )
    try:
        page.restore_btn.click()
        app.processEvents()
        assert calls == []
        assert page._worker is None
        assert "已取消" in page.log_view.toPlainText()
    finally:
        page.close()
        app.processEvents()


def test_restore_button_warns_when_sidecar_missing(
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
    page = cp.WFSCorrectionPage(sidecar_resolver=lambda: None)
    try:
        page.restore_btn.click()
        app.processEvents()
        assert warnings, "缺少 sidecar 应弹出警告"
        assert confirmations == []
        assert page._worker is None
        assert page.status_label.text() == "缺少相位文件"
    finally:
        page.close()
        app.processEvents()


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


def _write_page_matrix(root: Path) -> Path:
    folder = root / "zernike_correction_test" / "debug_1"
    folder.mkdir(parents=True)
    path = folder / "matrix.json"
    path.write_text(
        json.dumps(
            {
                "matrix": np.eye(66, 14).tolist(),
                "device_config": {
                    "shift_x": 95,
                    "shift_y": -75,
                    "zernike_radius_px": 500,
                    "amplitude_rad": 5,
                    "n_averages": 3,
                    "device": {"slm": {"slm_number": 2, "wavelength_nm": 1064}},
                    "slm_mode_ids_dll": list(range(2, 16)),
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_matrix_heatmap_empty_and_populated(app: QApplication) -> None:
    widget = cp.MatrixHeatmapWidget()
    try:
        assert widget.has_matrix() is False
        assert widget.summary() is None
        assert widget.toolTip().strip()
        widget.resize(320, 220)
        assert widget.grab().toImage().isNull() is False
        matrix = np.zeros((66, 14))
        matrix[:14, :14] = np.eye(14)
        matrix[:, 0] = 0.0
        widget.set_matrix(matrix)
        summary = widget.summary()
        assert summary is not None
        assert (summary.rows, summary.cols) == (66, 14)
        assert summary.condition_number == pytest.approx(1.0)
        assert widget.has_matrix() is True
        assert "条件数" in widget.toolTip()
        assert widget.grab().toImage().isNull() is False
        widget.clear()
        assert widget.has_matrix() is False
    finally:
        widget.close()


def test_matrix_selection_backfills_locks_and_restores(
    app: QApplication, tmp_path: Path
) -> None:
    path = _write_page_matrix(tmp_path)
    page = cp.WFSCorrectionPage(matrix_root=tmp_path)
    try:
        assert page.matrix_combo.count() == 2
        assert page.matrix_combo.currentData() is None
        page.matrix_combo.setCurrentIndex(1)
        assert page._selected_matrix is not None
        assert page._selected_matrix.path == path
        cfg = page.config_from_controls()
        assert cfg.stage == "closed" and cfg.matrix_shift == (95, -75)
        assert cfg.n_max == 4 and cfg.n_avg == 3
        assert cfg.slm_max_radius == 500.0
        assert page.stage_combo.isEnabled() is False
        assert page.slm_number_spin.isEnabled() is False
        assert page.n_max_spin.isEnabled() is False
        assert page.radii_edit.isEnabled() is False
        assert page.wfs_exposure_spin.isEnabled() is True
        assert page.gain_spin.isEnabled() is True
        assert page._result_labels["条件数"].text() == "1.00e+00"
        assert "66×14" in page.matrix_info_label.text()
        assert "(95, -75)" in page.matrix_info_label.text()
        assert page.matrix_heatmap.size().width() > 0
        page._set_busy(True)
        page._set_busy(False)
        assert page.matrix_combo.isEnabled() is True
        assert page.n_max_spin.isEnabled() is False
        assert page.wfs_exposure_spin.isEnabled() is True
        page.matrix_combo.setCurrentIndex(0)
        assert page._selected_matrix is None
        assert page.stage_combo.currentData() == "all"
        assert page.stage_combo.isEnabled() is True
        assert page.radii_edit.isEnabled() is True
        assert page.radii_edit.text() == "300,400,450,500"
        assert page._result_labels["条件数"].text() == "—"
    finally:
        page.close()
        app.processEvents()


def test_refresh_rejects_out_of_range_matrix(app: QApplication, tmp_path: Path) -> None:
    path = _write_page_matrix(tmp_path)
    page = cp.WFSCorrectionPage(matrix_root=tmp_path)
    try:
        page.n_avg_spin.setValue(6)
        page.matrix_combo.setCurrentIndex(1)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["device_config"]["n_averages"] = page.n_avg_spin.maximum() + 1
        path.write_text(json.dumps(data), encoding="utf-8")
        page.matrix_refresh_btn.click()
        assert page.matrix_combo.currentData() is None
        assert page.n_avg_spin.isEnabled() and page.n_avg_spin.value() == 6
        assert not page.matrix_heatmap.has_matrix()
        assert "平均次数" in page.matrix_info_label.text()
    finally:
        page.close()


def test_auto_exposure_confirmation_cancel_and_clamp(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[float] = []

    def runner(exposure: float) -> tuple[float, float, float]:
        calls.append(exposure)
        return (7.0, 18.0, 2.0)

    page = cp.WFSCorrectionPage(auto_exposure_runner=runner)
    try:
        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *a, **k: QMessageBox.StandardButton.No,
        )
        page.auto_exposure_btn.click()
        _wait_idle(page)
        assert calls == []
        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *a, **k: QMessageBox.StandardButton.Yes,
        )
        page.auto_exposure_btn.click()
        _wait_idle(page)
        assert len(calls) == 1
        assert page.wfs_exposure_spin.value() == 7.0
        assert "18" in page.log_view.toPlainText()
        assert page.status_label.text() == "曝光已限幅"
        assert page.auto_exposure_btn.isEnabled()
    finally:
        page.close()
        app.processEvents()


def test_auto_exposure_failure_is_reported(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    def runner(exposure: float) -> tuple[float, float, float]:
        raise RuntimeError("WFS offline")

    page = cp.WFSCorrectionPage(auto_exposure_runner=runner)
    try:
        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *a, **k: QMessageBox.StandardButton.Yes,
        )
        page.auto_exposure_btn.click()
        _wait_idle(page)
        assert page.wfs_exposure_spin.value() == 4.0
        assert page.status_label.text() == "自动曝光失败"
        assert "WFS offline" in page.log_view.toPlainText()
        assert page.auto_exposure_btn.isEnabled()
    finally:
        page.close()
        app.processEvents()


def test_target_wavefront_with_saved_matrix(app: QApplication, tmp_path: Path) -> None:
    from ao_shaping.gui.zernike.correction_config import parse_target_zernike

    _write_page_matrix(tmp_path)
    page = cp.WFSCorrectionPage(matrix_root=tmp_path)
    try:
        assert parse_target_zernike(page.config_from_controls().target_zernike) is None
        page.target_edit.setText("4=0.1， 5=-0.05,66=0.03")
        page.matrix_combo.setCurrentIndex(1)
        assert page.target_edit.isEnabled()
        cfg = page.config_from_controls()
        assert not cfg.validate()
        target = parse_target_zernike(cfg.target_zernike)
        assert target and target[:5] == (0, 0, 0, 0.1, -0.05) and target[-1] == 0.03
        result = cp.CorrectionRunResult(
            ok=True,
            stage="closed",
            summary={"before_target_error": 0.3, "after_target_error": 0.02},
        )
        page._apply_result(result)
        assert page._result_labels["目标误差"].text() == "0.3000 → 0.0200 λ"
        page.target_clear_btn.click()
        assert page.config_from_controls().target_zernike == ""
        assert parse_target_zernike("4=0") is None
        for invalid in ("1=1", "67=1", "2=nan", "2=inf", "2=0,2=1", "4"):
            page.target_edit.setText(invalid)
            assert page.config_from_controls().validate()
    finally:
        page.close()


def test_advanced_parameters_collapse_and_expand(
    app: QApplication, tmp_path: Path
) -> None:
    page = cp.WFSCorrectionPage(matrix_root=tmp_path)
    try:
        assert len(page._advanced_toggles) == 4
        # 低频参数默认收起，高频主参数保持可见
        assert page.slm_number_spin.isHidden()
        assert page.radius_factor_edit.isHidden()
        assert page.gain_grid_edit.isHidden()
        assert page.output_dir_edit.parentWidget().isHidden()
        assert not page.wfs_order_spin.isHidden()
        assert not page.n_max_spin.isHidden()
        assert not page.wfs_exposure_spin.isHidden()

        page.slm_number_spin.setValue(3)
        toggle = page._advanced_toggles[0]
        assert toggle.isCheckable()
        assert "展开" in toggle.text()
        toggle.click()
        assert toggle.isChecked()
        assert "收起" in toggle.text()
        assert not page.slm_number_spin.isHidden()
        assert page.slm_number_spin.value() == 3
        toggle.click()
        assert page.slm_number_spin.isHidden()
        assert page.slm_number_spin.value() == 3

        page._set_busy(True)
        assert not toggle.isEnabled()
        page._set_busy(False)
        assert toggle.isEnabled()
    finally:
        page.close()
        app.processEvents()


def test_right_preview_uses_scroll_area_and_two_columns(
    app: QApplication, tmp_path: Path
) -> None:
    page = cp.WFSCorrectionPage(matrix_root=tmp_path)
    try:
        assert isinstance(page.right_scroll, QScrollArea)
        assert page.right_scroll.widgetResizable() is True
        assert page.right_scroll.widget() is page.right_content
        assert page.right_columns.count() == 2
        assert page.right_content.minimumWidth() == 720
        for widget in (
            page.history_plot,
            page.phase_preview,
            page.matrix_heatmap,
            page.log_view,
            page._wavefront_labels["实时波前"],
        ):
            assert page.right_content.isAncestorOf(widget)
    finally:
        page.close()
        app.processEvents()


def test_restore_probe_failure_shows_device_popup_with_advice(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sidecar = tmp_path / "sidecar.json"
    sidecar.write_text("{}", encoding="utf-8")
    warnings: list[tuple[str, str]] = []

    def restore_runner(
        path: Path, *, slm_number: int | None = None, log: object = None
    ) -> cp.CorrectionRunResult:
        return cp.CorrectionRunResult(
            ok=True,
            stage="restore",
            summary={
                "slm_number": 2,
                "wavelength_nm": 1064,
                "shift": (95, -75),
                "zernike_radius_px": 500.0,
                "phase_range_rad": (-1.0, 2.0),
            },
        )

    def probe_runner(exposure_ms: float) -> cp.WFSProbeResult:
        return cp.WFSProbeResult(
            ok=False,
            error="设备锁超时：SLM/WFS 被占用",
            exposure_ms=exposure_ms,
        )

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *a, **k: warnings.append((str(a[1]), str(a[2]))),
    )
    page = cp.WFSCorrectionPage(
        restore_runner=restore_runner,
        wfs_probe_runner=probe_runner,
        sidecar_resolver=lambda: sidecar,
        matrix_root=tmp_path,
    )
    try:
        page.restore_btn.click()
        _wait_idle(page)
        assert page.status_label.text() == "WFS 读取失败"
        assert page._wavefront_labels["实时波前"].text() == "读取失败"
        assert "设备锁超时" in page._wavefront_labels["采集状态"].text()
        assert page.restore_btn.isEnabled()
        assert warnings
        title, body = warnings[0]
        assert title == "台架设备被占用"
        assert "请先关闭占用" in body
        assert "重新点击复原" in body
    finally:
        page.close()
        app.processEvents()


def test_restore_failure_popup_and_skips_probe(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sidecar = tmp_path / "sidecar.json"
    sidecar.write_text("{}", encoding="utf-8")
    probe_calls: list[float] = []
    warnings: list[tuple[str, str]] = []

    def restore_runner(
        path: Path, *, slm_number: int | None = None, log: object = None
    ) -> cp.CorrectionRunResult:
        return cp.CorrectionRunResult(
            ok=False,
            stage="restore",
            error="检测到其他进程正在占用台架设备",
        )

    def probe_runner(exposure_ms: float) -> cp.WFSProbeResult:
        probe_calls.append(exposure_ms)
        return cp.WFSProbeResult(ok=True, rms_lam=0.1, pv_lam=0.5)

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *a, **k: warnings.append((str(a[1]), str(a[2]))),
    )
    page = cp.WFSCorrectionPage(
        restore_runner=restore_runner,
        wfs_probe_runner=probe_runner,
        sidecar_resolver=lambda: sidecar,
        matrix_root=tmp_path,
    )
    try:
        page.restore_btn.click()
        _wait_idle(page)
        assert probe_calls == []
        assert page.status_label.text() == "复原失败"
        assert warnings
        title, body = warnings[0]
        assert title == "其他进程占用台架设备"
        assert "重新点击复原" in body
    finally:
        page.close()
        app.processEvents()


def test_probe_wfs_wavefront_flow_offline_fake_factory() -> None:
    created: list[dict[str, object]] = []
    events: list[str] = []

    class FakeWFS:
        def __init__(self, **kwargs: object) -> None:
            created.append(kwargs)

        def open(self) -> None:
            events.append("open")

        def close(self) -> None:
            events.append("close")

        def set_ref_plane(self, custom: bool) -> None:
            events.append(f"ref:{custom}")

        def take_image(self, **kwargs: object) -> None:
            events.append("take")

        def get_wavefront(self, cancel_tile: bool = False) -> tuple[object, dict]:
            events.append("wavefront")
            return np.zeros((2, 2)), {
                "rms": 0.1500,
                "diff": 1.0100,
                "mean": 0.0,
                "max": 0.5,
                "min": -0.5,
            }

    result = cf.probe_wfs_wavefront_flow(0.25, wfs_factory=FakeWFS)
    assert result.ok is True
    assert result.rms_lam == pytest.approx(0.1500)
    assert result.pv_lam == pytest.approx(1.0100)
    assert result.exposure_ms == pytest.approx(0.25)
    assert created[0]["exposure_time"] == pytest.approx(0.25)
    assert events[0] == "open" and events[-1] == "close"

    class BrokenWFS:
        def __init__(self, **kwargs: object) -> None:
            pass

        def open(self) -> None:
            raise RuntimeError("相机未连接")

        def close(self) -> None:
            events.append("broken-close")

    failed = cf.probe_wfs_wavefront_flow(0.25, wfs_factory=BrokenWFS)
    assert failed.ok is False
    assert "相机未连接" in (failed.error or "")
    assert "broken-close" in events

    not_called: list[object] = []

    def factory(**kwargs: object) -> object:
        not_called.append(kwargs)
        return object()

    bad_exposure = cf.probe_wfs_wavefront_flow(99.0, wfs_factory=factory)
    assert bad_exposure.ok is False
    assert "曝光" in (bad_exposure.error or "")
    assert not_called == []

def test_stage_progress_drives_bar_and_label_during_run(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_progress: list[tuple[int, str]] = []

    def runner(
        cfg: cp.CorrectionRunConfig,
        *,
        log: object = None,
        prior_matrix: object = None,
        prior_radius: float | None = None,
        progress: object = None,
    ) -> cp.CorrectionRunResult:
        if callable(progress):
            for pct, label in ((8, "设备就绪"), (62, "闭环校正")):
                seen_progress.append((pct, label))
                progress(pct, label)
        return _ok_result()

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    page = cp.WFSCorrectionPage(runner=runner)
    values: list[int] = []
    page.progress_bar.valueChanged.connect(values.append)
    try:
        page.output_dir_edit.setText(str(tmp_path))
        page.start_btn.click()
        _wait_idle(page)
        assert seen_progress == [(8, "设备就绪"), (62, "闭环校正")]
        assert 8 in values and 62 in values
        assert page.progress_bar.value() == 100
        assert page.progress_label.text() == "完成"
    finally:
        page.close()
        app.processEvents()


def test_apply_result_with_wfs_coeffs_shows_zernike_view(
    app: QApplication, tmp_path: Path
) -> None:
    result = _ok_result(
        wfs_coeffs_before=[0.0, 0.2, -0.1, 0.05],
        wfs_coeffs_after=[0.0, 0.08, -0.02, 0.01],
        correction_coeffs={(2, -2): -0.1, (2, 0): 0.2, (3, 1): 0.05},
        modes=(2, 3, 4, 5, 6),
    )
    page = cp.WFSCorrectionPage(matrix_root=tmp_path)
    try:
        assert page.preview_stack.currentIndex() == 0
        assert not page.zernike_widget.has_data()
        page._apply_result(result)
        assert page.preview_stack.currentIndex() == 1
        assert page.zernike_widget.has_data()
        assert not page.zernike_widget.grab().isNull()
        page._reset_preview()
        assert page.preview_stack.currentIndex() == 0
        assert not page.zernike_widget.has_data()
    finally:
        page.close()
        app.processEvents()


def test_apply_result_without_coeffs_keeps_matrix_view(
    app: QApplication, tmp_path: Path
) -> None:
    result = _ok_result(
        correction_coeffs=None,
        wfs_coeffs_before=None,
        wfs_coeffs_after=None,
    )
    page = cp.WFSCorrectionPage(matrix_root=tmp_path)
    try:
        page._apply_result(result)
        assert page.preview_stack.currentIndex() == 0
        assert not page.zernike_widget.has_data()
    finally:
        page.close()
        app.processEvents()

