"""WS-OPMPC 动态闭环整形页面的离屏 Qt 交互测试（零硬件依赖）。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ao_shaping.gui.slm.ws_opmpc_page import WSOPMPCShapingPage


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def test_page_cold_construction_touches_no_hardware(app: QApplication) -> None:
    had_santec = "ao_shaping.drivers.slm.santec" in sys.modules
    had_daheng = "ao_shaping.drivers.ccd.daheng" in sys.modules
    page = WSOPMPCShapingPage()
    page.show()
    app.processEvents()
    try:
        assert page._worker is None
        assert len(page._shape_buttons) == 7
        assert page._shape_buttons["square"].isChecked() is True
        if not had_santec:
            assert "ao_shaping.drivers.slm.santec" not in sys.modules
        if not had_daheng:
            assert "ao_shaping.drivers.ccd.daheng" not in sys.modules
    finally:
        page.close()
        app.processEvents()


def test_real_mode_blocks_when_confirmation_declined(app: QApplication, tmp_path) -> None:
    import json

    valid_cal = tmp_path / "record.json"
    valid_cal.write_text(
        json.dumps(
            {
                "verdict": "STAGE01_COMPLETE",
                "stage1b_pupil": {"recommended_pupil": {"centre_x_slm": 868.0, "centre_y_slm": 597.6, "working_gate_radius_px": 420.0}},
                "stage1c_carrier_roi": {
                    "jacobian": {"jacobian_ccd_px_per_cyc_per_slm_px": [[7596.9, -267.6], [279.7, 7546.3]], "rms_residual_px": 1.62},
                    "best_carrier": {"axis": "y", "sign": 1, "period_px": 16, "fx_cyc_per_px": 0.0, "fy_cyc_per_px": 0.0625},
                    "roi_actual_size": [512, 512],
                    "roi_actual_center": [1356, 1402],
                },
            }
        ),
        encoding="utf-8",
    )
    page = WSOPMPCShapingPage(confirm_hardware=lambda: False)
    page._stage1_edit.setText(str(valid_cal))
    page._mode_combo.setCurrentIndex(0)  # 真实台架
    page.start_session()
    app.processEvents()
    try:
        assert page._worker is None
        assert page._start_btn.isEnabled() is True
    finally:
        page.close()
        app.processEvents()


def test_simulated_mode_runs_switches_shape_live_and_stops_cleanly(app: QApplication) -> None:
    from ao_shaping.tools.slm.ws_opmpc.bench import SimulatedWSOPMPCBench

    page = WSOPMPCShapingPage(bench_factory=lambda cal: SimulatedWSOPMPCBench(cal, device="cpu", seed=7))
    page.show()
    # 切到离线仿真模式并缩短步数以便快速完成离屏测试
    page._mode_combo.setCurrentIndex(1)
    page._settle_spin.setValue(0.05)
    page._steps_spin.setValue(8)
    page.start_session()

    deadline = time.monotonic() + 30.0
    switched = False
    while time.monotonic() < deadline:
        app.processEvents()
        if not switched and len(page._trend._pearson) >= 2:
            switched = True
            page._shape_buttons["star"].click()
            app.processEvents()
        if switched and len(page._trend._pearson) >= 4:
            break
        time.sleep(0.03)

    assert switched is True, "仿真闭环未产生足够轮次触发实时切形"
    assert len(page._trend._pearson) >= 4
    assert page._meas_canvas._pixmap is not None and not page._meas_canvas._pixmap.isNull()
    assert page._phase_canvas._pixmap is not None and not page._phase_canvas._pixmap.isNull()
    assert "Pearson:" in page._kpi_lbl.text() and "—" not in page._kpi_lbl.text().split("|")[0]

    page.stop_session()
    stop_deadline = time.monotonic() + 15.0
    while page._worker is not None and time.monotonic() < stop_deadline:
        app.processEvents()
        time.sleep(0.03)

    assert page._worker is None
    assert page._start_btn.isEnabled() is True
    page.close()
    app.processEvents()

def test_geometry_spin_ranges_derive_from_stage1_roi(app: QApplication, tmp_path) -> None:
    import json

    rec = tmp_path / "record640.json"
    rec.write_text(
        json.dumps(
            {
                "verdict": "STAGE01_COMPLETE",
                "stage1b_pupil": {
                    "recommended_pupil": {
                        "centre_x_slm": 868.0,
                        "centre_y_slm": 597.6,
                        "working_gate_radius_px": 420.0,
                    }
                },
                "stage1c_carrier_roi": {
                    "jacobian": {
                        "jacobian_ccd_px_per_cyc_per_slm_px": [[7596.9, -267.6], [279.7, 7546.3]],
                        "rms_residual_px": 1.62,
                    },
                    "best_carrier": {
                        "axis": "y",
                        "sign": 1,
                        "period_px": 16,
                        "fx_cyc_per_px": 0.0,
                        "fy_cyc_per_px": 0.0625,
                    },
                    "roi_actual_size": [640, 640],
                    "roi_actual_center": [1356, 1402],
                },
            }
        ),
        encoding="utf-8",
    )

    page = WSOPMPCShapingPage()
    page.show()
    page._stage1_edit.setText("")
    app.processEvents()
    try:
        assert page._current_roi_size() == (512, 512)
        assert page._hw_spin.value() == pytest.approx(75.0)
        assert page._hh_spin.value() == pytest.approx(75.0)
        assert page._hw_spin.maximum() == pytest.approx(214.0)
        assert page._ox_spin.minimum() == pytest.approx(-139.0)
        assert page._ox_spin.maximum() == pytest.approx(139.0)

        page._stage1_edit.setText(str(rec))
        app.processEvents()
        assert page._current_roi_size() == (640, 640)
        assert page._hw_spin.maximum() == pytest.approx(278.0)
        assert page._ox_spin.maximum() == pytest.approx(203.0)

        page._hw_spin.setValue(200.0)
        app.processEvents()
        assert page._ox_spin.maximum() == pytest.approx(78.0)
        assert page._current_target_kwargs()["half_w_px"] == pytest.approx(200.0)
        page._hw_spin.setValue(75.0)
        app.processEvents()
        assert page._ox_spin.maximum() == pytest.approx(203.0)
    finally:
        page.close()
        app.processEvents()


def test_roi_override_expands_geometry_ranges_and_forwards_config(
    app: QApplication, monkeypatch
) -> None:
    from ao_shaping.gui.slm import ws_opmpc_page as page_mod

    captured: dict = {}

    class _StubWorker:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)
            self.signals = page_mod._SessionSignals()

        def start(self) -> None:
            return None

        def isRunning(self) -> bool:
            return False

        def request_stop(self) -> None:
            return None

    monkeypatch.setattr(page_mod, "_SessionThread", _StubWorker)
    page = WSOPMPCShapingPage(bench_factory=lambda cal: None)
    try:
        assert page._current_roi_size() == (512, 512)
        assert page._roi_control.w_spin.isEnabled() is False
        assert page._hw_spin.maximum() == pytest.approx(214.0)
        page._mode_combo.setCurrentIndex(1)

        page._roi_control.override_cb.setChecked(True)
        page._roi_control.w_spin.setValue(768)
        page._roi_control.h_spin.setValue(768)
        app.processEvents()
        assert page._roi_control.w_spin.isEnabled() is True
        assert page._current_roi_size() == (768, 768)
        assert page._hw_spin.maximum() == pytest.approx(342.0)
        assert page._ox_spin.maximum() == pytest.approx(267.0)

        page.start_session()
        assert captured["config_kwargs"]["roi_size"] == (768, 768)
        assert page._roi_control.isEnabled() is False

        page._worker = None
        page._set_running_ui(False)
        page._roi_control.override_cb.setChecked(False)
        app.processEvents()
        assert page._roi_control.w_spin.isEnabled() is False
        assert page._current_roi_size() == (512, 512)
        assert page._hw_spin.maximum() == pytest.approx(214.0)
        page.start_session()
        assert captured["config_kwargs"]["roi_size"] is None
    finally:
        page._worker = None
        page.close()
        app.processEvents()


def test_session_thread_applies_roi_override_before_bench_factory(app: QApplication) -> None:
    from ao_shaping.gui.slm.ws_opmpc_page import _SessionThread

    seen: dict = {}

    def _factory(cal):
        seen["roi"] = cal.roi_size
        raise RuntimeError("stop-after-cal")

    thread = _SessionThread(
        use_hardware=False,
        stage1_path="",
        slm_number=1,
        cam_id=0,
        post_acquire_delay_s=0,
        config_kwargs={"roi_size": (768, 768)},
        target_kwargs={
            "shape": "square",
            "offset_x_px": 0.0,
            "offset_y_px": 0.0,
            "half_w_px": 75.0,
            "half_h_px": 75.0,
        },
        bench_factory=_factory,
    )
    failed: list[str] = []
    thread.signals.failed.connect(failed.append)
    thread.run()
    assert seen["roi"] == (768, 768)
    assert failed


def _valid_record_json() -> dict:
    return {
        "verdict": "STAGE01_COMPLETE",
        "stage1b_pupil": {
            "recommended_pupil": {
                "centre_x_slm": 868.0,
                "centre_y_slm": 597.6,
                "working_gate_radius_px": 420.0,
            }
        },
        "stage1c_carrier_roi": {
            "jacobian": {
                "jacobian_ccd_px_per_cyc_per_slm_px": [[7596.9, -267.6], [279.7, 7546.3]],
                "rms_residual_px": 1.62,
            },
            "best_carrier": {
                "axis": "y",
                "sign": 1,
                "period_px": 16,
                "fx_cyc_per_px": 0.0,
                "fy_cyc_per_px": 0.0625,
            },
            "roi_actual_size": [512, 512],
            "roi_actual_center": [1356, 1402],
        },
    }


def test_page_exposes_max_iterations_keep_phase_and_calib_generator(app: QApplication) -> None:
    page = WSOPMPCShapingPage()
    try:
        assert page._max_iter_spin.minimum() == 0
        assert page._max_iter_spin.value() == 0
        assert page._keep_phase_cb.isChecked() is True
        assert page._gen_cal_btn.isEnabled() is True
        assert page._pause_export.enabled_cb.isChecked() is True
    finally:
        page.close()
        app.processEvents()


def test_page_forwards_max_iterations_and_keep_phase_to_config(app: QApplication, monkeypatch) -> None:
    from ao_shaping.gui.slm import ws_opmpc_page as page_mod

    captured: dict = {}

    class _StubWorker:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)
            self.signals = page_mod._SessionSignals()

        def start(self) -> None:
            return None

        def isRunning(self) -> bool:
            return False

        def request_stop(self) -> None:
            return None

    monkeypatch.setattr(page_mod, "_SessionThread", _StubWorker)
    page = WSOPMPCShapingPage(bench_factory=lambda cal: None)
    try:
        page._mode_combo.setCurrentIndex(1)
        page._max_iter_spin.setValue(7)
        page._keep_phase_cb.setChecked(False)
        page.start_session()
        cfg = captured["config_kwargs"]
        assert cfg["max_iterations"] == 7
        assert cfg["keep_phase_on_stop"] is False
    finally:
        page._worker = None
        page.close()
        app.processEvents()


def test_page_pause_exports_phase_via_worker(app: QApplication, tmp_path) -> None:
    page = WSOPMPCShapingPage(bench_factory=lambda cal: None)
    target = tmp_path / "paused_phase.csv"

    class _StubWorker:
        def __init__(self) -> None:
            self.exported: list[str] = []

        def isRunning(self) -> bool:
            return True

        def pause(self) -> None:
            return None

        def resume(self) -> None:
            return None

        def save_current_phase(self, path: str) -> str:
            self.exported.append(path)
            return str(Path(path).resolve())

    worker = _StubWorker()
    page._worker = worker
    try:
        page._pause_export.path_edit.setText(str(target))
        page._toggle_pause()
        assert worker.exported == [str(target)]
        assert Path(page._pause_export.path_edit.text()) == target.resolve()
        assert page._pause_btn.text() == "继续"
    finally:
        page._worker = None
        page.close()
        app.processEvents()


def test_page_applies_generated_calibration(app: QApplication, tmp_path) -> None:
    import json

    record = tmp_path / "record.json"
    record.write_text(json.dumps(_valid_record_json()), encoding="utf-8")
    page = WSOPMPCShapingPage()
    try:
        page._apply_generated_calibration(record)
        app.processEvents()
        assert page._stage1_edit.text() == str(record)
        assert "光瞳" in page._cal_summary.text()
    finally:
        page.close()
        app.processEvents()


def test_calib_dialog_generates_record_and_accepts(app: QApplication, tmp_path) -> None:
    import json

    from ao_shaping.gui.slm.ws_opmpc_calib_page import Stage1CalibDialog, Stage1CalibRun

    record = tmp_path / "record.json"
    calls: list[tuple] = []

    def _gen(out_dir, wait_s, delay_s) -> Stage1CalibRun:
        calls.append((out_dir, wait_s, delay_s))
        record.write_text(json.dumps(_valid_record_json()), encoding="utf-8")
        return Stage1CalibRun(True, record, "fake stage01 log")

    dialog = Stage1CalibDialog(generator=_gen)
    try:
        dialog._out_edit.setText(str(tmp_path))
        dialog._wait_spin.setValue(120)
        dialog._start()
        deadline = time.monotonic() + 20.0
        while (dialog._worker is not None or dialog.record_path is None) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        assert calls and calls[0][0] == tmp_path and calls[0][1] == 120
        assert dialog.record_path == record
        assert dialog._use_btn.isEnabled() is True
        assert "fake stage01 log" in dialog._log.toPlainText()
        dialog._use_btn.click()
        assert dialog.result() == 1
    finally:
        dialog.close()
        app.processEvents()


def test_calib_dialog_reports_failure_and_blocks_use(app: QApplication) -> None:
    from ao_shaping.gui.slm.ws_opmpc_calib_page import Stage1CalibDialog, Stage1CalibRun

    dialog = Stage1CalibDialog(generator=lambda out_dir, wait_s, delay_s: Stage1CalibRun(False, None, "verdict=FAILED"))
    try:
        dialog._start()
        deadline = time.monotonic() + 20.0
        while dialog._worker is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        assert dialog.record_path is None
        assert dialog._use_btn.isEnabled() is False
        assert "失败" in dialog._status.text()
        assert "verdict=FAILED" in dialog._log.toPlainText()
    finally:
        dialog.close()
        app.processEvents()


def test_generate_stage1_record_builds_command_and_validates_record(tmp_path) -> None:
    import json
    from types import SimpleNamespace

    from ao_shaping.gui.slm.ws_opmpc_calib_page import generate_stage1_record

    out = tmp_path / "stage01"
    out.mkdir()
    (out / "record.json").write_text(json.dumps(_valid_record_json()), encoding="utf-8")
    seen: dict = {}

    def _runner(cmd, **kwargs) -> SimpleNamespace:
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return SimpleNamespace(stdout="stage log", stderr="", returncode=0)

    res = generate_stage1_record(out, 60, 5, runner=_runner)
    cmd = seen["cmd"]
    assert res.ok is True and res.record_path == out / "record.json"
    assert "--execute" in cmd and cmd[cmd.index("--out") + 1] == str(out)
    assert cmd[cmd.index("--wait-until-idle") + 1] == "60"
    assert cmd[cmd.index("--post-acquire-delay-s") + 1] == "5"
    assert seen["kwargs"]["cwd"] and "stage log" in res.log

    bad = {**_valid_record_json(), "verdict": "STAGE01_INCOMPLETE"}
    (out / "record.json").write_text(json.dumps(bad), encoding="utf-8")
    res_bad = generate_stage1_record(out, 60, 5, runner=_runner)
    assert res_bad.ok is False and res_bad.record_path is None
    assert "标定未完成" in res_bad.log


def _direction_record_json() -> dict:
    payload = _valid_record_json()
    payload["stage1c_carrier_roi"]["carrier_rows"] = [
        {
            "axis": "y",
            "sign": 1,
            "period_px": 16,
            "fx_cyc_per_px": 0.0,
            "fy_cyc_per_px": 0.0625,
            "first_order_xy_ccd": [1357.43, 1401.98],
            "E128_mean": 100.0,
        },
        {
            "axis": "y",
            "sign": -1,
            "period_px": 32,
            "fx_cyc_per_px": 0.0,
            "fy_cyc_per_px": -0.03125,
            "first_order_xy_ccd": [1848.56, 947.54],
            "E128_mean": 200.0,
        },
    ]
    return payload


def test_direction_combo_options_tooltips_and_disabled_while_running(app: QApplication) -> None:
    page = WSOPMPCShapingPage()
    try:
        combo = page._direction_combo
        keys = [combo.itemData(i) for i in range(combo.count())]
        assert keys == ["auto", "x+", "x-", "y+", "y-", "original"]
        assert [combo.itemText(i) for i in range(combo.count())] == keys
        assert combo.direction() == "auto"
        assert combo.toolTip()
        for i in range(combo.count()):
            tip = combo.itemData(i, Qt.ItemDataRole.ToolTipRole)
            assert tip and ("CCD" in tip or "标定" in tip)
        assert combo.isEnabled() is True
        page._set_running_ui(True)
        assert combo.isEnabled() is False
        page._set_running_ui(False)
        assert combo.isEnabled() is True
    finally:
        page.close()
        app.processEvents()


def test_direction_summary_reflects_selected_direction_and_errors(
    app: QApplication, tmp_path
) -> None:
    import json

    rec = tmp_path / "record_direction.json"
    rec.write_text(json.dumps(_direction_record_json()), encoding="utf-8")
    page = WSOPMPCShapingPage()
    try:
        page._stage1_edit.setText(str(rec))
        app.processEvents()
        auto_text = page._cal_summary.text()
        # auto 默认按 CCD 长边（x）选择，得到 x+ 对应载波与 ROI 中心。
        assert "离轴方向 auto" in auto_text
        assert "载波 y-1 p=32px" in auto_text
        assert "(1849, 948)" in auto_text
        assert "#57a773" in page._cal_summary.styleSheet()

        page._direction_combo.setCurrentIndex(page._direction_combo.findData("original"))
        original_text = page._cal_summary.text()
        assert "离轴方向 original" in original_text
        assert "载波 y+1 p=16px" in original_text
        assert "(1356, 1402)" in original_text
        assert "#57a773" in page._cal_summary.styleSheet()

        page._direction_combo.setCurrentIndex(page._direction_combo.findData("x-"))
        assert "离轴方向 x- 不可用" in page._cal_summary.text()
        assert "#e0575a" in page._cal_summary.styleSheet()

        page._direction_combo.setCurrentIndex(page._direction_combo.findData("y+"))
        assert "载波 y+1 p=16px" in page._cal_summary.text()
        assert "#57a773" in page._cal_summary.styleSheet()
    finally:
        page.close()
        app.processEvents()


def test_real_mode_direction_error_blocks_with_warning(
    app: QApplication, tmp_path, monkeypatch
) -> None:
    import json
    from PySide6.QtWidgets import QMessageBox

    rec = tmp_path / "record_direction.json"
    rec.write_text(json.dumps(_direction_record_json()), encoding="utf-8")
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda parent, title, text, *args, **kwargs: warnings.append((title, text)),
    )
    page = WSOPMPCShapingPage(confirm_hardware=lambda: True)
    try:
        page._mode_combo.setCurrentIndex(0)
        page._stage1_edit.setText(str(rec))
        page._direction_combo.setCurrentIndex(page._direction_combo.findData("x-"))
        page.start_session()
        assert page._worker is None
        assert len(warnings) == 1
        assert "方向" in warnings[0][0]
        assert "x- 不可用" in warnings[0][1]
    finally:
        page.close()
        app.processEvents()


def test_page_forwards_direction_as_separate_worker_arg(app: QApplication, monkeypatch) -> None:
    from ao_shaping.gui.slm import ws_opmpc_page as page_mod

    captured: dict = {}

    class _StubWorker:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)
            self.signals = page_mod._SessionSignals()

        def start(self) -> None:
            return None

        def isRunning(self) -> bool:
            return False

        def request_stop(self) -> None:
            return None

    monkeypatch.setattr(page_mod, "_SessionThread", _StubWorker)
    page = WSOPMPCShapingPage(bench_factory=lambda cal: None)
    try:
        page._mode_combo.setCurrentIndex(1)
        page._direction_combo.setCurrentIndex(page._direction_combo.findData("x+"))
        page.start_session()
        assert captured["direction"] == "x+"
        assert "direction" not in captured["config_kwargs"]
    finally:
        page._worker = None
        page.close()
        app.processEvents()


def test_session_thread_applies_direction_after_roi_override(
    app: QApplication, tmp_path, monkeypatch
) -> None:
    import json
    from ao_shaping.gui.slm.ws_opmpc_page import _SessionThread
    from ao_shaping.utils.slm import offaxis_calibration as cal_mod

    rec = tmp_path / "record_direction.json"
    rec.write_text(json.dumps(_direction_record_json()), encoding="utf-8")
    order: list[tuple] = []
    orig_roi = cal_mod.Stage1Calibration.with_roi
    orig_dir = cal_mod.Stage1Calibration.with_direction

    def _spy_roi(self, roi_size, **kwargs):
        order.append(("roi", tuple(roi_size)))
        return orig_roi(self, roi_size, **kwargs)

    def _spy_dir(self, direction: str = "auto"):
        order.append(("direction", direction, self.roi_size))
        return orig_dir(self, direction)

    monkeypatch.setattr(cal_mod.Stage1Calibration, "with_roi", _spy_roi)
    monkeypatch.setattr(cal_mod.Stage1Calibration, "with_direction", _spy_dir)
    seen: dict = {}

    def _factory(cal):
        seen["roi"] = cal.roi_size
        seen["center"] = cal.roi_center
        seen["sign"] = cal.carrier_sign
        raise RuntimeError("stop-after-cal")

    thread = _SessionThread(
        use_hardware=False,
        stage1_path=str(rec),
        slm_number=1,
        cam_id=0,
        post_acquire_delay_s=0,
        config_kwargs={"roi_size": (768, 768)},
        target_kwargs={
            "shape": "square",
            "offset_x_px": 0.0,
            "offset_y_px": 0.0,
            "half_w_px": 75.0,
            "half_h_px": 75.0,
        },
        bench_factory=_factory,
        direction="x+",
    )
    failed: list[str] = []
    thread.signals.failed.connect(failed.append)
    thread.run()
    assert order == [("roi", (768, 768)), ("direction", "x+", (768, 768))]
    assert seen == {"roi": (768, 768), "center": (1849, 948), "sign": -1}
    assert failed
