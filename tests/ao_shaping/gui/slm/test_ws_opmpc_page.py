"""WS-OPMPC 动态闭环整形页面的离屏 Qt 交互测试（零硬件依赖）。"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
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
