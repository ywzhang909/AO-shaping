"""历史数据归档回放页的离线契约 (离屏, 不碰设备)。

钉住这几件事:
* 同一记录同时展示 CCD 光斑与 SLM 相位 (缺失时清空, 指标始终保留);
* 支持旧 pkl、capture npz 与 replay_v1 (session.json + records.jsonl + frames/*.npy);
* 说明文案只进 tooltip, 不写在图像区正文;
* 坏归档只显示提示, 不抛异常。
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from ao_shaping.gui.slm.transfer_desktop import archive_replay as ar
from ao_shaping.gui.slm.transfer_desktop import history_replay_page as hrp
from ao_shaping.tools.slm.ws_opmpc.recording import WSOPMPCRecorder
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def _write_capture(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    height, width = 24, 32
    frames = np.stack(
        [
            (rng.random((height, width)) * 40.0 + 1500.0).astype(np.uint16)
            for _ in range(2)
        ]
    )
    panel_gray = rng.integers(0, 1024, size=(16, 24)).astype(np.uint16)
    panel_phase = (panel_gray.astype(np.float64) / 1023.0) * 2.0 * np.pi
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        raw_frames=frames,
        panel_gray=panel_gray,
        panel_phase=panel_phase,
    )


def _dump(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(records, handle)
    return path


def _write_capture_records(folder: Path, n: int = 2) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for i in range(n):
        name = f"capture_{i:04d}.npz"
        _write_capture(folder / name, seed=i)
        names.append(name)
    records = [
        {"label": f"blk{i}", "file": nm, "metrics": {"cv": 0.1 * i, "ee_roi": 0.5}}
        for i, nm in enumerate(names)
    ]
    return _dump(folder / "capture_records.pkl", records)


def _write_iterations_phase(path: Path, n: int = 2) -> Path:
    rng = np.random.default_rng(123)
    records = [
        {
            "shape": "square",
            "block": 0,
            "iteration": i,
            "phase": rng.random((16, 16)).astype(np.float32) * 6.28,
            "terms": {"loss": 1.0 - 0.1 * i, "ee_roi": 0.4},
        }
        for i in range(n)
    ]
    return _dump(path, records)


def _page(monkeypatch: pytest.MonkeyPatch, root: Path, app: QApplication):
    monkeypatch.setattr(hrp, "data_subdir", lambda *parts: root)
    page = hrp.HistoryReplayPage()
    page._scan()
    return page


def test_history_page_lists_and_replays_capture(tmp_path, monkeypatch, app) -> None:
    _write_capture_records(tmp_path / "session_a")
    page = _page(monkeypatch, tmp_path, app)
    assert page._list.count() == 1

    page._list.setCurrentRow(0)
    app.processEvents()
    assert page._payload is not None
    assert page._table.rowCount() == 2
    assert page._calib_label.text() != ""
    # 旧 capture_records npz 同时带 raw_frames 与 panel_phase: 同一记录两视图都在。
    assert not page._ccd_pix.pixmap().isNull()
    assert page._ccd_pix.text() == ""
    assert not page._phase_pix.pixmap().isNull()
    assert page._phase_pix.text() == ""
    assert "cv" in page._metric_label.text()
    assert "ee_roi" in page._metric_label.text()


def test_history_page_replays_iterations_phase(tmp_path, monkeypatch, app) -> None:
    _write_iterations_phase(tmp_path / "session_b" / "iterations.pkl")
    page = _page(monkeypatch, tmp_path, app)
    page._list.setCurrentRow(0)
    app.processEvents()
    assert page._payload is not None
    assert page._table.rowCount() == 2
    assert not page._phase_pix.pixmap().isNull()
    assert page._phase_pix.text() == ""
    # 只有相位没有 CCD: CCD 区清空, 原因在 tooltip 里。
    assert page._ccd_pix.pixmap().isNull()
    assert page._ccd_pix.text() == ""
    assert "没有" in page._ccd_pix.toolTip() or "未提供" in page._ccd_pix.toolTip()
    assert "loss" in page._metric_label.text()


def test_history_page_clears_missing_views_but_keeps_metrics(
    tmp_path, monkeypatch, app
) -> None:
    _write_capture_records(tmp_path / "session_c")
    page = _page(monkeypatch, tmp_path, app)
    page._list.setCurrentRow(0)
    app.processEvents()
    assert not page._ccd_pix.pixmap().isNull()
    assert not page._phase_pix.pixmap().isNull()

    page._show_record(
        ar.ArchiveRecord(
            index=9,
            label="fit",
            ccd_path=None,
            phase=None,
            metrics={"loss": 0.25, "gain": 0.5},
        )
    )
    assert page._ccd_pix.pixmap().isNull()
    assert page._ccd_pix.text() == ""
    assert page._phase_pix.pixmap().isNull()
    assert page._phase_pix.text() == ""
    assert "未提供" in page._ccd_pix.toolTip()
    assert "未提供" in page._phase_pix.toolTip()
    assert "loss" in page._metric_label.text()
    assert "gain" in page._metric_label.text()


def _stage1_calibration(source_path: str) -> Stage1Calibration:
    return Stage1Calibration(
        source_path=source_path,
        pupil_cx_slm=946.3,
        pupil_cy_slm=688.9,
        working_gate_radius_px=340.0,
        jacobian_2x2=((1.0, 0.1), (0.2, 2.0)),
        carrier_fx_cyc_per_px=0.0625,
        carrier_fy_cyc_per_px=0.0,
        carrier_period_px=16,
        carrier_axis="x",
        carrier_sign=1,
        roi_size=(512, 512),
        roi_center=(1356, 1402),
        zero_xy_ccd=(1373, 929),
        recommended_start_exposure_ms=0.08,
    )


def _write_ws_opmpc(ws_dir: Path) -> None:
    recorder = WSOPMPCRecorder(
        ws_dir, _stage1_calibration("stage1_record.json"), {"save_frames": True}
    )
    phase = np.linspace(0.0, 2.0 * np.pi, 20, dtype=np.float32).reshape(4, 5)

    class _Spec:
        shape = "square"
        offset_x_px = 0.0
        offset_y_px = 0.0

    class _Metrics:
        target_pearson_roi = 0.90
        core_cv_bgsub = 0.12
        saturated_px = 0

    recorder.record(
        0, _Spec(), _Metrics(), phase, suffix="init",
        wall_ms=12.5, solve_ms=5.0, compose_ms=1.5,
        exposure_ms=0.08, gain=0.58,
    )
    frame = np.arange(20, dtype=np.uint16).reshape(4, 5)
    np.save(ws_dir / "frames" / "r0000_square_init.npy", frame, allow_pickle=False)


def test_history_page_lists_ws_entry_with_calibration(tmp_path, monkeypatch, app) -> None:
    _write_ws_opmpc(tmp_path / "ws_opmpc_20261226T010203Z")
    page = _page(monkeypatch, tmp_path, app)
    assert page._list.count() == 1
    assert "ws_opmpc_" in page._list.item(0).text()
    assert page._entries[0].kind == "replay_v1"

    page._list.setCurrentRow(0)
    app.processEvents()
    assert page._payload is not None
    assert page._payload.flavor == "replay_v1"
    assert page._table.rowCount() == 1
    assert "光瞳中心" in page._calib_label.text()
    assert "946.3" in page._calib_label.text()
    # replay_v1: npy 帧 + npy 相位同时上屏。
    assert not page._ccd_pix.pixmap().isNull()
    assert not page._phase_pix.pixmap().isNull()
    assert page._metric_label.text() != ""


def test_history_page_bad_archive_shows_notice(tmp_path, monkeypatch, app) -> None:
    (tmp_path / "session_bad").mkdir(parents=True)
    (tmp_path / "session_bad" / "broken.pkl").write_bytes(b"not a pickle")
    page = _page(monkeypatch, tmp_path, app)
    page._list.setCurrentRow(0)
    app.processEvents()
    assert page._table.rowCount() == 0
