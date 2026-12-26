"""历史数据归档回放页的离线契约 (离屏, 不碰设备)。

钉住三件事:
* 同时支持 capture_records (CCD 画面) 与 iterations (相位) 两种归档的口味;
* 左侧导航选中后, 右侧填充记录表并显示标定光路信息标签;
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


def test_history_page_replays_iterations_phase(tmp_path, monkeypatch, app) -> None:
    _write_iterations_phase(tmp_path / "session_b" / "iterations.pkl")
    page = _page(monkeypatch, tmp_path, app)
    page._list.setCurrentRow(0)
    app.processEvents()
    assert page._payload is not None
    assert page._table.rowCount() == 2
    # 相位口味的第一条应渲染相位预览 (stack 切到相位视图)。
    assert page._stack.currentIndex() == 0
    assert not page._phase_pix.pixmap().isNull() or page._phase_pix.text() != ""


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
    np.save(ws_dir / "r0000_square_init.npy", frame, allow_pickle=False)


def test_history_page_lists_ws_entry_with_calibration(tmp_path, monkeypatch, app) -> None:
    _write_ws_opmpc(tmp_path / "ws_opmpc_20261226T010203Z")
    page = _page(monkeypatch, tmp_path, app)
    assert page._list.count() == 1
    assert "ws_opmpc_" in page._list.item(0).text()

    page._list.setCurrentRow(0)
    app.processEvents()
    assert page._payload is not None
    assert page._payload.flavor == "ws_opmpc"
    assert page._table.rowCount() == 1
    assert "光瞳中心" in page._calib_label.text()
    assert "946.3" in page._calib_label.text()


def test_history_page_bad_archive_shows_notice(tmp_path, monkeypatch, app) -> None:
    (tmp_path / "session_bad").mkdir(parents=True)
    (tmp_path / "session_bad" / "broken.pkl").write_bytes(b"not a pickle")
    page = _page(monkeypatch, tmp_path, app)
    page._list.setCurrentRow(0)
    app.processEvents()
    assert page._table.rowCount() == 0
