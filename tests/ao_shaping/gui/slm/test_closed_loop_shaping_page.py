"""实测闭环页的离屏行为测试（不打开 SLM / CCD / 激光）。

核心逻辑（门禁、接受/回滚、适配）已在 ``test_closed_loop_shaping`` 里逐条钉住；
这里只验页面这层容易出错的三件事：

* 页面构造**不碰设备**，也不 import torch —— 冷启动切页不该拉起任何驱动；
* 没在确认框里点「是」就**不占用设备**；
* 确认后整场闭环跑在 worker 线程里，实测结果渲染到轮次表，结束时把设备关掉；
* transfer 适配默认关闭，开启后三件套只在占用设备前做**只读**校验。
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from ao_shaping.gui.slm.closed_loop_shaping import (
    CapturedFrame,
    FrameGate,
    LoopState,
    LoopSummary,
    RoundRecord,
    analysis_grid,
    target_field,
)

_SENSOR = 40
_SPAN = 4
_CENTRE = (10.0, 10.0)


@pytest.fixture(scope="module")
def app() -> QApplication:
    """离屏 QApplication（一个进程只能有一个）。"""
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def _target() -> np.ndarray:
    return target_field(analysis_grid(_CENTRE, _SPAN), half_width=2.0, half_height=2.0)


def _good_frame() -> np.ndarray:
    """窗口内采样点上的目标形状（峰值 66，远低于饱和门限）。"""
    frame = np.zeros((_SENSOR, _SENSOR), dtype=np.float64)
    grid = analysis_grid(_CENTRE, _SPAN)
    frame[grid[..., 1].astype(int), grid[..., 0].astype(int)] = 60.0 * _target() + 6.0
    return frame


class _Bench:
    """假光路：每次下发后都返回一张合格的实测帧。"""

    def __init__(self) -> None:
        self.applied: list[np.ndarray] = []
        self.closed = False
        self.opened = 0
        self._frame_id = 0

    def open(self) -> None:
        self.opened += 1

    def describe(self) -> dict:
        return {"name": "fake-bench", "sensor": _SENSOR}

    def apply_phase(self, phase: np.ndarray, *, purpose: str = "candidate") -> str:
        self.applied.append(np.array(phase, dtype=np.float64, copy=True))
        return f"phase-{len(self.applied)}"

    def capture(self, *, purpose: str = "candidate") -> CapturedFrame:
        self._frame_id += 1
        return CapturedFrame(
            frame=_good_frame(),
            frame_id=self._frame_id,
            exposure_ms=1.0,
            full_scale=255.0,
            monotonic_ns=time.monotonic_ns(),
        )

    def close(self) -> None:
        self.closed = True


class _Forward:
    """把控制网格池化到分析网格的替身物理预测模型（与核心测试同一手法）。"""

    def __init__(self, shape: tuple[int, int]) -> None:
        self._shape = shape

    def predict(self, phase, exposure_ms=None):
        import torch
        import torch.nn.functional as F

        p = phase if torch.is_tensor(phase) else torch.as_tensor(np.asarray(phase))
        if p.ndim == 2:
            p = p[None]
        pooled = F.adaptive_avg_pool2d(p, self._shape)
        return 0.5 + 0.5 * torch.tanh(pooled)


def _make_page(**kwargs):
    from ao_shaping.gui.slm.closed_loop_shaping_page import ClosedLoopShapingPage

    page = ClosedLoopShapingPage(**kwargs)
    page._span.setValue(_SPAN)
    page._centre_x.setValue(_CENTRE[0])
    page._centre_y.setValue(_CENTRE[1])
    page._half_width.setValue(2.0)
    page._half_height.setValue(2.0)
    page._grid_size.setValue(8)
    page._exposure_ms.setValue(1.0)
    return page


def test_page_construction_touches_no_devices(app) -> None:
    """构造页面只搭控件：工厂一次都不该被调用，也没有起线程。"""
    calls: list[str] = []
    page = _make_page(
        bench_factory=lambda: calls.append("bench"),
        forward_factory=lambda xy: calls.append("forward"),
        adapter_factory=lambda xy: calls.append("adapter"),
    )
    try:
        assert calls == []
        assert page._thread is None
        assert page._table.rowCount() == 0
    finally:
        page.close()
        app.processEvents()


def test_start_without_confirmation_does_not_open_devices(app, monkeypatch) -> None:
    """确认框点「否」= 什么都不做：不开设备、不起线程。"""
    opened: list[str] = []
    page = _make_page(bench_factory=lambda: opened.append("bench"))
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No
    )
    try:
        page.on_start()
        assert opened == []
        assert page._thread is None
        assert "取消" in page._log.toPlainText()
    finally:
        page.close()
        app.processEvents()


def _wait_until(app: QApplication, predicate, *, timeout_s: float = 120.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _drive_confirming(
    app: QApplication, page, *, timeout_s: float = 180.0, stop_after: int | None = None
) -> bool:
    """代替操作员：每当闭环停下来等确认就点「接受候选」，直到线程结束。

    ``confirm`` 策略下每一轮都停一次，只接受一次会让线程永远等第二轮的决定。
    """
    deadline = time.monotonic() + timeout_s
    accepted = 0
    while time.monotonic() < deadline:
        app.processEvents()
        thread = page._thread
        if thread is None:
            return True
        if stop_after is not None and accepted >= stop_after:
            return False
        if thread.runner.state is LoopState.AWAITING_DECISION:
            page.on_accept()
            accepted += 1
        time.sleep(0.01)
    return False


def test_confirmed_run_renders_measured_rounds_and_closes_devices(
    app, monkeypatch
) -> None:
    """人工确认路径：实测轮次进表、人工接受生效、结束时设备被关闭。"""
    bench = _Bench()
    page = _make_page(
        bench_factory=lambda: bench,
        forward_factory=lambda xy: _Forward(xy.shape[:2]),
    )
    page._rounds.setValue(2)
    page._auto_accept.setChecked(False)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )
    try:
        page.on_start()
        assert page._thread is not None

        # 等到第一次"待确认"，此时必须出现实测分数而不是预测分数。
        assert _wait_until(app, lambda: bool(page._decision_hint.text()))
        assert "实测分数" in page._decision_hint.text()

        assert _drive_confirming(app, page)
        assert page._table.rowCount() >= 2
        decisions = [
            page._table.item(row, 6).text() for row in range(page._table.rowCount())
        ]
        assert decisions[0] == "起点"
        assert "人工接受" in decisions
        # 实测分数列必须是数值，不能是"—"（起点与候选都是实测过的）。
        assert all(
            page._table.item(row, 2).text() != "—"
            for row in range(page._table.rowCount())
        )
        # 页面接线必须让 worker 打开设备一次：否则真实的 HardwareBench 会在
        # 第一次 describe/下发时抛 "open() must be called first"。
        assert bench.opened == 1
        assert bench.closed is True
        assert "已停止" in page._state_label.text()
    finally:
        page.close()
        app.processEvents()


def test_reference_ring_configuration_is_checked_before_devices(app, monkeypatch) -> None:
    """只填一个半径时页面先拦住：不弹线程、不占设备、日志留原因。"""
    bench = _Bench()
    page = _make_page(
        bench_factory=lambda: bench,
        forward_factory=lambda xy: _Forward(xy.shape[:2]),
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args, **kwargs: warnings.append(str(args[1]) if len(args) > 1 else ""),
    )
    try:
        page._reference_inner_px.setValue(8)
        page._reference_outer_px.setValue(0)
        page.on_start()
        assert page._thread is None
        assert bench.opened == 0
        assert warnings
        assert "未占用设备" in page._log.toPlainText()
    finally:
        page.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# transfer 在线适配的接线（路径校验 / 默认关闭 / 真实 adapter）
# ---------------------------------------------------------------------------


def _write_calibration_dataset(root, *, reference: bool = True) -> None:
    """写一个最小合法采集数据集：reference_start + x/y 各一对 ±ramp。

    载荷内容无关紧要（``seed_from_source`` 只复制文件），但文件必须存在，
    校验会逐个 stat。
    """
    import json

    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if reference:
        rows.append(
            {"file": "ref.npz", "label": "reference_start", "spot_xy": [10.0, 10.0]}
        )
    for axis in ("x", "y"):
        for sign in ("1", "-1"):
            rows.append({"file": f"ramp_{axis}_{sign}.npz", "label": f"ramp_{axis}_2_{sign}"})
    for row in rows:
        (root / row["file"]).write_bytes(b"npz-placeholder")
    (root / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")


def _write_checkpoint(root) -> Path:
    import json

    root.mkdir(parents=True, exist_ok=True)
    path = root / "frozen_parameters.json"
    path.write_text(json.dumps({"parameters": {}, "ramp_matrix": []}), encoding="utf-8")
    return path


def test_adaptation_is_off_by_default(app, tmp_path) -> None:
    """适配默认关闭：不勾选时不做任何路径校验，也不构造 adapter。"""
    page = _make_page()
    try:
        assert page._adapt.isChecked() is False
        assert "未启用" in page._adapt_hint.text()
        assert page._adaptation_input_error() is not None  # 空路径必然不合格
    finally:
        page.close()
        app.processEvents()


def test_adaptation_rejects_missing_reference_start(app, tmp_path) -> None:
    """缺 reference_start 时明确报原点无从确定，而不是等到 worker 里才炸。"""
    page = _make_page()
    source = tmp_path / "source"
    _write_calibration_dataset(source, reference=False)
    page._adapt.setChecked(True)
    page._checkpoint_edit.setText(str(_write_checkpoint(tmp_path / "ckpt")))
    page._session_dir_edit.setText(str(tmp_path / "session"))
    page._source_dataset_edit.setText(str(source))
    try:
        problem = page._adaptation_input_error()
        assert problem is not None
        assert "reference_start" in problem
    finally:
        page.close()
        app.processEvents()


def test_adaptation_rejects_missing_ramp_pair(app, tmp_path) -> None:
    """每个轴必须同 period 的 +1/-1 成对；缺负 ramp 要指名到轴。"""
    page = _make_page()
    source = tmp_path / "source"
    _write_calibration_dataset(source)
    rows = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    rows = [row for row in rows if row["label"] != "ramp_y_2_-1"]
    (source / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    page._checkpoint_edit.setText(str(_write_checkpoint(tmp_path / "ckpt")))
    page._session_dir_edit.setText(str(tmp_path / "session"))
    page._source_dataset_edit.setText(str(source))
    try:
        problem = page._adaptation_input_error()
        assert problem is not None
        assert "y 轴" in problem
    finally:
        page.close()
        app.processEvents()


def test_adaptation_rejects_session_dir_equal_to_source_dataset(app, tmp_path) -> None:
    """会话目录不能等于标定源：新样本会混进标定数据。"""
    page = _make_page()
    source = tmp_path / "source"
    _write_calibration_dataset(source)
    page._checkpoint_edit.setText(str(_write_checkpoint(tmp_path / "ckpt")))
    page._session_dir_edit.setText(str(source))
    page._source_dataset_edit.setText(str(source))
    try:
        problem = page._adaptation_input_error()
        assert problem is not None
        assert "相同" in problem
    finally:
        page.close()
        app.processEvents()


def test_adaptation_accepts_a_replayable_calibrated_dataset(app, tmp_path) -> None:
    """齐全的检查点 + 标定数据集 + 独立会话目录应通过只读校验。"""
    page = _make_page()
    source = tmp_path / "source"
    _write_calibration_dataset(source)
    page._checkpoint_edit.setText(str(_write_checkpoint(tmp_path / "ckpt")))
    page._session_dir_edit.setText(str(tmp_path / "session"))
    page._source_dataset_edit.setText(str(source))
    try:
        assert page._adaptation_input_error() is None
        # 校验必须是只读的：通过校验不等于已经建目录或复制标定行。
        assert not (tmp_path / "session").exists()
    finally:
        page.close()
        app.processEvents()


def test_start_refuses_before_devices_when_adaptation_paths_are_bad(
    app, monkeypatch
) -> None:
    """勾了适配但路径不合格：连确认框都不该弹，更不该打开设备。"""
    opened: list[str] = []
    warnings: list[str] = []
    questions: list[str] = []
    page = _make_page(bench_factory=lambda: opened.append("bench"))
    page._adapt.setChecked(True)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: questions.append("asked")
    )
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *a, **k: warnings.append(a[2] if len(a) > 2 else "")
    )
    try:
        page.on_start()
        assert opened == []
        assert questions == []
        assert page._thread is None
        assert warnings and "检查点" in warnings[0]
    finally:
        page.close()
        app.processEvents()


def test_default_adapter_builds_from_paths_without_torch_or_drivers(
    app, tmp_path
) -> None:
    """没有注入工厂时，页面用三件套构造真实 adapter 并完成开场标定。

    构造只做 JSON/文件操作；torch 与硬件驱动都不该因此被导入。
    """
    import sys

    from ao_shaping.gui.slm.closed_loop_shaping import OnlineTransferAdapter

    page = _make_page()
    source = tmp_path / "source"
    _write_calibration_dataset(source)
    page._checkpoint_edit.setText(str(_write_checkpoint(tmp_path / "ckpt")))
    page._session_dir_edit.setText(str(tmp_path / "session"))
    page._source_dataset_edit.setText(str(source))
    torch_was_loaded = "torch" in sys.modules
    drivers_was_loaded = "ao_shaping.drivers" in sys.modules
    try:
        adapter = page._make_adapter(analysis_grid(_CENTRE, _SPAN))
        assert isinstance(adapter, OnlineTransferAdapter)
        assert adapter.seeded is True
        assert adapter.seed_error is None
        assert adapter.span == _SPAN
        # 只比较构造前后：同进程里别的页面可能早已导入这些模块。
        assert ("torch" in sys.modules) is torch_was_loaded
        assert ("ao_shaping.drivers" in sys.modules) is drivers_was_loaded
    finally:
        page.close()
        app.processEvents()


def test_stop_request_ends_the_loop_and_reports_reason(app, monkeypatch) -> None:
    """停止按钮走 runner.request_stop：结束后页面回到空闲控件状态。"""
    bench = _Bench()
    page = _make_page(
        bench_factory=lambda: bench,
        forward_factory=lambda xy: _Forward(xy.shape[:2]),
    )
    page._rounds.setValue(50)
    page._auto_accept.setChecked(True)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )
    try:
        page.on_start()
        assert _wait_until(app, lambda: page._table.rowCount() >= 1)
        page.on_stop()
        assert _wait_until(app, lambda: page._thread is None, timeout_s=120.0)
        assert page._start_button.isEnabled() is True
        assert page._stop_button.isEnabled() is False
        assert bench.closed is True
    finally:
        page.close()
        app.processEvents()


# -- 完成态能量利用率 vs SLM 一级衍射效率 ---------------------------------- #


def _finished_gate() -> FrameGate:
    return FrameGate(
        ok=True,
        reasons=(),
        peak=60.0,
        full_scale=255.0,
        saturation_pixels=0,
        centroid_xy=_CENTRE,
        exposure_ms=1.0,
    )


def _finished_round(index: int, score: float, fraction: float | None) -> RoundRecord:
    return RoundRecord(
        round_index=index,
        phase_id=f"p{index}",
        frame_id=index,
        exposure_ms=1.0,
        gate=_finished_gate(),
        measured_score=score,
        window_fraction=fraction,
    )


def _finished_summary(*rounds: RoundRecord) -> LoopSummary:
    scores = [r.measured_score for r in rounds if r.measured_score is not None]
    return LoopSummary(
        state=LoopState.STOPPED,
        rounds=list(rounds),
        best_score=min(scores) if scores else None,
        reason="离线完成态用例",
    )


def _probe_summary(tmp_path: Path, *, efficiency: float = 0.4) -> Path:
    """衍射效率探针 summary.json 的最小可读形态（与诊断页同源字段）。

    2026-11-26 起效率定义为 ``η = E_blaze / F0``（F0 = 平相位 0 级窗口能量），
    所以夹具必须同时给 ``lobe.energies`` 与 ``relative_efficiency``；只给
    ``lobe.ratios`` 的旧夹具不再是真实探针 schema。
    """
    flat_zero = 1000.0
    payload = {
        "probe": "diffraction_efficiency",
        "timestamp_utc": "2026-11-23T04:53:11.928665+00:00",
        "config": {"gray_depth": 993},
        "lobe": {
            "energies": {
                "zero": 500.0,
                "plus_one": 0.0,
                "minus_one": efficiency * flat_zero,
            },
            "ratios": {"zero": 1.0 - efficiency, "minus_one": efficiency},
            "orders": {"blaze_order": "minus_one"},
        },
        "relative_efficiency": {
            "baseline_zero_window_counts": flat_zero,
            "blaze_order": "minus_one",
            "blaze_energy_share": efficiency,
        },
    }
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_finished_shows_utilization_and_relative_to_slm(app, tmp_path) -> None:
    """给了参照：结果区报利用率、来源轮次、一级衍射效率与相对比值。"""
    page = _make_page()
    page._efficiency_ref_edit.setText(str(_probe_summary(tmp_path, efficiency=0.4)))
    summary = _finished_summary(
        _finished_round(0, 0.90, 0.30),
        _finished_round(1, 0.12, 0.30),
    )
    try:
        page._on_finished(summary)
        assert page._eff_utilization_value.text() == "30.0%"
        # best_score 对应第 1 轮：利用率取的就是那一轮已落账的窗口占比。
        assert page._eff_round_value.text() == "第 1 轮"
        assert page._eff_slm_value.text() == "40.0%"
        assert page._eff_relative_value.text() == "75.0%"
        # 参照出处要留在卡片上：闪耀级、灰度、采集时间都能对上那份探针结果。
        status = page._eff_status_label.text()
        assert "minus_one" in status
        assert "993" in status
        log = page._log.toPlainText()
        assert "30.0%" in log
        assert "75.0%" in log
    finally:
        page.close()
        app.processEvents()


def test_finished_without_reference_reports_utilization_only(app) -> None:
    """参照留空：只报能量利用率，不编造对比值。"""
    page = _make_page()
    try:
        page._on_finished(_finished_summary(_finished_round(0, 0.20, 0.25)))
        assert page._eff_utilization_value.text() == "25.0%"
        assert page._eff_slm_value.text() == "未提供参照"
        assert page._eff_relative_value.text() == "—"
        assert "未提供 SLM 衍射效率参照" in page._eff_status_label.text()
    finally:
        page.close()
        app.processEvents()


def test_finished_survives_unreadable_reference(app, tmp_path) -> None:
    """参照文件坏掉：不抛异常、不阻断完成流程，仍报利用率并注明原因。"""
    broken = tmp_path / "summary.json"
    broken.write_text("{ not json", encoding="utf-8")
    page = _make_page()
    page._efficiency_ref_edit.setText(str(broken))
    try:
        page._on_finished(_finished_summary(_finished_round(0, 0.20, 0.25)))
        assert page._eff_utilization_value.text() == "25.0%"
        assert page._eff_slm_value.text() == "—"
        assert page._eff_relative_value.text() == "—"
        assert "SLM 衍射效率参照读取失败" in page._eff_status_label.text()
        assert "SLM 衍射效率参照读取失败" in page._log.toPlainText()
    finally:
        page.close()
        app.processEvents()


def test_finished_reports_missing_reference_fields(app, tmp_path) -> None:
    """结构不对（缺 lobe）也算参照失败：点名缺的字段，利用率照报。"""
    payload = {"probe": "diffraction_efficiency", "config": {"gray_depth": 993}}
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    page = _make_page()
    page._efficiency_ref_edit.setText(str(path))
    try:
        page._on_finished(_finished_summary(_finished_round(0, 0.20, 0.25)))
        assert page._eff_utilization_value.text() == "25.0%"
        status = page._eff_status_label.text()
        assert "SLM 衍射效率参照读取失败" in status
        assert "lobe" in status
    finally:
        page.close()
        app.processEvents()


def test_finished_without_valid_round_says_so(app, tmp_path) -> None:
    """没有带窗口占比的轮次时明确说「未计算」，不给 0% 这种假数字。"""
    page = _make_page()
    page._efficiency_ref_edit.setText(str(_probe_summary(tmp_path)))
    try:
        page._on_finished(_finished_summary())
        assert "无有效轮次" in page._eff_utilization_value.text()
        assert page._eff_relative_value.text() == "—"
        assert "无有效轮次" in page._log.toPlainText()
    finally:
        page.close()
        app.processEvents()


def test_finished_refreshes_instead_of_stacking_previous_numbers(app, tmp_path) -> None:
    """同一页连跑两场：结果区被重写，不残留上一场的对比数字。"""
    page = _make_page()
    page._efficiency_ref_edit.setText(str(_probe_summary(tmp_path, efficiency=0.4)))
    try:
        page._on_finished(_finished_summary(_finished_round(0, 0.10, 0.50)))
        assert page._eff_relative_value.text() == "125.0%"

        page._efficiency_ref_edit.clear()
        page._on_finished(_finished_summary(_finished_round(0, 0.10, 0.20)))
        assert page._eff_utilization_value.text() == "20.0%"
        assert page._eff_relative_value.text() == "—"
        assert "125.0%" not in page._eff_relative_value.text()
    finally:
        page.close()
        app.processEvents()


def test_start_clears_the_previous_result(app) -> None:
    """换一场闭环时结果区先清空，不会在开跑期间挂着上一场的数字。"""
    page = _make_page()
    try:
        page._on_finished(_finished_summary(_finished_round(0, 0.10, 0.50)))
        assert page._eff_utilization_value.text() == "50.0%"
        page._clear_rounds()
        assert page._eff_utilization_value.text() == "—"
        assert page._eff_relative_value.text() == "—"
        assert page._eff_zero_removal_value.text() == "—"
    finally:
        page.close()
        app.processEvents()


def _disc_frame(scale: float) -> np.ndarray:
    """以光斑中心为圆心的 0 级圆盘：``scale=1`` 为平相位帧，``0.4`` 为搬走 60%。"""
    frame = np.zeros((_SENSOR, _SENSOR), dtype=np.float64)
    yy, xx = np.mgrid[0:_SENSOR, 0:_SENSOR]
    mask = (xx - _CENTRE[0]) ** 2 + (yy - _CENTRE[1]) ** 2 <= 4.0**2
    frame[mask] = 1.0 * scale
    return frame


def _summary_with_frames(*rounds: RoundRecord, flat_scale: float = 1.0,
                          best_scale: float = 0.4) -> LoopSummary:
    summary = _finished_summary(*rounds)
    summary.flat_frame = _disc_frame(flat_scale)
    summary.best_frame = _disc_frame(best_scale)
    return summary


def test_zero_order_removal_controls_exist_and_browse_uses_standard_icon(app) -> None:
    """暗帧路径 + 零级窗半径在运行参数区；浏览按钮用标准打开图标。"""
    page = _make_page()
    try:
        assert page._zero_order_dark_edit.objectName() == "closedLoopZeroOrderDark"
        assert page._zero_order_radius.minimum() == 1.0
        assert page._zero_order_radius.maximum() == 512.0
        assert page._zero_order_radius.decimals() == 1
        assert page._zero_order_radius.value() == 16.0
        assert not page._zero_order_dark_button.icon().isNull()
        assert page._eff_zero_removal_value.objectName() == "closedLoopZeroOrderRemoval"
        assert (
            page._eff_zero_removal_value.textInteractionFlags()
            & Qt.TextInteractionFlag.TextSelectableByMouse
        )
        assert "F0" in page.findChild(
            type(page._eff_zero_removal_status), "closedLoopZeroOrderRemovalNote"
        ).text()
    finally:
        page.close()
        app.processEvents()


def test_finished_without_dark_reports_removal_unavailable(app) -> None:
    """暗帧留空：占比报未计算，既有能量利用率照常显示。"""
    page = _make_page()
    try:
        page._on_finished(
            _summary_with_frames(_finished_round(0, 0.20, 0.25))
        )
        assert page._eff_utilization_value.text() == "25.0%"
        assert page._eff_zero_removal_value.text() == "未计算"
        status = page._eff_zero_removal_status.text()
        assert "未提供同曝光暗帧" in status
        assert "未计算" in status
        assert "未提供同曝光暗帧" in page._log.toPlainText()
    finally:
        page.close()
        app.processEvents()


def test_finished_with_dark_reports_zero_order_removal(app, tmp_path) -> None:
    """同曝光暗帧 + 同场两帧：按 (F0−G0)/F0 报百分比，并给出 F0/G0/R。"""
    dark_path = tmp_path / "dark.npy"
    np.save(dark_path, np.zeros((_SENSOR, _SENSOR), dtype=np.float64))
    page = _make_page()
    try:
        page._zero_order_dark_edit.setText(str(dark_path))
        page._zero_order_radius.setValue(16.0)
        page._on_finished(
            _summary_with_frames(_finished_round(0, 0.20, 0.25))
        )
        # 圆盘同形、幅度 1.0 → 0.4，圆窗（半径 16px 覆盖整个圆盘）内搬走 60%。
        assert page._eff_zero_removal_value.text() == "60.00%"
        assert page._eff_utilization_value.text() == "25.0%"
        status = page._eff_zero_removal_status.text()
        assert "F0=" in status
        assert "G0=" in status
        # R 是搬走的能量 F0−G0，不是零级圆窗半径；半径单独可见。
        expected_removed = float(
            _disc_frame(1.0).sum() - _disc_frame(0.4).sum()
        )
        assert f"R={expected_removed:.6g}" in status
        assert "R=16.0px" not in status
        assert "零级圆窗半径=16.0px" in status
        tooltip = page._eff_zero_removal_value.toolTip()
        assert "(F0−G0)/F0" in tooltip
        assert f"R={expected_removed:.6g}" in tooltip
        assert "零级圆窗半径=16.0px" in tooltip
        assert "能量利用率" in tooltip
        assert "SLM 衍射效率" in tooltip
        log = page._log.toPlainText()
        assert "搬走 0 级能量占比 60.00%" in log
        assert f"R={expected_removed:.6g}" in log
    finally:
        page.close()
        app.processEvents()


def test_zero_order_description_missing_fields_use_dash() -> None:
    """缺字段逐项显示 ``—``；R 与半径是两件事。"""
    from ao_shaping.gui.slm.closed_loop_shaping_page import ClosedLoopShapingPage

    text = ClosedLoopShapingPage._describe_zero_order_removal(
        {"removed_zero_energy": 3.5, "radius_px": 8.0, "center_x": 4.0, "center_y": 5.0}
    )
    assert "F0=—" in text
    assert "G0=—" in text
    assert "R=3.5" in text
    assert "零级圆窗半径=8.0px" in text
    assert "圆窗中心=(4.0, 5.0)" in text
    assert "R=8.0px" not in text


def test_finished_passes_dark_center_and_radius_to_core(app, tmp_path, monkeypatch) -> None:
    """页面把暗帧、当前光斑中心与零级窗半径原样交给核心，不自己算。"""
    from ao_shaping.gui.slm import closed_loop_shaping_page as page_module

    dark_path = tmp_path / "dark.npy"
    np.save(dark_path, np.zeros((_SENSOR, _SENSOR), dtype=np.float64))
    captured: dict[str, object] = {}
    real = page_module.shaping_efficiency_report

    def spy(summary, **kwargs):
        captured.update(kwargs)
        return real(summary, **kwargs)

    monkeypatch.setattr(page_module, "shaping_efficiency_report", spy)
    page = _make_page()
    try:
        page._zero_order_dark_edit.setText(str(dark_path))
        page._zero_order_radius.setValue(12.5)
        page._on_finished(_summary_with_frames(_finished_round(0, 0.20, 0.25)))
        dark = captured["zero_order_dark"]
        assert isinstance(dark, np.ndarray)
        assert dark.shape == (_SENSOR, _SENSOR)
        assert captured["zero_order_center_xy"] == (_CENTRE[0], _CENTRE[1])
        assert captured["zero_order_radius_px"] == 12.5
        assert page._eff_zero_removal_value.text() == "60.00%"
    finally:
        page.close()
        app.processEvents()


def test_finished_with_bad_dark_keeps_utilization(app, tmp_path) -> None:
    """坏暗帧：结果区与日志留原因，不崩，原能量利用率保留。"""
    bad_path = tmp_path / "dark.npy"
    bad_path.write_text("not a numpy array", encoding="utf-8")
    page = _make_page()
    try:
        page._zero_order_dark_edit.setText(str(bad_path))
        page._on_finished(
            _summary_with_frames(_finished_round(0, 0.20, 0.30))
        )
        assert page._eff_utilization_value.text() == "30.0%"
        assert page._eff_zero_removal_value.text() == "未计算"
        assert "同曝光暗帧读取失败" in page._eff_zero_removal_status.text()
        assert "同曝光暗帧读取失败" in page._log.toPlainText()
    finally:
        page.close()
        app.processEvents()


def test_bad_dark_shape_and_nan_are_rejected(app, tmp_path) -> None:
    """暗帧校验是 2D 且有限：1D 与 NaN 都只报原因，不参与计算。"""
    page = _make_page()
    try:
        flat_path = tmp_path / "flat_dark.npy"
        np.save(flat_path, np.zeros(_SENSOR, dtype=np.float64))
        page._zero_order_dark_edit.setText(str(flat_path))
        dark, error = page._read_zero_order_dark()
        assert dark is None
        assert "2D" in (error or "")

        nan_path = tmp_path / "nan_dark.npy"
        bad = np.zeros((_SENSOR, _SENSOR), dtype=np.float64)
        bad[0, 0] = np.nan
        np.save(nan_path, bad)
        page._zero_order_dark_edit.setText(str(nan_path))
        dark, error = page._read_zero_order_dark()
        assert dark is None
        assert "有限" in (error or "")

        page._zero_order_dark_edit.clear()
        assert page._read_zero_order_dark() == (None, None)
    finally:
        page.close()
        app.processEvents()
