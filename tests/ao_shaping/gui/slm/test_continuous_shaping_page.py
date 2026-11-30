"""持续整形页的离屏行为测试（不打开 SLM / CCD / 激光）。

会话本体（路径规划、门禁、保持纠正）由核心模块自己的测试钉住；这里只验页面这
一层容易出错的事：

* 页面构造**不碰设备**，也不 import 核心会话模块 —— 切页只搭控件；
* 没在确认框里点「是」就**不占用设备**；参数不合法也在占用之前停下；
* 确认后整场跑在 worker 线程里，阶段 / 轮次 / 缩略图 / SLM 状态渲染到界面，
  结束时线程自己关设备，面板保留最后一帧；
* ``waypoint_blocked`` 不自动跳过：页面给 重试 / 跳过 / 中止，选完才继续；
* 暂停 / 继续 / 停止 / 关窗都只是向会话转发请求。

核心会话模块还没并入时测试也必须能跑，所以三条工厂（``session_factory`` /
``spec_factory`` / ``plan_factory``）全部由本文件注入假实现。
"""

from __future__ import annotations

import json
import os
import queue
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from ao_shaping.gui.slm.continuous_shaping_page import ContinuousShapingPage

_THUMBNAIL = np.zeros((32, 40), dtype=np.uint8)  # 整帧缩略图：纵横比与 1280×1024 一致
_THUMBNAIL[8:16, 6:30] = 200

#: 离屏默认检查点（页面只读 ``grid_size``；``ramp_matrix`` 让前置校验也满足）。
_CHECKPOINT_PATH: str | None = None


def _default_checkpoint() -> str:
    """写一份最小 ``frozen_parameters.json`` 并返回路径（整模块复用一份）。"""
    global _CHECKPOINT_PATH
    if _CHECKPOINT_PATH is None:
        directory = Path(tempfile.mkdtemp(prefix="continuous_shaping_page_ckpt_"))
        path = directory / "frozen_parameters.json"
        path.write_text(
            json.dumps(
                {"grid_size": 128, "ramp_matrix": [[0.0, 0.0], [0.0, 0.0]]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        _CHECKPOINT_PATH = str(path)
    return _CHECKPOINT_PATH


def _write_checkpoint(directory: Path, grid_size: int) -> Path:
    """在 ``directory`` 下写一份指定 ``grid_size`` 的检查点，返回文件路径。"""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "frozen_parameters.json"
    path.write_text(
        json.dumps(
            {"grid_size": grid_size, "ramp_matrix": [[0.0, 0.0], [0.0, 0.0]]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture(scope="module")
def app() -> QApplication:
    """离屏 QApplication（一个进程只能有一个）。"""
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def _wait_until(app: QApplication, predicate, *, timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


# --------------------------------------------------------------------------- #
# 假核心：只实现契约第 3 节里页面真正用到的那几个签名
# --------------------------------------------------------------------------- #


class _Spec:
    """``RectangleSpec`` 的最小替身：``validate`` + 四个字段 + ``as_dict``。"""

    def __init__(
        self, centre_x: float, centre_y: float, half_width: float, half_height: float
    ) -> None:
        self.centre_x = float(centre_x)
        self.centre_y = float(centre_y)
        self.half_width = float(half_width)
        self.half_height = float(half_height)

    def validate(self) -> None:
        if self.half_width <= 0.0 or self.half_height <= 0.0:
            raise ValueError("半宽与半高必须为正")

    def as_dict(self) -> dict[str, float]:
        return {
            "centre_x": self.centre_x,
            "centre_y": self.centre_y,
            "half_width": self.half_width,
            "half_height": self.half_height,
        }


class _Plan:
    """``TrajectoryPlan`` 的最小替身：页面只用 ``waypoints`` 的长度与序号。"""

    def __init__(self, waypoints: list[_Spec]) -> None:
        self.waypoints = tuple(waypoints)


class _Event:
    def __init__(self, kind: str, payload: object) -> None:
        self.kind = kind
        self.payload = payload


class _Summary:
    def __init__(
        self,
        state: str = "finished",
        reason: str = "",
        session_dir: str = "mem://session",
        waypoints: int = 4,
        hold_samples: int = 0,
    ) -> None:
        self.state = state
        self.reason = reason
        self.session_dir = session_dir
        self.waypoints = tuple(range(waypoints))
        self.hold_samples = hold_samples


class _ScriptedSession:
    """按剧本发事件，然后在 ``run()`` 返回时给出终态摘要。

    每条 ``step`` 是一个 ``callable(session)``；需要等操作员决定时用
    :meth:`wait_request`——它只从队列里取请求名，超时返回 None，绝不永久卡住
    测试线程。
    """

    def __init__(self, summary: _Summary | None = None) -> None:
        self.on_event = None
        self.summary = summary or _Summary()
        self.requests: list[str] = []
        self.closed = False
        self._requests: queue.Queue[str] = queue.Queue()

    # -- 从核心侧发事件 --------------------------------------------------- #
    def emit(self, kind: str, payload: object) -> None:
        if self.on_event is not None:
            self.on_event(_Event(kind, payload))

    def wait_request(self, timeout: float = 15.0) -> str | None:
        try:
            return self._requests.get(timeout=timeout)
        except queue.Empty:
            return None

    # -- 会话接口 --------------------------------------------------------- #
    def run(self) -> _Summary:
        for step in self.steps:  # type: ignore[attr-defined]
            step(self)
        return self.summary

    def close(self) -> None:
        self.closed = True

    def _note(self, name: str) -> None:
        self.requests.append(name)
        self._requests.put(name)

    def request_pause(self) -> None:
        self._note("pause")

    def request_resume(self) -> None:
        self._note("resume")

    def request_stop(self) -> None:
        self._note("stop")

    def request_retry(self) -> None:
        self._note("retry")

    def request_skip(self) -> None:
        self._note("skip")

    def request_abort(self) -> None:
        self._note("abort")

    def request_accept(self) -> None:
        self._note("accept")

    def request_reject(self) -> None:
        self._note("reject")


class _IdleSession:
    """什么都不做的会话：一直停在原地等 ``request_stop``，用来测控件状态。"""

    def __init__(self) -> None:
        self.on_event = None
        self.requests: list[str] = []
        self.closed = False
        self._stop = threading.Event()
        self._ready = threading.Event()

    def emit(self, kind: str, payload: object) -> None:
        if self.on_event is not None:
            self.on_event(_Event(kind, payload))

    def run(self) -> _Summary:
        self.emit("session_started", {"session_dir": "mem://idle"})
        self._ready.set()
        while not self._stop.wait(0.02):
            pass
        return _Summary(state="stopped", reason="操作员停止")

    def close(self) -> None:
        self.closed = True

    def request_pause(self) -> None:
        self.requests.append("pause")

    def request_resume(self) -> None:
        self.requests.append("resume")

    def request_stop(self) -> None:
        self.requests.append("stop")
        self._stop.set()

    def request_retry(self) -> None:
        self.requests.append("retry")

    def request_skip(self) -> None:
        self.requests.append("skip")

    def request_abort(self) -> None:
        self.requests.append("abort")


def _make_page(
    session_factory=None,
    *,
    plan_factory=None,
    waypoints: int = 4,
    checkpoint: str | None = None,
) -> ContinuousShapingPage:
    """注入三条工厂，页面因此永远不会 import 真实核心或驱动。

    检查点默认填一份临时写出的最小 ``frozen_parameters.json``：页 4 的启动
    前置校验要求它存在且可解析。
    """
    if plan_factory is None:

        def plan_factory(start, final, *, max_step_px, steps):
            return _Plan([_Spec(500.0, 500.0, 12.0, 9.0) for _ in range(waypoints)])

    page = ContinuousShapingPage(
        session_factory=session_factory,
        spec_factory=_Spec,
        plan_factory=plan_factory,
    )
    page._checkpoint_edit.setText(_default_checkpoint() if checkpoint is None else checkpoint)
    return page


def _install(steps, *, summary: _Summary | None = None):
    """把剧本接进页面，并记录 worker 线程里构造出来的会话与 job。"""
    holder: dict[str, object] = {}

    def factory(job):
        session = _ScriptedSession(summary)
        session.steps = list(steps)
        session.on_event = job["on_event"]
        holder["session"] = session
        holder["job"] = dict(job)
        return session

    return factory, holder


def _confirm(monkeypatch) -> list[str]:
    """确认框一律点「是」，警告框收进列表。

    警告框也一起替换掉：页面在参数不合理时会弹模态框，一个没料到的模态框就会
    把离屏测试卡死在这里，而不是给出一个能读的断言失败。
    """
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(str(a[2])))
    return warnings


def _finish(app: QApplication, page: ContinuousShapingPage) -> None:
    assert _wait_until(app, lambda: page._thread is None, timeout_s=30.0)
    app.processEvents()


# --------------------------------------------------------------------------- #
# 构造与参数校验
# --------------------------------------------------------------------------- #


def test_page_construction_touches_no_devices(app) -> None:
    """构造只搭控件：工厂一次都不该被调用，也没有起线程。"""
    calls: list[str] = []

    def factory(job):
        calls.append("session")
        raise AssertionError("构造页面时不该构造会话")

    page = _make_page(factory)
    try:
        assert calls == []
        assert page._thread is None
        assert page._table.rowCount() == 0
        assert page._start_button.isEnabled()
        assert not page._stop_button.isEnabled()
        assert page._blocked_frame.isHidden()
        assert "尚未打开任何设备" in page._log.toPlainText()
    finally:
        page.close()
        app.processEvents()


def test_page_defaults_ship_the_contract_softening_and_cv_floor(app) -> None:
    """控件默认值必须是契约值：边缘软化 1 px、``cv_field`` 下限 0.05。"""
    page = _make_page()
    try:
        assert page._soften_edge.value() == pytest.approx(1.0)
        assert page._min_cv_field.value() == pytest.approx(0.05)
        assert page._min_cv_field in page._input_widgets
    finally:
        page.close()
        app.processEvents()


def test_start_without_confirmation_does_not_open_devices(app, monkeypatch) -> None:
    """确认框点「否」= 什么都不做：不建会话、不起线程。"""
    factory, holder = _install([])
    page = _make_page(factory)
    _confirm(monkeypatch)  # 先把警告框接管掉，再让确认框点「否」
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No
    )
    try:
        page.on_start()
        assert holder == {}
        assert page._thread is None
        assert "未确认，未占用设备" in page._log.toPlainText()
    finally:
        page.close()
        app.processEvents()


def test_span_too_small_is_rejected_before_devices(app, monkeypatch) -> None:
    """分析窗口盖不住矩形边缘时先停下：把 span 调到够用，不占用设备。"""
    warnings = _confirm(monkeypatch)
    factory, holder = _install([])
    page = _make_page(factory)
    # 显式设宽，不依赖页面默认几何：最终矩形半宽 22 px，10 px 的窗口必然切开它。
    page._final_hw.setValue(22.0)
    page._span.setValue(10)
    try:
        page.on_start()
        assert holder == {}
        assert page._thread is None
        assert warnings and "覆盖不到矩形边缘" in warnings[0]
        assert page._span.value() == 23  # ceil(22) + 1
        assert "未占用设备" in page._log.toPlainText()
    finally:
        page.close()
        app.processEvents()


# --------------------------------------------------------------------------- #
# 检查点：网格对齐与启动前置校验
# --------------------------------------------------------------------------- #


def test_checkpoint_grid_size_aligns_start_phase(app, monkeypatch, tmp_path) -> None:
    """起始相位按检查点的 ``grid_size`` 对齐，用户 spin 值只记为 ``grid_size_cli``。"""
    _confirm(monkeypatch)
    checkpoint = _write_checkpoint(tmp_path / "ckpt", grid_size=96)
    factory, holder = _install([])
    page = _make_page(factory, checkpoint=str(checkpoint))
    page._grid_size.setValue(64)  # 用户值故意与检查点不同
    try:
        page.on_start()
        assert _wait_until(app, lambda: "job" in holder, timeout_s=20.0)
        job = holder["job"]
        assert job["checkpoint"] == str(checkpoint)
        assert job["grid_size"] == 96
        assert job["config"]["grid_size"] == 96
        assert job["config"]["grid_size_cli"] == 64
        assert job["start_phase"].shape == (96, 96)
        _finish(app, page)
        assert page._thread is None
    finally:
        page.close()
        app.processEvents()


def test_checkpoint_directory_resolves_to_frozen_parameters(
    app, monkeypatch, tmp_path
) -> None:
    """填检查点目录与填文件等价；job 记的是解析后的文件路径。"""
    _confirm(monkeypatch)
    directory = tmp_path / "ckpt_dir"
    _write_checkpoint(directory, grid_size=112)
    factory, holder = _install([])
    page = _make_page(factory, checkpoint=str(directory))
    try:
        page.on_start()
        assert _wait_until(app, lambda: "job" in holder, timeout_s=20.0)
        job = holder["job"]
        assert job["checkpoint"] == str(directory / "frozen_parameters.json")
        assert job["grid_size"] == 112
        assert job["start_phase"].shape == (112, 112)
        _finish(app, page)
    finally:
        page.close()
        app.processEvents()


@pytest.mark.parametrize("case", ["empty", "missing", "unparsable", "no_grid"])
def test_checkpoint_problems_block_start_before_devices(
    app, monkeypatch, tmp_path, case: str
) -> None:
    """检查点为空/不存在/不可解析/缺 grid_size：占用设备之前就报中文错误。"""
    warnings = _confirm(monkeypatch)
    factory, holder = _install([])
    if case == "empty":
        checkpoint = ""
        expected = "检查点未填写"
    elif case == "missing":
        checkpoint = str(tmp_path / "nope" / "frozen_parameters.json")
        expected = "检查点不存在"
    elif case == "unparsable":
        path = tmp_path / "frozen_parameters.json"
        path.write_text("{not json", encoding="utf-8")
        checkpoint = str(path)
        expected = "检查点无法解析"
    else:
        path = tmp_path / "frozen_parameters.json"
        path.write_text(json.dumps({"ramp_matrix": [[0.0]]}), encoding="utf-8")
        checkpoint = str(path)
        expected = "检查点缺少字段 grid_size"

    page = _make_page(factory, checkpoint=checkpoint)
    try:
        page.on_start()
        assert holder == {}
        assert page._thread is None
        assert warnings and expected in warnings[0]
        log = page._log.toPlainText()
        assert expected in log
        assert "未占用设备" in log
    finally:
        page.close()
        app.processEvents()


# --------------------------------------------------------------------------- #
# 整场渲染
# --------------------------------------------------------------------------- #


def test_confirmed_run_renders_stages_rounds_frame_and_slm_state(
    app, monkeypatch
) -> None:
    """确认后：阶段/路径点标签、轮次表、缩略图、SLM 状态、保持采样都到位。"""
    _confirm(monkeypatch)
    rect = {"centre_x": 500.0, "centre_y": 500.0, "half_width": 12.0, "half_height": 9.0}
    steps = [
        lambda s: s.emit("session_started", {"session_dir": "mem://session"}),
        lambda s: s.emit("log", {"message": "设备已就绪", "bench": {"camera": "mock"}}),
        lambda s: s.emit(
            "stage", {"stage": "transition", "waypoint_index": 1, "waypoint_total": 4}
        ),
        lambda s: s.emit(
            "waypoint_started",
            {"index": 1, "stage": "transition", "spec": rect},
        ),
        lambda s: s.emit(
            "round",
            {
                "stage": "transition",
                "waypoint_index": 1,
                "round_index": 0,
                "metrics": {"relative_l2": 0.42, "correlation": 0.95},
                "gate_ok": True,
                "gate_text": "通过",
                "decision": "accept",
            },
        ),
        lambda s: s.emit(
            "frame",
            {
                "stage": "transition",
                "waypoint_index": 1,
                "round_index": 0,
                "metrics": {
                    "relative_l2": 0.42,
                    "correlation": 0.95,
                    "centroid_x": 503.0,
                    "centroid_y": 497.5,
                },
                "gate_ok": True,
                "gate_text": "通过",
                "exposure_ms": 20.0,
                "thumbnail": _THUMBNAIL,
            },
        ),
        lambda s: s.emit(
            "slm_state",
            {
                "tag": "session_start",
                "utc": "2026-11-28T10:00:00Z",
                "status": "ok",
                "temperature_c": [25.0, 26.5],
                "error": None,
            },
        ),
        lambda s: s.emit(
            "waypoint_accepted",
            {
                "index": 1,
                "stage": "transition",
                "rounds": 1,
                "metrics": {"relative_l2": 0.42, "correlation": 0.95},
            },
        ),
        lambda s: s.emit(
            "hold_sample",
            {
                "stage": "hold",
                "index": 1,
                "metrics": {"relative_l2": 0.30, "correlation": 0.97},
                "gate_ok": True,
                "gate_text": "通过",
                "reference_relative_l2": 0.22,
                "degradation": 0.08,
                "correcting": True,
                "thumbnail": _THUMBNAIL,
            },
        ),
        lambda s: s.emit(
            "hold_correcting",
            {"index": 1, "correction": 1, "degradation": 0.08, "rounds": 3},
        ),
    ]
    factory, holder = _install(steps, summary=_Summary(hold_samples=1))
    page = _make_page(factory)
    try:
        page.on_start()
        assert _wait_until(app, lambda: "job" in holder, timeout_s=20.0)
        job = holder["job"]
        assert job["candidate_policy"] == "auto"
        assert job["start_phase"].shape == (128, 128)
        assert job["policy"]["dwell_s"] == pytest.approx(0.2)
        assert job["policy"]["soften_edge_px"] == pytest.approx(1.0)
        assert job["policy"]["min_cv_field"] == pytest.approx(0.05)
        assert job["config"]["soften_edge_px"] == pytest.approx(1.0)
        assert "continuous_shaping_" in str(job["session_dir"])

        _finish(app, page)
        text = page._log.toPlainText()
        assert "设备已就绪" in text  # log 事件的 message 字段，不是整份载荷
        assert "进入阶段：过渡" in text
        assert "路径点 1 开始" in text
        assert "达标接受" in text and "轮次 1" in text

        assert page._table.rowCount() == 1
        row = [page._table.item(0, c).text() for c in range(7)]
        assert row[0] == "过渡"
        assert row[1] == "1"
        assert row[2] == "0"
        assert row[3] == "0.4200"
        assert row[4] == "0.9500"
        assert row[5] == "通过"

        # 缩略图是整帧：轮廓按「CCD 帧尺寸」映射，而不是按分析窗口。
        assert page._preview._pixmap is not None
        assert page._preview._window == (0.0, 0.0, 1280.0, 1024.0)
        assert page._preview._target is not None
        # 「最近一帧」始终描述最新到的那帧：这场会话最后一帧是保持采样，
        # 轮次帧的门禁结论落在轮次表 row[5]（上面已断言"通过"）。
        assert "保持采样 #1" in page._frame_hint.text()
        assert "0.3000" in page._frame_hint.text()
        # 纵横比与设定一致时不该冒出「帧尺寸可能填错」的提示。
        assert "请核对「CCD 帧尺寸」" not in text

        # 核心自报的路径点总数（4）覆盖页面本地估算，进度条按它分段。
        assert page._progress.maximum() == 3

        assert "状态：已完成" in page._state_label.text()
        assert "25.0 / 26.5 °C" in page._temp_label.text()
        assert "保持采样：1" in page._hold_label.text()
        assert "相对基准 +0.0800" in text
        assert "保持纠正：relative_l2 相对基准恶化 0.0800" in text
        assert len(page._trend._points) >= 2

        # 实测中心进了「以当前实测中心为参考」的缓存，点击即可回填初始矩形中心。
        page.on_use_measured_centre()
        assert page._start_x.value() == pytest.approx(503.0)
        assert page._start_y.value() == pytest.approx(497.5)
    finally:
        page.close()
        app.processEvents()


def test_gate_failure_row_is_marked_red(app, monkeypatch) -> None:
    """帧门禁未通过的轮次整行标红，并在「帧门禁」列写明。"""
    _confirm(monkeypatch)
    steps = [
        lambda s: s.emit(
            "round",
            {
                "stage": "transition",
                "waypoint_index": 2,
                "round_index": 1,
                "metrics": {"relative_l2": 1.4, "correlation": 0.2},
                "gate_ok": False,
                "gate_text": "饱和",
                "decision": "gate_fail",
            },
        )
    ]
    factory, _ = _install(steps)
    page = _make_page(factory)
    try:
        page.on_start()
        _finish(app, page)
        assert page._table.rowCount() == 1
        assert page._table.item(0, 5).text() == "饱和"
        assert page._table.item(0, 6).text() == "gate_fail"
        assert page._table.item(0, 3).foreground().color().name() == "#e0575a"
    finally:
        page.close()
        app.processEvents()


# --------------------------------------------------------------------------- #
# 阻塞决策
# --------------------------------------------------------------------------- #


def test_blocked_waypoint_waits_for_operator_and_retry_resumes(app, monkeypatch) -> None:
    """``waypoint_blocked`` 只给三个分支并停住，不会自动跳过。"""
    _confirm(monkeypatch)
    steps = [
        lambda s: s.emit("waypoint_blocked", {"index": 3, "reason": "轮次用尽"}),
        lambda s: (
            s.emit("waypoint_accepted", {"index": 3})
            if s.wait_request(timeout=15.0) == "retry"
            else None
        ),
        lambda s: s.emit(
            "hold_sample", {"metrics": {"relative_l2": 0.1, "correlation": 0.99}}
        ),
    ]
    factory, holder = _install(steps)
    page = _make_page(factory)
    try:
        page.on_start()
        assert _wait_until(app, lambda: page._blocked, timeout_s=20.0)
        assert not page._blocked_frame.isHidden()
        assert "路径点 3 未达标" in page._blocked_label.text()
        for button in (page._retry_button, page._skip_button, page._abort_button):
            assert button.isEnabled()
        assert not page._pause_button.isEnabled()
        # 停在这里时线程还在跑，没有被自动跳过。
        assert page._thread is not None and page._thread.isRunning()

        page.on_retry()
        _finish(app, page)
        session = holder["session"]
        assert session.requests == ["retry"]
        assert page._blocked is False
        assert page._blocked_frame.isHidden()
        assert "达标接受" in page._log.toPlainText()
        assert "保持采样：1" in page._hold_label.text()
    finally:
        page.close()
        app.processEvents()


def test_skip_is_forwarded_and_logged_as_unmet(app, monkeypatch) -> None:
    """跳过同样只转发请求，由核心把「记为未达标」写进会话记录。"""
    _confirm(monkeypatch)
    steps = [
        lambda s: s.emit("waypoint_blocked", {"index": 1, "reason": "未达标"}),
        lambda s: (
            s.emit("waypoint_skipped", {"index": 1})
            if s.wait_request(timeout=15.0) == "skip"
            else None
        ),
    ]
    factory, holder = _install(steps)
    page = _make_page(factory)
    try:
        page.on_start()
        assert _wait_until(app, lambda: page._blocked, timeout_s=20.0)
        page.on_skip()
        _finish(app, page)
        assert holder["session"].requests == ["skip"]
        assert "已跳过（记为未达标）" in page._log.toPlainText()
    finally:
        page.close()
        app.processEvents()


def test_candidate_awaiting_decision_gets_accept_buttons(app, monkeypatch) -> None:
    """``candidate_policy="confirm"``：核心停在 ``awaiting_decision``，页面必须给决定。"""
    _confirm(monkeypatch)
    steps = [
        lambda s: s.emit(
            "log",
            {
                "message": "闭环状态 awaiting_decision：第 0 轮候选待确认",
                "loop_state": "awaiting_decision",
            },
        ),
        lambda s: (
            s.emit(
                "round",
                {
                    "stage": "transition",
                    "waypoint_index": 1,
                    "round_index": 0,
                    "metrics": {"relative_l2": 0.40, "correlation": 0.95},
                    "gate_ok": True,
                    "gate_text": "通过",
                    "decision": "accept",
                },
            )
            if s.wait_request(timeout=15.0) == "accept"
            else None
        ),
    ]
    factory, holder = _install(steps)
    page = _make_page(factory)
    try:
        page.on_start()
        assert _wait_until(
            app, lambda: not page._candidate_frame.isHidden(), timeout_s=20.0
        )
        assert "候选待确认" in page._candidate_label.text()
        assert page._accept_button.isEnabled() and page._reject_button.isEnabled()

        page.on_accept_candidate()
        assert page._candidate_frame.isHidden()
        _finish(app, page)
        assert holder["session"].requests == ["accept"]
        assert page._table.rowCount() == 1
        # 会话结束后决定卡不再回弹。
        assert page._candidate_frame.isHidden()
    finally:
        page.close()
        app.processEvents()


# --------------------------------------------------------------------------- #
# 暂停 / 继续 / 停止 / 关窗
# --------------------------------------------------------------------------- #

def _start_idle(app, monkeypatch):
    holder: dict[str, object] = {}

    def factory(job):
        session = _IdleSession()
        session.on_event = job["on_event"]
        holder["session"] = session
        return session

    _confirm(monkeypatch)
    page = _make_page(factory)
    page.on_start()
    assert _wait_until(app, lambda: "session" in holder, timeout_s=20.0)
    assert _wait_until(app, lambda: page._current_session() is not None, timeout_s=20.0)
    return page, holder


def test_pause_resume_and_stop_are_forwarded(app, monkeypatch) -> None:
    page, holder = _start_idle(app, monkeypatch)
    session = holder["session"]
    try:
        assert page._start_button.isEnabled() is False
        assert page._stop_button.isEnabled() is True
        for widget in page._input_widgets:
            assert widget.isEnabled() is False

        page.on_pause_resume()
        assert session.requests == ["pause"]
        assert page._pause_button.text() == "继续"

        page.on_pause_resume()
        assert session.requests == ["pause", "resume"]
        assert page._pause_button.text() == "暂停"

        page.on_stop()
        assert session.requests[-1] == "stop"
        assert "状态：停止中" in page._state_label.text()
        assert page._pause_button.isEnabled() is False
        _finish(app, page)
        assert session.closed is True
        assert "状态：已停止" in page._state_label.text()
    finally:
        page.close()
        app.processEvents()


def test_close_window_stops_session_and_keeps_last_frame(app, monkeypatch) -> None:
    page, holder = _start_idle(app, monkeypatch)
    session = holder["session"]
    page.show()
    app.processEvents()
    page.close()
    assert session.requests[-1] == "stop"
    assert _wait_until(app, lambda: session.closed, timeout_s=30.0)
    app.processEvents()
    assert page._thread is None
    assert "关闭时请求停止失败" not in page._log.toPlainText()
