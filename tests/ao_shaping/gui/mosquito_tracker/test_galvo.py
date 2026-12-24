"""振镜调试核心离线测试：命令格式、限位/配置校验、蛇形栅格与扫描生命周期。"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ao_shaping.gui.mosquito_tracker.galvo import (
    MAX_SCAN_POINTS,
    AxisLimit,
    GalvoConfig,
    GalvoController,
    GalvoMode,
    count_scan_points,
    default_config_path,
    format_axis_command,
    iter_scan_points,
    load_config,
    save_config,
)


class FakeTransport:
    """记录命令的假串口：可注入失败序号与延迟，绝不接触真实设备。"""

    def __init__(
        self,
        *,
        reply: str = "OK",
        fail_at: int | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.reply = reply
        self.fail_at = fail_at
        self.delay_s = delay_s
        self.calls: list[tuple[str, str, int, float]] = []
        self._count = 0
        self._lock = threading.Lock()

    def send_command(
        self,
        command: str,
        port: str,
        baudrate: int,
        timeout_s: float,
    ) -> str:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        with self._lock:
            self._count += 1
            count = self._count
            self.calls.append((command, port, baudrate, timeout_s))
        if self.fail_at is not None and count >= self.fail_at:
            raise RuntimeError("BOOM_TRANSPORT")
        return self.reply

    def commands(self) -> list[str]:
        with self._lock:
            return [call[0] for call in self.calls]


def _wait_until(predicate, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def _small_config(**overrides: object) -> GalvoConfig:
    base = GalvoConfig(
        port="COM_TEST",
        mode=GalvoMode.VOLTAGE,
        x_limit=AxisLimit(-0.1, 0.1),
        y_limit=AxisLimit(-0.1, 0.1),
        step=0.1,
        dwell_ms=1.0,
        timeout_s=0.5,
    )
    return replace(base, **overrides) if overrides else base


def _make_controller(
    tmp_path: Path,
    transport: FakeTransport,
    config: GalvoConfig | None = None,
) -> GalvoController:
    return GalvoController(
        transport=transport,
        config_path=tmp_path / "galvo.json",
        config=config if config is not None else _small_config(),
    )


# ---------------------------------------------------------------- 命令格式
@pytest.mark.parametrize(
    ("mode", "axis", "value", "expected"),
    [
        (GalvoMode.VOLTAGE, "x", 0.5, "set galvanous-X volt-0.5"),
        (GalvoMode.VOLTAGE, "y", 1.0, "set galvanous-Y volt-1"),
        (GalvoMode.VOLTAGE, "y", -0.0, "set galvanous-Y volt-0"),
        (GalvoMode.VOLTAGE, "x", -1.25, "set galvanous-X volt--1.25"),
        (GalvoMode.VOLTAGE, "x", 2.50, "set galvanous-X volt-2.5"),
        (GalvoMode.ANGLE, "x", 1.0, "set galvanous-X angle-1"),
        (GalvoMode.ANGLE, "y", -1.25, "set galvanous-Y angle--1.25"),
        (GalvoMode.ANGLE, "x", 0.0, "set galvanous-X angle-0"),
        (GalvoMode.ANGLE, "y", 0.0005, "set galvanous-Y angle-0.0005"),
    ],
)
def test_format_axis_command(
    mode: GalvoMode,
    axis: str,
    value: float,
    expected: str,
) -> None:
    assert format_axis_command(mode, axis, value) == expected


@pytest.mark.parametrize(
    ("mode", "axis", "value"),
    [
        (GalvoMode.VOLTAGE, "z", 0.1),
        (GalvoMode.VOLTAGE, "X", 0.1),
        (GalvoMode.ANGLE, "", 0.1),
        (GalvoMode.VOLTAGE, "x", float("nan")),
        (GalvoMode.VOLTAGE, "y", float("inf")),
        (GalvoMode.VOLTAGE, "x", float("-inf")),
        (GalvoMode.VOLTAGE, "x", True),
    ],
)
def test_format_axis_command_rejects_bad_inputs(
    mode: GalvoMode,
    axis: str,
    value: float,
) -> None:
    with pytest.raises(ValueError):
        format_axis_command(mode, axis, value)


def test_format_axis_command_rejects_non_mode() -> None:
    with pytest.raises(ValueError):
        format_axis_command("voltage", "x", 0.1)  # type: ignore[arg-type]


# ---------------------------------------------------------------- 配置模型
@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (1.0, 1.0),
        (2.0, 1.0),
        (float("nan"), 1.0),
        (0.0, float("inf")),
        (float("-inf"), 0.0),
        (False, 1.0),
    ],
)
def test_axis_limit_validation(minimum: float, maximum: float) -> None:
    with pytest.raises(ValueError):
        AxisLimit(minimum, maximum)


def test_default_config_and_validation() -> None:
    config = GalvoConfig()
    assert config.port == ""
    assert config.baudrate == 115200
    assert config.mode is GalvoMode.VOLTAGE
    assert (config.x_limit.minimum, config.x_limit.maximum) == (-1.0, 1.0)
    assert (config.y_limit.minimum, config.y_limit.maximum) == (-1.0, 1.0)
    assert config.step == 0.1
    assert config.dwell_ms == 100.0
    assert config.timeout_s > 0

    with pytest.raises(ValueError):
        GalvoConfig(step=0.0)
    with pytest.raises(ValueError):
        GalvoConfig(step=float("nan"))
    with pytest.raises(ValueError):
        GalvoConfig(dwell_ms=0.0)
    with pytest.raises(ValueError):
        GalvoConfig(dwell_ms=float("inf"))
    with pytest.raises(ValueError):
        GalvoConfig(timeout_s=0.0)
    with pytest.raises(ValueError):
        GalvoConfig(baudrate=0)
    with pytest.raises(ValueError):
        GalvoConfig(mode="voltage")  # type: ignore[arg-type]


def test_default_config_path_env_priority(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("MOSQUITO_TRACKER_CONFIG_DIR", str(tmp_path))
    assert default_config_path() == tmp_path / "galvo.json"

    monkeypatch.delenv("MOSQUITO_TRACKER_CONFIG_DIR", raising=False)
    assert default_config_path() == (
        Path.home() / ".config" / "ao_shaping" / "mosquito_tracker" / "galvo.json"
    )


def test_save_load_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOSQUITO_TRACKER_CONFIG_DIR", str(tmp_path))
    config = GalvoConfig(
        port="COM12",
        baudrate=57600,
        mode=GalvoMode.ANGLE,
        x_limit=AxisLimit(-2.5, 3.5),
        y_limit=AxisLimit(0.0, 4.0),
        step=0.25,
        dwell_ms=25.0,
        timeout_s=1.5,
    )
    path = save_config(config)
    assert path == tmp_path / "galvo.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["mode"] == "angle"
    assert raw["x_limit"] == {"minimum": -2.5, "maximum": 3.5}
    assert load_config() == config


def test_load_config_missing_returns_default(tmp_path: Path) -> None:
    assert load_config(tmp_path / "missing.json") == GalvoConfig()


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        json.dumps({"port": "COM1"}),
        json.dumps(
            {
                "port": "COM1",
                "baudrate": 115200,
                "mode": "bogus",
                "x_limit": {"minimum": -1, "maximum": 1},
                "y_limit": {"minimum": -1, "maximum": 1},
                "step": 0.1,
                "dwell_ms": 100,
                "timeout_s": 1,
            }
        ),
        json.dumps(
            {
                "port": "COM1",
                "baudrate": 115200,
                "mode": "voltage",
                "x_limit": {"minimum": 2, "maximum": 1},
                "y_limit": {"minimum": -1, "maximum": 1},
                "step": 0.1,
                "dwell_ms": 100,
                "timeout_s": 1,
            }
        ),
        json.dumps(
            {
                "port": "COM1",
                "baudrate": 115200,
                "mode": "voltage",
                "x_limit": {"minimum": -1, "maximum": 1},
                "y_limit": {"minimum": -1, "maximum": 1},
                "step": 0,
                "dwell_ms": 100,
                "timeout_s": 1,
            }
        ),
    ],
)
def test_load_config_corrupt_falls_back_to_default(
    tmp_path: Path,
    content: str,
) -> None:
    path = tmp_path / "galvo.json"
    path.write_text(content, encoding="utf-8")
    assert load_config(path) == GalvoConfig()


# -------------------------------------------------------------- 蛇形扫描点
def test_snake_scan_points_order_and_bounds() -> None:
    config = GalvoConfig(
        x_limit=AxisLimit(-0.2, 0.2),
        y_limit=AxisLimit(0.0, 0.25),
        step=0.15,
    )
    assert count_scan_points(config) == 12
    points = list(iter_scan_points(config))
    assert len(points) == 12
    xs, ys = zip(*points, strict=True)
    assert list(xs) == pytest.approx(
        [-0.2, -0.05, 0.1, 0.2, 0.2, 0.1, -0.05, -0.2, -0.2, -0.05, 0.1, 0.2]
    )
    assert list(ys) == pytest.approx(
        [0.0, 0.0, 0.0, 0.0, 0.15, 0.15, 0.15, 0.15, 0.25, 0.25, 0.25, 0.25]
    )
    assert all(-0.2 <= x <= 0.2 for x in xs)
    assert all(0.0 <= y <= 0.25 for y in ys)
    # 终点尽量可达：首点最小角，末点为正向末行终点
    assert points[0] == pytest.approx((-0.2, 0.0))
    assert points[-1] == pytest.approx((0.2, 0.25))


def test_snake_scan_step_larger_than_span_includes_endpoints() -> None:
    config = GalvoConfig(
        x_limit=AxisLimit(0.0, 1.0),
        y_limit=AxisLimit(-1.0, 0.0),
        step=5.0,
    )
    points = list(iter_scan_points(config))
    assert points == [
        pytest.approx((0.0, -1.0)),
        pytest.approx((1.0, -1.0)),
        pytest.approx((1.0, 0.0)),
        pytest.approx((0.0, 0.0)),
    ]


def test_scan_max_points_rejected_without_materializing(tmp_path: Path) -> None:
    config = GalvoConfig(
        port="COM_TEST",
        x_limit=AxisLimit(-100.0, 100.0),
        y_limit=AxisLimit(-100.0, 100.0),
        step=0.01,
    )
    assert count_scan_points(config) > MAX_SCAN_POINTS
    with pytest.raises(ValueError, match="上限"):
        iter_scan_points(config)

    transport = FakeTransport()
    controller = _make_controller(tmp_path, transport, config)
    with pytest.raises(ValueError, match="上限"):
        controller.start_scan()
    assert controller.status_snapshot().scanning is False
    assert transport.commands() == []


# --------------------------------------------------------- 手动单点与配置
def test_manual_set_point_and_validation(tmp_path: Path) -> None:
    transport = FakeTransport(reply="OK")
    controller = _make_controller(tmp_path, transport)

    for x, y in [
        (2.0, 0.0),
        (0.0, 2.0),
        (float("nan"), 0.0),
        (0.0, float("inf")),
        (True, 0.0),
    ]:
        with pytest.raises(ValueError):
            controller.set_point(x, y)
    assert transport.commands() == []
    assert controller.status_snapshot().current is None

    status = controller.set_point(0.05, -0.05)
    config = controller.config
    assert transport.calls == [
        (
            format_axis_command(config.mode, "x", 0.05),
            "COM_TEST",
            115200,
            0.5,
        ),
        (
            format_axis_command(config.mode, "y", -0.05),
            "COM_TEST",
            115200,
            0.5,
        ),
    ]
    assert status.current == pytest.approx((0.05, -0.05))
    assert status.last_reply == "OK"
    assert status.last_command == format_axis_command(config.mode, "y", -0.05)
    assert status.error is None
    snapshot = controller.status_snapshot()
    assert snapshot.current == pytest.approx((0.05, -0.05))
    assert snapshot.last_reply == "OK"


def test_manual_transport_failure_recorded(tmp_path: Path) -> None:
    transport = FakeTransport(fail_at=2)
    controller = _make_controller(tmp_path, transport)
    with pytest.raises(RuntimeError, match="BOOM_TRANSPORT"):
        controller.set_point(0.0, 0.0)
    status = controller.status_snapshot()
    assert status.error is not None and "BOOM_TRANSPORT" in status.error
    assert "失败" in status.message
    assert status.current is None
    assert len(transport.commands()) == 2


def test_update_and_save_writes_config(tmp_path: Path) -> None:
    transport = FakeTransport()
    controller = _make_controller(tmp_path, transport)
    new_config = replace(
        controller.config,
        port="COM78",
        mode=GalvoMode.ANGLE,
        x_limit=AxisLimit(-3.0, 3.0),
        step=0.2,
    )
    saved = controller.update_and_save(new_config)
    assert saved == new_config
    assert controller.config == new_config
    path = tmp_path / "galvo.json"
    assert path.exists()
    assert load_config(path) == new_config
    assert transport.commands() == []
    assert "保存" in controller.status_snapshot().message


# ------------------------------------------------------------ 扫描生命周期
def test_scan_completes_in_snake_order(tmp_path: Path) -> None:
    config = _small_config(dwell_ms=1.0)
    transport = FakeTransport()
    controller = _make_controller(tmp_path, transport, config)

    started = controller.start_scan()
    assert started.scanning is True
    assert _wait_until(lambda: not controller.status_snapshot().scanning)
    status = controller.status_snapshot()
    assert status.error is None
    assert "完成" in status.message
    assert status.scan_index == 9
    assert status.scan_total == 9

    expected: list[str] = []
    for x, y in iter_scan_points(config):
        expected.append(format_axis_command(config.mode, "x", x))
        expected.append(format_axis_command(config.mode, "y", y))
    assert transport.commands() == expected
    assert status.current is not None
    assert status.current == pytest.approx((0.1, 0.1))


def test_scan_stop_is_timely_and_sends_no_extra_commands(tmp_path: Path) -> None:
    config = _small_config(dwell_ms=50.0)
    transport = FakeTransport()
    controller = _make_controller(tmp_path, transport, config)

    controller.start_scan()
    assert _wait_until(lambda: len(transport.commands()) >= 2)
    started_at = time.monotonic()
    stopped = controller.stop_scan(timeout_s=1.0)
    assert time.monotonic() - started_at < 1.0
    assert stopped.scanning is False
    assert "停止" in stopped.message
    count_at_stop = len(transport.commands())
    time.sleep(0.03)
    assert len(transport.commands()) == count_at_stop


def test_scan_repeat_start_rejected(tmp_path: Path) -> None:
    config = _small_config(dwell_ms=50.0)
    transport = FakeTransport()
    controller = _make_controller(tmp_path, transport, config)

    controller.start_scan()
    try:
        assert _wait_until(lambda: len(transport.commands()) >= 1)
        with pytest.raises(RuntimeError, match="已在运行"):
            controller.start_scan()
        assert controller.status_snapshot().scanning is True
    finally:
        controller.stop_scan(timeout_s=1.0)
    assert controller.status_snapshot().scanning is False


def test_scan_exception_sets_error_and_stops(tmp_path: Path) -> None:
    config = _small_config(dwell_ms=1.0)
    transport = FakeTransport(fail_at=3)
    controller = _make_controller(tmp_path, transport, config)

    controller.start_scan()
    assert _wait_until(lambda: not controller.status_snapshot().scanning)
    status = controller.status_snapshot()
    assert status.scanning is False
    assert status.error is not None and "BOOM_TRANSPORT" in status.error
    assert "失败" in status.message
    assert len(transport.commands()) == 3


def test_update_and_save_rejected_while_scanning(tmp_path: Path) -> None:
    config = _small_config(dwell_ms=50.0)
    transport = FakeTransport()
    controller = _make_controller(tmp_path, transport, config)
    controller.start_scan()
    try:
        with pytest.raises(RuntimeError, match="扫描进行中"):
            controller.update_and_save(replace(config, step=0.2))
        assert controller.config == config
    finally:
        controller.stop_scan(timeout_s=1.0)


def test_manual_set_point_rejected_while_scanning(tmp_path: Path) -> None:
    config = _small_config(dwell_ms=50.0)
    transport = FakeTransport()
    controller = _make_controller(tmp_path, transport, config)
    controller.start_scan()
    try:
        with pytest.raises(RuntimeError, match="扫描进行中"):
            controller.set_point(0.0, 0.0)
    finally:
        controller.stop_scan(timeout_s=1.0)


def test_start_scan_blocks_on_concurrent_update_and_uses_saved_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_config = _small_config(port="COM_OLD", mode=GalvoMode.VOLTAGE)
    new_config = replace(
        old_config,
        port="COM_NEW",
        mode=GalvoMode.ANGLE,
        x_limit=AxisLimit(0.0, 0.2),
        y_limit=AxisLimit(0.0, 0.1),
        step=0.1,
        dwell_ms=1.0,
    )
    transport = FakeTransport()
    controller = _make_controller(tmp_path, transport, old_config)

    save_entered = threading.Event()
    release_save = threading.Event()

    def blocking_save(
        config: GalvoConfig,
        path: Path | str | None = None,
    ) -> Path:
        save_entered.set()
        assert release_save.wait(2.0)
        return save_config(config, path)

    monkeypatch.setattr(
        "ao_shaping.gui.mosquito_tracker.galvo.save_config",
        blocking_save,
    )

    errors: list[BaseException] = []

    def run_update() -> None:
        try:
            controller.update_and_save(new_config)
        except BaseException as exc:  # pragma: no cover - 失败时收集供断言
            errors.append(exc)

    def run_start() -> None:
        try:
            controller.start_scan()
        except BaseException as exc:  # pragma: no cover - 失败时收集供断言
            errors.append(exc)

    update_thread = threading.Thread(target=run_update, daemon=True)
    start_thread = threading.Thread(target=run_start, daemon=True)
    update_thread.start()
    start_started = False
    try:
        assert save_entered.wait(2.0)
        # update_and_save 已通过 scanning 检查并卡在写盘；此刻扫描不得越过
        # _io_lock 用旧配置启动，而应等待配置替换完成后才读取新配置。
        start_thread.start()
        start_started = True
        time.sleep(0.05)
        assert start_thread.is_alive()
        assert controller.status_snapshot().scanning is False
        release_save.set()
        update_thread.join(2.0)
        start_thread.join(2.0)
        assert not update_thread.is_alive()
        assert not start_thread.is_alive()
        assert errors == []
        assert controller.config == new_config
        assert _wait_until(lambda: not controller.status_snapshot().scanning)
        status = controller.status_snapshot()
        assert status.error is None
        assert "完成" in status.message
        expected: list[str] = []
        for x, y in iter_scan_points(new_config):
            expected.append(format_axis_command(new_config.mode, "x", x))
            expected.append(format_axis_command(new_config.mode, "y", y))
        assert transport.commands() == expected
        assert all(" angle-" in command for command in transport.commands())
    finally:
        release_save.set()
        update_thread.join(2.0)
        if start_started:
            start_thread.join(2.0)
        controller.stop_scan(timeout_s=1.0)


def test_close_stops_scan_without_extra_motion(tmp_path: Path) -> None:
    config = _small_config(dwell_ms=50.0)
    transport = FakeTransport()
    controller = _make_controller(tmp_path, transport, config)

    controller.close()
    assert transport.commands() == []

    controller.start_scan()
    assert _wait_until(lambda: len(transport.commands()) >= 2)
    controller.close()
    assert controller.status_snapshot().scanning is False
    count_at_close = len(transport.commands())
    time.sleep(0.03)
    assert len(transport.commands()) == count_at_close
    assert all("set galvanous-" in cmd for cmd in transport.commands())


def test_scan_command_sequence_uses_saved_mode(tmp_path: Path) -> None:
    config = _small_config(
        mode=GalvoMode.ANGLE,
        x_limit=AxisLimit(0.0, 0.1),
        y_limit=AxisLimit(0.0, 0.1),
        step=0.1,
        dwell_ms=1.0,
    )
    transport = FakeTransport()
    controller = _make_controller(tmp_path, transport, config)
    controller.start_scan()
    assert _wait_until(lambda: not controller.status_snapshot().scanning)
    commands = transport.commands()
    assert commands[0] == format_axis_command(GalvoMode.ANGLE, "x", 0.0)
    assert commands[1] == format_axis_command(GalvoMode.ANGLE, "y", 0.0)
    assert all(" angle-" in cmd for cmd in commands)
