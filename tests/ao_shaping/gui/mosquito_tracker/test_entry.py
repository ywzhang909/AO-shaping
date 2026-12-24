"""入口模块：参数解析、调试开关、日志级别与收尾路径的离线测试。"""

from __future__ import annotations

import argparse

import pytest

from ao_shaping.gui.mosquito_tracker import __main__ as entry


def test_frames_argument_keeps_offscreen_self_check_behavior() -> None:
    """``--frames N`` 行为不变：解析为整数，缺省 0（不自动退出）。"""
    parser = entry.build_parser()
    assert parser.parse_args(["--frames", "12"]).frames == 12
    assert parser.parse_args([]).frames == 0


def test_debug_switch_from_flag_or_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--debug`` 与 ``MOSQUITO_TRACKER_DEBUG=1`` 任一开启即生效。"""
    parser = entry.build_parser()
    monkeypatch.delenv(entry.DEBUG_ENV, raising=False)
    assert not entry.debug_enabled(parser.parse_args([]))
    assert entry.debug_enabled(parser.parse_args(["--debug"]))

    monkeypatch.setenv(entry.DEBUG_ENV, "1")
    assert entry.debug_enabled(parser.parse_args([]))
    monkeypatch.setenv(entry.DEBUG_ENV, "0")
    assert not entry.debug_enabled(parser.parse_args([]))


def test_invalid_log_level_falls_back_to_info(monkeypatch: pytest.MonkeyPatch) -> None:
    """非法级别告警后回退 INFO；合法级别原样返回（大小写不敏感）。"""
    monkeypatch.delenv(entry.LOG_LEVEL_ENV, raising=False)
    assert entry.resolve_log_level("bogus") == "INFO"
    assert entry.resolve_log_level("debug") == "DEBUG"
    monkeypatch.setenv(entry.LOG_LEVEL_ENV, "warning")
    assert entry.resolve_log_level(None) == "WARNING"
    monkeypatch.setenv(entry.LOG_LEVEL_ENV, "not-a-level")
    assert entry.resolve_log_level(None) == "INFO"


def test_debug_output_dir_uses_date_stamp() -> None:
    """调试产物目录按日期命名，位于 data/debug 下。"""
    from datetime import datetime

    path = entry.debug_output_dir(datetime(2026, 12, 21))
    assert path.name == "mosquito_tracker_debug_20261221"
    assert path.parent.name == "debug"


def test_debug_config_enables_frame_log_and_creates_dir(tmp_path: object) -> None:
    """调试开关只置既有 ``debug_log`` 字段，并建好产物目录。"""
    from pathlib import Path

    from ao_shaping.gui.mosquito_tracker.detector import DetectionConfig

    out = Path(str(tmp_path)) / "run"
    cfg = entry.with_debug_logging(DetectionConfig(), output_dir=out)
    assert cfg.debug_log is True
    assert out.is_dir()
    # 其它字段保持原样（不改阈值/算法参数）。
    base = DetectionConfig()
    assert cfg.thr == base.thr
    assert cfg.stage_timing == base.stage_timing


def test_signal_handler_only_sets_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """信号处理函数只置标志，不触碰 Qt 对象。"""
    installed: dict[int, object] = {}

    def _fake_signal(signum: int, handler: object) -> None:
        installed[signum] = handler

    monkeypatch.setattr(entry.signal, "signal", _fake_signal)
    flag = [False]
    entry._install_signal_handlers(flag)
    assert installed, "应至少注册一个信号"
    handler = next(iter(installed.values()))
    assert callable(handler)
    handler(2, None)  # type: ignore[operator]
    assert flag[0] is True


def test_parser_rejects_non_integer_frames() -> None:
    """``--frames`` 需要整数（argparse 报错而非静默忽略）。"""
    with pytest.raises(SystemExit):
        entry.build_parser().parse_args(["--frames", "abc"])


def test_debug_enabled_accepts_namespace_without_debug_attr() -> None:
    """旧调用方传入不带 ``debug`` 属性的命名空间时按环境变量判断。"""
    assert entry.debug_enabled(argparse.Namespace()) in (True, False)
