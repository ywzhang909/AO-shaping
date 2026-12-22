"""入口：``python -m ao_shaping.gui.mosquito_tracker``。

参数（均可选）：

- ``--debug``：调试总开关（等价于环境变量 ``MOSQUITO_TRACKER_DEBUG=1``，任一开启即生效）：
  日志级别至少 ``DEBUG``、打开逐帧诊断日志、并把调试产物写到
  ``data/debug/mosquito_tracker_debug_<YYYYMMDD>``。
- ``--frames N``：仅供离屏自检：采集 N 帧后自动退出（需配合 ``QT_QPA_PLATFORM=offscreen``）。

环境变量（均可选）：

- ``MOSQUITO_TRACKER_SOURCE``：``daheng`` / ``usb`` / ``rtsp`` / ``miicam`` / ``sim``。
   设置后启动即连接该来源；不设置时界面停在「未连接」，不碰任何相机。
- ``MOSQUITO_TRACKER_TARGET``：设备索引（整数）、RTSP 流地址，或 ``sim`` 时的**本地视频文件路径**。
- ``MOSQUITO_TRACKER_SIM_GAIN``：``sim`` 时的整幅亮度增益倍率（缺省 1.0；>1 变亮并可过曝）。
- ``MOSQUITO_TRACKER_BG_FRAMES``：冻结背景预卷帧数（默认 360，最少 20）。
- ``MOSQUITO_TRACKER_LOG_LEVEL``：日志级别（缺省 ``INFO``；非法值告警后回退 ``INFO``）。
- ``MOSQUITO_TRACKER_DEBUG``：置 ``1`` 开启调试总开关（同 ``--debug``）。

退出：窗口关闭与 ``Ctrl+C``（``SIGINT`` / ``SIGTERM``）走同一条收尾路径，采集线程与相机
一定在进程退出前释放；收尾任一环节失败只记日志，继续释放后面的环节。
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from loguru import logger
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from ao_shaping.gui.mosquito_tracker.detector import DetectionConfig, with_bg_frames
from ao_shaping.gui.mosquito_tracker.sources import (
    CameraSourceSpec,
    SIM_BASE_EXPOSURE_MS,
    _daheng_available_ids,
    normalize_daheng_target,
)
from ao_shaping.gui.mosquito_tracker.ui import MosquitoMonitorWindow
from ao_shaping.gui.mosquito_tracker.worker import TrackerWorker
from ao_shaping.gui.dual_spot_fsm.theme import apply_theme

#: 日志级别环境变量（默认 ``INFO``；非法值告警后回退）。
LOG_LEVEL_ENV = "MOSQUITO_TRACKER_LOG_LEVEL"
_LOG_DEFAULT_LEVEL = "INFO"
_LOG_KNOWN_LEVELS = ("TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL")
#: 调试总开关的环境变量（置 ``1`` 与 ``--debug`` 等价）。
DEBUG_ENV = "MOSQUITO_TRACKER_DEBUG"
#: 调试产物的根目录（相对仓库根，仓库根由本文件推断）。
_DEBUG_OUTPUT_ROOT = Path(__file__).resolve().parents[4] / "data" / "debug"
#: 信号轮询周期：信号处理函数只置标志，这里在 Qt 主循环里执行 ``app.quit()``。
_SIGNAL_POLL_MS = 100


def resolve_log_level(level: str | None = None) -> str:
    """解析日志级别：显式值优先，其次环境变量，非法值告警后回退 ``INFO``。"""
    raw = level if level is not None else os.environ.get(LOG_LEVEL_ENV, _LOG_DEFAULT_LEVEL)
    candidate = str(raw).strip().upper()
    if candidate in _LOG_KNOWN_LEVELS:
        return candidate
    logger.warning("非法 {}={!r}，回退 {}", LOG_LEVEL_ENV, raw, _LOG_DEFAULT_LEVEL)
    return _LOG_DEFAULT_LEVEL


def configure_logging(level: str) -> str:
    """重建 stderr sink（仅入口调用），返回最终生效的级别。"""
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        backtrace=True,
        diagnose=False,
        enqueue=False,
    )
    return level


def _env_flag(name: str) -> bool:
    """环境变量按常见「真值」写法解析（空串/0/false/off 之外都算开启）。"""
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ao_shaping.gui.mosquito_tracker",
        description="蚊虫识别监视界面。",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=f"调试总开关（等价于 {DEBUG_ENV}=1）：日志 DEBUG、逐帧诊断、写调试产物",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=0,
        metavar="N",
        help="离屏自检：采集 N 帧后自动退出（需 QT_QPA_PLATFORM=offscreen）",
    )
    return parser


def debug_enabled(args: argparse.Namespace) -> bool:
    """调试总开关：``--debug`` 与环境变量任一开启即生效。"""
    return bool(getattr(args, "debug", False)) or _env_flag(DEBUG_ENV)


def debug_output_dir(now: datetime | None = None) -> Path:
    """当次调试产物目录（``data/debug/mosquito_tracker_debug_<YYYYMMDD>``）。"""
    stamp = (now or datetime.now()).strftime("%Y%m%d")
    return _DEBUG_OUTPUT_ROOT / f"mosquito_tracker_debug_{stamp}"


def _install_excepthooks() -> None:
    """未捕获异常统一走 loguru（替代逃逸到 stderr 的默认 traceback）。"""

    def _hook(
        exc_type: type[BaseException],
        exc: BaseException,
        tb: object,
    ) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            return
        logger.opt(exception=(exc_type, exc, tb)).error("未捕获异常")

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        logger.opt(exception=(args.exc_type, args.exc_value, args.exc_traceback)).error(
            "线程未捕获异常（{}）", getattr(args.thread, "name", "?")
        )

    sys.excepthook = _hook
    threading.excepthook = _thread_hook


def _install_signal_handlers(quit_flag: list[bool]) -> None:
    """``SIGINT``/``SIGTERM`` 只置标志；轮询定时器在主线程里真正 ``app.quit()``。

    信号处理函数可能在任何线程/任意时刻被调用，触碰 Qt 对象不安全；
    因此这里只做一次布尔赋值，Qt 调用留给主循环的定时器。
    """

    def _handler(signum: int, _frame: object) -> None:
        logger.info("收到信号 {}，准备退出", signum)
        quit_flag[0] = True

    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):  # policy: 非主线程/不支持的平台无法装信号，照常退出
            logger.debug("无法注册 {} 处理函数（当前环境不支持）", name)


def _run(
    app: QApplication,
    window: MosquitoMonitorWindow,
    worker: TrackerWorker,
    args: argparse.Namespace,
    *,
    debug: bool,
) -> int:
    """建界面、连接来源、跑主循环；``finally`` 保证资源一定释放。"""
    close_once: Callable[[], None] = window.shutdown_resources
    app.aboutToQuit.connect(close_once)

    timer = QTimer()
    signal_quit = [False]
    signal_timer = QTimer()
    signal_timer.setInterval(_SIGNAL_POLL_MS)

    def _quit_if_signalled() -> None:
        if signal_quit[0]:
            app.quit()

    signal_timer.timeout.connect(_quit_if_signalled)
    _install_signal_handlers(signal_quit)
    signal_timer.start()

    try:
        window.show()

        kind = os.environ.get("MOSQUITO_TRACKER_SOURCE", "").strip()
        target = os.environ.get("MOSQUITO_TRACKER_TARGET", "").strip()
        if kind == "sim":
            # 仿真来源：TARGET 是本地视频路径，增益由 SIM_GAIN 给（缺省 1.0）。
            try:
                gain = float(os.environ.get("MOSQUITO_TRACKER_SIM_GAIN", "1.0"))
                if not (gain > 0.0):
                    gain = 1.0
            except ValueError:
                logger.warning("MOSQUITO_TRACKER_SIM_GAIN 不是数字，按 1.0 处理")
                gain = 1.0
            window.set_sim_gain(gain)
            worker.set_exposure_ms(gain * SIM_BASE_EXPOSURE_MS)

        if kind:
            if kind == "daheng":
                # 环境变量 / 保存配置里的 daheng:<id> 必须对齐驱动 0 基索引；
                # 旧的 SDK 1 基编号（单相机时的 daheng:1）在此归一化，避免打开即失败。
                try:
                    target = normalize_daheng_target(target, _daheng_available_ids())
                except ValueError as exc:
                    logger.warning("大恒目标索引无效，按原值交给驱动报错: {}", exc)
            worker.connect(CameraSourceSpec(kind=kind, target=target))

        frames = max(0, int(args.frames or 0))
        if frames:
            delivered = {"count": 0}

            def _stop_when_enough() -> None:
                item = worker.latest()
                if item is not None and item.sequence != delivered["count"]:
                    delivered["count"] = item.sequence
                    if item.sequence >= frames:
                        logger.info("已采集 {} 帧，自动退出", item.sequence)
                        app.quit()

            timer.setInterval(100)
            timer.timeout.connect(_stop_when_enough)
            timer.start()

        if debug:
            logger.info("调试总开关已开启：产物目录 {}", debug_output_dir())

        exit_code = app.exec()
        timer.stop()
        signal_timer.stop()
        return int(exit_code)
    finally:
        # 三层收尾之一：无论主循环如何结束，界面资源与采集线程都在这里释放。
        # shutdown_resources 幂等，且 app.aboutToQuit 可能已经调用过。
        timer.stop()
        signal_timer.stop()
        close_once()
        if debug:
            logger.info("已退出，调试产物目录 {}", debug_output_dir())


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    debug = debug_enabled(args)
    level = resolve_log_level()
    if debug and _LOG_KNOWN_LEVELS.index(level) > _LOG_KNOWN_LEVELS.index("DEBUG"):
        level = "DEBUG"
    configure_logging(level)
    _install_excepthooks()
    if debug:
        logger.info("日志级别={}（调试总开关）", level)

    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)

    bg_frames = int(os.environ.get("MOSQUITO_TRACKER_BG_FRAMES", "360"))
    config = with_bg_frames(DetectionConfig(), bg_frames)
    worker = TrackerWorker(config)
    if debug:
        # 调试总开关只把既有的逐帧诊断日志置位；仍由界面复选框唯一持有该字段，
        # 因此这里在窗口建好后再通过统一入口下发（工作线程与界面同源）。
        config = with_debug_logging(config, output_dir=debug_output_dir())
    window = MosquitoMonitorWindow(worker=worker)
    if debug:
        window.set_debug_config(config)
    return _run(app, window, worker, args, debug=debug)


def with_debug_logging(config: DetectionConfig, *, output_dir: Path) -> DetectionConfig:
    """打开逐帧诊断日志并确保调试产物目录存在（不改其它参数）。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    return replace(config, debug_log=True)


if __name__ == "__main__":
    raise SystemExit(main())
