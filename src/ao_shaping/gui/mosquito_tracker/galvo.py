"""双轴振镜串口调试核心（无 Qt）：协议命令、配置限位、串口传输与蛇形扫描。

职责边界：

- 只负责**运动指令**（X/Y 电压或角度），不包含任何激光开关 / 功率命令。
- 协议沿用上位机参考实现：``115200 8N1``，ASCII 命令以 ``\\r\\n`` 结尾；
  每条命令短开短发并读取一行回复。
- 配置校验（有限值、限位 ``minimum < maximum``、``step > 0``、``dwell_ms > 0``）
  全部在进入硬件层前完成；越界点逐值拒绝，不静默截断。
- 扫描用惰性生成器逐点产出蛇形栅格（X 沿行往返、Y 逐行推进，含尽量可达的
  终点），启动前先计算点数并拒绝超过上限的请求，避免一次性物化大列表。
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Protocol

from loguru import logger

#: 蛇形扫描单次最多点数；超过时在启动前清晰拒绝，不物化大列表。
MAX_SCAN_POINTS: int = 10_000
#: 扫描点数计算时用于吸收浮点累积误差的相对/绝对容差。
_AXIS_EPS: float = 1e-9


class GalvoMode(str, Enum):
    """振镜控制模式：电压或角度。"""

    VOLTAGE = "voltage"
    ANGLE = "angle"


def _require_finite_number(value: object, name: str) -> float:
    """把输入转为有限浮点数；拒绝布尔、非数值、NaN 与无穷。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是有限数值")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} 必须是有限数值")
    return numeric


@dataclass(frozen=True)
class AxisLimit:
    """单轴限位（最小值必须严格小于最大值）。"""

    minimum: float = -1.0
    maximum: float = 1.0

    def __post_init__(self) -> None:
        minimum = _require_finite_number(self.minimum, "限位最小值")
        maximum = _require_finite_number(self.maximum, "限位最大值")
        if not minimum < maximum:
            raise ValueError("限位最小值必须小于最大值")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    def to_dict(self) -> dict[str, float]:
        """序列化为 JSON 兼容字典。"""
        return {"minimum": self.minimum, "maximum": self.maximum}

    @classmethod
    def from_dict(cls, data: object) -> AxisLimit:
        """从 JSON 字典构造限位，字段缺失或类型错误时抛 ``ValueError``。"""
        if not isinstance(data, dict):
            raise ValueError("限位配置必须是 JSON 对象")
        try:
            minimum = data["minimum"]
            maximum = data["maximum"]
        except KeyError as exc:
            raise ValueError(f"限位配置缺少字段：{exc.args[0]}") from exc
        return cls(
            minimum=_require_finite_number(minimum, "限位最小值"),
            maximum=_require_finite_number(maximum, "限位最大值"),
        )


@dataclass(frozen=True)
class GalvoConfig:
    """振镜调试配置：串口、模式、X/Y 限位、扫描步进、驻留与超时。"""

    port: str = ""
    baudrate: int = 115200
    mode: GalvoMode = GalvoMode.VOLTAGE
    x_limit: AxisLimit = field(default_factory=lambda: AxisLimit(-1.0, 1.0))
    y_limit: AxisLimit = field(default_factory=lambda: AxisLimit(-1.0, 1.0))
    step: float = 0.1
    dwell_ms: float = 100.0
    timeout_s: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.port, str):
            raise ValueError("串口名必须是字符串")
        if isinstance(self.baudrate, bool) or not isinstance(self.baudrate, int):
            raise ValueError("波特率必须是整数")
        if self.baudrate <= 0:
            raise ValueError("波特率必须大于 0")
        if not isinstance(self.mode, GalvoMode):
            raise ValueError("模式必须是 GalvoMode")
        if not isinstance(self.x_limit, AxisLimit):
            raise ValueError("X 限位必须是 AxisLimit")
        if not isinstance(self.y_limit, AxisLimit):
            raise ValueError("Y 限位必须是 AxisLimit")
        step = _require_finite_number(self.step, "步进")
        if step <= 0:
            raise ValueError("步进必须大于 0")
        dwell_ms = _require_finite_number(self.dwell_ms, "驻留时间")
        if dwell_ms <= 0:
            raise ValueError("驻留时间必须大于 0")
        timeout_s = _require_finite_number(self.timeout_s, "超时时间")
        if timeout_s <= 0:
            raise ValueError("超时时间必须大于 0")
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "dwell_ms", dwell_ms)
        object.__setattr__(self, "timeout_s", timeout_s)

    def to_dict(self) -> dict[str, object]:
        """序列化为 JSON 兼容字典。"""
        return {
            "port": self.port,
            "baudrate": self.baudrate,
            "mode": self.mode.value,
            "x_limit": self.x_limit.to_dict(),
            "y_limit": self.y_limit.to_dict(),
            "step": self.step,
            "dwell_ms": self.dwell_ms,
            "timeout_s": self.timeout_s,
        }

    @classmethod
    def from_dict(cls, data: object) -> GalvoConfig:
        """从 JSON 字典构造配置；缺失或非法字段抛 ``ValueError``。"""
        if not isinstance(data, dict):
            raise ValueError("振镜配置必须是 JSON 对象")
        try:
            port = data["port"]
            baudrate = data["baudrate"]
            mode_raw = data["mode"]
            x_limit_raw = data["x_limit"]
            y_limit_raw = data["y_limit"]
            step = data["step"]
            dwell_ms = data["dwell_ms"]
            timeout_s = data["timeout_s"]
        except KeyError as exc:
            raise ValueError(f"振镜配置缺少字段：{exc.args[0]}") from exc
        if not isinstance(port, str):
            raise ValueError("串口名必须是字符串")
        if isinstance(baudrate, bool) or not isinstance(baudrate, int):
            raise ValueError("波特率必须是整数")
        if not isinstance(mode_raw, str):
            raise ValueError("模式必须是字符串")
        try:
            mode = GalvoMode(mode_raw)
        except ValueError as exc:
            raise ValueError(f"未知模式：{mode_raw}") from exc
        return cls(
            port=port,
            baudrate=baudrate,
            mode=mode,
            x_limit=AxisLimit.from_dict(x_limit_raw),
            y_limit=AxisLimit.from_dict(y_limit_raw),
            step=_require_finite_number(step, "步进"),
            dwell_ms=_require_finite_number(dwell_ms, "驻留时间"),
            timeout_s=_require_finite_number(timeout_s, "超时时间"),
        )


def default_config_path() -> Path:
    """返回配置文件路径：优先 ``MOSQUITO_TRACKER_CONFIG_DIR``，否则用户配置目录。"""
    env_dir = os.environ.get("MOSQUITO_TRACKER_CONFIG_DIR", "").strip()
    if env_dir:
        base = Path(env_dir).expanduser()
    else:
        base = Path.home() / ".config" / "ao_shaping" / "mosquito_tracker"
    return base / "galvo.json"


def load_config(path: Path | str | None = None) -> GalvoConfig:
    """读取配置；文件不存在返回默认，文件损坏或字段非法记录 warning 并回退默认。"""
    target = Path(path) if path is not None else default_config_path()
    if not target.exists():
        return GalvoConfig()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return GalvoConfig.from_dict(raw)
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("读取振镜配置失败，回退默认配置: path={} error={}", target, exc)
        return GalvoConfig()


def save_config(config: GalvoConfig, path: Path | str | None = None) -> Path:
    """原子写入配置（同目录临时文件 + ``os.replace``），返回实际写入路径。"""
    if not isinstance(config, GalvoConfig):
        raise ValueError("config 必须是 GalvoConfig")
    target = Path(path) if path is not None else default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def _format_number(value: float) -> str:
    """格式化数值：无多余尾零、无科学计数惯用值、避免 ``-0``。"""
    if value == 0.0:
        return "0"
    magnitude = abs(value)
    if 1e-9 <= magnitude < 1e12:
        text = f"{value:.12f}".rstrip("0").rstrip(".")
        if text in {"", "-0"}:
            return "0"
        return text
    text = format(value, ".12g")
    if text in {"-0", "-0.0"}:
        return "0"
    return text


def format_axis_command(mode: GalvoMode, axis: str, value: float) -> str:
    """构造单轴运动命令；不包含任何激光指令。

    Args:
        mode: 电压或角度模式。
        axis: 仅接受 ``"x"`` 或 ``"y"``。
        value: 有限目标值。

    Returns:
        形如 ``set galvanous-X volt-0.5`` 的 ASCII 命令（不含换行）。
    """
    if not isinstance(mode, GalvoMode):
        raise ValueError("模式必须是 GalvoMode")
    if axis not in {"x", "y"}:
        raise ValueError("轴只能是 'x' 或 'y'")
    numeric = _require_finite_number(value, "目标值")
    kind = "volt" if mode is GalvoMode.VOLTAGE else "angle"
    return f"set galvanous-{axis.upper()} {kind}-{_format_number(numeric)}"


def list_serial_ports() -> list[str]:
    """枚举当前串口设备名；导入时不枚举，失败记录 warning 返回空列表。"""
    try:
        from serial.tools import list_ports

        return sorted(port.device for port in list_ports.comports())
    except Exception as exc:  # 枚举失败不应让界面崩溃
        logger.warning("枚举串口失败: error={}", exc)
        return []


class GalvoTransport(Protocol):
    """串口传输协议：发送一条命令并返回去空白后的单行回复。"""

    def send_command(
        self,
        command: str,
        port: str,
        baudrate: int,
        timeout_s: float,
    ) -> str:
        """短开短发送一条命令并读取回复。"""
        ...


class SerialTransport:
    """pyserial 传输：115200 8N1、每条命令短开短发、``\\r\\n`` 结尾。"""

    def send_command(
        self,
        command: str,
        port: str,
        baudrate: int,
        timeout_s: float,
    ) -> str:
        if not isinstance(command, str) or not command:
            raise ValueError("命令不能为空")
        if "\r" in command or "\n" in command:
            raise ValueError("命令不能包含换行符")
        if not isinstance(port, str) or not port.strip():
            raise ValueError("未选择串口")
        import serial

        payload = f"{command}\r\n".encode("ascii")
        with serial.Serial(
            port=port,
            baudrate=baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=timeout_s,
            write_timeout=timeout_s,
        ) as connection:
            connection.write(payload)
            connection.flush()
            raw = connection.readline()
        if raw is None:
            return ""
        if isinstance(raw, bytes):
            return raw.decode("ascii", errors="replace").strip()
        return str(raw).strip()


@dataclass(frozen=True)
class GalvoStatus:
    """控制器状态快照（供界面轮询显示）。"""

    scanning: bool = False
    current: tuple[float, float] | None = None
    last_command: str = ""
    last_reply: str = ""
    error: str | None = None
    message: str = ""
    scan_index: int = 0
    scan_total: int = 0


def _axis_count(limit: AxisLimit, step: float) -> int:
    """计算轴向上按步进采样并尽量包含终点的点数。"""
    span = limit.maximum - limit.minimum
    if step >= span:
        return 2
    tolerance = _AXIS_EPS * max(1.0, span)
    steps = int(math.floor(span / step + _AXIS_EPS))
    last = limit.minimum + steps * step
    count = steps + 1
    if last < limit.maximum - tolerance:
        count += 1
    return count


def _axis_point(limit: AxisLimit, step: float, count: int, index: int) -> float:
    """按索引取轴坐标；最后一点吸附到上限，其余按步进并夹在限位内。"""
    if index == count - 1:
        return limit.maximum
    value = limit.minimum + index * step
    return min(max(value, limit.minimum), limit.maximum)


def count_scan_points(config: GalvoConfig) -> int:
    """计算蛇形扫描总点数（不生成列表）。"""
    if not isinstance(config, GalvoConfig):
        raise ValueError("config 必须是 GalvoConfig")
    nx = _axis_count(config.x_limit, config.step)
    ny = _axis_count(config.y_limit, config.step)
    return nx * ny


def _validate_scan_size(total: int) -> None:
    if total > MAX_SCAN_POINTS:
        raise ValueError(
            f"扫描点数 {total} 超过上限 {MAX_SCAN_POINTS}，请增大步进或缩小限位"
        )


def iter_scan_points(config: GalvoConfig) -> Iterator[tuple[float, float]]:
    """惰性生成蛇形栅格点：X 沿行往返，Y 逐行推进，所有点夹在限位内。

    启动即检查点数上限，超过 :data:`MAX_SCAN_POINTS` 抛出 ``ValueError``。
    """
    total = count_scan_points(config)
    _validate_scan_size(total)
    nx = _axis_count(config.x_limit, config.step)
    ny = _axis_count(config.y_limit, config.step)

    def _generate() -> Iterator[tuple[float, float]]:
        for row in range(ny):
            y = _axis_point(config.y_limit, config.step, ny, row)
            if row % 2 == 0:
                columns = range(nx)
            else:
                columns = range(nx - 1, -1, -1)
            for col in columns:
                x = _axis_point(config.x_limit, config.step, nx, col)
                yield (x, y)

    return _generate()


def _validate_point(config: GalvoConfig, x: float, y: float) -> None:
    """逐值校验有限性与限位；任一不通过立即抛 ``ValueError``。"""
    x_value = _require_finite_number(x, "X")
    y_value = _require_finite_number(y, "Y")
    if not config.x_limit.minimum <= x_value <= config.x_limit.maximum:
        raise ValueError(
            f"X={x_value} 超出限位 "
            f"[{config.x_limit.minimum}, {config.x_limit.maximum}]"
        )
    if not config.y_limit.minimum <= y_value <= config.y_limit.maximum:
        raise ValueError(
            f"Y={y_value} 超出限位 "
            f"[{config.y_limit.minimum}, {config.y_limit.maximum}]"
        )


class GalvoController:
    """线程安全振镜控制器：手动单点、配置保存、蛇形扫描与状态快照。"""

    def __init__(
        self,
        transport: GalvoTransport | None = None,
        config_path: Path | str | None = None,
        config: GalvoConfig | None = None,
    ) -> None:
        self._transport: GalvoTransport = (
            transport if transport is not None else SerialTransport()
        )
        self._config_path: Path = (
            Path(config_path) if config_path is not None else default_config_path()
        )
        self._config: GalvoConfig = (
            config if config is not None else load_config(self._config_path)
        )
        self._io_lock = threading.RLock()
        self._lock = threading.Lock()
        self._status = GalvoStatus(message="就绪")
        self._scan_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None

    @property
    def config(self) -> GalvoConfig:
        """当前生效配置（不可变快照）。"""
        with self._lock:
            return self._config

    @property
    def config_path(self) -> Path:
        """配置文件路径。"""
        return self._config_path

    def status_snapshot(self) -> GalvoStatus:
        """返回当前状态快照。"""
        with self._lock:
            return self._status

    def status(self) -> GalvoStatus:
        """``status_snapshot`` 的别名，便于界面直接调用。"""
        return self.status_snapshot()

    def _set_status(self, **changes: object) -> None:
        with self._lock:
            self._status = replace(self._status, **changes)

    def _send_command_locked(self, config: GalvoConfig, command: str) -> str:
        """在持有 ``_io_lock`` 的前提下发送一条命令并记录最近命令/回复。"""
        try:
            reply = self._transport.send_command(
                command,
                config.port,
                config.baudrate,
                config.timeout_s,
            )
        except Exception:
            self._set_status(last_command=command)
            raise
        self._set_status(last_command=command, last_reply=reply)
        return reply

    def set_point(self, x: float, y: float) -> GalvoStatus:
        """按当前模式限位逐值校验后，依次发送 X、Y 单点命令。"""
        with self._io_lock:
            with self._lock:
                if self._status.scanning:
                    raise RuntimeError("扫描进行中，不能手动设置单点")
                config = self._config
            _validate_point(config, x, y)
            x_value = float(x)
            y_value = float(y)
            x_command = format_axis_command(config.mode, "x", x_value)
            y_command = format_axis_command(config.mode, "y", y_value)
            try:
                self._send_command_locked(config, x_command)
                self._send_command_locked(config, y_command)
            except Exception as exc:
                self._set_status(
                    error=str(exc) or exc.__class__.__name__,
                    message=f"发送失败：{exc}",
                )
                raise
            self._set_status(
                current=(x_value, y_value),
                error=None,
                message=f"已设置单点 X={x_value:g}, Y={y_value:g}",
            )
            return self.status_snapshot()

    def update_and_save(self, config: GalvoConfig) -> GalvoConfig:
        """校验并原子保存新配置，仅在落盘成功后替换生效配置。"""
        if not isinstance(config, GalvoConfig):
            raise ValueError("config 必须是 GalvoConfig")
        with self._io_lock:
            with self._lock:
                if self._status.scanning:
                    raise RuntimeError("扫描进行中，不能更新配置")
            try:
                save_config(config, self._config_path)
            except Exception as exc:
                self._set_status(
                    error=str(exc) or exc.__class__.__name__,
                    message=f"保存配置失败：{exc}",
                )
                raise
            with self._lock:
                self._config = config
                self._status = replace(
                    self._status,
                    error=None,
                    message="配置已保存并应用",
                    scan_total=count_scan_points(config),
                )
            return config

    def start_scan(self) -> GalvoStatus:
        """在限位内启动蛇形栅格扫描；重复启动安全拒绝。"""
        with self._io_lock:
            with self._lock:
                if self._status.scanning:
                    raise RuntimeError("扫描已在运行")
                config = self._config
            total = count_scan_points(config)
            _validate_scan_size(total)
            stop_event = threading.Event()
            with self._lock:
                self._stop_event = stop_event
                self._status = replace(
                    self._status,
                    scanning=True,
                    error=None,
                    message="扫描准备中",
                    scan_index=0,
                    scan_total=total,
                )
                thread = threading.Thread(
                    target=self._run_scan,
                    args=(config, total, stop_event),
                    name="galvo-scan",
                    daemon=True,
                )
                self._scan_thread = thread
        thread.start()
        return self.status_snapshot()

    def _run_scan(
        self,
        config: GalvoConfig,
        total: int,
        stop_event: threading.Event,
    ) -> None:
        completed = 0
        stopped = False
        error: str | None = None
        try:
            for index, (x, y) in enumerate(iter_scan_points(config), start=1):
                if stop_event.is_set():
                    stopped = True
                    break
                with self._io_lock:
                    if stop_event.is_set():
                        stopped = True
                        break
                    x_command = format_axis_command(config.mode, "x", x)
                    y_command = format_axis_command(config.mode, "y", y)
                    self._send_command_locked(config, x_command)
                    if stop_event.is_set():
                        stopped = True
                        break
                    self._send_command_locked(config, y_command)
                completed = index
                self._set_status(
                    current=(x, y),
                    scan_index=index,
                    scan_total=total,
                    error=None,
                    message=f"扫描中 {index}/{total}",
                )
                if stop_event.wait(config.dwell_ms / 1000.0):
                    stopped = True
                    break
        except Exception as exc:
            error = str(exc) or exc.__class__.__name__
        finally:
            if error is not None:
                self._set_status(
                    scanning=False,
                    scan_index=completed,
                    scan_total=total,
                    error=error,
                    message=f"扫描失败：{error}",
                )
            elif stopped:
                self._set_status(
                    scanning=False,
                    scan_index=completed,
                    scan_total=total,
                    message=f"扫描已停止（{completed}/{total}）",
                )
            else:
                self._set_status(
                    scanning=False,
                    scan_index=completed,
                    scan_total=total,
                    message=f"扫描完成（{completed}/{total}）",
                )

    def stop_scan(self, timeout_s: float | None = None) -> GalvoStatus:
        """请求停止扫描并等待后台线程退出；不发送任何额外运动命令。"""
        with self._lock:
            stop_event = self._stop_event
            thread = self._scan_thread
        if stop_event is not None:
            stop_event.set()
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            if timeout_s is None:
                join_timeout = max(2.0, self.config.timeout_s + 0.5)
            else:
                join_timeout = max(0.0, float(timeout_s))
            thread.join(join_timeout)
        return self.status_snapshot()

    def close(self) -> None:
        """停止扫描并等待线程退出；不自动回中、不发送额外命令。"""
        self.stop_scan()
        with self._lock:
            self._status = replace(self._status, message="已关闭")
