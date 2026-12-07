"""快反串口协议与 ``Fsm`` 薄适配层（与厂商通讯协议一致，urad 口径）。

发送（13 字节）::

    7E E7 01 | XH XL | YH YL | XlimH XlimL YlimH YlimL | 00 | 校验
    位置 X/Y 与软限位均为 1 urad/LSB 的 int16；字节 8~11 写软限位半幅
    （协议默认 ±24000 urad = ±24 mrad），字节 12 保留发 0x00。
    校验 = (~(buf[2] + ... + buf[11])) & 0xFF

接收（10 字节）::

    7E E7 01 | XH XL | YH YL | 00 00 | 校验
    位置解码 int16(...) * 1 urad/LSB；校验 = (~(buf[2] + ... + buf[8])) & 0xFF

不同型号快反镜物理行程不同：``position_step``（urad/LSB）、
``position_limit``（应用侧限幅）、``command_limit``（下发软限位半幅）均可经
``SerialPortFSM`` / ``Fsm`` 构造参数设置；模块常量只是协议默认值。

本模块移植自 ``DualSpotFSM/python/src/dual_spot_fsm/fsm.py``，去掉了全部 Qt：
``Fsm`` 是 ``ao_shaping.drivers.tm.serial_port_fsm.SerialPortFSM`` 的薄适配层，
不实现任何新的串口逻辑；Qt 信号由普通回调（``on_actual_changed``）取代。
"""

from __future__ import annotations

from collections.abc import Callable

from loguru import logger

from ao_shaping.drivers.tm.serial_port_fsm import SerialPortFSM
from ao_shaping.tools.dual_spot_fsm.types import POSITION_LIMIT, Point

START = b"\x7e\xe7"
SEND_LENGTH = 13
RECEIVE_LENGTH = 10
#: 协议默认口径，与 ``SerialPortFSM`` 的类常量一致；型号差异走构造参数覆盖。
POSITION_STEP = SerialPortFSM.POSITION_STEP   # 1.0 urad/LSB
COMMAND_LIMIT = SerialPortFSM.COMMAND_LIMIT   # 24000 urad（下发字节 8~11 软限位半幅）


def _qt_round(value: float) -> int:
    """Qt ``qRound``：``.5`` 远离 0 取整（与 Python ``round`` 的银行家舍入不同）。"""
    return int(value + 0.5) if value >= 0 else int(value - 0.5)


def _clamp_position(value: float, limit: float = POSITION_LIMIT) -> float:
    """限制到给定的行程 ``[-limit, +limit]``（默认协议半幅 ±24000 urad）。"""
    return min(limit, max(-limit, float(value)))


def encode_position(
    value: float,
    *,
    step: float = POSITION_STEP,
    position_limit: float = POSITION_LIMIT,
) -> int:
    """把物理位置（urad）编码为 int16 码值（先限幅，再 qRound）。"""
    return _qt_round(_clamp_position(value, position_limit) / step)


def encode_packet(
    x: float,
    y: float,
    *,
    step: float = POSITION_STEP,
    position_limit: float = POSITION_LIMIT,
    command_limit: int = COMMAND_LIMIT,
) -> bytes:
    """按协议构造 13 字节发送帧；字节 8~11 为 X/Y 软限位半幅。

    直接委托给驱动层的静态组帧函数，保证与真实下发帧逐字节一致。
    """
    return bytes(
        SerialPortFSM._build_frame(
            x,
            y,
            step=step,
            position_limit=position_limit,
            command_limit=command_limit,
        )
    )


def _signed16(high: int, low: int) -> int:
    """把两个大端字节还原为有符号 16 位整数。"""
    value = (high << 8) | low
    return value - 0x10000 if value >= 0x8000 else value


def _validate(data: bytes) -> tuple[bool, int]:
    """无串口对象时的本地校验（与 ``SerialPortFSM.validate_received_data`` 一致）。"""
    if len(data) < RECEIVE_LENGTH:
        return False, 0
    if data[0] != 0x7E or data[1] != 0xE7:
        return False, 0
    checksum = 0
    for i in range(2, 9):
        checksum += data[i]
    checksum = (~checksum) & 0xFF
    return data[9] == checksum, checksum


def _parse(
    data: bytes,
    *,
    step: float = POSITION_STEP,
) -> tuple[bool, float, float]:
    """无串口对象时的本地解码（与 ``SerialPortFSM.parse_position_data`` 一致）。"""
    if len(data) < 7:
        return False, 0.0, 0.0
    return (
        True,
        _signed16(data[3], data[4]) * step,
        _signed16(data[5], data[6]) * step,
    )


def decode_replies(
    buffer: bytearray,
    *,
    step: float = POSITION_STEP,
    position_limit: float = POSITION_LIMIT,
) -> list[Point]:
    """从缓冲区中解析所有完整回包，原地删除已消费字节。

    解码位置按 ``position_limit`` 限幅（默认 ±24000 urad）；校验失败时只丢弃首字节重试。
    """
    positions: list[Point] = []
    while len(buffer) >= RECEIVE_LENGTH:
        start = buffer.find(START)
        if start < 0:
            buffer.clear()
            return positions
        if start:
            del buffer[:start]
        if len(buffer) < RECEIVE_LENGTH:
            return positions
        checksum = 0
        for i in range(2, 9):
            checksum += buffer[i]
        if buffer[9] != ((~checksum) & 0xFF):
            del buffer[0]
            continue
        x = _clamp_position(_signed16(buffer[3], buffer[4]) * step, position_limit)
        y = _clamp_position(_signed16(buffer[5], buffer[6]) * step, position_limit)
        positions.append((x, y))
        del buffer[:RECEIVE_LENGTH]
    return positions


class FakeSink:
    """离线测试用的假串口：记录已发送帧，并可注入待读回的原始字节。

    只实现 ``SerialPortFSM`` 用到的串口表面（``is_open`` / ``write`` / ``read``
    / ``in_waiting`` / ``open`` / ``close``），因此测试不需要任何真实串口。
    """

    def __init__(self, port: str = "FAKE", baudrate: int = 921600) -> None:
        self.port = port
        self.baudrate = baudrate
        self.is_open = True
        self._rx = bytearray()
        self.sent: list[bytes] = []

    @property
    def in_waiting(self) -> int:
        """待读回字节数。"""
        return len(self._rx)

    def write(self, data: bytes) -> int:
        """记录一帧并返回写入长度。"""
        self.sent.append(bytes(data))
        return len(data)

    def read(self, size: int = 1) -> bytes:
        """弹出最多 ``size`` 个待读回字节。"""
        count = min(max(size, 0), len(self._rx))
        data = bytes(self._rx[:count])
        del self._rx[:count]
        return data

    def open(self) -> None:
        """模拟打开串口。"""
        self.is_open = True

    def close(self) -> None:
        """模拟关闭串口。"""
        self.is_open = False

    def push_rx(self, data: bytes) -> None:
        """注入一段下位机回包字节。"""
        self._rx.extend(data)


class Fsm:
    """对应 fsm.cpp 的 ``Fsm``：``SerialPortFSM`` 的薄适配层。"""

    def __init__(
        self,
        transport: SerialPortFSM | None = None,
        *,
        position_step: float = POSITION_STEP,
        position_limit: float = POSITION_LIMIT,
        command_limit: int = COMMAND_LIMIT,
    ) -> None:
        #: 型号口径：显式入参 > transport 自带值 > 协议默认。
        if transport is not None:
            position_step = getattr(transport, "position_step", position_step)
            position_limit = getattr(transport, "position_limit", position_limit)
            command_limit = getattr(transport, "command_limit", command_limit)
        self.position_step = float(position_step)
        self.position_limit = float(position_limit)
        self.command_limit = int(command_limit)

        self._port = transport
        self._receive = bytearray()
        self._actual: Point = (0.0, 0.0)
        self._has_actual = False
        #: 收到有效回读时的普通回调（替代 Qt ``actualChanged`` 信号）。
        self.on_actual_changed: Callable[[Point], None] | None = None

    @property
    def actual(self) -> Point:
        """最近一次解析出的实际位置。"""
        return self._actual

    @property
    def has_actual(self) -> bool:
        """是否已收到过有效回读。"""
        return self._has_actual

    @logger.catch(reraise=True)
    def open(self, port: str, baud: int) -> tuple[bool, str]:
        """打开串口（8 数据位 / 无校验 / 1 停止位），返回 ``(成功, 错误信息)``。

        串口口径用构造时给定的型号参数。
        """
        self.close()
        try:
            transport = SerialPortFSM(
                port=port or None,
                baud=int(baud),
                position_step=self.position_step,
                position_limit=self.position_limit,
                command_limit=self.command_limit,
            )
            transport.open()
        except (OSError, ValueError) as exc:
            logger.exception("快反串口 {} 打开失败：{}", port, exc)
            self._port = None
            return False, str(exc)
        self._port = transport
        logger.debug("快反串口 {} 已打开，波特率 {}", port, baud)
        return True, ""

    def close(self) -> None:
        """关闭串口并清空接收缓冲与回读状态。"""
        if self._port is not None:
            try:
                self._port.close()
            except (OSError, ValueError) as exc:
                logger.opt(exception=exc).debug("快反串口关闭异常")
        self._receive.clear()
        self._has_actual = False

    def is_open(self) -> bool:
        """串口是否已打开。"""
        return self._port is not None and bool(
            getattr(self._port.ser, "is_open", False)
        )

    def send(self, x: float, y: float) -> bool:
        """发送位置（urad），返回是否成功。

        限幅与量化完全交给驱动层 ``SerialPortFSM.send``（按型号口径 clamp 到
        ``position_limit`` 后以 ``position_step`` 量化），本层不再预处理，
        避免旧口径的双重编码。
        """
        if not self.is_open() or self._port is None:
            logger.debug("发送位置前串口未打开或端口对象为None")
            return False
        try:
            self._port.send(x, y)
        except (OSError, ValueError) as exc:
            logger.exception("快反位置发送失败")
            return False
        logger.debug("发送快反位置: x={}, y={}", x, y)
        return True

    def receive(self) -> list[Point]:
        """排空已到达的字节并解析全部完整回包，逐个触发回调。

        只把「取字节 + 解析」包在 ``try`` 里：解析失败记日志并返回 ``[]``。
        ``on_actual_changed`` 在解析成功之后逐个触发，其异常按原样上抛，
        不再被错误归类为「解析快反回包失败」（控制路径的回调本身由
        ``ControlWorker._forward_actual`` 捕获并单独记录）。
        """
        if self._port is None:
            logger.debug("receive 调用时发现串口端口对象为 None")
            return []
        try:
            self._receive += self._drain()
            positions = decode_replies(
                self._receive,
                step=self.position_step,
                position_limit=self.position_limit,
            )
        except Exception as exc:  # policy: receive 解析快反回包失败类型不可枚举，记日志并返回空
            logger.exception("receive 解析快反回包失败")
            return []
        for position in positions:
            self._actual = position
            self._has_actual = True
            if self.on_actual_changed is not None:
                self.on_actual_changed(position)
        logger.debug("receive 解出了 {} 个快反回包", len(positions))
        return positions

    def _drain(self) -> bytes:
        """从适配层队列（或未启动工作线程的假串口）取出所有待处理字节。"""
        if self._port is None:
            logger.debug("_drain 时串口端口为 None")
            return b""
        try:
            data = bytearray()
            while True:
                chunk = self._port.get_rx()
                if not chunk:
                    break
                data += chunk
            if getattr(self._port, "running", False):
                logger.debug("_drain: port.running=True, 共取出 {} 字节", len(data))
                return bytes(data)
            sink = self._port.ser
            pending = int(getattr(sink, "in_waiting", 0) or 0)
            if pending > 0:
                data += sink.read(pending)
            logger.debug("_drain: from sink，追加 {} 字节，合计 {} 字节", pending, len(data))
            return bytes(data)
        except Exception as exc:  # policy: 取串口数据流失败类型不可枚举，记日志并返回空
            logger.exception("_drain 获取串口数据流失败")
            return b""

    def validate_received_data(self, data: bytes) -> tuple[bool, int]:
        """校验回包（字节 2..8 求和取反后比对字节 9）。"""
        try:
            if self._port is not None:
                res = self._port.validate_received_data(data)
                logger.debug("validate_received_data: 走 self._port 校验, 结果={}", res)
                return res
            res = _validate(data)
            logger.debug("validate_received_data: 本地校验, 结果={}", res)
            return res
        except Exception as exc:  # policy: 校验回包异常类型不可枚举，按失败返回
            logger.exception("validate_received_data 异常")
            return False, 0

    def parse_position_data(self, data: bytes) -> tuple[bool, float, float]:
        """解析回包字节 3..6 的 X/Y 位置（urad），按型号口径限幅。"""
        try:
            if self._port is not None:
                ok, x, y = self._port.parse_position_data(data)
                logger.debug("parse_position_data: 用 self._port 解析, ok={}, x={}, y={}", ok, x, y)
            else:
                ok, x, y = _parse(data, step=self.position_step)
                logger.debug("parse_position_data: 用 _parse 解析, ok={}, x={}, y={}", ok, x, y)
            if not ok:
                logger.debug("parse_position_data: 解析失败 data={} (hex)", data.hex())
                return False, 0.0, 0.0
            return (
                True,
                _clamp_position(x, self.position_limit),
                _clamp_position(y, self.position_limit),
            )
        except Exception as exc:  # policy: 解析位置异常类型不可枚举，按失败返回
            logger.exception("parse_position_data 异常")
            return False, 0.0, 0.0
