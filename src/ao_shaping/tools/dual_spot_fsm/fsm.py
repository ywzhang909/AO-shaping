"""快反串口协议与 ``Fsm`` 薄适配层（与 DualSpotFSM/fsm.cpp 完全一致）。

发送（13 字节）::

    7E E7 01 | XH XL | YH YL | 00 00 00 00 00 | 校验
    校验 = (~(buf[2] + ... + buf[11])) & 0xFF
    位置编码 qRound(clamp(v, -1000, +1000) / 0.05) 的 int16

接收（10 字节）::

    7E E7 01 | XH XL | YH YL | ... | 校验
    校验 = (~(buf[2] + ... + buf[8])) & 0xFF
    位置解码 int16(...) * 0.05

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
POSITION_STEP = 0.05


def _qt_round(value: float) -> int:
    """Qt ``qRound``：``.5`` 远离 0 取整（与 Python ``round`` 的银行家舍入不同）。"""
    return int(value + 0.5) if value >= 0 else int(value - 0.5)


def _clamp_position(value: float) -> float:
    """限制到原工程的位置行程 ``[-1000, +1000]``。"""
    return min(POSITION_LIMIT, max(-POSITION_LIMIT, float(value)))


def encode_position(value: float) -> int:
    """把物理位置编码为 0.05 单位的 int16 值（先限幅，再 qRound）。"""
    return _qt_round(_clamp_position(value) / POSITION_STEP)


def encode_packet(x: float, y: float) -> bytes:
    """按 fsm.cpp 的布局构造 13 字节发送帧。"""
    a = encode_position(x)
    b = encode_position(y)
    packet = bytearray(SEND_LENGTH)
    packet[0] = 0x7E
    packet[1] = 0xE7
    packet[2] = 0x01
    packet[3] = (a >> 8) & 0xFF
    packet[4] = a & 0xFF
    packet[5] = (b >> 8) & 0xFF
    packet[6] = b & 0xFF
    checksum = 0
    for i in range(2, 12):
        checksum += packet[i]
    packet[12] = (~checksum) & 0xFF
    return bytes(packet)


def _signed16(high: int, low: int) -> int:
    """把两个大端字节还原为有符号 16 位整数。"""
    value = (high << 8) | low
    return value - 0x10000 if value >= 0x8000 else value


def _validate(data: bytes) -> tuple[bool, int]:
    """无串口对象时的本地校验（与 ``SerialPortFSM.validate_received_data`` 一致）。"""
    if len(data) < RECEIVE_LENGTH:
        return False, 0
    checksum = 0
    for i in range(2, 9):
        checksum += data[i]
    checksum = (~checksum) & 0xFF
    return data[9] == checksum, checksum


def _parse(data: bytes) -> tuple[bool, float, float]:
    """无串口对象时的本地解码（与 ``SerialPortFSM.parse_position_data`` 一致）。"""
    if len(data) < 7:
        return False, 0.0, 0.0
    return (
        True,
        _signed16(data[3], data[4]) * POSITION_STEP,
        _signed16(data[5], data[6]) * POSITION_STEP,
    )


def decode_replies(buffer: bytearray) -> list[Point]:
    """从缓冲区中解析所有完整回包，原地删除已消费字节。

    解码位置按原工程口径限制在 ``[-1000, +1000]``；校验失败时只丢弃首字节重试。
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
        x = _clamp_position(_signed16(buffer[3], buffer[4]) * POSITION_STEP)
        y = _clamp_position(_signed16(buffer[5], buffer[6]) * POSITION_STEP)
        positions.append((x, y))
        del buffer[:RECEIVE_LENGTH]
    return positions


class FakeSink:
    """离线测试用的假串口：记录已发送帧，并可注入待读回的原始字节。

    只实现 ``SerialPortFSM`` 用到的串口表面（``is_open`` / ``write`` / ``read``
    / ``in_waiting`` / ``open`` / ``close``），因此测试不需要任何真实串口。
    """

    def __init__(self, port: str = "FAKE", baudrate: int = 2000000) -> None:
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

    def __init__(self, transport: SerialPortFSM | None = None) -> None:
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
        """打开串口（8 数据位 / 无校验 / 2 停止位），返回 ``(成功, 错误信息)``。"""
        self.close()
        try:
            transport = SerialPortFSM(port=port or None, baud=int(baud))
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
        """限幅到 ±1000 后按 0.05 量化发送位置，返回是否成功。

        先在本层限幅（``SerialPortFSM`` 自身限幅到 ±1510，比原工程宽），
        再交给适配层的 13 字节 ``_build_frame``；量化值回代成 ``int * 0.05``
        可保证 ``_build_frame`` 内的 ``round`` 恰好命中 qRound 的结果。
        """
        if not self.is_open() or self._port is None:
            logger.debug("发送位置前串口未打开或端口对象为None")
            return False
        x_quantized = encode_position(x) * POSITION_STEP
        y_quantized = encode_position(y) * POSITION_STEP
        try:
            self._port.send(x_quantized, y_quantized)
        except (OSError, ValueError) as exc:
            logger.exception("快反位置发送失败")
            return False
        logger.debug("发送快反位置: x={}, y={} (量化后)", x_quantized, y_quantized)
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
            positions = decode_replies(self._receive)
        except Exception as exc:  # policy: 串口/解析面异常记日志后返回空/失败哨兵, 不得把异常抛进 UI 轮询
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
        except Exception as exc:  # policy: 串口/解析面异常记日志后返回空/失败哨兵, 不得把异常抛进 UI 轮询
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
        except Exception as exc:  # policy: 串口/解析面异常记日志后返回空/失败哨兵, 不得把异常抛进 UI 轮询
            logger.exception("validate_received_data 异常")
            return False, 0

    def parse_position_data(self, data: bytes) -> tuple[bool, float, float]:
        """解析字节 3..6 的 X/Y 位置，并按 ±1000 口径限幅。"""
        try:
            if self._port is not None:
                ok, x, y = self._port.parse_position_data(data)
                logger.debug("parse_position_data: 用 self._port 解析, ok={}, x={}, y={}", ok, x, y)
            else:
                ok, x, y = _parse(data)
                logger.debug("parse_position_data: 用 _parse 解析, ok={}, x={}, y={}", ok, x, y)
            if not ok:
                logger.debug("parse_position_data: 解析失败 data={} (hex)", data.hex())
                return False, 0.0, 0.0
            return True, _clamp_position(x), _clamp_position(y)
        except Exception as exc:  # policy: 串口/解析面异常记日志后返回空/失败哨兵, 不得把异常抛进 UI 轮询
            logger.exception("parse_position_data 异常")
            return False, 0.0, 0.0
