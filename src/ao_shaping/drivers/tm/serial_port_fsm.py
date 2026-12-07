# serial_port_fsm.py

from __future__ import annotations

import time
from typing import Any, Self

import serial
import serial.tools.list_ports
import threading
import queue

from ao_shaping.drivers.device_base import DeviceNotFoundError
from ao_shaping.utils import logger
from loguru import logger

def _qround(value: float) -> int:
    """Qt ``qRound`` 语义：``.5`` 远离 0 取整（与 Python ``round`` 的银行家舍入不同）。"""
    return int(value + 0.5) if value >= 0 else int(value - 0.5)


class SerialPortFSM:
    #: 协议默认口径（厂商通讯协议）：1 urad/LSB、设定值与限位半幅 ±24000 urad
    #: （±24 mrad）。不同型号快反镜物理行程不同，由构造参数覆盖这三个值；
    #: 不要再用旧工程的 ±1000 与 0.05 单位换算。
    POSITION_STEP = 1.0          #: 每个 LSB 对应的微弧度数
    POSITION_LIMIT = 24000.0     #: 应用侧位置限幅（urad）
    COMMAND_LIMIT = 24000        #: 下发到帧字节 8~11 的软限位半幅值（urad）
    MAX, MIN = POSITION_LIMIT, -POSITION_LIMIT
    FRAME_LEN = 13

    @classmethod
    def from_params(cls, params: Any, **overrides: Any) -> Self:
        """由驱动参数对象构造串口 FSM。"""
        kwargs = {
            "port": getattr(params, "port", None),
            "baud": getattr(params, "baud", 921600),
            "position_step": getattr(params, "position_step", cls.POSITION_STEP),
            "position_limit": getattr(params, "position_limit", cls.POSITION_LIMIT),
            "command_limit": getattr(params, "command_limit", cls.COMMAND_LIMIT),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def __init__(
        self,
        port=None,
        baud=921600,
        *,
        position_step: float = POSITION_STEP,
        position_limit: float = POSITION_LIMIT,
        command_limit: int = COMMAND_LIMIT,
    ) -> None:
        #: 型号相关口径：位置单位→urad 的步长、应用侧限幅、下发软限位半幅。
        self.position_step = float(position_step)
        self.position_limit = float(position_limit)
        self.command_limit = int(command_limit)
        self.ser = serial.Serial(timeout=0.5)
        if port:
            self.ser.port = port
        else:
            available_port = self.list_port()
            if not available_port:
                raise DeviceNotFoundError("No available serial port found.")
            self.ser.port = available_port[0]
        self.ser.baudrate = baud
        self.ser.bytesize = serial.EIGHTBITS
        self.ser.parity = serial.PARITY_NONE
        self.ser.stopbits = serial.STOPBITS_ONE

        self.rx_que = queue.Queue()
        self.tx_que = queue.Queue()
        self.worker = None
        self.running = False
        #: 写互斥锁: ``send`` (调用者线程直写) 与 worker 排空 ``tx_que``
        #: 必须互斥, 否则两条线程交替写同一串口会把 13 字节帧打散, 下位机
        #: 收到错位帧可能走到错误位置。
        self._write_lock = threading.Lock()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # -------------------- 数据验证相关方法 --------------------
    def validate_received_data(self, data: bytes) -> tuple[bool, int]:
        """
        验证接收到的数据的完整性
        对应C++: bool SerialPortFSM::validateReceivedData(const QByteArray &data, quint8 &calculatedChecksum)
        
        Args:
            data: 接收到的字节数组
            
        Returns:
            Tuple[bool, int]: (是否有效, 计算出的校验和)
        """
        # 第一步：校验数据长度（原逻辑：至少10字节）
        if len(data) < 10:
            logger.info(f"数据长度不足，校验失败（实际{len(data)}字节，预期≥10字节）")
            return False, 0

        # 第二步：校验帧头同步字（协议要求帧头与帧校验同时正确才算有效帧）
        if data[0] != 0x7E or data[1] != 0xE7:
            logger.error(
                f"帧头不匹配：0x{data[0]:02X} 0x{data[1]:02X}，预期 0x7E 0xE7"
            )
            return False, 0

        # 第三步：计算校验和（协议：字节3~9，即索引2~8累加后按位取反取低8位）
        calculated_checksum = 0
        for i in range(2, 9):  # 索引2到8（包含）
            calculated_checksum += data[i]
        calculated_checksum = (~calculated_checksum) & 0xFF

        # 第四步：比对校验和（接收的校验位在索引9）
        received_checksum = data[9]
        if calculated_checksum != received_checksum:
            logger.error(f"校验和不匹配：计算值0x{calculated_checksum:02X}，接收值0x{received_checksum:02X}")
            return False, calculated_checksum

        return True, calculated_checksum

    def parse_position_data(self, data: bytes) -> tuple[bool, float, float]:
        """
        将原始字节解析为X/Y坐标
        对应C++: bool SerialPortFSM::parsePositionData(const QByteArray &data, float &x, float &y)
        
        Args:
            data: 包含位置信息的字节数组
            
        Returns:
            Tuple[bool, float, float]: (是否成功解析, X坐标, Y坐标)
        """
        # 检查数据长度是否足够
        if len(data) < 7:  # 至少需要7个字节来获取坐标信息（索引3-6）
            logger.error(f"数据长度不足，无法解析位置信息（实际{len(data)}字节，预期≥7字节）")
            return False, 0.0, 0.0

        # 协议：索引3/4 与 5/6 为 X/Y 当前位移监控，1 urad/LSB，补码
        actual_position_x_hex = (data[3] << 8) | data[4]
        if actual_position_x_hex >= 32768:  # 0x8000
            actual_position_x_hex -= 65536  # 补码还原到 -32768~32767
        x = float(actual_position_x_hex) * self.position_step

        actual_position_y_hex = (data[5] << 8) | data[6]
        if actual_position_y_hex >= 32768:  # 0x8000
            actual_position_y_hex -= 65536
        y = float(actual_position_y_hex) * self.position_step

        # 越界检查按型号口径进行（不同型号行程不同）
        if (
            x < -self.position_limit or x > self.position_limit
            or y < -self.position_limit or y > self.position_limit
        ):
            logger.error(
                f"解析的位置数据超出范围：X={x}，Y={y}"
                f"（范围±{self.position_limit}）"
            )
            return False, x, y

        return True, x, y

    # -------------------- 线程生命周期 --------------------
    def open(self):
        if self.ser.is_open:
            return True
        self.ser.open()
        self.running = True
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()
        logger.info(f"串口 {self.ser.port} 已打开，波特率 {self.ser.baudrate}")
        return self.ser.is_open

    def close(self):
        self.running = False
        if self.worker:
            self.worker.join(timeout=1)
        self.ser.close()
        logger.info(f"串口 {self.ser.port} 已关闭")

    # -------------------- 业务 API --------------------
    def _write(self, frame: bytes) -> None:
        """串口写的唯一入口 (持 ``_write_lock``, 保证帧原子性)。"""
        with self._write_lock:
            self.ser.write(frame)

    def _frame_args(self) -> dict:
        """把型号口径传给静态组帧函数（静态形式便于无串口对象单测）。"""
        return {
            "step": self.position_step,
            "position_limit": self.position_limit,
            "command_limit": self.command_limit,
        }

    def send(self, x: float, y: float):
        frame = self._build_frame(x, y, **self._frame_args())
        self._write(frame)
        logger.info(f"发送位置命令：X={x:.3f}, Y={y:.3f}")
        return frame

    def send_in_queue(self, x: float, y: float):
        frame = self._build_frame(x, y, **self._frame_args())
        self.tx_que.put(frame)
        return frame

    def get_rx(self):
        """非阻塞弹一条最新回读"""
        return self.rx_que.get_nowait() if not self.rx_que.empty() else b''

    def wait_rx(self, timeout: float = 0.5):
        """阻塞等待一条回读"""
        return self.rx_que.get(timeout=timeout)

    # -------------------- 内部 --------------------
    def _loop(self):
        while self.running and self.ser.is_open:
            try:
                # 发
                while not self.tx_que.empty():
                    self._write(self.tx_que.get())
                # 收
                if self.ser.in_waiting:
                    data = self.ser.read(self.ser.in_waiting)
                    self.rx_que.put(data)
            except OSError as exc:
                # 设备拔出/USB 掉线时 worker 若静默死亡, running 仍为 True,
                # send_in_queue 的帧将永远发不出去 —— 必须显式停并留痕。
                logger.error(f"串口 worker 异常退出：{exc!r}")
                self.running = False
                break
            # 空闲让出 CPU: 无 sleep 时本循环 100% 占满一核 (忙转)。
            # 1 ms 轮询对 921600 bps 串口命令延迟无感。
            time.sleep(0.001)

    @staticmethod
    def _pack_position_xy(
        position_x: float, position_y: float, step: float = POSITION_STEP
    ) -> bytes:
        """按协议把位置量化为补码 int16（大端，高字节在前）。

        ``step`` 是每个 LSB 对应的微弧度数，默认 1.0 即协议的 1 urad/LSB。
        取整用 qRound（``.5`` 远离 0），与 Python 的银行家舍入不同。
        """
        x_int = _qround(position_x / step)
        y_int = _qround(position_y / step)
        # 确保值在 int16 范围内 (-32768 到 32767)
        x_int = max(-32768, min(32767, x_int))
        y_int = max(-32768, min(32767, y_int))
        buf = bytearray(4)
        buf[0] = (x_int >> 8) & 0xFF
        buf[1] = x_int & 0xFF
        buf[2] = (y_int >> 8) & 0xFF
        buf[3] = y_int & 0xFF
        return bytes(buf)

    @staticmethod
    def _build_frame(
        x: float,
        y: float,
        *,
        step: float = POSITION_STEP,
        position_limit: float = POSITION_LIMIT,
        command_limit: int = COMMAND_LIMIT,
    ) -> bytearray:
        """组 13 字节指令帧；字节 8~11 为 X/Y 软限位半幅，字节 12 为保留。

        三个口径参数由实例构造时给定（不同型号快反镜行程不同），静态方法保留
        协议默认值，便于无串口对象的单元测试直接调用。
        """
        buf = bytearray(13)
        buf[0] = 0x7E
        buf[1] = 0xE7
        buf[2] = 0x01  # 启动闭环并执行角度指令
        x = max(min(x, position_limit), -position_limit)
        y = max(min(y, position_limit), -position_limit)
        buf[3:7] = SerialPortFSM._pack_position_xy(x, y, step)
        limit = max(0, min(32767, int(command_limit)))
        buf[7:11] = SerialPortFSM._pack_position_xy(limit, limit, step)
        # 字节 12 保留发 0x00；校验覆盖字节 3~12（索引 2~11）
        checksum = (~sum(buf[2:12])) & 0xFF
        buf[12] = checksum
        return buf

    @staticmethod
    def list_port():
        return [p.device for p in serial.tools.list_ports.comports()]
