"""``dual_spot_fsm`` 的协议编解码与增量 PID 测试（无线程、无真实串口）。

移植自 ``DualSpotFSM/python/tests/test_fsm_control.py``，去掉全部 Qt：
串口用 ``FakeSink`` 假串口，控制用假 ``Fsm``；任何测试都不打开真实串口。
"""

from __future__ import annotations

import pytest

from ao_shaping.drivers.tm.serial_port_fsm import SerialPortFSM
from ao_shaping.tools.dual_spot_fsm import fsm as fsm_module
from ao_shaping.tools.dual_spot_fsm.control import ControlWorker, compute_error
from ao_shaping.tools.dual_spot_fsm.fsm import (
    FakeSink,
    Fsm,
    _signed16,
    decode_replies,
    encode_packet,
    encode_position,
)
from ao_shaping.tools.dual_spot_fsm.loop_limits import LoopLimits
from ao_shaping.tools.dual_spot_fsm.types import POSITION_LIMIT, ControlSample


# ---- 编码 -------------------------------------------------------------
def test_encode_position_qt_round() -> None:
    """qRound 远离 0 取整，与 Python round 的银行家舍入不同。"""
    assert encode_position(0.025) == 1  # 0.5 -> 1
    assert encode_position(-0.025) == -1
    assert encode_position(0.0) == 0
    assert encode_position(1.0) == 20
    assert encode_position(-1.0) == -20


def test_encode_clamp() -> None:
    """超出 ±1000 的位置先限幅。"""
    assert encode_position(1500.0) == 20000
    assert encode_position(-1500.0) == -20000


def test_encode_packet_shape_and_checksum() -> None:
    """发送帧固定 13 字节，校验为字节 2..11 求和取反。"""
    packet = encode_packet(3.5, -2.25)
    assert len(packet) == 13
    assert packet[0] == 0x7E
    assert packet[1] == 0xE7
    assert packet[2] == 0x01
    a = _signed16(packet[3], packet[4])
    b = _signed16(packet[5], packet[6])
    assert a == 70  # 3.5 / 0.05
    assert b == -45  # -2.25 / 0.05
    checksum = (~sum(packet[2:12])) & 0xFF
    assert packet[12] == checksum


def test_encode_packet_roundtrip() -> None:
    """编码后的位置量与原值（限幅 + 量化后）一致。"""
    for x, y in [(0.0, 0.0), (12.3, -0.05), (999.9, -999.9), (-1000.0, 1000.0)]:
        packet = encode_packet(x, y)
        assert _signed16(packet[3], packet[4]) * 0.05 == pytest.approx(
            encode_position(x) * 0.05
        )


# ---- 解码 -------------------------------------------------------------
def _build_reply(x: float, y: float) -> bytes:
    ax, ay = encode_position(x) & 0xFFFF, encode_position(y) & 0xFFFF
    buf = bytearray(10)
    buf[0] = 0x7E
    buf[1] = 0xE7
    buf[2] = 0x01
    buf[3] = (ax >> 8) & 0xFF
    buf[4] = ax & 0xFF
    buf[5] = (ay >> 8) & 0xFF
    buf[6] = ay & 0xFF
    buf[9] = (~sum(buf[2:9])) & 0xFF
    return bytes(buf)


def _build_raw_reply(raw_x: int, raw_y: int) -> bytes:
    """用原始 int16 值构造回包，用于测试解码限幅。"""
    ax, ay = raw_x & 0xFFFF, raw_y & 0xFFFF
    buf = bytearray(10)
    buf[0] = 0x7E
    buf[1] = 0xE7
    buf[2] = 0x01
    buf[3] = (ax >> 8) & 0xFF
    buf[4] = ax & 0xFF
    buf[5] = (ay >> 8) & 0xFF
    buf[6] = ay & 0xFF
    buf[9] = (~sum(buf[2:9])) & 0xFF
    return bytes(buf)


def test_decode_replies_single() -> None:
    """单个完整回包被解析且缓冲区被消费。"""
    data = bytearray(_build_reply(12.5, -7.5))
    positions = decode_replies(data)
    assert positions == [(12.5, -7.5)]
    assert len(data) == 0


def test_decode_replies_multiple_and_garbage() -> None:
    """跳过前导垃圾字节能连续解析多个回包。"""
    data = bytearray(
        b"\x00\x01" + _build_reply(1.0, 2.0) + b"\xff" + _build_reply(-3.0, 4.0)
    )
    positions = decode_replies(data)
    assert positions == [(1.0, 2.0), (-3.0, 4.0)]


def test_decode_invalid_checksum_skipped() -> None:
    """校验和不匹配时丢弃首字节重试，不产出位置。"""
    reply = bytearray(_build_reply(1.0, 2.0))
    reply[9] = (reply[9] + 1) & 0xFF
    data = bytearray(reply)
    positions = decode_replies(data)
    assert positions == []


def test_decode_partial_no_consume() -> None:
    """不足 10 字节的半包保留在缓冲区。"""
    raw = _build_reply(1.0, 2.0)
    data = bytearray(raw[:7])
    assert decode_replies(data) == []
    assert len(data) == 7


def test_decode_clamps_to_travel_limit() -> None:
    """解码路径同样按 ±1000 限幅（原始值 1500 / -1500）。"""
    data = bytearray(_build_raw_reply(30000, -30000))
    positions = decode_replies(data)
    assert positions == [(1000.0, -1000.0)]


# ---- FakeSink / Fsm 适配 -------------------------------------------------
def _make_fsm() -> tuple[Fsm, FakeSink]:
    """构造一个接假串口的 ``Fsm``，绝不打开真实串口。"""
    sink = FakeSink()
    transport = SerialPortFSM(port="FAKE")
    transport.ser = sink
    return Fsm(transport), sink


def test_fsm_send_frame_matches_protocol() -> None:
    """适配层发出的帧与 ``encode_packet`` 逐字节一致。"""
    fsm, sink = _make_fsm()
    assert fsm.is_open()
    assert fsm.send(3.5, -2.25)
    assert sink.sent[-1] == encode_packet(3.5, -2.25)


def test_fsm_send_clamps_before_adapter() -> None:
    """±1500 由适配层先限幅到 ±1000，驱动层同样是 ±1000。"""
    fsm, sink = _make_fsm()
    assert fsm.send(1500.0, -1500.0)
    frame = sink.sent[-1]
    assert _signed16(frame[3], frame[4]) == 20000
    assert _signed16(frame[5], frame[6]) == -20000


def test_driver_clamps_to_travel_limit() -> None:
    """驱动 ``_build_frame`` 自身按已验证原工程的 ±1000 限幅。"""
    frame = SerialPortFSM._build_frame(1510.0, -1510.0)
    assert _signed16(frame[3], frame[4]) == 20000
    assert _signed16(frame[5], frame[6]) == -20000


def test_fsm_send_requires_open() -> None:
    """串口关闭时发送返回 False 且不产生帧。"""
    fsm, sink = _make_fsm()
    sink.close()
    assert not fsm.is_open()
    assert not fsm.send(1.0, 2.0)
    assert sink.sent == []


def test_fsm_roundtrip_callback() -> None:
    """FakeSink 注入回包后 ``receive`` 解析并触发普通回调。"""
    fsm, sink = _make_fsm()
    received: list[tuple[float, float]] = []
    fsm.on_actual_changed = received.append
    sink.push_rx(_build_reply(4.5, -3.5))
    positions = fsm.receive()
    assert positions == [(4.5, -3.5)]
    assert received == [(4.5, -3.5)]
    assert fsm.actual == (4.5, -3.5)
    assert fsm.has_actual


def test_receive_callback_error_propagates() -> None:
    """回调异常按原样上抛，不被吞掉、也不被误报成「解析失败」。"""
    fsm, sink = _make_fsm()
    calls: list[tuple[float, float]] = []

    def _boom(position: tuple[float, float]) -> None:
        calls.append(position)
        raise RuntimeError("回调故意失败")

    fsm.on_actual_changed = _boom
    sink.push_rx(_build_reply(1.5, 2.5))
    with pytest.raises(RuntimeError, match="回调故意失败"):
        fsm.receive()
    # 解析已成功（位置被记下、接收缓冲区已消费），异常确实来自回调。
    assert calls == [(1.5, 2.5)]
    assert fsm.actual == (1.5, 2.5)
    assert fsm.has_actual
    assert fsm._receive == b""


def test_receive_parse_error_still_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """解析失败仍按原口径记日志并返回 ``[]``，且不触发回调。"""
    fsm, sink = _make_fsm()
    received: list[tuple[float, float]] = []
    fsm.on_actual_changed = received.append

    def _broken(_data: bytes) -> list[tuple[float, float]]:
        raise ValueError("坏回包")

    monkeypatch.setattr(fsm_module, "decode_replies", _broken)
    sink.push_rx(_build_reply(1.0, 1.0))
    assert fsm.receive() == []
    assert received == []


def test_position_limit_single_source() -> None:
    """±1000 只在 ``types.POSITION_LIMIT`` 定义一次，编码/解码/存储/命令共用。"""
    from ao_shaping.tools.dual_spot_fsm import control, storage, types

    assert POSITION_LIMIT == 1000.0
    assert fsm_module.POSITION_LIMIT is types.POSITION_LIMIT
    assert control.POSITION_LIMIT is types.POSITION_LIMIT
    assert storage.POSITION_LIMIT is types.POSITION_LIMIT
    assert control._clamp(1e9) == POSITION_LIMIT
    assert control._clamp(-1e9) == -POSITION_LIMIT


# ---- PID --------------------------------------------------------------
class _FakeFsm:
    """假 ``Fsm``：只暴露 ``is_open`` / ``send``。"""

    def __init__(self) -> None:
        self.open = False
        self.sent: list[tuple[float, float]] = []

    def is_open(self) -> bool:
        return self.open

    def send(self, x: float, y: float) -> bool:
        if not self.open:
            return False
        self.sent.append((x, y))
        return True


def _make_control(**kwargs: object) -> tuple[ControlWorker, _FakeFsm]:
    open_flag = bool(kwargs.pop("open", True))
    ctrl = ControlWorker(**kwargs)  # type: ignore[arg-type]
    fsm = _FakeFsm()
    fsm.open = open_flag
    ctrl._fsm = fsm
    return ctrl, fsm


def _sample(
    group: int,
    a: tuple[float, float],
    b: tuple[float, float],
    valid_a: bool = True,
    valid_b: bool = True,
    processing_fps: float = 10.0,
) -> ControlSample:
    return ControlSample(
        group=group,
        a=a,
        b=b,
        valid_a=valid_a,
        valid_b=valid_b,
        processing_fps=processing_fps,
    )


def test_manual_send_requires_open() -> None:
    """未打开串口时手动发送无效。"""
    ctrl, fsm = _make_control(open=False)
    ctrl.manual_send((10.0, 20.0))
    assert fsm.sent == []


def test_manual_send() -> None:
    """手动发送成功会记录初始命令。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.manual_send((10.0, 20.0))
    assert fsm.sent == [(10.0, 20.0)]
    assert ctrl._have_command and ctrl._command == (10.0, 20.0)


def test_start_loop_requires_command() -> None:
    """缺少初始位置时闭环不启动。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.start_loop((0, 0), (0, 0), 0, 0, 0)
    assert not ctrl._loop


def test_pid_first_sample_uses_history_init() -> None:
    """首组样本把 previous/older 初始化为 error，故 first=second=0，只剩 I 项。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.manual_send((0.0, 0.0))
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=1.0, i=0.5, d=0.25)
    ctrl.process_sample(_sample(1, a=(0.0, 0.0), b=(2.0, 0.0)))
    # error=2，first=0，second=0，change = I*error/hz = 0.5*2/10 = 0.1
    assert fsm.sent[-1] == pytest.approx((0.1, 0.0))
    assert ctrl._command == pytest.approx((0.1, 0.0))


def test_pid_incremental_formula() -> None:
    """验证 C++ 增量式公式：change = P*first + I*error/hz + D*second*hz。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.manual_send((0.0, 0.0))
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=1.0, i=0.5, d=0.25)
    # error=2 -> 仅在 I 项上累加 0.1（见上一条测试）
    ctrl.process_sample(_sample(1, a=(0.0, 0.0), b=(2.0, 0.0)))
    # error=4：first=4-2=2，second=4-2*2+2=2
    # change = 1*2 + 0.5*4/10 + 0.25*2*10 = 2 + 0.2 + 5 = 7.2 -> 命令 7.3
    ctrl.process_sample(_sample(2, a=(0.0, 0.0), b=(4.0, 0.0)))
    assert fsm.sent[-1] == pytest.approx((7.3, 0.0))
    assert ctrl._command == pytest.approx((7.3, 0.0))
    assert ctrl._previous == (4.0, 0.0)
    assert ctrl._older == (2.0, 0.0)


def test_pid_ignores_old_groups() -> None:
    """分组号不递增（含回退）的样本被忽略。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.manual_send((0.0, 0.0))
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=1.0, i=0.0, d=0.0)
    ctrl.process_sample(_sample(5, a=(0.0, 0.0), b=(1.0, 0.0)))
    sent_before = len(fsm.sent)
    ctrl.process_sample(_sample(3, a=(0, 0), b=(9, 0)))
    assert len(fsm.sent) == sent_before


def test_invalid_sample_resets_history() -> None:
    """无效样本重置历史且不发命令，下一次重新初始化历史（只剩 I 项）。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.manual_send((0.0, 0.0))
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=1.0, i=0.5, d=0.0)
    ctrl.process_sample(_sample(1, a=(0, 0), b=(1, 0)))
    ctrl.process_sample(_sample(2, a=(0, 0), b=(1, 0), valid_a=False))
    assert ctrl._history is False
    sent_before = len(fsm.sent)
    ctrl.process_sample(_sample(3, a=(0, 0), b=(2, 0)))
    # 命令从无效样本前的 0.05 继续累加 I 项 0.1 -> 0.15
    assert fsm.sent[-1] == pytest.approx((0.15, 0.0))
    assert len(fsm.sent) == sent_before + 1


def test_send_failure_stops_loop() -> None:
    """发送失败会停止闭环并触发普通回调。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.manual_send((0.0, 0.0))
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=1.0, i=0.0, d=0.0)
    fsm.open = False
    stopped: list[str] = []
    ctrl.on_loop_stopped = stopped.append
    ctrl.process_sample(_sample(1, a=(0, 0), b=(1, 0)))
    assert not ctrl._loop
    assert stopped == ["快反串口发送失败，闭环已停止"]


def test_inhibit_gate_skips_send() -> None:
    """inhibit() 安全门抑制后续命令发送（与 cpp 的 m_runAllowed 一致）。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.manual_send((0.0, 0.0))
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=1.0, i=0.0, d=0.0)
    ctrl.inhibit()
    ctrl.process_sample(_sample(1, a=(0, 0), b=(1, 0)))
    assert fsm.sent == [(0.0, 0.0)]
    assert not ctrl._run_allowed


def test_error_limit_inhibits() -> None:
    """配置误差上限后，超限样本触发抑制且不发命令。"""
    ctrl, fsm = _make_control(open=True, error_limit=5.0)
    ctrl.manual_send((0.0, 0.0))
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=1.0, i=0.0, d=0.0)
    ctrl.process_sample(_sample(1, a=(0, 0), b=(10, 0)))
    assert fsm.sent == [(0.0, 0.0)]
    assert not ctrl._run_allowed


def test_two_camera_error() -> None:
    """双相机误差 = (B-refB) - (A-refA)。"""
    ctrl, fsm = _make_control(open=True, cameras=2)
    ctrl.manual_send((0.0, 0.0))
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=0.0, i=1.0, d=0.0)
    ctrl.process_sample(_sample(1, a=(1.0, 0.0), b=(3.0, 0.0), processing_fps=1.0))
    # 首组 change = I*error/hz = 1*2/1 = 2
    assert fsm.sent[-1] == pytest.approx((2.0, 0.0))


def test_single_camera_error() -> None:
    """单相机误差 = (A-refA)，B 不参与。"""
    ctrl, fsm = _make_control(open=True, cameras=1)
    ctrl.manual_send((0.0, 0.0))
    ctrl.start_loop((1.0, 0.0), (0.0, 0.0), p=0.0, i=1.0, d=0.0)
    ctrl.process_sample(_sample(1, a=(3.0, 0.0), b=(999.0, 0.0), processing_fps=1.0))
    assert fsm.sent[-1] == pytest.approx((2.0, 0.0))


def test_command_clamped_to_limit() -> None:
    """累计命令被限制在 ±1000。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.manual_send((0.0, 0.0))
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=0.0, i=1.0, d=0.0)
    ctrl.process_sample(_sample(1, a=(0, 0), b=(2000, 0), processing_fps=1.0))
    assert fsm.sent[-1] == pytest.approx((1000.0, 0.0))


# ---- 误差定义单一实现（control 与 GUI 共用）----------------------------
@pytest.mark.parametrize(
    ("a", "b", "ref_a", "ref_b"),
    [
        ((12.5, -3.25), (7.5, 4.75), (1.0, 2.0), (3.0, -1.5)),
        ((-0.5, 0.0), (0.0, -0.5), (0.0, 0.0), (0.0, 0.0)),
        ((1e-9, 2.5), (3.5, 1e-9), (-2.0, 4.0), (4.0, -2.0)),
    ],
)
def test_compute_error_matches_inline_definitions(
    a: tuple[float, float],
    b: tuple[float, float],
    ref_a: tuple[float, float],
    ref_b: tuple[float, float],
) -> None:
    """``compute_error`` 与两处原内联公式逐位一致（双相机 / 单相机）。"""
    assert compute_error(a, b, ref_a, ref_b, dual=True) == (
        b[0] - ref_b[0] - (a[0] - ref_a[0]),
        b[1] - ref_b[1] - (a[1] - ref_a[1]),
    )
    assert compute_error(a, b, ref_a, ref_b, dual=False) == (
        a[0] - ref_a[0],
        a[1] - ref_a[1],
    )


def test_compute_error_single_camera_ignores_b() -> None:
    """单相机分支不读 ``b`` / ``reference_b``（NaN 也不会污染误差）。"""
    nan = float("nan")
    assert compute_error((5.0, -2.0), (nan, nan), (1.0, 1.0), (nan, nan), dual=False) == (
        4.0,
        -3.0,
    )


def test_process_sample_dual_error_matches_compute_error() -> None:
    """闭环双相机分支的首组命令严格由 ``compute_error`` 决定。"""
    ctrl, fsm = _make_control(open=True, cameras=2)
    ctrl.manual_send((0.0, 0.0))
    ref_a, ref_b = (10.0, -5.0), (-2.0, 3.0)
    ctrl.start_loop(ref_a, ref_b, p=0.0, i=1.0, d=0.0)
    sample = _sample(1, a=(11.0, -4.5), b=(-1.5, 2.0), processing_fps=10.0)
    ctrl.process_sample(sample)
    error = compute_error(sample.a, sample.b, ref_a, ref_b, dual=True)
    # 首组 first=second=0，change = I*error/hz = error/10
    assert ctrl._command == pytest.approx((error[0] / 10.0, error[1] / 10.0))


def test_process_sample_single_error_matches_compute_error() -> None:
    """闭环单相机分支的首组命令严格由 ``compute_error`` 决定。"""
    ctrl, fsm = _make_control(open=True, cameras=1)
    ctrl.manual_send((0.0, 0.0))
    ref_a = (10.0, -5.0)
    ctrl.start_loop(ref_a, (0.0, 0.0), p=0.0, i=1.0, d=0.0)
    sample = _sample(1, a=(11.0, -4.5), b=(1e6, 1e6), processing_fps=10.0)
    ctrl.process_sample(sample)
    error = compute_error(sample.a, sample.b, ref_a, (0.0, 0.0), dual=False)
    assert ctrl._command == pytest.approx((error[0] / 10.0, error[1] / 10.0))



# ---- 快反软行程限制（对齐原工程 looplimits / controlworker）---------------
def test_set_loop_limits_validates_and_applies() -> None:
    """合法限制被应用；非法限制返回中文原因且保持原值。"""
    ctrl, _ = _make_control(open=True)
    assert ctrl.set_loop_limits(LoopLimits(max_step=0.0)) == "每次迭代最大增量必须是有限正数"
    assert ctrl.loop_limits == LoopLimits()
    limits = LoopLimits(max_step=5.0, min_x=-10.0, max_x=10.0, min_y=-20.0, max_y=20.0)
    assert ctrl.set_loop_limits(limits) is None
    assert ctrl.loop_limits == limits


def test_manual_send_clamps_to_soft_limits() -> None:
    """worker 层最后一道防线：越界手动值钳到软边界后下发（与原工程 manualSend 一致）。"""
    ctrl, fsm = _make_control(open=True)
    assert ctrl.set_loop_limits(LoopLimits(min_x=-10.0, max_x=10.0, min_y=-20.0, max_y=20.0)) is None
    ctrl.manual_send((1500.0, -1500.0))
    assert fsm.sent == [(10.0, -20.0)]
    assert ctrl._command == (10.0, -20.0)


def test_start_loop_rejected_when_command_outside_limits() -> None:
    """当前指令位置不在软边界内时拒绝启动闭环（避免首步大跳变）。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.manual_send((50.0, 0.0))
    assert ctrl.set_loop_limits(LoopLimits(min_x=-10.0, max_x=10.0, min_y=-10.0, max_y=10.0)) is None
    stopped: list[str] = []
    ctrl.on_loop_stopped = stopped.append
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=0.0, i=0.0, d=0.0)
    assert not ctrl._loop
    assert fsm.sent == [(50.0, 0.0)]
    assert stopped == ["快反限制与当前位置不匹配，已拒绝启动闭环"]


def test_set_loop_limits_rejected_while_loop_running() -> None:
    """闭环运行中当前指令在新边界外时拒绝更新限制（与原工程 setLimits 一致）。"""
    ctrl, _ = _make_control(open=True)
    ctrl.manual_send((50.0, 0.0))
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=0.0, i=0.0, d=0.0)
    assert ctrl._loop
    narrower = LoopLimits(min_x=-10.0, max_x=10.0, min_y=-10.0, max_y=10.0)
    assert ctrl.set_loop_limits(narrower) == "闭环运行中当前指令位置不在新边界内"
    assert ctrl.loop_limits == LoopLimits()


def test_process_sample_honours_max_step() -> None:
    """闭环每帧先按 max_step 限幅再收敛边界；PID 公式本身未改动。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.manual_send((0.0, 0.0))
    assert ctrl.set_loop_limits(LoopLimits(max_step=1.0, min_x=-100.0, max_x=100.0, min_y=-100.0, max_y=100.0)) is None
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=0.0, i=1.0, d=0.0)
    # hz=1，首组 change = I*error = 50；默认不限步时命令 = 50，这里被 max_step=1 限到 1。
    ctrl.process_sample(_sample(1, a=(0.0, 0.0), b=(50.0, 0.0), processing_fps=1.0))
    assert fsm.sent[-1] == pytest.approx((1.0, 0.0))


def test_process_sample_default_limits_keep_1000_clamp() -> None:
    """默认限制下闭环命令仍饱和在 ±1000（旧行为不变）。"""
    ctrl, fsm = _make_control(open=True)
    ctrl.manual_send((0.0, 0.0))
    ctrl.start_loop((0.0, 0.0), (0.0, 0.0), p=0.0, i=1.0, d=0.0)
    ctrl.process_sample(_sample(1, a=(0.0, 0.0), b=(1e6, -1e6), processing_fps=1.0))
    assert fsm.sent[-1] == pytest.approx((1000.0, -1000.0))
