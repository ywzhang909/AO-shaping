"""Timing-module tests: need the physical serial link (TM == SerialPortFSM, COM3).

Gated by ``--hardware`` rather than a blanket skip: a ``pytest.mark.skip``
cannot be overridden, so these could never run anywhere, including the lab's
hardware job.
"""
import pytest

from ao_shaping.drivers.tm import TM

import serial
import time

pytestmark = pytest.mark.hardware


def test_serial():
    ser = serial.Serial(timeout=0.5)
    ser.port = 'COM3'
    ser.baudrate = 921600
    ser.bytesize = serial.EIGHTBITS
    ser.parity = serial.PARITY_NONE    
    ser.stopbits = serial.STOPBITS_ONE

    ser.open()

    send_msg = bytes([0x01])
    ser.write(send_msg)
    time.sleep(0.1)
    response = ser.read(1)
    print(response)
    assert response == send_msg, f"Expected {send_msg.hex()}, got {response.hex()}"

    ser.close()


def test_pack_position_xy():
    """Test the pack_position_xy method"""
    # Test normal values
    result = TM._pack_position_xy(8.0, 16.0)
    expected = bytes([0x00, 0x08, 0x00, 0x10])  # 1 urad/LSB: 8, 16 → 0x0008, 0x0010
    assert result == expected, f"Expected {expected.hex()}, got {result.hex()}"

    # Test negative values
    result = TM._pack_position_xy(-8.0, -16.0)
    # -8.0 / 1.0 = -8 = 0xFFF8 in 16-bit two's complement
    # -16.0 / 1.0 = -16 = 0xFFF0 in 16-bit two's complement
    expected = bytes([0xFF, 0xF8, 0xFF, 0xF0])  # Big-endian format
    assert result == expected, f"Expected {expected.hex()}, got {result.hex()}"
    
    print("All pack_position_xy tests passed!")

def test_build_frame():
    """Test the _build_frame method"""
    # Test normal values
    frame = TM._build_frame(8.0, 16.0)
    expected_header = bytes([0x7E, 0xE7, 0x01])
    expected_position = bytes([0x00, 0x08, 0x00, 0x10])  # X=8, Y=16（1 urad/LSB）
    # 字节 8~11 = 软限位半幅 24000（0x5DC0），字节 12 保留 0x00。
    expected_zeros = bytes([0x5D, 0xC0, 0x5D, 0xC0, 0x00])
    
    assert frame[0:3] == expected_header, f"Header mismatch: expected {expected_header.hex()}, got {frame[0:3].hex()}"
    assert frame[3:7] == expected_position, f"Position data mismatch: expected {expected_position.hex()}, got {frame[3:7].hex()}"
    assert frame[7:12] == expected_zeros, f"Zero padding mismatch: expected {expected_zeros.hex()}, got {frame[7:12].hex()}"
    
    # Verify checksum
    checksum = (~(sum(frame[2:12])) & 0xFF)
    assert frame[12] == checksum, f"Checksum mismatch: expected {checksum:02X}, got {frame[12]:02X}"
    
    print("All _build_frame tests passed!")

def test_range_limiting():
    """Test range limiting functionality"""
    # Test values within range
    frame = TM._build_frame(100.0, -100.0)
    print(frame)
    # Should not be modified
    assert frame[3:7] == TM._pack_position_xy(100.0, -100.0)

    print("All range limiting tests passed!")


def test_port_list():
    print(TM.list_port())

def test_tm():
    x, y = (0, -100)
    # position = (0, -420)
    # position = (412, 389)
    with TM("COM3") as tm:
        tm.send(x, y)
        ret_frame = tm.wait_rx()
        # bin to hex
        valid, checksum = tm.validate_received_data(ret_frame)
        assert valid, f"Invalid frame: {ret_frame.hex()}, checksum: {checksum:02X}"
        
        valid, ret_x, ret_y = tm.parse_position_data(ret_frame)
        assert valid, f"Invalid position data: {ret_frame.hex()}"
        assert (ret_x-x) < 1 and (ret_y-y) < 1, f"Expected {x}, {y}, got {ret_x}, {ret_y}"
