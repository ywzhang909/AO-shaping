"""全链路离线测试：模拟相机 + 假串口，采集→暗场→阈值→质心→PID→记录→存储。

不访问任何硬件，也不打开真实串口；``FakeSink`` 注入 ``SerialPortFSM.ser``，
``SimulatedCamera`` 替代真实 CCD。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from ao_shaping.drivers.tm.serial_port_fsm import SerialPortFSM
from ao_shaping.tools.dual_spot_fsm.__main__ import (
    _evaluate,
    _build_simulated_cameras,
    run_selfcheck,
)
from ao_shaping.tools.dual_spot_fsm.acquisition import AcquisitionWorker
from ao_shaping.tools.dual_spot_fsm.control import ControlWorker
from ao_shaping.tools.dual_spot_fsm.fsm import FakeSink, Fsm, SEND_LENGTH
from ao_shaping.tools.dual_spot_fsm.processing import Processor
from ao_shaping.tools.dual_spot_fsm.storage import Storage, POSITION_HEADER
from ao_shaping.tools.dual_spot_fsm.types import AcquisitionSettings

_WIDTH = 200


def _run_chain(
    cameras: int, frames: int, storage: Storage, width: int = _WIDTH
) -> dict:
    """跑一次完整链路（采集→处理→PID→假串口），结束后写存储文件。"""
    height = width
    sink = FakeSink()
    transport = SerialPortFSM(port="FAKE")
    transport.ser = sink
    fsm = Fsm(transport)

    commands: list[tuple[float, float]] = []
    control = ControlWorker(fsm=fsm, cameras=cameras)
    control.on_command_sent = lambda pos: commands.append(pos)

    results = []
    warnings: list[str] = []
    proc = Processor(
        on_result=results.append,
        on_control_sample=control.process_sample,
        on_warning=warnings.append,
    )
    # Processor 队列按设计「最多 2 组、满则丢最旧」(README 偏差表 #9)，而容器里
    # _hotpath_cython 缺席 → 质心走纯 Python 回退，比 SimulatedCamera 的瞬时出帧
    # 慢几个数量级；run() 的 idle_sleep_s 只节流"无帧可取"的空转，配对一旦全速
    # 到达就照常 ~kHz 入队，4..N 组被整队丢掉 (CI 实测 results 停在 3)。
    # 本测试锁功能接线而非实时帧率 ⇒ 在配对回调里做显式背压: 未消化到只剩 1 组
    # 在队就不放行下一组, 「丢组」因此恢复为真缺陷信号。
    enqueued = 0

    def _paced_pair(a, b):
        nonlocal enqueued
        proc.enqueue(a, a if b is None else b)
        enqueued += 1
        deadline = time.monotonic() + 10.0
        while len(results) < enqueued - 1 and time.monotonic() < deadline:
            time.sleep(0.01)

    worker = AcquisitionWorker(
        on_pair_ready=_paced_pair,
        on_warning=warnings.append,
    )

    sims = _build_simulated_cameras(cameras, width, height)
    settings = AcquisitionSettings(
        width=width, height=height, exposure_us=1000.0, simulate=True
    )
    worker.open_cameras(settings, cameras=sims)

    ref = (width / 2.0, height / 2.0)
    control.manual_send((0.0, 0.0))
    control.start_loop(ref, ref, p=0.5, i=0.1, d=0.05)

    done = worker.run(max_groups=frames)
    # 等处理线程消化完所有入队帧，避免 shutdown 丢弃未处理的队列。
    drain_deadline = time.monotonic() + 5.0
    while len(results) < done + 1 and time.monotonic() < drain_deadline:
        time.sleep(0.01)
    worker.close_cameras()
    control.close_port()
    proc.shutdown()

    single = cameras == 1
    if results:
        last = results[-1]
        storage.save_centroid(
            last.a.centroid,
            last.b.centroid if not single else None,
            (width, height),
            single_camera=single,
        )
    storage.create_position_file("Position_selfcheck.txt")
    for r in results:
        valid = r.a.valid and (r.b.valid or single)
        storage.append_position_row(
            "Position_selfcheck.txt",
            r.group,
            r.a.centroid,
            r.b.centroid if not single else r.a.centroid,
            0.0,
            0.0,
            valid,
        )

    return {
        "cameras": cameras,
        "frames": frames,
        "done": done,
        "results": results,
        "commands": commands,
        "sent": list(sink.sent),
        "warnings": warnings,
    }


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("cameras", [1, 2])
def test_full_chain_offline(cameras: int, tmp_path: Path) -> None:
    """1 机与 2 机全链路：采集→配对→质心→PID→存储，均无硬件。"""
    frames = 8
    storage = Storage(str(tmp_path))
    outcome = _run_chain(cameras, frames, storage)

    assert outcome["done"] == frames
    # open_cameras 的初始 trigger 比 run 多产出 1 组。
    assert len(outcome["results"]) == outcome["done"] + 1
    for result in outcome["results"]:
        assert result.a.valid
        if cameras > 1:
            assert result.b.valid
        else:
            assert result.b.centroid == result.a.centroid

    # 质心落在画面内且随运动偏离初始中心。
    last = outcome["results"][-1]
    assert 0 < last.a.centroid[0] < _WIDTH
    assert 0 < last.a.centroid[1] < _WIDTH
    assert last.a.centroid[0] > _WIDTH / 2.0

    # 闭环命令：manual_send 1 条 + 每组至少 1 条，均在协议软限位 ±24000 内。
    loop_commands = outcome["commands"][1:]
    assert len(loop_commands) >= frames
    for x, y in loop_commands:
        assert abs(x) <= 24000.0
        assert abs(y) <= 24000.0

    # 假串口每帧 13 字节，与命令条数一致。
    assert outcome["sent"]
    assert all(len(frame) == SEND_LENGTH for frame in outcome["sent"])
    assert len(outcome["sent"]) == len(outcome["commands"])

    # Centroid.txt：尺寸 + A 行 + B 行（单相机 B 行 = A 行）。
    centroid_lines = _read_lines(storage.upc_path("Centroid.txt"))
    assert centroid_lines[0].split() == [str(_WIDTH), str(_WIDTH)]
    assert len(centroid_lines) == 3

    # 位置文件：表头 + 全部结果行，行数正确，valid 列均为 1。
    pos_path = storage.save_data_path("Position_selfcheck.txt")
    pos_lines = _read_lines(pos_path)
    assert pos_lines[0] == POSITION_HEADER.rstrip("\n")
    assert len(pos_lines) == 1 + len(outcome["results"])
    for row in pos_lines[1:]:
        tokens = row.split()
        assert len(tokens) == 8
        assert tokens[7] == "1"

    assert not outcome["warnings"]


@pytest.mark.parametrize("cameras", [1, 2])
def test_selfcheck_cli_passes(cameras: int) -> None:
    """CLI 自检逻辑在 1 机与 2 机下均应判定 PASS。"""
    outcome = run_selfcheck(cameras, frames=6, width=_WIDTH)
    checks = _evaluate(outcome)
    assert all(ok for ok, _ in checks), [
        desc for ok, desc in checks if not ok
    ]
    assert outcome["done"] == 6
    assert len(outcome["results"]) == outcome["done"] + 1
