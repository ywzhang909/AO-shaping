"""CaptureRoundWriter 的离线测试: 同步/协程投递、背压、原子落盘、失败抛错.

不触碰任何硬件: 全部用临时目录与 numpy 数组.
"""
from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from ao_shaping.utils.slm.round_writer import CaptureRoundWriter


def test_submit_close_persists_content(tmp_path: Path) -> None:
    """同步投递 + close 后, npz 内容与提交的数组一致."""
    writer = CaptureRoundWriter()
    payload = dict(
        raw_frames=np.ones((2, 3, 4), np.uint16),
        model_phase=np.zeros((2, 2)),
    )
    writer.submit(tmp_path / "capture_0000.npz", payload)
    writer.close()

    with np.load(tmp_path / "capture_0000.npz") as saved:
        assert np.array_equal(saved["raw_frames"], payload["raw_frames"])
        assert np.array_equal(saved["model_phase"], payload["model_phase"])


def test_failed_write_is_raised_by_close_not_swallowed(tmp_path: Path) -> None:
    """目标路径是目录时 savez 失败, close 必须抛出而非静默."""
    writer = CaptureRoundWriter()
    (tmp_path / "capture_0000.npz").mkdir()  # 目录占位, 写盘必失败
    writer.submit(tmp_path / "capture_0000.npz", dict(raw_frames=np.zeros((1, 1, 1))))

    with pytest.raises(OSError):
        writer.close()


def test_workers_one_keeps_submission_order(tmp_path: Path) -> None:
    """workers=1 时写入顺序与提交顺序一致."""
    writer = CaptureRoundWriter(workers=1)
    for index in range(3):
        writer.submit(
            tmp_path / f"capture_{index:04d}.npz",
            dict(raw_frames=np.full((1, 1, 1), index, np.uint16)),
        )
    writer.close()

    for index in range(3):
        with np.load(tmp_path / f"capture_{index:04d}.npz") as saved:
            assert int(saved["raw_frames"][0, 0, 0]) == index


def test_parallel_workers_complete_all_rounds(tmp_path: Path) -> None:
    """workers>1 并行压缩, 各轮独立无顺序依赖, 全部落盘."""
    writer = CaptureRoundWriter(workers=4)
    for index in range(6):
        writer.submit(
            tmp_path / f"capture_{index:04d}.npz",
            dict(raw_frames=np.full((1, 1, 1), index, np.uint16)),
        )
    writer.close()

    for index in range(6):
        with np.load(tmp_path / f"capture_{index:04d}.npz") as saved:
            assert int(saved["raw_frames"][0, 0, 0]) == index


def test_atomic_write_leaves_no_temp_file(tmp_path: Path) -> None:
    """成功落盘后不残留 .tmp 半成品."""
    writer = CaptureRoundWriter()
    writer.submit(tmp_path / "capture_0000.npz", dict(raw_frames=np.zeros((1, 1, 1))))
    writer.close()

    assert (tmp_path / "capture_0000.npz").is_file()
    assert not (tmp_path / "capture_0000.npz.tmp").exists()


def test_failed_write_leaves_no_temp_file(tmp_path: Path) -> None:
    """失败落盘只留「缺失 npz」, 不残留 .tmp 半成品."""
    writer = CaptureRoundWriter()
    (tmp_path / "capture_0000.npz").mkdir()
    writer.submit(tmp_path / "capture_0000.npz", dict(raw_frames=np.zeros((1, 1, 1))))
    with pytest.raises(OSError):
        writer.close()

    assert not (tmp_path / "capture_0000.npz.tmp").exists()


def test_submit_backpressures_when_queue_full(tmp_path: Path) -> None:
    """队列满时 submit 背压阻塞, 不丢轮、不无限占内存."""
    writer = CaptureRoundWriter(workers=1, max_pending=1)
    release = threading.Event()
    # 访问静态方法得到其底层函数; 还原时需重新包成 staticmethod, 否则
    # 会被当作实例方法绑定 self.
    original = CaptureRoundWriter._write_atomic

    def slow_write(path: Path, payload: dict) -> None:
        release.wait(timeout=5)
        original(path, payload)

    CaptureRoundWriter._write_atomic = staticmethod(slow_write)
    try:
        # a 被 worker 取走并阻塞在 slow_write; b 填满队列; c 必须阻塞.
        writer.submit(tmp_path / "a.npz", dict(raw_frames=np.zeros((1, 1, 1))))
        time.sleep(0.1)  # 等 worker 取走 a
        writer.submit(tmp_path / "b.npz", dict(raw_frames=np.zeros((1, 1, 1))))

        c_done = threading.Event()

        def submit_c() -> None:
            writer.submit(tmp_path / "c.npz", dict(raw_frames=np.zeros((1, 1, 1))))
            c_done.set()

        thread = threading.Thread(target=submit_c)
        thread.start()
        assert not c_done.wait(timeout=0.3), "队列满时 submit 应背压阻塞"

        release.set()
        thread.join(timeout=5)
        assert c_done.is_set()
        writer.close()
        assert (tmp_path / "a.npz").is_file()
        assert (tmp_path / "b.npz").is_file()
        assert (tmp_path / "c.npz").is_file()
    finally:
        CaptureRoundWriter._write_atomic = staticmethod(original)


def test_close_is_idempotent(tmp_path: Path) -> None:
    """close 可重复调用, 只排空一次, 无异常."""
    writer = CaptureRoundWriter()
    writer.submit(tmp_path / "a.npz", dict(raw_frames=np.zeros((1, 1, 1))))
    writer.close()
    writer.close()  # 不应抛异常
    assert (tmp_path / "a.npz").is_file()


def test_submit_after_close_raises(tmp_path: Path) -> None:
    writer = CaptureRoundWriter()
    writer.close()
    with pytest.raises(RuntimeError):
        writer.submit(tmp_path / "a.npz", dict(raw_frames=np.zeros((1, 1, 1))))


def test_context_manager_raises_on_write_failure(tmp_path: Path) -> None:
    """with 块内写盘失败, 退出时抛出."""
    (tmp_path / "capture_0000.npz").mkdir()
    with pytest.raises(OSError):
        with CaptureRoundWriter() as writer:
            writer.submit(tmp_path / "capture_0000.npz", dict(raw_frames=np.zeros((1, 1, 1))))


def test_context_manager_preserves_original_exception(tmp_path: Path) -> None:
    """已有原始异常时, 后台落盘失败仅记日志, 不掩盖原异常."""
    (tmp_path / "capture_0000.npz").mkdir()
    original = ValueError("采集阶段失败")
    with pytest.raises(ValueError, match="采集阶段失败"):
        with CaptureRoundWriter() as writer:
            writer.submit(tmp_path / "capture_0000.npz", dict(raw_frames=np.zeros((1, 1, 1))))
            raise original


@pytest.mark.asyncio
async def test_async_submit_aclose_persists(tmp_path: Path) -> None:
    """协程投递 + aclose 落盘, 内容一致."""
    async with CaptureRoundWriter() as writer:
        await writer.submit_async(
            tmp_path / "capture_0000.npz",
            dict(raw_frames=np.ones((2, 2), np.uint16)),
        )

    with np.load(tmp_path / "capture_0000.npz") as saved:
        assert np.array_equal(saved["raw_frames"], np.ones((2, 2), np.uint16))


@pytest.mark.asyncio
async def test_async_gather_parallel_submits(tmp_path: Path) -> None:
    """gather 并发投递多轮, 全部落盘 (协程级并行 + worker 线程池)."""
    async with CaptureRoundWriter(workers=3) as writer:
        await asyncio.gather(*[
            writer.submit_async(
                tmp_path / f"capture_{index:04d}.npz",
                dict(raw_frames=np.full((1, 1, 1), index, np.uint16)),
            )
            for index in range(5)
        ])

    for index in range(5):
        with np.load(tmp_path / f"capture_{index:04d}.npz") as saved:
            assert int(saved["raw_frames"][0, 0, 0]) == index


@pytest.mark.asyncio
async def test_async_failed_write_raised_by_aclose(tmp_path: Path) -> None:
    """协程写盘失败, aclose (经 __aexit__) 抛出."""
    (tmp_path / "capture_0000.npz").mkdir()
    with pytest.raises(OSError):
        async with CaptureRoundWriter() as writer:
            await writer.submit_async(tmp_path / "capture_0000.npz", dict(raw_frames=np.zeros((1, 1, 1))))


def test_invalid_workers_rejected() -> None:
    with pytest.raises(ValueError):
        CaptureRoundWriter(workers=0)
    with pytest.raises(ValueError):
        CaptureRoundWriter(max_pending=0)
    with pytest.raises(ValueError):
        CaptureRoundWriter(compresslevel=10)


def test_compresslevel_one_writes_valid_npz(tmp_path: Path) -> None:
    """transfer 的非默认级别走手工 zip 路径, 仍须完整落盘且不留 .tmp."""
    target = tmp_path / "sample_0000.npz"
    payload = dict(raw_frames=np.arange(12, dtype=np.uint16).reshape(3, 4))
    with CaptureRoundWriter(compresslevel=1) as writer:
        writer.submit(target, payload)

    assert target.exists()
    assert not (tmp_path / "sample_0000.npz.tmp").exists()
    with np.load(target) as saved:
        np.testing.assert_array_equal(saved["raw_frames"], payload["raw_frames"])
