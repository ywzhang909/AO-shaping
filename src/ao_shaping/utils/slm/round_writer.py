"""采集轮次 npz 后台落盘器: 把「一轮采集」的压缩写盘从硬件窗口剥离.

对应工作流: **SLM 发相位 → CCD 探测 → 保存这一轮数据**.
本模块只负责「保存」这一环, 发相位与探测由调用方在硬件窗口内完成;
调用方采集完立即 :meth:`CaptureRoundWriter.submit` 入队即返回,
压缩与写盘交由后台 worker 完成, 与下一轮 SLM settle / 采集重叠,
从而最大程度减少硬件占用.

设计目标
--------
1. **最大程度减少硬件占用**
   ``submit()`` 入队即返回 (队列有界时仅在满时背压阻塞), 压缩写盘在后台
   worker 完成; 硬件窗口 (发相位 → 采集) 内零压缩阻塞.

2. **确保成功**
   - 队列有界 (背压): 磁盘变慢拖慢会话, 不无限增长内存、不丢轮;
   - 写盘走 ``.tmp`` + ``os.replace`` 原子落盘: 半成品不会被 ``*.npz``
     扫描误读为完整数据, 崩溃只留下「缺失 npz」这一可判定的失败形态;
   - ``close()`` 排空全部后台写并汇总抛出首个失败: 落盘失败绝不静默,
     也不会被上下文管理器的原异常掩盖.

3. **协程并行**
   - 多 worker 线程并发压缩 (zlib 在压缩时释放 GIL, 线程级真并行);
   - 提供 ``submit_async`` / ``aclose``, 经 :func:`asyncio.to_thread`
     协程级调度: 异步采集循环可并发投递多轮而不阻塞事件循环,
     多轮压缩在 worker 线程池中并行执行.

合并自 :class:`~ao_shaping.tools.slm.transfer.validate._CaptureWriter`
与 :class:`~ao_shaping.tools.slm.transfer.capture._DatasetWriter` 两份
重复实现, 统一为单一契约, 供 phase_speed / transfer / calibration /
scripts 共用.
"""
from __future__ import annotations

import asyncio
import os
import queue
import threading
from pathlib import Path
from typing import Any

import numpy as np

from loguru import logger


class CaptureRoundWriter:
    """有界背压 + 多 worker 并行压缩 + 原子落盘 + close 汇总抛错的后台 npz 写器.

    典型用法 (同步, 硬件窗口后落盘)
    --------------------------------
    一轮采集 = SLM 发相位 → CCD 探测 → 保存该轮数据。``submit()`` 入队即返回,
    压缩写盘在后台完成, 与下一轮的 SLM settle / 采集重叠, 硬件窗口内零压缩阻塞:

    .. code-block:: python

        from pathlib import Path
        from ao_shaping.utils.slm.round_writer import CaptureRoundWriter

        out_dir = Path("data/shape_trials/r01")
        rounds = [(phase, out_dir / f"capture_{i:04d}.npz")
                  for i, phase in enumerate(phases)]

        with CaptureRoundWriter(workers=2) as writer:
            for phase, path in rounds:
                slm.display_phase(phase)          # 硬件窗口: 发相位
                frames = cam.capture_frames()     # 硬件窗口: CCD 探测
                # 入队即返回, 压缩写盘交后台 worker; 与下一轮 settle 重叠
                writer.submit(path, {"frames": frames, "phase": phase})
        # with 退出: 硬件已释放, close 排空全部后台写并抛错 (压缩不在实验窗口)

    典型用法 (协程并行)
    -------------------
    异步采集循环可用 ``submit_async`` 并发投递多轮, ``aclose`` 排空;
    多轮压缩在 worker 线程池中并行执行, 不阻塞事件循环:

    .. code-block:: python

        import asyncio
        from ao_shaping.utils.slm.round_writer import CaptureRoundWriter

        async with CaptureRoundWriter(workers=2) as writer:
            tasks = [
                writer.submit_async(path, {"frames": frames})
                for path, frames in round_payloads
            ]
            await asyncio.gather(*tasks)   # 协程级并发投递
        # aclose 排空; 任一轮落盘失败, 退出时抛出

    ``workers=1`` (默认) 保持写入顺序, 与既有 ``_CaptureWriter`` 行为一致;
    ``workers>1`` 启用并行压缩, 写入顺序不再保证 (各轮 npz 互相独立, 无顺序依赖).
    """

    #: 队列默认容量: 超过后 ``submit`` 阻塞等最老的一轮落盘 (背压).
    DEFAULT_MAX_PENDING = 3

    #: 停止哨兵: 投递给 worker 令其退出.
    _STOP: Any = object()

    def __init__(
        self,
        *,
        workers: int = 1,
        max_pending: int = DEFAULT_MAX_PENDING,
        compresslevel: int = 6,
    ) -> None:
        """初始化后台写器并启动 ``workers`` 个消费线程.

        Args:
            workers: 并发压缩的 worker 线程数; ``>= 1``. ``1`` 保序, ``>1`` 并行.
            max_pending: 队列容量; ``>= 1``. 满时 ``submit`` 背压阻塞.
            compresslevel: zlib 压缩级别 (0..9). ``6`` 走 ``np.savez_compressed``
                (逐位等价旧路径); 其他级别走手工 zip 路径, 例如 transfer 的
                640 MB payload 用 ``1`` 比 ``6`` 快约 4× 而体积仅差 2%.

        Raises:
            ValueError: ``workers`` / ``max_pending`` 小于 1, 或 ``compresslevel``
                不在 0..9.
        """
        if workers < 1:
            raise ValueError("workers 必须 >= 1")
        if max_pending < 1:
            raise ValueError("max_pending 必须 >= 1")
        if not 0 <= compresslevel <= 9:
            raise ValueError("compresslevel 必须在 0..9")
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_pending)
        self._compresslevel = compresslevel
        self._errors: list[tuple[Path, Exception]] = []
        self._closed = False
        self._workers: list[threading.Thread] = [
            threading.Thread(
                target=self._run,
                name=f"round-writer-{index}",
                daemon=True,
            )
            for index in range(workers)
        ]
        for thread in self._workers:
            thread.start()

    # ------------------------------------------------------------------ #
    # 同步接口
    # ------------------------------------------------------------------ #
    def submit(self, path: Path, payload: dict[str, Any]) -> None:
        """投递一轮 npz 落盘; 队列满时背压阻塞, 否则立即返回.

        Args:
            path: 目标 npz 路径 (``.npz`` 后缀可选, 写盘不补后缀).
            payload: 数组键值对, 直接传给 ``np.savez_compressed``.
                **投递后调用方不得再修改数组** (worker 持有引用直至写盘完成).

        Raises:
            RuntimeError: 写器已关闭后仍尝试投递.
        """
        if self._closed:
            raise RuntimeError("CaptureRoundWriter 已关闭, 不能再 submit")
        # 有界队列: 满时 put 阻塞, 形成背压, 不丢轮、不无限占内存.
        self._queue.put((Path(path), payload))

    def close(self) -> None:
        """排空全部后台写, 等待所有 worker 退出, 汇总抛出首个失败.

        幂等: 重复调用只排空一次. 无失败时静默返回.
        """
        if self._closed:
            return
        self._closed = True
        # 每个 worker 投递一个哨兵, 令其退出消费循环.
        for _ in self._workers:
            self._queue.put(self._STOP)
        for thread in self._workers:
            thread.join()
        if self._errors:
            path, exc = self._errors[0]
            logger.error("后台 npz 落盘失败 (共 {} 轮): {}", len(self._errors), path)
            raise exc

    # ------------------------------------------------------------------ #
    # 协程接口
    # ------------------------------------------------------------------ #
    async def submit_async(self, path: Path, payload: dict[str, Any]) -> None:
        """协程级投递: 经 :func:`asyncio.to_thread` 委托 :meth:`submit`.

        多轮可经 :func:`asyncio.gather` 并发投递; 队列满时该协程 await
        背压, 不阻塞事件循环, 压缩在 worker 线程池并行执行.
        """
        await asyncio.to_thread(self.submit, path, payload)

    async def aclose(self) -> None:
        """协程级排空: 经 :func:`asyncio.to_thread` 委托 :meth:`close`.

        失败时抛出首个后台写异常.
        """
        await asyncio.to_thread(self.close)

    # ------------------------------------------------------------------ #
    # 上下文管理
    # ------------------------------------------------------------------ #
    def __enter__(self) -> "CaptureRoundWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        """退出时排空; 已有原始异常时保留原异常, 否则抛出后台写失败."""
        try:
            self.close()
        except Exception:  # policy: 已有原始异常时只记后台落盘失败不掩盖; 无原始异常则原样上抛
            if exc_type is not None:
                # 采集/会话已异常: 后台落盘失败仅记日志, 不掩盖原始异常.
                logger.warning("后台 npz 落盘失败 (已有原始异常, 保留原异常)", exc_info=True)
            else:
                raise
        return False

    async def __aenter__(self) -> "CaptureRoundWriter":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        try:
            await self.aclose()
        except Exception:  # policy: 已有原始异常时只记后台落盘失败不掩盖; 无原始异常则原样上抛
            if exc_type is not None:
                logger.warning("后台 npz 落盘失败 (已有原始异常, 保留原异常)", exc_info=True)
            else:
                raise
        return False

    # ------------------------------------------------------------------ #
    # worker 内部
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        """消费线程主循环: 取一轮 → 原子写盘 → 记录失败, 直到收到哨兵."""
        while True:
            item = self._queue.get()
            path: Path | None = None
            try:
                if item is self._STOP:
                    return
                path, payload = item
                if self._compresslevel == 6:
                    # 默认路径保留两参调用: 测试可用 staticmethod 替身替换它.
                    self._write_atomic(path, payload)
                else:
                    self._write_atomic_with_level(
                        path, payload, self._compresslevel
                    )
            except Exception as exc:
                # 逐次记录, close 时汇总抛出; 不在此抛出以免杀死 worker.
                # 解包本身失败时 path 未定, 无法归因到具体路径, 仅记日志并继续.
                if path is not None:
                    self._errors.append((path, exc))
                    logger.warning("后台 npz 落盘失败 {}: {}: {}", path, type(exc).__name__, exc)
                else:
                    logger.error("CaptureRoundWriter 收到非法队列项, 已丢弃: {!r}", item)
            finally:
                self._queue.task_done()

    @staticmethod
    def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
        """默认压缩级别 (6) 的原子写盘; 详见 :meth:`_write_atomic_with_level`."""
        CaptureRoundWriter._write_atomic_with_level(path, payload, 6)

    @staticmethod
    def _write_atomic_with_level(
        path: Path,
        payload: dict[str, Any],
        compresslevel: int,
    ) -> None:
        """原子写盘: 先写 ``<name>.tmp``, 再 ``os.replace`` 到目标路径.

        ``np.savez_compressed`` 对字符串路径会补 ``.npz`` 后缀, 直接传路径会让
        临时文件名带 ``.npz`` 而被 ``*.npz`` 扫描误读为完整数据; 传文件句柄
        则跳过后缀规则, 临时名 ``<name>.tmp`` 永不被误读, 仅完整归档才重命名
        为目标. 写盘前自动创建父目录, 调用方无需预建.
        失败时清掉半成品, 让「缺失 npz」成为唯一可见的失败形态.

        ``compresslevel == 6`` 走 ``np.savez_compressed`` (与旧路径逐位一致);
        其他级别走手工 zip 路径以控制 zlib 级别 (transfer 的 level 1 实测快 4×).
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".tmp")
        try:
            with partial.open("wb") as stream:
                if compresslevel == 6:
                    np.savez_compressed(stream, allow_pickle=True, **payload)
                else:
                    import zipfile

                    import numpy.lib.format as np_format

                    with zipfile.ZipFile(
                        stream,
                        "w",
                        zipfile.ZIP_DEFLATED,
                        compresslevel=compresslevel,
                        allowZip64=True,
                    ) as archive:
                        for key, array in payload.items():
                            with archive.open(f"{key}.npy", "w") as entry:
                                np_format.write_array(
                                    entry, array, allow_pickle=True
                                )
            os.replace(partial, path)
        except Exception:
            try:
                partial.unlink()
            except OSError:
                pass
            raise
