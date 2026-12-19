"""图像算子的可选 GPU 后端；CUDA 库只在首次实际使用时加载。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, TypeVar, cast

from loguru import logger

Backend = Literal["auto", "cpu", "gpu"]
ResolvedBackend = Literal["cpu", "gpu"]
_ResultT = TypeVar("_ResultT")
_GPU_ERRORS: tuple[type[Exception], ...] = (Exception,)
_TORCH: object | None = None
_CUPY: object | None = None


def _torch() -> object:
    """函数内加载并缓存 torch，避免导入本模块时初始化 CUDA。"""
    global _TORCH
    if _TORCH is None:
        import torch

        _TORCH = torch
    return _TORCH


def _cupy() -> object:
    """函数内加载并缓存 cupy；先固定一致的 cuBLAS 动态库。"""
    global _CUPY
    if _CUPY is None:
        from ao_shaping._cublas_preload import pin_cublas

        pin_cublas()
        import cupy

        _CUPY = cupy
    return _CUPY


def available() -> bool:
    """返回当前进程是否有可用的 CUDA GPU；驱动异常按不可用处理。"""
    try:
        torch = _torch()
        return bool(torch.cuda.is_available())  # type: ignore[attr-defined]
    except _GPU_ERRORS as exc:
        logger.warning("GPU 可用性检查失败，去向=CPU：{}", exc)
        return False


def resolve_backend(requested: Backend = "auto") -> ResolvedBackend:
    """解析后端：auto 在 GPU 可用时选 GPU，否则选 CPU。"""
    if requested not in {"auto", "cpu", "gpu"}:
        raise ValueError(f"未知计算后端：{requested!r}")
    if requested == "cpu":
        return "cpu"
    if available():
        return "gpu"
    if requested == "gpu":
        logger.warning("请求了 GPU 但 CUDA 不可用，去向=CPU")
    return "cpu"


def device_name() -> str:
    """返回可用 GPU 名称；无可用 GPU 时返回 CPU。"""
    if not available():
        return "CPU"
    try:
        torch = _torch()
        return str(torch.cuda.get_device_name(0))  # type: ignore[attr-defined]
    except _GPU_ERRORS as exc:
        logger.warning("读取 GPU 名称失败，去向=CPU：{}", exc)
        return "CPU"


def warmup() -> bool:
    """执行一次小规模 GPU 计算并同步；不可用时返回 False。"""
    if not available():
        return False
    try:
        cupy = _cupy()
        values = cupy.arange(1024, dtype=cupy.float32)  # type: ignore[attr-defined]
        float(cupy.sum(values).get())  # type: ignore[attr-defined]
        cupy.cuda.Device().synchronize()  # type: ignore[attr-defined]
        return True
    except _GPU_ERRORS as exc:
        logger.warning("GPU 预热失败，后续算子去向=CPU：{}", exc)
        return False


def run_with_fallback(
    operation: str,
    requested: Backend,
    cpu_impl: Callable[[], _ResultT],
    gpu_impl: Callable[[], _ResultT],
) -> _ResultT:
    """执行算子；任何预期 GPU 运行失败均记录日志并回退 CPU。"""
    if resolve_backend(requested) == "cpu":
        return cpu_impl()
    try:
        return gpu_impl()
    except _GPU_ERRORS as exc:
        logger.warning("{} 的 GPU 执行失败，去向=CPU：{}", operation, exc)
        return cpu_impl()


def as_numpy(value: object) -> object:
    """将 cupy 数组传回主机；普通对象原样返回。"""
    cupy = _cupy()
    if isinstance(value, cupy.ndarray):  # type: ignore[attr-defined]
        return cast(object, cupy.asnumpy(value))  # type: ignore[attr-defined]
    return value
