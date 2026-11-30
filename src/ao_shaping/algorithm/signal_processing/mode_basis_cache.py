"""控制网格上的 Zernike 模式基缓存（refit 与候选重建共用的固定成本）。

为什么需要它（2026-11-30 实测）：每次 ``OnlineTransferAdapter.refit`` 与每次
晋级后重建 ``FrozenDefocusForward`` 都要按 Noll 模式逐个在 1920² 面板上生成
Zernike 相位、再采样到控制网格。8 个模式（z4 + 7 个残差模式）合计 0.58 s，
占 384 网格稳态 ``build_fit_model``（≈1.15 s）的一半；参数、数据、曝光都不影响
这个基，只有 ``(noll, grid_size)`` 决定它，所以跨 refit / 跨轮复用是安全的。

缓存放在本模块而不是 ``differentiable_defocus_uniformity`` 里，因为后者已达
模块规模门禁的 baseline（806 行，只许变小）：本模块独立成文件，改动的宿主函数
净减少行数。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

#: SLM 面板边长（面板像元）与 Zernike 物理中心偏移；与 ``defocus_forward_core``
#: 的 ``PANEL_PITCH_PX`` 及 ``_mode_basis`` 的历史实现一致。
PANEL_SIDE = 1920
_CENTRE_OFFSET_PX = 7.0
_CACHE_LIMIT = 64

_BASIS_CACHE: dict[tuple[int, int], npt.NDArray[np.float32]] = {}


def _compute(noll: int, grid_size: int) -> npt.NDArray[np.float32]:
    from scipy.ndimage import map_coordinates

    from ao_shaping.utils.wavefront.zernike_utils import generate_zernike_phase

    full = np.nan_to_num(generate_zernike_phase({noll: 1.0}, (PANEL_SIDE, PANEL_SIDE)))
    yy, xx = np.mgrid[:grid_size, :grid_size] * (PANEL_SIDE / grid_size)
    return map_coordinates(
        full, [yy + _CENTRE_OFFSET_PX, xx + _CENTRE_OFFSET_PX], order=1, mode="constant"
    ).astype(np.float32)


def sampled_mode_basis(noll: int, grid_size: int) -> npt.NDArray[np.float32]:
    """``(noll, grid_size)`` 对应的模式基（只读视图，勿原地改写）。

    首次调用走 1920² 生成 + 采样，之后直接返回缓存；缓存按插入顺序淘汰，
    上限 :data:`_CACHE_LIMIT` 条（每条 ``grid_size²`` × 4 B）。
    """
    key = (int(noll), int(grid_size))
    cached = _BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    basis = _compute(*key)
    if len(_BASIS_CACHE) >= _CACHE_LIMIT:
        _BASIS_CACHE.pop(next(iter(_BASIS_CACHE)))
    _BASIS_CACHE[key] = basis
    return basis


def clear_mode_basis_cache() -> None:
    """清空缓存（测试与显存/内存回收用）。"""
    _BASIS_CACHE.clear()


def cache_stats() -> dict[str, Any]:
    """诊断用：条目数与按 ``grid_size`` 汇总的占用量（字节）。"""
    by_size: dict[int, int] = {}
    for (_, size), basis in _BASIS_CACHE.items():
        by_size[size] = by_size.get(size, 0) + int(basis.nbytes)
    return {"entries": len(_BASIS_CACHE), "bytes_by_grid": by_size}
