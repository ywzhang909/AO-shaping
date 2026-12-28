"""形状族留出集（三角形 / 六边形 / 环形）的目标栅格化（2026-12-28）。

形状族按"整族留出"语义使用：一个族的全部样本要么进训练、要么进留出，绝不按
像素或单样本随机拆分。仓库标准形状表（``create_target_shape``）没有六边形，
本模块在**车道内**用同一套多边形包含判定（``points_in_polygon``）与同一套物理
坐标映射（与 ``multishape_objective.target_at`` 逐字一致）栅格化正六边形，
不改动仓库标准形状表。

口径披露（写入报告的实测/推断分栏前先看这里）：

* ``triangle``：仓库标准形状表已有，旧训练常量 ``HOLDOUT_SHAPES`` 已把它排除在
  训练族之外 → 严格未见。
* ``hexagon``：标准形状表没有，旧训练从未出现 → 严格未见。
* ``ring``：用例的环形在标准形状表里叫 ``annular``，而 ``annular`` 在旧训练常量
  ``TRAIN_SHAPES`` 里出现过 → **不是严格未见**，结果单列标注。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from ao_shaping.utils.image.target.geometry import points_in_polygon
from target_phase_net_20261214 import core

#: 本轮留出形状族（整族留出，不做像素级或样本级随机拆分）。
HOLDOUT_FAMILY: tuple[str, ...] = ("triangle", "hexagon", "ring")

#: 每个留出族在仓库标准形状表 / 旧训练常量里的对应名（``None`` 表示自建栅格）。
LEGACY_SHAPE_NAME: dict[str, str | None] = {
    "triangle": "triangle",
    "hexagon": None,
    "ring": "annular",
}


def _raster_size(extent: float) -> int:
    """与 ``target_at`` 相同的局部光栅尺寸。"""
    return max(512, 2 * int(np.ceil((float(extent) + 8) / 2)))


def _local_grid(size: int) -> tuple[np.ndarray, np.ndarray, float]:
    coords = np.arange(size, dtype=np.float64)
    x, y = np.meshgrid(coords, coords)
    return x, y, size / 2.0


def _sample_physical(xy: np.ndarray, raster: np.ndarray, centre: tuple[float, float],
                     middle: float) -> np.ndarray:
    """把局部光栅按物理 CCD 坐标取样（与 ``target_at`` 的映射一致）。"""
    sampled = map_coordinates(
        raster,
        [xy[..., 1] - float(centre[1]) + middle, xy[..., 0] - float(centre[0]) + middle],
        order=1,
        mode="constant",
    )
    return np.asarray(sampled, dtype=np.float32)


def hexagon_target(xy: np.ndarray, *, centre: tuple[float, float], side: float) -> np.ndarray:
    """正六边形等边目标：外接圆半径 ``side/2``，顶点朝上（-90° 起每 60° 一个顶点）。

    与 ``target_at('triangle' / 'pentagon')`` 同一约定：``side`` 是外接圆直径
    （采样范围跨度），坐标映射与局部光栅尺寸逐字一致。
    """
    if not np.isfinite(side) or side <= 0:
        raise ValueError("目标边长必须是有限正数")
    size = _raster_size(side)
    x, y, middle = _local_grid(size)
    radius = float(side) / 2.0
    angles = np.deg2rad(-90.0 + np.arange(6) * 60.0)
    vertices = np.column_stack((middle + radius * np.cos(angles),
                                middle + radius * np.sin(angles)))
    raster = points_in_polygon(x, y, vertices).astype(np.float32)
    return _sample_physical(xy, raster, centre, middle)


def make_holdout_target(xy: np.ndarray, shape: str, *,
                        centre: tuple[float, float] = core.TARGET_CENTRE,
                        side: float = core.TARGET_SIDE_PX) -> np.ndarray:
    """按形状族名取目标掩膜（支持 triangle / hexagon / ring，其余交给标准表）。"""
    if shape not in HOLDOUT_FAMILY:
        return core.make_target(xy, shape, centre=centre, side=side)
    if shape == "hexagon":
        return hexagon_target(xy, centre=centre, side=side)
    legacy = LEGACY_SHAPE_NAME[shape]
    assert legacy is not None
    return core.make_target(xy, legacy, centre=centre, side=side)


def holdout_disjoint_report() -> dict[str, dict[str, object]]:
    """每个留出族与旧训练常量的交集（供报告与单测核对"整族未见"）。"""
    train = set(core.TRAIN_SHAPES)
    old_holdout = set(core.HOLDOUT_SHAPES)
    out: dict[str, dict[str, object]] = {}
    for family in HOLDOUT_FAMILY:
        legacy = LEGACY_SHAPE_NAME[family]
        hits = sorted({family, legacy or family} & train)
        out[family] = {
            "legacy_shape_name": legacy,
            "legacy_train_overlap": hits,
            "in_legacy_holdout": sorted({family, legacy or family} & old_holdout),
            "strictly_unseen_family": not hits,
        }
    return out
