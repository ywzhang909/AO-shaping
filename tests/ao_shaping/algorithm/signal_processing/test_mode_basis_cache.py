"""控制网格 Zernike 模式基缓存：等价性与复用。"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing import mode_basis_cache as cache


def _direct(noll: int, grid_size: int) -> np.ndarray:
    """历史实现（``_mode_basis`` 改造前）的逐字复刻，用作等价基准。"""
    from scipy.ndimage import map_coordinates

    from ao_shaping.utils.wavefront.zernike_utils import generate_zernike_phase

    full = np.nan_to_num(generate_zernike_phase({noll: 1.0}, (1920, 1920)))
    yy, xx = np.mgrid[:grid_size, :grid_size] * (1920.0 / grid_size)
    return map_coordinates(full, [yy + 7, xx + 7], order=1, mode="constant").astype(np.float32)


@pytest.fixture(autouse=True)
def _isolated_cache():
    cache.clear_mode_basis_cache()
    yield
    cache.clear_mode_basis_cache()


def test_matches_direct_computation():
    for noll in (4, 5, 11):
        got = cache.sampled_mode_basis(noll, 128)
        want = _direct(noll, 128)
        assert got.shape == (128, 128)
        assert got.dtype == np.float32
        # 同一算式、同一采样点：必须逐位相同，否则 refit 与历史检查点不再可比。
        np.testing.assert_array_equal(got, want)


def test_second_call_is_served_from_cache(monkeypatch):
    calls: list[tuple[int, int]] = []
    original = cache._compute

    def counting(noll, grid_size):
        calls.append((noll, grid_size))
        return original(noll, grid_size)

    monkeypatch.setattr(cache, "_compute", counting)
    first = cache.sampled_mode_basis(6, 96)
    second = cache.sampled_mode_basis(6, 96)
    assert calls == [(6, 96)]
    assert second is first


def test_distinct_keys_are_not_confused(monkeypatch):
    monkeypatch.setattr(
        cache, "_compute", lambda noll, size: np.full((size, size), noll * 1000 + size, np.float32)
    )
    assert cache.sampled_mode_basis(4, 64)[0, 0] == 4064
    assert cache.sampled_mode_basis(5, 64)[0, 0] == 5064
    assert cache.sampled_mode_basis(4, 32)[0, 0] == 4032
    assert cache.cache_stats()["entries"] == 3


def test_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(cache, "_compute", lambda noll, size: np.zeros((4, 4), np.float32))
    for noll in range(cache._CACHE_LIMIT + 5):
        cache.sampled_mode_basis(noll, 4)
    stats = cache.cache_stats()
    assert stats["entries"] == cache._CACHE_LIMIT
    assert stats["bytes_by_grid"] == {4: cache._CACHE_LIMIT * 16 * 4}


def test_clear_drops_entries():
    cache.sampled_mode_basis(4, 32)
    assert cache.cache_stats()["entries"] == 1
    cache.clear_mode_basis_cache()
    assert cache.cache_stats() == {"entries": 0, "bytes_by_grid": {}}
