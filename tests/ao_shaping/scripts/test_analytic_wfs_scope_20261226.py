"""离线波前统计的口径与实测回归测试。"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.slm.analytic_wfs_scope_20261226 import (
    GRID,
    RUNS,
    SOURCE,
    compare,
    recalculate,
)


def test_common_points_remove_piston_and_exclude_nonfinite() -> None:
    a, b = np.full(GRID, np.nan), np.full(GRID, np.nan)
    a[0, :4] = [2, 6, 100, np.inf]
    b[0, :4] = [10, 12, np.nan, 42]
    result = compare(a, b)
    assert result["points"] == 2
    assert result["before"] == {"rms": 2, "pv": 4}
    assert result["best_iteration"] == {"rms": 1, "pv": 2}
    assert result["rms_drop_pct"] == 50


def test_no_valid_comparison() -> None:
    a = np.zeros(GRID)
    assert compare(a, a)["rms_drop_pct"] is None
    with pytest.raises(ValueError, match="有效点"):
        compare(a, np.full(GRID, np.nan))
    with pytest.raises(ValueError, match="网格"):
        compare(a, a[:-1])


@pytest.mark.skipif(not SOURCE.is_dir(), reason="需要采集机的实测记录")
@pytest.mark.parametrize(
    ("run", "best", "retest"), [(RUNS[0], 4, 0.25593031), (RUNS[1], 2, 0.41122663)]
)
def test_recorded_iterations_are_distinct_from_retest(
    run: str, best: int, retest: float
) -> None:
    result = recalculate(SOURCE, run)
    assert result["best_iter"] == best
    assert result["driver_baseline_and_retest"]["after_rms"] == pytest.approx(retest)
    assert result["iterations"][best]["driver_rms"] != pytest.approx(retest)
    assert (result["mask_log"] is not None) == (run == RUNS[1])
    for row in result["iterations"]:
        assert 57 < row["finite_points"] < row["grid_points"] == 529
        assert row["mask57_rms"] is row["entire_area_rms"] is None
