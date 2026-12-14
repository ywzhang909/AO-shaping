from __future__ import annotations

import pytest

from physical_fidelity_20261214.audit import cv_demo, quadrature_demo


def test_area_integral_is_grid_invariant_but_raw_sum_is_not() -> None:
    coarse, fine = (quadrature_demo(n) for n in (221, 401))
    assert coarse["relative_integral_error"] < 1e-7
    assert fine["relative_integral_error"] < 1e-7
    assert fine["integral_ccd_px2"] == pytest.approx(
        coarse["integral_ccd_px2"], rel=1e-8
    )
    assert fine["unweighted_sum"] / coarse["unweighted_sum"] == pytest.approx(
        (400 / 220) ** 2, rel=1e-8
    )


def test_changing_cv_denominator_can_reverse_candidate_order() -> None:
    row = cv_demo()
    assert row["first_per_frame_cv"] > row["second_per_frame_cv"]
    assert row["first_fixed_cv"] < row["second_fixed_cv"]
