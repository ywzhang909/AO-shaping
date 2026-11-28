"""``efficiency_provenance`` 的离线测试：只测 summary 展开，不碰硬件。"""

from __future__ import annotations

import pytest

from ao_shaping.tools.slm.calibration.diffraction_efficiency.efficiency_provenance import (
    efficiency_report_from_summary,
)


def _payload(**overrides) -> dict:
    payload = {
        "relative_efficiency": {
            "blaze_order": "plus_one",
            "blaze_energy_share": 0.1927,
            "baseline_zero_window_counts": 16349.7,
        },
        "lobe": {
            "energies": {"plus_one": 3151.3, "minus_one": 120.0},
            "orders": {"blaze_order": "plus_one"},
            "ratios": {"plus_one": 0.3978},
        },
        "quality": {
            "qualified": True,
            "problems": [],
            "baseline": {"peak_fraction": 0.72, "clipped_px": 0, "full_scale": 255},
            "blazed": {"peak_fraction": 0.61, "clipped_px": 0, "full_scale": 255},
        },
    }
    payload.update(overrides)
    return payload


def test_report_keeps_raw_counts_and_saturation() -> None:
    report = efficiency_report_from_summary(_payload())
    assert report["eta"] == pytest.approx(0.1927)
    assert report["eta_from_counts"] == pytest.approx(3151.3 / 16349.7)
    assert report["F0_counts"] == pytest.approx(16349.7)
    assert report["E_blaze_counts"] == pytest.approx(3151.3)
    assert report["blaze_order"] == "plus_one"
    assert report["qualified"] is True
    assert report["baseline_saturation"]["peak_fraction"] == pytest.approx(0.72)
    assert report["blaze_saturation"]["clipped_px"] == 0
    assert report["legacy_ratios"] == {"plus_one": 0.3978}
    assert report["legacy_ratio_used_for_eta"] is False


def test_report_rejects_share_that_disagrees_with_counts() -> None:
    payload = _payload()
    payload["relative_efficiency"]["blaze_energy_share"] = 0.3978
    with pytest.raises(ValueError, match="禁止跨口径混用"):
        efficiency_report_from_summary(payload)


def test_report_falls_back_to_counts_without_share() -> None:
    payload = _payload()
    payload["relative_efficiency"].pop("blaze_energy_share")
    report = efficiency_report_from_summary(payload)
    assert report["eta"] == pytest.approx(3151.3 / 16349.7)
    assert report["eta_consistent"] is True


def test_report_rejects_non_positive_f0() -> None:
    payload = _payload()
    payload["relative_efficiency"]["baseline_zero_window_counts"] = 0.0
    with pytest.raises(ValueError, match="F0"):
        efficiency_report_from_summary(payload)


def test_report_without_quality_marks_unknown() -> None:
    payload = _payload()
    payload.pop("quality")
    report = efficiency_report_from_summary(payload)
    assert report["qualified"] is None
    assert report["baseline_saturation"] is None
    assert report["problems"] == []
