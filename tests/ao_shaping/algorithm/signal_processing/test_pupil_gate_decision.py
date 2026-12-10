"""Replaceable / closable pupil geometry: explicit ruling > bench fallback.

The 262 px disc is disproven by the S2b / S2b2 scans, so the gate must be
replaceable (a ruling file wins) and closable (``mode="panel"`` == no gate).
These tests pin the two modes, the priority order, and that the energy ledger's
discard fraction is comparable across the two calibers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing.pupil_gate_geometry import (
    PUPIL_GEOMETRY_DECISION_FILENAME,
    PupilGeometryDecision,
    find_latest_pupil_geometry_decision,
    gate_energy_ledger,
    gate_energy_ledger_for_decision,
    gates_from_bench_geometry,
    gates_from_decision,
    load_pupil_geometry_decision,
    panel_cover_radius_px,
    resolve_pupil_geometry,
    resolve_pupil_gates,
)
from ao_shaping.utils.wavefront.pupil_gate import (
    DEFAULT_PUPIL_CENTRE_PX,
    PupilGate,
)

BENCH = {"panel_disc_radius": 262, "aperture_radius_panel_px": 262.0}
R262 = PupilGeometryDecision(
    mode="radius",
    radius_panel_px=262.0,
    center_panel_xy=DEFAULT_PUPIL_CENTRE_PX,
    source="bench_geometry",
)
PANEL = PupilGeometryDecision.panel()


def test_decision_radius_mode_roundtrip() -> None:
    parsed = PupilGeometryDecision.from_mapping(
        {
            "mode": "radius",
            "radius_panel_px": 262.0,
            "center_panel_xy": [1050.0, 712.5],
            "source": "s2b3",
        }
    )
    assert parsed.mode == "radius"
    assert parsed.radius_panel_px == 262.0
    assert parsed.center_panel_xy == (1050.0, 712.5)
    assert parsed.source == "s2b3"


def test_decision_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="unknown pupil geometry mode"):
        PupilGeometryDecision.from_mapping({"mode": "donut"})


def test_decision_radius_requires_positive_radius() -> None:
    with pytest.raises(ValueError, match="radius_panel_px"):
        PupilGeometryDecision.from_mapping({"mode": "radius", "radius_panel_px": 0})


def test_explicit_decision_wins_over_bench_geometry() -> None:
    ruling = PupilGeometryDecision.from_mapping(
        {"mode": "radius", "radius": 900.0, "center": [960.0, 600.0], "source": "s2b3"}
    )
    resolved = resolve_pupil_geometry(ruling, BENCH)
    assert resolved.radius_panel_px == 900.0
    assert resolved.center_panel_xy == (960.0, 600.0)
    assert resolved.source == "s2b3"


def test_bench_geometry_is_unchanged_fallback() -> None:
    resolved = resolve_pupil_geometry(None, BENCH, decision_root=None)
    assert resolved.mode == "radius"
    assert resolved.radius_panel_px == 262.0
    assert resolved.source == "bench_geometry"


def test_default_is_panel_when_no_sources() -> None:
    resolved = resolve_pupil_geometry(decision_root=None)
    assert resolved.mode == "panel"


def test_panel_mode_gate_is_all_ones() -> None:
    command, illumination = gates_from_decision(PANEL)
    assert np.all(command.mask() == 1.0)
    assert np.all(illumination.mask() == 1.0)
    assert command.centre_xy_px == illumination.centre_xy_px
    assert command.radius_px == illumination.radius_px


def test_panel_cover_radius_covers_corners() -> None:
    radius = panel_cover_radius_px((1200, 1920), DEFAULT_PUPIL_CENTRE_PX)
    gate = PupilGate(
        centre_xy_px=DEFAULT_PUPIL_CENTRE_PX, radius_px=radius, panel_shape=(1200, 1920)
    )
    assert np.all(gate.mask() == 1.0)
    # The farthest corner sits exactly at the cover radius.
    expected = max(
        np.hypot(x - DEFAULT_PUPIL_CENTRE_PX[0], y - DEFAULT_PUPIL_CENTRE_PX[1])
        for x, y in ((0, 0), (1919, 0), (0, 1199), (1919, 1199))
    )
    assert radius == pytest.approx(expected)


def test_resolve_pupil_gates_returns_decision_and_pair() -> None:
    decision, (command, illumination) = resolve_pupil_gates(
        None, BENCH, decision_root=None
    )
    assert decision.mode == "radius"
    assert isinstance(command, PupilGate)
    assert command.radius_px == illumination.radius_px == 262.0


def test_discard_fraction_comparable_across_calibers() -> None:
    rng = np.random.default_rng(0)
    phase = rng.standard_normal((1200, 1920))
    ledger_262 = gate_energy_ledger_for_decision(phase, R262)
    ledger_panel = gate_energy_ledger_for_decision(phase, PANEL)
    # The 262 disc keeps only ~9% of the command; panel keeps everything.
    assert 0.85 < ledger_262["discarded_fraction"] < 0.95
    assert ledger_panel["discarded_fraction"] == pytest.approx(0.0)
    assert ledger_panel["phase_energy_fraction_inside"] == pytest.approx(1.0)
    # Same total energy in both calibers: only the split changes.
    total_262 = ledger_262["phase_energy_inside_rad2"] + ledger_262["phase_energy_outside_rad2"]
    total_panel = (
        ledger_panel["phase_energy_inside_rad2"] + ledger_panel["phase_energy_outside_rad2"]
    )
    assert total_262 == pytest.approx(total_panel)
    assert ledger_262["gate_mode"] == "radius"
    assert ledger_panel["gate_mode"] == "panel"
    assert ledger_262["gate_radius_panel_px"] == 262.0


def test_panel_ledger_matches_plain_gate_ledger() -> None:
    phase = np.ones((1200, 1920))
    command, _ = gates_from_decision(PANEL)
    plain = gate_energy_ledger(phase, command)
    tagged = gate_energy_ledger_for_decision(phase, PANEL)
    assert plain["discarded_fraction"] == tagged["discarded_fraction"] == 0.0
    assert plain["phase_energy_inside_rad2"] == tagged["phase_energy_inside_rad2"]


def test_existing_bench_factory_unaffected() -> None:
    command, illumination = gates_from_bench_geometry(BENCH)
    assert command.radius_px == 262.0
    assert command.centre_xy_px == DEFAULT_PUPIL_CENTRE_PX


# --- Ruling-file convention (bench lane produces, this module reads) ---------


def test_center_panel_px_alias_and_evidence() -> None:
    parsed = PupilGeometryDecision.from_mapping(
        {
            "mode": "radius",
            "radius_panel_px": 777.0,
            "center_panel_px": [900.0, 600.0],
            "source": "s2b3",
            "evidence": {"report": "s2b3_convergence.md"},
        }
    )
    assert parsed.center_panel_xy == (900.0, 600.0)
    assert parsed.evidence == {"report": "s2b3_convergence.md"}


def _write_ruling(root: Path, date: str, payload: dict) -> Path:
    import json

    folder = root / date
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / PUPIL_GEOMETRY_DECISION_FILENAME
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_find_latest_pupil_geometry_decision_picks_newest_date(tmp_path) -> None:
    _write_ruling(tmp_path, "20261201", {"mode": "radius", "radius_panel_px": 262.0})
    newest = _write_ruling(
        tmp_path, "20261210", {"mode": "radius", "radius_panel_px": 900.0}
    )
    assert find_latest_pupil_geometry_decision(tmp_path) == newest


def test_find_latest_returns_none_when_absent(tmp_path) -> None:
    assert find_latest_pupil_geometry_decision(tmp_path) is None


def test_ruling_file_present_is_adopted_over_bench(tmp_path) -> None:
    _write_ruling(
        tmp_path,
        "20261210",
        {
            "mode": "radius",
            "radius_panel_px": 900.0,
            "center_panel_px": [960.0, 600.0],
            "source": "s2b3",
        },
    )
    resolved = resolve_pupil_geometry(None, BENCH, decision_root=tmp_path)
    assert resolved.mode == "radius"
    assert resolved.radius_panel_px == 900.0
    assert resolved.center_panel_xy == (960.0, 600.0)
    assert resolved.source == "s2b3"


def test_ruling_file_panel_mode_is_adopted(tmp_path) -> None:
    _write_ruling(tmp_path, "20261210", {"mode": "panel", "source": "s2b3"})
    resolved = resolve_pupil_geometry(None, BENCH, decision_root=tmp_path)
    assert resolved.mode == "panel"


def test_ruling_file_missing_falls_back_to_bench(tmp_path) -> None:
    resolved = resolve_pupil_geometry(None, BENCH, decision_root=tmp_path)
    assert resolved.mode == "radius"
    assert resolved.radius_panel_px == 262.0
    assert resolved.source == "bench_geometry"


def test_explicit_decision_path_missing_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="pupil geometry ruling not found"):
        resolve_pupil_geometry(
            None, BENCH, decision_path=tmp_path / "nope.json", decision_root=None
        )


def test_explicit_decision_wins_over_ruling_file(tmp_path) -> None:
    _write_ruling(tmp_path, "20261210", {"mode": "panel", "source": "s2b3"})
    ruling = PupilGeometryDecision.from_mapping(
        {"mode": "radius", "radius_panel_px": 500.0, "source": "caller"}
    )
    resolved = resolve_pupil_geometry(ruling, BENCH, decision_root=tmp_path)
    assert resolved.radius_panel_px == 500.0
    assert resolved.source == "caller"


def test_load_ruling_roundtrip(tmp_path) -> None:
    path = _write_ruling(
        tmp_path,
        "20261210",
        {"mode": "radius", "radius_panel_px": 812.0, "source": "s2b3"},
    )
    loaded = load_pupil_geometry_decision(path)
    assert loaded.radius_panel_px == 812.0
    assert loaded.source == "s2b3"
