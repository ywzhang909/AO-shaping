"""Illuminate-pupil gate factory from a ``bench_geometry.json`` record.

``FrozenDefocusForward`` accepts an optional
:class:`~ao_shaping.utils.wavefront.pupil_gate.PupilGate` as ``pupil_gate``
(command-phase disc) and as ``amplitude_gate`` (illumination-truncation disc).
Both must carry the same centre and radius, and that radius is a bench quantity:
the hard-edge illuminated aperture ``aperture_radius_panel_px`` measured by the
sweep calibration (262 px on the ruling geometry, 2026-12-02 / 2026-12-08).
``panel_disc_radius`` is the older schema's only radius and doubles as the
fallback for geometries written before ``aperture_radius_panel_px`` existed.

Neither ``bench_geometry.json`` on disk carries a centre, so the pupil centre
comes from :data:`~ao_shaping.utils.wavefront.pupil_gate.DEFAULT_PUPIL_CENTRE_PX`
(1050, 712.5) -- the same centre the 2026-12-02 sweep and the re-measurement
used.  This module deliberately reads a plain ``Mapping`` (the parsed JSON), so
``signal_processing`` never imports the ``optimizer.wfless`` bundle just to
build a gate.

The energy ledger is the record-keeping half of the gate: for a commanded
phase it reports the summed-squared phase inside and outside the disc
(:func:`ao_shaping.utils.wavefront.pupil_gate.pupil_residual`), so a run record
can state that only ~9% of the commanded phase sits on light (the measured
pupil is ~9.4% of the 1920x1200 panel area) instead of asserting it by hand.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ao_shaping.utils.slm.bench_constants import SLM_PANEL_H, SLM_PANEL_W
from ao_shaping.utils.wavefront.pupil_gate import (
    DEFAULT_PUPIL_CENTRE_PX,
    PupilGate,
    pupil_residual,
)


def gate_radius_px(geometry: Mapping[str, Any] | Any) -> float:
    """Hard-edge pupil radius (panel px) from a bench-geometry record.

    ``aperture_radius_panel_px`` is the ruling quantity (the model grid's
    inscribed disc); ``panel_disc_radius`` covers older schemas.  A record with
    neither raises -- a silent 0-radius gate would command nothing.
    """
    aperture = float(getattr(geometry, "aperture_radius_panel_px", None)
                     if not isinstance(geometry, Mapping)
                     else geometry.get("aperture_radius_panel_px", 0.0) or 0.0)
    disc = float(getattr(geometry, "panel_disc_radius", None)
                 if not isinstance(geometry, Mapping)
                 else geometry.get("panel_disc_radius", 0.0) or 0.0)
    radius = aperture if aperture > 0 else disc
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError(
            "bench geometry carries neither a positive aperture_radius_panel_px "
            f"nor panel_disc_radius, got aperture={aperture!r} disc={disc!r}"
        )
    return float(radius)


def pupil_gate_from_geometry(
    geometry: Mapping[str, Any] | Any,
    *,
    centre_xy_px: tuple[float, float] = DEFAULT_PUPIL_CENTRE_PX,
    panel_shape: tuple[int, int] = (SLM_PANEL_H, SLM_PANEL_W),
) -> PupilGate:
    """Build the command-phase :class:`PupilGate` from a bench-geometry record."""
    return PupilGate(
        centre_xy_px=centre_xy_px,
        radius_px=gate_radius_px(geometry),
        panel_shape=panel_shape,
    )


def amplitude_gate_from_geometry(
    geometry: Mapping[str, Any] | Any,
    *,
    centre_xy_px: tuple[float, float] = DEFAULT_PUPIL_CENTRE_PX,
    panel_shape: tuple[int, int] = (SLM_PANEL_H, SLM_PANEL_W),
) -> PupilGate:
    """Build the illumination-truncation :class:`PupilGate` (same disc as the
    phase gate; the forward applies it to the amplitude after the Gaussian)."""
    return PupilGate(
        centre_xy_px=centre_xy_px,
        radius_px=gate_radius_px(geometry),
        panel_shape=panel_shape,
    )


def gates_from_bench_geometry(
    geometry: Mapping[str, Any] | Any,
    *,
    centre_xy_px: tuple[float, float] = DEFAULT_PUPIL_CENTRE_PX,
    panel_shape: tuple[int, int] = (SLM_PANEL_H, SLM_PANEL_W),
) -> tuple[PupilGate, PupilGate]:
    """``(pupil_gate, amplitude_gate)`` pair sharing one centre and radius.

    The two discs must never drift apart: the bench has one illuminated pupil,
    and the model should command exactly the light the bench launches.  The
    pair is built from a single radius computation so a caller wiring
    ``FrozenDefocusForward(pupil_gate=..., amplitude_gate=...)`` cannot
    accidentally give the two layers different discs.
    """
    radius = gate_radius_px(geometry)
    gate = PupilGate(centre_xy_px=centre_xy_px, radius_px=radius, panel_shape=panel_shape)
    amplitude = PupilGate(centre_xy_px=centre_xy_px, radius_px=radius, panel_shape=panel_shape)
    return gate, amplitude


def gate_energy_ledger(
    phase_rad: npt.NDArray[np.floating],
    gate: PupilGate,
    *,
    piston_rad: float = 0.0,
) -> dict[str, float]:
    """Flux-weighted energy split of a commanded phase across the gate.

    Wraps :func:`ao_shaping.utils.wavefront.pupil_gate.pupil_residual` and
    returns the ledger numbers as a plain dict for run records:
    ``phase_energy_inside_rad2``, ``phase_energy_outside_rad2``,
    ``phase_energy_fraction_inside`` (0..1, ``None``-free: 0.0 when the command
    is all-piston), ``phase_rms_inside_rad``, ``phase_rms_outside_rad`` and
    ``discarded_fraction`` (fraction of summed-squared phase outside the gate).
    """
    residual = pupil_residual(phase_rad, gate, piston_rad=piston_rad)
    total = residual.phase_energy_inside_rad2 + residual.phase_energy_outside_rad2
    return {
        "phase_energy_inside_rad2": residual.phase_energy_inside_rad2,
        "phase_energy_outside_rad2": residual.phase_energy_outside_rad2,
        "phase_energy_fraction_inside": (
            0.0 if total <= 0 else residual.phase_energy_inside_rad2 / total
        ),
        "phase_rms_inside_rad": residual.phase_rms_inside_rad,
        "phase_rms_outside_rad": residual.phase_rms_outside_rad,
        "discarded_fraction": residual.discarded_fraction,
    }


# --- Replaceable / switchable pupil geometry (S2b ruling, 2026-12-10) ---------
#
# The 262 px hard-edge disc is *disproven* by two independent scans: S2b gave
# r95 ~= 558 px with light past the scan window, S2b2 gave r99 ~= 1049-1152 px
# over three independent signals.  A fixed small-hole gate therefore discards
# 90-95% of the commanded phase and is one direction of the model's 4-6x EE
# underestimate.  The gate must be *replaceable* (a ruling file wins over the
# historical bench_geometry fallback) and *closable* (``mode="panel"`` is
# equivalent to not gating at all).  Until the s2b3 convergence ruling lands, no
# new numeric radius is invented: the runnable default is ``panel``.

PUPIL_GEOMETRY_DECISION_SCHEMA = "pupil_geometry_decision/1"
GATE_MODES = ("panel", "radius")
#: Runnable default while the s2b3 ruling is pending: do not gate (panel mode).
DEFAULT_PUPIL_GEOMETRY_MODE = "panel"

#: Ruling-file contract (the bench lane produces the file; this module only reads
#: it).  The conventional location is
#: ``<root>/<date>/pupil_geometry_decision.json`` -- e.g.
#: ``data/debug/pupil_geometry/20261210/pupil_geometry_decision.json`` -- and the
#: fields are::
#:
#:     {
#:       "schema": "pupil_geometry_decision/1",   # optional, echoed only
#:       "mode": "panel" | "radius",
#:       "radius_panel_px": <number|null>,        # required when mode="radius"
#:       "center_panel_px": [x, y],               # optional; default bench centre
#:       "source": "<who/when, e.g. s2b3>",
#:       "evidence": "<free text or object pointing at the measurement>"
#:     }
#:
#: No numeric value is hard-coded here on purpose: the s2b3 ruling is the bench
#: lane's output, so this module must stay agnostic to whatever radius it rules.
PUPIL_GEOMETRY_DECISION_FILENAME = "pupil_geometry_decision.json"
#: Where :func:`resolve_pupil_geometry` looks for a ruling unless told otherwise.
DEFAULT_PUPIL_GEOMETRY_DECISION_ROOT = Path("data/debug/pupil_geometry")


@dataclass(frozen=True)
class PupilGeometryDecision:
    """A replaceable pupil-geometry ruling.

    ``mode="panel"`` means the illumination covers (nearly) the whole panel, so
    gating is a no-op; ``mode="radius"`` uses ``radius_panel_px`` around
    ``center_panel_xy``.  ``source`` records where the ruling came from (e.g.
    ``"s2b3"``) so a report can trace the number back to its measurement.
    """

    mode: str
    radius_panel_px: float | None
    center_panel_xy: tuple[float, float]
    source: str
    evidence: Any = None

    def __post_init__(self) -> None:
        if self.mode not in GATE_MODES:
            raise ValueError(
                f"unknown pupil geometry mode {self.mode!r}; expected one of {GATE_MODES}"
            )
        if self.mode == "radius":
            radius = self.radius_panel_px
            if radius is None or not np.isfinite(radius) or radius <= 0:
                raise ValueError(
                    "mode='radius' needs a finite positive radius_panel_px, "
                    f"got {radius!r}"
                )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "PupilGeometryDecision":
        """Parse a ruling mapping (the parsed decision JSON)."""
        mode = str(mapping.get("mode", DEFAULT_PUPIL_GEOMETRY_MODE))
        raw_radius = mapping.get("radius_panel_px", mapping.get("radius"))
        radius = None if raw_radius is None else float(raw_radius)
        raw_center = mapping.get(
            "center_panel_px",
            mapping.get("center_panel_xy", mapping.get("center", DEFAULT_PUPIL_CENTRE_PX)),
        )
        center = (float(raw_center[0]), float(raw_center[1]))
        source = str(mapping.get("source", "unspecified"))
        return cls(
            mode=mode,
            radius_panel_px=radius,
            center_panel_xy=center,
            source=source,
            evidence=mapping.get("evidence"),
        )

    @classmethod
    def panel(
        cls,
        *,
        center_panel_xy: tuple[float, float] = DEFAULT_PUPIL_CENTRE_PX,
        source: str = "default-panel",
    ) -> "PupilGeometryDecision":
        """The no-gate ruling (illumination covers the panel)."""
        return cls(
            mode="panel",
            radius_panel_px=None,
            center_panel_xy=center_panel_xy,
            source=source,
        )


def load_pupil_geometry_decision(path: str | Path) -> PupilGeometryDecision:
    """Read a ruling JSON file into a :class:`PupilGeometryDecision`."""
    import json

    mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    return PupilGeometryDecision.from_mapping(mapping)


def find_latest_pupil_geometry_decision(root: str | Path) -> Path | None:
    """Return the newest ruling file under ``root`` (or ``None``).

    ``root`` may be a ruling file itself, the directory holding one, or the
    dated parent (``.../<date>/pupil_geometry_decision.json``); the newest dated
    sub-directory wins so a later ruling automatically supersedes an earlier one.
    """
    root = Path(root)
    if root.is_file():
        return root
    if not root.is_dir():
        return None
    direct = root / PUPIL_GEOMETRY_DECISION_FILENAME
    if direct.is_file():
        return direct
    candidates = sorted(
        (
            path
            for path in root.glob(f"*/{PUPIL_GEOMETRY_DECISION_FILENAME}")
            if path.is_file()
        ),
        key=lambda path: path.parent.name,
    )
    return candidates[-1] if candidates else None


def panel_cover_radius_px(
    panel_shape: tuple[int, int] = (SLM_PANEL_H, SLM_PANEL_W),
    centre_xy_px: tuple[float, float] = DEFAULT_PUPIL_CENTRE_PX,
) -> float:
    """Radius from ``centre_xy_px`` that covers every panel corner.

    A gate with this radius has an all-ones mask, which is exactly "not
    gating" -- but it keeps one code path, so the energy ledger is computed the
    same way for both calibers and the two discard fractions stay comparable.
    """
    height, width = panel_shape
    cx, cy = centre_xy_px
    corners = (
        (0.0, 0.0),
        (width - 1.0, 0.0),
        (0.0, height - 1.0),
        (width - 1.0, height - 1.0),
    )
    return float(max(np.hypot(x - cx, y - cy) for x, y in corners))


def resolve_pupil_geometry(
    decision: PupilGeometryDecision | Mapping[str, Any] | None = None,
    bench_geometry: Mapping[str, Any] | Any | None = None,
    *,
    decision_path: str | Path | None = None,
    decision_root: str | Path | None = DEFAULT_PUPIL_GEOMETRY_DECISION_ROOT,
    default_mode: str = DEFAULT_PUPIL_GEOMETRY_MODE,
) -> PupilGeometryDecision:
    """Resolve the operative pupil geometry by priority.

    1. an explicit ``decision`` object/mapping wins, in whichever mode it declares;
    2. otherwise an explicit ``decision_path`` file is read (it must exist);
    3. otherwise the newest ruling under ``decision_root``
       (``<root>/<date>/pupil_geometry_decision.json``) is used when present;
    4. otherwise the historical ``bench_geometry`` record is used unchanged as a
       ``radius`` ruling (the fallback path is *not* altered);
    5. with none of the above, the runnable default is ``default_mode`` (panel),
       because the 262 px disc is disproven and no replacement number is invented.

    Pass ``decision_root=None`` to disable the convention lookup entirely (tests
    and callers that must not touch the filesystem).
    """
    if decision is not None:
        if isinstance(decision, PupilGeometryDecision):
            return decision
        return PupilGeometryDecision.from_mapping(decision)
    if decision_path is not None:
        path = Path(decision_path)
        if not path.is_file():
            raise FileNotFoundError(f"pupil geometry ruling not found: {path}")
        return load_pupil_geometry_decision(path)
    if decision_root is not None:
        found = find_latest_pupil_geometry_decision(decision_root)
        if found is not None:
            return load_pupil_geometry_decision(found)
    if bench_geometry is not None:
        return PupilGeometryDecision(
            mode="radius",
            radius_panel_px=gate_radius_px(bench_geometry),
            center_panel_xy=DEFAULT_PUPIL_CENTRE_PX,
            source="bench_geometry",
        )
    if default_mode == "panel":
        return PupilGeometryDecision.panel()
    raise ValueError(
        "no pupil geometry ruling and no bench_geometry fallback; "
        f"default_mode={default_mode!r} cannot resolve without a radius source"
    )


def gates_from_decision(
    decision: PupilGeometryDecision,
    *,
    panel_shape: tuple[int, int] = (SLM_PANEL_H, SLM_PANEL_W),
) -> tuple[PupilGate, PupilGate]:
    """Build the command-phase and illumination gates for a ruling.

    Both gates share one centre and radius.  In ``panel`` mode the radius is
    the panel-cover radius, so both masks are all-ones (equivalent to no gate).
    """
    if decision.mode == "panel":
        radius = panel_cover_radius_px(panel_shape, decision.center_panel_xy)
    else:
        assert decision.radius_panel_px is not None
        radius = float(decision.radius_panel_px)
    command = PupilGate(
        centre_xy_px=decision.center_panel_xy,
        radius_px=radius,
        panel_shape=panel_shape,
    )
    illumination = PupilGate(
        centre_xy_px=decision.center_panel_xy,
        radius_px=radius,
        panel_shape=panel_shape,
    )
    return command, illumination


def resolve_pupil_gates(
    decision: PupilGeometryDecision | Mapping[str, Any] | None = None,
    bench_geometry: Mapping[str, Any] | Any | None = None,
    *,
    panel_shape: tuple[int, int] = (SLM_PANEL_H, SLM_PANEL_W),
    decision_path: str | Path | None = None,
    decision_root: str | Path | None = DEFAULT_PUPIL_GEOMETRY_DECISION_ROOT,
    default_mode: str = DEFAULT_PUPIL_GEOMETRY_MODE,
) -> tuple[PupilGeometryDecision, tuple[PupilGate, PupilGate]]:
    """Resolve the ruling and build both gates in one call."""
    resolved = resolve_pupil_geometry(
        decision,
        bench_geometry,
        decision_path=decision_path,
        decision_root=decision_root,
        default_mode=default_mode,
    )
    return resolved, gates_from_decision(resolved, panel_shape=panel_shape)


def gate_energy_ledger_for_decision(
    phase_rad: npt.NDArray[np.floating],
    decision: PupilGeometryDecision,
    *,
    panel_shape: tuple[int, int] = (SLM_PANEL_H, SLM_PANEL_W),
    piston_rad: float = 0.0,
) -> dict[str, Any]:
    """Energy ledger tagged with the ruling that produced it.

    Adds ``gate_mode`` / ``gate_radius_panel_px`` / ``gate_source`` to the plain
    ledger so the two calibers (e.g. R=262 vs panel) can be tabulated side by
    side, including the gate-discard fraction for each.
    """
    command, _ = gates_from_decision(decision, panel_shape=panel_shape)
    ledger = gate_energy_ledger(phase_rad, command, piston_rad=piston_rad)
    ledger.update(
        {
            "gate_mode": decision.mode,
            "gate_radius_panel_px": float(command.radius_px),
            "gate_source": decision.source,
        }
    )
    return ledger