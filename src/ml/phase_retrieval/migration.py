"""Migration layer: project inputs -> algorithms -> SLM-compatible phase.

Bridges the project's beam-shaping conventions (``ml.gsnet.dataset`` source /
target maps, SLM panel 1920x1200 with frozen pupil geometry, 2*pi grayscale
encoding) to the six unified phase-retrieval / phase-design adapters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ml.phase_retrieval.adapters import build_adapter
from ml.phase_retrieval.base import (
    Mode,
    PhaseResult,
    SLMPanelConfig,
    phase_to_slm_grayscale,
    phase_to_slm_panel,
    read_phasegan_h5,
)


@dataclass
class MigrationOutput:
    """SLM-ready output of one algorithm invocation."""

    algorithm: str
    mode: Mode
    phase_map: np.ndarray
    slm_panel_rad: np.ndarray
    slm_grayscale: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


def slm_encode_result(
    result: PhaseResult,
    config: SLMPanelConfig | None = None,
) -> MigrationOutput:
    """Convert a :class:`PhaseResult` to panel radians and uint16 grayscale."""
    cfg = config or SLMPanelConfig()
    panel = phase_to_slm_panel(result.phase, cfg)
    # Encode only inside the pupil (outside is zero, matching the panel).
    gray = phase_to_slm_grayscale(panel, max_grayscale=cfg.two_pi_grayscale)
    return MigrationOutput(
        algorithm=result.algorithm,
        mode=result.mode,
        phase_map=result.phase,
        slm_panel_rad=panel,
        slm_grayscale=gray,
        meta=dict(result.meta),
    )


def run_design_for_project(
    algorithm: str,
    target_intensity: np.ndarray,
    source_intensity: np.ndarray | None = None,
    *,
    config: SLMPanelConfig | None = None,
    adapter_kwargs: dict[str, Any] | None = None,
) -> MigrationOutput:
    """Design a phase for a target intensity and encode it for the project SLM."""
    adapter = build_adapter(algorithm, **(adapter_kwargs or {}))
    result = adapter.design_phase(target_intensity, source_intensity)
    return slm_encode_result(result, config)


def run_recover_from_phasegan(
    algorithm: str,
    h5_path: str,
    *,
    config: SLMPanelConfig | None = None,
    adapter_kwargs: dict[str, Any] | None = None,
) -> tuple[MigrationOutput, np.ndarray]:
    """Recover phase from a PhaseGAN sample and encode it for the SLM.

    Returns the migration output and the ground-truth wrapped phase from the
    sample (for reconstruction diagnostics only).
    """
    intensity, truth = read_phasegan_h5(h5_path)
    adapter = build_adapter(algorithm, **(adapter_kwargs or {}))
    result = adapter.recover_phase(intensity)
    return slm_encode_result(result, config), truth
