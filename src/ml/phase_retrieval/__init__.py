"""Unified phase-retrieval and phase-design algorithms (Yan et al. 2026).

Public API:
    * :class:`Mode`, :class:`PhaseResult`, :class:`SLMPanelConfig`
    * adapters: :class:`FourierGSNetAdapter`, :class:`GSDirectUnrollingAdapter`,
      :class:`SiSPRNetAdapter`, :class:`DeepCDIAdapter`,
      :class:`GradientDescentAdapter`, :class:`NewtonRaphsonAdapter`
    * :func:`build_adapter`, :data:`ALGORITHM_ORDER`
    * metrics: :func:`ml.phase_retrieval.metrics.evaluate_phase_pair`
    * migration: :func:`ml.phase_retrieval.migration.run_design_for_project`
"""

from ml.phase_retrieval.adapters import (
    ALGORITHM_ORDER,
    ADAPTER_REGISTRY,
    DeepCDIAdapter,
    FourierGSNetAdapter,
    FresnelConfig,
    GSDirectUnrollingAdapter,
    GradientDescentAdapter,
    NewtonRaphsonAdapter,
    SiSPRNetAdapter,
    build_adapter,
)
from ml.phase_retrieval.base import (
    AlgorithmUnavailableError,
    Mode,
    PhaseResult,
    SLMPanelConfig,
    phase_to_slm_grayscale,
    phase_to_slm_panel,
    read_phasegan_h5,
    set_deterministic,
    wrap_phase,
)

__all__ = [
    "ADAPTER_REGISTRY",
    "ALGORITHM_ORDER",
    "AlgorithmUnavailableError",
    "DeepCDIAdapter",
    "FourierGSNetAdapter",
    "FresnelConfig",
    "GSDirectUnrollingAdapter",
    "GradientDescentAdapter",
    "Mode",
    "NewtonRaphsonAdapter",
    "PhaseResult",
    "SLMPanelConfig",
    "SiSPRNetAdapter",
    "build_adapter",
    "phase_to_slm_grayscale",
    "phase_to_slm_panel",
    "read_phasegan_h5",
    "set_deterministic",
    "wrap_phase",
]
