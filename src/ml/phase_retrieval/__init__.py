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
    pupil_mask,
    read_phasegan_h5,
    set_deterministic,
    wrap_phase,
)
from ml.phase_retrieval.registry import (
    BARE_MODELS,
    EFFECTIVE_FRCM_MAX,
    EFFECTIVE_MAE_MAX,
    EFFECTIVE_SSIM_MIN,
    NEURAL_ALGORITHMS,
    SimulationVerdict,
    all_verdicts,
    bare_model_phase,
    build_effective_adapter,
    build_trained_model,
    effective_algorithms,
    load_trained_weights,
    sim_verdict,
)

__all__ = [
    "ADAPTER_REGISTRY",
    "ALGORITHM_ORDER",
    "BARE_MODELS",
    "AlgorithmUnavailableError",
    "DeepCDIAdapter",
    "EFFECTIVE_FRCM_MAX",
    "EFFECTIVE_MAE_MAX",
    "EFFECTIVE_SSIM_MIN",
    "FourierGSNetAdapter",
    "FresnelConfig",
    "GSDirectUnrollingAdapter",
    "GradientDescentAdapter",
    "Mode",
    "NEURAL_ALGORITHMS",
    "NewtonRaphsonAdapter",
    "PhaseResult",
    "SLMPanelConfig",
    "SiSPRNetAdapter",
    "SimulationVerdict",
    "all_verdicts",
    "bare_model_phase",
    "build_adapter",
    "build_effective_adapter",
    "build_trained_model",
    "effective_algorithms",
    "load_trained_weights",
    "phase_to_slm_grayscale",
    "phase_to_slm_panel",
    "pupil_mask",
    "read_phasegan_h5",
    "set_deterministic",
    "sim_verdict",
    "wrap_phase",
]
