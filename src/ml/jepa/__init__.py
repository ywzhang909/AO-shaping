"""Small hand-written JEPA variants for AO-shaping offline simulation.

Scope
=====
This package implements the *mechanisms* of I-JEPA (EMA target encoder plus
context-to-target latent prediction) and of the action-conditioned branch of
V-JEPA 2 (latent transition prediction), at a scale that fits a single shared
laptop GPU.  It is a reduced-scale reproduction with optical adaptations, not a
reproduction of the original paper's data or compute.

The two public learners share one patch-token encoder:

    frames --context encoder--> context tokens --predictor--> target latents
    frames --EMA target encoder--> target latents (stop gradient)

    (frame_t, action_t) --context encoder + action embedding--> latent_{t+1}
    frame_{t+1} --EMA target encoder--> target latent (stop gradient)

See ``report/beam-shaping/logs/daily/jepa_offline_protocol_20261217.md`` for the frozen experiment
protocol and ``report/beam-shaping/logs/daily/jepa_sota_survey_20261217.md`` for the source survey.
"""

from __future__ import annotations

from ml.jepa.acjepa import ActionJEPA
from ml.jepa.config import ActionJepaConfig, EncoderConfig, IJepaConfig
from ml.jepa.encoder import PatchEncoder
from ml.jepa.ijepa import IJepa, sample_blocks, sigreg
from ml.jepa.probe import FrozenProbe, ProbeConfig, fit_probe, predict

__all__ = [
    "ActionJepaConfig",
    "ActionJEPA",
    "EncoderConfig",
    "FrozenProbe",
    "IJepa",
    "IJepaConfig",
    "PatchEncoder",
    "ProbeConfig",
    "fit_probe",
    "predict",
    "sample_blocks",
    "sigreg",
]
