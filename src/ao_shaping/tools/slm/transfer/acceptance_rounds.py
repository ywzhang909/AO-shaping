"""Round layout, acceptance verdicts, and record-writing helpers for transfer sessions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any


@dataclass(frozen=True)
class SessionRound:
    """Directory layout and per-round policy derived from one round index."""

    index: int
    out: Path
    suffix: str
    fit_dir: Path
    model_dir: Path
    anchored_dir: Path
    prefix: str
    train_all: bool

    @classmethod
    def at(cls, out: Path, index: int) -> SessionRound:
        suffix = "" if index == 0 else f".round{index}"
        prefix = "" if index == 0 else f"acceptance_round_{index}_"
        return cls(
            index=index,
            out=out,
            suffix=suffix,
            fit_dir=out / f"fit{suffix}",
            model_dir=out / f"model{suffix}",
            anchored_dir=out / f"anchored{suffix}",
            prefix=prefix,
            # Round >= 1 folds the validation phases into training.
            train_all=index > 0,
        )


@dataclass(frozen=True)
class AcceptanceVerdict:
    """Fit-quality acceptance decision with its measured values."""

    accepted: bool
    correlation: float | None
    relative_l2: float | None

    @classmethod
    def from_quality(
        cls,
        quality: dict[str, float] | None,
        *,
        lower: float,
        upper: float,
    ) -> AcceptanceVerdict:
        if quality is None:
            return cls(accepted=False, correlation=None, relative_l2=None)
        correlation = quality["correlation"]
        relative_l2 = quality["relative_l2"]
        return cls(
            accepted=correlation >= lower and relative_l2 <= upper,
            correlation=correlation,
            relative_l2=relative_l2,
        )


def fit_request(
    config: Any,
    *,
    dataset: Any,
    samples: int,
    device: Any,
    warm_start: Path,
    round: SessionRound,
    flat_frame: Any,
) -> SimpleNamespace:
    return SimpleNamespace(
        dataset=dataset,
        checkpoint=warm_start,
        out=round.fit_dir,
        iterations=config.iterations,
        patience=config.patience,
        min_delta=config.min_delta,
        span=120,
        samples=samples,
        device=device,
        amplitude_center_lr=config.amplitude_center_lr,
        adaptation=config.adaptation if config.checkpoint else "full",
        train_all=round.train_all,
        debug_weights=config.debug_weights,
        flat_frame=flat_frame,
    )


def stage_options(
    config: Any,
    *,
    checkpoint: Path,
    zero: Any,
    fit_dir: Path,
    device: Any,
) -> dict[str, Any]:
    return dict(
        checkpoint=checkpoint,
        zero_xy=zero,
        best_phase_sidecar_dir=fit_dir,
        period=config.period,
        side=config.side,
        window_span=config.window_span,
        window_step=config.window_step,
        zero_radius=config.zero_radius,
        core_margin=config.core_margin,
        bit_depth=config.bit_depth,
        initial_phase=config.initial_phase,
        random_seed=config.seed,
        phase_lr=config.phase_lr,
        phase_rms_cap=config.phase_rms_cap,
        adaptive_step=config.adaptive_step,
        adaptive_exposure=config.adaptive_exposure,
        accept_metric=config.accept_metric,
        objective=config.objective,
        shapes=list(config.shapes),
        updates=config.updates,
        candidates=config.candidates,
        frames=config.frames,
        abba=config.abba,
        acceptance_enabled=bool(config.acceptance_enabled),
        device=device,
        camera=config.camera,
        cam_id=config.cam_id,
        slm_number=config.slm_number,
        tilt=getattr(config, "tilt", False),
        aspect_ratio=getattr(config, "aspect_ratio", 2.0),
        async_capture_write=getattr(config, "async_capture_write", True),
    )


def model_block_args(
    config: Any,
    options: dict[str, Any],
    round: SessionRound,
    *,
    on_frame: Any,
) -> SimpleNamespace:
    return SimpleNamespace(
        **options,
        out=round.model_dir,
        seed_run=config.seed_run,
        seed_policy=config.seed_policy,
        mode="model",
        blocks=2,
        execute=True,
        on_frame=on_frame,
    )


def anchored_stage_inputs(
    config: Any,
    options: dict[str, Any],
    round: SessionRound,
    *,
    light: bool,
) -> tuple[dict[str, Any], Path | None, str]:
    if light:
        return dict(options, updates=1, abba=True), config.seed_run if config.seed_run else None, "strict"
    seed_run = (
        config.seed_run
        if not config.calibration_enabled
        and (config.seed_run or config.initial_phase != "gs")
        else round.model_dir
    )
    seed_policy = (
        config.seed_policy
        if config.seed_run and not config.calibration_enabled
        else "strict"
    )
    return options, seed_run, seed_policy


def anchored_block_args(
    config: Any,
    options: dict[str, Any],
    round: SessionRound,
    *,
    seed_run: Path | None,
    seed_policy: str,
    on_frame: Any,
) -> SimpleNamespace:
    return SimpleNamespace(
        **options,
        out=round.anchored_dir,
        seed_run=seed_run,
        seed_policy=seed_policy,
        mode="anchored",
        blocks=config.blocks,
        execute=True,
        on_frame=on_frame,
    )


def offline_stage_name(config: Any) -> str:
    if config.seed_run:
        return "transferred_phase_differentiable_synthesis"
    if config.initial_phase == "gs":
        return "GS_and_differentiable_synthesis"
    return "cold_differentiable_synthesis"


def write_round_audit(round: SessionRound, result: dict[str, Any]) -> None:
    (round.out / f"audit{round.suffix}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )


def round_record(round: SessionRound, verdict: AcceptanceVerdict) -> dict[str, Any]:
    return dict(
        round=round.index,
        train_all=round.train_all,
        measured_correlation=verdict.correlation,
        measured_relative_l2=verdict.relative_l2,
        accepted=verdict.accepted,
        fit_directory=str(round.fit_dir.relative_to(round.out)),
        anchored_directory=str(round.anchored_dir.relative_to(round.out)),
    )


def record_round(
    out: Path,
    rounds: list[dict[str, Any]],
    entry: dict[str, Any],
    *,
    enabled: bool,
) -> None:
    rounds.append(entry)
    if enabled:
        # Only the looped path writes the round record: with the gate off the
        # session directory keeps exactly the artifacts it had before.
        (out / "rounds.json").write_text(
            json.dumps(rounds, indent=2), encoding="utf-8"
        )


def summary_anchor_dir(out: Path, last_round: int) -> Path:
    return out / (f"anchored.round{last_round}" if last_round else "anchored")
