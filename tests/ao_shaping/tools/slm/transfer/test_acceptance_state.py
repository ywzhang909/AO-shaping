"""Offline contract tests for the transfer acceptance ladder (no hardware).

The GUI state machine lives in ``closed_loop_shaping.py``; these tests only pin
``acceptance_state.py``'s pure contract:

* ``accepted`` is reachable only from ``device_pass`` and needs its own
  independent CCD evidence;
* a ``rejected`` candidate is final and can never become accepted;
* the measured best phase may only be recorded from ``device_pass``.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from ao_shaping.tools.slm.transfer.acceptance_state import (
    AcceptanceContractError,
    AcceptanceState,
    CandidateHistory,
    EvidenceRecord,
    StateTransition,
    record_best_phase,
    validate_history,
    validate_transition,
)


def _ccd(evidence_id: str, *, independent: bool = True) -> EvidenceRecord:
    return EvidenceRecord(evidence_id=evidence_id, kind="ccd", independent=independent)


def _model(evidence_id: str = "model-r1") -> EvidenceRecord:
    return EvidenceRecord(evidence_id=evidence_id, kind="model")


def _device_pass_history() -> CandidateHistory:
    return (
        CandidateHistory("cand-1")
        .advance(AcceptanceState.MODEL_PASS, evidence=(_model(),))
        .advance(
            AcceptanceState.DEVICE_PASS,
            reason="independent CCD pass",
            evidence=(_ccd("ccd-device-pass"),),
        )
    )


def test_the_four_step_ladder_reaches_accepted() -> None:
    history = _device_pass_history().advance(
        AcceptanceState.ACCEPTED,
        reason="independent acceptance capture",
        evidence=(_ccd("ccd-accept"),),
    )

    assert history.state is AcceptanceState.ACCEPTED
    assert history.is_accepted is True
    assert history.is_rejected is False
    assert [step.to_state for step in history.transitions] == [
        AcceptanceState.MODEL_PASS,
        AcceptanceState.DEVICE_PASS,
        AcceptanceState.ACCEPTED,
    ]


def test_accepted_can_only_be_reached_from_device_pass() -> None:
    model_only = CandidateHistory("cand-1").advance(AcceptanceState.MODEL_PASS)

    with pytest.raises(
        AcceptanceContractError, match="accepted must come from device_pass"
    ):
        model_only.advance(AcceptanceState.ACCEPTED, evidence=(_ccd("ccd-1"),))

    with pytest.raises(
        AcceptanceContractError, match="accepted must come from device_pass"
    ):
        CandidateHistory("cand-1").advance(
            AcceptanceState.ACCEPTED, evidence=(_ccd("ccd-1"),)
        )


def test_skipping_device_pass_is_rejected() -> None:
    step = StateTransition(
        candidate_id="cand-1",
        from_state=AcceptanceState.MODEL_PASS,
        to_state=AcceptanceState.ACCEPTED,
        evidence=(_ccd("ccd-1"),),
    )

    with pytest.raises(AcceptanceContractError):
        validate_transition(step)


def test_device_pass_requires_an_independent_ccd_record() -> None:
    with pytest.raises(AcceptanceContractError, match="independent CCD"):
        CandidateHistory("cand-1").advance(AcceptanceState.MODEL_PASS).advance(
            AcceptanceState.DEVICE_PASS, evidence=(_model(),)
        )

    with pytest.raises(AcceptanceContractError, match="independent CCD"):
        CandidateHistory("cand-1").advance(AcceptanceState.MODEL_PASS).advance(
            AcceptanceState.DEVICE_PASS,
            evidence=(_ccd("shared-capture", independent=False),),
        )


def test_accepted_needs_its_own_ccd_capture_not_the_device_pass_one() -> None:
    device_pass = _device_pass_history()

    with pytest.raises(AcceptanceContractError, match="independent CCD"):
        device_pass.advance(AcceptanceState.ACCEPTED)

    with pytest.raises(AcceptanceContractError, match="already used"):
        device_pass.advance(
            AcceptanceState.ACCEPTED, evidence=(_ccd("ccd-device-pass"),)
        )


def test_rejected_is_terminal_and_can_never_become_accepted() -> None:
    rejected = CandidateHistory("cand-1").advance(
        AcceptanceState.REJECTED, reason="model gate failed"
    )

    assert rejected.is_rejected is True
    assert rejected.is_accepted is False

    for target in (AcceptanceState.MODEL_PASS, AcceptanceState.DEVICE_PASS):
        with pytest.raises(AcceptanceContractError):
            rejected.advance(target, evidence=(_ccd("fresh"),))

    with pytest.raises(
        AcceptanceContractError, match="accepted must come from device_pass"
    ):
        rejected.advance(AcceptanceState.ACCEPTED, evidence=(_ccd("fresh"),))


def test_a_rejected_candidate_is_never_the_final_accepted_state() -> None:
    history = (
        CandidateHistory("cand-1")
        .advance(AcceptanceState.MODEL_PASS)
        .advance(AcceptanceState.REJECTED, reason="strength gate failed")
    )

    assert history.state is AcceptanceState.REJECTED
    assert history.transitions[-1].to_state is not AcceptanceState.ACCEPTED


def test_noop_and_backwards_steps_are_rejected() -> None:
    with pytest.raises(AcceptanceContractError, match="no-op"):
        CandidateHistory("cand-1").advance(AcceptanceState.PROPOSAL)

    passed = CandidateHistory("cand-1").advance(AcceptanceState.MODEL_PASS)
    with pytest.raises(AcceptanceContractError):
        passed.advance(AcceptanceState.PROPOSAL)


def test_a_history_cannot_mix_candidates() -> None:
    foreign = StateTransition(
        candidate_id="cand-2",
        from_state=AcceptanceState.PROPOSAL,
        to_state=AcceptanceState.MODEL_PASS,
    )

    with pytest.raises(AcceptanceContractError, match="mixes candidates"):
        validate_history((foreign,), candidate_id="cand-1")


def test_best_phase_is_recorded_from_device_pass_with_its_evidence() -> None:
    history = _device_pass_history()
    record = history.record_best_phase(
        phase_source="phases/best_measured.npy",
        evidence=(_ccd("ccd-best-phase"),),
    )

    assert record.candidate_id == "cand-1"
    assert record.phase_source == "phases/best_measured.npy"
    assert record.recorded_from is AcceptanceState.DEVICE_PASS
    assert [item.evidence_id for item in record.evidence] == ["ccd-best-phase"]


@pytest.mark.parametrize(
    "state",
    [AcceptanceState.PROPOSAL, AcceptanceState.MODEL_PASS, AcceptanceState.REJECTED],
)
def test_best_phase_cannot_be_saved_before_device_pass(state: AcceptanceState) -> None:
    with pytest.raises(AcceptanceContractError, match="device_pass"):
        record_best_phase(
            candidate_id="cand-1",
            state=state,
            phase_source="phases/predicted.npy",
            evidence=(_ccd("ccd-1"),),
        )


def test_best_phase_needs_the_ccd_evidence_that_measured_it() -> None:
    with pytest.raises(AcceptanceContractError, match="CCD"):
        record_best_phase(
            candidate_id="cand-1",
            state=AcceptanceState.DEVICE_PASS,
            phase_source="phases/best_measured.npy",
        )


def test_state_transition_is_immutable() -> None:
    step = StateTransition(
        candidate_id="cand-1",
        from_state=AcceptanceState.PROPOSAL,
        to_state=AcceptanceState.MODEL_PASS,
    )

    with pytest.raises(FrozenInstanceError):
        step.to_state = AcceptanceState.ACCEPTED  # type: ignore[misc]
