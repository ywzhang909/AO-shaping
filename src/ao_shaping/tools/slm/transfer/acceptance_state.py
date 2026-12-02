"""Acceptance-state contract for a transfer-shaping candidate (offline, pure).

Why this module exists
----------------------
A candidate phase is first a *proposal* produced by the model, then passes the
held-out *model* gate, then passes an *independent* CCD measurement, and only
then may be *accepted*.  The real GUI state machine lives in
``ao_shaping.gui.slm.closed_loop_shaping``; this module deliberately does **not**
replace it and is never imported by the GUI yet.  It pins the ladder and the
evidence rules so that file's owner can import them instead of re-deriving the
contract, and so the contract can be tested without a camera or an SLM.

The ladder is::

    proposal -> model_pass -> device_pass -> accepted

``rejected`` is reachable from any active state and is terminal, as is
``accepted``.  The rules enforced here:

* ``accepted`` is reachable only from ``device_pass``.  ``proposal -> accepted``
  and ``model_pass -> accepted`` are rejected: a model score is not a device
  measurement.
* Transitions into ``device_pass`` and ``accepted`` each need an *independent*
  CCD evidence record (``EvidenceRecord(kind="ccd", independent=True)``).  The
  record used for acceptance must be a different capture from the record used
  for the device pass -- two acceptance steps never share one capture.
* A rejected candidate is final: no later transition may leave ``rejected``, so
  it can never become the final accepted state.
* The measured best phase may only be saved/restored from a ``device_pass``
  state (see :func:`record_best_phase`).  Recording it from ``proposal`` or
  ``model_pass`` would label a prediction as a measurement.

Integration note: ``closed_loop_shaping.py`` keeps its own behaviour and
call sites; wiring these functions into it is that file's owning lane's task.
Nothing here imports a camera, an SLM, a laser or the GUI.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "BEST_PHASE_ALLOWED_STATES",
    "CCD_EVIDENCE_KIND",
    "AcceptanceContractError",
    "AcceptanceState",
    "BestPhaseRecord",
    "CandidateHistory",
    "EvidenceRecord",
    "StateTransition",
    "record_best_phase",
    "validate_history",
    "validate_transition",
]

#: ``EvidenceRecord.kind`` used for a real CCD capture.  Only a record with this
#: kind (and ``independent=True``) satisfies the device/accept evidence gate.
CCD_EVIDENCE_KIND = "ccd"


class AcceptanceState(StrEnum):
    """Where a candidate sits in the acceptance ladder (JSON-friendly values)."""

    PROPOSAL = "proposal"
    MODEL_PASS = "model_pass"
    DEVICE_PASS = "device_pass"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class AcceptanceContractError(ValueError):
    """A transition or history violates the acceptance ladder."""


#: Legal moves.  Anything else -- skipping ``device_pass``, leaving a terminal
#: state, or walking backwards -- is an :class:`AcceptanceContractError`.
ALLOWED_TRANSITIONS: dict[AcceptanceState, frozenset[AcceptanceState]] = {
    AcceptanceState.PROPOSAL: frozenset(
        {AcceptanceState.MODEL_PASS, AcceptanceState.REJECTED}
    ),
    AcceptanceState.MODEL_PASS: frozenset(
        {AcceptanceState.DEVICE_PASS, AcceptanceState.REJECTED}
    ),
    AcceptanceState.DEVICE_PASS: frozenset(
        {AcceptanceState.ACCEPTED, AcceptanceState.REJECTED}
    ),
    AcceptanceState.ACCEPTED: frozenset(),
    AcceptanceState.REJECTED: frozenset(),
}

#: The only state from which the measured best phase may be saved or restored.
BEST_PHASE_ALLOWED_STATES: frozenset[AcceptanceState] = frozenset(
    {AcceptanceState.DEVICE_PASS}
)


def _coerce_state(value: AcceptanceState | str) -> AcceptanceState:
    """Accept an enum or its JSON string value; anything else is a contract error."""
    try:
        return AcceptanceState(value)
    except ValueError as exc:
        raise AcceptanceContractError(
            f"unknown acceptance state {value!r}; expected one of "
            f"{[state.value for state in AcceptanceState]}"
        ) from exc


@dataclass(frozen=True)
class EvidenceRecord:
    """One evidence item attached to a transition.

    Attributes:
        evidence_id: Identity of the capture/record.  Reusing the same id in a
            second step breaks the "independent evidence" rule enforced by
            :func:`validate_history`.
        kind: ``"ccd"`` for a measured CCD capture; other labels (for example a
            model score) are allowed on the transition but never satisfy the
            device/accept gate.
        independent: Whether this record is an independent measurement.  A
            reused or derived record must set this to ``False`` and cannot
            promote a candidate.
        note: Optional human-readable provenance.
    """

    evidence_id: str
    kind: str = CCD_EVIDENCE_KIND
    independent: bool = True
    note: str = ""

    def __post_init__(self) -> None:
        if not self.evidence_id.strip():
            raise AcceptanceContractError("evidence_id must not be empty")
        if not self.kind.strip():
            raise AcceptanceContractError("evidence kind must not be empty")

    @property
    def is_independent_ccd(self) -> bool:
        """Whether this record can satisfy a device/accept evidence gate."""
        return self.kind == CCD_EVIDENCE_KIND and self.independent


@dataclass(frozen=True)
class StateTransition:
    """An immutable step of one candidate's history.

    Attributes:
        candidate_id: The candidate this step belongs to.
        from_state: State before the step.
        to_state: State after the step.
        reason: Why the step happened (kept verbatim in the record).
        evidence: Records backing the step.  A ``device_pass`` or ``accepted``
            step needs at least one independent CCD record.
    """

    candidate_id: str
    from_state: AcceptanceState
    to_state: AcceptanceState
    reason: str = ""
    evidence: tuple[EvidenceRecord, ...] = ()

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise AcceptanceContractError("candidate_id must not be empty")
        object.__setattr__(self, "from_state", _coerce_state(self.from_state))
        object.__setattr__(self, "to_state", _coerce_state(self.to_state))
        object.__setattr__(self, "evidence", tuple(self.evidence))

    @property
    def independent_ccd_evidence(self) -> tuple[EvidenceRecord, ...]:
        """The subset of ``evidence`` that satisfies the CCD gate."""
        return tuple(record for record in self.evidence if record.is_independent_ccd)


def validate_transition(transition: StateTransition) -> None:
    """Raise :class:`AcceptanceContractError` if one step is not legal.

    This is the single-step check used by :class:`CandidateHistory`; it cannot
    know about earlier steps (contiguity and evidence reuse are checked by
    :func:`validate_history`).
    """
    source = transition.from_state
    target = transition.to_state

    if source is target:
        raise AcceptanceContractError(
            f"{transition.candidate_id}: {source.value} -> {target.value} is a no-op"
        )

    if target not in ALLOWED_TRANSITIONS[source]:
        if (
            target is AcceptanceState.ACCEPTED
            and source is not AcceptanceState.DEVICE_PASS
        ):
            raise AcceptanceContractError(
                f"{transition.candidate_id}: accepted must come from device_pass, "
                f"not {source.value}; a model score is not a device measurement"
            )
        if source in (AcceptanceState.ACCEPTED, AcceptanceState.REJECTED):
            raise AcceptanceContractError(
                f"{transition.candidate_id}: {source.value} is terminal; "
                f"cannot move to {target.value}"
            )
        raise AcceptanceContractError(
            f"{transition.candidate_id}: illegal transition "
            f"{source.value} -> {target.value}; the only forward ladder is "
            "proposal -> model_pass -> device_pass -> accepted"
        )

    if target in (AcceptanceState.DEVICE_PASS, AcceptanceState.ACCEPTED):
        if not transition.independent_ccd_evidence:
            raise AcceptanceContractError(
                f"{transition.candidate_id}: {target.value} needs an independent "
                "CCD evidence record (kind='ccd', independent=True)"
            )


def validate_history(
    transitions: Sequence[StateTransition], *, candidate_id: str | None = None
) -> None:
    """Raise unless ``transitions`` is one contiguous, evidence-independent ladder.

    An empty history is the implicit ``proposal`` state and is accepted.  A
    non-empty history must start with ``from_state == proposal``, each step must
    continue where the previous one stopped, and no evidence id may appear in
    two steps (each acceptance step owns its own capture).
    """
    transitions = tuple(transitions)
    if candidate_id is not None and any(
        step.candidate_id != candidate_id for step in transitions
    ):
        raise AcceptanceContractError(
            f"history mixes candidates; expected every step to be {candidate_id!r}"
        )

    expected = AcceptanceState.PROPOSAL
    seen_evidence: dict[str, int] = {}
    rejected_at: int | None = None

    for index, step in enumerate(transitions):
        validate_transition(step)
        if step.from_state is not expected:
            raise AcceptanceContractError(
                f"{step.candidate_id}: step {index} starts at {step.from_state.value} "
                f"but the previous step ended at {expected.value}"
            )
        if rejected_at is not None:
            raise AcceptanceContractError(
                f"{step.candidate_id}: rejected at step {rejected_at} is final; "
                "a rejected candidate can never become accepted"
            )
        for record in step.evidence:
            previous = seen_evidence.get(record.evidence_id)
            if previous is not None:
                raise AcceptanceContractError(
                    f"{step.candidate_id}: evidence {record.evidence_id!r} was already "
                    f"used at step {previous}; every accepted step needs an "
                    "independent CCD record"
                )
            seen_evidence[record.evidence_id] = index
        if step.to_state is AcceptanceState.REJECTED:
            rejected_at = index
        expected = step.to_state


@dataclass(frozen=True)
class CandidateHistory:
    """Immutable history of one candidate; ``advance`` returns a new history.

    An empty history is at ``proposal``.  Constructing a history validates it,
    so an invalid sequence cannot exist as a value.
    """

    candidate_id: str
    transitions: tuple[StateTransition, ...] = ()

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise AcceptanceContractError("candidate_id must not be empty")
        object.__setattr__(self, "transitions", tuple(self.transitions))
        validate_history(self.transitions, candidate_id=self.candidate_id)

    @property
    def state(self) -> AcceptanceState:
        """Current state; an empty history is the implicit ``proposal``."""
        return (
            self.transitions[-1].to_state
            if self.transitions
            else AcceptanceState.PROPOSAL
        )

    @property
    def is_accepted(self) -> bool:
        return self.state is AcceptanceState.ACCEPTED

    @property
    def is_rejected(self) -> bool:
        return self.state is AcceptanceState.REJECTED

    def advance(
        self,
        to_state: AcceptanceState | str,
        *,
        reason: str = "",
        evidence: Sequence[EvidenceRecord] = (),
    ) -> CandidateHistory:
        """Append one validated step and return the new history."""
        step = StateTransition(
            candidate_id=self.candidate_id,
            from_state=self.state,
            to_state=to_state,
            reason=reason,
            evidence=tuple(evidence),
        )
        return CandidateHistory(
            candidate_id=self.candidate_id,
            transitions=(*self.transitions, step),
        )

    def record_best_phase(
        self, *, phase_source: str, evidence: Sequence[EvidenceRecord] = ()
    ) -> BestPhaseRecord:
        """Convenience wrapper around :func:`record_best_phase` for this history."""
        return record_best_phase(
            candidate_id=self.candidate_id,
            state=self.state,
            phase_source=phase_source,
            evidence=evidence,
        )


@dataclass(frozen=True)
class BestPhaseRecord:
    """The measured best phase and the evidence that produced it.

    ``recorded_from`` is always ``device_pass``: a phase saved from a model
    prediction is not a measurement and must not carry this record.
    """

    candidate_id: str
    phase_source: str
    evidence: tuple[EvidenceRecord, ...]
    recorded_from: AcceptanceState = AcceptanceState.DEVICE_PASS

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise AcceptanceContractError("candidate_id must not be empty")
        if not self.phase_source.strip():
            raise AcceptanceContractError(
                "phase_source must not be empty; record where the measured phase lives"
            )
        object.__setattr__(self, "recorded_from", _coerce_state(self.recorded_from))
        object.__setattr__(self, "evidence", tuple(self.evidence))
        if self.recorded_from not in BEST_PHASE_ALLOWED_STATES:
            raise AcceptanceContractError(
                f"best phase may only be recorded from device_pass, "
                f"not {self.recorded_from.value}"
            )
        if not any(record.is_independent_ccd for record in self.evidence):
            raise AcceptanceContractError(
                "best phase needs the independent CCD evidence that measured it"
            )


def record_best_phase(
    *,
    candidate_id: str,
    state: AcceptanceState | str,
    phase_source: str,
    evidence: Sequence[EvidenceRecord] = (),
) -> BestPhaseRecord:
    """Freeze the measured best phase, but only from a ``device_pass`` state.

    Saving and restoring both go through this guard: at ``proposal`` or
    ``model_pass`` the phase is still a prediction, so recording it as the
    "measured best" would launder a model score into device evidence.  A
    ``rejected`` candidate has no best phase either.

    Args:
        candidate_id: Candidate the phase belongs to.
        state: Current acceptance state; must be ``device_pass``.
        phase_source: Where the measured phase is stored (path or record id).
        evidence: Records backing the measurement; at least one independent CCD
            record is required.

    Returns:
        The immutable :class:`BestPhaseRecord`.
    """
    state = _coerce_state(state)
    if state not in BEST_PHASE_ALLOWED_STATES:
        raise AcceptanceContractError(
            f"best phase may only be saved/restored from device_pass, not "
            f"{state.value}; a {state.value} phase is a prediction, not a measurement"
        )
    return BestPhaseRecord(
        candidate_id=candidate_id,
        phase_source=phase_source,
        evidence=tuple(evidence),
        recorded_from=state,
    )
