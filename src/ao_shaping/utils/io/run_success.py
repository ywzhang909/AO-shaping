"""Run-success verdict contract for a transfer closed-loop run (offline, pure).

Why this module exists
----------------------
A run can look fast and still be a failure: ``rounds=0`` (the exposure/probe
gate aborted before any round landed) or a ``-10002`` USB error (the SLM never
opened) means there is no device evidence at all.  Conversely, the mode-basis
cache makes refit faster, but that speedup is **model-side** and says nothing
about whether the device ran.  This module keeps those two kinds of evidence in
separate fields; there is deliberately no ``benefit``/``score`` key that would
multiply or add them together.

The verdict gates, in order:

1. ``rounds > 0`` -- at least one round was recorded.
2. no ``-10002`` (``slm_absent``) in the USB error codes.  That class is
   **not waitable**: ``ao_shaping.tools.kernels.device_mutex`` classifies
   ``slm_absent`` as "cannot wait" (the device needs a person), so retrying or
   sleeping cannot turn the run into a success.  This module only carries the
   verdict contract; it does not duplicate that classification table.
3. the release/reopen interval, when supplied, is at least
   :data:`DEFAULT_RELEASE_REOPEN_INTERVAL_S` (the ``--post-acquire-delay-s 210``
   rule).  It is reported as its own gate, never folded into the cache speedup.

The cache speedup is reported from timings (``before / after``) and is never
allowed to influence ``verdict``.  Nothing here imports a camera, an SLM, a
laser or a GUI.

Example::

    >>> verdict = run_success_verdict(
    ...     0,
    ...     [-10002],
    ...     {"build_ms_before": 935.0, "build_ms_after": 245.0},
    ... )
    >>> verdict.verdict
    'no_success'
    >>> round(verdict.cache.build_speedup, 1)
    3.8
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_RELEASE_REOPEN_INTERVAL_S",
    "NO_SUCCESS",
    "SLM_ABSENT_CODE",
    "SLM_ABSENT_WAITABLE",
    "SUCCESS",
    "CacheSpeedupReport",
    "DeviceOutcome",
    "RunSuccessVerdict",
    "run_success_verdict",
]

#: Verdict strings written to ``session.json`` / ``rounds.jsonl``.
SUCCESS = "success"
NO_SUCCESS = "no_success"

#: Santec open failure "USB device not found" (see
#: ``ao_shaping.tools.kernels.device_mutex``).
SLM_ABSENT_CODE = -10002

#: ``slm_absent`` is one of the "cannot wait" classes in
#: ``ao_shaping.tools.kernels.device_mutex``.  Kept as a constant here only to
#: make that semantics explicit in the verdict; the classification table itself
#: lives in the hardware layer.
SLM_ABSENT_WAITABLE = False

#: The queued-run discipline: after releasing the SLM, wait at least 210 s
#: before opening it again (``--post-acquire-delay-s 210``).  A shorter
#: interval risks the Santec drive board hanging.
DEFAULT_RELEASE_REOPEN_INTERVAL_S = 210.0


def _float_or_none(value: object) -> float | None:
    """Coerce an optional numeric field; unparseable/missing values become None."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _speedup(before_ms: float | None, after_ms: float | None) -> float | None:
    """How many times faster ``after`` is than ``before`` (``before / after``)."""
    if before_ms is None or after_ms is None or after_ms <= 0:
        return None
    return before_ms / after_ms


@dataclass(frozen=True)
class CacheSpeedupReport:
    """Model-side refit speedup, reported on its own (never added to device data)."""

    available: bool
    build_ms_before: float | None = None
    build_ms_after: float | None = None
    build_speedup: float | None = None
    total_ms_before: float | None = None
    total_ms_after: float | None = None
    total_speedup: float | None = None
    entries: int | None = None

    @classmethod
    def unavailable(cls) -> CacheSpeedupReport:
        """An empty report: no cache timings were supplied."""
        return cls(available=False)

    def as_dict(self) -> dict[str, bool | float | int | None]:
        """JSON-friendly view; no combined benefit number is produced."""
        return {
            "available": self.available,
            "build_ms_before": self.build_ms_before,
            "build_ms_after": self.build_ms_after,
            "build_speedup": self.build_speedup,
            "total_ms_before": self.total_ms_before,
            "total_ms_after": self.total_ms_after,
            "total_speedup": self.total_speedup,
            "entries": self.entries,
        }


def _cache_report(
    cache_stats: CacheSpeedupReport | Mapping[str, object] | None,
) -> CacheSpeedupReport:
    """Build the cache report from explicit timings or precomputed speedups."""
    if cache_stats is None:
        return CacheSpeedupReport.unavailable()
    if isinstance(cache_stats, CacheSpeedupReport):
        return cache_stats

    build_before = _float_or_none(cache_stats.get("build_ms_before"))
    build_after = _float_or_none(cache_stats.get("build_ms_after"))
    total_before = _float_or_none(cache_stats.get("total_ms_before"))
    total_after = _float_or_none(cache_stats.get("total_ms_after"))

    build_speedup = _speedup(build_before, build_after)
    if build_speedup is None:
        build_speedup = _float_or_none(cache_stats.get("build_speedup"))
    total_speedup = _speedup(total_before, total_after)
    if total_speedup is None:
        total_speedup = _float_or_none(cache_stats.get("total_speedup"))

    entries_value = _float_or_none(cache_stats.get("entries"))
    entries = int(entries_value) if entries_value is not None else None

    available = any(
        value is not None
        for value in (
            build_before,
            build_after,
            build_speedup,
            total_before,
            total_after,
            total_speedup,
            entries,
        )
    )
    return CacheSpeedupReport(
        available=available,
        build_ms_before=build_before,
        build_ms_after=build_after,
        build_speedup=build_speedup,
        total_ms_before=total_before,
        total_ms_after=total_after,
        total_speedup=total_speedup,
        entries=entries,
    )


@dataclass(frozen=True)
class DeviceOutcome:
    """Device-side result and gates; independent of any cache speedup."""

    success: bool
    rounds: int
    rounds_gate_ok: bool
    usb_error_codes: tuple[int, ...]
    slm_absent_seen: bool
    slm_absent_waitable: bool
    release_reopen_interval_s: float | None
    release_reopen_required_s: float
    release_reopen_gate_ok: bool | None

    def as_dict(self) -> dict[str, object]:
        return {
            "success": self.success,
            "rounds": self.rounds,
            "rounds_gate_ok": self.rounds_gate_ok,
            "usb_error_codes": list(self.usb_error_codes),
            "slm_absent_seen": self.slm_absent_seen,
            "slm_absent_waitable": self.slm_absent_waitable,
            "release_reopen_interval_s": self.release_reopen_interval_s,
            "release_reopen_required_s": self.release_reopen_required_s,
            "release_reopen_gate_ok": self.release_reopen_gate_ok,
        }


@dataclass(frozen=True)
class RunSuccessVerdict:
    """The whole verdict: device outcome and cache report sit side by side."""

    verdict: str
    success: bool
    device: DeviceOutcome
    cache: CacheSpeedupReport
    reasons: tuple[str, ...] = ()

    @property
    def device_success(self) -> bool:
        """Alias that makes the separation explicit at call sites."""
        return self.device.success

    @property
    def cache_build_speedup(self) -> float | None:
        """Alias for the model-side build speedup (never a device claim)."""
        return self.cache.build_speedup

    def as_dict(self) -> dict[str, object]:
        """JSON-friendly view.  There is intentionally no combined ``benefit``."""
        return {
            "verdict": self.verdict,
            "success": self.success,
            "device": self.device.as_dict(),
            "cache": self.cache.as_dict(),
            "reasons": list(self.reasons),
        }


def _round_count(rounds: int | Sequence[object]) -> int:
    """Accept either a count or a sequence of round records."""
    if isinstance(rounds, int):
        return rounds
    try:
        return len(rounds)
    except TypeError as exc:
        raise TypeError(
            "rounds must be an int count or a sized sequence of round records"
        ) from exc


def _normalise_usb_codes(
    usb_error_codes: Sequence[int | str] | None,
) -> tuple[int, ...]:
    """Parse integer codes; a message containing ``-10002`` counts as that code."""
    codes: list[int] = []
    for raw in usb_error_codes or ():
        if isinstance(raw, str):
            token = raw.strip()
            try:
                codes.append(int(token))
            except ValueError:
                if str(SLM_ABSENT_CODE) in token:
                    codes.append(SLM_ABSENT_CODE)
            continue
        codes.append(int(raw))
    return tuple(codes)


def run_success_verdict(
    rounds: int | Sequence[object],
    usb_error_codes: Sequence[int | str] | None = None,
    cache_stats: CacheSpeedupReport | Mapping[str, object] | None = None,
    *,
    release_reopen_interval_s: float | None = None,
    required_release_reopen_interval_s: float = DEFAULT_RELEASE_REOPEN_INTERVAL_S,
) -> RunSuccessVerdict:
    """Derive the run verdict from device evidence, keeping cache speed separate.

    Args:
        rounds: Number of recorded rounds, or the round records themselves
            (``len`` is used).  Zero rounds means no device evidence.
        usb_error_codes: USB/SLM error codes seen during the run.  Strings are
            accepted so a logged ``"错误码: -10002 ..."`` line is recognised.
        cache_stats: Model-side refit timings.  Mapping keys:
            ``build_ms_before`` / ``build_ms_after`` (and optionally
            ``total_ms_before`` / ``total_ms_after``, precomputed
            ``build_speedup`` / ``total_speedup``, ``entries``).  These values
            are reported but never change ``success``.
        release_reopen_interval_s: Measured interval between releasing and
            reopening the SLM in a queued run.  ``None`` means "not measured":
            the gate is reported as ``None`` rather than silently passed.  When
            supplied, it must be at least ``required_release_reopen_interval_s``.
        required_release_reopen_interval_s: The discipline threshold, default
            :data:`DEFAULT_RELEASE_REOPEN_INTERVAL_S` (210 s).

    Returns:
        A frozen :class:`RunSuccessVerdict` whose ``device`` and ``cache``
        fields stay separate; ``verdict`` is ``"success"`` only on device
        evidence.
    """
    round_count = _round_count(rounds)
    codes = _normalise_usb_codes(usb_error_codes)
    slm_absent_seen = SLM_ABSENT_CODE in codes
    reasons: list[str] = []

    rounds_gate_ok = round_count > 0
    if not rounds_gate_ok:
        reasons.append(
            "rounds_recorded=0: no round landed, so there is no device evidence"
        )

    usb_gate_ok = not slm_absent_seen
    if slm_absent_seen:
        reasons.append(
            f"usb_error={SLM_ABSENT_CODE} (slm_absent): the SLM never opened; "
            "this class is NOT waitable (ao_shaping.tools.kernels.device_mutex)"
        )

    if release_reopen_interval_s is None:
        release_gate_ok: bool | None = None
    else:
        interval = float(release_reopen_interval_s)
        # A tiny tolerance keeps 210.0 from failing on float round-trip noise.
        release_gate_ok = interval + 1e-9 >= float(required_release_reopen_interval_s)
        if not release_gate_ok:
            reasons.append(
                f"release_reopen_interval={interval:g}s < "
                f"{float(required_release_reopen_interval_s):g}s: the "
                "--post-acquire-delay-s discipline was not met"
            )

    success = rounds_gate_ok and usb_gate_ok and release_gate_ok is not False
    device = DeviceOutcome(
        success=success,
        rounds=round_count,
        rounds_gate_ok=rounds_gate_ok,
        usb_error_codes=codes,
        slm_absent_seen=slm_absent_seen,
        slm_absent_waitable=SLM_ABSENT_WAITABLE,
        release_reopen_interval_s=(
            None
            if release_reopen_interval_s is None
            else float(release_reopen_interval_s)
        ),
        release_reopen_required_s=float(required_release_reopen_interval_s),
        release_reopen_gate_ok=release_gate_ok,
    )
    return RunSuccessVerdict(
        verdict=SUCCESS if success else NO_SUCCESS,
        success=success,
        device=device,
        cache=_cache_report(cache_stats),
        reasons=tuple(reasons),
    )
