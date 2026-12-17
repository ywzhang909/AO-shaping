"""Guard the physics-audit document of the forward model (2026-12-17).

The audit (``docs/dev/plans/forward_model_physics_audit_20261217.md``) is the
gate the goal contract requires before any model change. Its value depends on
two things staying true as the tree moves, and both are checkable without the
GPU, the device or the data:

* every assumption it judges carries the exact verdict word the audit claims,
  so a later edit cannot quietly promote "no evidence" to "supported";
* the code facts it cites are still the code's facts -- a single defocus
  scalar, a gain/background/bias observation equation, and the tilt-shift
  constant actually documenting the measured 2f scale.

These are document/constant guards, not physics measurements.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
AUDIT_DOC = REPO_ROOT / "docs" / "dev" / "plans" / "forward_model_physics_audit_20261217.md"

#: The three verdicts the audit is allowed to assign to an assumption row.
VERDICTS = ("已支持", "已被反证", "无证据")

_ROW = re.compile(r"^\|\s*(H\d+\.\d+)\s*\|(.+)$", re.MULTILINE)


def _audit_text() -> str:
    return AUDIT_DOC.read_text(encoding="utf-8")


def _verdict_cell(row_body: str) -> str:
    cells = [cell.strip().strip("*") for cell in row_body.split("|")]
    # Filed-order columns: 编号 | 假设 | 判定 | 证据 | 后果 ...
    return cells[1] if len(cells) > 1 else ""


def test_every_assumption_row_has_one_allowlisted_verdict() -> None:
    rows = _ROW.findall(_audit_text())
    assert len(rows) == 31, f"audit should judge 31 assumptions, found {len(rows)}"
    for name, body in rows:
        verdict = _verdict_cell(body)
        assert any(verdict.startswith(word) for word in VERDICTS), (
            f"{name} carries an unrecognised verdict {verdict!r}"
        )


def test_verdict_counts_match_the_summary() -> None:
    rows = _ROW.findall(_audit_text())
    counts = {word: 0 for word in VERDICTS}
    for _name, body in rows:
        verdict = _verdict_cell(body)
        for word in VERDICTS:
            if verdict.startswith(word):
                counts[word] += 1
    # Summary in section 0.0: eleven contradicted, eight supported, twelve
    # without evidence. Changing the audit's judgement must change this test on
    # purpose.
    assert counts == {"已支持": 8, "已被反证": 11, "无证据": 12}, counts


def test_summary_counts_agree_with_the_tables() -> None:
    text = _audit_text()
    assert "11 条已被实测或源码反证、8 条有实测或源码支持、12 条无证据" in text


def test_audit_does_not_claim_to_change_the_frozen_gate() -> None:
    text = _audit_text()
    for required in (
        "不改任何冻结实现",
        "不申请放行",
        "冻结判据",
        "诊断",
    ):
        assert required in text, f"audit lost its statement: {required!r}"


def test_frozen_forward_still_has_one_defocus_scalar() -> None:
    source = (
        REPO_ROOT
        / "src"
        / "ao_shaping"
        / "algorithm"
        / "signal_processing"
        / "defocus_forward_core.py"
    ).read_text(encoding="utf-8")
    # H1.6: the propagated defocus is a single scalar diopter, not a field.
    assert "def axial_plane_correction" in source
    assert "defocus_diopter" in source


def test_illumination_amplitude_is_gaussian_times_mask() -> None:
    source = (
        REPO_ROOT
        / "src"
        / "ao_shaping"
        / "algorithm"
        / "signal_processing"
        / "defocus_forward_core.py"
    ).read_text(encoding="utf-8")
    # H4.1/H4.2: amplitude is exp(-...) * mask; the audit's claim is that this
    # parameterisation is assumed, not derived.
    assert "def gaussian_amplitude" in source
    assert "* mask" in source


def test_tilt_shift_constant_still_documents_the_measured_scale() -> None:
    source = (
        REPO_ROOT / "src" / "ao_shaping" / "utils" / "slm" / "bench_constants.py"
    ).read_text(encoding="utf-8")
    # H7.3: the naive f*lambda/d is not the bench scale; the constant's own
    # docstring records the measurement. If someone deletes that record the
    # audit's citation dangles.
    assert "TILT_SHIFT_SCALE" in source
    assert "17.5x" in source or "17.5" in source


@pytest.mark.parametrize(
    "section",
    ("## 1. 假设清单", "## 2. 差距归因", "## 3. 候选修正路线与优先级", "## 4. 必须上机才能闭合的清单", "## 7. 请用户裁定的事项"),
)
def test_audit_keeps_its_required_sections(section: str) -> None:
    assert section in _audit_text(), f"audit lost section {section!r}"
