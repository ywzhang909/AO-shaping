"""Guard the physics-audit document of the forward model (2026-12-17).

The audit (``report/beam-shaping/logs/plans/forward_model_physics_audit_20261217.md``) is the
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
AUDIT_DOC = (
    REPO_ROOT / "report" / "beam-shaping" / "logs" / "plans" / "forward_model_physics_audit_20261217.md"
)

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
    (
        "## 1. 假设清单",
        "## 2. 差距归因",
        "## 3. 修正路线与状态",
        "## 4. 本轮落成的设计",
        "### 4.1 R1 采样收敛实验包",
        "### 4.2 R2 观测方程与曝光归一：预注册",
        "### 4.4 R4 零级相干性：替换后的采纳门槛",
        "### 4.5 R5 像差与场依赖 PSF：判据设计",
        "## 5. 与用户裁定的一致性核对",
        "## 6. 请用户裁定的后续事项",
    ),
)
def test_audit_keeps_its_required_sections(section: str) -> None:
    assert section in _audit_text(), f"audit lost section {section!r}"


# --- the five user rulings of 2026-12-18 must stay landed -------------------

RULINGS = (
    # (1) order + dependency ban
    "R6 的实测层 D4 必须在 R1、R3 收口",
    "R2 之前的模型参数不得用于任何后续报告的主结论",
    # (2a) fixed denominator, per-level reporting
    "以实测值为分母",
    "0.2 ms 档为参照档",
    # (2b) 10 % is not identifiability; fitting voids the prereg
    "「把偏差缩进 10% 以内」不等于「dark / bias / gain 可辨识」",
    "若用自由参数把偏差压低",
    # (2c) systematic monotonic drift fails even under 10 %
    "仍判为**未通过**",
    # (3) one preregistration per device action
    "一项一个预注册",
    # (4) three-part R4 gate + pause rule
    "至少 5 / 6 留出帧同向",
    "逐帧配对差值中位数落在 ±0.01 内",
    # (5) R5 design only, and the [0.8, 1.25] band is prior not measurement
    "R5 本轮只交判据设计，不做 Zernike 残差分解",
    "是先验区间，不是实测依据",
)


@pytest.mark.parametrize("phrase", RULINGS)
def test_user_ruling_stays_landed(phrase: str) -> None:
    assert phrase in _audit_text(), f"ruling text lost: {phrase!r}"


def test_r1_psf_gate_is_deferred_not_silently_passed() -> None:
    text = _audit_text()
    # The flat-field FWHM leg is diagnosis only until R2; a report that calls
    # R1 "passed on PSF" would be claiming a gate this lane does not run.
    assert "G3 未参与本轮判定" in text
    assert "G3 平场 PSF" in text


def test_r1_fft_sizes_and_grid_sizes_are_the_recorded_ones() -> None:
    text = _audit_text()
    assert "1024 / 1536 / 2048" in text
    assert "240 / 384 / 512" in text


# --------------------------------------------------------------------------
# R1 扫描脚本与报告（2026-12-18）的守卫
# --------------------------------------------------------------------------

R1_SCRIPT = REPO_ROOT / "scripts" / "slm" / "sampling_convergence_audit_20261218.py"
R1_REPORT = (REPO_ROOT / "report" / "shape_trials" / "r1_sampling_convergence_20261218"
             / "r1_sampling_convergence_20261218.md")


def _r1_text() -> str:
    return R1_REPORT.read_text(encoding="utf-8")


def test_r1_script_keeps_the_frozen_gate_values() -> None:
    text = R1_SCRIPT.read_text(encoding="utf-8")
    assert "G1_FFT_REL_TOL = 0.02" in text
    assert "G2_GRID_REL_TOL = 0.01" in text
    assert "G2_GRID_PAIR = (384, 512)" in text
    assert "TARGET_HALF_SPAN_CCD_PX = 135.0" in text
    assert "CORE_HALF_SPAN_CCD_PX = 72.0" in text
    assert "WINDOW_CENTRE_CCD_PX = (1233.0, 1108.0)" in text


def test_r1_script_overrides_only_sampling_fields() -> None:
    """R1 只覆写三个采样字段；ramp_matrix 与 origin 必须逐字来自检查点。"""
    text = R1_SCRIPT.read_text(encoding="utf-8")
    assert "ramp_matrix" in text and "raw[\"origin\"]" in text
    assert "fit(" not in text and "least_squares" not in text


def test_r1_report_records_g2_as_failed_without_reopening_it() -> None:
    text = _r1_text()
    assert "按字面判据**不通过**" in text
    # 报告必须明确「不翻案」，且把零填区与 G3 的处置写实。
    assert "不用于翻案" in text
    assert "未参与判定" in text
    assert "window_inside_fraction" in text
    # R1 未双通过，不得出现上机放行或预注册落成的表述。
    assert "未打开" in text


def test_r1_report_registers_the_g2_criterion_degeneracy() -> None:
    """用户 2026-12-18 裁定 A：登记退化、声明原始形态不复用。"""
    text = _r1_text()
    assert "判据退化登记" in text
    assert "G2 的原始形态不可复用于后续结论" in text
    assert "1.84e-4" in text and "3.2e-5" in text
    assert "0.999968" in text and "3.5e-6" in text


def test_r1_report_target_pearson_is_diagnostic_only() -> None:
    text = _r1_text()
    assert "诊断补充，不作判定" in text
    # 补充读数不得被写成 G2 通过或是新判据。
    assert "6.72e-4" in text
    assert "square" in text and "circle" in text


def test_r1_report_carries_the_unconverged_limitation() -> None:
    text = _r1_text()
    assert "限制条件" in text
    assert "R1 未同时通过 G1 与 G2" in text


def test_r1_report_records_the_regex_incident() -> None:
    text = _r1_text()
    assert "过程记录" in text
    assert "快照库" in text


def test_r1_script_emits_target_pearson() -> None:
    text = R1_SCRIPT.read_text(encoding="utf-8")
    assert "pearson_target" in text
    assert "pearson_target_abs_diff_median" in text


