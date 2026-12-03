"""validate.py 的 acceptance_gate 接入测试（纯离线，无设备）。

验证 AcceptanceState 阶梯在 validate.py 里的落地规则：

* model_only 路径（无 CCD 证据）只能停在 MODEL_PASS，不更新 best；
* device_pass + 固定孔径门禁判 accepted → ACCEPTED，允许更新 best；
* 门禁 indeterminate → 停在 DEVICE_PASS，不更新 best；
* CCD 判据拒绝 → REJECTED 终态，不更新 best；
* _sequential_ccd_decision 缺固定孔径指标时，门禁判 indeterminate，不臆造数值。
"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.tools.slm.transfer.acceptance_state import ALLOWED_TRANSITIONS, AcceptanceState
from ao_shaping.tools.slm.transfer.validate import _resolve_acceptance_state


def _is_terminal(state: AcceptanceState) -> bool:
    """终态 = ALLOWED_TRANSITIONS 里没有任何出边。"""
    return len(ALLOWED_TRANSITIONS[state]) == 0


def _decision(*, acceptance: str, accepted: bool, **extra) -> dict:
    """构造一个 mock 的 decision dict。"""
    base = {"acceptance": acceptance, "accepted": accepted}
    base.update(extra)
    return base


def _passing_aperture_metrics() -> dict:
    """一组能通过 protocol.acceptance_gate 默认阈值的固定孔径指标。"""
    return {
        "cv": 0.1,
        "ee_rel": 0.80,           # >= 0.30
        "core_snr": 12.0,         # >= 6
        "leakage_fraction": 0.20, # <= 0.70
        "negative_energy": False,
    }


def _two_independent_acquisitions() -> dict:
    """两次**真实分开**的采集记录：device_pass 与 accepted 各自一个 id。"""
    return {
        "device_pass": {"evidence_id": "s0_b0_cap0001", "kind": "ccd", "independent": True},
        "accepted": {"evidence_id": "s0_b0_cap0002", "kind": "ccd", "independent": True},
    }


class TestModelOnly:
    def test_model_only_accepted_stops_at_model_pass_no_best_update(self):
        """model_only 即使 accepted=True 也只能停在 MODEL_PASS。"""
        decision = _decision(acceptance="model_only", accepted=True)
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.MODEL_PASS
        assert report["accepted"] is False  # 不允许更新 best
        assert "no_independent_ccd_evidence" in report["reasons"]

    def test_model_only_rejected_is_terminal(self):
        decision = _decision(acceptance="model_only", accepted=False)
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.REJECTED
        assert report["accepted"] is False
        assert _is_terminal(report["state"])


class TestSequentialCCD:
    def test_device_pass_plus_gate_accepted_reaches_accepted(self):
        """独立 CCD 证据 + 固定孔径门禁 accepted → ACCEPTED，更新 best。

        前提是两次**显式且不同**的采集记录；只改名的同一采集不算。
        """
        decision = _decision(
            acceptance="sequential_ccd",
            accepted=True,
            aperture_metrics=_passing_aperture_metrics(),
            zero_overlap_fraction=0.0,  # <= 0.05
            evidence=_two_independent_acquisitions(),
        )
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.ACCEPTED
        assert report["accepted"] is True
        assert report["verdict"] == "accepted"
        assert report["device_evidence_id"] == "s0_b0_cap0001"
        assert report["acceptance_evidence_id"] == "s0_b0_cap0002"
        assert "independent_acceptance_capture" in report["reasons"]

    def test_gate_accepted_without_evidence_records_is_not_accepted(self):
        """只有 CCD 判据与门禁读数、没有采集记录：不能自称 ACCEPTED。"""
        decision = _decision(
            acceptance="sequential_ccd",
            accepted=True,
            aperture_metrics=_passing_aperture_metrics(),
            zero_overlap_fraction=0.0,
        )
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.MODEL_PASS
        assert report["accepted"] is False
        assert "no_device_pass_evidence_record" in report["reasons"]

    def test_missing_acceptance_acquisition_stops_at_device_pass(self):
        """只记录了 device_pass 那次采集：一条证据不能用两次。"""
        decision = _decision(
            acceptance="sequential_ccd",
            accepted=True,
            aperture_metrics=_passing_aperture_metrics(),
            zero_overlap_fraction=0.0,
            evidence={"device_pass": {"evidence_id": "s0_b0_cap0001"}},
        )
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.DEVICE_PASS
        assert report["accepted"] is False
        assert report["verdict"] == "accepted"
        assert "no_acceptance_evidence_record" in report["reasons"]

    def test_reused_acquisition_is_not_independent(self):
        """两条记录指向同一次采集：不是独立证据，停在 DEVICE_PASS。"""
        decision = _decision(
            acceptance="sequential_ccd",
            accepted=True,
            aperture_metrics=_passing_aperture_metrics(),
            zero_overlap_fraction=0.0,
            evidence={
                "device_pass": {"evidence_id": "s0_b0_cap0001"},
                "accepted": {"evidence_id": "s0_b0_cap0001"},
            },
        )
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.DEVICE_PASS
        assert report["accepted"] is False
        assert "acceptance_acquisition_reused" in report["reasons"]

    def test_suffix_renaming_does_not_create_a_second_acquisition(self):
        """回归：同一采集 id 加 '_accept' 后缀不得再被当成第二次独立取图。"""
        decision = _decision(
            acceptance="sequential_ccd",
            accepted=True,
            aperture_metrics=_passing_aperture_metrics(),
            zero_overlap_fraction=0.0,
            evidence_id="s0_b0_cap0001",  # 旧接口：单一 id，曾由此派生 *_accept
        )
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is not AcceptanceState.ACCEPTED
        assert report["accepted"] is False
        assert "acceptance_evidence_id" not in report

    @pytest.mark.parametrize("bad_id", ["", "   ", None, 7])
    def test_blank_or_non_string_acquisition_id_is_not_evidence(self, bad_id):
        """空 / 非字符串的采集 id 不构成证据，绝不兜底造一个。"""
        decision = _decision(
            acceptance="sequential_ccd",
            accepted=True,
            aperture_metrics=_passing_aperture_metrics(),
            zero_overlap_fraction=0.0,
            evidence={
                "device_pass": {"evidence_id": "s0_b0_cap0001"},
                "accepted": {"evidence_id": bad_id},
            },
        )
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.DEVICE_PASS
        assert report["accepted"] is False
        assert "no_acceptance_evidence_record" in report["reasons"]

    def test_non_independent_record_is_not_acceptance_evidence(self):
        """independent=False 的记录不能充当独立验收证据。"""
        decision = _decision(
            acceptance="sequential_ccd",
            accepted=True,
            aperture_metrics=_passing_aperture_metrics(),
            zero_overlap_fraction=0.0,
            evidence={
                "device_pass": {"evidence_id": "s0_b0_cap0001"},
                "accepted": {"evidence_id": "s0_b0_cap0002", "independent": False},
            },
        )
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.DEVICE_PASS
        assert report["accepted"] is False
        assert "no_acceptance_evidence_record" in report["reasons"]

    def test_missing_aperture_metrics_is_indeterminate_no_best_update(self):
        """_sequential_ccd_decision 缺固定孔径指标 → 门禁 indeterminate，
        停在 DEVICE_PASS，不更新 best，报告写明缺口。"""
        decision = _decision(acceptance="sequential_ccd", accepted=True,
                             evidence=_two_independent_acquisitions())
        # 注意：没有 aperture_metrics / zero_overlap_fraction
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.DEVICE_PASS
        assert report["accepted"] is False
        assert report["verdict"] == "indeterminate"
        # 门禁必须明确报出缺了哪些指标
        assert "unavailable_metrics" in report["reasons"]
        assert "zero_overlap_unknown" in report["reasons"]

    def test_partial_aperture_metrics_is_indeterminate(self):
        """只有部分固定孔径指标（缺 leakage_fraction）仍然是 indeterminate。"""
        decision = _decision(
            acceptance="sequential_ccd",
            accepted=True,
            aperture_metrics={"cv": 0.1, "ee_rel": 0.8, "core_snr": 12.0},
            zero_overlap_fraction=0.0,
            evidence=_two_independent_acquisitions(),
        )
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.DEVICE_PASS
        assert report["accepted"] is False
        assert "unavailable_metrics" in report["reasons"]

    def test_gate_rejected_is_terminal_no_best_update(self):
        """固定孔径门禁判 rejected（如能量不足）→ REJECTED 终态。"""
        decision = _decision(
            acceptance="sequential_ccd",
            accepted=True,
            aperture_metrics={
                "cv": 0.1,
                "ee_rel": 0.05,  # < 0.30 → low_energy → rejected
                "core_snr": 12.0,
                "leakage_fraction": 0.20,
            },
            zero_overlap_fraction=0.0,
        )
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.REJECTED
        assert report["accepted"] is False
        assert report["verdict"] == "rejected"
        assert _is_terminal(report["state"])


class TestCCDDecisionRejected:
    def test_sequential_ccd_rejected_is_terminal(self):
        decision = _decision(acceptance="sequential_ccd", accepted=False)
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.REJECTED
        assert report["accepted"] is False
        assert _is_terminal(report["state"])

    def test_paired_abba_rejected_is_terminal(self):
        decision = _decision(acceptance="paired_abba", accepted=False)
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.REJECTED
        assert report["accepted"] is False


class TestNonmonotoneCCD:
    def test_nonmonotone_with_passing_gate_reaches_accepted(self):
        decision = _decision(
            acceptance="nonmonotone_ccd",
            accepted=True,
            aperture_metrics=_passing_aperture_metrics(),
            zero_overlap_fraction=0.0,
            evidence=_two_independent_acquisitions(),
        )
        report = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert report["state"] is AcceptanceState.ACCEPTED
        assert report["accepted"] is True


class TestBestUpdateSemantics:
    """模拟 validate.py 里 `best = candidate.copy()` 的更新逻辑。"""

    def _simulate_block(self, decision: dict, best: np.ndarray, candidate: np.ndarray):
        """复刻 validate.py 块末的 best 更新分支。"""
        acceptance = _resolve_acceptance_state(decision, shape="s0", block=0)
        if acceptance["accepted"]:
            best = candidate.copy()
        return best, acceptance

    def test_model_only_does_not_update_best(self):
        best = np.zeros(4)
        candidate = np.ones(4)
        decision = _decision(acceptance="model_only", accepted=True)

        new_best, acceptance = self._simulate_block(decision, best, candidate)

        np.testing.assert_array_equal(new_best, best)  # best 不变
        assert acceptance["state"] is AcceptanceState.MODEL_PASS

    def test_device_pass_accepted_updates_best(self):
        best = np.zeros(4)
        candidate = np.ones(4)
        decision = _decision(
            acceptance="sequential_ccd",
            accepted=True,
            aperture_metrics=_passing_aperture_metrics(),
            zero_overlap_fraction=0.0,
            evidence=_two_independent_acquisitions(),
        )

        new_best, acceptance = self._simulate_block(decision, best, candidate)

        np.testing.assert_array_equal(new_best, candidate)  # best 更新
        assert acceptance["state"] is AcceptanceState.ACCEPTED

    def test_indeterminate_does_not_update_best(self):
        best = np.zeros(4)
        candidate = np.ones(4)
        decision = _decision(acceptance="sequential_ccd", accepted=True,
                             evidence=_two_independent_acquisitions())
        # 缺固定孔径指标 → indeterminate

        new_best, acceptance = self._simulate_block(decision, best, candidate)

        np.testing.assert_array_equal(new_best, best)  # best 不变
        assert acceptance["state"] is AcceptanceState.DEVICE_PASS

    def test_rejected_does_not_update_best(self):
        best = np.zeros(4)
        candidate = np.ones(4)
        decision = _decision(acceptance="sequential_ccd", accepted=False)

        new_best, acceptance = self._simulate_block(decision, best, candidate)

        np.testing.assert_array_equal(new_best, best)  # best 不变
        assert acceptance["state"] is AcceptanceState.REJECTED
        assert _is_terminal(acceptance["state"])
