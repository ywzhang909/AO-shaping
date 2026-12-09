"""validate.py 的 acceptance_gate 接入测试（纯离线，无设备）。

验证 AcceptanceState 阶梯在 validate.py 里的落地规则：

* model_only 路径（无 CCD 证据）只能停在 MODEL_PASS，不更新 best；
* device_pass + 固定孔径门禁判 accepted → ACCEPTED，允许更新 best；
* 门禁 indeterminate → 停在 DEVICE_PASS，不更新 best；
* CCD 判据拒绝 → REJECTED 终态，不更新 best；
* _sequential_ccd_decision 缺固定孔径指标时，门禁判 indeterminate，不臆造数值；
* 生产块循环（validate._run_validate_blocks）在判读前调用
  aperture_gate.attach_acceptance_evidence，用真实全幅帧读数让 ACCEPTED 可达。
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ao_shaping.tools.slm.transfer import aperture_gate, validate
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


# ---------------------------------------------------------------------------
# 生产接线：validate._run_validate_blocks 的调用点，以及 aperture_gate 的读数
# 能否让 _resolve_acceptance_state 真正走到 ACCEPTED（纯离线，无设备）。
# ---------------------------------------------------------------------------

def _run_args(**overrides) -> SimpleNamespace:
    """一次 validate 运行的几何参数（sensor px；方框 80..120、零级在 20,20）。"""
    values = dict(side=40.0, core_margin=None, zero_xy=(20.0, 20.0),
                  zero_radius=10.0, out=Path("."))
    values.update(overrides)
    return SimpleNamespace(**values)


def _synthetic_frame(*, outside_value: float = 0.0) -> np.ndarray:
    """200×200 全幅帧：中心均匀方框 + 可选框外大面积亮区（制造泄漏）。

    背景带噪，``preflight``/``protocol`` 才能从帧本身估出噪声标度；纯双电平帧
    的 MAD=0 会让 core_snr 变成 ``None``（不可判定）。
    """
    rng = np.random.default_rng(7)
    frame = rng.normal(10.0, 2.0, (200, 200)).astype(np.float32)
    yy, xx = np.indices((200, 200))
    box = (np.abs(xx - 100) <= 20) & (np.abs(yy - 100) <= 20)
    frame[box] += 1000.0
    if outside_value > 0:
        frame[0:50, 0:50] += float(outside_value)
    return frame


def _decision_from(report: dict, *, evidence: dict | None = None) -> dict:
    return {"acceptance": "sequential_ccd", "accepted": True, **report,
            "evidence": evidence if evidence is not None else aperture_gate.evidence_pair(
                "s0_b0_cap0000.npz", "s0_b0_cap0001.npz")}


class TestProductionReadout:
    def test_full_frame_readout_reaches_accepted(self):
        """真实全幅帧 + 实测零级重叠 → 门禁 accepted → ACCEPTED（best 可更新）。"""
        report = aperture_gate.read_fixed_aperture(
            _synthetic_frame(), (100.0, 100.0), _run_args(), full_scale=4095.0)
        assert report["zero_overlap_fraction"] == 0.0  # 零级在框外，实测

        decision = _decision_from(report)
        assert validate._fixed_aperture_verdict(decision)["verdict"] == "accepted"
        resolved = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert resolved["state"] is AcceptanceState.ACCEPTED
        assert resolved["accepted"] is True

    def test_zero_radius_zero_is_indeterminate_not_zero_overlap(self):
        """未配置零级剔除（--zero-radius 0）→ 重叠不可判定，停在 DEVICE_PASS。"""
        report = aperture_gate.read_fixed_aperture(
            _synthetic_frame(), (100.0, 100.0), _run_args(zero_radius=0.0), full_scale=4095.0)
        assert report["zero_overlap_fraction"] is None

        resolved = _resolve_acceptance_state(_decision_from(report), shape="s0", block=0)

        assert resolved["state"] is AcceptanceState.DEVICE_PASS
        assert resolved["accepted"] is False
        assert "zero_overlap_unknown" in resolved["reasons"]

    def test_zero_disk_biting_into_box_is_not_accepted(self):
        """零级圆盘压进目标框（实测 > 5%）→ 不得判 accepted。"""
        report = aperture_gate.read_fixed_aperture(
            _synthetic_frame(), (100.0, 100.0), _run_args(zero_xy=(100.0, 100.0)),
            full_scale=4095.0)
        assert report["zero_overlap_fraction"] > 0.05

        decision = _decision_from(report)
        assert validate._fixed_aperture_verdict(decision)["verdict"] == "indeterminate"
        assert _resolve_acceptance_state(decision, shape="s0", block=0)["accepted"] is False

    def test_leaky_window_is_rejected(self):
        """方框只占全幅能量的一小部分 → low_energy → 门禁 rejected（终态）。"""
        report = aperture_gate.read_fixed_aperture(
            _synthetic_frame(outside_value=2000.0), (100.0, 100.0), _run_args(),
            full_scale=4095.0)
        assert report["aperture_metrics"]["ee_rel"] < 0.30

        decision = _decision_from(report)
        assert validate._fixed_aperture_verdict(decision)["verdict"] == "rejected"
        resolved = _resolve_acceptance_state(decision, shape="s0", block=0)

        assert resolved["state"] is AcceptanceState.REJECTED
        assert resolved["accepted"] is False


class TestAttachment:
    def _capture(self, calls):
        def capture(label, phase, objective):
            row = {"label": label, "file": f"capture_{10 + len(calls):04d}.npz",
                   "full_scale": 4095.0}
            calls.append(row)
            return row
        return capture

    def test_accepted_decision_gets_one_extra_capture_and_two_ids(self, monkeypatch):
        """接受后补一次单独验收采集：两条 id 不同，门禁输入同时进 decision/entry。"""
        frame = _synthetic_frame()
        monkeypatch.setattr(aperture_gate, "capture_frames",
                            lambda out, name: np.stack([frame, frame]))
        calls: list[dict] = []
        decision = {"acceptance": "sequential_ccd", "accepted": True}
        entry = dict(decision)

        aperture_gate.attach_acceptance_evidence(
            decision, entry, {"file": "capture_0000.npz"},
            capture=self._capture(calls), args=_run_args(), shape="square", block=2,
            candidate=object(), objective=object(), centre=(100.0, 100.0))

        assert calls[0]["label"] == "square_2_ACCEPT"
        assert decision["evidence"]["device_pass"]["evidence_id"] == "capture_0000.npz"
        assert decision["evidence"]["accepted"]["evidence_id"] == calls[0]["file"]
        assert entry["evidence"] == decision["evidence"]
        assert entry["zero_overlap_fraction"] == 0.0
        assert _resolve_acceptance_state(decision, shape="square", block=2)["accepted"] is True

    @pytest.mark.parametrize("decision", [
        {"acceptance": "model_only", "accepted": True},
        {"acceptance": "sequential_ccd", "accepted": False},
    ])
    def test_no_extra_capture_when_not_an_accepted_ccd_decision(self, monkeypatch, decision):
        """model_only 与 CCD 拒绝不额外花一次取图。"""
        calls: list[dict] = []
        aperture_gate.attach_acceptance_evidence(
            decision, dict(decision), {"file": "capture_0000.npz"},
            capture=self._capture(calls), args=_run_args(), shape="square", block=0,
            candidate=object(), objective=object(), centre=(100.0, 100.0))

        assert calls == []
        assert "evidence" not in decision

    def test_no_device_row_means_no_fabricated_evidence(self):
        """没有候选采集行时不能造证据，也就不补验收采集。"""
        calls: list[dict] = []
        decision = {"acceptance": "sequential_ccd", "accepted": True}

        aperture_gate.attach_acceptance_evidence(
            decision, {}, None, capture=self._capture(calls), args=_run_args(),
            shape="square", block=0, candidate=object(), objective=object(),
            centre=(100.0, 100.0))

        assert calls == []
        assert "evidence" not in decision

    def test_evidence_pair_rejects_reused_acquisition(self):
        """同一次采集不能同时充当 device_pass 与 accepted。"""
        with pytest.raises(ValueError, match="不能共用同一次采集"):
            aperture_gate.evidence_pair("capture_0003.npz", "capture_0003.npz")

    def test_evidence_pair_rejects_blank_id(self):
        with pytest.raises(ValueError, match="不能为空"):
            aperture_gate.evidence_pair("capture_0003.npz", "   ")


class TestProductionCallSite:
    """validate.py 的块循环必须真的调用接线函数，且在判读之前。"""

    def _block_loop(self) -> ast.FunctionDef:
        tree = ast.parse(Path(validate.__file__).read_text(encoding="utf-8"))
        hits = [node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == "_run_validate_blocks"]
        assert len(hits) == 1
        return hits[0]

    def _calls(self, func: ast.FunctionDef, name: str) -> list[ast.Call]:
        return [node for node in ast.walk(func)
                if isinstance(node, ast.Call) and getattr(node.func, "id", None) == name]

    def test_attach_runs_before_resolving_state(self):
        func = self._block_loop()
        attach = self._calls(func, "attach_acceptance_evidence")
        resolve = self._calls(func, "_resolve_acceptance_state")

        assert len(attach) == 1, "块循环必须调用一次接线函数"
        assert resolve, "块循环必须判读 acceptance state"
        assert attach[0].lineno < resolve[0].lineno

    def test_attach_gets_centre_candidate_and_capture(self):
        """接线函数拿到全幅 centre（sensor px）与候选相位，而不是窗口局部坐标。"""
        func = self._block_loop()
        attach = self._calls(func, "attach_acceptance_evidence")[0]
        keywords = {keyword.arg for keyword in attach.keywords}

        assert {"capture", "args", "shape", "block", "candidate", "objective",
                "centre"} <= keywords
        assert "centre" in {arg.arg for arg in func.args.kwonlyargs}

    def test_ccd_source_vocabulary_is_single_sourced(self):
        """validate 的 CCD 来源词汇与接线层是同一份，不会两处各写一份。"""
        assert validate._CCD_DECISION_SOURCES is aperture_gate.CCD_DECISION_SOURCES


# ---------------------------------------------------------------------------
# 门禁组合函数的接线：生产读数必须经 preflight.accept_fixed_aperture 一次产出，
# 并且要能把「阈值是冻结常量、读数才是实测」这件事记进 summary entry。
# ---------------------------------------------------------------------------

def _preflight_sentinel_report(calls: list[dict]):
    """替换 preflight.accept_fixed_aperture 的桩：记录入参，回一组通过值。"""
    def stub(frame, aperture, overlap, *, noise=None):
        calls.append({"noise": noise, "overlap": overlap, "shape": np.shape(frame)})
        return {
            "verdict": "accepted", "available": True, "reasons": [], "checks": [],
            "summary": "sentinel verdict",
            "metrics": {"cv": 0.1, "ee_rel": 0.8, "core_snr": 12.0,
                        "leakage_fraction": 0.2, "negative_energy": False},
            "zero_overlap_fraction": None if overlap is None else overlap.fraction(),
        }
    return stub


class TestPreflightCompositionWiring:
    def test_read_fixed_aperture_routes_through_preflight_composition(self, monkeypatch):
        """read_fixed_aperture 的读数与判读出自同一次 preflight 调用。"""
        calls: list[dict] = []
        monkeypatch.setattr(aperture_gate, "accept_fixed_aperture",
                            _preflight_sentinel_report(calls))

        report = aperture_gate.read_fixed_aperture(
            _synthetic_frame(), (100.0, 100.0), _run_args(),
            full_scale=4095.0, noise=2.5)

        assert len(calls) == 1  # 只读一遍，不再自己调 aperture_metrics
        assert calls[0]["noise"] == 2.5
        assert calls[0]["overlap"] is not None and calls[0]["overlap"].fraction() == 0.0
        assert report["aperture_metrics"]["core_snr"] == 12.0  # 读数来自 preflight
        assert report["zero_overlap_fraction"] == 0.0
        assert report["aperture_verdict"]["summary"] == "sentinel verdict"
        assert report["aperture_threshold_source"] == aperture_gate.THRESHOLD_SOURCE_FROZEN_DEFAULT
        assert report["aperture_noise_source"] == "repeat_frames"

    def test_attach_passes_repeat_frame_noise_and_records_its_source(self, monkeypatch):
        """验收采集的噪声标度取重复帧实测，而不是单帧稳健估计。"""
        frame = _synthetic_frame()
        rng = np.random.default_rng(11)
        stack = np.stack([frame, frame + rng.normal(0.0, 1.5, frame.shape).astype(np.float32)])
        monkeypatch.setattr(aperture_gate, "capture_frames", lambda out, name: stack)
        calls: list[dict] = []
        monkeypatch.setattr(aperture_gate, "accept_fixed_aperture",
                            _preflight_sentinel_report(calls))
        decision = {"acceptance": "sequential_ccd", "accepted": True}
        entry = dict(decision)

        aperture_gate.attach_acceptance_evidence(
            decision, entry, {"file": "s0_b0_B.npz"},
            capture=lambda label, phase, objective: {"file": "s0_b0_ACCEPT.npz",
                                                     "full_scale": 4095.0},
            args=_run_args(), shape="square", block=0,
            candidate=object(), objective=object(), centre=(100.0, 100.0))

        assert calls[0]["noise"] == pytest.approx(aperture_gate.repeat_noise_scale(stack))
        assert calls[0]["noise"] > 0.0
        assert entry["aperture_noise_source"] == "repeat_frames"
        assert entry["aperture_threshold_source"] == "frozen_default"

    def test_single_frame_capture_uses_single_frame_noise(self, monkeypatch):
        """只有一帧时无重复性可测：噪声来源标注为单帧稳健估计，读数不中断。"""
        frame = _synthetic_frame()
        monkeypatch.setattr(aperture_gate, "capture_frames", lambda out, name: frame[None])
        decision = {"acceptance": "sequential_ccd", "accepted": True}
        entry = dict(decision)

        aperture_gate.attach_acceptance_evidence(
            decision, entry, {"file": "s0_b0_B.npz"},
            capture=lambda label, phase, objective: {"file": "s0_b0_ACCEPT.npz"},
            args=_run_args(), shape="square", block=0,
            candidate=object(), objective=object(), centre=(100.0, 100.0))

        assert entry["aperture_noise_source"] == "single_frame_robust"
        assert validate._fixed_aperture_verdict(decision)["verdict"] == "accepted"

    def test_repeat_noise_scale_needs_a_spread(self):
        rng = np.random.default_rng(3)
        stack = rng.normal(50.0, 3.0, (5, 8, 9))
        assert aperture_gate.repeat_noise_scale(stack) == pytest.approx(3.0, rel=0.25)
        assert aperture_gate.repeat_noise_scale(stack[:1]) is None  # 单帧无从谈重复性
        assert aperture_gate.repeat_noise_scale(np.zeros((3, 4, 4))) is None  # 零噪声不可用


class TestProductionDefaultsAndEvidenceGaps:
    def test_unmeasured_zero_position_blocks_accepted(self, monkeypatch):
        """默认参数（zero_radius=0 / 零级未测）下 ACCEPTED 不可达，按未测判定。"""
        frame = _synthetic_frame()
        monkeypatch.setattr(aperture_gate, "capture_frames",
                            lambda out, name: np.stack([frame, frame + 1.0]))
        decision = {"acceptance": "sequential_ccd", "accepted": True}
        entry = dict(decision)

        aperture_gate.attach_acceptance_evidence(
            decision, entry, {"file": "s0_b0_B.npz"},
            capture=lambda label, phase, objective: {"file": "s0_b0_ACCEPT.npz"},
            args=_run_args(zero_xy=None, zero_radius=0.0), shape="square", block=0,
            candidate=object(), objective=object(), centre=(100.0, 100.0))
        resolved = _resolve_acceptance_state(decision, shape="square", block=0)

        assert decision["zero_overlap_fraction"] is None  # 未测 ≠ 0
        assert resolved["verdict"] == "indeterminate"
        assert "zero_overlap_unknown" in resolved["reasons"]
        assert resolved["state"] is AcceptanceState.DEVICE_PASS
        assert resolved["accepted"] is False

    def test_missing_acceptance_acquisition_stays_device_pass(self):
        """门禁读数合格但只有 device_pass 一条证据：停在 DEVICE_PASS。"""
        report = aperture_gate.read_fixed_aperture(
            _synthetic_frame(), (100.0, 100.0), _run_args(), full_scale=4095.0)
        decision = _decision_from(report, evidence={
            "device_pass": {"evidence_id": "s0_b0_B.npz", "kind": "ccd", "independent": True},
        })
        assert validate._fixed_aperture_verdict(decision)["verdict"] == "accepted"

        resolved = _resolve_acceptance_state(decision, shape="square", block=0)

        assert "no_acceptance_evidence_record" in resolved["reasons"]
        assert resolved["state"] is AcceptanceState.DEVICE_PASS
        assert resolved["accepted"] is False

    def test_archived_verdict_disagreeing_with_recompute_is_indeterminate(self):
        """归档判读与复算不一致（归档被改写/阈值不同）→ 不可判定，不放行。"""
        report = aperture_gate.read_fixed_aperture(
            _synthetic_frame(), (100.0, 100.0), _run_args(), full_scale=4095.0)
        decision = _decision_from(report)
        gate = validate._fixed_aperture_verdict(decision)
        assert gate["verdict"] == "accepted"
        assert "aperture_verdict_mismatch" not in gate["reasons"]

        report["aperture_verdict"]["verdict"] = "rejected"
        gate = validate._fixed_aperture_verdict(decision)
        resolved = _resolve_acceptance_state(decision, shape="square", block=0)

        assert gate["verdict"] == "indeterminate"
        assert "aperture_verdict_mismatch" in gate["reasons"]
        assert resolved["state"] is AcceptanceState.DEVICE_PASS
        assert resolved["accepted"] is False

