# -*- coding: utf-8 -*-
"""离线门禁：E2 混合相位采集计划（2026-12-02）。

覆盖:
- dry-run 计划确定性（同种子同输出、换种子变系数但 split 不变）；
- split 不重叠、44 独立相位、220 帧、每会话 8 ramp + 6 参考 + ≥20 暗场；
- manifest 必填字段（种子/窗口/剔除规则/指纹/提交号/输入源 SHA256）与哈希正确性；
- E1 证据拒绝/接受分支（含「E1 未通过：禁止 E2 采集，先重标定参考漂移」）；
- E3 晋级判据为只读预注册常量，manifest 副本改写不影响常量；
- ``main`` 默认 dry-run 返回 0、不打开设备；``--execute`` 无证据返回 2。

不打开真实设备、不加设备锁、不写仓库内文件（临时目录由 pytest 管理）。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

MODULE = pytest.importorskip("scripts.slm.e2_mixed_phase_capture_20261202")


# --------------------------------------------------------------------------- #
# 公共构造
# --------------------------------------------------------------------------- #


def _design_doc(directions: int = 3) -> dict:
    """合成方向设计：单位化 7 项 Zernike 方向基 + 幅值验证区间。"""
    rng = np.random.default_rng(7)
    doc = {"directions": [], "amp_bounds_rad": [0.03, 0.10]}
    for index in range(directions):
        coefficients = rng.normal(size=7)
        coefficients /= np.linalg.norm(coefficients)
        doc["directions"].append(
            {
                "name": f"E{index + 1}",
                "kind": "synthetic",
                "zernike_coefficients": coefficients.tolist(),
                "amp_rad": 0.03 + 0.01 * index,
            }
        )
    return doc


def _design_file(tmp_path: Path) -> Path:
    path = tmp_path / "direction_design.json"
    path.write_text(json.dumps(_design_doc(), indent=2), encoding="utf-8")
    return path


def _plan(seed: int = MODULE.DEFAULT_SEED) -> dict:
    return MODULE.build_phase_plan(_design_doc(), seed=seed)


def _sessions(plan: dict) -> list[dict]:
    return [
        MODULE.build_session_probes(plan, name)
        for name in ("session1", "session2")
    ]


def _e1_doc(usable: bool = True, drift: float = 0.5, design_sha: str | None = None) -> dict:
    doc: dict = {
        "directions": [
            {
                "name": name,
                "gradient_usable": usable,
                "reference_drift_px": drift,
            }
            for name in ("E1", "E2", "E3")
        ]
    }
    if design_sha is not None:
        doc["design_sha256"] = design_sha
    return doc


def _design_sha(path: Path) -> str:
    return MODULE.sha256_file(path)


# --------------------------------------------------------------------------- #
# 计划确定性与覆盖
# --------------------------------------------------------------------------- #


def test_same_seed_same_output() -> None:
    first = _plan()
    second = _plan()
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    sessions_a = _sessions(first)
    sessions_b = _sessions(second)
    assert json.dumps(sessions_a, sort_keys=True) == json.dumps(
        sessions_b, sort_keys=True
    )


def test_seed_changes_coefficients_not_split() -> None:
    first = _plan(seed=1)
    second = _plan(seed=2)
    assert [p["id"] for p in first["phases"]] == [p["id"] for p in second["phases"]]
    assert [p["split"] for p in first["phases"]] == [
        p["split"] for p in second["phases"]
    ]
    coeffs_a = np.array([p["basis_coefficients"] for p in first["phases"]])
    coeffs_b = np.array([p["basis_coefficients"] for p in second["phases"]])
    assert not np.allclose(coeffs_a, coeffs_b)


def test_mixed_families_cover_center_edge_mixed() -> None:
    plan = _plan()
    families = {p["family"] for p in plan["phases"]}
    assert families == {"center", "edge", "mixed"}
    mixed = [p for p in plan["phases"] if p["family"] == "mixed"]
    assert mixed, "必须包含多方向混合相位，而非只轴向扫描"
    for phase in mixed:
        nonzero = np.count_nonzero(np.abs(phase["basis_coefficients"]) > 1e-9)
        assert nonzero >= 1  # 方向基向量一般无零分量；半径与族由构造保证
    for phase in plan["phases"]:
        assert phase["radius_rad"] <= MODULE.EDGE_RADIUS_RAD + 1e-9


def test_split_disjoint_and_counts() -> None:
    plan = _plan()
    ids = {split: set() for split in ("train", "valid", "test")}
    for phase in plan["phases"]:
        ids[phase["split"]].add(phase["id"])
    assert ids["train"] & ids["valid"] == set()
    assert ids["train"] & ids["test"] == set()
    assert ids["valid"] & ids["test"] == set()
    assert {k: len(v) for k, v in ids.items()} == {
        "train": 24,
        "valid": 8,
        "test": 12,
    }
    assert plan["counts"]["independent_phases"] == 44


# --------------------------------------------------------------------------- #
# 预算计数
# --------------------------------------------------------------------------- #


def test_budget_counts() -> None:
    plan = _plan()
    sessions = _sessions(plan)
    MODULE.validate_plan(plan, sessions)  # 不应抛出
    assert sum(s["counts"]["states"] for s in sessions) == 44
    assert sum(s["counts"]["frames"] for s in sessions) == 220
    for session in sessions:
        counts = session["counts"]
        assert counts["ramp"] == 8
        assert counts["references"] == 6
        assert counts["dark_frames"] >= 20
    session1, session2 = sessions
    assert session1["counts"]["states"] == 32
    assert session2["counts"]["states"] == 12
    assert session1["counts"]["capture_states"] == 32 + 8 + 6
    assert session2["counts"]["capture_states"] == 12 + 8 + 6
    test_items = [
        i for i in session2["items"] if i["kind"] == "mixed_phase"
    ]
    assert {i["split"] for i in test_items} == {"test"}
    assert len(test_items) == 12


def test_budget_guard_rejects_small_dark() -> None:
    plan = _plan()
    with pytest.raises(SystemExit):
        MODULE.build_session_probes(plan, "session1", dark_frames=19)


# --------------------------------------------------------------------------- #
# manifest 字段与哈希
# --------------------------------------------------------------------------- #


def test_manifest_required_fields_and_hash(tmp_path: Path) -> None:
    design = _design_file(tmp_path)
    plan = _plan()
    sessions = _sessions(plan)
    manifest = MODULE.build_manifest(
        plan, sessions, design_path=design, code_commit="deadbeef"
    )
    for key in (
        "seed",
        "counts",
        "split_frozen",
        "target_window",
        "exclusion_rules",
        "optical_path_record",
        "device_fingerprint",
        "model_fingerprint",
        "code_commit",
        "inputs",
        "final_test_list",
        "e3_promotion_criteria",
    ):
        assert key in manifest, f"manifest 缺少 {key}"
    assert manifest["code_commit"] == "deadbeef"
    assert manifest["inputs"]["design_sha256"] == hashlib.sha256(
        design.read_bytes()
    ).hexdigest()
    assert manifest["split_frozen"] is True
    assert manifest["target_window"]["unit"] == "ccd_pixel"
    assert manifest["device_fingerprint"]["post_acquire_delay_s"] == 210.0
    assert manifest["final_test_list"]["count"] == 12
    assert "禁止用于训练" in manifest["final_test_list"]["usage_ban"]


def test_write_offline_outputs(tmp_path: Path) -> None:
    design = _design_file(tmp_path)
    plan = _plan()
    sessions = _sessions(plan)
    manifest = MODULE.build_manifest(
        plan, sessions, design_path=design, code_commit="deadbeef"
    )
    out = tmp_path / "out"
    MODULE.write_offline_outputs(out, plan, sessions, manifest)
    for name in (MODULE.PLAN_NAME, MODULE.MANIFEST_NAME, MODULE.TEST_LIST_NAME):
        assert (out / name).is_file()
    test_doc = json.loads((out / MODULE.TEST_LIST_NAME).read_text(encoding="utf-8"))
    assert len(test_doc["phases"]) == 12
    assert {p["split"] for p in test_doc["phases"]} == {"test"}
    assert "禁止用于训练" in test_doc["usage_ban"]
    assert "禁止用于训练" in json.loads(
        (out / MODULE.MANIFEST_NAME).read_text(encoding="utf-8")
    )["final_test_list"]["usage_ban"]


# --------------------------------------------------------------------------- #
# E1 证据门禁
# --------------------------------------------------------------------------- #


def test_e1_evidence_accept(tmp_path: Path) -> None:
    path = tmp_path / "e1.json"
    design = _design_file(tmp_path)
    path.write_text(json.dumps(_e1_doc(design_sha=_design_sha(design))), encoding="utf-8")
    doc = MODULE.gate_e1(path, design_path=design)
    assert doc["directions"][0]["gradient_usable"] is True


def test_e1_evidence_rejects_unbound_design(tmp_path: Path) -> None:
    path = tmp_path / "e1.json"
    design = _design_file(tmp_path)
    path.write_text(json.dumps(_e1_doc()), encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        MODULE.gate_e1(path, design_path=design)
    assert "未绑定当前 design" in str(excinfo.value)


def test_e1_evidence_rejects_wrong_design_hash(tmp_path: Path) -> None:
    path = tmp_path / "e1.json"
    design = _design_file(tmp_path)
    path.write_text(json.dumps(_e1_doc(design_sha="0" * 64)), encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        MODULE.gate_e1(path, design_path=design)
    assert "未绑定当前 design" in str(excinfo.value)


def test_probe_stream_is_three_tuples(tmp_path: Path) -> None:
    """capture.capture 以 ``for label, split, grid in probes(...)`` 解包，形状必须一致。"""
    plan = _plan()
    session = _sessions(plan)[0]
    items = list(MODULE.make_probes(session)(64, 0, 0))
    assert items, "探针流为空"
    for entry in items:
        assert isinstance(entry, tuple) and len(entry) == 3
        label, split, grid = entry
        assert isinstance(label, str) and isinstance(split, str)
        assert grid.shape == (64, 64)


def test_e1_evidence_reject_gradient(tmp_path: Path, capsys) -> None:
    path = tmp_path / "e1.json"
    path.write_text(json.dumps(_e1_doc(usable=False)), encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        MODULE.gate_e1(path)
    assert excinfo.value.code != 0
    message = str(excinfo.value)
    assert "E1 未通过：禁止 E2 采集，先重标定参考漂移" in message
    assert "gradient_usable" in message


def test_e1_evidence_reject_drift(tmp_path: Path) -> None:
    path = tmp_path / "e1.json"
    path.write_text(json.dumps(_e1_doc(drift=1.07)), encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        MODULE.gate_e1(path)
    assert "先重标定参考漂移" in str(excinfo.value)
    assert "1.070" in str(excinfo.value)


def test_e1_evidence_reject_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        MODULE.gate_e1(tmp_path / "absent.json")
    assert "E1 未通过" in str(excinfo.value)


def test_e1_evidence_alternate_layout() -> None:
    doc = {
        "gradient_usable": {"E1": True, "E2": True},
        "reference_drift_px": {"E1": 0.3, "E2": 0.9},
    }
    assert MODULE.check_e1_evidence(doc) == []
    doc["reference_drift_px"]["E2"] = 1.3
    problems = MODULE.check_e1_evidence(doc)
    assert len(problems) == 1 and "E2" in problems[0]


# --------------------------------------------------------------------------- #
# E3 只读预注册常量
# --------------------------------------------------------------------------- #


def test_e3_constants_read_only(tmp_path: Path) -> None:
    criteria = MODULE.E3_PROMOTION_CRITERIA
    with pytest.raises(TypeError):
        criteria["min_mean_improvement_vs_best_simple_baseline"] = 0.01  # type: ignore[index]
    assert criteria["min_mean_improvement_vs_best_simple_baseline"] == 0.10
    assert criteria["paired_bootstrap"]["ci_lower_bound_must_exceed"] == 0.0
    assert criteria["paired_bootstrap"]["confidence"] == 0.95
    assert criteria["read_only"] is True

    design = _design_file(tmp_path)
    plan = _plan()
    manifest = MODULE.build_manifest(
        plan, _sessions(plan), design_path=design, code_commit="x"
    )
    copied = manifest["e3_promotion_criteria"]
    copied["min_mean_improvement_vs_best_simple_baseline"] = 0.0
    copied["paired_bootstrap"]["confidence"] = 0.5
    assert MODULE.E3_PROMOTION_CRITERIA[
        "min_mean_improvement_vs_best_simple_baseline"
    ] == 0.10
    assert MODULE.E3_PROMOTION_CRITERIA["paired_bootstrap"]["confidence"] == 0.95


# --------------------------------------------------------------------------- #
# main：dry-run / execute 门禁
# --------------------------------------------------------------------------- #


def test_main_dry_run_default(tmp_path: Path, capsys) -> None:
    design = _design_file(tmp_path)
    out = tmp_path / "plan_out"
    status = MODULE.main(["--design", str(design), "--out", str(out)])
    assert status == 0
    captured = capsys.readouterr().out
    assert "dry-run" in captured and "未接触设备" in captured
    assert "44 独立相位" in captured
    assert (out / MODULE.MANIFEST_NAME).is_file()
    assert (out / MODULE.TEST_LIST_NAME).is_file()


def test_main_dry_run_without_out_creates_nothing(tmp_path: Path, capsys) -> None:
    design = _design_file(tmp_path)
    status = MODULE.main(["--design", str(design)])
    assert status == 0
    assert "仅打印，不落盘" in capsys.readouterr().out
    assert {p.name for p in tmp_path.iterdir()} == {design.name}


def test_main_execute_requires_evidence(tmp_path: Path, capsys) -> None:
    design = _design_file(tmp_path)
    status = MODULE.main(
        ["--execute", "--design", str(design), "--out", str(tmp_path / "o")]
    )
    assert status == 2
    assert "E1 未通过：禁止 E2 采集，先重标定参考漂移" in capsys.readouterr().err


def test_main_execute_rejects_before_touching_devices(
    tmp_path: Path, monkeypatch
) -> None:
    """execute 且证据不通过：必须在任何设备调用之前被拒绝。"""
    design = _design_file(tmp_path)
    bad = tmp_path / "e1.json"
    bad.write_text(json.dumps(_e1_doc(usable=False)), encoding="utf-8")

    def _fail(*args, **kwargs):  # pragma: no cover - 被调用即失败
        raise AssertionError("不得进入设备采集分支")

    monkeypatch.setattr(MODULE, "execute_capture", _fail)
    status = MODULE.main(
        [
            "--execute",
            "--design",
            str(design),
            "--out",
            str(tmp_path / "o"),
            "--e1-evidence",
            str(bad),
        ]
    )
    assert status == 2
    # main 在调用 execute_capture 之前即应拒绝；此处复核门禁语义。
    with pytest.raises(SystemExit):
        MODULE.gate_e1(bad)


def test_current_commit_shape() -> None:
    commit = MODULE.current_commit()
    assert commit == "unknown" or len(commit) == 40


def test_script_has_no_utf8_bom() -> None:
    path = Path(MODULE.__file__)
    assert not path.read_bytes().startswith(b"\xef\xbb\xbf")


def test_script_compiles_without_hardware() -> None:
    # 原实现 subprocess `-m py_compile` 会在源文件旁写 __pycache__，CI 工作树是
    # 只读挂载 (run_pytest_ci.sh)，必炸 Errno 30。compile() 在进程内做同一件
    # 纯语法校验（不执行模块、不落盘），"without_hardware" 语义不变。
    path = Path(MODULE.__file__)
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
