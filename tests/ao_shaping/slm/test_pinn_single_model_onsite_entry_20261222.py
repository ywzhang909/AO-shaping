"""PINN 单模型下一轮上机入口的离线定向测试（无设备、无 GPU 依赖）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "slm"))

from scripts.slm import pinn_single_model_onsite_entry_20261222 as entry  # noqa: E402


def _write_preflight(path: Path, verdict: str, hard_fail: list[str] | None = None) -> Path:
    path.write_text(
        json.dumps(
            {"verdict": verdict, "hard_fail": hard_fail or [], "not_evaluable": []},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def test_build_commands_constructs_observe_and_compare(tmp_path: Path) -> None:
    plan = tmp_path / "plan.json"
    plan.write_text("{}", encoding="utf-8")
    cmds = entry.build_commands(plan, tmp_path / "out")
    assert len(cmds) == 2
    assert "machine_capture.py observe" in cmds[0]
    assert "machine_capture_v4.py compare" in cmds[1]
    assert str(plan) in cmds[1]


def test_dry_run_nogo_writes_manifest_with_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path = entry.DEFAULT_PLAN
    assert plan_path.exists(), plan_path
    monkeypatch.setattr(
        entry.adapter, "PREFLIGHT_PATH", _write_preflight(tmp_path / "pf.json", "NO_GO", ["pupil_radius_gate"])
    )
    out = tmp_path / "dry"
    status = entry.dry_run(plan_path, out)
    assert status["verdict"] == "NO_GO"
    assert "pupil_radius_gate" in status["hard_fail"]
    assert any("上机前置门" in b for b in status["blockers"])
    assert len(status["commands"]) == 2
    manifest = json.loads((out / "dry_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "NO_GO"
    assert manifest["mode"] == "dry-run"


def test_dry_run_pass_preflight_is_gate_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path = entry.DEFAULT_PLAN
    monkeypatch.setattr(
        entry.adapter, "PREFLIGHT_PATH", _write_preflight(tmp_path / "pf.json", "PASS")
    )
    status = entry.dry_run(plan_path, tmp_path / "dry")
    # dry-run 本身不构成设备放行；前置门即使 PASS 也只给 GATE_REVIEW。
    assert status["verdict"] == "GATE_REVIEW"
    assert status["status"] == "DRY_RUN"


def test_capture_blocked_when_preflight_nogo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path = entry.DEFAULT_PLAN
    monkeypatch.setattr(
        entry.adapter, "PREFLIGHT_PATH", _write_preflight(tmp_path / "pf.json", "NO_GO", ["pupil_radius_gate"])
    )
    out = tmp_path / "cap"
    status = entry.capture(
        plan_path, out, execute=True, device_release=True, confirm="RUN"
    )
    assert status["status"] == "BLOCKED"
    assert any("上机前置门" in b for b in status["blockers"])
    # 本轮设备停机：即使四重条件凑齐也绝不标记为已执行或放行。
    assert status.get("executed") is not True
    assert status["preflight"]["verdict"] == "NO_GO"
    written = json.loads((out / "capture_status.json").read_text(encoding="utf-8"))
    assert written["status"] == "BLOCKED"


def test_capture_blocked_without_release_and_confirm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path = entry.DEFAULT_PLAN
    monkeypatch.setattr(
        entry.adapter, "PREFLIGHT_PATH", _write_preflight(tmp_path / "pf.json", "PASS")
    )
    # 前置门 PASS 但未给 --device-release / --confirm RUN：必须 BLOCKED。
    status = entry.capture(
        plan_path, tmp_path / "cap", execute=True, device_release=False, confirm=""
    )
    assert status["status"] == "BLOCKED"
    assert any("device-release" in b or "--confirm" in b for b in status["blockers"])


def test_simulate_bypasses_real_device_and_writes_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path = entry.DEFAULT_PLAN
    out = tmp_path / "sim"
    calls: list[Any] = []

    class _FakeProc:
        returncode = 0
        stdout = "ok"
        stderr = ""

    def _fake_run(cmd, **kwargs):  # noqa: ANN001
        calls.append(cmd)
        assert "--simulate" in cmd
        manifest_dir = out / "formal_capture"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        (manifest_dir / "capture_manifest.json").write_text(
            json.dumps(
                {
                    "status": "simulation-ok",
                    "simulation": {
                        "enabled": True,
                        "data_source": "synthetic",
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return _FakeProc()

    monkeypatch.setattr(entry.adapter, "_preflight_status", lambda: {
        "path": "x", "exists": True, "verdict": "NO_GO",
        "hard_fail": ["pupil_radius_gate"], "not_evaluable": [], "pass": False,
        "reason": "上机前置门未通过",
    })
    monkeypatch.setattr(entry.subprocess, "run", _fake_run)

    status = entry.simulate(plan_path, out)
    assert calls, "simulate 必须调用 machine_capture_v4 --simulate"
    assert status["status"] == "simulation-ok"
    assert status["returncode"] == 0
    # 合成流程不阻塞于真实前置门：记录状态但不阻断链路。
    assert status["preflight"]["verdict"] == "NO_GO"
    done = json.loads((out / "simulate_manifest.json").read_text(encoding="utf-8"))
    assert done["status"] == "simulation-ok"


def test_main_dry_run_exit_code_reflects_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "dry"
    monkeypatch.setattr(
        entry.adapter, "PREFLIGHT_PATH", _write_preflight(tmp_path / "pf.json", "NO_GO", ["pupil_radius_gate"])
    )
    rc = entry.main(["dry-run", "--plan", str(entry.DEFAULT_PLAN), "--out", str(out)])
    assert rc == 2
