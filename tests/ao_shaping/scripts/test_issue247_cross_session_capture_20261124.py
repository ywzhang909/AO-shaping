"""Issue #247 跨会话采集中控脚本的离线验证（不运行任何采集、不连设备）。

覆盖：

1. ``--help`` 退出码 0 且列出中控脚本自己的参数（含 ``--probe-dir``/
   ``--inter-session-settle-s``/``--dry-run``）；
2. ``build_invocations`` 的硬契约：3 条串行命令、每会话唯一且全新的 ``--out``、
   ``--plan reproduction``、**无** ``--patterns``、``--wait-until-idle 1800``、
   预检目录只在本脚本校验（**不**进入命令）、exposure/settle/tilt/focus 三次一致；
3. ``run_sessions`` 注入 runner：成功路径落 ``cross_session_manifest.json``
   （帧数 276、plan SHA 三会话一致、释放证据、起止时间），会话间隔按配置串行；
4. 早停：会话 2 失败不跑会话 3；退出码 0 但 ``released.json`` 关闭字段异常、
   帧数错误、plan SHA 跨会话不一致时同样立即停；
5. 预检前置：目录缺失 / verdict 非 ok / exit_code 非 0 / 目录或记录被复用 /
   记录内会话标识不匹配时**不调用采集脚本**，清单落 ``probe_preflight`` 失败；
   无标识时 linkage 记为 unverified 且边界写进 caveats；
6. ``--dry-run`` 只打印 3 条完整命令：不建目录、不 sleep、不调用执行路径；
7. 清单绝不写进任何采集目录；``plan_digest`` 忽略逐会话变化的 ``out``/时间戳。

全部用例只用 ``tmp_path`` 与假 runner，不 import 驱动、不读写 ``data/``。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

SCRIPT = importlib.import_module("scripts.slm.issue247_cross_session_capture_20261124")

ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = ROOT / "scripts" / "slm" / "issue247_cross_session_capture_20261124.py"
CAPTURE_PATH = ROOT / "scripts" / "slm" / "issue247_geometry_capture_20261120.py"

EXPECTED_SESSIONS = (("s1", "r1"), ("s2", "r2"), ("s3", "r3"))
PINNED_FLAGS = (
    "--exposure-ms",
    "--settle-s",
    "--tilt-period-px",
    "--focus-d-m1",
    "--saturation-fraction",
    "--wait-until-idle",
    "--slm-number",
    "--wavelength-nm",
    "--cam-id",
)


# ---------------------------------------------------------------------------
# 测试脚手架
# ---------------------------------------------------------------------------
def _args(
    tmp_path: Path,
    probe_dirs: Sequence[Path] = (),
    **overrides: Any,
) -> argparse.Namespace:
    """按 CLI 真实解析构造 Namespace（不触发任何副作用）。"""
    argv = ["--out-root", str(tmp_path / "root")]
    for probe in probe_dirs:
        argv += ["--probe-dir", str(probe)]
    for flag, value in overrides.items():
        argv += [f"--{flag.replace('_', '-')}", str(value)]
    return SCRIPT.build_parser().parse_args(argv)


def _write_probe(
    directory: Path,
    *,
    state: str = "ok",
    exit_code: int | None = 0,
    markers: dict[str, Any] | None = None,
    usable_window_ms: list[float] | None = None,
) -> Path:
    """写一份最小 ``optical_path_probe.json``（真实 schema 的子集）。"""
    directory.mkdir(parents=True, exist_ok=True)
    verdict: dict[str, Any] = {"state": state, "reasons": [], "advice": []}
    if exit_code is not None:
        verdict["exit_code"] = exit_code
    payload: dict[str, Any] = {
        "schema": "optical_path_probe/1",
        "created_utc": "2026-11-24T09:00:00+00:00",
        # 每份记录带一个唯一标记（真实记录靠时间戳/命令行自然唯一），
        # 否则测试产物之间会因字节相同而触发「预检记录被复用」。
        "note": f"fixture:{directory.name}",
        "config": {"exposures_ms": [0.05, 0.1], "defocus_amps_rad": [1.0, -1.0]},
        "verdict": verdict,
    }
    if usable_window_ms is not None:
        payload["ladder_summary"] = {
            "usable_window_ms": list(usable_window_ms),
            "recommended_exposure": usable_window_ms[-1],
        }
    payload.update(markers or {})
    path = directory / "optical_path_probe.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _three_probes(tmp_path: Path) -> list[Path]:
    return [
        _write_probe(tmp_path / f"probe_{session}", markers={"session": session}).parent
        for session, _ in EXPECTED_SESSIONS
    ]


def _write_artifacts(
    out: Path,
    *,
    salt: str = "same",
    n_patterns: int = 69,
    frames_per_pattern: int = 4,
    summary_n_frames: int | None = None,
    frames_on_disk: int | None = None,
    plan_name: str = "reproduction",
    summary_status: str = "ok",
    release: dict[str, Any] | None = None,
) -> None:
    """伪造一次会话的落盘产物（plan/summary/released + frames）。"""
    out.mkdir(parents=True, exist_ok=True)
    frames_dir = out / "frames"
    frames_dir.mkdir(exist_ok=True)
    total = n_patterns * frames_per_pattern
    expected_on_disk = total if frames_on_disk is None else frames_on_disk
    for index in range(expected_on_disk):
        (frames_dir / f"{index:04d}_fake.npy").write_bytes(b"")

    patterns = [
        {
            "id": f"pattern_{index:02d}",
            "phase_sha256": hashlib.sha256(f"{salt}:{index}".encode()).hexdigest(),
            "frames": frames_per_pattern,
        }
        for index in range(n_patterns)
    ]
    plan = {
        "schema": "issue247-geometry-capture/v2",
        "plan_name": plan_name,
        "out": str(out),
        "capture_settings": {"plan_name": plan_name},
        "focus_compensation": {"composed_gray_sha256": {"flat": "0" * 64}},
        "patterns": patterns,
        "pattern_ids": [p["id"] for p in patterns],
        "n_patterns": n_patterns,
        "frames_per_pattern": {p["id"]: frames_per_pattern for p in patterns},
        "n_frames_expected": total,
        "reproduction": {
            "rounds": ["r1", "r2", "r3"],
            "round_order": ["frozen", "reversed", "frozen"],
            "n_unique_patterns": n_patterns,
            "frames_per_pattern": frames_per_pattern,
            "n_frames_expected": total,
        },
    }
    (out / "plan.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary = {
        "schema": "issue247-geometry-capture-summary/v1",
        "status": summary_status,
        "n_frames": total if summary_n_frames is None else summary_n_frames,
        "capture_settings": {"plan_name": plan_name},
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    release_payload = {
        "slm_flat_gray0": "ok",
        "slm_closed": True,
        "camera_closed": True,
        "lock_released": True,
        "closed_normally": True,
        "acquired_at_utc": "2026-11-24T09:01:00+00:00",
        "finished_utc": "2026-11-24T09:20:00+00:00",
        "status": "ok",
        "error": None,
    }
    release_payload.update(release or {})
    (out / "released.json").write_text(
        json.dumps(release_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _out_of(command: Sequence[str]) -> Path:
    parts = list(command)
    return Path(parts[parts.index("--out") + 1])


def _fake_runner(
    calls: list[list[str]],
    *,
    fail_on_call: int | None = None,
    **artifact_kwargs: Any,
):
    """假 runner：记录调用并按需写产物；``fail_on_call`` 命中时写错产物并返回非 0。"""

    def runner(command: Sequence[str], cwd: Path | None) -> int:
        calls.append(list(command))
        if fail_on_call is not None and len(calls) >= fail_on_call:
            return 1
        _write_artifacts(_out_of(command), **artifact_kwargs)
        return 0

    return runner


def _manifest(tmp_path: Path) -> dict[str, Any]:
    path = tmp_path / "root" / "cross_session_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _fail_reason(manifest: dict[str, Any]) -> str:
    failure = manifest["failure"] or {}
    return json.dumps(failure.get("problems") or [], ensure_ascii=False)


def _recording_sleep() -> tuple[list[float], Any]:
    calls: list[float] = []

    def sleep(seconds: float) -> None:
        calls.append(float(seconds))

    return calls, sleep


def _bomb_runner(command: Sequence[str], cwd: Path | None) -> int:
    raise AssertionError("runner must not be called")


# ---------------------------------------------------------------------------
# 1. CLI
# ---------------------------------------------------------------------------
def test_help_lists_controller_flags():
    result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for flag in (
        "--out-root",
        "--probe-dir",
        "--inter-session-settle-s",
        "--manifest",
        "--dry-run",
        "--expect-plan-sha256",
        "--exposure-ms",
        "--settle-s",
        "--tilt-period-px",
        "--focus-d-m1",
        "--wait-until-idle",
    ):
        assert flag in result.stdout


def test_real_run_requires_three_probe_dirs(tmp_path: Path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        SCRIPT.main(["--out-root", str(tmp_path / "root")])
    assert excinfo.value.code == 2
    assert "--probe-dir" in capsys.readouterr().err
    assert not (tmp_path / "root").exists()


def test_build_invocations_rejects_wrong_probe_count(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, [probes[0], probes[1]])
    with pytest.raises(ValueError, match="probe-dir"):
        SCRIPT.build_invocations(args)


# ---------------------------------------------------------------------------
# 2. build_invocations 契约
# ---------------------------------------------------------------------------
def test_build_invocations_three_serial_sessions(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, probes)
    invocations = SCRIPT.build_invocations(args)

    assert [(i.session_id, i.round_id) for i in invocations] == list(EXPECTED_SESSIONS)
    assert [i.order for i in invocations] == [1, 2, 3]
    # 每会话唯一、全新、位于 out-root 下。
    outs = [i.out for i in invocations]
    assert len(set(outs)) == 3
    for out in outs:
        assert out.parent == (tmp_path / "root").resolve()
        assert not out.exists()

    for invocation, probe in zip(invocations, probes, strict=True):
        command = list(invocation.command)
        assert command[0] == sys.executable
        assert command[1] == str(CAPTURE_PATH)
        assert command[command.index("--plan") + 1] == "reproduction"
        assert "--patterns" not in command
        assert "--execute" in command
        assert command[command.index("--wait-until-idle") + 1] == "1800"
        # 预注册冻结曝光 0.04 ms（采集脚本自身默认 0.05，本脚本显式覆盖）。
        assert command[command.index("--exposure-ms") + 1] == "0.04"
        # 预检目录只在本脚本校验，绝不伪造透传。
        assert invocation.probe_dir == probe
        assert str(probe) not in command
        assert command[command.index("--out") + 1] == str(invocation.out)

    # exposure/settle/tilt/focus 三次逐字一致。
    for flag in PINNED_FLAGS:
        values = {list(i.command)[list(i.command).index(flag) + 1] for i in invocations}
        assert len(values) == 1, (flag, values)


def test_build_invocations_pins_capture_script_flags(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(
        tmp_path,
        probes,
        exposure_ms=0.2,
        settle_s=1.5,
        tilt_period_px=96,
        focus_d_m1=0.559,
        inter_session_settle_s=90,
    )
    invocations = SCRIPT.build_invocations(args)
    for invocation in invocations:
        command = list(invocation.command)
        assert command[command.index("--exposure-ms") + 1] == "0.2"
        assert command[command.index("--settle-s") + 1] == "1.5"
        assert command[command.index("--tilt-period-px") + 1] == "96"
        assert command[command.index("--focus-d-m1") + 1] == "0.559"


# ---------------------------------------------------------------------------
# 3. 成功路径
# ---------------------------------------------------------------------------
def test_run_sessions_success_writes_manifest(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, probes)
    calls: list[list[str]] = []
    sleeps, sleep = _recording_sleep()

    code = SCRIPT.run_sessions(
        args, runner=_fake_runner(calls), sleep=sleep
    )

    assert code == 0
    assert len(calls) == 3
    assert sleeps == [60.0, 60.0]  # 串行：会话 2/3 之前各留一次 settle
    manifest = _manifest(tmp_path)
    assert manifest["schema"] == SCRIPT.MANIFEST_SCHEMA
    assert manifest["completed_sessions"] == 3
    assert manifest["stopped_early"] is False
    assert manifest["failure"] is None
    assert manifest["expected_frames"] == 276
    assert manifest["inter_session_settle_s"] == 60.0
    assert manifest["plan_sha256"]

    digests = {s["plan_sha256"] for s in manifest["sessions"]}
    assert digests == {manifest["plan_sha256"]}

    for record, probe in zip(manifest["sessions"], probes, strict=True):
        assert record["ok"] is True
        assert record["status"] == "ok"
        assert record["exit_code"] == 0
        assert record["n_frames"] == 276
        assert record["n_frames_on_disk"] == 276
        assert record["n_patterns"] == 69
        assert record["artifact_problems"] == []
        assert record["started_utc"] and record["finished_utc"]
        assert record["release_evidence"]["closed_normally"] is True
        assert record["release_evidence"]["lock_released"] is True
        assert record["release_evidence"]["slm_closed"] is True
        assert record["release_evidence"]["camera_closed"] is True
        record_path = probe / "optical_path_probe.json"
        assert record["probe_sha256"] == hashlib.sha256(
            record_path.read_bytes()
        ).hexdigest()
        assert record["probe_verdict_state"] == "ok"
        assert record["probe_linkage"] == "embedded"
        assert record["command"][0] == sys.executable

    assert manifest["sessions"][0]["settle_before_s"] == 0.0
    assert manifest["sessions"][1]["settle_before_s"] == 60.0
    # 清单只在 out-root，不落进任何采集目录。
    manifest_path = tmp_path / "root" / "cross_session_manifest.json"
    for record in manifest["sessions"]:
        session_out = Path(record["out"])
        assert manifest_path.parent != session_out
        assert session_out not in manifest_path.parents
    # 中控脚本不往采集目录写任何东西（目录里只有假 runner 的产物）。
    for record in manifest["sessions"]:
        names = {p.name for p in Path(record["out"]).iterdir()}
        assert names == {"frames", "plan.json", "summary.json", "released.json"}


def test_inter_session_settle_is_configurable(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, probes, inter_session_settle_s=90)
    calls: list[list[str]] = []
    sleeps, sleep = _recording_sleep()

    assert SCRIPT.run_sessions(args, runner=_fake_runner(calls), sleep=sleep) == 0
    assert sleeps == [90.0, 90.0]
    assert _manifest(tmp_path)["inter_session_settle_s"] == 90.0


def test_inter_session_settle_below_prereg_minimum_rejected(tmp_path: Path):
    probes = _three_probes(tmp_path)
    # CLI 直接拒绝（argparse error -> SystemExit 2）。
    argv = ["--out-root", str(tmp_path / "root")]
    for probe in probes:
        argv += ["--probe-dir", str(probe)]
    argv += ["--inter-session-settle-s", "30"]
    with pytest.raises(SystemExit) as excinfo:
        SCRIPT.main(argv)
    assert excinfo.value.code == 2

    # 直接调 run_sessions() 也绕不过（预注册冻结下限 60 s 只能放宽不能缩短）。
    args = _args(tmp_path, probes, inter_session_settle_s=30)
    code = SCRIPT.run_sessions(args, runner=_bomb_runner, sleep=_recording_sleep()[1])
    assert code == 2
    manifest = _manifest(tmp_path)
    assert manifest["failure"]["stage"] == "config"
    assert "below prereg minimum" in _fail_reason(manifest)
    assert manifest["completed_sessions"] == 0
    assert all(s["status"] == "not_run" for s in manifest["sessions"])


def test_frozen_exposure_outside_probe_window_runs_nothing(tmp_path: Path):
    # 预检可用曝光窗口不含冻结值 0.04 ms -> 不调用采集脚本（预注册 §2「预检」）。
    probes = [
        _write_probe(
            tmp_path / f"probe_{session}",
            markers={"session": session},
            usable_window_ms=[0.02, 0.03],
        ).parent
        for session, _ in EXPECTED_SESSIONS
    ]
    args = _args(tmp_path, probes)
    _, sleep = _recording_sleep()

    code = SCRIPT.run_sessions(args, runner=_bomb_runner, sleep=sleep)

    assert code == 2
    manifest = _manifest(tmp_path)
    assert "exposure_ms_outside_probe_usable_window" in _fail_reason(manifest)
    assert manifest["failure"]["stage"] == "probe_preflight"
    assert manifest["sessions"][0]["probe_usable_window_ms"] == [0.02, 0.03]
    assert manifest["sessions"][0]["frozen_exposure_ms"] == 0.04


def test_frozen_exposure_inside_probe_window_passes(tmp_path: Path):
    probes = [
        _write_probe(
            tmp_path / f"probe_{session}",
            markers={"session": session},
            usable_window_ms=[0.02, 0.04],
        ).parent
        for session, _ in EXPECTED_SESSIONS
    ]
    args = _args(tmp_path, probes)
    calls: list[list[str]] = []
    _, sleep = _recording_sleep()

    assert SCRIPT.run_sessions(args, runner=_fake_runner(calls), sleep=sleep) == 0
    manifest = _manifest(tmp_path)
    for record in manifest["sessions"]:
        assert "exposure_ms_outside_probe_usable_window" not in record["probe_problems"]
        assert record["probe_usable_window_ms"] == [0.02, 0.04]


def test_probe_without_session_marker_is_unverified_but_documented(tmp_path: Path):
    probes = [_write_probe(tmp_path / f"probe_{s}").parent for s, _ in EXPECTED_SESSIONS]
    args = _args(tmp_path, probes)
    calls: list[list[str]] = []
    _, sleep = _recording_sleep()

    assert SCRIPT.run_sessions(args, runner=_fake_runner(calls), sleep=sleep) == 0
    manifest = _manifest(tmp_path)
    assert {s["probe_linkage"] for s in manifest["sessions"]} == {"unverified"}
    caveats = " ".join(manifest["caveats"])
    assert "无法证明" in caveats and "SHA-256" in caveats


# ---------------------------------------------------------------------------
# 4. 早停
# ---------------------------------------------------------------------------
def test_stops_after_second_session_failure(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, probes)
    calls: list[list[str]] = []
    sleeps, sleep = _recording_sleep()

    code = SCRIPT.run_sessions(
        args, runner=_fake_runner(calls, fail_on_call=2), sleep=sleep
    )

    assert code == 1
    assert len(calls) == 2  # 会话 3 绝不启动
    assert sleeps == [60.0]  # 失败后不再为下一会话等待
    manifest = _manifest(tmp_path)
    assert manifest["stopped_early"] is True
    assert manifest["completed_sessions"] == 1
    assert manifest["failure"]["stage"] == "session:s2"
    assert "exit_code=1" in _fail_reason(manifest)
    assert manifest["sessions"][1]["status"] == "failed"
    assert manifest["sessions"][2]["status"] == "not_run"
    assert "skipped" in manifest["sessions"][2]["failure_reason"]


def test_stops_when_release_fields_not_clean(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, probes)
    calls: list[list[str]] = []
    sleeps, sleep = _recording_sleep()

    code = SCRIPT.run_sessions(
        args,
        runner=_fake_runner(calls, release={"lock_released": False, "closed_normally": False}),
        sleep=sleep,
    )

    assert code == 1
    assert len(calls) == 1
    manifest = _manifest(tmp_path)
    reason = _fail_reason(manifest)
    assert "release_lock_released" in reason
    assert "release_closed_normally" in reason
    assert manifest["sessions"][0]["status"] == "failed"
    assert manifest["sessions"][1]["status"] == "not_run"


def test_stops_when_frame_count_wrong(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, probes)
    calls: list[list[str]] = []
    _, sleep = _recording_sleep()

    code = SCRIPT.run_sessions(
        args,
        runner=_fake_runner(calls, summary_n_frames=275, frames_on_disk=275),
        sleep=sleep,
    )

    assert code == 1
    assert len(calls) == 1
    reason = _fail_reason(_manifest(tmp_path))
    assert "summary_n_frames=275 expected 276" in reason
    assert "frames_on_disk=275 expected 276" in reason


def test_stops_when_plan_sha_differs_between_sessions(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, probes)
    calls: list[list[str]] = []
    sleeps, sleep = _recording_sleep()

    call_count = {"n": 0}

    def runner(command: Sequence[str], cwd: Path | None) -> int:
        calls.append(list(command))
        call_count["n"] += 1
        salt = "same" if call_count["n"] == 1 else "drifted"
        _write_artifacts(_out_of(command), salt=salt)
        return 0

    code = SCRIPT.run_sessions(args, runner=runner, sleep=sleep)

    assert code == 1
    assert len(calls) == 2
    manifest = _manifest(tmp_path)
    assert manifest["failure"]["stage"] == "session:s2"
    assert "plan_sha256_mismatch" in _fail_reason(manifest)
    assert manifest["sessions"][1]["plan_sha256"] != manifest["sessions"][0]["plan_sha256"]


def test_stops_when_expected_plan_sha_pin_mismatches(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, probes, expect_plan_sha256="0" * 64)
    calls: list[list[str]] = []
    _, sleep = _recording_sleep()

    code = SCRIPT.run_sessions(args, runner=_fake_runner(calls), sleep=sleep)
    assert code == 1
    assert len(calls) == 1
    assert "plan_sha256_mismatch" in _fail_reason(_manifest(tmp_path))


# ---------------------------------------------------------------------------
# 5. 预检前置
# ---------------------------------------------------------------------------
def test_missing_probe_dir_runs_nothing(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, [tmp_path / "does_not_exist", probes[1], probes[2]])
    _, sleep = _recording_sleep()

    code = SCRIPT.run_sessions(args, runner=_bomb_runner, sleep=sleep)

    assert code == 2
    manifest = _manifest(tmp_path)
    assert manifest["failure"]["stage"] == "probe_preflight"
    assert "probe_dir_missing" in _fail_reason(manifest)
    assert manifest["completed_sessions"] == 0
    assert [s["status"] for s in manifest["sessions"]] == [
        "preflight_failed",
        "not_run",
        "not_run",
    ]


def test_probe_verdict_not_ok_runs_nothing(tmp_path: Path):
    probes = _three_probes(tmp_path)
    _write_probe(probes[1], state="low_snr", exit_code=2)
    args = _args(tmp_path, probes)
    _, sleep = _recording_sleep()

    code = SCRIPT.run_sessions(args, runner=_bomb_runner, sleep=sleep)

    assert code == 2
    reason = _fail_reason(_manifest(tmp_path))
    assert "probe_verdict_not_ok" in reason
    assert "probe_verdict_exit_code" in reason


def test_probe_reuse_of_same_dir_runs_nothing(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, [probes[0], probes[0], probes[2]])
    _, sleep = _recording_sleep()

    code = SCRIPT.run_sessions(args, runner=_bomb_runner, sleep=sleep)

    assert code == 2
    assert "probe_dir_reused" in _fail_reason(_manifest(tmp_path))


def test_probe_reuse_of_same_record_bytes_runs_nothing(tmp_path: Path):
    probes = _three_probes(tmp_path)
    original = (probes[1] / "optical_path_probe.json").read_bytes()
    copied = tmp_path / "probe_s3_copy"
    copied.mkdir()
    (copied / "optical_path_probe.json").write_bytes(original)
    # 会话 2 用原目录，会话 3 用同一份记录的拷贝：路径不同、字节相同 -> 复用。
    args = _args(tmp_path, [probes[0], probes[1], copied])
    _, sleep = _recording_sleep()

    code = SCRIPT.run_sessions(args, runner=_bomb_runner, sleep=sleep)

    assert code == 2
    assert "probe_record_reused" in _fail_reason(_manifest(tmp_path))


def test_probe_session_marker_mismatch_runs_nothing(tmp_path: Path):
    probes = _three_probes(tmp_path)
    _write_probe(probes[2], markers={"session": "s9"})
    args = _args(tmp_path, probes)
    _, sleep = _recording_sleep()

    code = SCRIPT.run_sessions(args, runner=_bomb_runner, sleep=sleep)

    assert code == 2
    assert "probe_session_mismatch" in _fail_reason(_manifest(tmp_path))


def test_probe_session_marker_in_config_block_is_checked(tmp_path: Path):
    probes = _three_probes(tmp_path)
    path = probes[1] / "optical_path_probe.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("session", None)
    payload["config"]["session"] = "s2"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args = _args(tmp_path, probes)
    calls: list[list[str]] = []
    _, sleep = _recording_sleep()

    assert SCRIPT.run_sessions(args, runner=_fake_runner(calls), sleep=sleep) == 0
    manifest = _manifest(tmp_path)
    assert manifest["sessions"][1]["probe_markers"]["config.session"] == "s2"
    assert manifest["sessions"][1]["probe_linkage"] == "embedded"


def test_probe_record_changed_between_sessions_stops(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, probes)
    sleeps, sleep = _recording_sleep()
    call_count = {"n": 0}

    def runner(command: Sequence[str], cwd: Path | None) -> int:
        call_count["n"] += 1
        if call_count["n"] == 1:
            # 会话 1 跑完后偷换会话 2 的预检记录（模拟被重跑/篡改）。
            _write_probe(probes[1], state="no_response", exit_code=2)
        _write_artifacts(_out_of(command))
        return 0

    code = SCRIPT.run_sessions(args, runner=runner, sleep=sleep)

    assert code == 1
    assert call_count["n"] == 1
    manifest = _manifest(tmp_path)
    assert manifest["sessions"][1]["status"] == "failed"
    assert "probe_record_changed_since_preflight" in manifest["sessions"][1][
        "failure_reason"
    ]


# ---------------------------------------------------------------------------
# 6. dry-run
# ---------------------------------------------------------------------------
def test_dry_run_prints_three_commands_and_writes_nothing(
    tmp_path: Path, capsys, monkeypatch
):
    def forbidden(*_args: Any, **_kwargs: Any):
        raise AssertionError("dry-run must not execute sessions")

    monkeypatch.setattr(SCRIPT, "run_sessions", forbidden)
    monkeypatch.setattr(SCRIPT.time, "sleep", forbidden)

    code = SCRIPT.main(["--dry-run", "--out-root", str(tmp_path / "root")])

    assert code == 0
    out = capsys.readouterr().out
    assert out.count("--plan reproduction") == 3
    assert out.count("--out ") == 3
    assert out.count("--wait-until-idle 1800") == 3
    assert "s1" in out and "s2" in out and "s3" in out
    assert out.count("# wait 60s (serial, no overlap)") == 2
    assert not (tmp_path / "root").exists()
    assert not (tmp_path / "root" / "cross_session_manifest.json").exists()


def test_dry_run_with_probe_dirs_only_previews(tmp_path: Path, capsys):
    probes = _three_probes(tmp_path)
    argv = ["--dry-run", "--out-root", str(tmp_path / "root")]
    for probe in probes:
        argv += ["--probe-dir", str(probe)]

    assert SCRIPT.main(argv) == 0
    out = capsys.readouterr().out
    for probe in probes:
        assert str(probe) in out
    assert not (tmp_path / "root").exists()


# ---------------------------------------------------------------------------
# 7. plan digest / 清单边界
# ---------------------------------------------------------------------------
def test_plan_digest_ignores_out_and_timestamp_but_tracks_patterns(tmp_path: Path):
    base = {
        "schema": "issue247-geometry-capture/v2",
        "plan_name": "reproduction",
        "pattern_ids": ["a", "b"],
        "patterns": [
            {"id": "a", "phase_sha256": "1" * 64},
            {"id": "b", "phase_sha256": "2" * 64},
        ],
        "frames_per_pattern": {"a": 4, "b": 4},
        "n_frames_expected": 8,
        "reproduction": {"rounds": ["r1", "r2", "r3"]},
        "focus_compensation": {"composed_gray_sha256": {"a": "3" * 64}},
    }
    other = json.loads(json.dumps(base))
    other["out"] = str(tmp_path / "s2_r2")
    other["timestamp_utc"] = "2026-11-24T10:00:00+00:00"
    assert SCRIPT.plan_digest(base) == SCRIPT.plan_digest(other)

    drifted = json.loads(json.dumps(base))
    drifted["patterns"][1]["phase_sha256"] = "9" * 64
    assert SCRIPT.plan_digest(base) != SCRIPT.plan_digest(drifted)


def test_manifest_is_only_written_at_out_root(tmp_path: Path):
    probes = _three_probes(tmp_path)
    args = _args(tmp_path, probes)
    calls: list[list[str]] = []
    _, sleep = _recording_sleep()

    assert SCRIPT.run_sessions(args, runner=_fake_runner(calls), sleep=sleep) == 0
    manifests = sorted(tmp_path.rglob("cross_session_manifest.json"))
    assert manifests == [tmp_path / "root" / "cross_session_manifest.json"]
