"""合并采集编排脚本的定向测试。

全部用假设备：不打开 SLM/CCD/激光，不取真实 ``bench.lock``，不执行真实采集
子进程。覆盖段调度、逐段前置守卫、失败即停、人工门超时、设备释放与预演。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "slm"))

import merged_segments_capture_20261217 as merged  # noqa: E402

REAL_RUN_SUBPROCESS = merged.run_subprocess


class _FakeLock:
    """替代 ``DeviceLock``：记录取锁/释放，不碰真实锁文件。"""

    instances: list[_FakeLock] = []

    def __init__(self, path: Path | None = None, *, label: str = "bench") -> None:
        self.path = Path(path) if path is not None else REPO_ROOT / "fake.lock"
        self.acquired = 0
        self.released = 0
        self.release_raises = False
        _FakeLock.instances.append(self)

    def acquire(self, timeout: float = 0) -> bool:
        self.acquired += 1
        return True

    def release(self) -> None:
        if self.release_raises:
            raise RuntimeError("release broken")
        self.released += 1

    def holder(self) -> dict:
        return {}


class _Harness:
    """把编排脚本的外部副作用全部替换成可观测的假件。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.out_root = tmp_path / "run"
        self.preflight_path = tmp_path / "preflight.json"
        self.preflight_path.write_text(
            json.dumps(
                {
                    "segments": {
                        key: {
                            "camera_sn": merged.CAMERA_SN,
                            "camera_ip": merged.CAMERA_IP,
                            "slm_open_ok": True,
                            "saturation_pixels": 0,
                            "dark_frame_count": 20,
                            "exposure_ms": exposure,
                            "panel_gate_ok": True,
                            "pupil_centre_panel_px": [1200.0, 825.0],
                            "pupil_radius_px": 225.0,
                        }
                        for key, exposure in merged.EXPOSURE_LIMITS_MS.items()
                    }
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.calls: list[tuple[str, list[str]]] = []
        self.gate_prompts: list[str] = []
        self.sleeps: list[float] = []
        _FakeLock.instances.clear()

        monkeypatch.setattr(merged.DeviceLock, "default", staticmethod(lambda *a, **k: _FakeLock()))
        monkeypatch.setattr(merged.time, "sleep", lambda s: self.sleeps.append(s))

        def _fake_run(script: Path, argv: list[str], log_path: Path, timeout_s: float):
            self.calls.append((str(script.relative_to(REPO_ROOT)), argv))
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("fake", encoding="utf-8")
            return {"cmd": [sys.executable, str(script), *argv], "returncode": 0, "elapsed_s": 0.1}

        monkeypatch.setattr(merged, "run_subprocess", _fake_run)

    def gate_recorder(self):
        def _gate(prompt: str, timeout_s: float) -> str:
            self.gate_prompts.append(prompt)
            return ""

        return _gate


def _plan(harness: _Harness, live: bool = True) -> dict:
    return merged.build_plan(live=live, out_root=harness.out_root)


def _args(**overrides) -> object:
    base = dict(
        live=True,
        out_root=None,
        wait_until_idle=1.0,
        post_acquire_delay_s=0.0,
        operator_timeout_s=1.0,
        segment_timeout_s=10.0,
        preflight_json=None,
    )
    base.update(overrides)
    return merged.argparse.Namespace(**base)


def test_plan_segment_order_and_excluded(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    plan = _plan(harness, live=False)
    assert [s["key"] for s in plan["segments"]] == [
        "s2_zero_order_pair",
        "s3_pupil_gate_capture",
        "s5_tilt_defocus_recapture",
    ]
    assert [s["exposure_ms"] for s in plan["segments"]] == [1.2, 0.2, 0.03]
    assert all(s["manual_gate_before"] for s in plan["segments"])
    assert plan["mode"] == "dry-run"
    assert plan["excluded"][0]["segment"] == "s1_pupil_knife_recheck"
    assert plan["excluded"][0]["state"] == "excluded"
    assert plan["geometry"]["exists"] is True
    assert plan["geometry"]["radius_px"] == 225.0


def test_plan_guard_argv_uses_frozen_exposure(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    plan = _plan(harness, live=False)
    segments = {s["key"]: s for s in plan["segments"]}
    assert "--exposure-ms" in segments["s5_tilt_defocus_recapture"]["argv"]
    idx = segments["s5_tilt_defocus_recapture"]["argv"].index("--exposure-ms")
    assert segments["s5_tilt_defocus_recapture"]["argv"][idx + 1] == "0.03"
    assert "--live" in segments["s3_pupil_gate_capture"]["argv"]
    assert "--execute" in segments["s5_tilt_defocus_recapture"]["argv"]


def test_live_runs_all_segments_in_order_with_gates(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())
    plan = _plan(harness)
    rc = merged.run_live(plan, _args(preflight_json=harness.preflight_path))
    assert rc == 0
    assert [Path(c[0]).as_posix() for c in harness.calls] == [
        "scripts/slm/zero_order_suppression_pair_20261215.py",
        "scripts/slm/pupil_gate_capture_20261211.py",
        "scripts/slm/issue247_capture_tilt_20261117.py",
    ]
    assert len(harness.gate_prompts) == 3
    lock = _FakeLock.instances[-1]
    assert lock.acquired == 1 and lock.released == 1
    release = json.loads((harness.out_root / "device_release.json").read_text(encoding="utf-8"))
    assert release["aborted"] == ""
    assert release["lock_released"] is True


def test_guard_failure_stops_remaining_segments(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())

    def _boom(script: Path, argv: list[str], log_path: Path, timeout_s: float):
        harness.calls.append((str(script.relative_to(REPO_ROOT)), argv))
        raise merged.SegmentError("段前置守卫失败：饱和像素 > 0")

    monkeypatch.setattr(merged, "run_subprocess", _boom)
    plan = _plan(harness)
    rc = merged.run_live(plan, _args(preflight_json=harness.preflight_path))
    assert rc == 1
    assert len(harness.calls) == 1
    release = json.loads((harness.out_root / "device_release.json").read_text(encoding="utf-8"))
    assert "饱和像素" in release["aborted"]
    assert release["lock_released"] is True


@pytest.mark.parametrize(
    ("key", "field", "bad_value", "expected_calls"),
    [
        ("s2_zero_order_pair", "camera_sn", "UNEXPECTED_SN", 0),
        ("s3_pupil_gate_capture", "saturation_pixels", 1, 1),
        ("s5_tilt_defocus_recapture", "exposure_ms", 0.1, 2),
        ("s3_pupil_gate_capture", "pupil_centre_panel_px", [1100.0, 800.0], 1),
        ("s2_zero_order_pair", "dark_frame_count", 0, 0),
    ],
)
def test_preflight_guards_reject_bad_evidence(monkeypatch, tmp_path, key, field, bad_value, expected_calls):
    harness = _Harness(monkeypatch, tmp_path)
    doc = json.loads(harness.preflight_path.read_text(encoding="utf-8"))
    doc["segments"][key][field] = bad_value
    harness.preflight_path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())
    plan = _plan(harness)
    rc = merged.run_live(plan, _args(preflight_json=harness.preflight_path))
    assert rc == 1
    assert len(harness.calls) == expected_calls
    release = json.loads((harness.out_root / "device_release.json").read_text(encoding="utf-8"))
    assert release["aborted"]
    assert release["lock_released"] is True


def test_missing_preflight_aborts(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())
    plan = _plan(harness)
    rc = merged.run_live(plan, _args(preflight_json=None))
    assert rc == 1
    assert harness.calls == []
    release = json.loads((harness.out_root / "device_release.json").read_text(encoding="utf-8"))
    assert "preflight" in release["aborted"]


def test_nonzero_segment_exit_stops_remaining(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())

    class _Proc:
        returncode = 2

    def _fake_run(cmd, **kwargs):
        harness.calls.append(("subprocess", cmd))
        return _Proc()

    monkeypatch.setattr(merged, "run_subprocess", REAL_RUN_SUBPROCESS)
    monkeypatch.setattr(merged.subprocess, "run", _fake_run)
    plan = _plan(harness)
    rc = merged.run_live(plan, _args(preflight_json=harness.preflight_path))
    assert rc == 1
    assert len(harness.calls) == 1
    release = json.loads((harness.out_root / "device_release.json").read_text(encoding="utf-8"))
    assert "退出码 2" in release["aborted"]
    assert release["lock_released"] is True


def test_manual_gate_timeout_aborts_and_releases(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)

    def _timeout(prompt: str, timeout_s: float) -> str:
        raise merged.ManualGateTimeout("人工门等待超时")

    monkeypatch.setattr(merged, "manual_gate", _timeout)
    plan = _plan(harness)
    rc = merged.run_live(plan, _args(preflight_json=harness.preflight_path))
    assert rc == 1
    assert harness.calls == []
    lock = _FakeLock.instances[-1]
    assert lock.released == 1
    release = json.loads((harness.out_root / "device_release.json").read_text(encoding="utf-8"))
    assert "人工门" in release["aborted"]


def test_manual_gate_blocks_then_raises_on_timeout(monkeypatch):
    class _Alive:
        def __init__(self, *a, **k) -> None:
            self.joined = None

        def start(self) -> None:
            return None

        def join(self, timeout: float | None = None) -> None:
            self.joined = timeout

        def is_alive(self) -> bool:
            return True

    monkeypatch.setattr(merged.threading, "Thread", _Alive)
    with pytest.raises(merged.ManualGateTimeout):
        merged.manual_gate("确认？", 30.0)


def test_lock_unavailable_aborts(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)

    def _no_lock(*a, **k):
        lock = _FakeLock()

        def _acquire(timeout: float = 0) -> bool:
            lock.acquired += 1
            return False

        lock.acquire = _acquire  # type: ignore[method-assign]
        return lock

    monkeypatch.setattr(merged.DeviceLock, "default", staticmethod(_no_lock))
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())
    plan = _plan(harness)
    rc = merged.run_live(plan, _args(preflight_json=harness.preflight_path))
    assert rc == 1
    assert harness.calls == []
    release = json.loads((harness.out_root / "device_release.json").read_text(encoding="utf-8"))
    assert "bench.lock" in release["aborted"]


def test_release_failure_still_writes_device_release(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())

    def _no_lock(*a, **k):
        lock = _FakeLock()
        lock.release_raises = True
        return lock

    monkeypatch.setattr(merged.DeviceLock, "default", staticmethod(_no_lock))
    plan = _plan(harness)
    rc = merged.run_live(plan, _args(preflight_json=harness.preflight_path))
    assert rc == 0
    release = json.loads((harness.out_root / "device_release.json").read_text(encoding="utf-8"))
    assert release["lock_released"] is False


def test_missing_preflight_aborts_live(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())
    plan = _plan(harness)
    rc = merged.run_live(plan, _args())
    assert rc == 1
    assert harness.calls == []
    release = json.loads((harness.out_root / "device_release.json").read_text(encoding="utf-8"))
    assert "preflight-json" in release["aborted"]


def test_explicit_dry_run_flag_prevents_live(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    out_root = tmp_path / "explicit_dry"
    monkeypatch.setattr(merged.DeviceLock, "default", staticmethod(lambda *a, **k: pytest.fail("不应取锁")))
    rc = merged.main(["--live", "--dry-run", "--out-root", str(out_root)])
    assert rc == 0
    plan = json.loads((out_root / "plan.json").read_text(encoding="utf-8"))
    assert plan["mode"] == "dry-run"
    assert harness.calls == []


def test_dry_run_opens_no_device(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    out_root = tmp_path / "dry"

    def _forbid(*a, **k):
        raise AssertionError("dry-run 不得取锁")

    monkeypatch.setattr(merged.DeviceLock, "default", staticmethod(_forbid))

    def _forbid_sub(*a, **k):
        raise AssertionError("dry-run 不得执行子进程")

    monkeypatch.setattr(merged, "run_subprocess", _forbid_sub)
    rc = merged.main(["--out-root", str(out_root)])
    assert rc == 0
    plan = json.loads((out_root / "plan.json").read_text(encoding="utf-8"))
    assert plan["mode"] == "dry-run"
    assert len(plan["segments"]) == 3
    assert _FakeLock.instances == []
