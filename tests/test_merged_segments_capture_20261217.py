"""合并采集编排脚本的定向测试。

全部用假设备：不打开 SLM/CCD/激光，不取真实 ``bench.lock``，不执行真实采集
子进程。覆盖段调度、逐段前置守卫、失败即停、人工门超时、设备释放与预演。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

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

    #: 测试用的门控段定档曝光（ms）；真实值由本段平场读数决定，脚本里不写死
    PUPIL_EXPOSURE: float = 0.1

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.out_root = tmp_path / "run"
        self.preflight_path = tmp_path / "preflight.json"
        segments: dict[str, Any] = {}
        for key in list(merged.EXPOSURE_LIMITS_MS) + ["s3_pupil_gate_capture"]:
            segments[key] = {
                "camera_sn": merged.CAMERA_SN,
                "camera_enum_sn": merged.CAMERA_SN,
                "camera_readback_sn": merged.CAMERA_SN,
                "camera_ip": merged.CAMERA_IP,
                "slm_open_ok": True,
                "saturation_pixels": 0,
                "dark_frame_count": merged.DARK_FRAME_MIN[key],
                "exposure_ms": (
                    self.PUPIL_EXPOSURE
                    if key == "s3_pupil_gate_capture"
                    else merged.EXPOSURE_LIMITS_MS[key]
                ),
                "panel_gate_ok": True,
            }
        gate = segments["s3_pupil_gate_capture"]
        gate["center_x"] = merged.PUPIL_SCAN_CENTRE_PANEL[0]
        gate["center_y"] = merged.PUPIL_SCAN_CENTRE_PANEL[1]
        gate["radius_x_px"] = merged.PUPIL_RADIUS_X_PX
        gate["radius_y_px"] = merged.PUPIL_RADIUS_Y_PX
        gate["exposure_from_flats"] = {
            "verdict": "TARGET_WINDOW",
            "selected_ms": self.PUPIL_EXPOSURE,
        }
        gate["pupil_geometry_source"] = str(merged.GEOMETRY_JSON)
        gate["pupil_geometry_sha256"] = merged.PUPIL_GEOMETRY["sha256"]
        self.preflight_path.write_text(
            json.dumps({"segments": segments}, ensure_ascii=False), encoding="utf-8"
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
    assert [s["exposure_ms"] for s in plan["segments"]] == [1.2, None, 0.03]
    assert [s["exposure_rule"] for s in plan["segments"]] == [
        "frozen",
        "from_segment_flats",
        "frozen",
    ]
    assert all(s["manual_gate_before"] for s in plan["segments"])
    assert plan["mode"] == "dry-run"
    assert plan["excluded"][0]["segment"] == "s1_pupil_knife_recheck"
    assert plan["excluded"][0]["state"] == "excluded"
    assert plan["geometry"]["exists"] is True
    # 中心与两轴半径来自窗口③ 权威文件，且两轴分开保存
    assert plan["geometry"]["centre_panel_px"] == list(merged.PUPIL_SCAN_CENTRE_PANEL)
    assert plan["geometry"]["radius_x_px"] == merged.PUPIL_RADIUS_X_PX
    assert plan["geometry"]["radius_y_px"] == merged.PUPIL_RADIUS_Y_PX
    assert "axes.x/y" in plan["geometry"]["radius_source"]
    assert "radius_px" not in plan["geometry"]
    assert plan["slm_open_spacing_min_s"] >= 200.0


def test_plan_guard_argv_uses_frozen_exposure(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    plan = _plan(harness, live=False)
    segments = {s["key"]: s for s in plan["segments"]}
    assert "--exposure-ms" in segments["s5_tilt_defocus_recapture"]["argv"]
    idx = segments["s5_tilt_defocus_recapture"]["argv"].index("--exposure-ms")
    assert segments["s5_tilt_defocus_recapture"]["argv"][idx + 1] == "0.03"
    assert "--live" not in segments["s3_pupil_gate_capture"]["argv"]
    assert "--execute" in segments["s5_tilt_defocus_recapture"]["argv"]
    # 预演不注入 --live：段 2 留 dry-run（不取锁、不开设备），只过门禁
    live_plan = _plan(harness, live=True)
    live_segments = {s["key"]: s for s in live_plan["segments"]}
    assert "--live" in live_segments["s3_pupil_gate_capture"]["argv"]


def test_live_runs_all_segments_in_order_with_gates(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())
    plan = _plan(harness)
    plan["slm_open_spacing_min_s"] = 0.0  # 测试无真实等待，仅走通流程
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
    ("key", "field", "bad_value", "expected_calls", "lock_acquired"),
    [
        ("s2_zero_order_pair", "camera_sn", "UNEXPECTED_SN", 0, True),
        # 2026-12-21 加严：readback 与 enum 都等于锚点时，只改一项也必须被拒。
        ("s2_zero_order_pair", "camera_enum_sn", "UNEXPECTED_SN", 0, True),
        ("s2_zero_order_pair", "camera_readback_sn", "UNEXPECTED_SN", 0, True),
        ("s3_pupil_gate_capture", "saturation_pixels", 1, 1, True),
        ("s5_tilt_defocus_recapture", "exposure_ms", 0.1, 2, True),
        ("s3_pupil_gate_capture", "center_x", 1100.0, 1, True),
        ("s3_pupil_gate_capture", "radius_x_px", 250.0, 1, True),
        ("s3_pupil_gate_capture", "radius_y_px", 250.0, 1, True),
        ("s3_pupil_gate_capture", "pupil_geometry_sha256", "0" * 64, 0, False),
        ("s3_pupil_gate_capture", "exposure_from_flats", None, 1, True),
        ("s5_tilt_defocus_recapture", "dark_frame_count", 0, 2, True),
    ],
)
def test_preflight_guards_reject_bad_evidence(monkeypatch, tmp_path, key, field, bad_value, expected_calls, lock_acquired):
    harness = _Harness(monkeypatch, tmp_path)
    doc = json.loads(harness.preflight_path.read_text(encoding="utf-8"))
    doc["segments"][key][field] = bad_value
    harness.preflight_path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())
    plan = _plan(harness)
    plan["slm_open_spacing_min_s"] = 0.0  # 测试无真实等待，仅走通流程
    rc = merged.run_live(plan, _args(preflight_json=harness.preflight_path))
    assert rc == 1
    assert len(harness.calls) == expected_calls
    release = json.loads((harness.out_root / "device_release.json").read_text(encoding="utf-8"))
    assert release["aborted"]
    assert release["lock_released"] is lock_acquired


def test_preflight_template_is_rejected_by_live(monkeypatch, tmp_path):
    """模板（template=true）不得当自检证据用：--live 必须拒绝，且不取锁、不跑段。"""
    harness = _Harness(monkeypatch, tmp_path)
    template = merged.build_preflight_template()
    assert template["template"] is True
    harness.preflight_path.write_text(json.dumps(template, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())
    plan = _plan(harness)
    plan["slm_open_spacing_min_s"] = 0.0
    rc = merged.run_live(plan, _args(preflight_json=harness.preflight_path))
    assert rc == 1
    assert harness.calls == []
    assert all(lock.acquired == 0 for lock in _FakeLock.instances)
    release = json.loads((harness.out_root / "device_release.json").read_text(encoding="utf-8"))
    assert "模板" in release["aborted"]
    assert release["lock_released"] is False


def test_preflight_template_rejection_is_raised_by_loader(tmp_path):
    template = merged.build_preflight_template()
    path = tmp_path / "template.json"
    path.write_text(json.dumps(template, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(merged.SegmentError) as exc:
        merged.load_preflight(path)
    assert "template=true" in str(exc.value)


def test_preflight_template_places_geometry_and_placeholders():
    """几何按窗口③ 预填并带来源与哈希；实测字段一律占位。"""
    template = merged.build_preflight_template()
    gate = template["segments"][merged.PUPIL_GATE_SEGMENT_KEY]
    assert gate["center_x"] == merged.PUPIL_SCAN_CENTRE_PANEL[0]
    assert gate["center_y"] == merged.PUPIL_SCAN_CENTRE_PANEL[1]
    assert gate["radius_x_px"] == merged.PUPIL_RADIUS_X_PX
    assert gate["radius_y_px"] == merged.PUPIL_RADIUS_Y_PX
    assert gate["pupil_geometry_sha256"] == merged.PUPIL_GEOMETRY["sha256"]
    assert Path(gate["pupil_geometry_source"]).resolve() == merged.GEOMETRY_JSON.resolve()
    for key, entry in template["segments"].items():
        for field in merged.TEMPLATE_MEASURED_FIELDS:
            assert entry[field] == merged.TEMPLATE_PLACEHOLDER, f"{key}.{field} 未留占位"
    assert "未经验证不得直接用于 --live" in template["notice"]


def test_emit_preflight_template_cli_writes_file(tmp_path):
    out = tmp_path / "preflight_template.json"
    rc = merged.main(["--emit-preflight-template", str(out)])
    assert rc == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["template"] is True
    assert merged.PUPIL_GATE_SEGMENT_KEY in doc["segments"]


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


def test_wait_interval_shorter_than_minimum_aborts(monkeypatch, tmp_path):
    """段间 SLM 打开间隔低于下限必须按失败即停，不得压缩。"""
    harness = _Harness(monkeypatch, tmp_path)
    plan = _plan(harness)
    plan["slm_open_spacing_min_s"] = 200.0
    with pytest.raises(merged.SegmentError):
        merged.record_wait([], plan, harness.out_root, 1000.0, 1100.0, "段间等待")
    # 下限满足时只记录不抛错
    rows: list[dict] = []
    merged.record_wait(rows, plan, harness.out_root, 1000.0, 1250.0, "段间等待")
    assert rows[0]["elapsed_s"] == 250.0


def test_record_wait_without_previous_segment_is_only_logged(tmp_path):
    rows: list[dict] = []
    merged.record_wait(rows, {"slm_open_spacing_min_s": 200.0}, tmp_path, None, 5000.0, "首段")
    assert rows[0]["elapsed_s"] == 0.0
    assert (tmp_path / "wait_log.json").exists()


def test_wait_rows_recorded_with_reason_and_elapsed(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path)
    monkeypatch.setattr(merged, "manual_gate", harness.gate_recorder())
    plan = _plan(harness)
    plan["slm_open_spacing_min_s"] = 0.0
    rc = merged.run_live(plan, _args(preflight_json=harness.preflight_path))
    assert rc == 0
    rows = json.loads((harness.out_root / "wait_log.json").read_text(encoding="utf-8"))
    assert len(rows) == 3
    assert all(r["reason"].startswith("人工门") for r in rows)
    assert all("elapsed_s" in r and r["min_required_s"] == 0.0 for r in rows)
    gates = json.loads((harness.out_root / "gate_log.json").read_text(encoding="utf-8"))
    assert [g["segment"] for g in gates] == [s["key"] for s in plan["segments"]]
    assert all(g["confirmed_items"] and g["operator_confirmed_utc"] for g in gates)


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
    plan["slm_open_spacing_min_s"] = 0.0  # 测试无真实等待，仅走通流程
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
