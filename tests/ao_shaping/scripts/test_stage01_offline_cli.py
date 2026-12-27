"""离线复核与跨进程锁测试，不访问硬件。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ao_shaping.tools.kernels import device_mutex
from scripts.slm import dynamic_closed_loop_stage01_20261223 as stage


def test_cli_lock_contention_and_release(tmp_path: Path) -> None:
    path = tmp_path / "test.lock"
    env = {**os.environ, device_mutex.LOCK_PATH_ENV: str(path)}
    cli = [sys.executable, "-m", device_mutex.__name__]
    result = subprocess.run(
        [*cli, "acquire", "--", *cli, "--check-only"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1, result.stderr
    outer, inner, released = map(json.loads, result.stdout.splitlines())
    assert outer["scope"] == "child_process" and outer["acquired"]
    assert not inner["acquired"] and inner["reason"] == "busy"
    assert released["released"] and not path.exists()
    for action in ("--check-only", "acquire"):
        result = subprocess.run(
            [*cli, action], env=env, capture_output=True, text=True, timeout=30
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout.splitlines()[0])["scope"] == "trial_only"
        assert not path.exists()


def test_dispatch_legacy_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    args = ["--probe-devices", "--probe-slm-number", "2"]
    monkeypatch.setattr(
        device_mutex, "_probe_main", lambda argv: 17 if argv == args else 1
    )
    assert device_mutex._main(args) == 17
    with pytest.raises(SystemExit):
        device_mutex._main(["--check-only", *args])


def test_modes_exclusive() -> None:
    with pytest.raises(SystemExit):
        stage.main(["--check-only", "--execute"])
    with pytest.raises(SystemExit):
        stage.main(["--record", "record.json", "--execute"])


@pytest.mark.parametrize(
    "code",
    ["raise SystemExit(7)", "import os, signal; os.kill(os.getpid(), signal.SIGINT)"],
    ids=["abnormal_exit", "interrupt"],
)
def test_acquire_releases_after_child_failure(tmp_path: Path, code: str) -> None:
    path = tmp_path / "test.lock"
    env = {**os.environ, device_mutex.LOCK_PATH_ENV: str(path)}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            device_mutex.__name__,
            "acquire",
            "--",
            sys.executable,
            "-c",
            code,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    acquired, released = map(json.loads, result.stdout.splitlines())
    assert acquired["scope"] == "child_process" and acquired["acquired"]
    assert released == {"released": True}
    assert not path.exists()
    retry = subprocess.run(
        [sys.executable, "-m", device_mutex.__name__, "--check-only"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert retry.returncode == 0, retry.stderr
    assert not path.exists()


@pytest.mark.parametrize("payload", ["{}", "{", "null", '{"mode":"dry-run"}'])
def test_invalid_source(tmp_path: Path, payload: str) -> None:
    source = tmp_path / "record.json"
    source.write_text(payload, encoding="utf-8")
    out = tmp_path / "check"
    assert stage.main(["--check-only", "--record", str(source), "--out", str(out)]) == 2
    assert not out.exists()


@pytest.mark.skipif(
    not stage.HISTORICAL_RECORD.exists(), reason="本地历史记录未随仓库分发"
)
def test_check_historical_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stage, "_run_execute", lambda *_: pytest.fail("不能访问设备"))
    monkeypatch.setattr(
        stage, "_run_dry_run", lambda *_: pytest.fail("不能替换成合成记录")
    )
    out = tmp_path / "check"
    assert stage.main(["--check-only", "--out", str(out)]) == 0
    checked = json.loads((out / "check_only.json").read_bytes())
    assert checked["current_device_status"] == "not_checked"
    assert checked["source_sha256"] == stage._sha256_file(stage.HISTORICAL_RECORD)
    assert checked["jacobian"]["n_points"] == 12
    assert checked["jacobian"]["rms_residual_px"] == pytest.approx(1.622495608)
    assert checked["recommended_pupil"]["working_gate_radius_px"] == 420
    assert checked["recommended_pupil"]["disc_r90_px"] == pytest.approx(468.345891)
    identity = checked["slm_identity_comparison"]
    assert identity["historical_slm"]["two_pi_gray"] == 993
    assert identity["new_slm"]["two_pi_gray"] == 951
    assert (
        identity["historical_slm"]["serial_number"]
        != identity["new_slm"]["serial_number"]
    )
    assert identity["same_identity"] is False
    assert set(identity["different_fields"]) == {"serial_number", "two_pi_gray"}
    assert identity["historical_calibration_usable_for_new_slm"] is False
    assert "未探测" in identity["note"]
    assert stage.main(["--check-only", "--out", str(out)]) == 2


@pytest.mark.skipif(
    not stage.HISTORICAL_RECORD.exists(), reason="本地历史记录未随仓库分发"
)
@pytest.mark.parametrize(
    ("keys", "replacement"),
    [
        (("stage0", "saturated_px_total"), 1),
        (("stage1c_carrier_roi", "carrier_rows", 0, "sign"), -1),
        (("stage1c_carrier_roi", "carrier_rows", 0, "dx_px"), 100),
        (("stage1c_carrier_roi", "carrier_rows", 0, "dy_px"), float("nan")),
        (("stage1c_carrier_roi", "jacobian", "rms_residual_px"), 0),
        (("stage1b_pupil", "knife_edge", "axes", "x", "passes", 0, "E128"), [0] * 37),
        (("stage1b_pupil", "concentric_disc", "rows", 9, "E128_first_order"), 0),
        (("stage1b_pupil", "recommended_pupil", "working_gate_radius_px"), 419),
        (("verdict",), "RUNNING"),
        (("utc_end",), None),
        (("utc_end",), "2020-01-01T00:00:00Z"),
        (("utc_start",), "not-a-time"),
    ],
)
def test_reject_corrupt_record(
    tmp_path: Path, keys: tuple[str | int, ...], replacement: object
) -> None:
    data = json.loads(stage.HISTORICAL_RECORD.read_bytes())
    target = data
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = replacement
    source = tmp_path / "record.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    assert (
        stage.main(
            ["--check-only", "--record", str(source), "--out", str(tmp_path / "check")]
        )
        == 2
    )
