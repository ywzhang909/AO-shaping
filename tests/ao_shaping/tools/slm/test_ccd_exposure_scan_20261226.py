"""仅用替身验证旧板会话。禁止加载原生SLM库或访问现场。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from ao_shaping.drivers.ccd import common
from ao_shaping.drivers.slm import santec
from ao_shaping.tools.kernels import device_mutex
from ao_shaping.tools.slm import init_ablation as exp
from scripts.slm import ccd_exposure_scan_20261226 as scan


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    cal = exp.Stage1Calibration.from_record_file(exp.SOURCE)
    source = tmp_path / "stage.json"
    exp.save(
        source,
        dict(
            stage0=dict(
                slm=dict(drive_board_id="OLD", serial_number="OLD"),
                camera=dict(serial_number="CCD"),
            )
        ),
    )
    monkeypatch.setattr(exp, "SOURCE", source)
    cfg = dict(
        isolated_usb="port|arrival",
        drive_id="OLD",
        slm_serial="OLD",
        ccd_serial="CCD",
        ccd_gain_db=0.0,
        ccd_exposure_ms=0.02,
    )
    log: list[str] = []
    lock = Mock()
    lock.acquire.side_effect = lambda timeout: log.append("lock") or timeout == 3600
    lock.release.side_effect = lambda: log.append("release")
    monkeypatch.setattr(device_mutex.DeviceLock, "default", lambda label: lock)
    monkeypatch.setattr(device_mutex, "find_device_using_processes", lambda **kw: [])
    monkeypatch.setattr(exp, "usb_binding", lambda: "port|arrival")
    monkeypatch.setattr(
        exp, "time", SimpleNamespace(sleep=lambda n: log.append(str(n)))
    )
    sdk = Mock()
    sdk.SLM_Ctrl_Open.side_effect = lambda n: log.append("open") or 0
    sdk.SLM_Ctrl_Close.side_effect = lambda n: log.append("close") or 0

    def identity(n: int, buf: Any, *args: Any) -> int:
        assert n == 1
        log.append("drive" if args else "serial")
        buf.value = b"OLD"
        return 0

    sdk.SLM_Ctrl_ReadSDO.side_effect = identity
    sdk.SLM_Ctrl_ReadSD.side_effect = identity
    sdk.SLM_Ctrl_ReadVI.return_value = 0
    sdk.SLM_Ctrl_ReadDS.return_value = 1
    slm = Mock(_slm=sdk, slm_number=1, temperature=(25.0, 26.0))
    slm.get_wavelength_info.side_effect = lambda: log.append("wave") or (1064, 993)
    slm.display_data.side_effect = lambda gray, **kw: log.append(
        "phase" if gray.any() else "zero"
    )
    monkeypatch.setattr(santec, "Santec", lambda **kw: slm)
    cam = Mock(bit_depth=12, cam=None, _acquisition_on=True)
    dev = Mock()
    dev.DeviceSerialNumber.get.return_value = "CCD"
    cam.device_manager.update_device_list.return_value = (
        1,
        [dict(sn="CCD", access_status=1)],
    )
    cam.device_manager.open_device_by_sn.side_effect = lambda sn: (
        log.append("camera") or dev
    )
    cam._configure_opened_device.side_effect = lambda *args: log.append("configure")
    dev.close_device.side_effect = lambda: log.append("camera-close")
    cam.get_exposure_time_ms.return_value = 0.02
    cam.reset_exposure_time.return_value = 0.02
    cam._float_from_readback.return_value = 0.0
    cam._int_from_readback.return_value = 0
    monkeypatch.setattr(common, "create_camera", lambda *a, **kw: cam)
    return SimpleNamespace(**locals())


@pytest.mark.parametrize(
    "fault",
    [
        "usb",
        "replug",
        "busy",
        "drive",
        "serial",
        "mode",
        "wave",
        "temp",
        "ccd",
        "gain",
        "auto",
        "exposure",
        "body",
        "end",
        "open",
        "close",
        "access",
        "occupied",
        "missing",
        "slot",
        "stop",
        "nan",
    ],
)
def test_fails_closed(rig: Any, fault: str) -> None:
    r = rig
    if fault == "stop":
        r.dev.stream_off.side_effect = RuntimeError("stop failed")
    if fault == "nan":
        r.cam.get_exposure_time_ms.return_value = float("nan")
    if fault == "usb":
        r.cfg["isolated_usb"] = "other"
    if fault == "replug":
        r.monkeypatch.setattr(
            exp, "usb_binding", Mock(side_effect=["port|arrival", "other"])
        )
    if fault == "busy":
        r.monkeypatch.setattr(
            device_mutex, "find_device_using_processes", lambda **kw: [1]
        )
    if fault == "drive":
        r.sdk.SLM_Ctrl_ReadSDO.side_effect = lambda *args: -10002
    if fault == "serial":
        r.sdk.SLM_Ctrl_ReadSD.side_effect = lambda *args: 0
    if fault == "mode":
        r.sdk.SLM_Ctrl_ReadVI.return_value = -10002
    if fault == "slot":
        r.sdk.SLM_Ctrl_ReadDS.return_value = -10002
    if fault == "wave":
        r.slm.get_wavelength_info.side_effect = lambda: (1064, 998)
    if fault == "temp":
        r.slm.temperature = (0, 20)
    if fault == "ccd":
        r.dev.DeviceSerialNumber.get.return_value = "OTHER"
    if fault == "gain":
        r.cam._float_from_readback.return_value = 1
    if fault == "auto":
        r.cam._int_from_readback.return_value = 1
    if fault == "exposure":
        r.cam.get_exposure_time_ms.return_value = 0.04
    if fault == "open":
        r.sdk.SLM_Ctrl_Open.side_effect = lambda n: -10002
    if fault == "close":
        r.sdk.SLM_Ctrl_Close.side_effect = lambda n: -10002
    if fault == "access":
        r.cam.device_manager.update_device_list.return_value = (
            1,
            [dict(sn="CCD", access_status=2)],
        )
    if fault == "missing":
        r.cam.device_manager.update_device_list.return_value = (0, [])
    if fault == "occupied":
        r.cam.device_manager.open_device_by_sn.side_effect = RuntimeError(
            "REPEAT_OPENED"
        )
    with pytest.raises((RuntimeError, PermissionError, BlockingIOError)):
        with exp.hardware(r.tmp_path, r.cal, r.cfg) as bench:
            if fault in ("body", "end"):
                bench.push_phase(np.ones((2, 2), np.uint16))
                if fault == "body":
                    raise RuntimeError("abort")
                r.slm.temperature = (-1, 25)
            else:
                assert fault in ("close", "stop")
    assert "zero" not in r.log
    if fault not in ("body", "end"):
        assert "phase" not in r.log
    if fault in ("usb", "replug", "busy", "access", "missing"):
        r.sdk.SLM_Ctrl_Open.assert_not_called()
    if "open" in r.log:
        r.sdk.SLM_Ctrl_Close.assert_called_once_with(1)
    if fault == "stop":
        r.dev.close_device.assert_called_once()
    if fault == "open":
        r.sdk.SLM_Ctrl_Close.assert_not_called()
    if fault == "ccd":
        assert "configure" not in r.log
    if fault == "occupied":
        r.cam.device_manager.open_device_by_sn.assert_called_once_with("CCD")
    if "lock" in r.log:
        assert r.log[-1] == "release"
    r.slm.open.assert_not_called()
    r.slm.close.assert_not_called()
    r.slm.save_config.assert_not_called()
    assert "error" in json.loads(
        (r.tmp_path / "optical_path_record.json").read_text("utf8")
    )


@pytest.mark.parametrize("scanning", [True, False])
def test_same_session(rig: Any, scanning: bool) -> None:
    r = rig
    record = {} if scanning else None
    with exp.hardware(r.tmp_path, r.cal, r.cfg, scan_record=record) as bench:
        bench.push_phase(np.ones((2, 2), np.uint16))
    assert r.log == [
        "lock",
        "210",
        "open",
        "2.5",
        "drive",
        "serial",
        "wave",
        "camera",
        "configure",
        "phase",
        "drive",
        "serial",
        "wave",
        "camera-close",
        "zero",
        "close",
        "release",
    ]
    assert r.sdk.SLM_Ctrl_Open.call_count == 1
    r.slm.save_config.assert_not_called()
    assert scan.hardware is exp.hardware


def test_dual_phase_scan(rig: Any) -> None:
    r = rig
    (r.tmp_path / "raw").mkdir()
    cal = SimpleNamespace(roi_center=(2, 2), roi_size=(4, 4), ccd_size=(4, 4))
    r.cam.cam = r.dev
    bench = Mock(_cam=r.cam)
    bench.set_exposure_ms.side_effect = lambda ms: ms
    frame = np.zeros((4, 4), dtype=np.uint16)
    frame[1, 1] = 2800
    bench.grab_after_settle.return_value = frame
    r.monkeypatch.setattr(scan, "WORK_MS", (0.02,))
    r.monkeypatch.setattr(scan, "PROBE_MS", ())
    rows: list[dict] = []
    assert scan.scan(bench, cal, {"zero": frame, "square": frame}, r.tmp_path, rows)[
        "eligible"
    ]
    assert len(list((r.tmp_path / "raw").glob("*.npy"))) == 10
    cfg = dict(
        r.cfg,
        round_id=r.tmp_path.name,
        camera="daheng",
        verified=True,
        verified_at_utc="utc",
    )
    path = r.tmp_path / "ccd_config.json"
    exp.save(path, cfg)
    exp.save(
        r.tmp_path / "optical_path_record.json",
        dict(
            cfg,
            opened=True,
            slm_closed=True,
            ccd_closed=True,
            close_returned=True,
            lock_released=True,
        ),
    )
    assert exp.scan_config(path) == cfg
    exp.save(path, dict(cfg, ccd_exposure_ms=0.04))
    with pytest.raises(ValueError):
        exp.scan_config(path)


@pytest.mark.skipif(exp.os.name != "nt", reason="Windows PnP脚本")
@pytest.mark.parametrize("state", ["single", "two", "wrong_parent", "none"])
def test_usb_script(monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    # 替换两个系统命令，在隔离的PowerShell进程运行真实筛选表达式。
    original = exp.subprocess.check_output

    def simulate(args: list[str], **kwargs: Any) -> str:
        prelude = r"""
        $state='STATE'
        $root='USB\VID_0403&PID_601F\TEST'
        function Get-PnpDevice([switch]$PresentOnly){
            if ($state -eq 'none'){return}
            $board=[pscustomobject]@{InstanceId=$root;Status='OK';FriendlyName='USB Composite Device'}
            $board
            if ($state -eq 'two'){$board}
            [pscustomobject]@{InstanceId='USB\VID_0403&PID_601F&MI_00\CHILD';Status='OK';FriendlyName='FT601'}
        }
        function Get-PnpDeviceProperty($InstanceId,$KeyName){
            $data=switch ($KeyName){
              DEVPKEY_Device_Parent {if ($state -eq 'wrong_parent'){'OTHER'}else{$root}}
              DEVPKEY_Device_LocationPaths {'PORT'}
              DEVPKEY_Device_LastArrivalDate {[datetime]::UtcNow}
            }
            [pscustomobject]@{Data=$data}
        }
        """.replace("STATE", state)
        return original(
            [*args[:-1], prelude + args[-1]], stderr=exp.subprocess.PIPE, **kwargs
        )

    monkeypatch.setattr(exp.subprocess, "check_output", simulate)
    if state == "single":
        assert exp.usb_binding().startswith(r"USB\VID_0403&PID_601F\TEST|PORT|")
    else:
        with pytest.raises(exp.subprocess.CalledProcessError):
            exp.usb_binding()


@pytest.mark.parametrize("unit", ["E1", "E4", "E5"])
def test_real_dispatch_requires_board_before_trial(rig: Any, unit: str) -> None:
    r = rig
    r.monkeypatch.setattr(exp, "ROOT", r.tmp_path)
    r.monkeypatch.setattr(exp.Stage1Calibration, "from_record_file", lambda path: r.cal)
    trial = Mock()
    r.monkeypatch.setattr(exp, "Trial", lambda *args: trial)
    trial.plan = None
    with pytest.raises(RuntimeError, match="CUDA Graph"):
        exp.run(unit, r.cfg)
    assert not r.log
    trial.plan = object()
    r.sdk.SLM_Ctrl_ReadSDO.side_effect = lambda *args: -10002
    with pytest.raises(RuntimeError, match="-10002"):
        exp.run(unit, r.cfg)
    trial.run_arm.assert_not_called()
    trial.pairs.assert_not_called()
    assert r.log == ["lock", "210", "open", "2.5", "close", "release"]
