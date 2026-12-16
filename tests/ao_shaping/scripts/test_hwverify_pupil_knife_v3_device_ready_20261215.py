# -*- coding: utf-8 -*-
"""设备就绪包装脚本的单测（2026-12-15），全部 fake/离线，绝不触碰真实设备。

覆盖：
* dry-run 不调用任何设备依赖、不创建采集目录；输出可直接上机的命令与 config 预演；
* config.json 采前冻结内容与来源 SHA；
* 冻结常量与预注册一致；
* 非空目录 / r1 目录拒绝，绝不覆盖；
* G4 零级扣除使用本次实测值而非硬编码 r1 常量；
* --device（fake 依赖）路径：曝光真传给相机、唯一一次 Santec.open(1064)、
  require_drive_board_entry、wait_until_idle(900) 与 210s 持锁空等、
  饱和=0 门、device_release.json 三项 true 与 manifest cleanup；
* 先 G1–G6 再 V1–V8；闸门未过不得标通过；
* 脚本不新增 FFT、不调用 disk blaze。
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.slm import hwverify_pupil_knife_v3_device_ready_20261215 as mod


# --------------------------------------------------------------------------- #
# 1) dry-run 与 CLI 默认安全
# --------------------------------------------------------------------------- #
def test_dry_run_never_touches_device_and_writes_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _forbidden_deps() -> dict:
        raise AssertionError("dry-run 不得调用 _device_deps()/任何设备驱动")

    monkeypatch.setattr(mod, "_device_deps", _forbidden_deps)
    out = tmp_path / "capture_must_not_exist"
    dry_out = tmp_path / "dry.json"
    args = mod.build_parser().parse_args(
        ["--dry-run", "--out", str(out), "--dry-run-out", str(dry_out)]
    )
    rc = mod.run_dry_run(args)
    assert rc == 0
    assert not out.exists(), "dry-run 不得创建采集目录"
    data = json.loads(dry_out.read_text(encoding="utf-8"))
    assert data["mode"] == "dry_run"
    assert data["device_touched"] is False
    assert data["device_imports_loaded"] is False
    assert "--device" in data["next_command"]
    assert str(out) in data["next_command"]
    assert "--exposure-ms" in data["next_command"]
    assert "--wait-until-idle 900" in data["next_command"]
    assert "--post-acquire-delay-s 210" in data["next_command"]
    assert data["precondition_checklist"]
    assert data["frozen_constants_check"]["ok"] is True
    cfg = data["config_json_preview"]
    assert cfg["preview_only"] is True
    assert cfg["half_widths"] == [32, 64, 96]
    assert cfg["zero_leak_plan"]["r1_constants_used"] is False
    assert cfg["criteria_order"]["first"] == mod.G1_TO_G6
    assert cfg["criteria_order"]["then"] == mod.V1_TO_V8
    assert data["device_release_required"] == {
        "slm_closed": True,
        "camera_closed": True,
        "lock_released": True,
    }


def test_parser_defaults_safe_mode_and_discipline_values() -> None:
    args = mod.build_parser().parse_args([])
    assert not args.device
    assert not args.verify
    assert not args.dry_run
    assert args.wait_until_idle == pytest.approx(900.0)
    assert args.post_acquire_delay_s == pytest.approx(210.0)
    assert args.exposure_ms == pytest.approx(0.1)
    assert args.slm_wavelength == 1064


def test_default_dispatch_is_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = {"dry": 0, "device": 0, "verify": 0}
    monkeypatch.setattr(mod, "run_dry_run", lambda a: called.__setitem__("dry", 1) or 0)
    monkeypatch.setattr(mod, "run_device", lambda a: called.__setitem__("device", 1) or 0)
    monkeypatch.setattr(mod, "run_verify", lambda a: called.__setitem__("verify", 1) or 0)
    assert mod.main([]) == 0
    assert called == {"dry": 1, "device": 0, "verify": 0}


# --------------------------------------------------------------------------- #
# 2) 冻结常量与 config 预冻结
# --------------------------------------------------------------------------- #
def test_frozen_constants_unchanged() -> None:
    check = mod.check_frozen_constants()
    assert check["ok"] is True, check["rows"]
    snap = check["snapshot"]
    assert snap["HALVES"] == [32, 64, 96]
    assert snap["PRIMARY_HALF"] == 64
    assert snap["MARGIN"] == pytest.approx(1172.0)
    assert snap["SWEEP_STEP"] == pytest.approx(8.0)
    assert snap["CORR_GATE"] == pytest.approx(0.95)
    assert snap["SE_R_GATE"] == pytest.approx(300.0)
    assert snap["S_ENVELOPE"] == [5.0, 70.0]
    assert snap["CENTRE_PRIOR"] == [1050.0, 712.5]
    assert snap["R_MIN"] == 50.0 and snap["R_MAX"] == 700.0
    assert snap["S_MIN"] == 0.0 and snap["S_MAX"] == 250.0
    sweep = mod.sweep_design()
    assert sweep["x"]["n"] == 294 and sweep["y"]["n"] == 294
    assert sweep["x"]["start"] == pytest.approx(1050.0 - 1172.0)
    assert sweep["y"]["start"] == pytest.approx(712.5 - 1172.0)


def test_config_prefreeze_content_and_source_sha(tmp_path: Path) -> None:
    out = tmp_path / "new_capture"
    out.mkdir()
    args = mod.build_parser().parse_args(
        [
            "--device",
            "--out",
            str(out),
            "--exposure-ms",
            "0.25",
            "--wait-until-idle",
            "900",
            "--post-acquire-delay-s",
            "210",
        ]
    )
    cfg, sha = mod.freeze_config(out, args)
    cfg_path = out / "config.json"
    assert cfg_path.is_file()
    assert sha == hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    stored = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert stored["preview_only"] is False
    assert stored["frozen_utc"]
    assert stored["half_widths"] == [32, 64, 96]
    assert stored["sweep"]["x"]["step"] == pytest.approx(8.0)
    assert stored["sweep"]["x"]["n"] == 294
    assert stored["exposure"]["requested_ms"] == pytest.approx(0.25)
    assert stored["geometry"]["pattern"].startswith("half_plane_tilt_kink_v3")
    assert stored["geometry"]["period"] == 32
    assert stored["zero_leak_plan"]["source"] == "this_capture_flat_frame_same_exposure"
    assert stored["zero_leak_plan"]["r1_constants_used"] is False
    assert stored["criteria_version"].endswith("20261215")
    prereg_sha = hashlib.sha256(mod.PREREG_PATH.read_bytes()).hexdigest()
    v3_sha = hashlib.sha256(mod.V3_SCRIPT.read_bytes()).hexdigest()
    assert stored["source"]["prereg"]["sha256"] == prereg_sha
    assert stored["source"]["v3_script"]["sha256"] == v3_sha
    assert stored["source"]["wrapper"]["sha256"] == hashlib.sha256(
        mod.WRAPPER_PATH.read_bytes()
    ).hexdigest()
    assert stored["device_discipline"]["wait_until_idle_s"] == pytest.approx(900.0)
    assert stored["device_discipline"]["post_acquire_delay_s"] == pytest.approx(210.0)
    assert stored["device_discipline"]["single_santec_open"] is True
    assert stored["device_discipline"]["slm_wavelength_nm"] == 1064


# --------------------------------------------------------------------------- #
# 3) 非空目录与 r1 保护
# --------------------------------------------------------------------------- #
def test_non_empty_out_dir_refused_without_device_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = tmp_path / "occupied"
    d.mkdir()
    keep = d / "keep.txt"
    keep.write_text("do-not-overwrite", encoding="utf-8")

    def _forbidden_deps() -> dict:
        raise AssertionError("非空目录应在设备调用前被拒绝")

    monkeypatch.setattr(mod, "_device_deps", _forbidden_deps)
    with pytest.raises(ValueError):
        mod.validate_out_dir(d)
    args = mod.build_parser().parse_args(["--device", "--out", str(d)])
    rc = mod.run_device(args)
    assert rc == 2
    assert keep.read_text(encoding="utf-8") == "do-not-overwrite"
    assert not (d / "config.json").exists()
    assert not (d / "device_release.json").exists()


def test_r1_directory_refused() -> None:
    if not mod.R1_DIR.exists():
        pytest.skip("r1 目录不存在于当前工作树")
    with pytest.raises(ValueError):
        mod.validate_out_dir(mod.R1_DIR)
    with pytest.raises(ValueError):
        mod.validate_out_dir(mod.R1_DIR / "nested")


def test_empty_existing_dir_allowed(tmp_path: Path) -> None:
    d = tmp_path / "empty"
    d.mkdir()
    mod.validate_out_dir(d)


# --------------------------------------------------------------------------- #
# 4) 零级泄漏：本次实测而非硬编码
# --------------------------------------------------------------------------- #
def test_zero_leak_measured_from_flat_frame_not_hardcoded() -> None:
    flat = np.zeros((400, 400), dtype=np.float64)
    flat[120, 100] = 2800.0
    flat[90:150, 260:340] = 2.0
    flat[340:400, 70:130] = 2.0
    fo = {"x": (350.0, 120.0), "y": (100.0, 370.0)}
    raw = mod.raw_zero_leak(flat, fo, mod.KV3.HALVES)
    assert raw["source"] == "this_capture_flat_frame_same_exposure"
    assert raw["flat_total"] > 0
    for ax in ("x", "y"):
        for h in (32, 64, 96):
            val = raw["axes"][ax][str(h)]["raw_energy"]
            assert val > 0
            # 与既有 _window_energy 直接算出的值一致
            direct = mod.KV3.S2B1._window_energy(flat, fo[ax][0], fo[ax][1], h)["E"]
            assert val == pytest.approx(float(direct))
    norm = mod.normalize_zero_leak(raw, {"x": 2.0 * raw["flat_total"], "y": 0.5 * raw["flat_total"]})
    assert norm["axes"]["x"]["64"]["leak_norm"] == pytest.approx(
        raw["axes"]["x"]["64"]["raw_energy"] * 2.0
    )
    assert norm["axes"]["y"]["96"]["leak_norm"] == pytest.approx(
        raw["axes"]["y"]["96"]["raw_energy"] * 0.5
    )
    E = np.linspace(100.0, 200.0, 50)
    sub = mod.subtract_zero_leak(E, 7.25)
    assert np.allclose(sub, E - 7.25)
    # 实测扣除量随平场泄漏变化，说明没有写死 r1 常量
    flat2 = flat.copy()
    flat2[90:150, 260:340] = 10.0
    raw2 = mod.raw_zero_leak(flat2, fo, mod.KV3.HALVES)
    assert raw2["axes"]["x"]["64"]["raw_energy"] != pytest.approx(
        raw["axes"]["x"]["64"]["raw_energy"]
    )
    src = mod.WRAPPER_PATH.read_text(encoding="utf-8")
    device_fns = src[
        src.index("def raw_zero_leak(") : src.index("def grab_sat_zero_frame(")
    ]
    assert "1.72" not in device_fns and "0.74" not in device_fns
    assert "ZERO_LEAK_X" not in device_fns and "ZERO_LEAK_Y" not in device_fns


# --------------------------------------------------------------------------- #
# 5) fake 设备采集流程
# --------------------------------------------------------------------------- #
class _FakeLock:
    def __init__(self) -> None:
        self.path = "fake-bench.lock"
        self.released = False

    def release(self) -> None:
        self.released = True


class _FakeSLM:
    def __init__(self, events: list[str], **kwargs) -> None:
        self.events = events
        self.kwargs = kwargs
        self.open_calls = 0
        self.opened = False
        self.closed = False
        self.serial_number = "FAKE-SLM-SERIAL"
        self.last_phase = None

    def open(self) -> None:
        self.open_calls += 1
        self.opened = True
        self.events.append(f"slm_open:{self.open_calls}")

    def close(self) -> None:
        self.closed = True
        self.events.append("slm_close")

    def release(self) -> None:
        self.events.append("slm_release")

    def require_drive_board(self) -> str:
        self.events.append(f"drive_board:{self.open_calls}")
        return "FAKE-DB-SERIAL"

    def create_phase_from_array(self, phase: np.ndarray, max_grayscale: int | None = None):
        return phase

    def display_data(self, gray: np.ndarray, wait_time_s: float = 0.0, memory_number: Any = None):
        self.last_phase = gray


class _FakeCamera:
    def __init__(
        self,
        events: list[str],
        *,
        flat: np.ndarray,
        ref_x: np.ndarray,
        ref_y: np.ndarray,
        sweep: np.ndarray,
        pre_tune: bool = False,
    ) -> None:
        self.events = events
        self.serial_number = "FAKE-CAM-SERIAL"
        self.opened = False
        self.closed = False
        self.exposure_ms = None
        self.reset_calls: list[float] = []
        # 附文件预调先读平场/X首点/Y首点三类参考帧，再读两帧倾斜定位参考。
        self._queue = (
            [flat, flat, flat, ref_x, ref_y] if pre_tune else [flat, ref_x, ref_y]
        )
        self._sweep = sweep

    def open(self) -> None:
        self.opened = True
        self.events.append("camera_open")

    def close(self) -> None:
        self.closed = True
        self.events.append("camera_close")

    def reset_exposure_time(self, ms: float) -> float:
        self.exposure_ms = float(ms)
        self.reset_calls.append(float(ms))
        return float(ms)

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        if self._queue:
            return self._queue.pop(0).copy()
        return self._sweep.copy()


def _fake_frames(leak_pedestal: float = 2.0) -> dict[str, np.ndarray]:
    size = 400
    flat = np.zeros((size, size), dtype=np.float64)
    flat[120, 100] = 2800.0
    flat[90:150, 260:340] = leak_pedestal
    flat[340:400, 70:130] = leak_pedestal
    ref_x = np.zeros((size, size), dtype=np.float64)
    ref_x[120, 350] = 2800.0
    ref_y = np.zeros((size, size), dtype=np.float64)
    ref_y[370, 100] = 2800.0
    sweep = np.zeros((size, size), dtype=np.float64)
    sweep[120, 350] = 2800.0
    return {"flat": flat, "ref_x": ref_x, "ref_y": ref_y, "sweep": sweep}


def _run_fake_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    gate_fail: bool = False,
    exposure_ms: float = 0.25,
    pre_tune: bool = False,
):
    out = tmp_path / "capture_ok"
    frames = _fake_frames()
    if pre_tune:
        addendum = tmp_path / "addendum.md"
        addendum.write_text("fake frozen addendum", encoding="utf-8")
        monkeypatch.setattr(mod, "EXPOSURE_ADDENDUM_PATH", addendum)
    events: list[str] = []
    sleeps: list[float] = []
    captured: dict[str, object] = {}
    fake_lock = _FakeLock()

    def fake_sleep(sec: float) -> None:
        sleeps.append(float(sec))
        events.append(f"sleep:{float(sec):g}")

    monkeypatch.setattr(time, "sleep", fake_sleep)
    # 缩短扫描以保持单测快速；半宽/常数仍在冻结配置里核对
    monkeypatch.setattr(
        mod.KV3,
        "sweep_edges",
        lambda centre, *, margin=mod.KV3.MARGIN, step=mod.KV3.SWEEP_STEP: np.array(
            [centre - 16.0, centre - 8.0, centre]
        ),
    )

    class FakeLockFactory:
        @classmethod
        def default(cls):
            events.append("lock_default")
            return fake_lock

    def fake_wait(seconds, **kwargs):
        events.append("wait_until_idle")
        captured["wait_seconds"] = float(seconds)
        captured["wait_kwargs"] = kwargs
        captured["config_exists_at_wait"] = (out / "config.json").is_file()
        return SimpleNamespace(ok=True, lock=fake_lock)

    def fake_create_camera(cam_type, cam_id, **kwargs):
        events.append("camera_create")
        captured["create_camera"] = {
            "cam_type": cam_type,
            "cam_id": cam_id,
            "kwargs": kwargs,
        }
        cam = _FakeCamera(
            events,
            flat=frames["flat"],
            ref_x=frames["ref_x"],
            ref_y=frames["ref_y"],
            sweep=frames["sweep"],
            pre_tune=pre_tune,
        )
        captured["cam"] = cam
        return cam

    class FakeSantec:
        def __init__(self, **kwargs):
            events.append("slm_init")
            self._impl = _FakeSLM(events, **kwargs)
            captured["slm"] = self._impl
            captured["santec_kwargs"] = kwargs

        def __getattr__(self, item):
            return getattr(self._impl, item)

    def fake_require_drive_board_entry(slm):
        events.append("require_drive_board_entry")
        return slm.require_drive_board()

    def fake_evaluate_v3(windows_x, windows_y, **kwargs):
        events.append("evaluate_v3")
        captured["eval_windows_x"] = windows_x
        captured["eval_windows_y"] = windows_y
        captured["eval_kwargs"] = kwargs
        gates = {g: True for g in mod.G1_TO_G6}
        verdict = mod.KV3.VERDICT_CONSISTENT
        judged = True
        if gate_fail:
            gates["G3_multi_half"] = False
            verdict = mod.KV3.VERDICT_GATE_FAILED
            judged = False
        return {
            "verdict": verdict,
            "criteria_judged": judged,
            "gates": gates,
            "design_x": {"n": len(windows_x[0][1])},
            "design_y": {"n": len(windows_y[0][1])},
            "fit": {"R_shared": 262.0, "s": 40.0, "cx_x": 1055.0, "cx_y": 709.5},
            "passes": {},
            "fails": [] if judged else ["G3_multi_half"],
        }

    monkeypatch.setattr(mod.KV3, "evaluate_v3", fake_evaluate_v3)
    monkeypatch.setattr(
        mod,
        "_device_deps",
        lambda: {
            "DeviceLock": FakeLockFactory,
            "wait_until_idle": fake_wait,
            "create_camera": fake_create_camera,
            "Santec": FakeSantec,
            "require_drive_board_entry": fake_require_drive_board_entry,
        },
    )
    argv = [
        "--device",
        "--out",
        str(out),
        "--exposure-ms",
        str(exposure_ms),
        "--wait-until-idle",
        "900",
        "--post-acquire-delay-s",
        "210",
    ]
    if pre_tune:
        argv.append("--pre-tune-exposure")
    args = mod.build_parser().parse_args(argv)
    rc = mod.run_device(args)
    return rc, out, events, sleeps, captured, fake_lock, frames


def test_device_path_fake_full_flow_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rc, out, events, sleeps, captured, fake_lock, frames = _run_fake_device(
        tmp_path, monkeypatch
    )
    assert rc == 0
    # config 在设备调用前已冻结
    assert captured["config_exists_at_wait"] is True
    assert (out / "config.json").is_file()
    # 顺序：wait_until_idle -> 持锁空等 210s -> 开相机 -> 开 SLM -> 板卡入口
    i_wait = events.index("wait_until_idle")
    i_sleep210 = events.index("sleep:210")
    i_cam = events.index("camera_open")
    i_slm = events.index("slm_open:1")
    i_db = events.index("require_drive_board_entry")
    assert i_wait < i_sleep210 < i_cam < i_slm < i_db
    assert captured["wait_seconds"] == pytest.approx(900.0)
    assert 210.0 in sleeps
    # 曝光真传给 create_camera
    cc = captured["create_camera"]
    assert cc["kwargs"]["exposure_time_ms"] == pytest.approx(0.25)
    assert cc["kwargs"]["bit_depth"] == 12
    # 唯一一次 Santec.open(wavelength=1064)，无额外 probe open
    santec = captured["santec_kwargs"]
    assert santec["wavelength"] == 1064
    slm = captured["slm"]
    assert slm.open_calls == 1
    assert "precheck" not in " ".join(events)
    assert all(not e.startswith("slm_open:2") for e in events)
    # 饱和=0 门 + 每轴 3 帧保存（含 v3 offline-run 期望的 h 后缀别名）
    for ax in ("x", "y"):
        assert len(list((out / "frames").glob(f"sweep_{ax}_[0-9]*.npy"))) == 3
        for h in mod.KV3.HALVES:
            assert (
                len(list((out / "frames").glob(f"sweep_{ax}_h{h}_*.npy"))) == 3
            )
    assert (out / "references" / "flat_zero.npy").is_file()
    assert (out / "references" / "flat_start.npy").is_file()
    assert (out / "references" / "tilt_reference_x.npy").is_file()
    assert (out / "references" / "tilt_reference_y.npy").is_file()
    # 判定先走 evaluate_v3；G4 用本次实测零级泄漏
    assert "evaluate_v3" in events
    ek = captured["eval_kwargs"]
    assert ek["zero_leak_subtracted"] is True
    assert ek["exposure_us_x"] == pytest.approx(250.0)
    assert ek["exposure_us_y"] == pytest.approx(250.0)
    assert ek["half_widths_x"] == (32, 64, 96)
    assert ek["half_widths_y"] == (32, 64, 96)
    assert ek["frame_count_x"] == ek["frame_count_y"] == 3
    manifest = json.loads((out / "pupil_knife_v3_manifest.json").read_text(encoding="utf-8"))
    assert manifest["passed"] is True
    assert manifest["verdict"] == mod.KV3.VERDICT_CONSISTENT
    assert manifest["criteria_judged"] is True
    assert manifest["method"]["zero_leak_subtracted"] is True
    zl = manifest["method"]["zero_leak"]
    assert zl["source"] == "this_capture_flat_frame_same_exposure"
    assert zl["measured_this_capture"] is True
    assert zl["axes"]["x"]["64"]["raw_energy"] > 0
    assert zl["axes"]["y"]["64"]["raw_energy"] > 0
    assert zl["axes"]["x"]["64"]["raw_energy"] not in (1.72, 0.74)
    # manifest 记录了 config SHA 与 references
    cfg_sha = hashlib.sha256((out / "config.json").read_bytes()).hexdigest()
    assert manifest["config"]["sha256"] == cfg_sha
    assert "tilt_reference_x" in manifest["references"]
    assert "flat_start" in manifest["references"]
    rx = manifest["references"]["tilt_reference_x"]
    assert rx["first_order_peak_cam"] == rx["peak_cam"]
    assert "shift_from_zero_cam" in rx
    assert (out / "pupil_knife_manifest.json").is_file()
    alias = json.loads((out / "pupil_knife_manifest.json").read_text(encoding="utf-8"))
    assert alias["method"]["half_widths"] == [32, 64, 96]
    assert alias["method"]["zero_leak_subtracted"] is True
    # profiles 中 E_sub = E_norm - 本次实测 leak_norm
    prof = json.loads((out / "pupil_knife_v3_profiles.json").read_text(encoding="utf-8"))
    leak_norm = zl["axes"]["x"]["64"]["leak_norm"]
    assert np.allclose(
        np.array(prof["halves"]["64"]["x_E_sub"]),
        np.array(prof["halves"]["64"]["x_E_norm"]) - leak_norm,
    )
    # 三 true 释放证据与 cleanup
    rel = json.loads((out / "device_release.json").read_text(encoding="utf-8"))
    assert rel["slm_closed"] is True
    assert rel["camera_closed"] is True
    assert rel["lock_released"] is True
    cleanup = manifest["cleanup"]
    assert cleanup["slm_closed"] is True
    assert cleanup["camera_closed"] is True
    assert cleanup["lock_released"] is True
    assert captured["slm"].closed is True
    assert captured["cam"].closed is True
    assert fake_lock.released is True


def test_device_path_gate_fail_not_marked_passed_but_release_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rc, out, events, sleeps, captured, fake_lock, _frames = _run_fake_device(
        tmp_path, monkeypatch, gate_fail=True
    )
    assert rc == 1
    manifest = json.loads((out / "pupil_knife_v3_manifest.json").read_text(encoding="utf-8"))
    assert manifest["passed"] is False
    assert manifest["verdict"] == mod.KV3.VERDICT_GATE_FAILED
    assert manifest["criteria_judged"] is False
    assert manifest["gates"]["G3_multi_half"] is False
    rel = json.loads((out / "device_release.json").read_text(encoding="utf-8"))
    assert rel["slm_closed"] is True
    assert rel["camera_closed"] is True
    assert rel["lock_released"] is True
    assert captured["slm"].closed is True
    assert fake_lock.released is True


def test_judge_capture_real_gate_order_g1_g6_before_v1_v8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """用既有 v3.simulate_windows 快速生成设计剖面，验证 G 门先判且未过不标通过。"""
    centre = (mod.KV3.CENTRE_PRIOR[0] + 5.0, mod.KV3.CENTRE_PRIOR[1] - 3.0)
    wx, wy = mod.KV3.simulate_windows(
        R=262.0,
        s=30.0,
        centre=centre,
        halves=mod.KV3.HALVES,
        noise=20.0,
        fast=True,
        seed=20261215,
    )
    n = int(wx[0][1].size) * len(mod.KV3.HALVES)
    common = dict(
        stats_x=mod.KV3._ok_stats(n),
        stats_y=mod.KV3._ok_stats(n),
        fo_x=mod.KV3._fo_ok(),
        fo_y=mod.KV3._fo_ok(),
        ref_x=mod.KV3._ref_ok(),
        ref_y=mod.KV3._ref_ok(),
        exposure_us_x=200.0,
        exposure_us_y=200.0,
        frame_count_x=len(mod.KV3.HALVES),
        frame_count_y=len(mod.KV3.HALVES),
        half_widths_x=mod.KV3.HALVES,
        half_widths_y=mod.KV3.HALVES,
    )
    # G4 失败（未扣零级）时不得标通过，即使 V1–V8 本可通过
    res = mod.judge_capture(wx, wy, zero_leak_subtracted=False, **common)
    assert res["gate_order"] == mod.G1_TO_G6
    assert res["criteria_order"] == mod.V1_TO_V8
    assert res["gates"]["G4_zero_leak_subtracted"] is False
    assert res["criteria_judged"] is False
    assert res["verdict"] == mod.KV3.VERDICT_GATE_FAILED
    assert res["passed"] is False
    # G4 通过时进入 V1–V8 判定
    res_ok = mod.judge_capture(wx, wy, zero_leak_subtracted=True, **common)
    assert res_ok["gates"]["G4_zero_leak_subtracted"] is True
    assert res_ok["criteria_judged"] is True
    assert res_ok["gate_order"] == mod.G1_TO_G6


# --------------------------------------------------------------------------- #
# 6) 饱和=0 门与无额外 FFT/blaze
# --------------------------------------------------------------------------- #
def test_grab_sat_zero_rejects_saturated_or_exposure_changed() -> None:
    class Cam:
        def __init__(self, frames):
            self.frames = list(frames)
            self.exposure_ms = 0.25

        def reset_exposure_time(self, ms):
            self.exposure_ms = float(ms)
            return self.exposure_ms

        def get_numpy_image(self, n_sample=1, skip_first=False):
            return self.frames.pop(0)

    class Slam:
        def create_phase_from_array(self, phase, max_grayscale=None):
            return phase

        def display_data(self, gray, wait_time_s=0.0, memory_number=None):
            return None

    saturated = np.zeros((20, 20), dtype=np.float64)
    saturated[0, 0] = 4095.0
    cam = Cam([saturated, saturated, saturated, saturated])
    with pytest.raises(RuntimeError):
        mod.grab_sat_zero_frame(
            cam, Slam(), np.zeros((20, 20)), mod.ENC_SCALE, 0.25
        )
    assert cam.exposure_ms < 0.25  # retake 降了曝光 -> 被拒绝（G5 曝光一致）


# --------------------------------------------------------------------------- #
# 6b) 2026-12-16 曝光预调 + 扫描锁曝光附文件
# --------------------------------------------------------------------------- #
class _ExposureCam:
    def __init__(self, responses: list[list[np.ndarray]]) -> None:
        self._responses = responses
        self._phase_count = len(responses[0])
        self.reset_calls: list[float] = []
        self.get_calls = 0

    def reset_exposure_time(self, ms: float) -> float:
        self.reset_calls.append(float(ms))
        return float(ms)

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = False) -> np.ndarray:
        frame = self._responses[self.get_calls // self._phase_count][
            self.get_calls % self._phase_count
        ]
        self.get_calls += 1
        return frame.copy()


def _flat_exposure_frame(peak: float) -> np.ndarray:
    frame = np.zeros((20, 20), dtype=np.float64)
    frame[5, 5] = peak
    return frame


class _DisplaySLM:
    def create_phase_from_array(self, phase, max_grayscale=None):
        return phase

    def display_data(self, gray, wait_time_s=0.0, memory_number=None):
        return None


def test_tune_reference_exposure_selects_common_unsaturated_value() -> None:
    unsat = _flat_exposure_frame(2800.0)
    saturated = _flat_exposure_frame(4095.0)
    cam = _ExposureCam([[unsat, saturated, unsat], [unsat, unsat, unsat]])
    refs = [
        ("flat", np.zeros((3, 3))),
        ("x_first", np.zeros((3, 3))),
        ("y_first", np.zeros((3, 3))),
    ]
    exp_ms, frames, info = mod.tune_reference_exposure(cam, _DisplaySLM(), refs, 0.1)
    assert exp_ms == pytest.approx(0.1 * 2800.0 / 4095.0)
    assert cam.reset_calls == [0.1, pytest.approx(exp_ms)]
    assert cam.get_calls == 6
    assert len(frames) == 3
    assert all(v == 0 for v in info["saturated_px_final"].values())
    assert len(info["rounds"]) == 2
    assert info["reference_names"] == ["flat", "x_first", "y_first"]


def test_locked_scan_saturated_first_frame_hard_stops_without_retake() -> None:
    saturated = _flat_exposure_frame(4095.0)
    cam = _ExposureCam([[saturated], [saturated]])
    with pytest.raises(RuntimeError, match="禁止 retake/降曝光续采"):
        mod.grab_locked_exposure_frame(
            cam, _DisplaySLM(), np.zeros((3, 3)), mod.ENC_SCALE, 0.068
        )
    assert cam.get_calls == 1
    assert cam.reset_calls == []


def test_locked_scan_uses_single_read_and_does_not_set_exposure() -> None:
    cam = _ExposureCam([[_flat_exposure_frame(2800.0)], [_flat_exposure_frame(2800.0)]])
    frame = mod.grab_locked_exposure_frame(
        cam, _DisplaySLM(), np.zeros((3, 3)), mod.ENC_SCALE, 0.068
    )
    assert float(frame.max()) == 2800.0
    assert cam.get_calls == 1
    assert cam.reset_calls == []


def test_pre_tune_flag_is_offline_dry_runnable_and_documented(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbidden_deps() -> dict:
        raise AssertionError("显式附文件 dry-run 也不得调用设备依赖")

    monkeypatch.setattr(mod, "_device_deps", _forbidden_deps)
    args = mod.build_parser().parse_args(
        [
            "--dry-run",
            "--pre-tune-exposure",
            "--out",
            "data/capture/pupil_knife_v3_20261216_retry",
        ]
    )
    config = mod.build_frozen_config(args, preview=True)
    assert config["exposure"]["pre_tune_reference_frames"] is True
    assert config["exposure"]["scan_exposure_locked"] is True
    assert config["exposure"]["scan_retake_policy"] == (
        "forbidden_single_read_hard_stop_on_saturation"
    )
    assert "--pre-tune-exposure" in mod.build_next_device_command(args)
    assert config["criteria_order"] == {
        "first": mod.G1_TO_G6,
        "then": mod.V1_TO_V8,
        "gate_failed_verdict": mod.KV3.VERDICT_GATE_FAILED,
        "consistent_verdict": mod.KV3.VERDICT_CONSISTENT,
        "unconverged_verdict": mod.KV3.VERDICT_UNCONVERGED,
    }


def test_device_path_with_pre_tune_never_calls_retake_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _forbidden_retake(*args, **kwargs):
        raise AssertionError("附文件路径不得调用 _grab_with_retake/retake 收帧")

    monkeypatch.setattr(mod, "grab_sat_zero_frame", _forbidden_retake)
    rc, out, _events, _sleeps, captured, _lock, _frames = _run_fake_device(
        tmp_path, monkeypatch, pre_tune=True
    )
    assert rc == 0
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["exposure"]["mode"] == (
        "two_axes_same_exposure_pre_tuned_on_reference_frames_then_locked"
    )
    assert config["device_discipline"]["retake_helper"] is None
    assert config["device_discipline"]["scan_exposure_locked"] is True
    assert (out / "references" / "pretune_x_first.npy").is_file()
    assert (out / "references" / "pretune_y_first.npy").is_file()
    cam = captured["cam"]
    assert cam.reset_calls == [0.25, 0.25]  # 预调起点与锁定值；扫描期零次
    manifest = json.loads((out / "pupil_knife_manifest.json").read_text(encoding="utf-8"))
    assert manifest["exposure"]["scan_exposure_locked"] is True
    for axis in ("x", "y"):
        assert manifest["method"]["frame_count_" + axis] == 3
        assert manifest["method"]["retakes"][axis] == []


def test_no_new_fft_and_no_disk_blaze_call() -> None:
    src = mod.WRAPPER_PATH.read_text(encoding="utf-8")
    lowered = src.lower()
    assert "np.fft" not in lowered
    assert "numpy.fft" not in lowered
    assert "scipy.fft" not in lowered
    assert "build_disk_blaze" not in lowered
    assert "from scipy.fft" not in lowered


# --------------------------------------------------------------------------- #
# 7) --verify 输出（用假探针避免测试内跑子进程）
# --------------------------------------------------------------------------- #
def test_verify_writes_markdown_with_without_cli_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    md_out = tmp_path / "verify.md"
    monkeypatch.setattr(mod, "probe_v3_cli", lambda: [])
    args = mod.build_parser().parse_args(
        ["--verify", "--verify-out", str(md_out), "--dry-run-out", str(tmp_path / "x.json")]
    )
    rc = mod.run_verify(args)
    assert rc == 0
    text = md_out.read_text(encoding="utf-8")
    assert "离线核对" in text
    assert "SHA256" in text
    assert "hardcoded_r1_zero_leak" in text
    assert "device_release.json" in text
    assert "未占用任何设备" in text
