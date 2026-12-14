"""``target_phase_net_20261214.export_plates`` 的契约测试（离线、无设备）。

钉住的是导出成立所依赖的东西：

* ``gray993`` 编码（mod 2π → 993）与 transfer 参考盘逐字节/逐元素一致；
* ``to_panel`` 面板展开（控制网格平铺 1200×1920）与输入块一致，且拒绝不可平铺的网格；
* 文件记录含 sha256 / shape / dtype 且**不内嵌 bytes**；
* 探针盘确定性、拒绝覆盖、``--export-probe-only`` 不需检查点；
* 观测加载：全帧 CCD 按相机窗重采样 / 192 窗口直通 / 未知形状拒绝；
* nuisance JSON 往返、目标覆盖重采样到相机窗；
* 一次极小步数的端到端合成导出（标记 ``slow``）。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "slm"))

from target_phase_net_20261214 import core
from target_phase_net_20261214 import export_plates as ep

REFERENCE = REPO / "data" / "debug" / "target_phase_tool_20261211" / "phases"
_HAS_FORWARD = any(
    (REPO / "data" / "slm_models").glob("*/latest/frozen_parameters.json")
)


# --------------------------------------------------------------------------- 编码 / 面板
def test_gray993_wraps_and_ranges() -> None:
    phase = np.array([0.0, np.pi, 2 * np.pi, -np.pi, 4 * np.pi + 0.3])
    gray = ep.gray993(phase)
    assert gray.dtype == np.uint16
    assert gray.min() >= 0 and gray.max() <= 993
    assert gray[0] == 0 and gray[2] == 0  # 2π 折叠回 0
    assert np.array_equal(ep.gray993(phase), ep.gray993(phase + 2 * np.pi))  # 周期性
    sweep = ep.gray993(np.linspace(0.0, 2 * np.pi, 2001))
    assert sweep.min() == 0 and sweep.max() == 993
    assert np.all(np.diff(sweep[:-1].astype(int)) >= 0)  # [0,2π) 内单调


@pytest.mark.skipif(
    not (REFERENCE / "cross_transfer_grid.npy").is_file(),
    reason="transfer 参考盘不在本环境",
)
def test_gray993_and_panel_match_transfer_reference() -> None:
    for name in ("cross", "star"):
        grid = np.load(REFERENCE / f"{name}_transfer_grid.npy")
        rad = np.load(REFERENCE / f"{name}_transfer_phase_rad.npy")
        gray = np.load(REFERENCE / f"{name}_transfer_gray993.npy")
        assert np.array_equal(ep.panel_phase(grid), rad)  # 面板展开逐元素一致
        assert np.array_equal(ep.gray993(rad), gray)  # 灰度编码逐元素一致


def test_panel_grid_ok() -> None:
    assert ep.panel_grid_ok(240) and ep.panel_grid_ok(384)
    assert ep.panel_grid_ok(128) and ep.panel_grid_ok(192)
    assert not ep.panel_grid_ok(256) and not ep.panel_grid_ok(100)
    assert not ep.panel_grid_ok(0)


def test_panel_phase_tiles_and_validates() -> None:
    grid = np.arange(240 * 240, dtype=np.float64).reshape(240, 240) % 7
    panel = ep.panel_phase(grid)
    assert panel.shape == (1200, 1920) and panel.dtype == np.float64
    assert np.array_equal(panel[:8, :8], np.full((8, 8), grid[0, 0]))
    assert np.array_equal(panel[:8, 8:16], np.full((8, 8), grid[0, 1]))
    with pytest.raises(ValueError):
        ep.panel_phase(np.zeros((240, 241)))
    with pytest.raises(ValueError):
        ep.panel_phase(np.zeros((10, 10)))


def test_file_record_has_sha_shape_dtype_and_no_bytes(tmp_path: Path) -> None:
    path = tmp_path / "a.npy"
    np.save(path, np.zeros((2, 3), dtype=np.uint16))
    rec = ep.file_record(path)
    assert rec["shape"] == [2, 3] and rec["dtype"] == "uint16"
    assert rec["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "bytes" not in rec


# --------------------------------------------------------------------------- 探针盘
def test_export_probe_is_deterministic_and_refuses_overwrite(tmp_path: Path) -> None:
    dest = tmp_path / "probe_plate"
    manifest = ep.export_probe(dest, grid=240)
    model = np.load(dest / "model_phase.npy")
    phase = np.load(dest / "phase_rad.npy")
    gray = np.load(dest / "gray993.npy")
    assert model.shape == (240, 240) and model.dtype == np.float64
    assert phase.shape == (1200, 1920) and phase.dtype == np.float64
    assert gray.shape == (1200, 1920) and gray.dtype == np.uint16
    assert np.array_equal(phase, ep.panel_phase(model))
    assert np.array_equal(gray, ep.gray993(phase))
    assert np.array_equal(model, core.probe_phase(240, device="cpu").numpy())
    assert set(manifest) == {"files", "meta", "per_shape"}
    assert set(manifest["files"]) == {"model_phase.npy", "phase_rad.npy", "gray993.npy"}
    assert manifest["meta"]["kind"] == "probe_plate" and manifest["meta"]["grid"] == 240

    other = tmp_path / "probe2"
    ep.export_probe(other, grid=240)
    assert (dest / "model_phase.npy").read_bytes() == (
        other / "model_phase.npy"
    ).read_bytes()

    with pytest.raises(FileExistsError):
        ep.export_probe(dest, grid=240)
    ep.export_probe(dest, grid=240, force=True)  # --force 允许覆盖


def test_probe_only_cli_needs_no_checkpoint(tmp_path: Path) -> None:
    assert ep.main(["--export-probe-only", "--out-dir", str(tmp_path / "p")]) == 0
    assert (tmp_path / "p" / "gray993.npy").is_file()
    assert (tmp_path / "p" / "manifest.json").is_file()


# --------------------------------------------------------------------------- 观测
def test_load_observation_full_ccd_sampled(tmp_path: Path) -> None:
    yy, xx = np.ogrid[:1944, :2592]
    cx, cy = core.TARGET_CENTRE
    ccd = 1000.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 5.0**2))
    path = tmp_path / "obs.npz"
    np.savez(path, frame=ccd.astype(np.uint16), exposure_ms=np.float64(0.034))
    obs = ep.load_observation(
        path,
        grid=240,
        camera_grid=192,
        centre=core.TARGET_CENTRE,
        span=800.0,
        default_exposure=0.034,
    )
    assert obs.frame.shape == (192, 192) and np.isfinite(obs.frame).all()
    assert obs.exposure_ms == pytest.approx(0.034)
    assert obs.source["sampling"] == "full_ccd_sampled"
    assert obs.probe.shape == (240, 240)
    py, px = np.unravel_index(int(np.argmax(obs.frame)), obs.frame.shape)
    assert abs(px - 95.5) < 6 and abs(py - 95.5) < 6


def test_load_observation_window_passthrough(tmp_path: Path) -> None:
    frame = np.random.default_rng(0).uniform(0, 100, (192, 192))
    path = tmp_path / "w.npy"
    np.save(path, frame)
    obs = ep.load_observation(
        path,
        grid=240,
        camera_grid=192,
        centre=core.TARGET_CENTRE,
        span=800.0,
        default_exposure=0.034,
    )
    assert np.array_equal(obs.frame, frame.astype(np.float64))
    assert obs.source["sampling"] == "identity_window"


def test_load_observation_rejects_unknown_shape(tmp_path: Path) -> None:
    path = tmp_path / "bad.npy"
    np.save(path, np.zeros((50, 50)))
    with pytest.raises(ValueError):
        ep.load_observation(
            path,
            grid=240,
            camera_grid=192,
            centre=core.TARGET_CENTRE,
            span=800.0,
            default_exposure=0.034,
        )


# --------------------------------------------------------------------------- nuisance / target
def test_nuisance_json_roundtrip(tmp_path: Path) -> None:
    nu = core.Nuisance(
        exposure_ms=0.034,
        relative_gain=2.0,
        pedestal=3.0,
        zero_amp=100.0,
        zero_xy_offset=(1.5, -2.5),
        zero_sigma_samples=1.0,
        psf_sigma_samples=0.5,
        defocus_rad=0.3,
    )
    path = tmp_path / "n.json"
    path.write_text(json.dumps({"nuisance": ep.nuisance_record(nu)}), encoding="utf-8")
    back, raw = ep.load_nuisance_json(path)
    assert back == nu
    assert raw["nuisance"]["zero_xy_offset"] == [1.5, -2.5]


def test_target_override_resamples_to_camera_grid(tmp_path: Path) -> None:
    a = np.zeros((401, 401))
    a[150:250, 150:250] = 1.0
    p401 = tmp_path / "t401.npy"
    np.save(p401, a)
    out = ep.load_target_override(
        p401, camera_grid=192, centre=core.TARGET_CENTRE, span=800.0
    )
    assert out.shape == (192, 192) and out.max() > 0
    b = np.ones((192, 192))
    p192 = tmp_path / "t192.npy"
    np.save(p192, b)
    assert np.array_equal(
        ep.load_target_override(
            p192, camera_grid=192, centre=core.TARGET_CENTRE, span=800.0
        ),
        b,
    )


# --------------------------------------------------------------------------- 端到端（慢）
def _tiny_checkpoint(tmp_path: Path) -> Path:
    import torch
    from target_phase_net_20261214.model import PhaseGenerator

    generator = PhaseGenerator(grid=240, features=(4, 8))
    blob = {
        "grid": 240,
        "features": [4, 8],
        "camera_grid": 192,
        "exposure_ms": 0.034,
        "steps": 1,
        "saved_step": 1,
        "seed": 0,
        "lr": 0.0,
        "carrier": True,
        "train_shapes": ["square"],
        "holdout_shapes": ["cross"],
        "state_dict": generator.state_dict(),
    }
    path = tmp_path / "generator.pt"
    torch.save(blob, path)
    return path


@pytest.mark.slow
@pytest.mark.skipif(not _HAS_FORWARD, reason="冻结物理前向检查点不在本环境")
def test_full_export_synthetic_end_to_end(tmp_path: Path) -> None:
    checkpoint = _tiny_checkpoint(tmp_path)
    out = tmp_path / "run"
    rc = ep.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--synthetic",
            "--shapes",
            "cross",
            "--tto-steps",
            "1",
            "--calib-steps",
            "1",
            "--device",
            "cpu",
            "--out-dir",
            str(out),
        ]
    )
    assert rc == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["meta"]["mode"] == "synthetic_selfcheck"
    assert manifest["meta"]["observation"]["sampling"] == "synthetic"
    assert "cross" in manifest["per_shape"]
    for key, rec in manifest["files"].items():
        path = out / key
        assert path.is_file(), f"manifest file key does not resolve: {key}"
        if path.suffix == ".npy":
            assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"]
    for method in ("net", "net_tto"):
        for kind, shape in (
            ("model_phase", (240, 240)),
            ("phase_rad", (1200, 1920)),
            ("gray993", (1200, 1920)),
        ):
            rec = manifest["per_shape"]["cross"][method][kind]
            assert tuple(rec["shape"]) == shape
            assert "sha256" in rec and "bytes" not in rec
    phase = np.load(out / "cross" / "net_phase_rad.npy")
    gray = np.load(out / "cross" / "net_gray993.npy")
    assert np.array_equal(gray, ep.gray993(phase))
    net = np.load(out / "cross" / "net_model_phase.npy")
    net_tto = np.load(out / "cross" / "net_tto_model_phase.npy")
    assert not np.array_equal(net, net_tto)  # TTO 确实移动了相位
