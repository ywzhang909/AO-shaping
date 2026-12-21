"""阶段 1 纯离线重放的定向测试（无设备、无 GPU 依赖）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "slm"))

from ao_shaping.tools.slm.transfer.capture import to_panel  # noqa: E402
from scripts.slm import pinn_sim2f_pupil_gate_offline_20261220 as mod  # noqa: E402
from target_phase_net_20261214 import export_plates  # noqa: E402


def test_gray_plate_roundtrip_within_quantization() -> None:
    rng = np.random.default_rng(0)
    phase = rng.uniform(0, 2 * np.pi, (1200, 1920))
    gray = export_plates.gray993(phase)
    panel = mod.gray_to_panel_phase(gray)
    err = np.abs(np.remainder(panel - phase + np.pi, 2 * np.pi) - np.pi)
    assert err.max() <= (2 * np.pi / export_plates.GRAY_FOR_2PI) + 1e-9


def test_panel_to_control_matches_export_tiling() -> None:
    rng = np.random.default_rng(1)
    ctrl = rng.uniform(0, 2 * np.pi, (240, 240))
    panel = to_panel(ctrl)
    recovered = mod.panel_to_control(panel)
    expected = np.zeros_like(ctrl)
    expected[:150] = ctrl[:150]
    np.testing.assert_allclose(recovered, expected, atol=0, rtol=0)


def test_sensitivity_cases_bounds() -> None:
    cases = mod.sensitivity_cases()
    assert len(cases) == 15
    radii = [c["radius_px"] for c in cases]
    assert min(radii) == pytest.approx(262 * 0.9)
    assert max(radii) == pytest.approx(262 * 1.1)
    centres = {tuple(c["centre_xy"]) for c in cases}
    assert (1050.0, 712.5) in centres
    assert (1040.0, 712.5) in centres
    assert (1050.0, 722.5) in centres


def test_self_ratio_exposure_invariant() -> None:
    rng = np.random.default_rng(2)
    img = np.abs(rng.normal(size=(32, 32)))
    target = np.zeros((32, 32), dtype=np.float32)
    target[10:20, 10:20] = 1
    a = mod.self_ratio(img, target)
    b = mod.self_ratio(img * 54.54545454545455, target)
    assert a["box_over_window"] == pytest.approx(b["box_over_window"], rel=1e-12)
    assert 0 < a["box_over_window"] < 1
    assert a["core_over_window"] <= a["box_over_window"]


def test_zero_fraction_localizes_disc() -> None:
    xy = np.stack(np.meshgrid(np.linspace(1250, 1300, 51), np.linspace(1138, 1188, 51)), -1)
    img = np.zeros((51, 51))
    mask = (xy[..., 0] - 1275) ** 2 + (xy[..., 1] - 1163) ** 2 <= 40 ** 2
    img[mask] = 1
    assert mod.zero_fraction(img, xy) == pytest.approx(1.0)


def test_frozen_xy_and_transfer_reference_are_verified() -> None:
    analysis = json.loads(mod.ANALYSIS_PATH.read_text(encoding="utf-8"))
    xy = mod.verify_frozen_xy(analysis)
    assert xy["sha256"] == analysis["provenance"]["camera_xy_sha256"]
    assert xy["shape"] == [401, 401, 2]
    reference = mod.transfer_reference(analysis)
    assert reference["source"] == "real_transfer_shaping_final_plates"
    for shape in ("cross", "star"):
        entry = reference["by_shape"][shape]
        assert entry["label"] == f"{shape}_transfer"
        assert entry["optimizer_source"].endswith("_run_transfer;60steps")
        assert entry["final_identical_bytes"] is True
        plan = json.loads(mod.TRANSFER_PLAN_PATH.read_text(encoding="utf-8"))
        assert entry["gray_sha256"] == plan["plates"][entry["label"]]["gray_sha256"]
        assert entry["n_frames"] == 5
        # 每形状中位数与跨形状汇总量级一致，且不把几何对照当作 transfer。
        assert 0 < entry["measured_medians"]["ee_roi"] < 1e-3
        assert entry["measured_medians"]["core_cv"] < 0.01
        assert entry["measured_medians"]["target_pearson"] < 0


def test_frozen_metrics_reproduce_1214_capture() -> None:
    analysis = json.loads(mod.ANALYSIS_PATH.read_text(encoding="utf-8"))
    frozen = analysis["frozen_denominators"]
    xy = np.load(mod.XY_PATH, allow_pickle=False)
    records = {r["label"]: r for r in analysis["records"]}
    for shape, label in (("cross", "cross_net_tto_000"), ("star", "star_net_tto_000")):
        target = np.load(mod.TARGETS_DIR / f"target_{shape}.npy", allow_pickle=False)
        frame = np.load(mod.BASE / "formal_capture" / f"{label}.npy", allow_pickle=False)
        win = mod.legacy._sample_window(frame.astype(np.float64), xy)
        got = mod.frozen_metrics(win, target, frozen=frozen, shape=shape)
        want = records[label]["metrics"]
        assert got["ee_roi"] == pytest.approx(want["ee_roi"], rel=1e-8, abs=1e-12)
        assert got["core_cv"] == pytest.approx(want["cv"], rel=1e-8, abs=1e-12)
        assert got["target_pearson"] == pytest.approx(want["target_pearson"], rel=1e-8, abs=1e-12)
