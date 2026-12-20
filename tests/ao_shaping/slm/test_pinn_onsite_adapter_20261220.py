"""PINN 实机适配样板的离线定向测试（无设备、无 GPU 依赖）。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "slm"))

from scripts.slm import pinn_onsite_adapter_20261220 as mod  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_zoom_to_grid_shape_dtype_finite() -> None:
    rng = np.random.default_rng(0)
    phi = rng.uniform(-100.0, 100.0, (100, 100)).astype(np.float32)
    out = mod.zoom_to_grid(phi, grid=24)
    assert out.shape == (24, 24)
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_encode_decode_roundtrip_within_quantization() -> None:
    rng = np.random.default_rng(1)
    grid = rng.uniform(0.0, 2 * np.pi, (mod.GRID, mod.GRID))
    panel, gray = mod.encode_plate(grid)
    assert panel.shape == mod.PANEL_SHAPE and panel.dtype == np.float64
    assert gray.shape == mod.PANEL_SHAPE and gray.dtype == np.uint16
    decoded = mod.panel_to_control(gray.astype(np.float64) * (2 * np.pi / mod.GRAY_FOR_2PI))
    # 面板仅 1200 行，to_panel 按 1920/240=8 平铺后裁到 1200 行，只有前 150 个控制行在盘上。
    rows = 1200 // (1920 // mod.GRID)
    assert mod.wrap_error(decoded[:rows], grid[:rows]) <= (2 * np.pi / mod.GRAY_FOR_2PI) + 1e-9


def test_generate_check_capture_dry_run_with_fake_upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_up = tmp_path / "upstream"
    fake_up.mkdir()
    specs: dict[str, dict[str, str]] = {}
    for target, seed in (("dt", 2), ("star", 3)):
        rng = np.random.default_rng(seed)
        phi = rng.uniform(-100.0, 100.0, (1000, 1000)).astype(np.float32)
        npz = fake_up / f"{target}_pretrained.npz"
        np.savez(npz, phi=phi)
        specs[target] = {
            "npz": str(npz),
            "npz_sha256": _sha(npz),
            "weights_sha256": f"w-{target}",
            "upstream_image": f"images/{target}.png",
        }
    summary = {"results": {t: {"pretrained": {"weights_sha256": s["weights_sha256"]}}
                           for t, s in specs.items()}}
    (fake_up / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(mod, "UPSTREAM_DIR", fake_up)
    monkeypatch.setattr(mod, "TARGET_SPECS", specs)

    out = tmp_path / "out"
    manifest = mod.generate(["dt", "star"], out)
    plan_path = Path(manifest["plan_path"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert len(plan["plates"]) == 6
    assert not any(name in plan["plates"] for name in mod.EXCLUDED_PLATES)
    assert "上游 DT" in plan["target_mapping"]["dt_pinn"]
    assert plan["device_release"] is False

    result = mod.check(plan_path, out)
    assert result["pass"] is True
    for target in ("dt", "star"):
        entry = result["plates"][f"{target}_pinn"]
        assert entry["decode_roundtrip_max_error_rad"] <= (2 * np.pi / mod.GRAY_FOR_2PI) + 1e-9

    status = mod.capture_status(plan_path, execute=False, device_release=False, confirm="")
    assert status["status"] == "DRY_RUN"
    assert any("probe" in b for b in status["blockers"])


def test_golden_evaluation_bit_exact(tmp_path: Path) -> None:
    capture = mod.FORMAL_CAPTURE
    if not (capture / "capture_manifest.json").exists() or not (capture / "analysis_v4.json").exists():
        pytest.skip("12-14 黄金样本未在工作树中")
    if not (mod.DUMP_PLATES / "camera_xy.npy").exists():
        pytest.skip("dump camera_xy 未在工作树中")
    result = mod.evaluate(capture, mod.DUMP_PLATES, tmp_path / "evaluation")
    assert result["gold_check"]["status"] == "PASS", result["gold_check"]["diffs"]
    assert result["sha_verify"] == {"count": 30, "bad": 0}
    assert result["group_medians"]["transfer"]["ee_roi"] < result["group_medians"]["net"]["ee_roi"]
