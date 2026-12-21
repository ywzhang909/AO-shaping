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
    assert status["probe_plate"]["pass"] == mod.probe_plate_record()["pass"]
    if not status["probe_plate"]["pass"]:
        assert any("探针盘" in b for b in status["blockers"])
    assert status["lock_held"] is False or any("设备锁" in b for b in status["blockers"])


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


def test_probe_plate_is_located_and_sha_verified() -> None:
    rec = mod.probe_plate_record()
    if not mod.FROZEN_PROBE_MANIFEST.exists():
        pytest.skip("冻结探针盘 manifest 不在工作树")
    assert rec["pass"], rec["reason"]
    assert set(rec["files"]) == {"model_phase.npy", "phase_rad.npy", "gray993.npy"}
    for entry in rec["files"].values():
        assert entry["exists"] and entry["sha256"] == entry["expected_sha256"]


def test_probe_manifest_points_to_existing_debug_dir() -> None:
    """探针清单必须落在真实存在的 debug 目录上，旧 network_plates_v4 路径仅为登记。"""
    assert mod.FROZEN_PROBE_MANIFEST.exists(), mod.FROZEN_PROBE_MANIFEST
    assert mod.FROZEN_PROBE_MANIFEST.parent == mod.PROBE_PLATE_DIR
    assert mod.LEGACY_PROBE_MANIFEST != mod.FROZEN_PROBE_MANIFEST
    rec = mod.probe_plate_record()
    assert rec["manifest"] == str(mod.FROZEN_PROBE_MANIFEST)


def test_probe_plate_record_flags_hash_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"files": {"gray993.npy": {"sha256": "0" * 64}}}), encoding="utf-8")
    plate = tmp_path / "plate"
    plate.mkdir()
    np.save(plate / "gray993.npy", np.zeros((4, 4), dtype=np.uint16))
    monkeypatch.setattr(mod, "FROZEN_PROBE_MANIFEST", manifest)
    monkeypatch.setattr(mod, "PROBE_PLATE_DIR", plate)
    rec = mod.probe_plate_record()
    assert rec["pass"] is False
    assert "SHA 不符" in rec["reason"]


def _synthetic_field(kind: str, size: int = 400) -> np.ndarray:
    """合成上游目标场：软边方框里嵌字形（DT 为 D 与 L，星形为五角星）。"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    yy = np.flipud(yy)  # 图流行序
    cy, cx = size / 2.0, size / 2.0
    box = (np.abs(xx - cx) < size * 0.35) & (np.abs(yy - cy) < size * 0.22)
    flat = 0.55
    if kind == "dt":
        ring = (xx - cx + 55) ** 2 + (yy - cy) ** 2
        d = (ring < 60 ** 2) & (ring > 30 ** 2)
        bar = (np.abs(xx - cx + 55) > 45) & (yy < cy) & (yy > cy - 9) & (np.abs(xx - cx + 55) < 60)
        l_vert = (np.abs(xx - cx - 40) < 8) & (yy > cy - 60) & (yy < cy + 60)
        l_horiz = (np.abs(yy - cy - 60) < 8) & (xx > cx + 30) & (xx < cx + 62)
        glyph = d | bar | l_vert | l_horiz
    else:
        ang = np.arctan2(yy - cy, xx - cx)
        rad = np.hypot(yy - cy, xx - cx)
        glyph = rad < size * 0.22 * (0.55 + 0.45 * np.cos(5 * (ang + np.pi / 2)))
    return np.where(glyph, 1.0, np.where(box, flat, 0.0)).astype(np.float32)


def test_map_target_to_ccd_geometry_contract() -> None:
    mask, info = mod.map_target_to_ccd(_synthetic_field("dt"))
    ccd_h, ccd_w = mod.FROZEN_GEOMETRY["ccd_shape_hw"]
    assert mask.shape == (ccd_h, ccd_w) and mask.dtype == np.float32
    assert set(np.unique(mask)) <= {0.0, 1.0}
    assert info["soft_edge_pixels"] == 0
    assert info["maps_into_frozen_side"]
    assert max(info["mapped_size"]) == mod.FROZEN_GEOMETRY["target_side_px"]
    assert abs(info["box_centre_offset_px"][0]) <= 1.0
    assert abs(info["box_centre_offset_px"][1]) <= 1.0
    box = info["mapped_bbox_in_ccd"]
    assert 0 <= box["x0"] <= box["x1"] < ccd_w
    assert 0 <= box["y0"] <= box["y1"] < ccd_h
    assert box["x1"] - box["x0"] + 1 == info["mapped_size"][1]
    assert box["y1"] - box["y0"] + 1 == info["mapped_size"][0]


def test_map_target_to_ccd_is_deterministic_and_aspect_preserving() -> None:
    field = _synthetic_field("star")
    first, info = mod.map_target_to_ccd(field)
    second, _ = mod.map_target_to_ccd(field)
    assert np.array_equal(first, second)
    h, w = info["source_size"]
    assert abs(info["mapped_size"][1] / info["mapped_size"][0] - w / h) < 0.02


def test_freeze_targets_records_sha_and_roundtrips(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "up"
    fake.mkdir()
    specs: dict[str, dict[str, str]] = {}
    for name in ("dt", "star"):
        npz = fake / f"{name}_pretrained.npz"
        np.savez(npz, target=_synthetic_field(name))
        specs[name] = {"npz": str(npz), "npz_sha256": _sha(npz)}
    monkeypatch.setattr(mod, "TARGET_SPECS", specs)

    manifest = mod.freeze_targets(["dt", "star"], tmp_path / "out")
    assert manifest["schema"] == "pinn-onsite-targets/v1"
    for name in ("dt", "star"):
        entry = manifest["targets"][name]
        path = tmp_path / "out" / "targets" / entry["file"]
        assert _sha(path) == entry["sha256"]
        loaded = np.load(path, allow_pickle=False)
        assert loaded.shape == tuple(entry["shape"]) and loaded.dtype == np.float32
        assert entry["npz_sha256"] == specs[name]["npz_sha256"]
    assert manifest["cross_target_check"]["overlap_px"] > 0
    written = json.loads((tmp_path / "out" / "targets" / "manifest.json").read_text(encoding="utf-8"))
    assert written["targets"]["dt"]["sha256"] == manifest["targets"]["dt"]["sha256"]


def test_frozen_target_masks_on_disk_match_manifest() -> None:
    manifest_path = mod.OUT_DIR / "targets" / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("上游目标掩膜尚未冻结")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, entry in manifest["targets"].items():
        path = mod.OUT_DIR / "targets" / entry["file"]
        assert _sha(path) == entry["sha256"], name
        mask = np.load(path, allow_pickle=False)
        assert mask.shape == (1944, 2592) and mask.dtype == np.float32
        assert int(mask.sum()) == entry["area_px"]
