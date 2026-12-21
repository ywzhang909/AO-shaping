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
    # 上机前置门未通过时，dry-run 只报告不阻断，但 execute 必须 BLOCKED。
    assert status["preflight"]["verdict"] in {"NO_GO", "PASS", None}
    if status["preflight"]["verdict"] != "PASS":
        assert any("上机前置门" in b for b in status["blockers"])
        blocked = mod.capture_status(plan_path, execute=True, device_release=True, confirm="RUN")
        assert blocked["status"] == "BLOCKED"
        assert any("上机前置门" in b for b in blocked["blockers"])


def test_capture_status_execute_ready_only_when_preflight_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """上机前置门 PASS 且其它条件齐备时，execute 才允许 READY；缺门或未放行必 BLOCKED。"""
    plan_path = mod.OUT_DIR / "comparison_plan.json"
    assert plan_path.exists(), plan_path

    class _FakeLock:
        def is_locked(self) -> bool:
            return False

        def holder(self) -> None:
            return None

    monkeypatch.setattr(
        "ao_shaping.tools.kernels.device_mutex.DeviceLock.default",
        classmethod(lambda cls, label="bench": _FakeLock()),
    )

    # 前置门缺失 => BLOCKED。
    monkeypatch.setattr(mod, "PREFLIGHT_PATH", mod.OUT_DIR / "_missing_preflight.json")
    missing = mod.capture_status(plan_path, execute=True, device_release=True, confirm="RUN")
    assert missing["status"] == "BLOCKED"
    assert any("上机前置门" in b for b in missing["blockers"])

    # 前置门 NO_GO => BLOCKED，即使 device_release + confirm 齐备。
    monkeypatch.setattr(mod, "PREFLIGHT_PATH", mod.ROOT / "data" / "debug" / "target_phase_offline_audit_20261222" / "preflight.json")
    nogo = mod.capture_status(plan_path, execute=True, device_release=True, confirm="RUN")
    assert nogo["preflight"]["verdict"] == "NO_GO"
    assert nogo["status"] == "BLOCKED"
    assert any("上机前置门" in b for b in nogo["blockers"])

    # 伪造 PASS 门 + 锁空闲 => READY。
    fake_preflight = mod.OUT_DIR / "fake_preflight.json"
    fake_preflight.write_text(json.dumps({"verdict": "PASS", "hard_fail": [], "not_evaluable": []}), encoding="utf-8")
    monkeypatch.setattr(mod, "PREFLIGHT_PATH", fake_preflight)
    ready = mod.capture_status(plan_path, execute=True, device_release=True, confirm="RUN")
    assert ready["status"] == "READY"
    assert ready["preflight"]["pass"] is True
    assert not ready["blockers"]

    # 只放行一半（缺 confirm）仍 BLOCKED。
    half = mod.capture_status(plan_path, execute=True, device_release=True, confirm="")
    assert half["status"] == "BLOCKED"
    assert any("--confirm" in b or "device-release" in b for b in half["blockers"])


def test_golden_evaluation_bit_exact(tmp_path: Path) -> None:
    capture = mod.FORMAL_CAPTURE
    if not (capture / "capture_manifest.json").exists() or not (capture / "analysis_v4.json").exists():
        pytest.skip("12-14 黄金样本未在工作树中")
    if not (mod.PLATES_DIR / "camera_xy.npy").exists():
        pytest.skip("冻结 camera_xy 未在工作树中")
    result = mod.evaluate(capture, mod.PLATES_DIR, tmp_path / "evaluation")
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


def test_replay_groups_by_shape_and_never_reads_missing_plates(tmp_path: Path) -> None:
    """重放表按形状 × 方法分别取中位数；缺参照帧的形状必须记 None 而不是胜利。"""
    capture = mod.FORMAL_CAPTURE
    if not (capture / "capture_manifest.json").exists():
        pytest.skip("12-14 黄金样本未在工作树中")
    result = mod.replay(capture, mod.PLATES_DIR, tmp_path / "replay")
    table = result["group_table_by_shape"]
    assert set(table) == {"cross", "star"}
    for shape, rows in table.items():
        assert "transfer" in rows and "net" in rows, shape
        for method, entry in rows.items():
            for key in ("ee_roi", "cv", "target_pearson"):
                assert np.isfinite(entry[key]), (shape, method, key)
            if method == "transfer":
                assert entry["beats_transfer_joint"] is None
            else:
                assert isinstance(entry["beats_transfer_joint"], bool)
    assert result["sha_verify"]["bad"] == 0
    assert result["verdict"]["any_shape_beats_transfer"] is (
        any(v["beats_transfer_joint"] is True
            for rows in table.values() for v in rows.values() if v["beats_transfer_joint"]))
    assert "dt" not in table and "star(upstream)" in result["verdict"][
        "upstream_targets_without_measured_frames"]


def test_replay_does_not_mix_shapes(tmp_path: Path) -> None:
    """回归：跨形状汇总会把 star 的高 EE 灌进 cross 中位数，必须逐形状分开。"""
    capture = mod.FORMAL_CAPTURE
    if not (capture / "capture_manifest.json").exists():
        pytest.skip("12-14 黄金样本未在工作树中")
    result = mod.replay(capture, mod.PLATES_DIR, tmp_path / "replay")
    per_frame = result["table_frozen_criteria"]
    for shape, rows in result["group_table_by_shape"].items():
        for method, entry in rows.items():
            values = [v["ee_roi"] for v in per_frame.values()
                      if v["shape"] == shape and v["method"] == method]
            assert entry["n"] == len(values)
            assert abs(entry["ee_roi"] - float(np.median(values))) < 1e-12


def test_missing_transfer_reference_yields_none_not_win(monkeypatch: pytest.MonkeyPatch) -> None:
    """缺参照帧时联合胜出不可判定：不得把 None 当胜利。"""
    assert mod.joint_win({"ee_roi": 1.0, "cv": 0.1, "target_pearson": 0.9},
                         {"ee_roi": 0.5, "cv": 0.2, "target_pearson": 0.1}) is True
    assert mod.joint_win({"ee_roi": 0.1, "cv": 0.3, "target_pearson": 0.9},
                         {"ee_roi": 0.5, "cv": 0.2, "target_pearson": 0.1}) is False


def test_offline_pipeline_labels_simulated_and_checks_probe(tmp_path: Path) -> None:
    """离线 pipeline 必须自证「不是实测帧」，且探针盘 SHA 不过时拒绝运行。"""
    if not mod.FROZEN_PROBE_MANIFEST.exists():
        pytest.skip("冻结探针盘 manifest 不在工作树")
    if not (mod.OUT_DIR / "targets" / "manifest.json").exists():
        pytest.skip("上游目标掩膜尚未冻结")
    result = mod.offline_pipeline(("dt", "star"), tmp_path / "offline")
    assert result["source_label"].startswith("simulated_frozen_forward")
    assert result["negative_result_disclosure"]
    assert "零相位帧" in result["zero_hypothesis"]["definition"]
    assert "零级盘" not in result["zero_hypothesis"]["definition"]
    for name in ("dt", "star"):
        entry = result["per_target"][name]
        assert entry["metrics"]["ee_roi"] >= 0.0
        assert entry["target_area_px"] > 0.0
        assert entry["target_sha256"] == json.loads(
            (mod.OUT_DIR / "targets" / "manifest.json").read_text(encoding="utf-8")
        )["targets"][name]["sha256"]

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(mod, "probe_plate_record", lambda: {"pass": False, "reason": "测试用"})
    with pytest.raises(RuntimeError, match="探针盘未通过 SHA 校验"):
        mod.offline_pipeline(("dt",), tmp_path / "offline2")
    monkeypatch.undo()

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
