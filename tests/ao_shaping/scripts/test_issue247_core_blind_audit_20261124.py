"""Issue #247 core_exclude 盲区补审的纯离线验证；只用合成帧，不连接硬件。"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

SCRIPT = importlib.import_module(
    "scripts.slm.issue247_core_blind_audit_20261124"
)

CENTER = (48.0, 48.0)
CORE_EXCLUDE = 41.0
LOBE_RADIUS_PX = 38.0
SPURIOUS_RADIUS_PX = 23.0
TRUE_AMPLITUDES = [188.0, 400.0, 700.0, 967.0]
SPURIOUS_AMPLITUDES = [22.0, 23.0, 24.0, 25.0]
FLAT_IDS = ("flat_pre__r1", "flat_mid__r1", "flat_post__r1")


def _synth_frame(
    rng: np.random.Generator,
    *,
    zero_amplitude: float = 2000.0,
    lobe_amplitude: float | None = None,
    spurious_amplitude: float | None = None,
) -> np.ndarray:
    """96x96 合成帧：零级在 (48,48)，可选 38 px 真峰与 23 px 伪峰。"""
    y, x = np.mgrid[:96, :96]
    image = 15.0 + zero_amplitude * np.exp(
        -(((y - CENTER[0]) ** 2 + (x - CENTER[1]) ** 2) / (2 * 3.0**2))
    )
    if lobe_amplitude is not None:
        image = image + lobe_amplitude * np.exp(
            -(
                ((y - CENTER[0]) ** 2 + (x - (CENTER[1] + LOBE_RADIUS_PX)) ** 2)
                / (2 * 2.0**2)
            )
        )
    if spurious_amplitude is not None:
        image = image + spurious_amplitude * np.exp(
            -(
                (
                    (y - CENTER[0]) ** 2
                    + (x - (CENTER[1] + SPURIOUS_RADIUS_PX)) ** 2
                )
                / (2 * 2.0**2)
            )
        )
    image = image + rng.normal(0.0, 1.0, size=image.shape)
    return image.astype(np.float32)


def _pattern_entry(pattern_id: str, *, p192: bool) -> dict[str, Any]:
    return {
        "id": pattern_id,
        "kind": "flat" if pattern_id.startswith("flat_") else "grating",
        "frames": 4,
        "role": "held_out" if p192 else "fit",
        "period_px": 192 if p192 else 128,
        "axis": 1,
        "predicted_lobe_radius_px": 20.5 if p192 else None,
    }


def _make_capture(
    root: Path,
    *,
    with_true_peak: bool = True,
    p192: bool = True,
    drop_frame: bool = False,
) -> Path:
    capture_dir = root / "capture"
    frames_dir = capture_dir / "frames"
    frames_dir.mkdir(parents=True)
    rng = np.random.default_rng(20261124)

    probe_id = "grating_x_p192__r1" if p192 else "grating_x_p128__r1"
    pattern_ids = [*FLAT_IDS, probe_id]
    plan = {
        "schema": "synthetic",
        "frames_per_pattern": 4,
        "saturation_fraction": 0.9,
        "patterns": [
            _pattern_entry(pid, p192=(pid == probe_id and p192))
            for pid in pattern_ids
        ],
    }
    (capture_dir / "plan.json").write_text(
        json.dumps(plan), encoding="utf-8", newline="\n"
    )
    (capture_dir / "summary.json").write_text("{}", encoding="utf-8")

    for pid in pattern_ids:
        is_probe = pid == probe_id
        n_frames = 3 if (is_probe and drop_frame) else 4
        for index in range(n_frames):
            if is_probe and p192:
                frame = _synth_frame(
                    rng,
                    lobe_amplitude=(TRUE_AMPLITUDES[index] if with_true_peak else None),
                    spurious_amplitude=SPURIOUS_AMPLITUDES[index],
                )
            else:
                frame = _synth_frame(rng)
            np.save(frames_dir / f"{index:04d}_{pid}.npy", frame)
    return capture_dir


def _stub_analyze(monkeypatch: pytest.MonkeyPatch) -> None:
    analyzer = SCRIPT._analyzer()

    def analyze(capture: Any, thresholds: dict[str, float]) -> dict[str, Any]:
        patterns: dict[str, Any] = {}
        for spec in capture.catalog:
            is_p192 = "_p192" in spec.pattern_id
            patterns[spec.pattern_id] = {
                "zero_order": {"row": CENTER[0], "col": CENTER[1]},
                "core_exclude_px": CORE_EXCLUDE if is_p192 else 15.0,
                "lobe_radius_px": 20.5,
                "background_counts": 15.0,
                # 冻结选中峰 = 近背景伪峰（23 px / ~24 counts）。
                "peaks": (
                    [{"dr": 0.0, "dc": SPURIOUS_RADIUS_PX, "dist": SPURIOUS_RADIUS_PX, "peak": 24.0}]
                    if is_p192
                    else []
                ),
            }
        return {
            "verdict": "not_assessable",
            "flat_reference": {"sigma_est_px": 20.5},
            "patterns": patterns,
        }

    monkeypatch.setattr(analyzer, "analyze", analyze)


def _tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_band_audit_detects_true_peak_inside_core_exclude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture_dir = _make_capture(tmp_path, with_true_peak=True)
    _stub_analyze(monkeypatch)

    payload = SCRIPT.audit_capture(capture_dir)

    assert payload["frozen_main_verdict"] == "not_assessable"
    supp = payload["supplemental_audit"]
    overall = supp["overall_counts"]
    assert overall["n_p192_patterns"] == 1
    assert overall["n_frames"] == 4
    assert overall["n_frames_with_band_peak"] == 4
    assert overall["n_frames_band_peak_within_core_exclude"] == 4
    assert overall["n_frames_strong_candidate"] == 4
    assert supp["old_criterion_assessability"] == "not_assessable"

    pattern = supp["patterns"][0]
    assert pattern["core_exclude_px"] == CORE_EXCLUDE
    for frame in pattern["frames"]:
        assert frame["radius_px"] == pytest.approx(LOBE_RADIUS_PX, abs=1.0)
        assert 150.0 <= frame["peak_counts"] <= 1000.0
        assert frame["within_core_exclude"] is True
        assert frame["strong_candidate"] is True
        assert frame["peak_minus_background"] >= 150.0
        assert frame["snr"] is not None and frame["snr"] > 0
        # 冻结伪峰单独列出（23 px / 24 counts），不是补审峰。
        frozen = frame["frozen_selected_peak"]
        assert frozen is not None
        assert frozen["dist_px"] == SPURIOUS_RADIUS_PX
        assert frozen["peak"] == 24.0
        assert frozen["source"] == "frozen_4frame_mean"

    # 补审不得写成旧主判据 pass。
    assert "pass" not in supp
    md = SCRIPT._render_markdown(payload)
    assert "not_assessable" in md
    assert "补审" in md


def test_no_true_peak_is_not_strong_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture_dir = _make_capture(tmp_path, with_true_peak=False)
    _stub_analyze(monkeypatch)

    payload = SCRIPT.audit_capture(capture_dir)
    supp = payload["supplemental_audit"]
    overall = supp["overall_counts"]
    assert overall["n_frames_strong_candidate"] == 0
    assert supp["old_criterion_assessability"] == "assessable"
    for frame in supp["patterns"][0]["frames"]:
        assert frame["strong_candidate"] is False
        # 没有真峰时，peak-background 远低于阈值。
        if frame["peak_minus_background"] is not None:
            assert (
                frame["peak_minus_background"]
                < SCRIPT.MIN_PEAK_ABOVE_BACKGROUND_COUNTS
            )


def test_missing_frames_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture_dir = _make_capture(tmp_path, drop_frame=True)
    _stub_analyze(monkeypatch)
    out_dir = tmp_path / "out"
    code = SCRIPT.main(["--dir", str(capture_dir), "--out-dir", str(out_dir)])
    assert code == 3
    assert not out_dir.exists()


def test_non_p192_rejected(tmp_path: Path) -> None:
    capture_dir = _make_capture(tmp_path, p192=False)
    out_dir = tmp_path / "out"
    code = SCRIPT.main(["--dir", str(capture_dir), "--out-dir", str(out_dir)])
    assert code == 3
    assert not out_dir.exists()


def test_output_only_in_outdir_and_input_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture_dir = _make_capture(tmp_path, with_true_peak=True)
    _stub_analyze(monkeypatch)
    before = _tree_digest(capture_dir)
    out_dir = tmp_path / "out"

    code = SCRIPT.main(["--dir", str(capture_dir), "--out-dir", str(out_dir)])

    assert code == 0
    after = _tree_digest(capture_dir)
    assert before == after, "输入采集目录被修改"
    json_path = out_dir / SCRIPT.DEFAULT_JSON_NAME
    md_path = out_dir / SCRIPT.DEFAULT_MD_NAME
    assert json_path.is_file()
    assert md_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema"] == "issue247_core_blind_audit_v1"
    # 采集目录里没有新增产物。
    assert not (capture_dir / SCRIPT.DEFAULT_JSON_NAME).exists()
    assert not (capture_dir / SCRIPT.DEFAULT_MD_NAME).exists()


def test_cli_refuses_existing_output_without_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture_dir = _make_capture(tmp_path)
    _stub_analyze(monkeypatch)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / SCRIPT.DEFAULT_JSON_NAME).write_text("{}", encoding="utf-8")

    code = SCRIPT.main(["--dir", str(capture_dir), "--out-dir", str(out_dir)])
    assert code == 4
