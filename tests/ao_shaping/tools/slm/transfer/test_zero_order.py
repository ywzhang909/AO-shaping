"""Offline tests for the transfer-session zero-order removal share (``R/F0``).

``ao_shaping.tools.slm.transfer.zero_order`` only does arithmetic and reads a
finished session directory — no camera, no SLM, no laser. These tests pin the
口径 (2026-12-01): the flat-phase frame and the shaped ``{shape}_final`` frame are
different exposures, so each is dark-subtracted (``clip(frame - dark, 0)``),
divided by its own exposure, and only then differenced; the dark is the nearest
exposure entry of the same ROI and bit depth, and the result is marked
「近似暗帧·曝光归一化」. A field it cannot stand behind is ``available=False`` with
a reason — never a number borrowed from another batch, never a 0.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ao_shaping.tools.slm.transfer import zero_order as zo

SHAPE = tuple[int, int]
CENTER = (32.0, 32.0)
DARK_LEVEL = 10.0


def _frames() -> tuple[np.ndarray, np.ndarray]:
    """平相位 (核心 200 counts) 与整形帧 (核心 50 + 摊开区), 归一化后总光量相等。"""
    flat = np.full((64, 64), DARK_LEVEL, dtype=np.float64)
    flat[30:34, 30:34] = 200.0
    shaped = np.full((64, 64), DARK_LEVEL, dtype=np.float64)
    shaped[30:34, 30:34] = 50.0
    shaped[0:16, :] = DARK_LEVEL + 5440.0 / 1024.0
    return flat, shaped


def _dark(level: float = DARK_LEVEL, shape: SHAPE = (64, 64)) -> np.ndarray:
    return np.full(shape, level, dtype=np.float64)


def _write_dark_library(root: Path, *, serial: str = "SN1", shape: SHAPE = (64, 64)) -> Path:
    directory = root / serial / "darks"
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    for exposure, level in ((0.047, DARK_LEVEL), (0.087, DARK_LEVEL)):
        name = f"dark-exp-{exposure:g}ms.npz"
        np.savez(directory / name, mean=_dark(level, shape).astype(np.float32))
        entries.append({
            "exposure_ms": exposure, "file": name, "frames": 4,
            "shape": [shape[0], shape[1]], "bit_depth": 8,
        })
    # 12 bit 档在这里必须被跳过 (帧是 8 bit): 它的暗电平完全不同。
    name = "dark-exp-0.06ms.npz"
    np.savez(directory / name, mean=_dark(level + 30.0, shape).astype(np.float32))
    entries.append({
        "exposure_ms": 0.06, "file": name, "frames": 4,
        "shape": [shape[0], shape[1]], "bit_depth": 12,
    })
    (directory / "manifest.json").write_text(
        json.dumps({
            "schema": "ao_shaping.ccd.dark_frames/v1",
            "serial": serial,
            "camera": {"bit_depth": 8, "full_scale": 255.0},
            "entries": entries,
        }),
        encoding="utf-8",
    )
    return root


def _write_session(
    root: Path, *, flat_exposure: float = 0.05, shaped_exposure: float = 0.1,
    flat: np.ndarray | None = None, shaped: np.ndarray | None = None,
    config_extra: dict[str, Any] | None = None,
) -> Path:
    """``root/anchored`` + ``root/capture`` 的最小会话布局。"""
    run = root / "anchored"
    run.mkdir(parents=True, exist_ok=True)
    flat_frame, shaped_frame = _frames()
    flat = flat_frame if flat is None else flat
    shaped = shaped_frame if shaped is None else shaped
    config = {
        "shapes": ["square"],
        "zero_xy": [CENTER[0], CENTER[1]],
        "bit_depth": 8,
        "full_scale": 255.0,
        "checkpoint": "unit-test",
    }
    config.update(config_extra or {})
    (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    np.savez(run / "capture_0001.npz", raw_frames=np.stack([shaped, shaped, shaped]))
    (run / "manifest.json").write_text(
        json.dumps([{
            "label": "square_final", "file": "capture_0001.npz",
            "exposure_ms": shaped_exposure, "peak": float(shaped.max()),
        }]),
        encoding="utf-8",
    )
    for index in (1, 2):
        np.save(run / f"square_flat_light_read_{index:03d}.npy", flat)
    (run / "square_flat_light_reads.json").write_text(
        json.dumps([{"exposure_ms": flat_exposure}, {"exposure_ms": flat_exposure}]),
        encoding="utf-8",
    )
    return run


# ---------------------------------------------------------------------------
# arithmetic
# ---------------------------------------------------------------------------
def test_disk_energy_sums_the_window_after_dark_subtraction():
    flat, _ = _frames()

    energy = zo.disk_energy(flat, dark=_dark(), center_xy=CENTER, radius_px=16.0)

    assert energy == pytest.approx(16 * 190.0)


def test_disk_energy_refuses_to_treat_a_missing_dark_as_zero():
    flat, _ = _frames()

    with pytest.raises(ValueError, match="缺暗帧"):
        zo.disk_energy(flat, dark=None, center_xy=CENTER, radius_px=16.0)


def test_exposures_are_normalized_before_the_ratio():
    flat, shaped = _frames()

    report = zo.zero_order_removal(
        flat, 0.05, _dark(), shaped, 0.1, _dark(),
        center_xy=CENTER, radius_px=16.0, full_scale=255.0,
    )

    assert report.available is True
    assert report.reason is None
    # F0 = 16 * 190 / 0.05, G0 = 16 * 40 / 0.1
    assert report.flat_zero_counts_per_ms == pytest.approx(60800.0)
    assert report.shaped_zero_counts_per_ms == pytest.approx(6400.0)
    assert report.r_over_f0 == pytest.approx(1.0 - 6400.0 / 60800.0)
    assert report.light_ratio == pytest.approx(1.0)


def test_a_saturated_frame_is_not_measured():
    flat, shaped = _frames()
    saturated = flat.copy()
    saturated[0, 0] = 255.0

    report = zo.zero_order_removal(
        saturated, 0.05, _dark(), shaped, 0.1, _dark(),
        center_xy=CENTER, radius_px=16.0, full_scale=255.0,
    )

    assert report.available is False
    assert "饱和" in str(report.reason)
    assert report.r_over_f0 is None


def test_a_flat_frame_that_lost_most_of_its_light_is_not_comparable():
    flat, shaped = _frames()
    dimmed = np.full_like(shaped, DARK_LEVEL)

    report = zo.zero_order_removal(
        flat, 0.05, _dark(), dimmed, 0.1, _dark(),
        center_xy=CENTER, radius_px=16.0, full_scale=255.0,
    )

    assert report.available is False
    assert "光通量不一致" in str(report.reason)
    assert report.r_over_f0 is None


def test_missing_inputs_are_named_not_guessed():
    flat, shaped = _frames()

    no_dark = zo.zero_order_removal(
        flat, 0.05, None, shaped, 0.1, _dark(), center_xy=CENTER,
    )
    no_center = zo.zero_order_removal(
        flat, 0.05, _dark(), shaped, 0.1, _dark(), center_xy=None,
    )
    bad_exposure = zo.zero_order_removal(
        flat, 0.0, _dark(), shaped, 0.1, _dark(), center_xy=CENTER,
    )

    assert (no_dark.available, no_dark.reason) == (False, "缺暗帧")
    assert (no_center.available, no_center.reason) == (False, "缺零级中心")
    assert bad_exposure.available is False
    assert "曝光" in str(bad_exposure.reason)


# ---------------------------------------------------------------------------
# 会话取数
# ---------------------------------------------------------------------------
def test_measure_session_reads_flat_final_and_the_nearest_dark(tmp_path):
    darks = _write_dark_library(tmp_path / "ccd")
    run = _write_session(tmp_path / "session")

    report = zo.measure_session(run, shape="square", darks_root=darks).as_dict()

    assert report["available"] is True
    assert report["r_over_f0"] == pytest.approx(1.0 - 6400.0 / 60800.0)
    assert report["radius_px"] == zo.ZERO_RADIUS_PX
    assert report["flat_dark_exposure_ms"] == pytest.approx(0.047)
    assert report["shaped_dark_exposure_ms"] == pytest.approx(0.087)
    assert report["dark_serial"] == "SN1"
    assert report["flat_source"].startswith("anchored/square_flat_light_read_")
    assert report["shaped_source"] == "anchored/capture_0001.npz"
    assert report["approximation"] == "nearest_dark_frame+per_ms_normalization"


def test_measure_session_falls_back_to_the_flat_probe(tmp_path):
    darks = _write_dark_library(tmp_path / "ccd")
    session = tmp_path / "session"
    run = _write_session(session, shaped_exposure=0.087)
    for path in run.glob("square_flat_light_read_*"):
        path.unlink()
    capture = session / "capture"
    capture.mkdir(parents=True, exist_ok=True)
    flat, _ = _frames()
    np.savez(
        capture / "_optical_probe_flat.npz",
        frame=flat.astype(np.float32),
        spot_xy=np.array(CENTER),
        exposure_ms=np.array(0.047),
    )

    report = zo.measure_session(run, shape="square", darks_root=darks).as_dict()

    assert report["available"] is True
    assert report["flat_source"] == "capture/_optical_probe_flat.npz"
    assert report["flat_exposure_ms"] == pytest.approx(0.047)


def test_measure_session_without_any_flat_frame_says_so(tmp_path):
    darks = _write_dark_library(tmp_path / "ccd")
    session = tmp_path / "session"
    run = _write_session(session)
    for path in run.glob("square_flat_light_read_*"):
        path.unlink()

    report = zo.measure_session(run, shape="square", darks_root=darks).as_dict()

    assert report["available"] is False
    assert "缺平相位帧" in str(report["reason"])
    assert report["r_over_f0"] is None


def test_measure_session_refuses_an_ambiguous_dark_library(tmp_path):
    root = _write_dark_library(tmp_path / "ccd")
    _write_dark_library(root, serial="SN2")
    run = _write_session(tmp_path / "session")

    report = zo.measure_session(run, shape="square", darks_root=root).as_dict()

    assert report["available"] is False
    assert "序列号不可确定" in str(report["reason"])


def test_measure_session_uses_a_declared_serial(tmp_path):
    root = _write_dark_library(tmp_path / "ccd")
    _write_dark_library(root, serial="SN2")
    run = _write_session(tmp_path / "session", config_extra={"serial": "SN2"})

    report = zo.measure_session(run, shape="square", darks_root=root).as_dict()

    assert report["available"] is True
    assert report["dark_serial"] == "SN2"


def test_measure_session_refuses_flat_reads_at_different_exposures(tmp_path):
    darks = _write_dark_library(tmp_path / "ccd")
    run = _write_session(tmp_path / "session")
    (run / "square_flat_light_reads.json").write_text(
        json.dumps([{"exposure_ms": 0.05}, {"exposure_ms": 0.06}]),
        encoding="utf-8",
    )

    report = zo.measure_session(run, shape="square", darks_root=darks).as_dict()

    assert report["available"] is False
    assert "曝光不一致" in str(report["reason"])
    assert report["r_over_f0"] is None


def test_measure_session_without_final_record_is_unavailable(tmp_path):
    darks = _write_dark_library(tmp_path / "ccd")
    run = _write_session(tmp_path / "session")
    (run / "manifest.json").write_text("[]", encoding="utf-8")

    report = zo.measure_session(run, shape="square", darks_root=darks).as_dict()

    assert report["available"] is False
    assert "square_final" in str(report["reason"])
