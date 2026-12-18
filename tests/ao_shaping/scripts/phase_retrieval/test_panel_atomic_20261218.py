"""Tests for the one-panel-per-session bench capture and its analysis.

What these tests pin down is the part that must not drift: a record carries only
quantities that need no panel-to-frame pupil map, a session captures exactly one
panel at one exposure, and the device path stays behind two explicit flags.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
SELF = ROOT / "scripts" / "phase_retrieval" / "panel_atomic_capture_20261218.py"
ANALYZE = ROOT / "scripts" / "phase_retrieval" / "analyze_panel_atomic_20261218.py"
for _p in (ROOT / "src", ROOT / "scripts" / "phase_retrieval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _panel_atomic import (
    PanelError,
    cross_session,
    load_panels,
    radial_profile,
    record_panel,
    sha256_array,
)

PY = ROOT / ".venv" / "Scripts" / "python.exe"


def _mask(h: int = 1200, w: int = 1920) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return np.hypot(xx - 1050.0, yy - 712.5) <= 262.0


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(PY), str(SELF), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        cwd=ROOT,
    )


def _record(tmp_path: Path, *, label: str, kind: str, peak: tuple[int, int], sha: str):
    panel = np.zeros((1200, 1920), dtype=np.uint16)
    panel[_mask()] = 300
    frame = np.full((1944, 2592), 12, dtype=np.uint16)
    frame[peak[0], peak[1]] = 3000
    return record_panel(
        tmp_path,
        label=label,
        panel=panel,
        panel_kind=kind,
        design_note="d",
        exposure_ms=0.05,
        frame=frame,
        pupil_mask_full=_mask(),
        session={"id": label},
        extra={"panel_sha": sha},
    )


def test_record_panel_counts_gray_outside_pupil(tmp_path: Path) -> None:
    panel = np.zeros((1200, 1920), dtype=np.uint16)
    panel[0, 0] = 5  # outside the pupil: counted, never silently dropped
    panel[712, 1050] = 900
    frame = np.full((1944, 2592), 10, dtype=np.uint16)
    frame[900, 1200] = 3000
    rec = record_panel(
        tmp_path,
        label="x",
        panel=panel,
        panel_kind="file",
        design_note="d",
        exposure_ms=0.05,
        frame=frame,
        pupil_mask_full=_mask(),
        session={"id": "s1"},
    )
    assert rec["pupil_outside_nonzero"] == 1
    assert rec["peak_yx"] == [900, 1200]
    assert rec["peak_value"] == 3000.0
    assert rec["frame_median"] == 10.0


def test_record_panel_omits_unmeasured_pupil_split(tmp_path: Path) -> None:
    rec = _record(tmp_path, label="black_s1", kind="black", peak=(900, 1200), sha="a")
    # The projected pupil in the frame has not been measured, so a split of
    # bright pixels into inside/outside would be invented.
    assert "bright_px_pupil_in" not in rec
    assert "bright_px_pupil_out" not in rec
    assert "bright_px_total" not in rec


def test_load_panels_rejects_duplicate_labels(tmp_path: Path) -> None:
    payload = {
        "schema": "panel_atomic/1",
        "label": "x",
        "panel_kind": "black",
        "design_note": "d",
        "captured_at_utc": "20261218T000000Z",
        "exposure_ms": 0.05,
        "panel_sha256": "ab",
        "pupil_outside_nonzero": 0,
        "session": {"id": "s1"},
        "peak_yx": [1, 2],
        "peak_value": 3.0,
        "frame_median": 1.0,
    }
    p1 = tmp_path / "x1.json"
    p2 = tmp_path / "x2.json"
    p1.write_text(json.dumps(payload), encoding="utf-8")
    p2.write_text(json.dumps(payload), encoding="utf-8")
    # A label is a role shared by every session; the session id keys the record.
    with pytest.raises(PanelError):
        load_panels([p1, p2])
    assert len(load_panels([p1])) == 1
    payload["session"] = {"id": "s2"}
    p2.write_text(json.dumps(payload), encoding="utf-8")
    assert len(load_panels([p1, p2])) == 2


def test_load_panels_rejects_other_schema(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"schema": "other/1"}), encoding="utf-8")
    with pytest.raises(PanelError):
        load_panels([p])


def test_cross_session_refuses_two_panels_in_one_session(tmp_path: Path) -> None:
    a = _record(tmp_path, label="s1a", kind="black", peak=(900, 1200), sha="a")
    b = _record(tmp_path, label="s1b", kind="zerosquare", peak=(900, 1200), sha="b")
    b["session"] = dict(a["session"])
    # A session may capture exactly one panel; a second panel in the same
    # session is not comparable, so the analysis refuses it.
    with pytest.raises(PanelError):
        cross_session({"s1a": a, "s1b": b})


def test_cross_session_reports_peak_spread(tmp_path: Path) -> None:
    a = _record(tmp_path, label="s1", kind="black", peak=(900, 1200), sha="a")
    b = _record(tmp_path, label="s2", kind="black", peak=(903, 1196), sha="a")
    out = cross_session({"s1": a, "s2": b})
    assert out["peaks"] == {"s1": [900, 1200], "s2": [903, 1196]}
    assert sorted(out["sessions"]) == ["s1", "s2"]


def test_dry_run_black_writes_nothing_with_no_write(tmp_path: Path) -> None:
    r = _run("--panel", "black", "--no-write", "--out-root", str(tmp_path))
    assert r.returncode == 0, r.stderr
    plan = json.loads(r.stdout)
    assert plan["panel_sha256"].startswith("cb228af4")
    assert not list(tmp_path.glob("*"))


def test_dry_run_accepts_out_root_outside_the_repo(tmp_path: Path) -> None:
    r = _run("--panel", "black", "--no-write", "--out-root", str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert Path(json.loads(r.stdout)["out_dir"]).is_absolute()


def test_dry_run_design_keeps_surrogate_note(tmp_path: Path) -> None:
    r = _run("--panel", "design", "--no-write", "--out-root", str(tmp_path))
    assert r.returncode == 0, r.stderr
    plan = json.loads(r.stdout)
    assert plan["panel_meta"]["design_is_surrogate"] is True
    assert plan["panel_meta"]["algorithm"] == "fourier_gsnet"


def test_dry_run_zerosquare_is_a_real_design(tmp_path: Path) -> None:
    r = _run("--panel", "zerosquare", "--no-write", "--out-root", str(tmp_path))
    assert r.returncode == 0, r.stderr
    plan = json.loads(r.stdout)
    assert plan["panel_meta"]["design_is_surrogate"] is False
    assert plan["panel_meta"]["n_iters"] > 0
    # The panel must be a real phase on the frozen pupil, not a constant.
    assert plan["panel_gray_max"] > plan["panel_gray_min"]


def test_device_requires_both_flags(tmp_path: Path) -> None:
    assert _run("--device", "--out-root", str(tmp_path)).returncode == 2
    assert _run("--device-released", "--out-root", str(tmp_path)).returncode == 2
    assert not list(tmp_path.glob("*"))


def test_device_never_imports_drivers_in_dry_run(tmp_path: Path) -> None:
    script = (
        "import sys; sys.argv=['x','--panel','black','--no-write','--out-root',r'%s'];"
        "sys.path.insert(0, r'%s');"
        "import panel_atomic_capture_20261218 as m;"
        "assert m.main(sys.argv[1:]) == 0;"
        "bad=[k for k in sys.modules if 'ao_shaping.drivers' in k];"
        "print(bad)"
    ) % (tmp_path, ROOT / "scripts" / "phase_retrieval")
    r = subprocess.run(
        [str(PY), "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("[]")


def _analyze(tmp_path: Path, recs: list[dict]) -> dict:
    paths = []
    for rec in recs:
        p = tmp_path / f"{rec['label']}.json"
        p.write_text(json.dumps(rec), encoding="utf-8")
        paths.append(str(p))
    out = tmp_path / "summary.json"
    r = subprocess.run(
        [str(PY), str(ANALYZE), *paths, "--json", str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(out.read_text(encoding="utf-8"))


def test_analyze_compares_design_against_black(tmp_path: Path) -> None:
    import numpy as np

    def frame_with(peak, core: float):
        arr = np.full((120, 160), 12, dtype=np.uint16)
        yy, xx = np.mgrid[0:120, 0:160]
        rr = np.hypot(yy - peak[0], xx - peak[1])
        arr[rr <= 4] = 3000
        arr[(rr > 4) & (rr <= 30)] = int(core)
        return arr

    black = _record(tmp_path, label="black_s1", kind="black", peak=(90, 120), sha="a")
    np.save(tmp_path / "black_s1.npy", frame_with((90, 120), 600))
    black["captured_at_utc"] = "20261218T000000Z"
    design = _record(
        tmp_path, label="zerosquare_s2", kind="zerosquare", peak=(92, 125), sha="b"
    )
    np.save(tmp_path / "zerosquare_s2.npy", frame_with((92, 125), 100))
    design["captured_at_utc"] = "20261218T010000Z"
    # Records point at their frame; the test rewrites those paths to its own.
    for rec, name in ((black, "black_s1"), (design, "zerosquare_s2")):
        rec["frame_path"] = str(tmp_path / f"{name}.npy")
        rec["peak_yx"] = [int(rec["peak_yx"][0]), int(rec["peak_yx"][1])]
    summary = _analyze(tmp_path, [black, design])
    verdict = summary["verdicts"]["zerosquare_vs_black"]
    assert verdict["peak_shift_dx"] == 5
    assert verdict["peak_shift_dy"] == 2
    # Zero-order core carries much less light: the share within r<=30 of the
    # peak falls, which is the only profile statement these deltas make.
    assert verdict["r_le_30_delta"] < 0
    assert summary["verdicts"]["available_kinds"] == ["black", "zerosquare"]
    assert "diagnostics only" in summary["caveat"]


def test_analyze_recomputes_profile_from_frame(tmp_path: Path) -> None:
    rec = _record(tmp_path, label="black_s1", kind="black", peak=(900, 1200), sha="a")
    # A stale stored profile must not be used: the comparison normalisation is
    # fixed by recomputing from the pixels.
    rec["radial_profile"] = {"r_le_30": 0.123, "r_le_80": 0.456}
    summary = _analyze(tmp_path, [rec])
    row = summary["rows"][0]
    assert row["profile_source"] == "recomputed from frame"
    assert row["r_le_30"] != 0.123


def test_analyze_reports_missing_frame(tmp_path: Path) -> None:
    rec = _record(tmp_path, label="black_s1", kind="black", peak=(900, 1200), sha="a")
    rec["frame_path"] = str(tmp_path / "gone.npy")
    summary = _analyze(tmp_path, [rec])
    row = summary["rows"][0]
    assert row["profile_source"].startswith("frame not found")
    assert row["r_le_30"] is None


def test_analyze_geometry_groups_by_panel_sha(tmp_path: Path) -> None:
    a = _record(tmp_path, label="run1", kind="black", peak=(900, 1200), sha="same")
    b = _record(tmp_path, label="run2", kind="black", peak=(901, 1204), sha="same")
    a["panel_sha256"] = b["panel_sha256"] = "cd" * 32
    summary = _analyze(tmp_path, [a, b])
    entry = summary["geometry"]["cd" * 8]
    assert entry["sessions"] == 2
    assert entry["dy_px"] == 1 and entry["dx_px"] == 4


def test_analyze_rejects_non_panel_schema(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"schema": "other/1"}), encoding="utf-8")
    r = subprocess.run(
        [str(PY), str(ANALYZE), str(p)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        cwd=ROOT,
    )
    assert r.returncode == 2


def test_radial_profile_shares_sum_to_one() -> None:
    frame = np.full((64, 64), 1.0)
    frame[32, 32] = 3.0
    frame[32, 50] = 5.0
    prof = radial_profile(frame, None, (32.0, 32.0))
    assert prof["r_le_30"] < prof["r_le_80"]
    assert prof["r_le_400"] == pytest.approx(1.0)
    assert sha256_array(np.zeros((2, 2))) == sha256_array(np.zeros((2, 2)))
