from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from ao_shaping.tools.slm.init_ablation import (
    SHAPES,
    bootstrap,
    drift,
    hit,
    schedule,
    stats,
    timing,
    verified,
)
from ao_shaping.utils.image.offaxis_roi import TargetSpec
from scripts.slm.init_ablation_20261226 import main


def test_matrix() -> None:
    arms = list(schedule("E1"))
    assert len(arms) == 96
    assert set(Counter((s.shape, i, o) for s, _, i, o in arms).values()) == {3}
    assert [a[2:] for a in arms[:8]] == [a[2:] for a in arms[8:16]][::-1]
    cells = Counter(
        (s.shape, s.half_w_px, s.offset_x_px, i) for s, _, i, _ in schedule("E4")
    )
    assert len(cells) == 72 and set(cells.values()) == {3}


def test_boundaries() -> None:
    assert drift(100, 125) == "ok"
    assert drift(100, 74) == "excluded"
    assert drift(None, 20) == "drift_unknown"
    assert timing(1, 3, 91, 100)["status"] == "ok"
    assert timing(1, 3, 90, 100)["status"] == "timing_drift"
    assert timing(1, 3, None, 4)["status"] == "offline_partial"
    a = TargetSpec(shape="circle")
    assert hit(a, TargetSpec(shape="circle", half_w_px=85))
    assert not hit(a, TargetSpec(shape="circle", half_h_px=86))
    assert not hit(a, TargetSpec(shape="square"))


def test_bootstrap_and_missing_b() -> None:
    assert bootstrap([-1.0] * 12)["passed"]
    assert not bootstrap([0.0] * 12)["passed"]
    assert stats([], "E1")["E3"]["status"] == "missing_real_CITL_B"
    assert (
        stats([{"drift": "excluded", "r": 0.2}], "E1")["M3"]["status"] == "incomplete"
    )


def test_frozen_stats() -> None:
    rows = []
    for j, (s, rep, i, o) in enumerate(schedule("E1")):
        curve = {k: {"cv": 0.5 if i == "zero" or k >= 24 else 0.6} for k in range(49)}
        row = dict(
            spec=vars(s)
            if hasattr(s, "__dict__")
            else {"shape": s.shape, "half_w_px": 75, "offset_x_px": 0},
            repeat=rep,
            init=i,
            opt=o,
            key=str(j),
            curve=curve,
            cv=0.4 if o == "wirtinger" else 0.5,
            drift="ok",
        )
        if i == "analytic" and o == "wirtinger":
            row["r"] = 0.6
        rows.append(row)
    result = stats(rows, "E1")
    assert len(result["M1"]) == len(SHAPES) * 6
    assert all(x["n_star"] == 24 and x["partial"] for x in result["M1"])
    assert result["M3"]["status"] == "model"
    rows[-1]["r"] = 0.39
    assert stats(rows, "E1")["M3"]["status"] == "abort"


def test_no_implicit_camera_config(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--execute"])
    assert exc.value.code == 2
    path = tmp_path / "camera.json"
    path.write_text(
        json.dumps({"exposure_time_ms": 3.99, "gain": 0.8}), encoding="utf8"
    )
    with pytest.raises(ValueError):
        verified(path)
    data = dict(
        round_id="x",
        camera="daheng",
        verified=True,
        drive_id="s",
        ccd_serial="c",
        verified_at_utc="2026-12-26T00:00:00Z",
        ccd_exposure_ms=0.04,
        ccd_gain_db=0.0,
    )
    path.write_text(json.dumps(data), encoding="utf8")
    assert verified(path) == data
