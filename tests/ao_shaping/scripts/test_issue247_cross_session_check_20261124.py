"""跨会话独立复现检查的纯离线验证；只用合成 JSON，不连接硬件、不读真实帧。"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

MODULE_NAME = Path(__file__).stem.removeprefix("test_")
SCRIPT = importlib.import_module(f"scripts.slm.{MODULE_NAME}")
BASE_IDS = tuple(SCRIPT.EVALUABLE_BASE_IDS)
P192_IDS = tuple(SCRIPT.SUPPLEMENTAL_BASE_IDS)
SESSION_IDS = tuple(SCRIPT.SESSION_IDS)


# ---------------------------------------------------------------------------
# 合成载荷
# ---------------------------------------------------------------------------
def _main_item(base_id: str, angles: list[float | None]) -> dict[str, Any]:
    rows = [
        {
            "round": f"r{index + 1}",
            "status": "assessed" if angle is not None else "not_assessable",
            "gate_axis_angle_deg": angle,
        }
        for index, angle in enumerate(angles)
    ]
    return {"base_id": base_id, "per_round": rows}


def _items_by_session(
    angles_by_session: dict[str, list[float | None]], base_id: str = "demo"
) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        session_id: {base_id: _main_item(base_id, angles)}
        for session_id, angles in angles_by_session.items()
    }


def _audit_item(
    base_id: str,
    angles: list[float],
    *,
    strong: list[bool] | None = None,
    zero: tuple[float, float] = (100.0, 100.0),
    radius_px: float = 38.0,
) -> dict[str, Any]:
    flags = strong if strong is not None else [True] * len(angles)
    frames = []
    for index, angle in enumerate(angles):
        radians = math.radians(angle)
        frames.append(
            {
                "frame": f"frame_{index}.npy",
                "row": zero[0] + radius_px * math.sin(radians),
                "col": zero[1] + radius_px * math.cos(radians),
                "radius_px": radius_px,
                "peak_minus_background": 420.0,
                "within_core_exclude": True,
                "strong_candidate": flags[index],
            }
        )
    return {
        "pattern_id": base_id,
        "zero_order": {"row": zero[0], "col": zero[1]},
        "n_frames": len(frames),
        "frames": frames,
    }


def _audit_items_by_session(
    angles_by_session: dict[str, list[float]],
    base_id: str = "demo_p192",
    **kwargs: Any,
) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        session_id: {base_id: _audit_item(base_id, angles, **kwargs)}
        for session_id, angles in angles_by_session.items()
    }


# ---------------------------------------------------------------------------
# 主判据
# ---------------------------------------------------------------------------
def test_main_criterion_reproduced_when_all_pairwise_diffs_within_gate() -> None:
    result = SCRIPT.main_pattern_verdict(
        _items_by_session(
            {
                "s1": [1.0, 1.0, 1.0],
                "s2": [1.8, 1.8, 1.8],
                "s3": [2.2, 2.2, 2.2],
            }
        ),
        "demo",
    )

    assert result["verdict"] == "reproduced"
    assert result["max_pairwise_diff_deg"] == pytest.approx(1.2)
    assert set(result["pairwise_diff_deg"]) == {"s1-s2", "s1-s3", "s2-s3"}
    assert all(
        session["n_assessable_rounds"] == 3
        for session in result["sessions"].values()
    )


def test_main_criterion_not_reproduced_when_one_session_breaches_gate() -> None:
    result = SCRIPT.main_pattern_verdict(
        _items_by_session(
            {
                "s1": [1.0, 1.0, 1.0],
                "s2": [1.8, 1.8, 1.8],
                "s3": [4.0, 4.0, 4.0],
            }
        ),
        "demo",
    )

    assert result["verdict"] == "not_reproduced"
    assert result["max_pairwise_diff_deg"] == pytest.approx(3.0)
    assert result["reason"] is not None and "2.0" in result["reason"]


def test_main_criterion_folds_wrap_at_180_without_fake_359_diff() -> None:
    result = SCRIPT.main_pattern_verdict(
        _items_by_session(
            {
                "s1": [179.5, 179.5],
                "s2": [-179.5, -179.5],
                "s3": [0.5, 0.5],
            }
        ),
        "demo",
    )

    assert result["verdict"] == "reproduced"
    assert result["max_pairwise_diff_deg"] == pytest.approx(1.0)
    assert all(
        diff <= 90.0 for diff in result["pairwise_diff_deg"].values()
    )


def test_main_criterion_session_with_one_round_is_not_assessable() -> None:
    result = SCRIPT.main_pattern_verdict(
        _items_by_session(
            {
                "s1": [10.0, 10.0, 10.0],
                "s2": [10.0, None, None],
                "s3": [10.0, 10.0, 10.0],
            }
        ),
        "demo",
    )

    assert result["verdict"] == "not_assessable"
    assert result["max_pairwise_diff_deg"] is None
    assert result["pairwise_diff_deg"] == {}
    assert result["sessions"]["s2"]["axial_mean_deg"] is None
    assert result["sessions"]["s2"]["n_assessable_rounds"] == 1
    assert result["reason"] is not None and "s2" in result["reason"]
    # 另两个会话一致也不能替代缺失的 s2。
    assert result["verdict"] != "reproduced"


def test_main_criterion_never_counts_p192_as_assessable_when_missing() -> None:
    items = _items_by_session({"s1": [None] * 3, "s2": [None] * 3, "s3": [None] * 3})
    result = SCRIPT.main_pattern_verdict(items, "demo")

    assert result["verdict"] == "not_assessable"
    assert result["sessions"]["s1"]["gate_angles_deg"] == []


# ---------------------------------------------------------------------------
# p192 附加审计
# ---------------------------------------------------------------------------
def test_supplemental_three_of_four_strong_frames_is_assessable() -> None:
    items = _audit_items_by_session(
        {
            "s1": [10.0, 10.4, 9.6, 10.0],
            "s2": [10.2, 9.8, 10.1, 10.0],
            "s3": [10.1, 10.0, 9.9, 10.0],
        },
        strong=[True, True, True, False],
    )
    result = SCRIPT.supplemental_pattern_verdict(items, "demo_p192")

    assert result["verdict"] == "reproduced"
    assert all(
        session["n_strong_frames_within_core"] == 3
        for session in result["sessions"].values()
    )
    assert result["max_pairwise_diff_deg"] <= 2.0


def test_supplemental_two_of_four_strong_frames_is_not_assessable() -> None:
    items = _audit_items_by_session(
        {"s1": [10.0] * 4, "s2": [10.0] * 4, "s3": [10.0] * 4},
        strong=[True, True, False, False],
    )
    result = SCRIPT.supplemental_pattern_verdict(items, "demo_p192")

    assert result["verdict"] == "not_assessable"
    assert all(
        session["n_strong_frames_within_core"] == 2
        for session in result["sessions"].values()
    )
    assert result["sessions"]["s1"]["reason"] is not None


def test_supplemental_three_assessable_sessions_over_gate_is_not_reproduced() -> None:
    items = _audit_items_by_session(
        {"s1": [10.0, 10.0, 10.0], "s2": [10.0, 10.0, 10.0], "s3": [40.0] * 3}
    )
    result = SCRIPT.supplemental_pattern_verdict(items, "demo_p192")

    assert result["verdict"] == "not_reproduced"
    assert result["max_pairwise_diff_deg"] == pytest.approx(30.0)


def test_supplemental_verdict_never_overwrites_main_p192_verdict() -> None:
    main_result = SCRIPT.main_pattern_verdict(
        _items_by_session(
            {"s1": [None] * 3, "s2": [None] * 3, "s3": [None] * 3},
            base_id="demo_p192",
        ),
        "demo_p192",
    )
    supplemental_result = SCRIPT.supplemental_pattern_verdict(
        _audit_items_by_session(
            {"s1": [10.0] * 3, "s2": [10.0] * 3, "s3": [10.0] * 3}
        ),
        "demo_p192",
    )

    assert main_result["verdict"] == "not_assessable"
    assert supplemental_result["verdict"] == "reproduced"
    assert main_result["verdict"] != supplemental_result["verdict"]


# ---------------------------------------------------------------------------
# 清单与 CLI
# ---------------------------------------------------------------------------
def _plan() -> dict[str, Any]:
    return {
        "schema": "issue247-reproduction-plan/v1",
        "plan_name": "reproduction",
        "pattern_ids": ["demo"],
        "frames_per_pattern": 4,
        "n_frames_expected": 4,
    }


def _digest() -> str:
    return SCRIPT.capture_manifest.plan_digest(_plan())


def _write_root(
    root: Path, *, mutate: Any = None, session_ids: tuple[str, ...] = SESSION_IDS
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    plan = _plan()
    digest = _digest()
    sessions: list[dict[str, Any]] = []
    for session_id in session_ids:
        out = root / session_id / "out"
        probe = root / session_id / "probe"
        out.mkdir(parents=True)
        probe.mkdir(parents=True)
        (out / "plan.json").write_text(
            json.dumps(plan, ensure_ascii=False), encoding="utf-8"
        )
        sessions.append(
            {
                "session_id": session_id,
                "status": "ok",
                "exit_code": 0,
                "artifact_problems": [],
                "plan_sha256": digest,
                "out": str(out),
                "probe_dir": str(probe),
            }
        )
    manifest: dict[str, Any] = {
        "schema": SCRIPT.MANIFEST_SCHEMA,
        "dry_run": False,
        "stopped_early": False,
        "completed_sessions": 3,
        "capture_settings": {"exposure_ms": 0.04, "settle_s": 0.8},
        "plan_sha256": digest,
        "sessions": sessions,
    }
    if mutate is not None:
        mutate(manifest, root)
    (root / SCRIPT.MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return root


def _missing_session(manifest: dict[str, Any], root: Path) -> None:
    del root
    manifest["sessions"].pop()


def _duplicate_out(manifest: dict[str, Any], root: Path) -> None:
    del root
    manifest["sessions"][1]["out"] = manifest["sessions"][0]["out"]


def _stopped_early(manifest: dict[str, Any], root: Path) -> None:
    del root
    manifest["stopped_early"] = True


def _dry_run(manifest: dict[str, Any], root: Path) -> None:
    del root
    manifest["dry_run"] = True


def _plan_sha_mismatch(manifest: dict[str, Any], root: Path) -> None:
    del root
    manifest["sessions"][1]["plan_sha256"] = "0" * 64


def _exposure_mismatch(manifest: dict[str, Any], root: Path) -> None:
    del root
    manifest["capture_settings"]["exposure_ms"] = 0.05


@pytest.mark.parametrize(
    "mutate",
    [
        _missing_session,
        _duplicate_out,
        _stopped_early,
        _dry_run,
        _plan_sha_mismatch,
        _exposure_mismatch,
    ],
    ids=[
        "missing_session",
        "duplicate_out",
        "stopped_early",
        "dry_run",
        "plan_sha_mismatch",
        "exposure_mismatch",
    ],
)
def test_invalid_manifest_exits_3_and_writes_nothing(
    tmp_path: Path, mutate: Any
) -> None:
    root = _write_root(tmp_path / "root", mutate=mutate)
    out_dir = tmp_path / "out"

    code = SCRIPT.main(["--root", str(root), "--out-dir", str(out_dir)])

    assert code == 3
    assert not out_dir.exists()


def _fake_check_payload(
    session_angles: float, p192_assessable: bool
) -> dict[str, Any]:
    patterns = []
    for base_id in BASE_IDS:
        angles: list[float | None]
        if SCRIPT.core_audit.P192_TOKEN in base_id and not p192_assessable:
            angles = [None, None, None]
        else:
            angles = [session_angles] * 3
        patterns.append(_main_item(base_id, angles))
    return {
        "repeatability": {
            "patterns": patterns,
            "counts": {"reproduced": 0, "not_reproduced": 0, "not_assessable": 0},
            "n_evaluable_patterns": len(BASE_IDS),
            "overall_pass": True,
        }
    }


def _fake_audit_payload() -> dict[str, Any]:
    return {
        "supplemental_audit": {
            "patterns": [
                _audit_item(base_id, [10.0, 10.0, 10.0]) for base_id in P192_IDS
            ]
        }
    }


def _snapshot(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    angles_by_session: dict[str, float],
    p192_assessable: bool,
) -> None:
    def fake_check(
        capture_dir: Path, baseline_dir: Path | None, probe_dir: Path
    ) -> dict[str, Any]:
        del baseline_dir, probe_dir
        session_id = Path(capture_dir).parent.name
        return _fake_check_payload(
            angles_by_session[session_id], p192_assessable
        )

    def fake_audit(capture_dir: Path) -> dict[str, Any]:
        del capture_dir
        return _fake_audit_payload()

    monkeypatch.setattr(SCRIPT, "_RUN_CHECK", fake_check)
    monkeypatch.setattr(SCRIPT, "_RUN_AUDIT", fake_audit)


def test_fake_run_check_writes_only_out_dir_and_leaves_inputs_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write_root(tmp_path / "root")
    before = _snapshot(root)
    _install_fakes(
        monkeypatch,
        angles_by_session={"s1": 10.0, "s2": 10.0, "s3": 10.0},
        p192_assessable=True,
    )
    out_dir = tmp_path / "out"

    code = SCRIPT.main(["--root", str(root), "--out-dir", str(out_dir)])

    assert code == 0
    assert _snapshot(root) == before
    assert sorted(path.name for path in out_dir.iterdir()) == sorted(
        [SCRIPT.DEFAULT_JSON_NAME, SCRIPT.DEFAULT_MD_NAME]
    )
    payload = json.loads(
        (out_dir / SCRIPT.DEFAULT_JSON_NAME).read_text(encoding="utf-8")
    )
    assert payload["schema"] == SCRIPT.CHECK_SCHEMA
    assert payload["manifest"]["sha256"] == hashlib.sha256(
        (root / SCRIPT.MANIFEST_NAME).read_bytes()
    ).hexdigest()
    assert payload["main"]["counts"] == {
        "not_assessable": 0,
        "not_reproduced": 0,
        "reproduced": len(BASE_IDS),
    }
    assert payload["supplemental"]["verdict"] == "reproduced"
    assert payload["frozen_main_verdict_scope"]
    assert payload["supplemental_audit_scope"]
    assert payload["conclusion_boundaries"]


def test_missing_p192_stays_not_assessable_in_main_but_supplemental_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write_root(tmp_path / "root")
    _install_fakes(
        monkeypatch,
        angles_by_session={"s1": 10.0, "s2": 10.0, "s3": 10.0},
        p192_assessable=False,
    )

    code = SCRIPT.main(
        ["--root", str(root), "--out-dir", str(tmp_path / "out")]
    )

    assert code == 1
    payload = json.loads(
        (tmp_path / "out" / SCRIPT.DEFAULT_JSON_NAME).read_text(encoding="utf-8")
    )
    main_by_id = {item["base_id"]: item for item in payload["main"]["patterns"]}
    for base_id in P192_IDS:
        assert main_by_id[base_id]["verdict"] == "not_assessable"
    assert payload["main"]["counts"]["reproduced"] == len(BASE_IDS) - len(P192_IDS)
    assert payload["supplemental"]["verdict"] == "reproduced"


def test_existing_output_is_refused_with_exit_4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write_root(tmp_path / "root")
    _install_fakes(
        monkeypatch,
        angles_by_session={"s1": 10.0, "s2": 10.0, "s3": 10.0},
        p192_assessable=True,
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / SCRIPT.DEFAULT_JSON_NAME).write_text("{}", encoding="utf-8")

    code = SCRIPT.main(["--root", str(root), "--out-dir", str(out_dir)])

    assert code == 4
    assert (out_dir / SCRIPT.DEFAULT_JSON_NAME).read_text(encoding="utf-8") == "{}"


def test_out_dir_inside_capture_root_is_refused_with_exit_4(
    tmp_path: Path,
) -> None:
    root = _write_root(tmp_path / "root")

    code = SCRIPT.main(
        ["--root", str(root), "--out-dir", str(root / "fresh_out")]
    )

    assert code == 4
    assert not (root / "fresh_out").exists()


def test_verdict_values_are_limited_to_the_frozen_domain() -> None:
    result = SCRIPT.main_pattern_verdict(
        _items_by_session(
            {"s1": [0.0, 0.0], "s2": [0.0, 0.0], "s3": [5.0, 5.0]}
        ),
        "demo",
    )
    supplemental = SCRIPT.supplemental_pattern_verdict(
        _audit_items_by_session(
            {"s1": [0.0] * 3, "s2": [0.0] * 3, "s3": [0.0] * 3}
        ),
        "demo_p192",
    )

    assert result["verdict"] in SCRIPT.VERDICTS
    assert supplemental["verdict"] in SCRIPT.VERDICTS
