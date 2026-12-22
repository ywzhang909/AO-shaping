"""合并采集编排的离线自检：段 2 曝光定档预演与现场一键自检。

全部离线：不打开 SLM/CCD/激光，不取 ``bench.lock``，不写 ``data/``（产物只落 pytest 临时目录）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "slm"))

import merged_segments_capture_20261217 as merged  # noqa: E402


def test_sim_ladder_all_scenarios_pass() -> None:
    result = merged.simulate_exposure_ladder()
    assert result["sim"] is True
    assert result["live_input"] is False
    assert result["ok"] is True
    names = [row["scenario"] for row in result["scenarios"]]
    assert names == ["all_saturated", "no_saturation", "single_step_boundary", "missing_flats"]
    for row in result["scenarios"]:
        assert row["sim"] is True
        assert row["ok"] is True, (row["scenario"], row["checks"])


def test_sim_ladder_all_saturated_falls_back_without_usable_step() -> None:
    row = next(
        r for r in merged.simulate_exposure_ladder(["all_saturated"])["scenarios"]
    )
    assert row["verdict"] == "UTILITY_FALLBACK"
    assert row["highest_unsaturated_ms"] is None
    checks = {c["check"]: c for c in row["checks"]}
    assert checks["usable_steps"]["actual"] == 0
    assert checks["selected_ms"]["actual"] == 0.05


def test_sim_ladder_single_step_boundary_enforces_zero_saturation() -> None:
    row = next(
        r for r in merged.simulate_exposure_ladder(["single_step_boundary"])["scenarios"]
    )
    assert row["verdict"] == "TARGET_WINDOW"
    assert row["selected_ms"] == 0.2
    assert row["highest_unsaturated_ms"] == 0.5
    checks = {c["check"]: c for c in row["checks"]}
    assert checks["selected_saturation_pixels"]["actual"] == 0
    assert checks["saturation_zero_enforced"]["actual"] is True
    # 冻结规则取窗口内最低档，不等于「饱和之前的最后一档」；两者不同必须在自检里可见。
    assert row["selected_ms"] != row["highest_unsaturated_ms"]


@pytest.mark.parametrize(
    ("scenario", "keyword"),
    [("no_saturation", "无任何非零饱和"), ("missing_flats", "缺少阶梯档位读数")],
)
def test_sim_ladder_rejects_undecidable_ladders(scenario: str, keyword: str) -> None:
    row = next(r for r in merged.simulate_exposure_ladder([scenario])["scenarios"])
    assert row["selected_ms"] is None
    assert keyword in row["error"]
    assert row["ok"] is True


def test_sim_ladder_unknown_scenario_rejected() -> None:
    with pytest.raises(ValueError):
        merged.simulate_exposure_ladder(["nope"])


def test_sim_artifact_refuses_live_default_filename(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        merged.write_offline_artifact(tmp_path / "exposure_flats_q6.json", {"sim": True})


def test_sim_artifact_marks_sim_and_live_input_false(tmp_path: Path) -> None:
    target = tmp_path / "sim" / "exposure_ladder_sim.json"
    merged.write_offline_artifact(target, merged.simulate_exposure_ladder())
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["sim"] is True
    assert payload["live_input"] is False


def test_sim_explicit_input_requires_sim_flag(tmp_path: Path) -> None:
    ladder = {
        "flat_peaks": {"0.05": 600, "0.1": 900, "0.2": 1300, "0.5": 2600, "1.0": 4095},
        "flat_saturation_pixels": {"0.05": 0, "0.1": 0, "0.2": 0, "0.5": 0, "1.0": 1200},
    }
    no_flag = tmp_path / "ladder_no_flag.json"
    no_flag.write_text(json.dumps(ladder), encoding="utf-8")
    with pytest.raises(ValueError):
        merged.simulate_exposure_ladder(["all_saturated"], no_flag)

    with_flag = tmp_path / "ladder_sim.json"
    with_flag.write_text(json.dumps({**ladder, "sim": True}), encoding="utf-8")
    result = merged.simulate_exposure_ladder(["all_saturated"], with_flag)
    provided = result["scenarios"][-1]
    assert provided["scenario"] == "provided:ladder_sim.json"
    assert provided["selected_ms"] == 0.2
    assert result["ok"] is True


def test_onsite_check_offline_items_pass_without_devices() -> None:
    report = merged.run_onsite_check()
    assert report["devices_opened"] is False
    assert report["bench_lock_taken"] is False
    names = [item["item"] for item in report["items"]]
    assert names == [
        "zero_order_plates",
        "geometry_source_sha256",
        "geometry_structure",
        "preflight_evidence",
        "excluded_list",
        "segment_spacing",
    ]
    assert report["failed"] == []
    assert report["ok"] is True
    # 未给证据文件时该项是 SKIP，不算失败。
    preflight = next(i for i in report["items"] if i["item"] == "preflight_evidence")
    assert preflight["ok"] is None
    onsite_items = {i["item"] for i in report["onsite_only"]}
    assert {"g1_record_date", "g3_dark_frames", "g4_reference_drift", "g5_per_shape_flats"} <= onsite_items
    assert not onsite_items & set(names)


def test_onsite_check_flags_unfilled_template(tmp_path: Path) -> None:
    template = tmp_path / "preflight_template.json"
    template.write_text(
        json.dumps(merged.build_preflight_template(), ensure_ascii=False), encoding="utf-8"
    )
    report = merged.run_onsite_check(template)
    item = next(i for i in report["items"] if i["item"] == "preflight_evidence")
    assert item["ok"] is False
    assert "template=True" in item["detail"]
    assert report["ok"] is False


def test_onsite_check_flags_hand_filled_placeholder(tmp_path: Path) -> None:
    template = merged.build_preflight_template()
    template.pop(merged.TEMPLATE_FLAG_KEY)
    segment = next(iter(template["segments"].values()))
    segment["dark_frame_count"] = merged.TEMPLATE_PLACEHOLDER
    path = tmp_path / "preflight_handfilled.json"
    path.write_text(json.dumps(template, ensure_ascii=False), encoding="utf-8")
    report = merged.run_onsite_check(path)
    item = next(i for i in report["items"] if i["item"] == "preflight_evidence")
    assert item["ok"] is False
    assert "template=False" in item["detail"]
    # 手填阶段模板里所有未落实测字段都仍是占位符，任何残留都必须被判 FAIL 并列示例。
    # 2026-12-21 加严后每段多两个相机身份字段（camera_enum_sn / camera_readback_sn），
    # 模板占位符总数由 26 变为 32；断言与模板同步，不写死旧数。
    expected_placeholders = len(merged._placeholder_paths(template))
    assert f"占位符字段={expected_placeholders}" in item["detail"]
    assert expected_placeholders == 32
    assert "segments." in item["detail"]
    assert any("dark_frame_count" in key for key in merged._placeholder_paths(template))


@pytest.mark.parametrize("flag", ["--onsite-check", "--simulate-exposure-ladder"])
def test_offline_modes_refuse_live(flag: str) -> None:
    with pytest.raises(SystemExit):
        merged.main([flag, "--live"])
