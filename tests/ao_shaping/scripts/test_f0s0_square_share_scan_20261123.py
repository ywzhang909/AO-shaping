from __future__ import annotations

"""``scripts/slm/f0s0_square_share_scan_20261123.py`` 的纯离线测试。

不打开设备；用合成帧锁定两个占比、恒等式、饱和排除、漂移与单帧基准门、
离线分析路径及非空目录拒覆盖。
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/slm/f0s0_square_share_scan_20261123.py"


def _load():
    spec = importlib.util.spec_from_file_location("f0s0_scan_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scan = _load()


def test_plan_is_default_and_has_no_hardware_call() -> None:
    plan = scan.build_plan(scan.parser().parse_args([]))
    assert plan["mode"] == "plan_only" and plan["hardware_calls"] == 0
    assert plan["expected_science_frames"] == 21
    assert plan["matrix"][1]["role"] == "flat_pre"
    assert plan["config"]["exposure_ms_readback"] is None


def test_share_fields_and_denominator_wording(tmp_path: Path) -> None:
    scan.synthetic_dataset(tmp_path / "normal")
    result = scan.analyze_dir(tmp_path / "normal")
    item = result["sizes"][0]
    assert set(item["shares"]) == set(scan.SHARE_NAMES)
    box = item["shares"]["box_share"]
    assert box["definition"].startswith("S/F0")
    assert "不扣 S0" in box["denominator"]
    assert "不是独立分离的 0 级能量" in item["shares"]["flat_box_share"]["definition"]
    assert "不是 0 级占比" in item["shares"]["plus1_share"]["definition"]
    assert item["shares"]["zero_order_share_g0"]["window"].startswith("r0=")
    assert item["shares"]["plus1_share"]["window"].startswith("r1=")


def test_eta_s_identity_and_values_in_range(tmp_path: Path) -> None:
    scan.synthetic_dataset(tmp_path / "normal")
    item = scan.analyze_dir(tmp_path / "normal")["sizes"][0]
    assert item["status"] == "ok"
    assert item["eta_s_identity_diff"] <= 1e-9
    assert all(0 <= share["value"] <= 1 for share in item["shares"].values())


def test_out_of_bounds_shares_drop_identity_diff_and_report_exposure(tmp_path: Path) -> None:
    """:math:`\\eta_s` 越界时字段整组置空; REPORT 头对嵌套 exposure 段不再打 None。"""
    scan.synthetic_dataset(tmp_path / "input")
    root = tmp_path / "input"
    # 只抬高整形帧的方窗能量, 使 box_share = S/F0 > 1, 触发 efficiency_out_of_bounds。
    raw = root / "raw"
    for name in sorted(raw.glob("*shaping*.npy")):
        frame = np.load(name)
        np.save(name, frame + 2000.0)
    out = tmp_path / "analysis"
    assert scan.main(["--analyze-dir", str(root), "--out", str(out)]) == 0
    item = json.loads((out / "summary.json").read_text(encoding="utf-8"))["sizes"][0]
    assert item["status"] == "undeterminable"
    assert "efficiency_out_of_bounds" in item["reasons"]
    assert item["shares"] == {} and item["eta_s"] is None
    assert item["eta_s_identity_diff"] is None
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    header = report.splitlines()[4]
    assert header.startswith("曝光请求: ") and "None" not in header


def test_saturated_frame_excluded_from_integration(tmp_path: Path) -> None:
    scan.synthetic_dataset(tmp_path / "saturated", "saturated")
    result = scan.analyze_dir(tmp_path / "saturated")
    item = result["sizes"][0]
    assert item["status"] == "excluded" and item["shares"] == {}
    assert "shaping_saturated" in item["reasons"]
    saturated = [row for row in result["frames"] if row["saturated"]]
    assert saturated and all(not row["integrated"] for row in saturated)


def test_drift_flat_and_single_frame_gate(tmp_path: Path) -> None:
    scan.synthetic_dataset(tmp_path / "drift", "drift")
    result = scan.analyze_dir(tmp_path / "drift")
    assert any(frame["drift"] for frame in result["frames"])
    drift = result["sizes"][0]
    assert drift["status"] == "undeterminable"
    assert "f0_reference_single_frame" in drift["reasons"]

    scan.synthetic_dataset(tmp_path / "single", "single")
    single = scan.analyze_dir(tmp_path / "single")["sizes"][0]
    assert single["status"] == "undeterminable"
    assert "f0_reference_single_frame" in single["reasons"]


def test_analyze_dir_cli_is_offline_and_separate(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    scan.synthetic_dataset(input_dir)
    out = tmp_path / "analysis"
    assert scan.main(["--analyze-dir", str(input_dir), "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["device_usage"] == "离线分析，未占用设备"
    assert (out / "shares.csv").read_text(encoding="utf-8").startswith("side_px,status,reasons,metric")
    assert "不可互相代入/换算" in (out / "REPORT.md").read_text(encoding="utf-8")


def test_nonempty_output_refused_without_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "exists"
    out.mkdir()
    (out / "keep.txt").write_text("keep", encoding="utf-8")
    assert scan.main(["--plan", "--out", str(out)]) == 2
    assert (out / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert scan.main(["--plan", "--out", str(out), "--overwrite"]) == 0
    assert (out / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert (out / "plan.json").is_file()
