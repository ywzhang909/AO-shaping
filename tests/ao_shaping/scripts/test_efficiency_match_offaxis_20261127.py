"""``scripts/slm/efficiency_match_offaxis_analyze_20261127.py`` 的离线测试。

不打开设备、不读真设备数据。合成采集目录锁定：
- 离轴命中场景 ``eta_s`` 为正且与 ``eta_d`` 匹配；
- 同轴场景 ``eta_s`` 为负并触发 ``energy_out_of_range``；
- 误 hash / 缺暗帧 / ROI 越界 / 组内 SD / 漂移 / S0 背景 / ROI 冻结不一致门；
- 输入目录只读（文件哈希不变）、``--out == --dir`` 硬失败、拒覆盖；
- ``eta_d`` 从 v1 ``analysis.json`` 继承；
- 暗减与 v1 同源（``np.clip(image - dark, 0.0, None)``），截零与否会改变
  ``S0``/``s0_background`` 读数；
- 固定种子可复现、报告不声称效率提升、无设备 import。
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "scripts/slm/efficiency_match_offaxis_analyze_20261127.py"
)


def _load() -> Any:
    """按路径加载脚本模块。"""
    spec = importlib.util.spec_from_file_location("em_offaxis_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


offaxis = _load()


def _dataset(tmp: Path, scenario: str = "offaxis", **kwargs: Any) -> dict[str, Any]:
    """在临时目录合成采集目录 + 预注册。"""
    return offaxis.build_synthetic_dataset(
        tmp / "capture", tmp / "prereg.json", scenario=scenario, **kwargs
    )


def _analyze(tmp: Path, truth: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """跑分析并把产物写到临时 ``out``。"""
    result = offaxis.analyze_dir(
        truth["root"], truth["prereg"], tmp / "out", **kwargs
    )
    offaxis.write_outputs(tmp / "out", result)
    return result


# ---------------------------------------------------------------------------
# 口径与门禁
# ---------------------------------------------------------------------------
def test_plan_is_offline_and_declares_windows() -> None:
    """``--plan`` 只描述计划，0 次硬件调用、不写输入目录。"""
    plan = offaxis.build_plan()
    assert plan["mode"] == "offline_analysis_plan"
    assert plan["hardware_calls"] == 0
    assert plan["writes_input_dir"] is False
    assert plan["windows"]["f0_disk_r0_px"] == 48.0
    assert plan["windows"]["offaxis_square_side_px"] == 61.2
    assert plan["gates_ceilings"]["s0_background_max"] == 0.005
    assert offaxis.main(["--plan"]) == 0


def test_offaxis_matched_positive_eta_s(tmp_path: Path) -> None:
    """离轴目标命中：eta_s、eta_d 约 0.4，门禁全过并判 matched。"""
    truth = _dataset(tmp_path)
    result = _analyze(tmp_path, truth)
    eta_s = [row["eta_s"] for row in result["stats"]["rounds"]]
    eta_d = [row["eta_d"] for row in result["stats"]["rounds"]]
    eta_s_mean = sum(eta_s) / len(eta_s)
    eta_d_mean = sum(eta_d) / len(eta_d)

    assert result["verdict"] == "matched"
    assert not any(result["gates"].values())
    assert eta_s_mean > 0.0
    assert abs(eta_s_mean - 0.4) < 5e-3
    assert abs(eta_d_mean - 0.4) < 5e-3
    assert result["stats"]["ci95_high"] <= 0.08
    # target center 由 pass flat 均值 + delta 给出，不逐帧重定位。
    for row in result["stats"]["rounds"]:
        assert row["eta_d_source"] == "recomputed_find_order_peaks"
    pass_rows = {item["pass"]: item for item in result["passes"]}
    assert len(pass_rows) == 2
    for item in pass_rows.values():
        assert item["c_pass"] is not None
        assert item["s0_pass_offaxis"] is not None
    assert result["photometry"]["f0_mean"] > 0.0


def test_coaxial_scenario_negative_eta_s(tmp_path: Path) -> None:
    """同轴场景离轴窗只剩背景：eta_s 为负并触发 energy_out_of_range。"""
    truth = _dataset(tmp_path, "coaxial", flat_halo=5.0)
    result = _analyze(tmp_path, truth)
    eta_s = [row["eta_s"] for row in result["stats"]["rounds"]]
    assert all(value < 0.0 for value in eta_s)
    assert result["gates"]["energy_out_of_range"] is True
    assert result["verdict"] == "undeterminable"


def test_zero_order_and_reference_diagnostics_are_not_efficiency(
    tmp_path: Path,
) -> None:
    """零级排空量与参考方窗诊断存在，且报告标注不是效率。"""
    truth = _dataset(tmp_path)
    result = _analyze(tmp_path, truth)
    zod = result["diagnostics"]["zero_order_depletion_disk"]
    ref = result["diagnostics"]["square_at_reference_depletion"]
    assert zod["mean"] is not None
    assert len(zod["frames"]) == 4
    assert "不是效率" in zod["note"]
    assert "不与 eta_s 相减" in zod["note"]
    assert ref["mean"] is not None
    assert "恒等于 -eta_s(reference)" in ref["note"]

    report = (Path(result["out_dir"]) / offaxis.REPORT_NAME).read_text(
        encoding="utf-8"
    )
    assert "不声称整形效率提升" in report
    assert "zero_order_depletion_disk" in report
    assert "square_at_reference_depletion" in report
    assert "算法:" in report and "实验流程:" in report


def test_eta_d_inherited_from_v1_analysis(tmp_path: Path) -> None:
    """输入目录的 ``analysis.json`` 存在时，eta_d 直接沿用其每 blaze 帧值。"""
    truth = _dataset(tmp_path)
    legacy = {
        "frames": [
            {"role": "blaze", "pass": 1, "ordinal": 0, "eta_d": 0.42},
            {"role": "blaze", "pass": 1, "ordinal": 1, "eta_d": 0.42},
            {"role": "blaze", "pass": 2, "ordinal": 0, "eta_d": 0.42},
            {"role": "blaze", "pass": 2, "ordinal": 1, "eta_d": 0.42},
        ]
    }
    (Path(truth["root"]) / "analysis.json").write_text(
        json.dumps(legacy), encoding="utf-8"
    )
    result = _analyze(tmp_path, truth)
    for row in result["stats"]["rounds"]:
        assert row["eta_d_source"] == "v1_analysis_json"
        assert abs(row["eta_d"] - 0.42) < 1e-12


# ---------------------------------------------------------------------------
# 暗减口径（与冻结 v1 同源：np.clip(image - dark, 0.0, None)）
# ---------------------------------------------------------------------------
def test_dark_subtract_clips_to_nonnegative() -> None:
    """``dark_subtract`` 截零负值；缺暗帧返回 None。"""
    frame = np.array([[5.0, 1.0], [0.0, 9.0]])
    dark = np.array([[3.0, 4.0], [7.0, 2.0]])
    out = offaxis.dark_subtract(frame, dark)
    assert out is not None
    assert out.tolist() == [[2.0, 0.0], [0.0, 7.0]]
    assert float(out.min()) >= 0.0
    assert offaxis.dark_subtract(frame, None) is None
    assert offaxis.DARK_SUBTRACTION_RULE == "np.clip(image - dark, 0.0, None)"
    assert offaxis.DARK_SUBTRACTION_SOURCE.endswith(
        "efficiency_match_analyze_20261123.py:1006"
    )


def test_frozen_v1_still_uses_same_dark_rule() -> None:
    """冻结 v1 脚本仍是 ``np.clip(load_image(frame) - dark, 0.0, None)``。"""
    v1 = (SCRIPT.parent / "efficiency_match_analyze_20261123.py").read_text(
        encoding="utf-8"
    )
    assert "np.clip(load_image(frame) - dark, 0.0, None)" in v1
    module = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    inside_helper: set[int] = set()
    for node in ast.walk(module):
        if isinstance(node, ast.FunctionDef) and node.name == "dark_subtract":
            inside_helper = {id(child) for child in ast.walk(node)}
    offenders = [
        node.lineno
        for node in ast.walk(module)
        if isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Sub)
        and isinstance(node.right, ast.Name)
        and node.right.id == "dark"
        and id(node) not in inside_helper
    ]
    assert not offenders, f"存在未走 dark_subtract 的裸暗减: 行 {offenders}"


def test_analysis_declares_dark_subtraction(tmp_path: Path) -> None:
    """结果与报告都写明暗减=截零非负、与 v1 同源。"""
    truth = _dataset(tmp_path)
    result = _analyze(tmp_path, truth)
    block = result["dark_subtraction"]
    assert block["rule"] == offaxis.DARK_SUBTRACTION_RULE
    assert block["source"] == offaxis.DARK_SUBTRACTION_SOURCE
    assert "截零" in block["note"]
    report = (Path(result["out_dir"]) / offaxis.REPORT_NAME).read_text(
        encoding="utf-8"
    )
    assert "负值截零" in report
    assert "np.clip(image - dark, 0.0, None)" in report
    assert "efficiency_match_analyze_20261123.py:1006" in report


def test_clipping_controls_s0_background_readout(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """背景低于暗帧时，截零让 S0≈0；换成裸减则 S0 变负并误触背景门。"""
    truth = _dataset(tmp_path, "undercut", flat_undercut=20.0)
    clipped = offaxis.analyze_dir(
        truth["root"], truth["prereg"], tmp_path / "out_clip"
    )
    assert clipped["photometry"]["s0_offaxis_mean"] is not None
    # 截零口径下背景恰好为 0（不出现负的 S0）。
    assert abs(float(clipped["photometry"]["s0_offaxis_mean"])) <= 1e-9
    assert float(clipped["photometry"]["s0_background_metric"]) <= 0.005
    assert clipped["gates"]["s0_background"] is False

    def raw_subtract(image: Any, dark: Any) -> Any:
        return None if dark is None else image - dark

    monkeypatch.setattr(offaxis, "dark_subtract", raw_subtract)
    unclipped = offaxis.analyze_dir(
        truth["root"], truth["prereg"], tmp_path / "out_raw"
    )
    assert float(unclipped["photometry"]["s0_offaxis_mean"]) < 0.0
    assert float(unclipped["photometry"]["s0_background_metric"]) > 0.005
    assert unclipped["gates"]["s0_background"] is True


# ---------------------------------------------------------------------------
# 不可判定门
# ---------------------------------------------------------------------------
def test_hash_mismatch_gate(tmp_path: Path) -> None:
    """config 的 shaping_phase.sha256 与预注册不符 → 不可判定，但仍出诊断。"""
    truth = _dataset(tmp_path, "bad_hash", dead_hash=True)
    result = _analyze(tmp_path, truth)
    assert result["gates"]["hash_or_device_mismatch"] is True
    assert result["verdict"] == "undeterminable"
    assert result["frames"]


def test_missing_dark_gate(tmp_path: Path) -> None:
    """缺同曝光暗帧 → missing_same_exposure_dark，仍输出帧表。"""
    truth = _dataset(tmp_path, "no_dark", include_dark=False)
    result = _analyze(tmp_path, truth)
    assert result["gates"]["missing_same_exposure_dark"] is True
    assert result["verdict"] == "undeterminable"
    assert result["frames"]


def test_roi_out_of_bounds_gate(tmp_path: Path) -> None:
    """离轴偏移 500 px 使方窗出界 → roi_out_of_bounds，不静默。"""
    truth = _dataset(tmp_path, "oob", delta_rc=(500.0, 0.0))
    result = _analyze(tmp_path, truth)
    assert result["gates"]["roi_out_of_bounds"] is True
    assert result["verdict"] == "undeterminable"
    shaping_rows = [r for r in result["frames"] if r["role"] == "shaping"]
    assert shaping_rows and all(r["roi_out_of_bounds"] for r in shaping_rows)


def test_group_sd_gate(tmp_path: Path) -> None:
    """同 pass 两个 shaping 帧目标 0.35/0.45 → eta_s 组内 SD 超 0.03。"""
    truth = _dataset(
        tmp_path, "sd", eta_s_values=[0.35, 0.45, 0.35, 0.45]
    )
    result = _analyze(tmp_path, truth)
    assert result["stats"]["sd_eta_s"] is not None
    assert result["stats"]["sd_eta_s"] > 0.03
    assert result["gates"]["group_sd"] is True


def test_drift_rounds_gate(tmp_path: Path) -> None:
    """连续 flat 的 F0 每步 +8% → drift_rounds > 1。"""
    truth = _dataset(
        tmp_path,
        "drift",
        flat_scale_profile=[1.0, 1.08, 1.16, 1.24, 1.32, 1.40],
    )
    result = _analyze(tmp_path, truth)
    assert result["drift"]["drift_rounds"] > 1
    assert result["gates"]["drift_rounds"] is True


def test_s0_background_gate(tmp_path: Path) -> None:
    """flat 加宽晕让离轴方窗不再是背景 → s0_background 超 0.005。"""
    truth = _dataset(tmp_path, "s0_background", flat_halo=60.0)
    result = _analyze(tmp_path, truth)
    metric = result["photometry"]["s0_background_metric"]
    assert metric is not None and metric > 0.005
    assert result["gates"]["s0_background"] is True


def test_roi_frozen_mismatch_gate(tmp_path: Path) -> None:
    """config 的 roi_frozen.r0_px 被改成 90 → prereg_capture_mismatch。"""
    truth = _dataset(tmp_path)
    config_path = Path(truth["root"]) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["roi_frozen"]["r0_px"] = 90.0
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    result = _analyze(tmp_path, truth)
    assert result["gates"]["prereg_capture_mismatch"] is True
    roi_rows = {row["field"]: row for row in result["validation"]["roi"]["rows"]}
    assert roi_rows["r0_px"]["consistent_historical"] is False


def test_prereg_contract_rejected(tmp_path: Path) -> None:
    """预注册 schema 不符或 delta_rc 非两元组 → 硬失败。"""
    truth = _dataset(tmp_path)
    prereg_path = Path(truth["prereg"])
    good = json.loads(prereg_path.read_text(encoding="utf-8"))
    good["schema"] = "wrong"
    prereg_path.write_text(json.dumps(good), encoding="utf-8")
    try:
        offaxis.load_prereg(prereg_path)
    except ValueError:
        pass
    else:
        raise AssertionError("schema 不符应硬失败")

    good["schema"] = offaxis.PREREG_SCHEMA
    good["prediction"]["delta_rc"] = [1.0]
    prereg_path.write_text(json.dumps(good), encoding="utf-8")
    try:
        offaxis.load_prereg(prereg_path)
    except ValueError:
        pass
    else:
        raise AssertionError("delta_rc 不是两元组应硬失败")


# ---------------------------------------------------------------------------
# 只读、输出隔离与复现
# ---------------------------------------------------------------------------
def _file_hashes(root: Path) -> dict[str, str]:
    """目录内所有文件的 SHA-256。"""
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_input_readonly_and_out_isolated(tmp_path: Path) -> None:
    """分析前后输入文件哈希不变；产物只写 --out；out==dir 与覆盖都拒绝。"""
    truth = _dataset(tmp_path)
    before = _file_hashes(Path(truth["root"]))
    result = _analyze(tmp_path, truth)
    after = _file_hashes(Path(truth["root"]))
    assert before == after
    assert result["input_guard"]["unchanged"] is True
    assert Path(result["out_dir"]) != Path(result["input_dir"])
    assert (Path(result["out_dir"]) / offaxis.ANALYSIS_NAME).is_file()
    assert (Path(result["out_dir"]) / offaxis.REPORT_NAME).is_file()

    try:
        offaxis.analyze_dir(truth["root"], truth["prereg"], truth["root"])
    except ValueError:
        pass
    else:
        raise AssertionError("out==dir 必须硬失败")

    try:
        offaxis.write_outputs(Path(result["out_dir"]), result)
    except FileExistsError:
        pass
    else:
        raise AssertionError("默认必须拒绝覆盖")

    analysis = json.loads(
        (Path(result["out_dir"]) / offaxis.ANALYSIS_NAME).read_text(encoding="utf-8")
    )
    assert analysis["schema"] == offaxis.ANALYSIS_SCHEMA
    assert analysis["prereg"]["sha256"] == hashlib.sha256(
        Path(truth["prereg"]).read_bytes()
    ).hexdigest()


def test_fixed_seed_reproducible(tmp_path: Path) -> None:
    """固定 seed 的 bootstrap 与 eta 数值逐位复现。"""
    truth = _dataset(tmp_path)
    first = offaxis.analyze_dir(truth["root"], truth["prereg"], tmp_path / "out_a")
    second = offaxis.analyze_dir(truth["root"], truth["prereg"], tmp_path / "out_b")
    assert first["stats"]["mean_d"] == second["stats"]["mean_d"]
    assert first["stats"]["ci95_low"] == second["stats"]["ci95_low"]
    assert first["stats"]["ci95_high"] == second["stats"]["ci95_high"]
    assert first["bootstrap"] == {"iterations": 2000, "seed": 0}


def test_self_test_passes_and_no_device_import() -> None:
    """脚本 self-test 全过；import 图里没有设备 SDK。"""
    report = offaxis.run_self_test()
    assert report["passed"] is True
    assert report["scenarios"]["offaxis"]["verdict"] == "matched"
    assert report["scenarios"]["coaxial"]["eta_s"] < 0.0

    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    for token in ("gxipy", "santec", "daheng"):
        assert not any(module.startswith(token) for module in modules)