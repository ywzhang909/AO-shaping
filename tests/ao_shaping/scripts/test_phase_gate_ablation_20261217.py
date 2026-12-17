# -*- coding: utf-8 -*-
"""同相位门控消融离线物理保真审计的定向单测（纯 CPU，不占设备）。

覆盖：
- 消融配置与门控几何契约（四配置、光瞳圆心/半径、光瞳面积占比）；
- 字段 → 实测对应映射契约（比值类无对应项、实测自列不参与比较）；
- 两两排序一致性计数契约（全一致 / 全相反 / 含并列跳过 / 非有限跳过）；
- 检查点 sha256 校验、零相位控制网格形状、软件窗与原生像素两套采样网格；
- 证据档案金标锚点（E(0)、平场核心均值、冻结基线精确复现）；
- 仅幅度门控 == 相位与幅度双门控（全部帧全部指标）；
- 诊断口径面积单位差异（原生像素 EE 约为软件窗 EE 的 4 倍）；
- 排序一致性与胜负计数契约（total==28、胜负 ≤ 帧数）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.slm import phase_gate_ablation_20261217 as ab

_HAS_DATA = (
    (ab.RUN_DIR / "manifest.json").is_file()
    and ab.CHECKPOINT.is_file()
    and (ab.OUT_DIR / "evidence.json").is_file()
)


def _evidence() -> dict:
    """读取证据档案（仅测试用）。"""
    return json.loads((ab.OUT_DIR / "evidence.json").read_text(encoding="utf-8"))


def _run_config() -> dict:
    return json.loads((ab.RUN_DIR / "config.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 纯函数与常量契约（不依赖存量数据）
# ---------------------------------------------------------------------------


def test_configs_and_gate_geometry() -> None:
    """四配置命名与光瞳几何契约，光瞳面积占面板面积约 9.36%。"""
    assert ab.CONFIGS == ("none", "phase_only", "amplitude_only", "both")
    assert ab.PUPIL_CENTRE_PANEL_PX == (1050.0, 712.5)
    assert ab.PUPIL_RADIUS_PX == 262.0
    # 光瞳面积 / 面板面积（1200 x 1920），与既有结论 9.36% 一致。
    frac = np.pi * ab.PUPIL_RADIUS_PX**2 / (1200.0 * 1920.0)
    assert frac == pytest.approx(0.0936, abs=1e-4)


def test_partner_maps_cover_fields() -> None:
    """实测对应映射的键覆盖全部字段；比值类与实测自列为 None。"""
    assert set(ab.NATIVE_MEASURED_PARTNER) == set(ab.NATIVE_FIELDS)
    assert set(ab.FROZEN_MEASURED_PARTNER) == set(ab.FROZEN_FIELDS)
    # 比值类无实测对应，不参与排序一致性与胜负计数。
    for field in ("peak_ratio", "total_intensity_ratio", "window_pearson"):
        assert ab.FROZEN_MEASURED_PARTNER[field] is None
    for field in ("peak_ratio", "total_intensity_ratio"):
        assert ab.NATIVE_MEASURED_PARTNER[field] is None
    # 实测自列配置无关，不与任何配置比较。
    for field in ("measured_ee_roi", "measured_cv", "measured_target_pearson"):
        assert ab.FROZEN_MEASURED_PARTNER[field] is None


def test_pair_agreement_sign_counting() -> None:
    """两两符号一致计数：一致全计、相反全零、含并列的被跳过。"""
    a = np.array([1.0, 2.0, 3.0, 4.0])
    agree, total = ab.pair_agreement(a, a.copy())
    assert (agree, total) == (6, 6)
    agree, total = ab.pair_agreement(a, np.array([4.0, 3.0, 2.0, 1.0]))
    assert (agree, total) == (0, 6)
    # b 含并列时，含并列的对子被跳过。
    agree, total = ab.pair_agreement(a, np.array([1.0, 2.0, 2.0, 2.0]))
    assert total == 3
    assert agree == 3


def test_pair_agreement_skips_nonfinite() -> None:
    """非有限值对子被跳过，不抛异常。"""
    a = np.array([1.0, np.nan, 3.0, np.inf])
    b = np.array([1.0, 2.0, 3.0, 4.0])
    agree, total = ab.pair_agreement(a, b)
    # 只有对子 (0,2) 两侧皆有限：其余含 nan 或 inf。
    assert (agree, total) == (1, 1)


# ---------------------------------------------------------------------------
# 存量数据契约（无数据时跳过）
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量样机采集与冻结检查点")
def test_checkpoint_sha_matches_declared() -> None:
    """真实冻结检查点 sha256 与样机 config 声明一致，_load_params 不拒绝。"""
    config = _run_config()
    params = ab._load_params(config)
    assert params.grid_size == 384
    assert ab._sha256(ab.CHECKPOINT) == config["checkpoint_sha256"]


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量样机采集与冻结检查点")
def test_zero_phase_matches_control_grid() -> None:
    """零相位控制网格形状为 grid_size x grid_size（非展平 2*grid_size）。"""
    params = ab._load_params(_run_config())
    assert ab._zero_phase(params).shape == (params.grid_size, params.grid_size)


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量样机采集与冻结检查点")
def test_camera_grids_shapes() -> None:
    """软件窗与原生像素两套采样网格：221x221 step=2 与 441x441 step=1。"""
    window_xy, native_xy = ab._camera_grids(_run_config())
    assert window_xy.shape == (221, 221, 2)
    assert native_xy.shape == (441, 441, 2)
    # 两套网格覆盖同一物理区域：中心差 < 1 原生像素。
    assert np.allclose(
        window_xy.mean(axis=(0, 1)), native_xy.mean(axis=(0, 1)), atol=1.0
    )


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量 evidence")
def test_evidence_golden_anchors() -> None:
    """证据档案关键锚点：E(0) 与本批平场核心均值。"""
    ev = _evidence()
    assert ev["e0"] == pytest.approx(76157818.0, rel=1e-6)
    fcm = ev["flat_core_mean_by_shape"]
    assert fcm["square"] == pytest.approx(110.21, rel=1e-2)
    assert fcm["triangle"] == pytest.approx(348.30, rel=1e-2)
    assert fcm["circle"] == pytest.approx(138.82, rel=1e-2)
    assert fcm["star"] == pytest.approx(400.63, rel=1e-2)


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量 evidence")
def test_frozen_summary_reproduces_historical_baseline() -> None:
    """冻结口径逐配置精确复现既有证据档案的历史基线数值。"""
    sf = _evidence()["summary_frozen"]
    # none == legacy_raw
    s = sf["none"]
    assert s["model_ee_roi"]["median"] == pytest.approx(0.11046, abs=2e-4)
    assert s["model_cv"]["median"] == pytest.approx(0.17406, abs=2e-4)
    assert s["window_pearson"]["median"] == pytest.approx(0.75588, abs=2e-4)
    assert s["target_ordering_agreement"] == [9, 28]
    # phase_only == phase_gate_only
    s = sf["phase_only"]
    assert s["model_ee_roi"]["median"] == pytest.approx(0.85237, abs=2e-4)
    assert s["model_cv"]["median"] == pytest.approx(0.88237, abs=2e-4)
    assert s["window_pearson"]["median"] == pytest.approx(0.92641, abs=2e-4)
    assert s["peak_ratio"]["median"] == pytest.approx(1.68312, abs=1e-3)
    assert s["total_intensity_ratio"]["median"] == pytest.approx(1.44650, abs=1e-3)
    assert s["target_ordering_agreement"] == [21, 28]
    # amplitude_only == amplitude_gate_only
    s = sf["amplitude_only"]
    assert s["model_ee_roi"]["median"] == pytest.approx(0.82942, abs=2e-4)
    assert s["model_cv"]["median"] == pytest.approx(0.78147, abs=2e-4)
    assert s["window_pearson"]["median"] == pytest.approx(0.65183, abs=2e-4)
    assert s["peak_ratio"]["median"] == pytest.approx(1.00277, abs=1e-3)
    assert s["total_intensity_ratio"]["median"] == pytest.approx(1.46592, abs=1e-3)
    assert s["target_ordering_agreement"] == [9, 28]


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量 evidence")
def test_frozen_baseline_cross_checked_with_archive() -> None:
    """冻结口径数值与既有证据档案逐项核对（跨产物复核）。"""
    archive_path = (
        ab.ROOT / "data/debug/amplitude_gate_recalib_20261208/evidence.json"
    )
    if not archive_path.is_file():
        pytest.skip("缺少既有证据档案")
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    sf = _evidence()["summary_frozen"]
    # 既有档案的 summary 用扁平键（median_*）。
    pairs = (
        ("none", "legacy_raw"),
        ("phase_only", "phase_gate_only"),
        ("amplitude_only", "amplitude_gate_only"),
        ("both", "phase_and_amplitude_gate"),
    )
    for cfg, variant in pairs:
        a = archive["variants"][variant]["summary"]
        assert a["median_model_ee_roi"] == pytest.approx(
            sf[cfg]["model_ee_roi"]["median"], rel=1e-4
        )
        assert a["median_model_cv"] == pytest.approx(
            sf[cfg]["model_cv"]["median"], rel=1e-4
        )
        assert a["median_window_pearson"] == pytest.approx(
            sf[cfg]["window_pearson"]["median"], rel=1e-4
        )
        assert a["target_ordering_agreement"] == sf[cfg]["target_ordering_agreement"][0]
        assert a["target_ordering_pairs"] == 28


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量 evidence")
def test_amplitude_only_equals_both_all_frames() -> None:
    """仅幅度门控与相位与幅度双门控在所有帧、所有指标上完全等价。"""
    for frame in _evidence()["frames"]:
        assert frame["configs"]["amplitude_only"] == frame["configs"]["both"], (
            f"{frame['label']}: amplitude_only != both"
        )


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量 evidence")
def test_native_ee_area_ratio_about_four() -> None:
    """原生像素 EE 约为软件窗 EE 的 4 倍（面积单位差异，非物理增益）。"""
    for cfg in ab.CONFIGS:
        s = _evidence()["summary_native"][cfg]
        ratio = s["ee_e0_native"]["median"] / s["ee_e0_window"]["median"]
        assert ratio == pytest.approx(4.0, rel=0.05), f"{cfg}: ratio={ratio}"


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量 evidence")
def test_rank_agreement_totals_and_win_count_bounds() -> None:
    """排序一致性 total==28；胜负计数每字段不超过帧数。"""
    ev = _evidence()
    n_frames = len(ev["frames"])
    for cfg in ab.CONFIGS:
        for block in ("win_counts_frozen", "win_counts_native"):
            for field, cnt in ev[block][cfg].items():
                assert 0 <= cnt <= n_frames, f"{cfg}/{block}/{field}: {cnt}"
        for block in ("rank_agreement_frozen", "rank_agreement_native"):
            for field, ra in ev[block][cfg].items():
                assert ra["total"] == 28, f"{cfg}/{block}/{field}"
                assert 0 <= ra["agree"] <= ra["total"]


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量 evidence")
def test_rank_agreement_agreement_with_report_tables() -> None:
    """排序一致性逐字段与报告 2.3 表格一致（防止表格抄录错误）。"""
    ev = _evidence()
    expected = {
        ("rank_agreement_frozen", "none"): {
            "model_ee_roi": 25,
            "model_cv": 12,
            "model_target_pearson": 9,
        },
        ("rank_agreement_frozen", "phase_only"): {
            "model_ee_roi": 25,
            "model_cv": 21,
            "model_target_pearson": 21,
        },
        ("rank_agreement_frozen", "amplitude_only"): {
            "model_ee_roi": 21,
            "model_cv": 6,
            "model_target_pearson": 9,
        },
        ("rank_agreement_native", "none"): {
            "ee_legacy": 23,
            "cv_per_frame": 12,
            "cv_flat": 16,
            "pearson": 9,
        },
        ("rank_agreement_native", "phase_only"): {
            "ee_legacy": 23,
            "cv_per_frame": 17,
            "cv_flat": 19,
            "pearson": 20,
        },
        ("rank_agreement_native", "amplitude_only"): {
            "ee_legacy": 25,
            "cv_per_frame": 6,
            "cv_flat": 7,
            "pearson": 9,
        },
    }
    for (block, cfg), fields in expected.items():
        for field, agree in fields.items():
            assert ev[block][cfg][field]["agree"] == agree, (
                f"{block}/{cfg}/{field}"
            )


@pytest.mark.skipif(not _HAS_DATA, reason="需要存量 evidence")
def test_win_counts_match_report_narrative() -> None:
    """胜负计数与报告 2.3 叙述一致。"""
    ev = _evidence()
    assert ev["win_counts_frozen"]["none"] == {
        f: 0 for f in ab.FROZEN_FIELDS
    }
    wf = ev["win_counts_frozen"]["phase_only"]
    assert wf["model_cv"] == 6
    assert wf["model_target_pearson"] == 5
    wf = ev["win_counts_frozen"]["amplitude_only"]
    assert wf["model_ee_roi"] == 8
    assert wf["model_cv"] == 2
    assert wf["model_target_pearson"] == 3
    wn = ev["win_counts_native"]["none"]
    assert wn["ee_legacy"] == 8
    assert wn["ee_e0_window"] == 8
    assert wn["ee_e0_native"] == 8
    wn = ev["win_counts_native"]["phase_only"]
    assert wn["cv_per_frame"] == 4
    assert wn["cv_flat"] == 8
    assert wn["pearson"] == 2
    wn = ev["win_counts_native"]["amplitude_only"]
    assert wn["cv_per_frame"] == 4
    assert wn["pearson"] == 6


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
