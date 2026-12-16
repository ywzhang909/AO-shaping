"""离线诊断脚本 ``diagnose_halfplane_y_dense_fit_20261216.py`` 的单测。

不接设备、不获取 bench.lock；用少量原始帧/合成曲线验证网格、降采样子集、
C5b 指标提取与主脚本产物的一致性。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "slm" / "diagnose_halfplane_y_dense_fit_20261216.py"
OUT_JSON = (
    ROOT
    / "data"
    / "debug"
    / "target_phase_next_capture_20261216"
    / "fit_diagnosis"
    / "fit_diagnosis.json"
)


def _load_diag():
    spec = importlib.util.spec_from_file_location("diagnose_halfplane_y_dense", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def diag():
    return _load_diag()


@pytest.fixture(scope="module")
def frozen(diag):
    module = diag.load_frozen_module()
    diag.module_original_sweep_y = tuple(float(v) for v in module.SWEEP_Y)
    module.SWEEP_Y = diag.DENSE_SWEEP_Y
    return module


def test_dense_and_control_grids_region_counts(diag):
    xs_d = np.arange(420.0, 1190.0 + 1e-9, 3.0)
    assert xs_d.size == 257
    assert xs_d[-1] == pytest.approx(1188.0)
    masks_d = diag.region_masks(xs_d)
    assert int(masks_d["plateau_420_700"].sum()) == 94
    assert int(masks_d["transition_824p5_1050"].sum()) == 76
    assert int(masks_d["tail_gt_1050"].sum()) == 46

    xs_c = np.arange(420.0, 1190.0 + 1e-9, 15.0)
    assert xs_c.size == 52
    assert xs_c[-1] == pytest.approx(1185.0)
    masks_c = diag.region_masks(xs_c)
    assert int(masks_c["plateau_420_700"].sum()) == 19
    assert int(masks_c["transition_824p5_1050"].sum()) == 16


def test_downsample_indices_cover_five_offsets(diag):
    xs = np.arange(420.0, 1190.0 + 1e-9, 3.0)
    lengths = {}
    for off in diag.OFFSETS_PX:
        idx = diag.downsample_indices_for_dense(xs, off)
        y = xs[idx]
        lengths[off] = int(y.size)
        assert y[0] == pytest.approx(420.0 + off)
        assert np.allclose(np.diff(y), 15.0)
        assert y[-1] <= 1188.0
    assert lengths == {0: 52, 3: 52, 6: 51, 9: 51, 12: 51}
    with pytest.raises(ValueError):
        diag.downsample_indices_for_dense(xs, 1)


def test_c5b_metrics_match_frozen_analysis_on_synthetic_curve(diag, frozen):
    xs = np.arange(420.0, 1190.0 + 1e-9, 3.0)
    E = 100000.0 * frozen.seg_fraction((xs - 760.0) / 200.0) + 5000.0
    E = E + 0.2 * (xs - xs.mean())
    fo = {"shift_from_zero_cam": 235.0}
    ref_info = {"zero_peak_counts": 1000.0}
    stats = [{"saturated_px": 0}] * xs.size
    res = frozen.analyze_axis("y", xs, E, fo, ref_info, stats)
    c5b = diag.c5b_metrics(frozen, res)
    assert c5b["R_quad"] == pytest.approx(200.0, rel=0.02)
    assert c5b["R_lin"] == pytest.approx(200.0, rel=0.02)
    assert c5b["cx_quad"] == pytest.approx(760.0, abs=2.0)
    assert c5b["cx_lin"] == pytest.approx(760.0, abs=2.0)
    assert c5b["r_rel_diff_pct_div_Rlin"] is not None
    assert c5b["cx_abs_diff_px"] is not None
    assert c5b["C5b_fit_stability_from_frozen_analyze"] == res["passes"][
        "C5b_fit_stability"
    ]
    assert c5b["c5b_recomputed_consistent_with_frozen_analyze"] is True


def test_window_energy_recompute_matches_logged_first_frame(diag, frozen):
    capture = ROOT / "data" / "capture" / "halfplane_boundary_20261216_y_dense1"
    flat = np.load(capture / "references" / "flat_start.npy")
    zx, zy, _ = frozen.S1B._peak_xy(flat)
    tilt = np.load(capture / "references" / "tilt_ref_y_pass1.npy")
    fo = frozen.S2B1._first_order_peak(tilt, (float(zx), float(zy)))
    frame = np.load(capture / "frames" / "y_pass1_0000.npy")
    w = frozen.S2B1._window_energy(
        frame, fo["peak_cam"][0], fo["peak_cam"][1], frozen.FIRST_ORDER_HALF
    )
    # halfplane_run.log: y pass1 边 420 E=831839 sat=0
    assert float(w["E"]) == pytest.approx(831839.0, abs=0.5)


def test_analysis_artifacts_if_present(diag):
    if not OUT_JSON.exists():
        pytest.skip("fit_diagnosis.json 尚未生成（需先运行主脚本）")
    result = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert result["schema"] == "halfplane-y-dense-fit-diagnosis/1"
    dense = result["datasets"]["dense1"]
    control = result["datasets"]["control_20261215"]
    assert dense["summary_validation"]["all_match"] is True
    assert control["summary_validation"]["all_match"] is True
    assert dense["log_energy_checks"]["all_within_half_count"] is True
    assert dense["C5b"]["pass1"]["C5b_fit_stability_from_frozen_analyze"] is True
    assert dense["C5b"]["pass2"]["C5b_fit_stability_from_frozen_analyze"] is False
    assert dense["two_pass"]["R1_over_R2"] == pytest.approx(230.931757 / 175.712856, rel=1e-6)
    assert dense["two_pass"]["cx_abs_diff_px"] == pytest.approx(33.0794564, rel=1e-5)
    assert dense["regions"]["point_counts"]["plateau_420_700"] == 94
    assert dense["regions"]["point_counts"]["transition_824p5_1050"] == 76
    assert control["regions"]["point_counts"]["plateau_420_700"] == 19
    assert control["regions"]["point_counts"]["transition_824p5_1050"] == 16
    ds = dense["downsampling_diagnostic"]
    assert ds["offsets_px"] == [0, 3, 6, 9, 12]
    assert set(ds["passes"].keys()) == {"pass1", "pass2"}
    for artifact in result["artifacts"]:
        assert (ROOT / artifact).exists()
