"""闭环整平控制律的离线回归测试 (无硬件).

锁定两处 2026-12-24 上机实测暴露的问题:
1. 结果 ``coeffs`` 键为 ``str((n, m))``, 按模式整数下标访问会 KeyError: 0;
2. 积分保持因子 ``leak=0`` 无法累积系数, 且响应矩阵 piston 行污染最小二乘,
   使闭环在多个增益下振荡 (实测最佳仅 11.7% RMS 改善)。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ao_shaping.tools.wfs import zernike_correction as zc
from ao_shaping.tools.zernike.common import nm_of
from ao_shaping.utils.wavefront.zernike_utils import UM_TO_WAVES


def test_coeffs_lam_from_result_uses_string_keys() -> None:
    modes = [2, 3, 5]
    cl = {"coeffs": {str(nm_of(2)): 0.3, str(nm_of(5)): -0.4}}
    got = zc.coeffs_lam_from_result(cl, modes)
    assert got == {nm_of(2): 0.3, nm_of(3): 0.0, nm_of(5): -0.4}


class _FakeSLM:
    def __init__(self) -> None:
        self.shift_x = 40
        self.shift_y = 95

    def display_data(self, _data: np.ndarray) -> None:
        pass


class _FakeWFS:
    use_custom_ref = False

    def set_ref_plane(self, custom: bool) -> None:
        self.use_custom_ref = custom


def _linear_bench(monkeypatch: pytest.MonkeyPatch, matrix: np.ndarray,
                  w0: np.ndarray, modes: list[int], r_used: float = 300.0):
    """注入线性响应 w = w0 + M·c 的假 WFS, 返回实际加载过的 λ 系数列表。"""
    applied: list[np.ndarray] = []
    c_now = np.zeros(len(modes))

    def fake_show_phase(_slm, _phase, *_args, **_kwargs) -> None:
        pass

    def fake_make_phase(_ph, coeffs_rad, _radius, *_args, **_kwargs) -> np.ndarray:
        c_now[:] = [coeffs_rad.get(nm_of(m), 0.0) / (2 * np.pi) for m in modes]
        applied.append(c_now.copy())
        return np.zeros((4, 4))

    def fake_measure_zernike(_wfs, _n_avg=3, _order=10) -> np.ndarray:
        # 5% 响应失配, 模拟真实台架标定与实测的差异 (否则 gain=1 残差恰为 0)
        true_m = matrix.copy()
        true_m[1:1 + len(modes)] *= 1.05
        w = w0 + true_m @ c_now
        return np.concatenate([[0.0], w / UM_TO_WAVES])

    def fake_measure_wavefront(_wfs, _n_avg=3):
        true_m = matrix.copy()
        true_m[1:1 + len(modes)] *= 1.05
        w = (w0 + true_m @ c_now)[1:]  # 行 0 是 piston 污染, 波前 RMS 不计 piston
        rms = float(np.linalg.norm(w))
        return np.zeros((5, 5)), {"rms": rms, "diff": 2 * rms}

    monkeypatch.setattr(zc, "show_phase", fake_show_phase)
    monkeypatch.setattr(zc, "make_phase", fake_make_phase)
    monkeypatch.setattr(zc, "measure_zernike", fake_measure_zernike)
    monkeypatch.setattr(zc, "measure_wavefront", fake_measure_wavefront)
    return applied


@pytest.mark.parametrize("gain", [0.5, 0.8, 1.0])
def test_integrator_with_piston_excluded_converges(monkeypatch: pytest.MonkeyPatch,
                                                   gain: float) -> None:
    modes = list(range(2, 16))
    matrix = np.zeros((66, len(modes)))
    for i in range(len(modes)):
        matrix[1 + i, i] = 1.0
    # 平移污染的 piston 行: 量级与有效行相当, 纳入反解会显著抬高条件数
    matrix[0, :] = -1.3
    w0 = np.zeros(66)
    w0[1:15] = np.array([0.30, -0.22, 0.18, -0.61, 0.15, -0.12,
                         0.10, -0.09, 0.20, -0.15, 0.11, -0.08, 0.07, -0.06])
    # 可控子空间之外的静态像差 (模拟高层模式/噪声底), 使模型自检比值有非零基准
    w0[20] = 0.02
    w0[35] = -0.015

    _linear_bench(monkeypatch, matrix, w0, modes)
    cl = zc.closed_loop_correct(
        _FakeSLM(), _FakeWFS(), object(), matrix, modes, 300.0,
        n_avg=1, extra_sleep=0.0, n_iter=4, gain=gain, leak=1.0,
    )
    assert cl["after_z_norm"] < max(0.05, 1.1 * (1 - gain) ** 4) * cl["before_z_norm"]
    assert set(cl["coeffs"]) == {str(nm_of(m)) for m in modes}
    assert 0.7 <= cl["best_model_ratio"] <= 1.4


def test_leak_zero_does_not_integrate(monkeypatch: pytest.MonkeyPatch) -> None:
    modes = list(range(2, 16))
    matrix = np.zeros((66, len(modes)))
    for i in range(len(modes)):
        matrix[1 + i, i] = 1.0
    matrix[0, :] = -1.3
    w0 = np.zeros(66)
    w0[1:15] = np.array([0.30, -0.22, 0.18, -0.61, 0.15, -0.12,
                         0.10, -0.09, 0.20, -0.15, 0.11, -0.08, 0.07, -0.06])
    w0[20] = 0.02
    w0[35] = -0.015

    _linear_bench(monkeypatch, matrix, w0, modes)
    cl0 = zc.closed_loop_correct(
        _FakeSLM(), _FakeWFS(), object(), matrix, modes, 300.0,
        n_avg=1, extra_sleep=0.0, n_iter=4, gain=0.8, leak=0.0,
    )
    _linear_bench(monkeypatch, matrix, w0, modes)
    cl1 = zc.closed_loop_correct(
        _FakeSLM(), _FakeWFS(), object(), matrix, modes, 300.0,
        n_avg=1, extra_sleep=0.0, n_iter=4, gain=0.8, leak=1.0,
    )
    assert cl0["after_z_norm"] > 0.1 * cl0["before_z_norm"]
    assert cl1["after_z_norm"] < 0.3 * cl0["after_z_norm"]


def _write_tiny_correction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """写一份 2×3 的最小弧度相位 CSV + sidecar, 并收缩面板常量便于离线测试。"""
    monkeypatch.setattr(zc, "PANEL_H", 2)
    monkeypatch.setattr(zc, "PANEL_W", 3)
    csv_p = tmp_path / "phase.csv"
    csv_p.write_text(
        "Y/X,0,1,2\n0,0.0,1.5,-2.0\n1,0.25,-0.5,3.0\n", encoding="utf-8")
    sidecar = tmp_path / "phase.json"
    sidecar.write_text(json.dumps({
        "csv_file": csv_p.name, "shift_x": 35, "shift_y": 95,
        "zernike_radius_px": 300.0, "wavelength_nm": 1064,
    }), encoding="utf-8")
    return sidecar


def test_load_correction_csv_parses_radians_and_meta(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sidecar = _write_tiny_correction(tmp_path, monkeypatch)
    phase, meta = zc.load_correction_csv(sidecar)
    assert phase.shape == (2, 3)
    assert np.allclose(phase, [[0.0, 1.5, -2.0], [0.25, -0.5, 3.0]])
    assert (meta["shift_x"], meta["shift_y"]) == (35, 95)


def test_restore_correction_sets_shift_before_display(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sidecar = _write_tiny_correction(tmp_path, monkeypatch)
    events: list[str] = []
    shown: list[np.ndarray] = []

    class _SLM:
        def __init__(self, **kw) -> None:
            self.wavelength = kw.get("wavelength")

        def open(self) -> None:
            events.append("open")

        def set_shift(self, sx: int, sy: int) -> None:
            events.append("set_shift")
            assert (sx, sy) == (35, 95)

        def display_phase(self, phase: np.ndarray) -> None:
            events.append("display_phase")
            shown.append(phase.copy())

        def save_config(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _WFS:
        def open(self) -> None:
            pass

        def load_user_ref(self, path: str | Path) -> bool:
            events.append("load_user_ref")
            assert Path(path).name == "user.ref"
            return True

        def optimize_pupil(self) -> tuple:
            return (0.0, 0.0, 4.0, 4.0)

        def take_image(self, **_kwargs) -> None:
            pass

        def set_ref_plane(self, custom: bool) -> None:
            events.append("internal_ref" if not custom else "custom_ref")

        def close(self) -> None:
            pass

    slm_instances: list[_SLM] = []
    wfs_instances: list[_WFS] = []
    monkeypatch.setattr(zc, "Santec", lambda **kw: slm_instances.append(_SLM(**kw)) or slm_instances[-1])
    monkeypatch.setattr(zc, "ThorlabWFS", lambda **kw: wfs_instances.append(_WFS()) or wfs_instances[-1])
    monkeypatch.setattr(zc, "measure_wavefront",
                        lambda *_a, **_kw: (None, {"rms": 0.2, "diff": 1.4}))
    params = zc.ZernikeCorrectionParams(
        restore_from=str(sidecar), restore_ref=str(tmp_path / "user.ref"),
        output_dir=str(tmp_path / "out"),
    )
    assert zc.restore_correction(params) == 0
    assert events.index("set_shift") < events.index("display_phase") < events.index("internal_ref")
    assert np.allclose(shown[0], [[0.0, 1.5, -2.0], [0.25, -0.5, 3.0]])
    # 复原必须按 sidecar 标定波长（1064nm）而非 CLI 默认 532nm 初始化 SLM
    assert slm_instances[0].wavelength == 1064
    checks = list((tmp_path / "out").glob("restore_check_*.json"))
    assert len(checks) == 1
    assert json.loads(checks[0].read_text(encoding="utf-8"))["wavefront_stats"]["rms"] == 0.2


def test_target_tracking_prefers_low_error_over_flat_wavefront(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modes = [2, 3, 4, 5]
    matrix = np.eye(66, len(modes), k=-1)
    target = np.zeros(66)
    target[3:5] = [0.2, -0.1]
    applied = _linear_bench(monkeypatch, matrix, np.zeros(66), modes)
    result = zc.closed_loop_correct(
        _FakeSLM(),
        _FakeWFS(),
        object(),
        matrix,
        modes,
        300.0,
        n_avg=1,
        extra_sleep=0.0,
        n_iter=4,
        gain=0.8,
        target_lam=tuple(target),
    )
    assert result["after_rms"] > result["before_rms"] == 0.0
    assert result["after_target_error"] < 0.002 * result["before_target_error"]
    assert result["target_lam"] == target.tolist()
    assert result["best_iter"] == 4
    assert result["history"][0]["target_error"] == pytest.approx(np.linalg.norm(target))
    np.testing.assert_allclose(applied[0], [0, 0, 0.16, -0.08], atol=1e-9)
    np.testing.assert_allclose(result["w_after"], target, atol=0.0002)


def test_target_grid_selects_closest_wavefront(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from unittest.mock import Mock

    from ao_shaping.gui.zernike.correction_config import CorrectionRunConfig
    from ao_shaping.gui.zernike.correction_flow import run_correction_flow
    from ao_shaping.tools.zernike import common

    slm = Mock(shift_x=0, shift_y=0)
    slm.get_wavelength_info.return_value = (1064, 951)
    wfs = Mock(exposure_time=4.0)
    wfs.optimize_pupil.return_value = (0, 0, 1, 1)
    monkeypatch.setattr(common, "collect_device_info", lambda *args: {})
    monkeypatch.setattr(common, "show_phase", Mock())
    monkeypatch.setattr(common, "make_phase", Mock(return_value=np.zeros((4, 4))))
    modes = list(range(2, 16))
    matrix = np.eye(66, len(modes), k=-1)
    _linear_bench(monkeypatch, matrix, np.zeros(66), modes)
    slm.display_data.side_effect = lambda _: zc.make_phase(None, {}, 300.0)
    cfg = CorrectionRunConfig(
        stage="closed",
        output_dir=str(tmp_path),
        mask_threshold=0,
        target_zernike="5=0.1",
        gain_grid="0.9,0.1",
        n_iter=1,
        export_correction=False,
        save_phase=False,
    )
    result = run_correction_flow(
        cfg,
        device_factory=lambda _: (slm, wfs, object()),
        prior_matrix=matrix,
        prior_radius=300.0,
    )
    assert result.ok, result.error
    assert result.report["closed_loop"]["gain"] == 0.9
    assert result.summary["after_target_error"] == pytest.approx(0.0055)
    assert result.report["closed_loop"]["target_lam"][4] == 0.1

def test_run_correction_flow_emits_progress_and_fills_wfs_coeffs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from unittest.mock import Mock

    from ao_shaping.gui.zernike.correction_config import CorrectionRunConfig
    from ao_shaping.gui.zernike.correction_flow import run_correction_flow
    from ao_shaping.tools.zernike import common

    slm = Mock(shift_x=0, shift_y=0)
    slm.get_wavelength_info.return_value = (1064, 951)
    wfs = Mock(exposure_time=4.0)
    wfs.optimize_pupil.return_value = (0, 0, 1, 1)
    monkeypatch.setattr(common, "collect_device_info", lambda *args: {})
    monkeypatch.setattr(common, "show_phase", Mock())
    monkeypatch.setattr(common, "make_phase", Mock(return_value=np.zeros((4, 4))))
    modes = list(range(2, 16))
    matrix = np.zeros((66, len(modes)))
    matrix[1:1 + len(modes), :] = np.eye(len(modes))
    w0 = np.zeros(66)
    w0[1:15] = np.array([0.30, -0.22, 0.18, -0.61, 0.15, -0.12,
                         0.10, -0.09, 0.20, -0.15, 0.11, -0.08,
                         0.07, -0.06])
    _linear_bench(monkeypatch, matrix, w0, modes)
    slm.display_data.side_effect = lambda _: zc.make_phase(None, {}, 300.0)
    events: list[tuple[int, str]] = []
    cfg = CorrectionRunConfig(
        stage="closed",
        output_dir=str(tmp_path),
        mask_threshold=0,
        n_iter=1,
        gain=0.8,
        gain_grid="",
        export_correction=False,
        save_phase=False,
    )
    result = run_correction_flow(
        cfg,
        device_factory=lambda _: (slm, wfs, object()),
        prior_matrix=matrix,
        prior_radius=300.0,
        progress=lambda pct, label: events.append((pct, label)),
    )
    assert result.ok, result.error
    assert events
    pcts = [pct for pct, _ in events]
    assert pcts == sorted(pcts)
    assert pcts[0] >= 0 and pcts[-1] == 100
    labels = [label for _, label in events]
    assert "设备就绪" in labels
    assert "闭环校正" in labels
    assert "闭环完成" in labels
    assert "完成" in labels
    assert result.wfs_coeffs_before is not None
    assert result.wfs_coeffs_after is not None
    assert len(result.wfs_coeffs_before) == 66
    assert len(result.wfs_coeffs_after) == 66
    assert result.wfs_coeffs_after != result.wfs_coeffs_before

