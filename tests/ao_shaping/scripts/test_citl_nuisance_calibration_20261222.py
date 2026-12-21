"""相机在环 nuisance 校准修复的定向离线测试（不打开设备、不申请采集锁）。

覆盖：
1. 历史 384 控制网格按复指数插值适配到 checkpoint 网格，且相位仍在 [-π, π]；
2. 带 bias_counts 的 checkpoint 在 predict 中必须拿到清单曝光，否则抛错；
3. 非负最小二乘不产生负曝光增益；正增益的合成锚点可被恢复；
4. 设计矩阵的模糊顺序与 render_torch 一致（先合成再模糊）；
5. 真实 few-shot 锚点在修复后仍不可辨识（增益被压到 0），作为准入诊断证据。

依赖 data/ 下冻结参数的用例在数据缺失时跳过，其余用例不依赖数据。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from slm import target_phase_inversion_20261210 as tpi

ENTRY = ROOT / "scripts/slm/target_phase_citl_next_round_20261222.py"
CHECKPOINT = ROOT / "data/slm_models/22030108/latest/frozen_parameters.json"
PHASES = tpi.PHASES_DIR
MANIFEST = tpi.RUN_DIR / "capture_manifest.json"
HAS_DATA = all(p.exists() for p in (CHECKPOINT, PHASES / "square_seed.npz", MANIFEST))


def _render(phys: np.ndarray, theta: tpi.Nuisance, zero_xy: tuple[float, float]) -> np.ndarray:
    return tpi.render_torch(
        torch.as_tensor(phys, dtype=torch.float64),
        theta, zero_xy, "cpu").detach().cpu().numpy()


def test_phase_grid_resamples_to_checkpoint_grid() -> None:
    if not HAS_DATA:
        pytest.skip("冻结 checkpoint / seed 相位盘不存在")
    params, _ = tpi.load_checkpoint("cpu")
    size = int(params.grid_size)
    assert size not in (384, 0)
    phase, target = tpi.phase_grid("square", "seed", size)
    assert phase.shape == (size, size)
    assert target.shape[-2:] == (221, 221)
    assert np.isfinite(phase).all()
    assert float(np.abs(phase).max()) <= np.pi + 1e-6
    # 不传 grid_size 时保持历史口径，兼容既有调用方
    raw, _ = tpi.phase_grid("square", "seed")
    assert raw.shape == (384, 384)


def test_bias_counts_checkpoint_receives_manifest_exposure() -> None:
    if not HAS_DATA:
        pytest.skip("冻结 checkpoint / 采集清单不存在")
    params, xy = tpi.load_checkpoint("cpu")
    assert params.bias_counts > 0
    assert tpi.load_exposure_ms() == pytest.approx(0.12, abs=1e-9)
    fwd = tpi.build_forward(params, xy, 262.0, "cpu")
    phase, _ = tpi.phase_grid("square", "seed", int(params.grid_size))
    phys = tpi.physical_intensity(fwd, phase, float(params.gain), float(params.background))
    assert phys.shape[-2:] == (221, 221)
    assert np.isfinite(phys).all()
    assert float(phys.min()) >= 0.0


def test_fit_nuisance_never_returns_negative_exposure_gain() -> None:
    h = w = 32
    zero_xy = (16.0, 16.0)
    rng = np.random.default_rng(20261222)
    phys = {k: rng.random((h, w)) for k in ("a", "b")}
    # 合成锚点由 render_torch 生成，物理强度系数为负：旧无约束解会给出负增益。
    theta_true = tpi.Nuisance(exposure_gain=-3.0, pedestal=10.0,
                              zero_level=50.0, psf_sigma=0.0)
    measured = {k: _render(v, theta_true, zero_xy) for k, v in phys.items()}
    theta, info = tpi.fit_nuisance(phys, measured, zero_xy, "cpu",
                                   psf_sigma_grid=(0.0,))
    assert theta.exposure_gain >= 0.0
    assert theta.exposure_gain == pytest.approx(0.0, abs=1e-8)
    ident = info["identifiability"]
    assert ident["solver"] == "nnls"
    assert ident["gain_positive"] is False
    assert ident["identifiable"] is False


def test_fit_nuisance_recovers_positive_gain_and_matches_render() -> None:
    h = w = 48
    zero_xy = (24.0, 24.0)
    rng = np.random.default_rng(20261223)
    phys = {k: rng.random((h, w)) for k in ("a", "b", "c")}
    theta_true = tpi.Nuisance(exposure_gain=3.0, pedestal=5.0,
                              zero_level=8.0, psf_sigma=2.0)
    measured = {k: _render(v, theta_true, zero_xy) for k, v in phys.items()}
    theta, info = tpi.fit_nuisance(phys, measured, zero_xy, "cpu",
                                   psf_sigma_grid=(2.0,))
    assert theta.exposure_gain == pytest.approx(3.0, rel=1e-3)
    assert theta.pedestal == pytest.approx(5.0, abs=1e-3)
    assert theta.zero_level == pytest.approx(8.0, rel=1e-3)
    assert theta.psf_sigma == pytest.approx(2.0)
    assert info["identifiability"]["identifiable"] is True
    for key in phys:
        pred = _render(phys[key], theta, zero_xy)
        assert float(np.max(np.abs(pred - measured[key]))) < 1e-3


def test_real_anchors_remain_unidentifiable_after_fix() -> None:
    """真实锚点上强度侧退化为零级+台基，增益被压到 0：不得当作校准成功。"""
    if not HAS_DATA:
        pytest.skip("冻结 checkpoint / 采集清单不存在")
    params, xy = tpi.load_checkpoint("cpu")
    frames = tpi.load_manifest()
    flat = tpi.frame_for_label(frames, "flat_pre")
    fy, fx = np.unravel_index(int(np.argmax(flat)), flat.shape)
    dist = (xy[..., 0] - fx) ** 2 + (xy[..., 1] - fy) ** 2
    zi, zj = np.unravel_index(int(np.argmin(dist)), dist.shape)
    zero_xy = (float(zj), float(zi))
    fwd = tpi.build_forward(params, xy, 262.0, "cpu")
    phys: dict[str, np.ndarray] = {}
    measured: dict[str, np.ndarray] = {}
    for shape in ("square", "triangle", "circle"):
        phase, _ = tpi.phase_grid(shape, "seed", int(params.grid_size))
        phys[shape] = tpi.physical_intensity(
            fwd, phase, float(params.gain), float(params.background))
        measured[shape] = tpi.sample_window(
            tpi.frame_for_label(frames, f"{shape}_seed_self"), xy)
    theta, info = tpi.fit_nuisance(phys, measured, zero_xy, "cpu",
                                   psf_sigma_grid=(0.0,))
    assert theta.exposure_gain >= 0.0
    assert theta.exposure_gain == pytest.approx(0.0, abs=1e-8)
    assert info["identifiability"]["gain_positive"] is False
    assert info["identifiability"]["identifiable"] is False


def test_next_round_dry_run_stops_before_acquisition(tmp_path: Path) -> None:
    """下一轮入口的无设备 dry-run 必须在校准不可辨识时停止，不生成采集计划。"""
    if not HAS_DATA:
        pytest.skip("冻结 checkpoint / 采集清单不存在")
    proc = subprocess.run(
        [sys.executable, str(ENTRY), "--mode", "dry-run", "--out", str(tmp_path)],
        capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    record = json.loads((tmp_path / "next_round_decision.json").read_text(encoding="utf-8"))
    assert record["stopped"] is True
    assert "不可辨识" in record["stop_reason"]
    assert "plan" not in record


def test_next_round_simulate_exercises_joint_gate(tmp_path: Path) -> None:
    """模拟设备模式走完整控制流，并按冻结联合判据停止。"""
    if not HAS_DATA:
        pytest.skip("冻结 checkpoint / 采集清单不存在")
    proc = subprocess.run(
        [sys.executable, str(ENTRY), "--mode", "simulate", "--out", str(tmp_path)],
        capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode in (0, 6), proc.stdout + proc.stderr
    record = json.loads((tmp_path / "next_round_decision.json").read_text(encoding="utf-8"))
    assert "plan" in record
    assert record["decisions"][0]["stage"] == "simulate_capture"
    assert set(record["decisions"][0]["metrics"]) == {"ee_roi", "cv", "target_pearson"}
    assert "calibration_gate_override" in record
