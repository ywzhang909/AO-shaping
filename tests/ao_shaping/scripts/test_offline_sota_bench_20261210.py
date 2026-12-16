"""``scripts/slm/offline_sota_bench_20261210.py`` 的离线冒烟测试（不碰硬件）。

覆盖五件事：
1. ``METHODS`` 注册表的内容与统一签名（前 8 个参数必须与 ``invert_phase`` 一致）；
2. 面板相位盘 → 384² 控制网格的还原是 ``to_panel`` 的严格逆（transfer 盘评测口径）；
3. TV 近端算子真的在做 TV 去噪（目标函数下降、TV 下降、均值保持）；
4. ``Case`` 按 manifest 固化的 ``checkpoint_sha256`` 定位生成时 checkpoint，
   使面板→网格往返在 384 网格口径下严格成立（回归：偏差 7.55715 rad）；
5. 一个最小形状（极少步数、单半径）端到端跑通并落盘。

第 4 项依赖 ``data/`` 下的冻结参数与 bench 产物，这些目录被 ``.gitignore``
排除，干净克隆里不存在 —— 因此缺数据时**跳过**而不是失败；前三项不依赖数据。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/slm/offline_sota_bench_20261210.py"
CHECKPOINT = ROOT / "data/slm_models/22030108/latest/frozen_parameters.json"
BENCH_MANIFEST = (
    ROOT
    / "data/debug/target_phase_inversion_20261210/phases_bench_psf/R262/manifest.json"
)
TARGET_NPZ = (
    ROOT / "data/debug/target_phase_bench_capture_20261209/phases/cross_final.npz"
)
HAS_DATA = all(p.exists() for p in (CHECKPOINT, BENCH_MANIFEST, TARGET_NPZ))


def _load():
    spec = importlib.util.spec_from_file_location("offline_sota_bench", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


osb = _load()


def test_registry_exposes_the_three_required_methods() -> None:
    assert set(osb.METHODS) >= {"baseline_adam", "unrolled_tv", "prior_sweep"}


def test_every_method_takes_the_frozen_invert_signature() -> None:
    import inspect

    expected = [
        "fwd",
        "params",
        "target",
        "phase_in",
        "theta",
        "zero_xy",
        "device",
        "steps",
    ]
    for name, fn in osb.METHODS.items():
        params = list(inspect.signature(fn).parameters)
        assert params[: len(expected)] == expected, f"{name}: {params}"
        assert "steps" in params


def test_prior_grid_has_a_zero_weight_anchor() -> None:
    kinds = [kind for kind, weight in osb.PRIOR_GRID]
    assert kinds[0] == "none"
    assert dict(osb.PRIOR_GRID)["none"] == 0.0
    assert len(osb.PRIOR_GRID) >= 3


def test_panel_to_grid_is_an_exact_inverse_of_to_panel() -> None:
    from ao_shaping.tools.slm.transfer.capture import to_panel

    grid = np.zeros((384, 384), dtype=np.float64)
    rng = np.random.default_rng(0)
    # 面板只有前 1200 行，对应前 240 个控制行；其余控制行不在盘里（也在光瞳外）。
    grid[:240] = rng.normal(size=(240, 384))
    back = osb.panel_to_grid(to_panel(grid), 384)
    assert np.array_equal(back, grid)


def test_panel_to_grid_rejects_a_wrong_shaped_plate() -> None:
    with pytest.raises(ValueError, match="面板形状"):
        osb.panel_to_grid(np.zeros((10, 10)))


def test_prox_tv_denoises_without_shifting_the_mean() -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w]
    noisy = torch.as_tensor(
        (xx > w // 2).astype(np.float64) + 0.3 * rng.normal(size=(h, w)),
        dtype=torch.float64,
    )
    weight = 3.0

    def total_variation(u):
        return float(osb._diff_y(u).abs().sum() + osb._diff_x(u).abs().sum())

    def cost(u):
        return 0.5 * float(((u - noisy) ** 2).sum()) + weight * total_variation(u)

    denoised = osb.prox_tv(noisy, weight, iters=200)
    assert cost(denoised) < cost(noisy)
    assert total_variation(denoised) < total_variation(noisy)
    assert float(denoised.mean()) == pytest.approx(float(noisy.mean()), abs=1e-9)
    # 权重 0 是恒等映射，迭代 0 次也是。
    assert torch.equal(osb.prox_tv(noisy, 0.0), noisy)
    assert torch.equal(osb.prox_tv(noisy, weight, iters=0), noisy)


def test_joint_win_requires_all_three_metrics_to_improve() -> None:
    ref = {"ee_roi": 0.2, "cv": 0.7, "target_pearson": 0.5}
    better = {"ee_roi": 0.21, "cv": 0.6, "target_pearson": 0.51}
    assert osb._joint_win(better, ref)
    assert not osb._joint_win({**better, "cv": 0.75}, ref)
    assert not osb._joint_win({**better, "target_pearson": None}, ref)
    delta = osb._delta(better, ref)
    assert delta["ee_roi"] == pytest.approx(0.01)
    assert delta["cv"] == pytest.approx(-0.1)


@pytest.mark.skipif(not HAS_DATA, reason="data/ 下的冻结参数与 bench 产物不入库")
def test_minimal_bench_runs_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "bench"
    result = osb.run_bench(
        radii=(262.0,),
        shapes=("cross",),
        methods=("baseline_adam", "unrolled_tv", "prior_sweep"),
        steps=2,
        device="cpu",
        out_dir=out_dir,
        save_phases=True,
    )
    assert (out_dir / "results.json").is_file()
    assert result["cells"] and result["cells"][0]["shape"] == "cross"
    cell = result["cells"][0]
    # transfer 盘与 manifest 记录的模型空间指标复现（同一前向 + 同一 nuisance）：
    # CUDA 上逐位相等，CPU 的 float32 FFT 有 ~1e-5 量级的数值差。
    assert cell["transfer"]["reproduction_max_abs_diff"] < 1e-4
    for name in ("baseline_adam", "unrolled_tv", "prior_sweep"):
        record = cell["methods"][name]
        for key in osb.METRIC_KEYS:
            assert np.isfinite(record["metrics"][key]), f"{name}.{key}"
        assert (out_dir / "phases" / "R262" / f"cross_{name}_phase_rad.npy").is_file()
    # prior_sweep 的选点必须来自权重 0 锚点在内的小扫描。
    assert len(cell["methods"]["prior_sweep"]["sweep"]) == len(osb.PRIOR_GRID)
    saved = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert saved["meta"]["metric_keys"] == list(osb.METRIC_KEYS)
    assert "不构成硬件证明" in saved["meta"]["note"]


@pytest.mark.skipif(not HAS_DATA, reason="bench data not present (data/ is gitignored)")
def test_case_resolves_manifest_checkpoint_and_roundtrips() -> None:
    """回归：面板→网格往返按 manifest 固化口径（384 网格 / pitch=5）。

    曾因 ``data/slm_models/22030108/latest`` 更新为 grid_size=240
    而 ``Case.grid_size=240``，与 transfer 盘的 384 平铺失配，导致往返校验抛
    「面板→网格往返不严格相等（最大偏差 7.55715）」。修复后 ``Case`` 按
    manifest 固化的 ``checkpoint_sha256`` 定位生成时所用的 checkpoint
    （grid_size=384），往返严格成立，且还原指标复现 manifest 记录值。
    """
    case = osb.Case(262.0, "cpu")
    assert case.grid_size == 384, case.grid_size
    assert case.checkpoint.is_file()
    # 严格往返还原：384² 控制网格，面板形状 1200×1920。
    grid, info = osb.load_transfer_grid(case, "cross")
    assert grid.shape == (384, 384)
    assert info["panel_shape"] == [1200, 1920]
    # 还原后的 transfer 指标须复现 manifest 记录（同一前向 + 同一 nuisance）。
    _, target = osb.tpi.phase_grid("cross", "seed")
    obj = osb._objective(target)
    metrics, _ = osb.metrics_for_grid(
        case.fwd, case.params, grid, obj, case.theta, case.zero_xy, "cpu"
    )
    recorded = case.manifest["per_shape"]["cross"]["transfer_shaping"]["metrics"]
    for key in osb.METRIC_KEYS:
        assert abs(float(metrics[key]) - float(recorded[key])) < 1e-4, key
