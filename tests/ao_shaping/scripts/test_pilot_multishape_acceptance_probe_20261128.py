"""``scripts/slm/pilot_multishape_acceptance_probe_20261128.py`` 的离线测试。

只测纯逻辑：掩膜自检、采样边界、指标聚合、pilot 可达性判定与产线 ``metrics``
口径对账。不读真实采集数据、不导入设备模块。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import binary_erosion

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "scripts/slm/pilot_multishape_acceptance_probe_20261128.py"
)

SIZE = 10
BOX_PAD = 2  # 目标形状离边界留 2 px，腐蚀 2 次后核心区仍非空


def _load():
    spec = importlib.util.spec_from_file_location(
        "pilot_multishape_acceptance_probe_20261128_under_test", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


pilot = _load()


def _target() -> np.ndarray:
    """0/1 目标：内部 ``[2:-2]`` 为 1，保证 ``core`` 非空。"""
    target = np.zeros((SIZE, SIZE), dtype=np.float32)
    target[BOX_PAD:-BOX_PAD, BOX_PAD:-BOX_PAD] = 1.0
    return target


def _core(target: np.ndarray) -> np.ndarray:
    return binary_erosion(target > 0.5, iterations=2)


def _identity_xy() -> np.ndarray:
    """``camera_xy`` 为 ``(h, w, 2)``，取整后等于自身下标。"""
    rows, cols = np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="ij")
    return np.stack([cols, rows], axis=-1).astype(np.float64)


def _write_run(
    tmp_path: Path,
    *,
    shape: str = "square",
    core: np.ndarray | None = None,
    raw: np.ndarray | None = None,
    metrics: dict[str, float] | None = None,
) -> Path:
    """写一个最小可解析的运行目录。"""
    target = _target()
    core_arr = _core(target) if core is None else core
    if raw is None:
        raw = np.where(target > 0.5, 100, 10).astype(np.uint8)[None, ...]

    npz = tmp_path / f"capture_0000_{shape}.npz"
    np.savez_compressed(
        npz, raw_frames=raw, camera_xy=_identity_xy(), target=target, core=core_arr
    )
    row: dict[str, object] = {"file": npz.name, "label": f"{shape}_seed"}
    if metrics is not None:
        row["metrics"] = metrics
    (tmp_path / "manifest.json").write_text(json.dumps([row]), encoding="utf-8")
    return tmp_path


def _row(run: Path) -> dict[str, object]:
    rows = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    return rows[0]


def test_shape_of_only_recognises_shape_prefixes() -> None:
    assert pilot._shape_of("square_seed") == "square"
    assert pilot._shape_of("triangle_1_A1") == "triangle"
    assert pilot._shape_of("rectangle_seed") == "rectangle"
    assert pilot._shape_of("ramp_x_64_-1") is None
    assert pilot._shape_of("reference_start") is None


def test_probe_row_computes_metrics_and_clipping(tmp_path: Path) -> None:
    run = _write_run(tmp_path)
    row = pilot._probe_row(run, _row(run), full_scale=None)
    assert row["shape"] == "square"
    assert row["frames"] == 1
    assert row["clipped_px"] == 0

    metrics = row["per_frame"][0]
    # 核心区内是常数 100 → cv 为 0；帧与目标同构 → Pearson 为 1。
    assert metrics["cv"] == pytest.approx(0.0)
    assert metrics["target_pearson"] == pytest.approx(1.0)
    box_px = int(np.count_nonzero(_target() > 0.5))
    expected_ee = (box_px * 100) / (box_px * 100 + (SIZE * SIZE - box_px) * 10)
    assert metrics["ee_roi"] == pytest.approx(expected_ee, rel=1e-6)


def test_probe_row_counts_clipped_pixels(tmp_path: Path) -> None:
    run = _write_run(tmp_path, raw=np.full((1, SIZE, SIZE), 255, dtype=np.uint8))
    row = pilot._probe_row(run, _row(run), full_scale=255.0)
    assert row["clipped_px"] == SIZE * SIZE


def test_full_scale_mismatch_is_not_counted_as_clipping(tmp_path: Path) -> None:
    """12-bit 帧装在 uint16 容器里：满量程 4095 时 2000 不算饱和。"""
    run = _write_run(tmp_path, raw=np.full((1, SIZE, SIZE), 2000, dtype=np.uint16))
    row = pilot._probe_row(run, _row(run), full_scale=4095.0)
    assert row["clipped_px"] == 0


def test_core_mismatch_against_target_is_rejected(tmp_path: Path) -> None:
    run = _write_run(tmp_path, shape="triangle", core=np.zeros((SIZE, SIZE), bool))
    with pytest.raises(ValueError, match="掩膜口径"):
        pilot._probe_row(run, _row(run), full_scale=255.0)


def test_camera_xy_out_of_bounds_is_rejected(tmp_path: Path) -> None:
    run = _write_run(tmp_path, shape="circle")
    npz = run / "capture_0000_circle.npz"
    with np.load(npz) as saved:
        payload = {k: saved[k] for k in saved.files}
    payload["camera_xy"] = payload["camera_xy"] + 10.0
    np.savez_compressed(npz, **payload)
    with pytest.raises(ValueError, match="越界"):
        pilot._probe_row(run, _row(run), full_scale=255.0)


def test_missing_npz_key_raises(tmp_path: Path) -> None:
    run = _write_run(tmp_path)
    npz = run / "capture_0000_square.npz"
    np.savez_compressed(
        npz,
        raw_frames=np.zeros((1, SIZE, SIZE), dtype=np.uint8),
        camera_xy=_identity_xy(),
    )
    with pytest.raises(KeyError, match="target"):
        pilot._probe_row(run, _row(run), full_scale=255.0)


def test_manifest_metrics_delta_detects_disagreement(tmp_path: Path) -> None:
    run = _write_run(tmp_path, metrics={"ee_roi": 0.5, "cv": 0.2})
    row = pilot._probe_row(run, _row(run), full_scale=255.0)
    delta = row["manifest_delta"]
    assert set(delta) == {"ee_roi", "cv"}
    assert delta["cv"] == pytest.approx(0.2)  # 复算 0.0 对 manifest 0.2


def test_manifest_metrics_absent_gives_empty_delta(tmp_path: Path) -> None:
    run = _write_run(tmp_path)
    assert pilot._probe_row(run, _row(run), full_scale=255.0)["manifest_delta"] == {}


def test_summarise_and_reachability_flags() -> None:
    rows = [
        {
            "shape": "square",
            "frames": 1,
            "clipped_px": 0,
            "per_frame": [{"cv": 0.10, "ee_roi": 0.80, "target_pearson": 0.90}],
            "manifest_delta": {"cv": 1e-5},
        },
        {
            "shape": "square",
            "frames": 1,
            "clipped_px": 3,
            "per_frame": [{"cv": None, "ee_roi": 0.30, "target_pearson": 0.50}],
            "manifest_delta": {"cv": 2e-3},
        },
        {
            "shape": None,
            "frames": 1,
            "clipped_px": 0,
            "per_frame": [{"cv": 0.0, "ee_roi": 0.0, "target_pearson": 0.0}],
        },
    ]
    stats = pilot._summarise(rows)
    assert set(stats) == {"square"}
    assert stats["square"]["rows"] == 2
    assert stats["square"]["cv"]["undefined_rows"] == 1
    assert stats["square"]["clipped_rows"] == 1
    # 无 cv 的行不进入 cv 统计，因此 cv 中位来自唯一有值的那行。
    assert stats["square"]["cv"]["median"] == pytest.approx(0.10)
    assert stats["square"]["manifest_delta_max"] == {"cv": pytest.approx(2e-3)}

    verdict = pilot._reachable(stats)["square"]
    assert verdict["cv_ok"] is True
    # 两行的 ee 中位是 (0.80+0.30)/2 = 0.55 < 0.70 → 不可达。
    assert verdict["ee_ok"] is False
    # 两行的 pearson 中位是 (0.90+0.50)/2 = 0.70 < 0.85 → 不可达。
    assert verdict["pearson_ok"] is False
    assert verdict["no_clipping"] is False  # 有一行 3 px 饱和
