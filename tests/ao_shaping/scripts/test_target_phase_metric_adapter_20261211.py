# -*- coding: utf-8 -*-
"""单测：目标相位指标适配层（旧冻结口径 vs 面积加权新口径）。

全部脱机：用合成帧构造一个最小 run 目录，锚点值由测试内独立公式重算，
不读取 ``data/`` 下的真实批次，也不访问任何设备。
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
    target_pearson,
)
from scripts.slm.target_phase_metric_adapter_20261211 import (
    MetricAdapterError,
    compute_variant_row,
    cv_divergence,
    load_frozen_context,
    load_sampling_grid,
    run_adapter,
)

SHAPES = ("cross", "star")
VARIANTS = ("zero", "transfer", "inversion")
CCD_SHAPE = (80, 120)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bilinear(frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return np.asarray(
        map_coordinates(np.asarray(frame, dtype=np.float64),
                        [xy[..., 1], xy[..., 0]], order=1, mode="nearest"),
        dtype=np.float64,
    )


def _target(rows: int, cols: int) -> np.ndarray:
    target = np.zeros((rows, cols), dtype=np.float32)
    target[2:8, 2:9] = 1.0
    return target


def _frame_of(value: float, shape: tuple[int, int]) -> np.ndarray:
    return np.full(shape, value, dtype=np.uint16)


def _ramp(a: float, bx: float, by: float) -> np.ndarray:
    yy, xx = np.mgrid[0:CCD_SHAPE[0], 0:CCD_SHAPE[1]]
    return np.round(a + bx * xx + by * yy).astype(np.uint16)


@dataclass(frozen=True)
class Fixture:
    run_dir: Path
    targets_dir: Path
    grid_path: Path
    out_dir: Path
    xy: np.ndarray
    flat: np.ndarray
    dark: np.ndarray
    frames: dict[tuple[str, str], np.ndarray]
    e0: float
    core_means: dict[str, float]


def _build_fixture(
    tmp_path: Path,
    *,
    step: float = 2.0,
    flat_value: float = 25.0,
    dark_value: float = 3.0,
    e0_override: float | None = None,
    core_mean_override: dict[str, float] | None = None,
) -> Fixture:
    run_dir = tmp_path / "run"
    targets_dir = tmp_path / "targets"
    out_dir = tmp_path / "metrics"
    rows, cols = 9, 11
    x0, y0 = 20.5, 10.5
    xx, yy = np.meshgrid(x0 + step * np.arange(cols), y0 + step * np.arange(rows))
    xy = np.stack([xx, yy], axis=-1)

    targets_dir.mkdir(parents=True)
    np.save(targets_dir / "camera_xy.npy", xy)
    target = _target(rows, cols)
    for shape in SHAPES:
        np.save(targets_dir / f"target_{shape}.npy", target)
        np.savez(targets_dir / f"{shape}_seed.npz", target=target)

    flat = _frame_of(flat_value, CCD_SHAPE)
    dark = _frame_of(dark_value, CCD_SHAPE)
    e0 = float(flat.astype(np.float64).sum())

    grid = load_sampling_grid(targets_dir / "camera_xy.npy")
    sampled_flat = _bilinear(flat, grid.xy)
    core_means = {
        shape: float(sampled_flat[ShapeObjective(target).core].mean())
        for shape in SHAPES
    }

    frames = {
        ("cross", "zero"): _frame_of(12.0, CCD_SHAPE),
        ("cross", "transfer"): _ramp(100.0, 0.30, 0.20),
        ("cross", "inversion"): _ramp(60.0, 0.40, 0.10),
        ("star", "zero"): _frame_of(12.0, CCD_SHAPE),
        ("star", "transfer"): _ramp(90.0, 0.20, 0.35),
        ("star", "inversion"): _ramp(70.0, 0.25, 0.15),
    }

    for sub in ("flat", "probe", "plan"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "flat" / "exposure_flat.npy", flat)
    np.save(run_dir / "probe" / "00_dark_pedestal.npy", dark)
    for (shape, variant), frame in frames.items():
        np.save(run_dir / "plan" / f"{shape}_{variant}_frame.npy", frame)

    listed = {
        "flat/exposure_flat.npy": flat,
        "probe/00_dark_pedestal.npy": dark,
        **{f"plan/{shape}_{variant}_frame.npy": frame
           for (shape, variant), frame in frames.items()},
    }
    frame_rows = [
        {"path": "probe/00_dark_pedestal.npy", "label": "dark", "role": "zero",
         "shape": list(dark.shape), "dtype": "uint16",
         "sha256": _sha256(run_dir / "probe" / "00_dark_pedestal.npy")},
        {"path": "flat/exposure_flat.npy", "label": "flat_exposure", "role": "zero",
         "shape": list(flat.shape), "dtype": "uint16",
         "sha256": _sha256(run_dir / "flat" / "exposure_flat.npy")},
    ]
    for (shape, variant) in frames:
        key = f"plan/{shape}_{variant}_frame.npy"
        frame_rows.append({"path": key, "label": f"{shape}_{variant}",
                           "role": variant, "shape": list(CCD_SHAPE),
                           "dtype": "uint16",
                           "sha256": _sha256(run_dir / key)})

    plan_results: dict[str, dict[str, dict[str, object]]] = {}
    for shape in SHAPES:
        objective = ShapeObjective(target)
        plan_results[shape] = {}
        for variant in VARIANTS:
            key = f"plan/{shape}_{variant}_frame.npy"
            sampled = _bilinear(listed[key], grid.xy)
            core = sampled[objective.core]
            plan_results[shape][variant] = {
                "rel_path": key,
                "label": f"{shape}_{variant}",
                "role": variant,
                "centroid_xy": [float(grid.xy[..., 0].mean()),
                                float(grid.xy[..., 1].mean())],
                "peak": float(sampled.max()),
                "metrics": {
                    "ee_roi": float(sampled[objective.box].sum() / e0),
                    "legacy_per_frame_cv": float(core.std() / core.mean()),
                    "cv": float(core.std() / core_means[shape]),
                    "target_pearson": target_pearson(sampled, objective.target),
                },
            }

    manifest = {
        "generated_at_utc": "2026-12-11T00:00:00Z",
        "git_head": "test-fixture",
        "frames": frame_rows,
        "plan_results": plan_results,
        "frozen_denominators": {
            "total_energy": e0 if e0_override is None else e0_override,
            "ee_roi_denominator": e0 if e0_override is None else e0_override,
            "flat_core_mean_by_shape": core_means if core_mean_override is None
            else core_mean_override,
            "zero_order_radius_px": 5.0,
            "dark_level_estimated": float(dark_value),
            "flat_centroid_xy": [float(grid.xy[..., 0].mean()),
                                 float(grid.xy[..., 1].mean())],
            "frozen_at_utc": "2026-12-11T00:00:01Z",
            "note": "fixture",
        },
    }
    (run_dir / "capture_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return Fixture(run_dir=run_dir, targets_dir=targets_dir,
                   grid_path=targets_dir / "camera_xy.npy", out_dir=out_dir,
                   xy=grid.xy, flat=flat, dark=dark, frames=frames,
                   e0=e0, core_means=core_means)


def _adapter_row(fixture: Fixture, shape: str, variant: str) -> dict[str, object]:
    grid = load_sampling_grid(fixture.grid_path)
    frozen = load_frozen_context(fixture.run_dir, grid, fixture.targets_dir, SHAPES)
    return compute_variant_row(
        frame=fixture.frames[(shape, variant)],
        frame_key=f"plan/{shape}_{variant}_frame.npy",
        grid=grid, shape=shape, variant=variant, frozen=frozen,
        dark=fixture.dark, targets_dir=fixture.targets_dir,
    )


def test_sampling_area_is_pointwise_jacobian(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path, step=2.0)
    grid = load_sampling_grid(fixture.grid_path)
    assert grid.report["area_uniform"] is True
    assert np.allclose(grid.area, 4.0, rtol=0.0, atol=1e-12)
    assert np.allclose(grid.area, 2.0 * 2.0, rtol=0.0, atol=1e-12)
    rows, cols = fixture.xy.shape[:2]
    assert grid.report["footprint_midpoint_ccd_px2"] == pytest.approx(
        (rows - 1) * 2.0 * (cols - 1) * 2.0
    )
    assert grid.report["sum_area_ccd_px2"] == pytest.approx(rows * cols * 4.0)


def test_jacobian_follows_grid_step_not_a_constant(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path, step=3.0)
    grid = load_sampling_grid(fixture.grid_path)
    assert np.allclose(grid.area, 9.0, rtol=0.0, atol=1e-12)
    row = _adapter_row(fixture, "cross", "transfer")
    assert row["ee_area_factor_nearest"] == pytest.approx(9.0, rel=1e-12)
    assert row["ee_area_factor_bilinear"] == pytest.approx(9.0, rel=1e-12)


def test_degenerate_grid_refused(tmp_path: Path) -> None:
    path = tmp_path / "camera_xy.npy"
    np.save(path, np.zeros((4, 4, 2), dtype=np.float64))
    with pytest.raises(MetricAdapterError, match="退化"):
        load_sampling_grid(path)


def test_grid_outside_frame_refused(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    grid = load_sampling_grid(fixture.grid_path)
    frozen = load_frozen_context(fixture.run_dir, grid, fixture.targets_dir, SHAPES)
    cropped = fixture.frames[("cross", "transfer")][:15, :15]
    with pytest.raises(MetricAdapterError, match="越出帧边界"):
        compute_variant_row(
            frame=cropped, frame_key="plan/cross_transfer_frame.npy",
            grid=grid, shape="cross", variant="transfer",
            frozen=frozen, dark=fixture.dark, targets_dir=fixture.targets_dir,
        )


def test_missing_e0_field_refused(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    manifest_path = fixture.run_dir / "capture_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["frozen_denominators"]["ee_roi_denominator"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    grid = load_sampling_grid(fixture.grid_path)
    with pytest.raises(MetricAdapterError, match="ee_roi_denominator"):
        load_frozen_context(fixture.run_dir, grid, fixture.targets_dir, SHAPES)


def test_e0_must_match_reference_frame(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path, e0_override=1.0)
    grid = load_sampling_grid(fixture.grid_path)
    with pytest.raises(MetricAdapterError, match="复算"):
        load_frozen_context(fixture.run_dir, grid, fixture.targets_dir, SHAPES)


def test_flat_core_mean_must_match_reference_frame(tmp_path: Path) -> None:
    fixture = _build_fixture(
        tmp_path, core_mean_override={"cross": 26.0, "star": 25.0}
    )
    grid = load_sampling_grid(fixture.grid_path)
    with pytest.raises(MetricAdapterError, match="核心均值"):
        load_frozen_context(fixture.run_dir, grid, fixture.targets_dir, SHAPES)


def test_old_caliber_is_the_frozen_metric_row(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    row = _adapter_row(fixture, "cross", "inversion")
    frame = fixture.frames[("cross", "inversion")]
    objective = ShapeObjective(_target(*fixture.xy.shape[:2]))
    xi = fixture.xy[..., 0].astype(int)
    yi = fixture.xy[..., 1].astype(int)
    sampled = frame[yi, xi].astype(np.float64)
    assert row["ee_old_nearest_unweighted"] == pytest.approx(
        sampled[objective.box].sum() / fixture.e0, rel=1e-12
    )
    core = sampled[objective.core]
    assert row["frozen_row_core_cv"] == pytest.approx(
        core.std() / core.mean(), rel=1e-12
    )
    assert row["frozen_row_core_mean"] == pytest.approx(core.mean(), rel=1e-12)
    assert row["pearson_matches_frozen_row"] is True
    # 旧采样是 astype(int) 截断，不是四舍五入：按 floor(x+0.5) 取整会得到不同值。
    rounded = frame[np.floor(fixture.xy[..., 1] + 0.5).astype(int),
                    np.floor(fixture.xy[..., 0] + 0.5).astype(int)]
    assert row["ee_old_nearest_unweighted"] != pytest.approx(
        rounded[objective.box].sum() / fixture.e0, rel=1e-6
    )


def test_new_ee_is_area_weighted_box_sum(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    row = _adapter_row(fixture, "star", "transfer")
    sampled = _bilinear(fixture.frames[("star", "transfer")], fixture.xy)
    objective = ShapeObjective(_target(*fixture.xy.shape[:2]))
    expected = (sampled[objective.box] * 4.0).sum() / fixture.e0
    assert row["ee_new_bilinear_area_weighted"] == pytest.approx(
        expected, rel=1e-12
    )
    assert row["ee_new_nearest_area_weighted"] == pytest.approx(
        4.0 * row["ee_old_nearest_unweighted"], rel=1e-12
    )


def test_new_cv_only_changes_the_denominator(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    row = _adapter_row(fixture, "cross", "transfer")
    sampled = _bilinear(fixture.frames[("cross", "transfer")], fixture.xy)
    objective = ShapeObjective(_target(*fixture.xy.shape[:2]))
    core = sampled[objective.core]
    assert row["cv_new_bilinear_flat_core_mean"] == pytest.approx(
        core.std() / fixture.core_means["cross"], rel=1e-12
    )
    ratio = row["cv_new_bilinear_flat_core_mean"] / row["cv_old_bilinear_per_frame_mean"]
    assert ratio == pytest.approx(core.mean() / fixture.core_means["cross"],
                                  rel=1e-12)


def test_denominators_come_from_manifest_not_code(tmp_path: Path) -> None:
    base = _adapter_row(_build_fixture(tmp_path / "a"), "cross", "transfer")
    doubled = _adapter_row(
        _build_fixture(tmp_path / "b", flat_value=50.0), "cross", "transfer"
    )
    assert doubled["e0_full_frame"] == pytest.approx(2.0 * base["e0_full_frame"])
    assert doubled["flat_core_mean"] == pytest.approx(2.0 * base["flat_core_mean"])
    assert doubled["cv_new_nearest_flat_core_mean"] == pytest.approx(
        0.5 * base["cv_new_nearest_flat_core_mean"], rel=1e-12
    )
    assert doubled["cv_old_nearest_per_frame_mean"] == pytest.approx(
        base["cv_old_nearest_per_frame_mean"], rel=1e-12
    )


def test_pearson_is_full_window_correlation(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    row = _adapter_row(fixture, "star", "inversion")
    sampled = _bilinear(fixture.frames[("star", "inversion")], fixture.xy)
    target = _target(*fixture.xy.shape[:2])
    expected = float(np.corrcoef(sampled.ravel(), target.ravel())[0, 1])
    assert row["pearson_bilinear"] == pytest.approx(expected, rel=1e-12)
    assert row["pearson_nearest"] is not None


def test_cv_divergence_reports_sign_flip() -> None:
    rows = [
        {"shape": "cross", "variant": "transfer",
         "cv_old_nearest_per_frame_mean": 0.10,
         "cv_new_nearest_flat_core_mean": 0.40,
         "cv_old_bilinear_per_frame_mean": 0.10,
         "cv_new_bilinear_flat_core_mean": 0.40},
        {"shape": "cross", "variant": "inversion",
         "cv_old_nearest_per_frame_mean": 0.11,
         "cv_new_nearest_flat_core_mean": 0.044,
         "cv_old_bilinear_per_frame_mean": 0.11,
         "cv_new_bilinear_flat_core_mean": 0.044},
    ]
    result = cv_divergence(rows)["cross"]["nearest"]
    assert result["sign_old"] == 1
    assert result["sign_new"] == -1
    assert result["diverges"] is True


def test_outputs_and_sources_written(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    summary = run_adapter(
        run_dir=fixture.run_dir, targets_dir=fixture.targets_dir,
        grid_path=fixture.grid_path, out_dir=fixture.out_dir,
    )
    metrics_csv = fixture.out_dir / "metrics_old_new.csv"
    sources_csv = fixture.out_dir / "frozen_sources.csv"
    summary_json = fixture.out_dir / "metrics_summary.json"
    assert metrics_csv.exists() and sources_csv.exists() and summary_json.exists()

    with metrics_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(SHAPES) * len(VARIANTS)
    header = rows[0].keys()
    for column in ("ee_old_nearest_unweighted", "ee_new_nearest_area_weighted",
                   "cv_old_nearest_per_frame_mean", "cv_new_nearest_flat_core_mean",
                   "pearson_nearest", "flat_core_mean", "e0_full_frame",
                   "e0_source_file", "e0_source_field", "cv_new_source_file",
                   "cv_new_source_field", "cv_old_source", "ee_new_source",
                   "pearson_source"):
        assert column in header
    assert all(row["pearson_matches_frozen_row"] == "true" for row in rows)
    for row in rows:
        assert row["e0_source_field"] == "frozen_denominators.ee_roi_denominator"
        assert row["cv_new_source_field"] == (
            "frozen_denominators.flat_core_mean_by_shape." + row["shape"]
        )
        assert "整数截断" in row["cv_old_source"]
        assert "Jacobian" in row["ee_new_source"]

    with sources_csv.open(encoding="utf-8", newline="") as handle:
        sources = list(csv.DictReader(handle))
    fields = {row["field"] for row in sources}
    assert "frozen_denominators.ee_roi_denominator" in fields
    assert "frozen_denominators.flat_core_mean_by_shape.cross" in fields
    assert any(row["file"].endswith("camera_xy.npy") for row in sources)
    assert all(row["verification"] for row in sources)

    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    assert payload["denominators"]["e0_full_frame"] == fixture.e0
    assert all(check["passed"] for check in payload["reference_checks"])
    assert payload["sampling_grid"]["area_uniform"] is True
    assert "整数截断" in payload["sampling_note"]
    assert "不是四舍五入" in payload["sampling_note"]
    assert payload["caliber_notes"]["source_columns"]
    assert set(payload["cv_divergence"]) == set(SHAPES)
    for shape in SHAPES:
        assert isinstance(payload["cv_divergence"][shape]["nearest"]["diverges"],
                          bool)
    assert summary["denominators"]["e0_full_frame"] == fixture.e0
