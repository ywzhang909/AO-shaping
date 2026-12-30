"""Targeted tests for the offline embedded-forward experiment.

They pin the contracts the experiment depends on:

* one actual phase array is one vote -- duplicate phase records are averaged
  into a single unit-energy sample, and a zero phase always belongs to train;
* the split boundaries for ``calib_screen``, ``probe`` and non-zero shapes are
  the ones fixed by the capture plan;
* per-phase NRMSE, Pearson, centroid error and SSIM behave as defined;
* the CNN consumes physics + phase only, is zero-initialised to the physics
  output, emits unit-energy frames and round-trips through a standalone weight
  file for phase-only inference;
* the saved artifacts preserve the split, selection history, metrics and a
  reloadable checkpoint whose inference reproduces the recorded test metric.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch lives in the optional ml group")

from scripts.ml import sim2f_embedded_forward as ef

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "embedded_forward_20261229"
FOV_DIR = ROOT / "runs" / "sim2f_fov"
SESSION = FOV_DIR / "session.json"


def _blob(size: int = 256, cx: float = 120.0, cy: float = 130.0, sigma: float = 9.0) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    image = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma**2))
    image += 0.0001
    return (image / image.sum()).astype(np.float32)


def _record(
    phase: np.ndarray,
    image: np.ndarray,
    *,
    row: int,
    item_id: str,
    kind: str = "calib_screen",
    target: str | None = None,
    noll: int | None = None,
) -> ef.RawRecord:
    phase32 = np.asarray(phase, dtype=np.float32)
    return ef.RawRecord(
        row=row,
        item_id=item_id,
        kind=kind,
        condition="b1",
        phase_sha256=ef.array_sha256(phase32),
        phase=phase32,
        unit_image=ef.unit_energy(image),
        target=target,
        noll=noll,
    )


def test_one_phase_one_vote_averages_duplicate_records() -> None:
    phase_a = np.zeros((128, 128), dtype=np.float32)
    phase_a[40:44, 50:54] = 1.0
    phase_b = phase_a.copy()
    phase_b[10, 10] = -0.5
    image_1 = _blob(cx=120.0, cy=130.0, sigma=8.0)
    image_2 = _blob(cx=124.0, cy=134.0, sigma=10.0)
    image_3 = _blob(cx=60.0, cy=70.0, sigma=5.0)

    records = [
        _record(phase_a, image_1, row=0, item_id="calib_screen_000"),
        _record(phase_a, image_2, row=1, item_id="calib_screen_000"),
        _record(phase_b, image_3, row=2, item_id="calib_screen_001"),
    ]
    samples = ef.build_phase_samples(records)
    assert len(samples) == 2
    by_id = {sample.sample_id: sample for sample in samples}
    averaged = by_id["calib_screen_000"]
    assert averaged.n_records == 2
    assert averaged.source_rows == [0, 1]
    expected = ef.unit_energy(image_1.astype(np.float64) + image_2.astype(np.float64))
    assert averaged.target.dtype == np.float32
    assert np.allclose(averaged.target, expected, atol=1e-7)
    assert float(averaged.target.sum()) == pytest.approx(1.0, abs=1e-5)
    assert by_id["calib_screen_001"].n_records == 1


def test_zero_phase_is_train_only_even_for_other_labels() -> None:
    phase_zero = np.zeros((128, 128), dtype=np.float32)
    image = _blob()
    record = _record(
        phase_zero,
        image,
        row=0,
        item_id="shape_two_spot_nominal_r0",
        kind="shape",
        target="two_spot",
    )
    samples = ef.build_phase_samples([record])
    assert len(samples) == 1
    sample = samples[0]
    assert sample.family == "zero"
    assert sample.split == "train"
    assert sample.n_records == 1


def test_split_rule_boundaries() -> None:
    assert [ef.split_for_calib_screen(i) for i in (0, 15, 16, 19, 20, 23)] == [
        "train",
        "train",
        "val",
        "val",
        "test",
        "test",
    ]
    assert [ef.split_for_probe_noll(n) for n in (4, 7, 8, 9, 10, 11)] == [
        "train",
        "train",
        "val",
        "val",
        "test",
        "test",
    ]
    assert [ef.split_for_shape_target(t) for t in ("ring", "cross", "frame", "two_spot", "two_spot_wide")] == [
        "train",
        "train",
        "val",
        "test",
        "test",
    ]
    with pytest.raises(ValueError):
        ef.split_for_calib_screen(24)
    with pytest.raises(ValueError):
        ef.split_for_probe_noll(3)
    with pytest.raises(ValueError):
        ef.split_for_shape_target("unknown")


def test_actual_data_dedup_and_split() -> None:
    samples, info = ef.load_unique_samples(FOV_DIR)
    assert info["records"] == 120
    assert info["unique_phases"] == 49
    assert info["verified_phase_bytes"] == 120
    assert info["verified_sidecar_c"] == 120
    assert info["split_counts"] == {"train": 29, "val": 10, "test": 10}
    assert len({sample.phase_sha256 for sample in samples}) == 49
    for sample in samples:
        assert float(sample.target.sum()) == pytest.approx(1.0, abs=1e-5)
        assert sample.phase.shape == (128, 128)
        assert sample.target.shape == (256, 256)

    by_id = {sample.sample_id: sample for sample in samples}
    assert by_id["zero_phase"].split == "train"
    assert by_id["zero_phase"].n_records == 64
    assert sum(1 for rid in by_id["zero_phase"].record_ids if rid.startswith("shape_")) == 4
    assert by_id["calib_screen_015"].split == "train"
    assert by_id["calib_screen_016"].split == "val"
    assert by_id["calib_screen_019"].split == "val"
    assert by_id["calib_screen_020"].split == "test"
    assert by_id["calib_screen_023"].split == "test"
    assert by_id["probe_noll07_plus"].split == "train"
    assert by_id["probe_noll08_minus"].split == "val"
    assert by_id["probe_noll09_plus"].split == "val"
    assert by_id["probe_noll10_minus"].split == "test"
    assert by_id["probe_noll11_plus"].split == "test"
    assert by_id["shape_frame_nominal_r0"].split == "val"
    assert by_id["shape_frame_fitted_r0"].split == "val"
    assert by_id["shape_two_spot_nominal_r0"].split == "test"
    assert by_id["shape_two_spot_wide_nominal_r0"].split == "test"
    train_hashes = {sample.phase_sha256 for sample in samples if sample.split == "train"}
    val_hashes = {sample.phase_sha256 for sample in samples if sample.split == "val"}
    test_hashes = {sample.phase_sha256 for sample in samples if sample.split == "test"}
    assert not (train_hashes & val_hashes)
    assert not (train_hashes & test_hashes)
    assert not (val_hashes & test_hashes)
    assert train_hashes | val_hashes | test_hashes == {sample.phase_sha256 for sample in samples}


def test_metrics_identity_and_shift() -> None:
    image = _blob(cx=120.0, cy=130.0, sigma=9.0)
    identity = ef.phase_metrics(image, image)
    assert identity["nrmse"] == pytest.approx(0.0, abs=1e-6)
    assert identity["pearson"] == pytest.approx(1.0, abs=1e-6)
    assert identity["centroid_px"] == pytest.approx(0.0, abs=1e-4)
    assert identity["ssim"] == pytest.approx(1.0, abs=1e-4)

    shifted = np.roll(image, shift=3, axis=1)
    shifted = shifted / shifted.sum()
    moved = ef.phase_metrics(shifted, image)
    assert moved["nrmse"] > 0.05
    assert moved["centroid_px"] == pytest.approx(3.0, abs=0.05)
    assert moved["ssim"] < 0.999
    assert moved["ssim"] < identity["ssim"]
    assert moved["pearson"] < 1.0

    target = np.array([[0.25, 0.75], [0.5, 0.5]], dtype=np.float64)
    pred = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64)
    expected = np.linalg.norm(pred - target) / np.linalg.norm(target)
    assert ef.nrmse(pred, target) == pytest.approx(expected)


def test_cnn_zero_init_matches_physics_and_unit_energy() -> None:
    torch.manual_seed(0)
    model = ef.EmbeddedForwardCNN()
    assert sum(p.numel() for p in model.parameters()) < 50_000
    assert list(inspect.signature(model.forward).parameters) == ["physics_unit", "phase_rad"]

    raw = torch.rand(2, 1, 256, 256) + 0.01
    physics = raw / raw.flatten(1).sum(dim=1).view(-1, 1, 1, 1)
    phase = torch.randn(2, 128, 128)
    output = model(physics, phase)
    assert output.shape == physics.shape
    assert torch.allclose(output, physics, atol=1e-7)
    assert torch.all(output >= 0.0)
    assert torch.allclose(output.flatten(1).sum(dim=1), torch.ones(2), atol=1e-5)


def test_weights_roundtrip_and_phase_only_inference(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = ef.EmbeddedForwardCNN()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.01)
    weights_path = tmp_path / "weights.pt"
    ef.save_model(weights_path, model, extra={"seed": 7})

    reloaded = ef.load_model(weights_path)
    physics_path = ef.build_physics(SESSION)
    phase = np.load(FOV_DIR / "phases" / "calib_screen_000.npy")

    assert list(inspect.signature(ef.infer_phase).parameters) == ["model", "sim", "phase", "device"]
    first = ef.infer_phase(reloaded, physics_path, phase)
    second = ef.infer_phase(reloaded, physics_path, phase)
    assert first.shape == (256, 256)
    assert np.all(np.isfinite(first))
    assert np.all(first >= 0.0)
    assert float(first.sum()) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(first, second, atol=1e-7)

    out_path = tmp_path / "pred.npy"
    from_file = ef.run_inference(
        phase_path=FOV_DIR / "phases" / "calib_screen_000.npy",
        weights_path=weights_path,
        session_path=SESSION,
        out_path=out_path,
    )
    assert np.allclose(from_file, first, atol=1e-7)
    assert np.allclose(np.load(out_path), first, atol=1e-7)


def test_saved_artifacts_and_reproducible_test_metric() -> None:
    split_path = OUT_DIR / "split.json"
    metrics_path = OUT_DIR / "metrics.json"
    history_path = OUT_DIR / "train_history.json"
    weights_path = OUT_DIR / "weights.pt"
    for path in (split_path, metrics_path, history_path, weights_path):
        assert path.is_file(), f"missing artifact: {path}"

    split = json.loads(split_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert split["schema"] == ef.SCHEMA_SPLIT
    assert split["counts"] == {"unique_phases": 49, "splits": {"train": 29, "val": 10, "test": 10}}
    assert split["physics"]["calibration_used"] is False
    assert split["physics"]["detector"] is False
    assert split["physics"]["source"] == "uncalibrated_session_geometry_sim2f"
    assert metrics["schema"] == ef.SCHEMA_METRICS
    assert metrics["data"]["calibration_used"] is False
    assert metrics["data"]["physics_source"] == "uncalibrated_session_geometry_sim2f"

    split_sets = {
        name: {sample["phase_sha256"] for sample in split["samples"] if sample["split"] == name}
        for name in ("train", "val", "test")
    }
    assert len(split_sets["train"]) + len(split_sets["val"]) + len(split_sets["test"]) == 49
    assert not (split_sets["train"] & split_sets["val"])
    assert not (split_sets["train"] & split_sets["test"])
    assert not (split_sets["val"] & split_sets["test"])

    assert history["selection_metric"] == "val_macro_nrmse"
    epochs = history["epochs"]
    best_row = min(epochs, key=lambda row: row["val_macro_nrmse"])
    assert history["selected_epoch"] == best_row["epoch"]
    assert metrics["selection"]["selected_epoch"] == best_row["epoch"]
    assert metrics["selection"]["best_val_macro_nrmse"] == pytest.approx(
        best_row["val_macro_nrmse"], abs=1e-9
    )
    assert metrics["selection"]["test_evaluated_once_after_selection"] is True

    for method in ("physics", "train_flat_mean", "train_mean", "cnn"):
        for split_name in ("val", "test"):
            block = metrics["metrics"][method][split_name]
            assert block["n_phases"] == (10 if split_name in {"val", "test"} else 29)
            assert set(block["macro"]) == {"nrmse", "pearson", "centroid_px", "ssim"}
            assert len(block["per_phase"]) == block["n_phases"]

    model = ef.load_model(weights_path)
    sim = ef.build_physics(SESSION)
    test_phase_ids = [
        sample["id"] for sample in split["samples"] if sample["split"] == "test"
    ]
    sample_id = "calib_screen_020"
    assert sample_id in test_phase_ids
    split_entry = next(sample for sample in split["samples"] if sample["id"] == sample_id)
    phase = np.load(FOV_DIR / "phases" / "calib_screen_020.npy")
    prediction = ef.infer_phase(model, sim, phase)
    row = next(
        item
        for item in metrics["metrics"]["cnn"]["test"]["per_phase"]
        if item["id"] == sample_id
    )
    target = ef.unit_energy(np.load(
        FOV_DIR
        / "process_data"
        / "bench_session_sidecars"
        / f"bench_session__img_{split_entry['source_rows'][0]:04d}.npy"
    ))
    replayed = ef.phase_metrics(prediction, target)
    assert replayed["nrmse"] == pytest.approx(row["nrmse"], abs=1e-5)
    assert replayed["pearson"] == pytest.approx(row["pearson"], abs=1e-5)
    assert replayed["centroid_px"] == pytest.approx(row["centroid_px"], abs=1e-3)
    assert replayed["ssim"] == pytest.approx(row["ssim"], abs=1e-4)
